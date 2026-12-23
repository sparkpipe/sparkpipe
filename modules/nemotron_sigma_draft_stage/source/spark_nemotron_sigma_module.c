#include "inference/runner/draft_stage.h"
#include "sparkpipe/spark_named_pack.h"
#include "skl2_nemotron_sigma_embedded.h"

#define NSIG_MAX_SEQS 64u
#define NSIG_MIN_BLOCK 1u
#define NSIG_MAX_BLOCK 64u
#define NSIG_GAMMA_DIM 64u
#define NSIG_DEFAULT_NFE 2u

typedef struct NsigLayer
{
	const uint16_t *in_norm, *post_norm, *q, *k, *v, *o, *gate, *up, *down;
} NsigLayer;

typedef struct NsigSequence
{
	uint64_t id, control_generation, request_id, last_used;
	uint32_t live, context_len, block_counter;
	uint32_t *committed_tokens;
	uint16_t *kv_cache;
} NsigSequence;

typedef struct NsigForward
{
	uint32_t *host_u32, *dev_toks, *dev_pos, *dev_spos, *dev_argmax;
	float *z, *cond_mean, *logits;
	uint16_t *h, *x, *q, *k, *v, *att, *proj, *gate, *up, *act, *mlp, *y;
} NsigForward;

typedef struct NsigState
{
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t mps, vocab, hidden, inter, num_layers, heads, kv_heads, head_dim;
	uint32_t q_width, kv_width, embed_dim, block_size, max_pos, orig_max_pos;
	uint32_t native_nfe, seq_cap, seq_count;
	bool use_selfcond, disable_prior, disable_time, has_ar_head, is_phased_dmd;
	float eps, attn_scale, llama4_beta, softmax_scale, gamma_0, gamma_1;
	float *inv_freq;
	const float *emb_matrix, *gamma_bounds_dev;
	const uint16_t *embed_tokens, *final_norm, *diff_head, *ar_head;
	const uint16_t *w_in, *w_sc, *w_gamma;
	NsigLayer *layers;
	NsigForward fwd;
	NsigSequence *seqs;
	uint32_t *tokens_slab;
	uint16_t *kv_slab;
	uint64_t layer_kv_elems, seq_kv_elems, clock;
} NsigState;

static SparkStatus NsigAsyncCopy(void *dst, const void *src, size_t bytes, SparkGpuCopyKind kind, SparkGpuStream s, bool sync)
{
	if ( bytes == 0u ) return SPARK_STATUS_OK;
	if ( SparkGpuMemcpyAsync(dst, src, bytes, kind, s) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( sync && SparkGpuStreamSynchronize(s) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus NsigLoadManifest(const char *path, SparkJsonDocument *doc, uint64_t *payload_base)
{
	uint8_t hdr[16]; uint32_t magic = 0u, ver = 0u; uint64_t bytes = 0u; char *txt; SparkStatus st;
	FILE *f = fopen(path, "rb");
	if ( f == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( fread(hdr, sizeof(uint8_t), sizeof(hdr), f) != sizeof(hdr) ) { (void)fclose(f); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	memcpy(&magic, hdr, sizeof(magic));
	memcpy(&ver, hdr + sizeof(magic), sizeof(ver));
	memcpy(&bytes, hdr + sizeof(magic) + sizeof(ver), sizeof(bytes));
	if ( (magic != SPARK_NAMED_PACK_MAGIC && magic != DSPARK_PACK_MAGIC) || ver != 1u || bytes == 0u || bytes > (UINT64_C(64) << 20) ) {
		(void)fclose(f); SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	txt = (char *)malloc((size_t)bytes);
	if ( txt == 0 || fread(txt, sizeof(uint8_t), (size_t)bytes, f) != (size_t)bytes ) { free(txt); (void)fclose(f); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	(void)fclose(f);
	st = SparkJsonParseText(txt, (size_t)bytes, doc); free(txt);
	*payload_base = (sizeof(hdr) + bytes + SPARK_NAMED_PACK_ALIGNMENT - 1u) / SPARK_NAMED_PACK_ALIGNMENT * SPARK_NAMED_PACK_ALIGNMENT;
	if ( st != SPARK_STATUS_OK ) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}

static uint32_t NsigGetU32Opt(const SparkJsonDocument *d, int32_t o, const char *n, uint32_t fb, bool *ok)
{
	uint64_t v = fb; int32_t t = DsparkMember(d, o, n);
	if ( t < 0 ) return fb;
	if ( SparkJsonGetUInt64(d, t, &v) != SPARK_STATUS_OK || v > UINT32_MAX ) { *ok = false; return 0u; }
	return (uint32_t)v;
}

static bool NsigGetBoolOpt(const SparkJsonDocument *d, int32_t o, const char *n, bool fb)
{
	bool v = fb; int32_t t = DsparkMember(d, o, n);
	return (t >= 0 && SparkJsonGetBoolean(d, t, &v) == SPARK_STATUS_OK) ? v : fb;
}

static SparkStatus NsigParseRope(NsigState *st, const SparkJsonDocument *doc, int32_t ckpt)
{
	int32_t rp = DsparkMember(doc, ckpt, "rope_parameters");
	double theta, factor, orig_max, bfast, bslow, mscale_v, mscale_all, eff_factor;
	bool ok = true;
	if ( rp < 0 ) rp = DsparkMember(doc, ckpt, "rope_scaling");
	theta = (double)DsparkGetFloatOpt(doc, rp, "rope_theta", DsparkGetFloatOpt(doc, ckpt, "rope_theta", 1000000.0f));
	factor = (double)DsparkGetFloatOpt(doc, rp, "factor", 16.0f);
	st->orig_max_pos = NsigGetU32Opt(doc, rp, "original_max_position_embeddings", 16384u, &ok);
	if ( !ok ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	orig_max = (double)(st->orig_max_pos != 0u ? st->orig_max_pos : 16384u);
	bfast = (double)DsparkGetFloatOpt(doc, rp, "beta_fast", 32.0f);
	bslow = (double)DsparkGetFloatOpt(doc, rp, "beta_slow", 1.0f);
	mscale_v = (double)DsparkGetFloatOpt(doc, rp, "mscale", 1.0f);
	mscale_all = (double)DsparkGetFloatOpt(doc, rp, "mscale_all_dim", 1.0f);
	st->llama4_beta = DsparkGetFloatOpt(doc, rp, "llama_4_scaling_beta", 0.1f);
	st->attn_scale = (float)(DsparkYarnScale(factor, mscale_v) / DsparkYarnScale(factor, mscale_all));
	st->softmax_scale = (float)(1.0 / sqrt((double)st->head_dim));
	eff_factor = (double)st->max_pos / orig_max;
	if ( !DSPARK_DEVICE(st->inv_freq, st->head_dim / 2u) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadYarnTable(st->inv_freq, st->head_dim / 2u, st->head_dim, theta, eff_factor, orig_max, bfast, bslow, st->stream);
}

static SparkStatus NsigParseShape(NsigState *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	int32_t nf_tok;
	bool ok = true;
	if ( ckpt < 0 ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->vocab = NsigGetU32Opt(doc, ckpt, "vocab_size", 0u, &ok);
	st->hidden = NsigGetU32Opt(doc, ckpt, "hidden_size", 0u, &ok);
	st->inter = NsigGetU32Opt(doc, ckpt, "intermediate_size", 0u, &ok);
	st->num_layers = NsigGetU32Opt(doc, ckpt, "num_hidden_layers", 0u, &ok);
	st->heads = NsigGetU32Opt(doc, ckpt, "num_attention_heads", 0u, &ok);
	st->kv_heads = NsigGetU32Opt(doc, ckpt, "num_key_value_heads", 0u, &ok);
	st->head_dim = NsigGetU32Opt(doc, ckpt, "head_dim", 128u, &ok);
	st->embed_dim = NsigGetU32Opt(doc, ckpt, "embed_dim", 16u, &ok);
	st->block_size = NsigGetU32Opt(doc, ckpt, "block_size", 32u, &ok);
	st->max_pos = NsigGetU32Opt(doc, ckpt, "max_position_embeddings", 4096u, &ok);
	st->eps = DsparkGetFloatOpt(doc, ckpt, "rms_norm_eps", 1.0e-5f);
	st->use_selfcond = NsigGetBoolOpt(doc, ckpt, "replaid_selfcond", true);
	st->disable_prior = NsigGetBoolOpt(doc, ckpt, "replaid_disable_output_prior", false);
	st->disable_time = NsigGetBoolOpt(doc, ckpt, "replaid_disable_time_conditioning", false);
	st->has_ar_head = NsigGetBoolOpt(doc, ckpt, "include_ar_head", false);
	st->native_nfe = NsigGetU32Opt(doc, ckpt, "native_nfe", NSIG_DEFAULT_NFE, &ok);
	nf_tok = DsparkMember(doc, ckpt, "native_family");
	st->is_phased_dmd = (nf_tok >= 0 && SparkJsonStringEquals(doc, nf_tok, "phased_dmd"));
	if ( st->native_nfe == 0u ) st->native_nfe = NSIG_DEFAULT_NFE;
	if ( !ok || st->vocab == 0u || st->hidden == 0u || (st->hidden & 7u) != 0u || st->inter == 0u || (st->inter & 7u) != 0u ||
		st->num_layers == 0u || st->heads == 0u || st->kv_heads == 0u || (st->heads % st->kv_heads) != 0u ||
		st->head_dim != 128u || st->heads > UINT32_MAX / st->head_dim || st->embed_dim != 16u || st->block_size < NSIG_MIN_BLOCK || st->block_size > NSIG_MAX_BLOCK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->q_width = st->heads * st->head_dim;
	st->kv_width = st->kv_heads * st->head_dim;
	return NsigParseRope(st, doc, ckpt);
}

static SparkStatus NsigLoadWeights(NsigState *st, const char *path)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	SparkStatus s;
	const void *ptr = 0;
	float gb[2] = { -3.0f, 6.0f };
	memset(&doc, 0, sizeof(doc));
	s = NsigLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK ) s = NsigParseShape(st, &doc);
	if ( s == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{"encoder.embed_tokens.weight", (uint64_t)st->vocab * st->hidden, &st->embed_tokens},
			{"encoder.norm.weight", st->hidden, &st->final_norm},
			{"diffusion_head.weight", (uint64_t)st->vocab * st->hidden, &st->diff_head},
			{"replaid_input_linear.weight", (uint64_t)st->hidden * st->embed_dim, &st->w_in},
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "nemotron sigma", plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	if ( s == SPARK_STATUS_OK && st->use_selfcond )
		s = DsparkTensorBf16(st->pack, &doc, base, "nemotron sigma", "replaid_selfcond_linear.weight", (uint64_t)st->hidden * st->embed_dim, &st->w_sc);
	if ( s == SPARK_STATUS_OK && !st->disable_time )
		s = DsparkTensorBf16(st->pack, &doc, base, "nemotron sigma", "replaid_gamma_linear.weight", (uint64_t)st->hidden * NSIG_GAMMA_DIM, &st->w_gamma);
	if ( s == SPARK_STATUS_OK && st->has_ar_head )
		s = DsparkTensorBf16(st->pack, &doc, base, "nemotron sigma", "ar_head.weight", (uint64_t)st->vocab * st->hidden, &st->ar_head);
	if ( s == SPARK_STATUS_OK )
	{
		s = DsparkTensorBytes(st->pack, &doc, base, "nemotron sigma", "replaid_embedding_matrix.matrix", (uint64_t)st->vocab * st->embed_dim * sizeof(float), &ptr);
		if ( s == SPARK_STATUS_OK ) st->emb_matrix = (const float *)ptr;
	}
	if ( s == SPARK_STATUS_OK )
	{
		s = DsparkTensorBytes(st->pack, &doc, base, "nemotron sigma", "gamma_bounds.endpoint_values", sizeof(gb), &ptr);
		if ( s == SPARK_STATUS_OK )
		{
			st->gamma_bounds_dev = (const float *)ptr;
			s = NsigAsyncCopy(gb, st->gamma_bounds_dev, sizeof(gb), SPARK_GPU_COPY_DEVICE_TO_HOST, st->stream, true);
			st->gamma_0 = gb[0];
			st->gamma_1 = gb[1];
		}
	}
	if ( s == SPARK_STATUS_OK )
	{
		st->layers = (NsigLayer *)calloc(st->num_layers, sizeof(*st->layers));
		if ( st->layers == 0 ) s = SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	for ( uint32_t l = 0u; l < st->num_layers && s == SPARK_STATUS_OK; l++ )
	{
		NsigLayer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{"input_layernorm.weight", st->hidden, &w->in_norm},
			{"post_attention_layernorm.weight", st->hidden, &w->post_norm},
			{"self_attn.q_proj.weight", (uint64_t)st->q_width * st->hidden, &w->q},
			{"self_attn.k_proj.weight", (uint64_t)st->kv_width * st->hidden, &w->k},
			{"self_attn.v_proj.weight", (uint64_t)st->kv_width * st->hidden, &w->v},
			{"self_attn.o_proj.weight", (uint64_t)st->hidden * st->q_width, &w->o},
			{"mlp.gate_proj.weight", (uint64_t)st->inter * st->hidden, &w->gate},
			{"mlp.up_proj.weight", (uint64_t)st->inter * st->hidden, &w->up},
			{"mlp.down_proj.weight", (uint64_t)st->hidden * st->inter, &w->down},
		};
		s = DsparkLoadPrefixedBf(st->pack, &doc, base, "nemotron sigma", "encoder.layers.%u.%s", l, ts, (uint32_t)(sizeof(ts) / sizeof(ts[0])));
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus NsigAllocScratch(NsigState *st, uint64_t ctx_bytes)
{
	NsigForward *f = &st->fwd;
	int mps = 0;
	const uint64_t tok_kv_bytes = (uint64_t)2u * st->num_layers * st->kv_width * sizeof(uint16_t);
	uint64_t max_toks = ctx_bytes / tok_kv_bytes;
	uint64_t seqs;
	const uint32_t blk = st->block_size;
	if ( max_toks < (uint64_t)blk * 2u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->seq_cap = max_toks < st->max_pos ? (uint32_t)max_toks : st->max_pos;
	st->layer_kv_elems = (uint64_t)st->seq_cap * st->kv_width;
	st->seq_kv_elems = (uint64_t)2u * st->num_layers * st->layer_kv_elems;
	seqs = ctx_bytes / (st->seq_kv_elems * sizeof(uint16_t));
	if ( seqs < 1u ) seqs = 1u;
	if ( seqs > NSIG_MAX_SEQS ) seqs = NSIG_MAX_SEQS;
	st->seq_count = (uint32_t)seqs;
	st->seqs = (NsigSequence *)calloc(st->seq_count, sizeof(*st->seqs));
	st->tokens_slab = (uint32_t *)calloc((size_t)st->seq_count * st->seq_cap, sizeof(uint32_t));
	if ( st->seqs == 0 || st->tokens_slab == 0 ||
		!DSPARK_DEVICE(st->kv_slab, (uint64_t)st->seq_count * st->seq_kv_elems) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(f->host_u32, (size_t)blk * 3u) ||
		!DSPARK_DEVICE(f->dev_toks, blk) || !DSPARK_DEVICE(f->dev_pos, blk) || !DSPARK_DEVICE(f->dev_spos, blk) || !DSPARK_DEVICE(f->dev_argmax, blk) ||
		!DSPARK_DEVICE(f->z, (uint64_t)blk * st->embed_dim) || !DSPARK_DEVICE(f->cond_mean, (uint64_t)blk * st->embed_dim) ||
		!DSPARK_DEVICE(f->logits, (uint64_t)blk * st->vocab) ||
		!DSPARK_DEVICE(f->h, (uint64_t)blk * st->hidden) || !DSPARK_DEVICE(f->x, (uint64_t)blk * st->hidden) ||
		!DSPARK_DEVICE(f->q, (uint64_t)blk * st->q_width) || !DSPARK_DEVICE(f->k, (uint64_t)blk * st->kv_width) || !DSPARK_DEVICE(f->v, (uint64_t)blk * st->kv_width) ||
		!DSPARK_DEVICE(f->att, (uint64_t)blk * st->q_width) || !DSPARK_DEVICE(f->proj, (uint64_t)blk * st->hidden) ||
		!DSPARK_DEVICE(f->gate, (uint64_t)blk * st->inter) || !DSPARK_DEVICE(f->up, (uint64_t)blk * st->inter) ||
		!DSPARK_DEVICE(f->act, (uint64_t)blk * st->inter) || !DSPARK_DEVICE(f->mlp, (uint64_t)blk * st->hidden) ||
		!DSPARK_DEVICE(f->y, (uint64_t)blk * st->hidden) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t i = 0u; i < st->seq_count; i++ )
	{
		st->seqs[i].committed_tokens = st->tokens_slab + (uint64_t)i * st->seq_cap;
		st->seqs[i].kv_cache = st->kv_slab + (uint64_t)i * st->seq_kv_elems;
	}
	st->mps = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static NsigSequence *NsigFindOrClaimSeq(NsigState *st, uint64_t id)
{
	NsigSequence *empty = 0, *oldest = 0;
	for ( uint32_t i = 0u; i < st->seq_count; i++ )
	{
		NsigSequence *s = &st->seqs[i];
		if ( s->live != 0u && s->id == id ) { s->last_used = ++st->clock; return s; }
		if ( s->live == 0u && empty == 0 ) empty = s;
		if ( oldest == 0 || s->last_used < oldest->last_used ) oldest = s;
	}
	NsigSequence *slot = empty != 0 ? empty : oldest;
	slot->id = id;
	slot->live = 1u;
	slot->context_len = 0u;
	slot->block_counter = 0u;
	slot->control_generation = 0u;
	slot->request_id = 0u;
	slot->last_used = ++st->clock;
	return slot;
}

static void NsigSeqTrim(NsigSequence *seq, uint32_t length)
{
	if ( seq != 0 && length < seq->context_len ) seq->context_len = length;
}

static SparkStatus NsigRunEncoder(NsigState *st, NsigSequence *seq, uint32_t rows, uint32_t ctx_len, bool is_causal, bool write_cache)
{
	NsigForward *f = &st->fwd;
	const SparkGpuStream sm = st->stream;
	SparkStatus s = SPARK_STATUS_OK;
	if ( DsparkLaunchRmsBf16(true, f->h, st->layers[0].in_norm, f->x, rows, st->hidden, st->eps, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = 0u; l < st->num_layers && s == SPARK_STATUS_OK; l++ )
	{
		const NsigLayer *w = &st->layers[l];
		uint16_t *pk = seq->kv_cache + (uint64_t)(2u * l) * st->layer_kv_elems;
		uint16_t *pv = pk + st->layer_kv_elems;
		uint16_t *bk = write_cache ? (pk + (uint64_t)ctx_len * st->kv_width) : f->k;
		uint16_t *bv = write_cache ? (pv + (uint64_t)ctx_len * st->kv_width) : f->v;
		s = DsparkGemm(w->q, f->x, f->q, rows, st->hidden, st->q_width, st->mps, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->k, f->x, bk, rows, st->hidden, st->kv_width, st->mps, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->v, f->x, bv, rows, st->hidden, st->kv_width, st->mps, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( NemotronSigmaSkl2_nsig_rope_llama4_q_128(st->heads, rows, 1u, 0u, 1u, sm, f->q, st->inv_freq, f->dev_pos, f->dev_spos, f->q, rows, st->heads, st->attn_scale, st->llama4_beta, st->orig_max_pos) != SPARK_GPU_SUCCESS ||
			NemotronSigmaSkl2_nsig_rope_k_128(st->kv_heads, rows, 1u, 0u, 1u, sm, bk, st->inv_freq, f->dev_pos, bk, rows, st->kv_heads, st->attn_scale) != SPARK_GPU_SUCCESS ||
			NemotronSigmaSkl2_nsig_block_attn_128(st->heads, rows, 1u, 0u, 1u, sm, f->q, ctx_len != 0u ? pk : (const uint16_t *)0, ctx_len != 0u ? pv : (const uint16_t *)0, bk, bv, f->att, ctx_len, rows, st->heads, st->kv_heads, is_causal ? 1u : 0u, st->softmax_scale) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->o, f->att, f->proj, rows, st->q_width, st->hidden, st->mps, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkResidualRmsBf(true, f->h, f->proj, w->post_norm, f->h, f->x, rows, st->hidden, st->eps, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->gate, f->x, f->gate, rows, st->hidden, st->inter, st->mps, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->up, f->x, f->up, rows, st->hidden, st->inter, st->mps, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->mps, rows * st->inter, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->down, f->act, f->mlp, rows, st->inter, st->hidden, st->mps, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( l + 1u < st->num_layers )
		{
			if ( DsparkResidualRmsBf(true, f->h, f->mlp, st->layers[l + 1u].in_norm, f->h, f->x, rows, st->hidden, st->eps, sm) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( DsparkResidualRmsBf(true, f->h, f->mlp, st->final_norm, f->h, f->y, rows, st->hidden, st->eps, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return s;
}

static SparkStatus NsigEncodeClean(NsigState *st, NsigSequence *seq, const uint32_t *tokens, uint32_t count)
{
	NsigForward *f = &st->fwd;
	uint32_t done = 0u;
	if ( count == 0u ) return SPARK_STATUS_OK;
	if ( count > st->seq_cap || seq->context_len > st->seq_cap - count ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	while ( done < count )
	{
		const uint32_t part = (count - done) < st->block_size ? (count - done) : st->block_size;
		const uint32_t base = seq->context_len;
		uint32_t *h_tok = f->host_u32;
		uint32_t *h_pos = f->host_u32 + st->block_size;
		for ( uint32_t i = 0u; i < part; i++ )
		{
			h_tok[i] = tokens[done + i];
			h_pos[i] = base + i;
		}
		SparkStatus s = NsigAsyncCopy(f->dev_toks, h_tok, (size_t)part * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream, false);
		if ( s == SPARK_STATUS_OK ) s = NsigAsyncCopy(f->dev_pos, h_pos, (size_t)part * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream, false);
		if ( s == SPARK_STATUS_OK ) s = NsigAsyncCopy(f->dev_spos, h_pos, (size_t)part * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream, false);
		if ( s != SPARK_STATUS_OK ) return DsparkSettle(st->stream, s);
		if ( NemotronSigmaSkl2_nsig_embed_tokens_256(part, 1u, 1u, 0u, 1u, st->stream, st->embed_tokens, f->dev_toks, f->h, part, st->hidden, st->vocab) != SPARK_GPU_SUCCESS )
			return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
		s = NsigRunEncoder(st, seq, part, base, true, true);
		if ( s != SPARK_STATUS_OK ) return DsparkSettle(st->stream, s);
		if ( SparkGpuStreamSynchronize(st->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		memcpy(seq->committed_tokens + base, tokens + done, (size_t)part * sizeof(uint32_t));
		seq->context_len = base + part;
		done += part;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus NsigRunBlockDraft(NsigState *st, NsigSequence *seq, uint64_t seed, uint32_t nfe, bool allow_selfcond, uint32_t *draft_out)
{
	NsigForward *f = &st->fwd;
	const uint32_t blk = st->block_size;
	const uint32_t z_elems = blk * st->embed_dim;
	const uint32_t z_grid = (z_elems + 255u) / 256u;
	const uint32_t h_grid = (st->hidden + 255u) / 256u;
	const uint32_t v_grid = (st->vocab + 255u) / 256u;
	const uint32_t blk_idx = seq->block_counter++;
	uint32_t *h_pos = f->host_u32 + st->block_size;
	SparkStatus s;
	for ( uint32_t i = 0u; i < blk; i++ ) h_pos[i] = seq->context_len + i;
	s = NsigAsyncCopy(f->dev_pos, h_pos, (size_t)blk * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream, false);
	if ( s == SPARK_STATUS_OK ) s = NsigAsyncCopy(f->dev_spos, h_pos, (size_t)blk * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream, false);
	if ( s != SPARK_STATUS_OK ) return DsparkSettle(st->stream, s);
	if ( NemotronSigmaSkl2_nsig_fresh_x0_step_256(z_grid, 1u, 1u, 0u, 1u, st->stream, (const float *)0, (const float *)0, f->z, z_elems, 0u, seed, 0u, blk_idx, 0.0f, 0.0f, 1.0f) != SPARK_GPU_SUCCESS )
		return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t step = 0u; step < nfe; step++ )
	{
		const float gamma_t = (float)((double)st->gamma_1 + ((double)st->gamma_0 - (double)st->gamma_1) * (double)step / (double)nfe);
		const uint32_t has_sc = (allow_selfcond && st->use_selfcond && step > 0u) ? 1u : 0u;
		const uint32_t has_tm = st->disable_time ? 0u : 1u;
		if ( NemotronSigmaSkl2_nsig_cond_input_256(h_grid, blk, 1u, 0u, 1u, st->stream, f->z, has_sc != 0u ? f->cond_mean : (const float *)0, st->w_in, has_sc != 0u ? st->w_sc : (const uint16_t *)0, has_tm != 0u ? st->w_gamma : (const uint16_t *)0, f->h, blk, st->hidden, st->embed_dim, has_sc, has_tm, gamma_t) != SPARK_GPU_SUCCESS )
			return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
		s = NsigRunEncoder(st, seq, blk, seq->context_len, false, false);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemmF32(st->diff_head, f->y, f->logits, blk, st->hidden, st->vocab, st->mps, st->stream);
		if ( s != SPARK_STATUS_OK ) return DsparkSettle(st->stream, s);
		if ( !st->disable_prior && NemotronSigmaSkl2_nsig_diffusion_prior_256(v_grid, blk, 1u, 0u, 1u, st->stream, f->logits, f->z, st->emb_matrix, blk, st->vocab, st->embed_dim, gamma_t) != SPARK_GPU_SUCCESS )
			return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
		if ( NemotronSigmaSkl2_nsig_softmax_embed_argmax_256(blk, 1u, 1u, 0u, 1u, st->stream, f->logits, st->emb_matrix, f->cond_mean, f->dev_argmax, blk, st->vocab, 1u) != SPARK_GPU_SUCCESS )
			return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
		if ( step + 1u < nfe )
		{
			const float gamma_s = (float)((double)st->gamma_1 + ((double)st->gamma_0 - (double)st->gamma_1) * (double)(step + 1u) / (double)nfe);
			if ( NemotronSigmaSkl2_nsig_fresh_x0_step_256(z_grid, 1u, 1u, 0u, 1u, st->stream, f->z, f->cond_mean, f->z, z_elems, 1u, seed, step + 1u, blk_idx, gamma_t, gamma_s, 1.0f) != SPARK_GPU_SUCCESS )
				return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	s = NsigAsyncCopy(f->host_u32, f->dev_argmax, (size_t)blk * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST, st->stream, true);
	if ( s != SPARK_STATUS_OK ) return s;
	memcpy(draft_out, f->host_u32, (size_t)blk * sizeof(uint32_t));
	return SPARK_STATUS_OK;
}

static SparkStatus NsigRunArArgmax(NsigState *st, const uint16_t *hidden_rows, uint32_t rows, uint32_t *pred_out)
{
	NsigForward *f = &st->fwd;
	SparkStatus s;
	if ( !st->has_ar_head || st->ar_head == 0 ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	s = DsparkGemmF32(st->ar_head, hidden_rows, f->logits, rows, st->hidden, st->vocab, st->mps, st->stream);
	if ( s != SPARK_STATUS_OK ) return DsparkSettle(st->stream, s);
	if ( NemotronSigmaSkl2_nsig_softmax_embed_argmax_256(rows, 1u, 1u, 0u, 1u, st->stream, f->logits, (const float *)0, (float *)0, f->dev_argmax, rows, st->vocab, 0u) != SPARK_GPU_SUCCESS )
		return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
	s = NsigAsyncCopy(f->host_u32, f->dev_argmax, (size_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST, st->stream, true);
	if ( s == SPARK_STATUS_OK ) memcpy(pred_out, f->host_u32, (size_t)rows * sizeof(uint32_t));
	return s;
}

static SparkStatus NsigSyncPrefix(NsigState *st, NsigSequence *seq, const uint32_t *tokens, uint32_t len)
{
	uint32_t common = 0u;
	const uint32_t limit = seq->context_len < len ? seq->context_len : len;
	while ( common < limit && seq->committed_tokens[common] == tokens[common] ) common++;
	if ( common < seq->context_len ) NsigSeqTrim(seq, common);
	if ( common < len ) return NsigEncodeClean(st, seq, tokens + common, len - common);
	return SPARK_STATUS_OK;
}

static SparkStatus NsigClose(void *opaque)
{
	NsigState *st = (NsigState *)opaque;
	if ( st == 0 ) return SPARK_STATUS_OK;
	NsigForward *f = &st->fwd;
	void *dbufs[] = { st->inv_freq, st->kv_slab, f->dev_toks, f->dev_pos, f->dev_spos, f->dev_argmax, f->z, f->cond_mean, f->logits, f->h, f->x, f->q, f->k, f->v, f->att, f->proj, f->gate, f->up, f->act, f->mlp, f->y };
	void *hbufs[] = { f->host_u32 };
	free(st->layers);
	free(st->seqs);
	free(st->tokens_slab);
	return SparkDraftStageClose(st, st->stream, 0, 0, dbufs, (uint32_t)(sizeof(dbufs) / sizeof(dbufs[0])), hbufs, (uint32_t)(sizeof(hbufs) / sizeof(hbufs[0])), st->pack, 0, 0);
}

static SparkStatus NsigInitCb(void *opaque, const SparkDrafterModuleLane *lane)
{
	NsigState *st = (NsigState *)opaque;
	SparkStatus s = NsigLoadWeights(st, lane->pack_path);
	if ( s == SPARK_STATUS_OK ) s = NsigAllocScratch(st, lane->context_bytes);
	return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s;
}

static uint32_t NsigCapCb(const void *opaque)
{
	return ((const NsigState *)opaque)->seq_count;
}

static SparkStatus NsigOpen(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	NsigState *st = (NsigState *)calloc(1u, sizeof(*st));
	return DsparkDrafterOpen(lane, UINT64_C(1) << 20, "lane %s has a context cap below the Nemotron-Sigma minimum",
		"lane %s: the pack %s is not a Nemotron-Labs-Sigma pack this module reads", true,
		state_out, bind, st, st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0, NsigClose, NsigInitCb, NsigCapCb);
}

static SparkStatus NsigIngest(void *opaque, const SparkTapStreamReaderFrame *fr)
{
	NsigState *st = (NsigState *)opaque;
	NsigSequence *seq;
	if ( st == 0 || fr == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( fr->header.row_count == 0u || fr->tokens == 0 ) return SPARK_STATUS_OK;
	if ( fr->header.row_count > st->seq_cap || fr->header.first_position > st->seq_cap - fr->header.row_count ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	seq = NsigFindOrClaimSeq(st, fr->header.sequence_id);
	if ( fr->header.first_position == 0u || (seq->context_len != 0u && (seq->control_generation != fr->header.control_generation || seq->request_id != fr->header.request_id)) )
		NsigSeqTrim(seq, 0u);
	else if ( fr->header.first_position < seq->context_len )
		NsigSeqTrim(seq, (uint32_t)fr->header.first_position);
	seq->control_generation = fr->header.control_generation;
	seq->request_id = fr->header.request_id;
	if ( fr->header.first_position != seq->context_len ) return SPARK_STATUS_OK;
	return NsigEncodeClean(st, seq, fr->tokens, fr->header.row_count);
}

static SparkStatus NsigPropose(void *opaque, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	NsigState *st = (NsigState *)opaque;
	SparkDraftProposePlan plan;
	NsigSequence *seq;
	uint32_t draft_toks[NSIG_MAX_BLOCK];
	float scores[NSIG_MAX_BLOCK];
	SparkStatus s;
	if ( st == 0 || req == 0 || nodes == 0 || count == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	s = SparkDraftPlanInit(req, cap, 0u, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	SparkDraftPlanFinish(st->block_size, &plan);
	if ( req->position > st->seq_cap || req->position > UINT32_MAX - st->block_size || (req->position > 0u && (req->committed_token_ids == 0 || req->committed_token_count < req->position)) )
		return SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT;
	seq = NsigFindOrClaimSeq(st, req->sequence_id);
	s = NsigSyncPrefix(st, seq, req->committed_token_ids, (uint32_t)req->position);
	if ( s != SPARK_STATUS_OK ) return s;
	s = NsigRunBlockDraft(st, seq, req->sampling.seed, st->native_nfe, !st->is_phased_dmd, draft_toks);
	if ( s != SPARK_STATUS_OK ) return s;
	for ( uint32_t i = 0u; i < plan.drafts; i++ ) scores[i] = 1.0f;
	const SparkDraftTreeReq treq = {req->anchor_token_id, plan.source, draft_toks, scores,
    plan.drafts, plan.requested, plan.limit, SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE};
  *count = SparkDraftTreePackBranches(&treq, (SparkDraftTreeBranches){0, 0u}, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(nsig, "nemotron-sigma", NsigOpen, NsigIngest, NsigPropose, NsigClose)

__attribute__((visibility("default"))) SparkStatus spark_nemotron_sigma_info(void *opaque, uint32_t *hidden, uint32_t *layers, uint32_t *vocab, uint32_t *block_size, uint32_t *has_ar)
{
	NsigState *st = (NsigState *)opaque;
	if ( st == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( hidden != 0 ) *hidden = st->hidden;
	if ( layers != 0 ) *layers = st->num_layers;
	if ( vocab != 0 ) *vocab = st->vocab;
	if ( block_size != 0 ) *block_size = st->block_size;
	if ( has_ar != 0 ) *has_ar = st->has_ar_head ? 1u : 0u;
	return SPARK_STATUS_OK;
}

__attribute__((visibility("default"))) SparkStatus spark_nemotron_sigma_speculative_step(void *opaque, uint64_t seq_id, const uint32_t *prompt, uint32_t prompt_len,
	uint64_t seed, uint32_t *draft_out, uint32_t *ar_out, uint32_t *accepted_out, uint32_t *bonus_out, uint64_t *ns_out)
{
	NsigState *st = (NsigState *)opaque;
	NsigSequence *seq;
	uint32_t draft_toks[NSIG_MAX_BLOCK], ar_preds[NSIG_MAX_BLOCK], next_ar = 0u, k = 0u;
	const uint64_t t0 = SparkMonotonicNs();
	SparkStatus s;
	if ( st == 0 || prompt == 0 || prompt_len == 0u || st->block_size > st->seq_cap || prompt_len > st->seq_cap - st->block_size ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	seq = NsigFindOrClaimSeq(st, seq_id);
	NsigSeqTrim(seq, 0u);
	s = NsigEncodeClean(st, seq, prompt, prompt_len);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( st->has_ar_head )
	{
		const uint32_t last_chunk = ((prompt_len - 1u) % st->block_size);
		s = NsigRunArArgmax(st, st->fwd.y + (uint64_t)last_chunk * st->hidden, 1u, &next_ar);
		if ( s != SPARK_STATUS_OK ) return s;
	}
	s = NsigRunBlockDraft(st, seq, seed, st->native_nfe, !st->is_phased_dmd, draft_toks);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( draft_out != 0 ) memcpy(draft_out, draft_toks, (size_t)st->block_size * sizeof(uint32_t));
	if ( st->has_ar_head )
	{
		s = NsigEncodeClean(st, seq, draft_toks, st->block_size);
		if ( s == SPARK_STATUS_OK ) s = NsigRunArArgmax(st, st->fwd.y, st->block_size, ar_preds);
		if ( s != SPARK_STATUS_OK ) return s;
		while ( k < st->block_size && draft_toks[k] == (k == 0u ? next_ar : ar_preds[k - 1u]) ) k++;
		NsigSeqTrim(seq, prompt_len + k);
		if ( ar_out != 0 ) memcpy(ar_out, ar_preds, (size_t)st->block_size * sizeof(uint32_t));
		if ( accepted_out != 0 ) *accepted_out = k;
		if ( bonus_out != 0 ) *bonus_out = (k == 0u ? next_ar : ar_preds[k - 1u]);
	}
	if ( ns_out != 0 ) *ns_out = SparkMonotonicNs() - t0;
	return SPARK_STATUS_OK;
}
