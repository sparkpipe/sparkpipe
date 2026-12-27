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
	float eps, attn_scale, llama4_beta, softmax_scale, gamma_0, gamma_1, *inv_freq;
	const float *emb_matrix, *gamma_bounds_dev;
	const uint16_t *embed_tokens, *final_norm, *diff_head, *ar_head, *w_in, *w_sc, *w_gamma;
	void *host_slab;
	uint8_t *dev_slab;
	NsigLayer *layers;
	NsigForward fwd;
	NsigSequence seqs[NSIG_MAX_SEQS];
	uint32_t *tokens_slab;
	uint16_t *kv_slab;
	uint64_t layer_kv_elems, seq_kv_elems, clock;
} NsigState;

typedef struct NsigEncStep
{
	uint32_t rows, ctx_len;
	bool is_causal, write_cache;
} NsigEncStep;

typedef struct NsigU32Field
{
	const char *k;
	uint32_t fb;
	uint32_t *dst;
} NsigU32Field;

typedef struct NsigSpecArgs
{
	uint64_t seq_id;
	const uint32_t *prompt;
	uint32_t prompt_len;
	uint64_t seed;
	uint32_t *draft_out, *ar_out, *accepted_out, *bonus_out;
	uint64_t *ns_out;
} NsigSpecArgs;

#define NS_B(p, n) \
	((p) = (void *)(base ? base + off : 0), off += (((size_t)(n) * sizeof(*(p)) + 255u) & ~(size_t)255u))
#define NS_SKL(fn, gx, gy, ...) \
	(NemotronSigmaSkl2_nsig_##fn((gx), (gy), 1u, 0u, 1u, st->stream, __VA_ARGS__) == SPARK_GPU_SUCCESS)
#define NS_LIN(s, w, x, y, r, k, n) \
	do { if ((s) == SPARK_STATUS_OK) (s) = DsparkGemm((w), (x), (y), (r), (k), (n), st->mps, st->stream); } while (0)
#define NS_T16(n, e, p) DsparkTensorBf16(st->pack, doc, base, "nemotron sigma", (n), (e), (p))
#define NS_TB(n, b, p) DsparkTensorBytes(st->pack, doc, base, "nemotron sigma", (n), (b), (p))
#define NsigSeqTrim(q, n) do { if ((q) && (n) < (q)->context_len) (q)->context_len = (n); } while (0)

static SparkStatus NsigPut(const NsigState *st, void *dst, const void *src, size_t bytes)
{
	if (bytes &&
			SparkGpuMemcpyAsync(dst, src, bytes, SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus NsigGetSync(const NsigState *st, void *dst, const void *src, size_t bytes)
{
	if (!bytes) return SPARK_STATUS_OK;
	if (SparkGpuMemcpyAsync(dst, src, bytes, SPARK_GPU_COPY_DEVICE_TO_HOST, st->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuStreamSynchronize(st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static uint32_t NsigGetU32Opt(const SparkJsonDocument *d, int32_t o, const char *n, uint32_t fb, bool *ok)
{
	uint64_t v = fb;
	const int32_t t = DsparkMember(d, o, n);
	if (t < 0) return fb;
	if (SparkJsonGetUInt64(d, t, &v) != SPARK_STATUS_OK || v > UINT32_MAX)
	{
		*ok = false;
		return 0u;
	}
	return (uint32_t)v;
}

static bool NsigGetBoolOpt(const SparkJsonDocument *d, int32_t o, const char *n, bool fb)
{
	bool v = fb;
	const int32_t t = DsparkMember(d, o, n);
	return (t >= 0 && SparkJsonGetBoolean(d, t, &v) == SPARK_STATUS_OK) ? v : fb;
}

static SparkStatus NsigParseRope(NsigState *st, const SparkJsonDocument *doc, int32_t ckpt)
{
	int32_t rp = DsparkMember(doc, ckpt, "rope_parameters");
	bool ok = true;
	if (rp < 0) rp = DsparkMember(doc, ckpt, "rope_scaling");
	const double th = DsparkGetFloatOpt(doc, rp, "rope_theta", DsparkGetFloatOpt(doc, ckpt, "rope_theta", 1e6f));
	const double fac = DsparkGetFloatOpt(doc, rp, "factor", 16.0f);
	st->orig_max_pos = NsigGetU32Opt(doc, rp, "original_max_position_embeddings", 16384u, &ok);
	if (!ok) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	const double om = st->orig_max_pos ? st->orig_max_pos : 16384u;
	st->llama4_beta = DsparkGetFloatOpt(doc, rp, "llama_4_scaling_beta", 0.1f);
	st->attn_scale = (float)(DsparkYarnScale(fac, DsparkGetFloatOpt(doc, rp, "mscale", 1.0f)) /
		DsparkYarnScale(fac, DsparkGetFloatOpt(doc, rp, "mscale_all_dim", 1.0f)));
	st->softmax_scale = (float)(1.0 / sqrt((double)st->head_dim));
	if (!DSPARK_DEVICE(st->inv_freq, st->head_dim / 2u)) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadYarnTable(st->inv_freq, st->head_dim / 2u, st->head_dim, th, st->max_pos / om, om,
		DsparkGetFloatOpt(doc, rp, "beta_fast", 32.0f), DsparkGetFloatOpt(doc, rp, "beta_slow", 1.0f), st->stream);
}

static bool NsigShapeValid(const NsigState *st)
{
	if (st->vocab == 0u || st->hidden == 0u || (st->hidden & 7u) != 0u) return false;
	if (st->inter == 0u || (st->inter & 7u) != 0u || st->num_layers == 0u) return false;
	if (st->heads == 0u || st->kv_heads == 0u || (st->heads % st->kv_heads) != 0u) return false;
	if (st->head_dim != 128u || st->heads > UINT32_MAX / st->head_dim || st->embed_dim != 16u)
		return false;
	return st->block_size >= NSIG_MIN_BLOCK && st->block_size <= NSIG_MAX_BLOCK;
}

static SparkStatus NsigParseShape(NsigState *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	bool ok = true;
	if (ckpt < 0) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	const NsigU32Field uf[11] = {
		{ "vocab_size", 0u, &st->vocab }, { "hidden_size", 0u, &st->hidden },
		{ "intermediate_size", 0u, &st->inter }, { "num_hidden_layers", 0u, &st->num_layers },
		{ "num_attention_heads", 0u, &st->heads }, { "num_key_value_heads", 0u, &st->kv_heads },
		{ "head_dim", 128u, &st->head_dim }, { "embed_dim", 16u, &st->embed_dim },
		{ "block_size", 32u, &st->block_size }, { "max_position_embeddings", 4096u, &st->max_pos },
		{ "native_nfe", NSIG_DEFAULT_NFE, &st->native_nfe },
	};
	for (uint32_t i = 0u; i < 11u; ++i)
		*uf[i].dst = NsigGetU32Opt(doc, ckpt, uf[i].k, uf[i].fb, &ok);
	st->eps = DsparkGetFloatOpt(doc, ckpt, "rms_norm_eps", 1.0e-5f);
	st->use_selfcond = NsigGetBoolOpt(doc, ckpt, "replaid_selfcond", true);
	st->disable_prior = NsigGetBoolOpt(doc, ckpt, "replaid_disable_output_prior", false);
	st->disable_time = NsigGetBoolOpt(doc, ckpt, "replaid_disable_time_conditioning", false);
	st->has_ar_head = NsigGetBoolOpt(doc, ckpt, "include_ar_head", false);
	const int32_t nf_tok = DsparkMember(doc, ckpt, "native_family");
	st->is_phased_dmd = (nf_tok >= 0 && SparkJsonStringEquals(doc, nf_tok, "phased_dmd"));
	if (!st->native_nfe) st->native_nfe = NSIG_DEFAULT_NFE;
	if (!ok || !NsigShapeValid(st)) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->q_width = st->heads * st->head_dim;
	st->kv_width = st->kv_heads * st->head_dim;
	return NsigParseRope(st, doc, ckpt);
}

static SparkStatus nsig_slab_init(NsigState *st, uint64_t ctx_bytes)
{
	const uint64_t tok_kv_bytes = (uint64_t)2u * st->num_layers * st->kv_width * sizeof(uint16_t);
	const uint64_t max_toks = ctx_bytes / tok_kv_bytes;
	if (max_toks < (uint64_t)st->block_size * 2u) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->seq_cap = max_toks < st->max_pos ? (uint32_t)max_toks : st->max_pos;
	st->layer_kv_elems = (uint64_t)st->seq_cap * st->kv_width;
	st->seq_kv_elems = (uint64_t)2u * st->num_layers * st->layer_kv_elems;
	uint64_t seqs = ctx_bytes / (st->seq_kv_elems * sizeof(uint16_t));
	if (seqs < 1u) seqs = 1u;
	if (seqs > NSIG_MAX_SEQS) seqs = NSIG_MAX_SEQS;
	st->seq_count = (uint32_t)seqs;
	const size_t layers_b = ((size_t)st->num_layers * sizeof(NsigLayer) + 63u) & ~(size_t)63u;
	const size_t toks_b = (size_t)st->seq_count * st->seq_cap * sizeof(uint32_t);
	st->host_slab = calloc(1u, layers_b + toks_b);
	if (!st->host_slab) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->layers = (NsigLayer *)st->host_slab;
	st->tokens_slab = (uint32_t *)(void *)((uint8_t *)st->host_slab + layers_b);
	return SPARK_STATUS_OK;
}

static SparkStatus NsigLoadOptHeads(NsigState *st, const SparkJsonDocument *doc, uint64_t base)
{
	SparkStatus s = SPARK_STATUS_OK;
	const void *ptr = 0;
	float gb[2] = { -3.0f, 6.0f };
	if (st->use_selfcond) s = NS_T16("replaid_selfcond_linear.weight", (uint64_t)st->hidden * st->embed_dim, &st->w_sc);
	if (s == SPARK_STATUS_OK && !st->disable_time)
		s = NS_T16("replaid_gamma_linear.weight", (uint64_t)st->hidden * NSIG_GAMMA_DIM, &st->w_gamma);
	if (s == SPARK_STATUS_OK && st->has_ar_head)
		s = NS_T16("ar_head.weight", (uint64_t)st->vocab * st->hidden, &st->ar_head);
	if (s == SPARK_STATUS_OK)
		s = NS_TB("replaid_embedding_matrix.matrix", (uint64_t)st->vocab * st->embed_dim * sizeof(float), &ptr);
	if (s != SPARK_STATUS_OK) return s;
	st->emb_matrix = ptr;
	s = NS_TB("gamma_bounds.endpoint_values", sizeof(gb), &ptr);
	st->gamma_bounds_dev = ptr;
	if (s == SPARK_STATUS_OK) s = NsigGetSync(st, gb, ptr, sizeof(gb));
	st->gamma_0 = gb[0];
	st->gamma_1 = gb[1];
	return s;
}

static SparkStatus NsigLoadWeights(NsigState *st, const char *path, uint64_t ctx_bytes)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if (s == SPARK_STATUS_OK) s = NsigParseShape(st, &doc);
	if (s == SPARK_STATUS_OK) s = nsig_slab_init(st, ctx_bytes);
	if (s == SPARK_STATUS_OK)
	{
		const DsparkBf16Spec plain[] = {
			{ "encoder.embed_tokens.weight", (uint64_t)st->vocab * st->hidden, &st->embed_tokens },
			{ "encoder.norm.weight", st->hidden, &st->final_norm },
			{ "diffusion_head.weight", (uint64_t)st->vocab * st->hidden, &st->diff_head },
			{ "replaid_input_linear.weight", (uint64_t)st->hidden * st->embed_dim, &st->w_in },
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "nemotron sigma", plain, 4u);
	}
	if (s == SPARK_STATUS_OK) s = NsigLoadOptHeads(st, &doc, base);
	for (uint32_t l = 0u; l < st->num_layers && s == SPARK_STATUS_OK; ++l)
	{
		NsigLayer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{ "input_layernorm.weight", st->hidden, &w->in_norm },
			{ "post_attention_layernorm.weight", st->hidden, &w->post_norm },
			{ "self_attn.q_proj.weight", (uint64_t)st->q_width * st->hidden, &w->q },
			{ "self_attn.k_proj.weight", (uint64_t)st->kv_width * st->hidden, &w->k },
			{ "self_attn.v_proj.weight", (uint64_t)st->kv_width * st->hidden, &w->v },
			{ "self_attn.o_proj.weight", (uint64_t)st->hidden * st->q_width, &w->o },
			{ "mlp.gate_proj.weight", (uint64_t)st->inter * st->hidden, &w->gate },
			{ "mlp.up_proj.weight", (uint64_t)st->inter * st->hidden, &w->up },
			{ "mlp.down_proj.weight", (uint64_t)st->hidden * st->inter, &w->down },
		};
		s = DsparkLoadPrefixedBf16Table(
			st->pack, &doc, base, "nemotron sigma", "encoder.layers.%u.%s", l, ts, 9u);
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static size_t NsigCarveDev(NsigState *st, uint8_t *base)
{
	NsigForward *f = &st->fwd;
	const size_t blk = st->block_size, he = blk * st->hidden, ie = blk * st->inter;
	const size_t qe = blk * st->q_width, kve = blk * st->kv_width, ee = blk * st->embed_dim;
	size_t off = 0u;
	NS_B(st->kv_slab, (size_t)st->seq_count * st->seq_kv_elems);
	NS_B(f->dev_toks, blk);
	NS_B(f->dev_pos, blk);
	NS_B(f->dev_spos, blk);
	NS_B(f->dev_argmax, blk);
	NS_B(f->z, ee);
	NS_B(f->cond_mean, ee);
	NS_B(f->logits, blk * st->vocab);
	NS_B(f->h, he);
	NS_B(f->x, he);
	NS_B(f->y, he);
	NS_B(f->proj, he);
	NS_B(f->mlp, he);
	NS_B(f->q, qe);
	NS_B(f->att, qe);
	NS_B(f->k, kve);
	NS_B(f->v, kve);
	NS_B(f->gate, ie);
	NS_B(f->up, ie);
	NS_B(f->act, ie);
	return off;
}

static SparkStatus NsigSetupScratch(NsigState *st)
{
	int32_t mps = 0;
	const size_t dev_b = NsigCarveDev(st, 0);
	if (!DSPARK_HOST(st->fwd.host_u32, (size_t)st->block_size * 3u) ||
			SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
			SparkGpuMalloc((void **)&st->dev_slab, dev_b) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	(void)NsigCarveDev(st, st->dev_slab);
	for (uint32_t i = 0u; i < st->seq_count; ++i)
	{
		st->seqs[i].committed_tokens = st->tokens_slab + (uint64_t)i * st->seq_cap;
		st->seqs[i].kv_cache = st->kv_slab + (uint64_t)i * st->seq_kv_elems;
	}
	st->mps = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static NsigSequence *NsigClaimSeq(NsigState *st, uint64_t id)
{
	NsigSequence *empty = 0, *oldest = 0;
	for (uint32_t i = 0u; i < st->seq_count; ++i)
	{
		NsigSequence *s = &st->seqs[i];
		if (s->live && s->id == id)
		{
			s->last_used = ++st->clock;
			return s;
		}
		if (!s->live && !empty) empty = s;
		if (!oldest || s->last_used < oldest->last_used) oldest = s;
	}
	NsigSequence *slot = empty ? empty : oldest;
	*slot = (NsigSequence){
		.id = id, .last_used = ++st->clock, .live = 1u,
		.committed_tokens = slot->committed_tokens, .kv_cache = slot->kv_cache
	};
	return slot;
}


static SparkStatus NsigRunLayerAttn(NsigState *st, NsigSequence *seq, uint32_t l, const NsigEncStep *ep)
{
	NsigForward *f = &st->fwd;
	const NsigLayer *w = &st->layers[l];
	uint16_t *pk = seq->kv_cache + (uint64_t)(2u * l) * st->layer_kv_elems;
	const uint64_t kv_off = (uint64_t)ep->ctx_len * st->kv_width;
	uint16_t *bk = ep->write_cache ? (pk + kv_off) : f->k;
	uint16_t *bv = ep->write_cache ? (pk + st->layer_kv_elems + kv_off) : f->v;
	const uint16_t *ck = ep->ctx_len ? pk : 0, *cv = ep->ctx_len ? (pk + st->layer_kv_elems) : 0;
	SparkStatus s = SPARK_STATUS_OK;
	NS_LIN(s, w->q, f->x, f->q, ep->rows, st->hidden, st->q_width);
	NS_LIN(s, w->k, f->x, bk, ep->rows, st->hidden, st->kv_width);
	NS_LIN(s, w->v, f->x, bv, ep->rows, st->hidden, st->kv_width);
	if (s != SPARK_STATUS_OK) return s;
	if (!NS_SKL(rope_llama4_q_128, st->heads, ep->rows, f->q, st->inv_freq, f->dev_pos, f->dev_spos,
			f->q, ep->rows, st->heads, st->attn_scale, st->llama4_beta, st->orig_max_pos) ||
			!NS_SKL(rope_k_128, st->kv_heads, ep->rows, bk, st->inv_freq, f->dev_pos, bk,
			ep->rows, st->kv_heads, st->attn_scale) ||
			!NS_SKL(block_attn_128, st->heads, ep->rows, f->q, ck, cv, bk, bv, f->att,
			ep->ctx_len, ep->rows, st->heads, st->kv_heads, ep->is_causal ? 1u : 0u, st->softmax_scale))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return DsparkGemm(w->o, f->att, f->proj, ep->rows, st->q_width, st->hidden, st->mps, st->stream);
}

static SparkStatus NsigRunLayerMlp(NsigState *st, uint32_t l, uint32_t rows)
{
	NsigForward *f = &st->fwd;
	const NsigLayer *w = &st->layers[l];
	if (DsparkLaunchResidualRmsBf16(true, f->h, f->proj, w->post_norm,
			f->h, f->x, rows, st->hidden, st->eps, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus s = SPARK_STATUS_OK;
	NS_LIN(s, w->gate, f->x, f->gate, rows, st->hidden, st->inter);
	NS_LIN(s, w->up, f->x, f->up, rows, st->hidden, st->inter);
	if (s != SPARK_STATUS_OK) return s;
	if (DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->mps, rows * st->inter, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	NS_LIN(s, w->down, f->act, f->mlp, rows, st->inter, st->hidden);
	if (s != SPARK_STATUS_OK) return s;
	const bool next = (l + 1u < st->num_layers);
	if (DsparkLaunchResidualRmsBf16(true, f->h, f->mlp, next ? st->layers[l + 1u].in_norm : st->final_norm,
			f->h, next ? f->x : f->y, rows, st->hidden, st->eps, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus NsigRunEncoder(NsigState *st, NsigSequence *seq, const NsigEncStep *ep)
{
	if (DsparkLaunchRmsBf16(true, st->fwd.h, st->layers[0].in_norm, st->fwd.x,
			ep->rows, st->hidden, st->eps, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus s = SPARK_STATUS_OK;
	for (uint32_t l = 0u; l < st->num_layers && s == SPARK_STATUS_OK; ++l)
	{
		s = NsigRunLayerAttn(st, seq, l, ep);
		if (s == SPARK_STATUS_OK) s = NsigRunLayerMlp(st, l, ep->rows);
	}
	return s;
}

static SparkStatus NsigEncodeChunk(NsigState *st, NsigSequence *seq, const uint32_t *toks, uint32_t part)
{
	NsigForward *f = &st->fwd;
	const uint32_t base = seq->context_len;
	const size_t part_b = (size_t)part * sizeof(uint32_t);
	uint32_t *h_tok = f->host_u32, *h_pos = f->host_u32 + st->block_size;
	for (uint32_t i = 0u; i < part; ++i)
	{
		h_tok[i] = toks[i];
		h_pos[i] = base + i;
	}
	SparkStatus s = NsigPut(st, f->dev_toks, h_tok, part_b);
	if (s == SPARK_STATUS_OK) s = NsigPut(st, f->dev_pos, h_pos, part_b);
	if (s == SPARK_STATUS_OK) s = NsigPut(st, f->dev_spos, h_pos, part_b);
	if (s != SPARK_STATUS_OK) return DsparkSettle(st->stream, s);
	if (!NS_SKL(embed_tokens_256, part, 1u, st->embed_tokens, f->dev_toks, f->h, part, st->hidden, st->vocab))
		return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
	const NsigEncStep ep = { part, base, true, true };
	s = NsigRunEncoder(st, seq, &ep);
	if (s != SPARK_STATUS_OK) return DsparkSettle(st->stream, s);
	if (SparkGpuStreamSynchronize(st->stream) != SPARK_GPU_SUCCESS) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	memcpy(seq->committed_tokens + base, toks, part_b);
	seq->context_len = base + part;
	return SPARK_STATUS_OK;
}

static SparkStatus NsigEncodeClean(NsigState *st, NsigSequence *seq, const uint32_t *tokens, uint32_t count)
{
	if (!count) return SPARK_STATUS_OK;
	if (count > st->seq_cap || seq->context_len > st->seq_cap - count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (uint32_t done = 0u; done < count; )
	{
		const uint32_t part = (count - done) < st->block_size ? (count - done) : st->block_size;
		const SparkStatus s = NsigEncodeChunk(st, seq, tokens + done, part);
		if (s != SPARK_STATUS_OK) return s;
		done += part;
	}
	return SPARK_STATUS_OK;
}

static float NsigGammaAt(const NsigState *st, uint32_t step)
{
	const double g1 = st->gamma_1;
	return (float)(g1 + (st->gamma_0 - g1) * step / st->native_nfe);
}

static SparkStatus NsigRunDenoiseStep(NsigState *st, NsigSequence *seq,
	uint64_t seed, uint32_t step, uint32_t blk_idx)
{
	NsigForward *f = &st->fwd;
	const uint32_t blk = st->block_size, z_elems = blk * st->embed_dim;
	const uint32_t sc = (!st->is_phased_dmd && st->use_selfcond && step > 0u) ? 1u : 0u;
	const uint32_t tm = st->disable_time ? 0u : 1u;
	const float gamma_t = NsigGammaAt(st, step);
	if (!NS_SKL(cond_input_256, (st->hidden + 255u) / 256u, blk, f->z, sc ? f->cond_mean : 0, st->w_in,
			sc ? st->w_sc : 0, tm ? st->w_gamma : 0, f->h, blk, st->hidden, st->embed_dim, sc, tm, gamma_t))
		return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
	const NsigEncStep ep = { blk, seq->context_len, false, false };
	SparkStatus s = NsigRunEncoder(st, seq, &ep);
	if (s == SPARK_STATUS_OK)
		s = DsparkGemmF32(st->diff_head, f->y, f->logits, blk, st->hidden, st->vocab, st->mps, st->stream);
	if (s != SPARK_STATUS_OK) return DsparkSettle(st->stream, s);
	if (!st->disable_prior && !NS_SKL(diffusion_prior_256, (st->vocab + 255u) / 256u, blk,
			f->logits, f->z, st->emb_matrix, blk, st->vocab, st->embed_dim, gamma_t))
		return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
	if (!NS_SKL(softmax_embed_argmax_256, blk, 1u, f->logits, st->emb_matrix, f->cond_mean,
			f->dev_argmax, blk, st->vocab, 1u))
		return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
	if (step + 1u < st->native_nfe && !NS_SKL(fresh_x0_step_256, (z_elems + 255u) / 256u, 1u,
			f->z, f->cond_mean, f->z, z_elems, 1u, seed, step + 1u, blk_idx,
			gamma_t, NsigGammaAt(st, step + 1u), 1.0f))
		return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus NsigRunBlockDraft(NsigState *st, NsigSequence *seq, uint64_t seed, uint32_t *draft_out)
{
	NsigForward *f = &st->fwd;
	const uint32_t blk = st->block_size, z_elems = blk * st->embed_dim, blk_idx = seq->block_counter++;
	const size_t blk_b = (size_t)blk * sizeof(uint32_t);
	uint32_t *h_pos = f->host_u32 + blk;
	for (uint32_t i = 0u; i < blk; ++i) h_pos[i] = seq->context_len + i;
	SparkStatus s = NsigPut(st, f->dev_pos, h_pos, blk_b);
	if (s == SPARK_STATUS_OK) s = NsigPut(st, f->dev_spos, h_pos, blk_b);
	if (s != SPARK_STATUS_OK) return DsparkSettle(st->stream, s);
	if (!NS_SKL(fresh_x0_step_256, (z_elems + 255u) / 256u, 1u, 0, 0, f->z, z_elems, 0u, seed, 0u, blk_idx,
			0.0f, 0.0f, 1.0f))
		return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
	for (uint32_t step = 0u; step < st->native_nfe; ++step)
	{
		s = NsigRunDenoiseStep(st, seq, seed, step, blk_idx);
		if (s != SPARK_STATUS_OK) return s;
	}
	s = NsigGetSync(st, f->host_u32, f->dev_argmax, blk_b);
	if (s == SPARK_STATUS_OK) memcpy(draft_out, f->host_u32, blk_b);
	return s;
}

static SparkStatus NsigRunArArgmax(NsigState *st, const uint16_t *hidden_rows, uint32_t rows, uint32_t *pred_out)
{
	NsigForward *f = &st->fwd;
	if (!st->has_ar_head || !st->ar_head) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	SparkStatus s = DsparkGemmF32(st->ar_head, hidden_rows, f->logits, rows, st->hidden, st->vocab, st->mps, st->stream);
	if (s != SPARK_STATUS_OK) return DsparkSettle(st->stream, s);
	if (!NS_SKL(softmax_embed_argmax_256, rows, 1u, f->logits, 0, 0, f->dev_argmax, rows, st->vocab, 0u))
		return DsparkSettle(st->stream, SPARK_STATUS_INTERNAL_ERROR);
	const size_t rows_b = (size_t)rows * sizeof(uint32_t);
	s = NsigGetSync(st, f->host_u32, f->dev_argmax, rows_b);
	if (s == SPARK_STATUS_OK) memcpy(pred_out, f->host_u32, rows_b);
	return s;
}

static SparkStatus NsigSyncPrefix(NsigState *st, NsigSequence *seq, const uint32_t *tokens, uint32_t len)
{
	uint32_t common = 0u;
	const uint32_t limit = seq->context_len < len ? seq->context_len : len;
	while (common < limit && seq->committed_tokens[common] == tokens[common]) ++common;
	if (common < seq->context_len) NsigSeqTrim(seq, common);
	return common < len ? NsigEncodeClean(st, seq, tokens + common, len - common) : SPARK_STATUS_OK;
}

static SparkStatus nsig_close(void *opaque)
{
	NsigState *st = opaque;
	if (!st) return SPARK_STATUS_OK;
	void *dbufs[2] = { st->inv_freq, st->dev_slab }, *hbufs[1] = { st->fwd.host_u32 };
	free(st->host_slab);
	st->host_slab = 0;
	return SparkDraftStageClose(st, st->stream, 0, 0, dbufs, 2u, hbufs, 1u, st->pack, 0, 0);
}

static SparkStatus nsig_init(void *opaque, const SparkDrafterModuleLane *lane)
{
	NsigState *st = opaque;
	SparkStatus s = NsigLoadWeights(st, lane->pack_path, lane->context_bytes);
	if (s == SPARK_STATUS_OK) s = NsigSetupScratch(st);
	return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s;
}

static uint32_t NsigCapCb(const void *opaque) { return ((const NsigState *)opaque)->seq_count; }

static SparkStatus nsig_open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	NsigState *st = calloc(1u, sizeof(*st));
	return DsparkDrafterOpen(lane, UINT64_C(1) << 20,
		"lane %s has a context cap below the Nemotron-Sigma minimum",
		"lane %s: the pack %s is not a Nemotron-Labs-Sigma pack this module reads",
		true, state_out, bind, st, st ? &st->pack : 0, st ? &st->stream : 0,
		nsig_close, nsig_init, NsigCapCb);
}

static SparkStatus NsigIngest(void *opaque, const SparkTapStreamReaderFrame *fr)
{
	NsigState *st = opaque;
	if (!st || !fr) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!fr->header.row_count || !fr->tokens) return SPARK_STATUS_OK;
	if (fr->header.row_count > st->seq_cap || fr->header.first_position > st->seq_cap - fr->header.row_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	NsigSequence *seq = NsigClaimSeq(st, fr->header.sequence_id);
	const bool gen_changed = seq->context_len != 0u &&
		(seq->control_generation != fr->header.control_generation || seq->request_id != fr->header.request_id);
	if (fr->header.first_position == 0u || gen_changed) NsigSeqTrim(seq, 0u);
	else if (fr->header.first_position < seq->context_len) NsigSeqTrim(seq, (uint32_t)fr->header.first_position);
	seq->control_generation = fr->header.control_generation;
	seq->request_id = fr->header.request_id;
	return fr->header.first_position == seq->context_len
		? NsigEncodeClean(st, seq, fr->tokens, fr->header.row_count) : SPARK_STATUS_OK;
}

static SparkStatus NsigPropose(void *opaque, const SparkDraftServerRequest *req,
	SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	NsigState *st = opaque;
	SparkDraftProposePlan plan;
	uint32_t draft_toks[NSIG_MAX_BLOCK];
	float scores[NSIG_MAX_BLOCK];
	if (!st || !req || !nodes || !count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus s = SparkDraftPlanInit(req, cap, 0u, &plan, count);
	if (s != SPARK_STATUS_OK) return s;
	SparkDraftPlanFinish(st->block_size, &plan);
	if (req->position > st->seq_cap || req->position > UINT32_MAX - st->block_size)
		return SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT;
	if (req->position && (!req->committed_token_ids || req->committed_token_count < req->position))
		return SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT;
	NsigSequence *seq = NsigClaimSeq(st, req->sequence_id);
	s = NsigSyncPrefix(st, seq, req->committed_token_ids, (uint32_t)req->position);
	if (s == SPARK_STATUS_OK) s = NsigRunBlockDraft(st, seq, req->sampling.seed, draft_toks);
	if (s != SPARK_STATUS_OK) return s;
	for (uint32_t i = 0u; i < plan.drafts; ++i) scores[i] = 1.0f;
	*count = SparkDraftTreePackBranches(req->anchor_token_id, plan.source, draft_toks, scores,
		0, 0u, plan.drafts, plan.requested, plan.limit, SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(nsig, "nemotron-sigma", nsig_open, NsigIngest, NsigPropose, nsig_close)

static SparkStatus NsigVerifyArDraft(NsigState *st, NsigSequence *seq,
	const NsigSpecArgs *a, const uint32_t *draft_toks, uint32_t next_ar)
{
	uint32_t ar_preds[NSIG_MAX_BLOCK], k = 0u;
	SparkStatus s = NsigEncodeClean(st, seq, draft_toks, st->block_size);
	if (s == SPARK_STATUS_OK) s = NsigRunArArgmax(st, st->fwd.y, st->block_size, ar_preds);
	if (s != SPARK_STATUS_OK) return s;
	while (k < st->block_size && draft_toks[k] == (k ? ar_preds[k - 1u] : next_ar)) ++k;
	NsigSeqTrim(seq, a->prompt_len + k);
	if (a->ar_out) memcpy(a->ar_out, ar_preds, (size_t)st->block_size * sizeof(uint32_t));
	if (a->accepted_out) *a->accepted_out = k;
	if (a->bonus_out) *a->bonus_out = k ? ar_preds[k - 1u] : next_ar;
	return SPARK_STATUS_OK;
}

static SparkStatus NsigSpecStep(NsigState *st, const NsigSpecArgs *a)
{
	uint32_t draft_toks[NSIG_MAX_BLOCK], next_ar = 0u;
	const uint64_t t0 = SparkMonotonicNs();
	const uint32_t prompt_len = a->prompt_len;
	const bool bad = !st || !a->prompt || !prompt_len ||
		(st->block_size > st->seq_cap || prompt_len > st->seq_cap - st->block_size);
	if (bad) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	NsigSequence *seq = NsigClaimSeq(st, a->seq_id);
	NsigSeqTrim(seq, 0u);
	SparkStatus s = NsigEncodeClean(st, seq, a->prompt, prompt_len);
	if (s == SPARK_STATUS_OK && st->has_ar_head)
	{
		const uint64_t last_off = (uint64_t)((prompt_len - 1u) % st->block_size) * st->hidden;
		s = NsigRunArArgmax(st, st->fwd.y + last_off, 1u, &next_ar);
	}
	if (s == SPARK_STATUS_OK) s = NsigRunBlockDraft(st, seq, a->seed, draft_toks);
	if (s != SPARK_STATUS_OK) return s;
	if (a->draft_out) memcpy(a->draft_out, draft_toks, (size_t)st->block_size * sizeof(uint32_t));
	if (st->has_ar_head) s = NsigVerifyArDraft(st, seq, a, draft_toks, next_ar);
	if (s != SPARK_STATUS_OK) return s;
	if (a->ns_out) *a->ns_out = SparkMonotonicNs() - t0;
	return SPARK_STATUS_OK;
}

#define NSIG_EXPORT_INFO_ABI() \
	__attribute__((visibility("default"))) SparkStatus spark_nemotron_sigma_info( \
		void *opaque, uint32_t *h, uint32_t *l, uint32_t *v, uint32_t *b, uint32_t *ar) \
	{ \
		const NsigState *st = opaque; \
		if (!st) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); \
		if (h) *h = st->hidden; \
		if (l) *l = st->num_layers; \
		if (v) *v = st->vocab; \
		if (b) *b = st->block_size; \
		if (ar) *ar = st->has_ar_head ? 1u : 0u; \
		return SPARK_STATUS_OK; \
	}

#define NSIG_EXPORT_STEP_ABI() \
	__attribute__((visibility("default"))) SparkStatus spark_nemotron_sigma_speculative_step( \
		void *opaque, uint64_t id, const uint32_t *pr, uint32_t pl, uint64_t sd, \
		uint32_t *dr, uint32_t *ar, uint32_t *ac, uint32_t *bn, uint64_t *ns) \
	{ \
		const NsigSpecArgs a = { id, pr, pl, sd, dr, ar, ac, bn, ns }; \
		return NsigSpecStep(opaque, &a); \
	}

NSIG_EXPORT_INFO_ABI()
NSIG_EXPORT_STEP_ABI()
