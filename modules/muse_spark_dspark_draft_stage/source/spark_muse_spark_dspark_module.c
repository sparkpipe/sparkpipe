#include "inference/runner/draft_stage.h"

#define MSDS_HIDDEN 8192u
#define MSDS_TAPS 5u
#define MSDS_TAP_WIDTH (MSDS_TAPS * MSDS_HIDDEN)
#define MSDS_LAYERS 5u
#define MSDS_HEADS 128u
#define MSDS_KV_HEADS 16u
#define MSDS_HEAD_DIM 64u
#define MSDS_HALF (MSDS_HEAD_DIM / 2u)
#define MSDS_Q_WIDTH (MSDS_HEADS * MSDS_HEAD_DIM)
#define MSDS_KV_WIDTH (MSDS_KV_HEADS * MSDS_HEAD_DIM)
#define MSDS_MLP 16384u
#define MSDS_BLOCK 7u
#define MSDS_SLIDING 2048u
#define MSDS_WINDOW 2048u
#define MSDS_COLUMNS (MSDS_WINDOW + MSDS_BLOCK)
#define MSDS_VOCAB 202048u
#define MSDS_MARKOV 512u
#define MSDS_CANDIDATES 1024u
#define MSDS_BRANCHES 4u
#define MSDS_BRANCH_LEN 4u
#define MSDS_INGEST_ROWS 256u
#define MSDS_SPLIT_KEYS 256u
#define MSDS_SPLITS ((MSDS_WINDOW + MSDS_SPLIT_KEYS - 1u) / MSDS_SPLIT_KEYS)
#define MSDS_Q_GROUPS ((MSDS_HEADS / MSDS_KV_HEADS) / 4u)
#define MSDS_SEQUENCES_MAX 256u
#define MSDS_LAYER_KV ((uint64_t)MSDS_KV_HEADS * MSDS_COLUMNS * MSDS_HEAD_DIM)
#define MSDS_SEQUENCE_ELEMENTS (2u * MSDS_LAYERS * MSDS_LAYER_KV)
#define MSDS_SEQUENCE_BYTES (MSDS_SEQUENCE_ELEMENTS * sizeof(uint16_t))
#define MSDS_ATTN_SCALE 0.6841258107984375f
#define MSDS_OUTPUT_MULT 0.17677669529663687f
#define MSDS_RES_TEMP 0.3
#define MSDS_RES_EPS 1.0e-3

typedef struct MsDsLayer
{
	const uint16_t *pre_qkv_norm, *q, *k, *v, *o_gate, *o, *pre_ffn_norm, *post_ffn_norm, *gate, *up, *down;
	const uint16_t *add_attn_gate_raw, *add_ffn_gate_raw;
	float *attn_res_ab, *ffn_res_ab;
} MsDsLayer;

typedef struct MsDsDraft
{
	uint64_t seed; uint16_t *cache;
	uint32_t anchor, mask, position, start, block_at, masked, splits, top_k, drafts, positions[MSDS_BLOCK];
	float inverse_temperature, nucleus, scale;
	uint8_t valid[MSDS_WINDOW];
} MsDsDraft;

typedef struct MsDsPicks
{
	uint32_t tokens[MSDS_BLOCK], alt_tokens[MSDS_BLOCK], branch_fork[MSDS_BRANCHES], branch_len[MSDS_BRANCHES], branch_tokens[MSDS_BRANCHES][MSDS_BRANCH_LEN];
	float scores[MSDS_BLOCK], alt_scores[MSDS_BLOCK], branch_scores[MSDS_BRANCHES][MSDS_BRANCH_LEN];
} MsDsPicks;

typedef struct MsDsForward
{
	MsDsDraft *host_draft, *draft; MsDsPicks *host_picks, *picks;
	float *stream_f32, *partials, *markov_row;
	uint16_t *embed_bf16, *x, *q, *q_roped, *k, *v, *o_gate, *attended, *projected, *gate, *up, *act, *mlp, *y, *logits;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *candidates;
} MsDsForward;

typedef struct MsDsState
{
	SparkWeightdLazyPack *pack; SparkGpuStream stream;
	uint32_t multiprocessors, mask_token;
	float rms_eps, post_eps, softcap, *rope_inverse, *features_raw, *res_ab_pool;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *markov_w1, *markov_w2, *conf_w, *conf_b;
	const int64_t *d2t;
	MsDsLayer layers[MSDS_LAYERS]; MsDsForward forward; SparkDrafterGraphCache graphs;
	uint16_t *host_taps, *taps, *features, *ctx_normed, *keys_raw, *values_raw, *caches;
	uint32_t *host_positions, *positions;
	DsparkRingPool ring; uint64_t frames, rows;
} MsDsState;

static float MsDsBf16ToF32(uint16_t bits)
{
	const uint32_t u = ((uint32_t)bits) << 16u;
	float v = 0.0f; memcpy(&v, &u, sizeof(v));
	return v;
}

static SparkStatus MsDsPrecomputeGate(const uint16_t *dev_gate, float *dev_ab, SparkGpuStream sm)
{
	uint16_t *h_raw = (uint16_t *)malloc(MSDS_HIDDEN * sizeof(uint16_t));
	float *h_ab = (float *)malloc(2u * MSDS_HIDDEN * sizeof(float));
	if ( !h_raw || !h_ab ) { free(h_raw); free(h_ab); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	SparkGpuError err = SparkGpuMemcpyAsync(h_raw, dev_gate, MSDS_HIDDEN * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_HOST, sm);
	if ( err == SPARK_GPU_SUCCESS ) err = SparkGpuStreamSynchronize(sm);
	if ( err == SPARK_GPU_SUCCESS )
	{
		for ( uint32_t i = 0u; i < MSDS_HIDDEN; i++ )
		{
			const double w = (double)MsDsBf16ToF32(h_raw[i]) / MSDS_RES_TEMP;
			const double beta = 1.0 / (1.0 + exp(-w));
			const double one_m_beta = 1.0 / (1.0 + exp(w));
			const double sq = one_m_beta * (1.0 + beta);
			h_ab[i] = (float)sqrt(sq > MSDS_RES_EPS ? sq : MSDS_RES_EPS);
			h_ab[MSDS_HIDDEN + i] = (float)beta;
		}
		err = SparkGpuMemcpyAsync(dev_ab, h_ab, 2u * MSDS_HIDDEN * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE, sm);
		if ( err == SPARK_GPU_SUCCESS ) err = SparkGpuStreamSynchronize(sm);
	}
	free(h_raw); free(h_ab);
	if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus MsDsShape(MsDsState *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config"), ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const DsparkExpectedU64 exp[] = {
		{ckpt, "hidden_size", MSDS_HIDDEN}, {ckpt, "intermediate_size", MSDS_MLP}, {ckpt, "num_hidden_layers", MSDS_LAYERS},
		{ckpt, "num_attention_heads", MSDS_HEADS}, {ckpt, "num_key_value_heads", MSDS_KV_HEADS}, {ckpt, "head_dim", MSDS_HEAD_DIM},
		{ckpt, "sliding_window", MSDS_SLIDING}, {ckpt, "vocab_size", MSDS_VOCAB}, {ckpt, "draft_vocab_size", MSDS_VOCAB},
		{ckpt, "block_size", MSDS_BLOCK}, {ckpt, "markov_rank", MSDS_MARKOV},
	};
	const DsparkExpectedBool fl[] = {
		{ckpt, "norm_zero_centered_gamma", true}, {ckpt, "use_attn_o_gate", true}, {ckpt, "use_attn_o_norm", true},
		{ckpt, "use_qk_norm", true}, {ckpt, "use_residual_gate", true}, {ckpt, "sample_from_anchor", true},
	};
	float theta = 0.0f;
	SparkStatus s = DsparkCheckU64Table(doc, "muse spark dspark", exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
	if ( s == SPARK_STATUS_OK ) s = DsparkCheckBoolTable(doc, "muse spark dspark", fl, (uint32_t)(sizeof(fl) / sizeof(fl[0])));
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DsparkMember(doc, ckpt, "target_layer_ids") < 0 || SparkJsonGetArrayElementCount(doc, DsparkMember(doc, ckpt, "target_layer_ids")) != MSDS_TAPS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	s = DsparkGetU32Bound(doc, ckpt, "mask_token_id", MSDS_VOCAB, &st->mask_token);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->rms_eps, false);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, ckpt, "rms_post_norm_eps", &st->post_eps, false);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, ckpt, "output_soft_cap_temp", &st->softcap, true);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, ckpt, "rope_theta", &theta, true);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( !DSPARK_DEVICE(st->rope_inverse, MSDS_HALF) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(st->rope_inverse, MSDS_HALF, MSDS_HEAD_DIM, theta, st->stream);
}

static SparkStatus MsDsWeights(MsDsState *st, const char *path)
{
	SparkJsonDocument doc; uint64_t base = 0u; SparkStatus s; memset(&doc, 0, sizeof(doc));
	s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK ) s = MsDsShape(st, &doc);
	if ( s == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{"fc.weight", (uint64_t)MSDS_HIDDEN * MSDS_TAP_WIDTH, &st->fc}, {"hidden_norm.weight", MSDS_HIDDEN, &st->hidden_norm},
			{"norm.weight", MSDS_HIDDEN, &st->norm}, {"target.embed", (uint64_t)MSDS_VOCAB * MSDS_HIDDEN, &st->embed},
			{"lm_head.weight", (uint64_t)MSDS_VOCAB * MSDS_HIDDEN, &st->head},
			{"markov_head.markov_w1.weight", (uint64_t)MSDS_VOCAB * MSDS_MARKOV, &st->markov_w1},
			{"markov_head.markov_w2.weight", (uint64_t)MSDS_VOCAB * MSDS_MARKOV, &st->markov_w2},
			{"confidence_head.proj.weight", (uint64_t)MSDS_HIDDEN + MSDS_MARKOV, &st->conf_w},
			{"confidence_head.proj.bias", 1u, &st->conf_b},
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "muse spark dspark", plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
		if ( s == SPARK_STATUS_OK )
		{
			const void *d2t = 0;
			s = DsparkTensorBytes(st->pack, &doc, base, "muse spark dspark", "d2t", (uint64_t)MSDS_VOCAB * sizeof(int64_t), &d2t);
			if ( s == SPARK_STATUS_OK ) st->d2t = (const int64_t *)d2t;
		}
	}
	if ( s == SPARK_STATUS_OK && !DSPARK_DEVICE(st->res_ab_pool, (uint64_t)MSDS_LAYERS * 4u * MSDS_HIDDEN) )
		s = SPARK_STATUS_CAPACITY_EXCEEDED;
	for ( uint32_t l = 0u; l < MSDS_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		MsDsLayer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{"self_attn.pre_qkv_proj_norm.weight", MSDS_HIDDEN, &w->pre_qkv_norm},
			{"self_attn.q_proj.weight", (uint64_t)MSDS_Q_WIDTH * MSDS_HIDDEN, &w->q},
			{"self_attn.k_proj.weight", (uint64_t)MSDS_KV_WIDTH * MSDS_HIDDEN, &w->k},
			{"self_attn.v_proj.weight", (uint64_t)MSDS_KV_WIDTH * MSDS_HIDDEN, &w->v},
			{"self_attn.o_gate_proj.weight", (uint64_t)MSDS_Q_WIDTH * MSDS_HIDDEN, &w->o_gate},
			{"self_attn.o_proj.weight", (uint64_t)MSDS_HIDDEN * MSDS_Q_WIDTH, &w->o},
			{"pre_ffn_norm.weight", MSDS_HIDDEN, &w->pre_ffn_norm},
			{"post_ffn_norm.weight", MSDS_HIDDEN, &w->post_ffn_norm},
			{"feed_forward.gate_proj.weight", (uint64_t)MSDS_MLP * MSDS_HIDDEN, &w->gate},
			{"feed_forward.up_proj.weight", (uint64_t)MSDS_MLP * MSDS_HIDDEN, &w->up},
			{"feed_forward.down_proj.weight", (uint64_t)MSDS_HIDDEN * MSDS_MLP, &w->down},
			{"add_attn.gate", MSDS_HIDDEN, &w->add_attn_gate_raw},
			{"add_ffn.gate", MSDS_HIDDEN, &w->add_ffn_gate_raw},
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, &doc, base, "muse spark dspark", "layers.%u.%s", l, ts, (uint32_t)(sizeof(ts) / sizeof(ts[0])));
		w->attn_res_ab = st->res_ab_pool + (uint64_t)(4u * l) * MSDS_HIDDEN;
		w->ffn_res_ab = st->res_ab_pool + (uint64_t)(4u * l + 2u) * MSDS_HIDDEN;
		if ( s == SPARK_STATUS_OK ) s = MsDsPrecomputeGate(w->add_attn_gate_raw, w->attn_res_ab, st->stream);
		if ( s == SPARK_STATUS_OK ) s = MsDsPrecomputeGate(w->add_ffn_gate_raw, w->ffn_res_ab, st->stream);
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus MsDsScratch(MsDsState *st, uint64_t ctx_b)
{
	MsDsForward *f = &st->forward; int mps = 0;
	if ( !DsparkRingPoolInit(&st->ring, MSDS_WINDOW, MSDS_SEQUENCES_MAX, ctx_b, MSDS_SEQUENCE_ELEMENTS, &st->caches) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_taps, (size_t)MSDS_INGEST_ROWS * MSDS_TAP_WIDTH) || !DSPARK_HOST(st->host_positions, MSDS_INGEST_ROWS) || !DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)MSDS_INGEST_ROWS * MSDS_TAP_WIDTH) || !DSPARK_DEVICE(st->positions, MSDS_INGEST_ROWS) || !DSPARK_DEVICE(st->features_raw, (uint64_t)MSDS_INGEST_ROWS * MSDS_HIDDEN) ||
		!DSPARK_DEVICE(st->features, (uint64_t)MSDS_INGEST_ROWS * MSDS_HIDDEN) || !DSPARK_DEVICE(st->ctx_normed, (uint64_t)MSDS_INGEST_ROWS * MSDS_HIDDEN) ||
		!DSPARK_DEVICE(st->keys_raw, (uint64_t)MSDS_INGEST_ROWS * MSDS_KV_WIDTH) || !DSPARK_DEVICE(st->values_raw, (uint64_t)MSDS_INGEST_ROWS * MSDS_KV_WIDTH) ||
		!DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) || !DSPARK_DEVICE(f->embed_bf16, MSDS_BLOCK * MSDS_HIDDEN) || !DSPARK_DEVICE(f->stream_f32, MSDS_BLOCK * MSDS_HIDDEN) ||
		!DSPARK_DEVICE(f->x, MSDS_BLOCK * MSDS_HIDDEN) || !DSPARK_DEVICE(f->q, MSDS_BLOCK * MSDS_Q_WIDTH) || !DSPARK_DEVICE(f->q_roped, MSDS_BLOCK * MSDS_Q_WIDTH) ||
		!DSPARK_DEVICE(f->k, MSDS_BLOCK * MSDS_KV_WIDTH) || !DSPARK_DEVICE(f->v, MSDS_BLOCK * MSDS_KV_WIDTH) || !DSPARK_DEVICE(f->o_gate, MSDS_BLOCK * MSDS_Q_WIDTH) ||
		!DSPARK_DEVICE(f->partials, (uint64_t)MSDS_HEADS * MSDS_SPLITS * MSDS_BLOCK * (MSDS_HEAD_DIM + 2u)) || !DSPARK_DEVICE(f->attended, MSDS_BLOCK * MSDS_Q_WIDTH) ||
		!DSPARK_DEVICE(f->projected, MSDS_BLOCK * MSDS_HIDDEN) || !DSPARK_DEVICE(f->gate, (uint64_t)MSDS_BLOCK * MSDS_MLP) || !DSPARK_DEVICE(f->up, (uint64_t)MSDS_BLOCK * MSDS_MLP) ||
		!DSPARK_DEVICE(f->act, (uint64_t)MSDS_BLOCK * MSDS_MLP) || !DSPARK_DEVICE(f->mlp, MSDS_BLOCK * MSDS_HIDDEN) || !DSPARK_DEVICE(f->y, MSDS_BLOCK * MSDS_HIDDEN) ||
		!DSPARK_DEVICE(f->logits, (uint64_t)MSDS_BLOCK * MSDS_VOCAB) || SparkDrafterTopkBf16Alloc(&f->topk_ws, MSDS_BLOCK) != SPARK_STATUS_OK ||
		!DSPARK_DEVICE(f->candidates, MSDS_BLOCK * MSDS_CANDIDATES) || !DSPARK_DEVICE(f->markov_row, MSDS_BRANCHES * MSDS_CANDIDATES) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->multiprocessors = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static SparkStatus MsDsIngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	MsDsState *st = (MsDsState *)ctx;
	SparkStatus s = DsparkGemmF32(st->fc, st->taps, st->features_raw, rows, MSDS_TAP_WIDTH, MSDS_HIDDEN, st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_centered_rms_256, rows, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(st->features_raw), DA_P(st->hidden_norm), DA_P(st->features), DA_U32(MSDS_HIDDEN), DA_U32(1u), DA_F32(st->rms_eps)) != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < MSDS_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_centered_rms_256, rows, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(st->features), DA_P(st->layers[l].pre_qkv_norm), DA_P(st->ctx_normed), DA_U32(MSDS_HIDDEN), DA_U32(0u), DA_F32(st->rms_eps)) != SPARK_GPU_SUCCESS )
			{ s = SPARK_STATUS_INTERNAL_ERROR; break; }
		s = DsparkGemm(st->layers[l].k, st->ctx_normed, st->keys_raw, rows, MSDS_HIDDEN, MSDS_KV_WIDTH, st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->layers[l].v, st->ctx_normed, st->values_raw, rows, MSDS_HIDDEN, MSDS_KV_WIDTH, st->multiprocessors, st->stream);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_qk_norm_rope_inter_64, rows * MSDS_KV_HEADS, 1u, MSDS_HEAD_DIM, 0u, st->stream, DA_P(st->keys_raw), DA_P(st->rope_inverse), DA_P(st->positions), DA_P(0), DA_P(seq->cache + (uint64_t)(2u * l) * MSDS_LAYER_KV), DA_P(0), DA_P(0), DA_U64(0ull), DA_U32(MSDS_KV_HEADS), DA_U32(MSDS_WINDOW), DA_U32(MSDS_COLUMNS), DA_U32(1u), DA_F32(st->rms_eps)) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(MSDS_KV_WIDTH, MSDS_HEAD_DIM, MSDS_WINDOW, MSDS_COLUMNS, st->values_raw, st->positions, (const uint64_t *)0, (const uint32_t *)0, 0ull, seq->cache + (uint64_t)(2u * l + 1u) * MSDS_LAYER_KV, rows, st->stream) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static SparkStatus MsDsIngest(void *o, const SparkTapStreamReaderFrame *fr)
{ MsDsState *st = (MsDsState *)o; return DsparkRingIngestFrame(&st->ring, MSDS_TAPS, MSDS_HIDDEN, MSDS_INGEST_ROWS, fr, st->host_taps, st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, MsDsIngestRows, st); }

static SparkStatus MsDsPrepare(MsDsState *st, DsparkRingSequence *seq, uint32_t anchor, uint64_t pos, uint64_t chk, const SparkRowSampling *samp, uint32_t drafts, uint32_t *spl_out)
{
	MsDsDraft *d = st->forward.host_draft;
	if ( anchor >= MSDS_VOCAB || pos > UINT32_MAX - MSDS_BLOCK ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(d, 0, offsetof(MsDsDraft, valid));
	d->cache = seq->cache; d->anchor = anchor; d->mask = st->mask_token; d->position = (uint32_t)pos; d->drafts = drafts;
	for ( uint32_t r = 0u; r < MSDS_BLOCK; r++ ) d->positions[r] = (uint32_t)(pos + r);
	d->scale = (samp != 0 && samp->inverse_temperature > 0.0f) ? samp->inverse_temperature : 1.0f;
	if ( samp != 0 ) { d->seed = samp->seed; d->top_k = samp->top_k; d->inverse_temperature = samp->inverse_temperature; d->nucleus = samp->nucleus < 1.0f ? samp->nucleus : 0.0f; }
	DsparkRingSpan(MSDS_WINDOW, MSDS_BLOCK, MSDS_SLIDING, false, seq, chk, pos, &d->start, &d->block_at, &d->masked, d->valid, MSDS_WINDOW);
	const uint32_t spl = (d->block_at - d->start + MSDS_SPLIT_KEYS - 1u) / MSDS_SPLIT_KEYS;
	d->splits = spl;
	if ( spl_out != 0 ) *spl_out = spl;
	if ( SparkGpuMemcpyAsync(st->forward.draft, d, offsetof(MsDsDraft, valid) + MSDS_WINDOW, SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus MsDsRunForward(MsDsState *st, uint32_t layers, uint32_t splits)
{
	MsDsForward *f = &st->forward; const SparkGpuStream sm = st->stream;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint32_t eb_blks = ((MSDS_BLOCK * MSDS_HIDDEN) + 1023u) / 1024u;
	SparkStatus s = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedBf16(st->embed, &f->draft->anchor, &f->draft->mask, f->embed_bf16, MSDS_BLOCK, MSDS_HIDDEN, sm) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_embed_to_f32_256, eb_blks, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->embed_bf16), DA_P(f->stream_f32), DA_U32(MSDS_BLOCK * MSDS_HIDDEN)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; l++ )
	{
		const MsDsLayer *w = &st->layers[l]; const uint64_t ko = (uint64_t)(2u * l) * MSDS_LAYER_KV, vo = ko + MSDS_LAYER_KV;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_centered_rms_256, MSDS_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->stream_f32), DA_P(w->pre_qkv_norm), DA_P(f->x), DA_U32(MSDS_HIDDEN), DA_U32(1u), DA_F32(st->rms_eps)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->q, f->x, f->q, MSDS_BLOCK, MSDS_HIDDEN, MSDS_Q_WIDTH, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->k, f->x, f->k, MSDS_BLOCK, MSDS_HIDDEN, MSDS_KV_WIDTH, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->v, f->x, f->v, MSDS_BLOCK, MSDS_HIDDEN, MSDS_KV_WIDTH, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->o_gate, f->x, f->o_gate, MSDS_BLOCK, MSDS_HIDDEN, MSDS_Q_WIDTH, st->multiprocessors, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_qk_norm_rope_inter_64, MSDS_BLOCK * MSDS_HEADS, 1u, MSDS_HEAD_DIM, 0u, sm, DA_P(f->q), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(f->q_roped), DA_P(0), DA_P(cp), DA_P(&f->draft->block_at), DA_U64(0ull), DA_U32(MSDS_HEADS), DA_U32(MSDS_WINDOW), DA_U32(MSDS_COLUMNS), DA_U32(0u), DA_F32(st->rms_eps)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_qk_norm_rope_inter_64, MSDS_BLOCK * MSDS_KV_HEADS, 1u, MSDS_HEAD_DIM, 0u, sm, DA_P(f->k), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(0), DA_P(0), DA_P(cp), DA_P(&f->draft->block_at), DA_U64(ko), DA_U32(MSDS_KV_HEADS), DA_U32(MSDS_WINDOW), DA_U32(MSDS_COLUMNS), DA_U32(0u), DA_F32(st->rms_eps)) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(MSDS_KV_WIDTH, MSDS_HEAD_DIM, MSDS_WINDOW, MSDS_COLUMNS, f->v, (const uint32_t *)0, cp, &f->draft->block_at, vo, (uint16_t *)0, MSDS_BLOCK, sm) != SPARK_GPU_SUCCESS ||
			(splits != 0u && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_split_gqa64_ring_256, MSDS_KV_HEADS * MSDS_Q_GROUPS, splits, DSPARK_THREADS, 0u, sm, DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at), DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(0), DA_P(f->partials), DA_U64(ko), DA_U64(MSDS_LAYER_KV), DA_U32(MSDS_HEADS), DA_U32(MSDS_KV_HEADS), DA_U32(MSDS_Q_GROUPS), DA_U32(MSDS_BLOCK), DA_U32(MSDS_COLUMNS), DA_U32(MSDS_SPLIT_KEYS), DA_U32(MSDS_SPLITS), DA_F32(MSDS_ATTN_SCALE)) != SPARK_GPU_SUCCESS) ||
			DsparkLaunchAttentionMerge(MSDS_HEADS, MSDS_KV_HEADS, MSDS_BLOCK, MSDS_COLUMNS, MSDS_HEAD_DIM, MSDS_SPLITS, true, false, false, f->q_roped, (const uint16_t *)0, (const uint16_t *)0, ko, vo, cp, &f->draft->block_at, &f->draft->splits, MSDS_ATTN_SCALE, f->partials, f->attended, sm) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_onorm_gate_64, MSDS_BLOCK * MSDS_HEADS, 1u, MSDS_HEAD_DIM, 0u, sm, DA_P(f->attended), DA_P(f->o_gate), DA_U32(MSDS_HEADS), DA_F32(st->rms_eps)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->o, f->attended, f->projected, MSDS_BLOCK, MSDS_Q_WIDTH, MSDS_HIDDEN, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_post_res_256, MSDS_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->projected), DA_P(0), DA_P(w->attn_res_ab), DA_P(f->stream_f32), DA_U32(MSDS_HIDDEN), DA_F32(st->post_eps)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_centered_rms_256, MSDS_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->stream_f32), DA_P(w->pre_ffn_norm), DA_P(f->x), DA_U32(MSDS_HIDDEN), DA_U32(1u), DA_F32(st->rms_eps)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->gate, f->x, f->gate, MSDS_BLOCK, MSDS_HIDDEN, MSDS_MLP, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->up, f->x, f->up, MSDS_BLOCK, MSDS_HIDDEN, MSDS_MLP, st->multiprocessors, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors, MSDS_BLOCK * MSDS_MLP, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->down, f->act, f->mlp, MSDS_BLOCK, MSDS_MLP, MSDS_HIDDEN, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_post_res_256, MSDS_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->mlp), DA_P(w->post_ffn_norm), DA_P(w->ffn_res_ab), DA_P(f->stream_f32), DA_U32(MSDS_HIDDEN), DA_F32(st->post_eps)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( s == SPARK_STATUS_OK && layers == MSDS_LAYERS &&
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_centered_rms_256, MSDS_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->stream_f32), DA_P(st->norm), DA_P(f->y), DA_U32(MSDS_HIDDEN), DA_U32(1u), DA_F32(st->rms_eps)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return s != SPARK_STATUS_OK ? s : (SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus MsDsHeads(MsDsState *st, uint32_t bsteps, uint32_t tree_en)
{
	MsDsForward *f = &st->forward; const SparkGpuStream sm = st->stream;
	const float sc_div = MSDS_OUTPUT_MULT / st->softcap;
	SparkStatus s = DsparkGemm(st->head, f->y, f->logits, MSDS_BLOCK, MSDS_HIDDEN, MSDS_VOCAB, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK ) s = SparkDrafterTopkBf16Launch(f->logits, MSDS_BLOCK, MSDS_VOCAB, MSDS_CANDIDATES, &f->topk_ws, f->candidates, sm);
	if ( s != SPARK_STATUS_OK ) return s;
	for ( uint32_t step = 0u; step < MSDS_BLOCK; step++ )
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_markov_row_256, MSDS_CANDIDATES / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->anchor), DA_P(f->picks->tokens), DA_P(0), DA_P(f->candidates), DA_P(f->logits), DA_P(st->markov_w1), DA_P(st->markov_w2), DA_P(f->markov_row), DA_U32(step), DA_U32(MSDS_VOCAB), DA_U32(MSDS_MARKOV), DA_U32(MSDS_CANDIDATES), DA_U32(0u)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_softcap_f32_256, (MSDS_CANDIDATES + 1023u) / 1024u, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->markov_row), DA_U32(MSDS_CANDIDATES), DA_F32(sc_div), DA_F32(st->softcap)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_markov_pick_1024, 1u, 1u, DSPARK_PICK_THREADS, 0u, sm, DA_P(&f->draft->seed), DA_P(&f->draft->anchor), DA_P(&f->draft->position), DA_P(&f->draft->top_k), DA_P(&f->draft->inverse_temperature), DA_P(&f->draft->nucleus), DA_P(f->markov_row), DA_P(f->candidates), DA_P(st->d2t), DA_P(f->y), DA_P(st->markov_w1), DA_P(st->conf_w), DA_P(st->conf_b), DA_P(f->picks->tokens), DA_P(f->picks->scores), DA_P(f->picks->alt_tokens), DA_P(f->picks->alt_scores), DA_U32(step), DA_U32(MSDS_HIDDEN), DA_U32(MSDS_VOCAB), DA_U32(MSDS_MARKOV), DA_U32(MSDS_CANDIDATES)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( tree_en != 0u )
	{
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_select_32, 1u, 1u, DSPARK_WARP, 0u, sm, DA_P(&f->draft->drafts), DA_P(f->picks->tokens), DA_P(f->picks->alt_tokens), DA_P(f->picks->alt_scores), DA_P(f->picks->branch_fork), DA_P(f->picks->branch_len), DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0]), DA_U32(MSDS_BLOCK), DA_U32(MSDS_BRANCHES), DA_U32(MSDS_BRANCH_LEN), DA_F32(SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		for ( uint32_t off = 1u; off < bsteps; off++ )
			if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_row_256, MSDS_CANDIDATES / DSPARK_WARPS, MSDS_BRANCHES, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->drafts), DA_P(f->picks->branch_fork), DA_P(&f->picks->branch_tokens[0][0]), DA_P(f->candidates), DA_P(f->logits), DA_P(st->markov_w1), DA_P(st->markov_w2), DA_P(f->markov_row), DA_U32(off), DA_U32(MSDS_VOCAB), DA_U32(MSDS_MARKOV), DA_U32(MSDS_CANDIDATES), DA_U32(MSDS_BRANCH_LEN)) != SPARK_GPU_SUCCESS ||
				DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_softcap_f32_256, (MSDS_BRANCHES * MSDS_CANDIDATES + 1023u) / 1024u, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->markov_row), DA_U32(MSDS_BRANCHES * MSDS_CANDIDATES), DA_F32(sc_div), DA_F32(st->softcap)) != SPARK_GPU_SUCCESS ||
				DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_pick_1024, MSDS_BRANCHES, 1u, DSPARK_PICK_THREADS, 0u, sm, DA_P(&f->draft->drafts), DA_P(&f->draft->scale), DA_P(f->markov_row), DA_P(f->candidates), DA_P(st->d2t), DA_P(f->picks->branch_fork), DA_P(f->picks->branch_len), DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0]), DA_U32(off), DA_U32(MSDS_VOCAB), DA_U32(MSDS_CANDIDATES), DA_U32(MSDS_BRANCH_LEN)) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(MsDsPicks), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus MsDsClose(void *o)
{
	MsDsState *st = (MsDsState *)o; if ( st == 0 ) return SPARK_STATUS_OK;
	MsDsForward *f = &st->forward;
	void *bufs[] = { f->draft, f->picks, f->embed_bf16, f->stream_f32, f->x, f->q, f->q_roped, f->k, f->v, f->o_gate, f->partials, f->attended, f->projected, f->gate, f->up, f->act, f->mlp, f->y, f->logits, f->candidates, f->markov_row, st->caches, st->taps, st->positions, st->features_raw, st->features, st->ctx_normed, st->keys_raw, st->values_raw, st->rope_inverse, st->res_ab_pool };
	void *hbufs[] = { f->host_draft, f->host_picks, st->host_taps, st->host_positions };
	return SparkDraftStageClose(st, st->stream, &st->graphs, &f->topk_ws, bufs, (uint32_t)(sizeof(bufs) / sizeof(bufs[0])), hbufs, (uint32_t)(sizeof(hbufs) / sizeof(hbufs[0])), st->pack, &st->ring, 0);
}

static SparkStatus MsDsInitCb(void *o, const SparkDrafterModuleLane *l)
{ MsDsState *st = (MsDsState *)o; SparkStatus s = MsDsWeights(st, l->pack_path); if ( s == SPARK_STATUS_OK ) s = MsDsScratch(st, l->context_bytes); return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s; }

SPARK_DRAFT_STAGE_RING_OPEN(MsDs, MsDsState, MSDS_SEQUENCE_BYTES, "lane %s: the pack %s is not a Muse Spark DSpark pack this module reads", MsDsClose, MsDsInitCb)

static SparkStatus MsDsCopyCb(DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{ return DsparkRingCopyKvRange(MSDS_LAYERS, MSDS_KV_HEADS, MSDS_COLUMNS, MSDS_HEAD_DIM, d, s, slot, n, ((MsDsState *)ctx)->stream); }

typedef struct MsDsReplayCtx { MsDsState *state; uint32_t splits, bsteps, tree; } MsDsReplayCtx;
static SparkStatus MsDsReplayCb(void *o) { MsDsReplayCtx *rc = (MsDsReplayCtx *)o; SparkStatus s = MsDsRunForward(rc->state, MSDS_LAYERS, rc->splits); return s == SPARK_STATUS_OK ? MsDsHeads(rc->state, rc->bsteps, rc->tree) : s; }

static SparkStatus MsDsPropose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	MsDsState *st = (MsDsState *)o; DsparkRingSequence *seq = 0; SparkDraftProposePlan plan; uint32_t spl = 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, req->position > MSDS_SLIDING - 1u ? req->position - (MSDS_SLIDING - 1u) : 0u, MSDS_BLOCK, cap, st->stream, MsDsCopyCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	const uint32_t bsteps = plan.tree != 0u ? (plan.drafts < MSDS_BRANCH_LEN ? plan.drafts : MSDS_BRANCH_LEN) : 0u;
	s = MsDsPrepare(st, seq, req->anchor_token_id, req->position, plan.checked, &req->sampling, plan.drafts, &spl);
	if ( s == SPARK_STATUS_OK ) { MsDsReplayCtx rc = { st, spl, bsteps, plan.tree }; s = SparkDrafterGraphRun(&st->graphs, st->stream, ((uint64_t)spl << 8u) | ((uint64_t)bsteps << 1u) | (uint64_t)plan.tree, MsDsReplayCb, &rc); }
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK ) return s;
	const MsDsPicks *p = st->forward.host_picks;
	*count = DsparkPackMarkovTree(req->anchor_token_id, plan.source, p->tokens, p->scores, p->alt_tokens, p->alt_scores, p->branch_fork, p->branch_len, &p->branch_tokens[0][0], &p->branch_scores[0][0], MSDS_BRANCHES, MSDS_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(msds, "muse-spark-dspark", MsDsOpen, MsDsIngest, MsDsPropose, MsDsClose)
SPARK_DRAFT_STAGE_RING_CACHE_EXPORT(spark_muse_spark_dspark_cache, MsDsState, MSDS_LAYERS, MSDS_LAYER_KV)

static SparkStatus MsDsRunDiag(MsDsState *st, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, SparkStatus miss)
{
	DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0; uint32_t spl = 0u; SparkRowSampling greedy; SparkStatus s;
	if ( seq == 0 ) SPARK_FAIL(miss);
	memset(&greedy, 0, sizeof(greedy));
	s = MsDsPrepare(st, seq, anchor, pos, DsparkRingCheckedFrom(MSDS_WINDOW, seq, pos > MSDS_SLIDING - 1u ? pos - (MSDS_SLIDING - 1u) : 0u, pos), &greedy, MSDS_BLOCK, &spl);
	if ( s == SPARK_STATUS_OK ) s = MsDsRunForward(st, layers, spl);
	return DsparkSettle(st->stream, s);
}

__attribute__((visibility("default"))) SparkStatus spark_muse_spark_dspark_forward(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *y, uint64_t *ns)
{
	MsDsState *st = (MsDsState *)o; const uint64_t t0 = SparkMonotonicNs();
	SparkStatus s = MsDsRunDiag(st, id, anchor, pos, MSDS_LAYERS, SPARK_STATUS_NOT_FOUND);
	if ( ns != 0 ) *ns = SparkMonotonicNs() - t0;
	return s == SPARK_STATUS_OK && y != 0 ? DsparkReadback(y, st->forward.y, (size_t)MSDS_BLOCK * MSDS_HIDDEN * sizeof(uint16_t)) : s;
}

__attribute__((visibility("default"))) SparkStatus spark_muse_spark_dspark_trace(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, float *h)
{
	MsDsState *st = (MsDsState *)o;
	if ( st == 0 || h == 0 || layers == 0u || layers > MSDS_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus s = MsDsRunDiag(st, id, anchor, pos, layers, SPARK_STATUS_INVALID_ARGUMENT);
	return s == SPARK_STATUS_OK ? DsparkReadback(h, st->forward.stream_f32, (size_t)MSDS_BLOCK * MSDS_HIDDEN * sizeof(float)) : s;
}
