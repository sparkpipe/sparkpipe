#include "inference/runner/draft_stage.h"

#define MSDS_HIDDEN 8192u
#define MSDS_TAPS 5u
#define MSDS_TAP_W (MSDS_TAPS * MSDS_HIDDEN)
#define MSDS_LAYERS 5u
#define MSDS_HEADS 128u
#define MSDS_KV_HEADS 16u
#define MSDS_HEAD_DIM 64u
#define MSDS_Q_W (MSDS_HEADS * MSDS_HEAD_DIM)
#define MSDS_KV_W (MSDS_KV_HEADS * MSDS_HEAD_DIM)
#define MSDS_MLP 16384u
#define MSDS_BLOCK 7u
#define MSDS_WINDOW 2048u
#define MSDS_COLS (MSDS_WINDOW + MSDS_BLOCK)
#define MSDS_VOCAB 202048u
#define MSDS_MARKOV 512u
#define MSDS_CANDS 1024u
#define MSDS_BRANCHES 4u
#define MSDS_BLEN 4u
#define MSDS_ING_ROWS 256u
#define MSDS_SPLITS 8u
#define MSDS_LAYER_KV ((uint64_t)MSDS_KV_HEADS * MSDS_COLS * MSDS_HEAD_DIM)
#define MSDS_SEQ_ELEMS (2u * MSDS_LAYERS * MSDS_LAYER_KV)
#define MSDS_ATTN_SCALE 0.6841258107984375f
#define MSDS_OUT_MULT 0.17677669529663687f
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
	uint64_t seed;
	uint16_t *cache;
	uint32_t anchor, mask, position, start, block_at, masked, splits, top_k, drafts, positions[MSDS_BLOCK];
	float inverse_temperature, nucleus, scale;
	uint8_t valid[MSDS_WINDOW];
} MsDsDraft;

typedef struct MsDsPicks
{
	uint32_t tokens[MSDS_BLOCK], alt_tokens[MSDS_BLOCK], branch_fork[MSDS_BRANCHES], branch_len[MSDS_BRANCHES];
	uint32_t branch_tokens[MSDS_BRANCHES][MSDS_BLEN];
	float scores[MSDS_BLOCK], alt_scores[MSDS_BLOCK], branch_scores[MSDS_BRANCHES][MSDS_BLEN];
} MsDsPicks;

typedef struct MsDsForward
{
	MsDsDraft *host_draft, *draft;
	MsDsPicks *host_picks, *picks;
	float *stream_f32, *partials, *markov_row;
	uint16_t *embed_bf16, *x, *q, *q_roped, *k, *v, *o_gate, *attended, *projected;
	uint16_t *gate, *up, *act, *mlp, *y, *logits;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *candidates;
} MsDsForward;

typedef struct MsDsState
{
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors, mask_token;
	float rms_eps, post_eps, softcap, *rope_inverse, *features_raw, *res_ab_pool;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *markov_w1, *markov_w2, *conf_w, *conf_b;
	const int64_t *d2t;
	MsDsLayer layers[MSDS_LAYERS];
	MsDsForward forward;
	SparkDrafterGraphCache graphs;
	uint8_t *host_slab, *dev_slab;
	uint16_t *host_taps, *taps, *features, *ctx_normed, *keys_raw, *values_raw, *caches;
	uint32_t *host_positions, *positions;
	DsparkRingPool ring;
	uint64_t frames, rows;
} MsDsState;

typedef struct MsDsPrepReq
{
	DsparkRingSequence *seq;
	uint32_t anchor;
	uint64_t pos, chk;
	const SparkRowSampling *samp;
	uint32_t drafts;
} MsDsPrepReq;

typedef struct MsDsDiagReq
{
	uint64_t id;
	uint32_t anchor;
	uint64_t pos;
	uint32_t layers;
} MsDsDiagReq;

typedef struct MsDsReplayCtx
{
	MsDsState *state;
	uint32_t splits, bsteps, tree;
} MsDsReplayCtx;

#define MS_B(p, n) \
	((p) = (void *)(base ? base + off : 0), off += (((size_t)(n) * sizeof(*(p)) + 255u) & ~(size_t)255u))
#define MS_SKL(k, gx, gy, bx, ...) \
	(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_##k, (gx), (gy), (bx), 0u, st->stream, __VA_ARGS__) == SPARK_GPU_SUCCESS)
#define MS_RMS(in, w, out, r, f32_in) \
	MS_SKL(ms_centered_rms_256, (r), 1u, DSPARK_THREADS, DA_P(in), DA_P(w), DA_P(out), \
		DA_U32(MSDS_HIDDEN), DA_U32(f32_in), DA_F32(st->rms_eps))
#define MS_POST(in, nrm, ab) \
	MS_SKL(ms_post_res_256, MSDS_BLOCK, 1u, DSPARK_THREADS, DA_P(in), DA_P(nrm), DA_P(ab), \
		DA_P(f->stream_f32), DA_U32(MSDS_HIDDEN), DA_F32(st->post_eps))
#define MS_ROPE(n, hds, in, pos, qo, kc, cp, bp, ko, wr) \
	MS_SKL(ms_qk_norm_rope_inter_64, (n) * (hds), 1u, MSDS_HEAD_DIM, DA_P(in), DA_P(st->rope_inverse), \
		DA_P(pos), DA_P(qo), DA_P(kc), DA_P(cp), DA_P(bp), DA_U64(ko), DA_U32(hds), \
		DA_U32(MSDS_WINDOW), DA_U32(MSDS_COLS), DA_U32(wr), DA_F32(st->rms_eps))
#define MS_SCAP(r, n) \
	MS_SKL(ms_softcap_f32_256, (r), 1u, DSPARK_THREADS, DA_P(f->markov_row), \
		DA_U32(n), DA_F32(sc_div), DA_F32(st->softcap))
#define MS_LIN(s, w, x, y, r, k, n) \
	do { \
		if ((s) == SPARK_STATUS_OK) \
			(s) = DsparkGemm((w), (x), (y), (r), (k), (n), st->multiprocessors, st->stream); \
	} while (0)

static float MsDsBf16ToF32(uint16_t bits);
#define MsDsHalf MsDsBf16ToF32
static float MsDsHalf(uint16_t bits)
{
	const uint32_t u = ((uint32_t)bits) << 16u;
	float v = 0.0f;
	memcpy(&v, &u, sizeof(v));
	return v;
}

static SparkStatus MsDsPrecomputeGate(const uint16_t *dev_gate, float *dev_ab, SparkGpuStream sm)
{
	uint16_t h_raw[MSDS_HIDDEN];
	float h_ab[2u * MSDS_HIDDEN];
	SparkGpuError err = SparkGpuMemcpyAsync(
		h_raw, dev_gate, sizeof(h_raw), SPARK_GPU_COPY_DEVICE_TO_HOST, sm);
	if (err == SPARK_GPU_SUCCESS) err = SparkGpuStreamSynchronize(sm);
	if (err != SPARK_GPU_SUCCESS) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for (uint32_t i = 0u; i < MSDS_HIDDEN; ++i)
	{
		const double w = (double)MsDsBf16ToF32(h_raw[i]) / MSDS_RES_TEMP;
		const double beta = 1.0 / (1.0 + exp(-w));
		const double sq = (1.0 / (1.0 + exp(w))) * (1.0 + beta);
		h_ab[i] = (float)sqrt(sq > MSDS_RES_EPS ? sq : MSDS_RES_EPS);
		h_ab[MSDS_HIDDEN + i] = (float)beta;
	}
	err = SparkGpuMemcpyAsync(dev_ab, h_ab, sizeof(h_ab), SPARK_GPU_COPY_HOST_TO_DEVICE, sm);
	if (err == SPARK_GPU_SUCCESS) err = SparkGpuStreamSynchronize(sm);
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus MsDsShape(MsDsState *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "hidden_size", MSDS_HIDDEN }, { ckpt, "intermediate_size", MSDS_MLP },
		{ ckpt, "num_hidden_layers", MSDS_LAYERS }, { ckpt, "num_attention_heads", MSDS_HEADS },
		{ ckpt, "num_key_value_heads", MSDS_KV_HEADS }, { ckpt, "head_dim", MSDS_HEAD_DIM },
		{ ckpt, "sliding_window", MSDS_WINDOW }, { ckpt, "vocab_size", MSDS_VOCAB },
		{ ckpt, "draft_vocab_size", MSDS_VOCAB }, { ckpt, "block_size", MSDS_BLOCK },
		{ ckpt, "markov_rank", MSDS_MARKOV },
	};
	const DsparkExpectedBool fl[] = {
		{ ckpt, "norm_zero_centered_gamma", true }, { ckpt, "use_attn_o_gate", true },
		{ ckpt, "use_attn_o_norm", true }, { ckpt, "use_qk_norm", true },
		{ ckpt, "use_residual_gate", true }, { ckpt, "sample_from_anchor", true },
	};
	float theta = 0.0f;
	SparkStatus s = DsparkCheckU64Table(doc, "muse spark dspark", exp, 11u);
	if (s == SPARK_STATUS_OK) s = DsparkCheckBoolTable(doc, "muse spark dspark", fl, 6u);
	if (s != SPARK_STATUS_OK) return s;
	const int32_t taps = DsparkMember(doc, ckpt, "target_layer_ids");
	if (taps < 0 || SparkJsonGetArrayElementCount(doc, taps) != MSDS_TAPS)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	s = DsparkGetU32Bound(doc, ckpt, "mask_token_id", MSDS_VOCAB, &st->mask_token);
	if (s == SPARK_STATUS_OK) s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->rms_eps, false);
	if (s == SPARK_STATUS_OK) s = DsparkGetFloatReq(doc, ckpt, "rms_post_norm_eps", &st->post_eps, false);
	if (s == SPARK_STATUS_OK) s = DsparkGetFloatReq(doc, ckpt, "output_soft_cap_temp", &st->softcap, true);
	if (s == SPARK_STATUS_OK) s = DsparkGetFloatReq(doc, ckpt, "rope_theta", &theta, true);
	if (s != SPARK_STATUS_OK) return s;
	if (!DSPARK_DEVICE(st->rope_inverse, MSDS_HEAD_DIM / 2u)) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(st->rope_inverse, MSDS_HEAD_DIM / 2u, MSDS_HEAD_DIM, theta, st->stream);
}

static SparkStatus MsDsLoadLayers(MsDsState *st, const SparkJsonDocument *doc, uint64_t base)
{
	const uint64_t H = MSDS_HIDDEN;
	if (!DSPARK_DEVICE(st->res_ab_pool, MSDS_LAYERS * 4u * H)) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkStatus s = SPARK_STATUS_OK;
	for (uint32_t l = 0u; l < MSDS_LAYERS && s == SPARK_STATUS_OK; ++l)
	{
		MsDsLayer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{ "self_attn.pre_qkv_proj_norm.weight", H, &w->pre_qkv_norm },
			{ "self_attn.q_proj.weight", MSDS_Q_W * H, &w->q },
			{ "self_attn.k_proj.weight", MSDS_KV_W * H, &w->k },
			{ "self_attn.v_proj.weight", MSDS_KV_W * H, &w->v },
			{ "self_attn.o_gate_proj.weight", MSDS_Q_W * H, &w->o_gate },
			{ "self_attn.o_proj.weight", H * MSDS_Q_W, &w->o },
			{ "pre_ffn_norm.weight", H, &w->pre_ffn_norm },
			{ "post_ffn_norm.weight", H, &w->post_ffn_norm },
			{ "feed_forward.gate_proj.weight", MSDS_MLP * H, &w->gate },
			{ "feed_forward.up_proj.weight", MSDS_MLP * H, &w->up },
			{ "feed_forward.down_proj.weight", H * MSDS_MLP, &w->down },
			{ "add_attn.gate", H, &w->add_attn_gate_raw },
			{ "add_ffn.gate", H, &w->add_ffn_gate_raw },
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, doc, base, "muse spark dspark", "layers.%u.%s", l, ts, 13u);
		w->attn_res_ab = st->res_ab_pool + (4u * l) * H;
		w->ffn_res_ab = st->res_ab_pool + (4u * l + 2u) * H;
		if (s == SPARK_STATUS_OK) s = MsDsPrecomputeGate(w->add_attn_gate_raw, w->attn_res_ab, st->stream);
		if (s == SPARK_STATUS_OK) s = MsDsPrecomputeGate(w->add_ffn_gate_raw, w->ffn_res_ab, st->stream);
	}
	return s;
}

static SparkStatus MsDsWeights(MsDsState *st, const char *path)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	const uint64_t H = MSDS_HIDDEN, V = MSDS_VOCAB;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if (s == SPARK_STATUS_OK) s = MsDsShape(st, &doc);
	if (s == SPARK_STATUS_OK)
	{
		const DsparkBf16Spec plain[] = {
			{ "fc.weight", H * MSDS_TAP_W, &st->fc },
			{ "hidden_norm.weight", H, &st->hidden_norm },
			{ "norm.weight", H, &st->norm },
			{ "target.embed", V * H, &st->embed },
			{ "lm_head.weight", V * H, &st->head },
			{ "markov_head.markov_w1.weight", V * MSDS_MARKOV, &st->markov_w1 },
			{ "markov_head.markov_w2.weight", V * MSDS_MARKOV, &st->markov_w2 },
			{ "confidence_head.proj.weight", H + MSDS_MARKOV, &st->conf_w },
			{ "confidence_head.proj.bias", 1u, &st->conf_b },
		};
		const void *d2t = 0;
		s = DsparkLoadBf16Table(st->pack, &doc, base, "muse spark dspark", plain, 9u);
		if (s == SPARK_STATUS_OK)
			s = DsparkTensorBytes(st->pack, &doc, base, "muse spark dspark", "d2t", V * sizeof(int64_t), &d2t);
		if (s == SPARK_STATUS_OK) st->d2t = d2t;
	}
	if (s == SPARK_STATUS_OK) s = MsDsLoadLayers(st, &doc, base);
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static size_t MsDsCarveHost(MsDsState *st, uint8_t *base)
{
	MsDsForward *f = &st->forward;
	size_t off = 0u;
	MS_B(st->host_taps, (size_t)MSDS_ING_ROWS * MSDS_TAP_W);
	MS_B(st->host_positions, MSDS_ING_ROWS);
	MS_B(f->host_draft, 1u);
	MS_B(f->host_picks, 1u);
	return off;
}

static size_t MsDsCarveDev(MsDsState *st, uint8_t *base)
{
	MsDsForward *f = &st->forward;
	const size_t blk = MSDS_BLOCK, ing = MSDS_ING_ROWS;
	const size_t bh = blk * MSDS_HIDDEN, bq = blk * MSDS_Q_W, bkv = blk * MSDS_KV_W, bm = blk * MSDS_MLP;
	const size_t ih = ing * MSDS_HIDDEN, ikv = ing * MSDS_KV_W;
	size_t off = 0u;
	MS_B(st->taps, ing * MSDS_TAP_W);
	MS_B(st->positions, ing);
	MS_B(st->features_raw, ih);
	MS_B(st->features, ih);
	MS_B(st->ctx_normed, ih);
	MS_B(st->keys_raw, ikv);
	MS_B(st->values_raw, ikv);
	MS_B(f->draft, 1u);
	MS_B(f->picks, 1u);
	MS_B(f->stream_f32, bh);
	MS_B(f->embed_bf16, bh);
	MS_B(f->x, bh);
	MS_B(f->projected, bh);
	MS_B(f->mlp, bh);
	MS_B(f->y, bh);
	MS_B(f->q, bq);
	MS_B(f->q_roped, bq);
	MS_B(f->o_gate, bq);
	MS_B(f->attended, bq);
	MS_B(f->k, bkv);
	MS_B(f->v, bkv);
	MS_B(f->partials, MSDS_HEADS * MSDS_SPLITS * blk * (MSDS_HEAD_DIM + 2u));
	MS_B(f->gate, bm);
	MS_B(f->up, bm);
	MS_B(f->act, bm);
	MS_B(f->logits, blk * MSDS_VOCAB);
	MS_B(f->candidates, blk * MSDS_CANDS);
	MS_B(f->markov_row, MSDS_BRANCHES * MSDS_CANDS);
	return off;
}

static SparkStatus MsDsScratch(MsDsState *st, uint64_t ctx_b)
{
	int32_t mps = 0;
	const size_t hb = MsDsCarveHost(st, 0), db = MsDsCarveDev(st, 0);
	if (!DsparkRingPoolInit(&st->ring, MSDS_WINDOW, 256u, ctx_b, MSDS_SEQ_ELEMS, &st->caches) ||
			SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
			SparkDrafterTopkBf16Alloc(&st->forward.topk_ws, MSDS_BLOCK) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (!DsparkAllocHost((void **)&st->host_slab, hb) ||
			SparkGpuMalloc((void **)&st->dev_slab, db) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	(void)MsDsCarveHost(st, st->host_slab);
	(void)MsDsCarveDev(st, st->dev_slab);
	st->multiprocessors = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static SparkStatus MsDsIngestLayer(MsDsState *st, DsparkRingSequence *seq, uint32_t l, uint32_t rows)
{
	if (!MS_RMS(st->features, st->layers[l].pre_qkv_norm, st->ctx_normed, rows, 0u))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus s = SPARK_STATUS_OK;
	MS_LIN(s, st->layers[l].k, st->ctx_normed, st->keys_raw, rows, MSDS_HIDDEN, MSDS_KV_W);
	MS_LIN(s, st->layers[l].v, st->ctx_normed, st->values_raw, rows, MSDS_HIDDEN, MSDS_KV_W);
	if (s != SPARK_STATUS_OK) return s;
	uint16_t *kc = seq->cache + (2u * l) * MSDS_LAYER_KV;
	if (!MS_ROPE(rows, MSDS_KV_HEADS, st->keys_raw, st->positions, 0, kc, 0, 0, 0ull, 1u) ||
			DsparkLaunchStoreValuesRing(MSDS_KV_W, MSDS_HEAD_DIM, MSDS_WINDOW, MSDS_COLS,
				st->values_raw, st->positions, 0, 0, 0ull, kc + MSDS_LAYER_KV, rows, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus MsDsIngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	MsDsState *st = ctx;
	SparkStatus s = DsparkGemmF32(st->fc, st->taps, st->features_raw,
		rows, MSDS_TAP_W, MSDS_HIDDEN, st->multiprocessors, st->stream);
	if (s == SPARK_STATUS_OK && !MS_RMS(st->features_raw, st->hidden_norm, st->features, rows, 1u))
		s = SPARK_STATUS_INTERNAL_ERROR;
	for (uint32_t l = 0u; l < MSDS_LAYERS && s == SPARK_STATUS_OK; ++l)
		s = MsDsIngestLayer(st, seq, l, rows);
	if (s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS)
		s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static SparkStatus MsDsIngest(void *o, const SparkTapStreamReaderFrame *fr)
{
	MsDsState *st = o;
	return DsparkRingIngestFrame(&st->ring, MSDS_TAPS, MSDS_HIDDEN, MSDS_ING_ROWS, fr,
		st->host_taps, st->host_positions, st->taps, st->positions,
		st->stream, &st->frames, &st->rows, MsDsIngestRows, st);
}

static SparkStatus MsDsPrepareReq(MsDsState *st, const MsDsPrepReq *r, uint32_t *spl_out)
{
	MsDsDraft *d = st->forward.host_draft;
	if (r->anchor >= MSDS_VOCAB || r->pos > UINT32_MAX - MSDS_BLOCK)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(d, 0, offsetof(MsDsDraft, valid));
	d->cache = r->seq->cache;
	d->anchor = r->anchor;
	d->mask = st->mask_token;
	d->position = (uint32_t)r->pos;
	d->drafts = r->drafts;
	for (uint32_t i = 0u; i < MSDS_BLOCK; ++i) d->positions[i] = (uint32_t)(r->pos + i);
	d->scale = (r->samp && r->samp->inverse_temperature > 0.0f) ? r->samp->inverse_temperature : 1.0f;
	if (r->samp)
	{
		d->seed = r->samp->seed;
		d->top_k = r->samp->top_k;
		d->inverse_temperature = r->samp->inverse_temperature;
		d->nucleus = r->samp->nucleus < 1.0f ? r->samp->nucleus : 0.0f;
	}
	DsparkRingSpan(MSDS_WINDOW, MSDS_BLOCK, MSDS_WINDOW, false, r->seq, r->chk, r->pos,
		&d->start, &d->block_at, &d->masked, d->valid, MSDS_WINDOW);
	d->splits = (d->block_at - d->start + 255u) / 256u;
	if (spl_out) *spl_out = d->splits;
	if (SparkGpuMemcpyAsync(st->forward.draft, d, offsetof(MsDsDraft, valid) + MSDS_WINDOW,
			SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

#define MsDsPrepare(s, q, a, p, c, m, d, o) \
	MsDsPrepareReq((s), &(const MsDsPrepReq){ (q), (a), (p), (c), (m), (d) }, (o))

static SparkStatus MsDsAttnScore(MsDsState *st, uint32_t l, uint32_t splits)
{
	MsDsForward *f = &st->forward;
	const uint64_t *cp = (const void *)&f->draft->cache;
	const uint64_t ko = (2u * l) * MSDS_LAYER_KV, vo = ko + MSDS_LAYER_KV;
	if (!MS_ROPE(MSDS_BLOCK, MSDS_HEADS, f->q, f->draft->positions, f->q_roped, 0, cp, &f->draft->block_at, 0ull, 0u) ||
			!MS_ROPE(MSDS_BLOCK, MSDS_KV_HEADS, f->k, f->draft->positions, 0, 0, cp, &f->draft->block_at, ko, 0u) ||
			DsparkLaunchStoreValuesRing(MSDS_KV_W, MSDS_HEAD_DIM, MSDS_WINDOW, MSDS_COLS,
				f->v, 0, cp, &f->draft->block_at, vo, 0, MSDS_BLOCK, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (splits && !MS_SKL(ms_split_gqa64_ring_256, MSDS_KV_HEADS * 2u, splits, DSPARK_THREADS,
			DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at),
			DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(0), DA_P(f->partials),
			DA_U64(ko), DA_U64(MSDS_LAYER_KV), DA_U32(MSDS_HEADS), DA_U32(MSDS_KV_HEADS),
			DA_U32(2u), DA_U32(MSDS_BLOCK), DA_U32(MSDS_COLS), DA_U32(256u), DA_U32(MSDS_SPLITS),
			DA_F32(MSDS_ATTN_SCALE)))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (DsparkLaunchAttentionMerge(MSDS_HEADS, MSDS_KV_HEADS, MSDS_BLOCK, MSDS_COLS, MSDS_HEAD_DIM, MSDS_SPLITS,
				true, false, false, f->q_roped, 0, 0, ko, vo, cp, &f->draft->block_at, &f->draft->splits,
				MSDS_ATTN_SCALE, f->partials, f->attended, st->stream) != SPARK_GPU_SUCCESS ||
			!MS_SKL(ms_onorm_gate_64, MSDS_BLOCK * MSDS_HEADS, 1u, MSDS_HEAD_DIM,
				DA_P(f->attended), DA_P(f->o_gate), DA_U32(MSDS_HEADS), DA_F32(st->rms_eps)))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus MsDsRunLayerAttn(MsDsState *st, uint32_t l, uint32_t splits)
{
	MsDsForward *f = &st->forward;
	const MsDsLayer *w = &st->layers[l];
	if (!MS_RMS(f->stream_f32, w->pre_qkv_norm, f->x, MSDS_BLOCK, 1u))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus s = SPARK_STATUS_OK;
	MS_LIN(s, w->q, f->x, f->q, MSDS_BLOCK, MSDS_HIDDEN, MSDS_Q_W);
	MS_LIN(s, w->k, f->x, f->k, MSDS_BLOCK, MSDS_HIDDEN, MSDS_KV_W);
	MS_LIN(s, w->v, f->x, f->v, MSDS_BLOCK, MSDS_HIDDEN, MSDS_KV_W);
	MS_LIN(s, w->o_gate, f->x, f->o_gate, MSDS_BLOCK, MSDS_HIDDEN, MSDS_Q_W);
	if (s == SPARK_STATUS_OK) s = MsDsAttnScore(st, l, splits);
	MS_LIN(s, w->o, f->attended, f->projected, MSDS_BLOCK, MSDS_Q_W, MSDS_HIDDEN);
	return s;
}

static SparkStatus MsDsRunLayerFfn(MsDsState *st, uint32_t l)
{
	MsDsForward *f = &st->forward;
	const MsDsLayer *w = &st->layers[l];
	if (!MS_POST(f->projected, 0, w->attn_res_ab) || !MS_RMS(f->stream_f32, w->pre_ffn_norm, f->x, MSDS_BLOCK, 1u))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus s = SPARK_STATUS_OK;
	MS_LIN(s, w->gate, f->x, f->gate, MSDS_BLOCK, MSDS_HIDDEN, MSDS_MLP);
	MS_LIN(s, w->up, f->x, f->up, MSDS_BLOCK, MSDS_HIDDEN, MSDS_MLP);
	if (s != SPARK_STATUS_OK) return s;
	if (DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors,
			MSDS_BLOCK * MSDS_MLP, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	MS_LIN(s, w->down, f->act, f->mlp, MSDS_BLOCK, MSDS_MLP, MSDS_HIDDEN);
	if (s != SPARK_STATUS_OK) return s;
	if (!MS_POST(f->mlp, w->post_ffn_norm, w->ffn_res_ab)) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus MsDsRunForward(MsDsState *st, uint32_t layers, uint32_t splits)
{
	MsDsForward *f = &st->forward;
	const uint32_t eb_blks = ((MSDS_BLOCK * MSDS_HIDDEN) + 1023u) / 1024u;
	if (DsparkLaunchEmbedBf16(st->embed, &f->draft->anchor, &f->draft->mask,
				f->embed_bf16, MSDS_BLOCK, MSDS_HIDDEN, st->stream) != SPARK_GPU_SUCCESS ||
			!MS_SKL(ms_embed_to_f32_256, eb_blks, 1u, DSPARK_THREADS,
				DA_P(f->embed_bf16), DA_P(f->stream_f32), DA_U32(MSDS_BLOCK * MSDS_HIDDEN)))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus s = SPARK_STATUS_OK;
	for (uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; ++l)
	{
		s = MsDsRunLayerAttn(st, l, splits);
		if (s == SPARK_STATUS_OK) s = MsDsRunLayerFfn(st, l);
	}
	if (s != SPARK_STATUS_OK) return s;
	if (layers == MSDS_LAYERS && !MS_RMS(f->stream_f32, st->norm, f->y, MSDS_BLOCK, 1u))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus MsDsRunMainChain(MsDsState *st, float sc_div)
{
	MsDsForward *f = &st->forward;
	for (uint32_t step = 0u; step < MSDS_BLOCK; ++step)
	{
		if (!MS_SKL(markov_row_256, MSDS_CANDS / DSPARK_WARPS, 1u, DSPARK_THREADS,
					DA_P(&f->draft->anchor), DA_P(f->picks->tokens), DA_P(0), DA_P(f->candidates),
					DA_P(f->logits), DA_P(st->markov_w1), DA_P(st->markov_w2), DA_P(f->markov_row),
					DA_U32(step), DA_U32(MSDS_VOCAB), DA_U32(MSDS_MARKOV), DA_U32(MSDS_CANDS), DA_U32(0u)) ||
				!MS_SCAP(1u, MSDS_CANDS) ||
				!MS_SKL(markov_pick_1024, 1u, 1u, DSPARK_PICK_THREADS,
					DA_P(&f->draft->seed), DA_P(&f->draft->anchor), DA_P(&f->draft->position),
					DA_P(&f->draft->top_k), DA_P(&f->draft->inverse_temperature), DA_P(&f->draft->nucleus),
					DA_P(f->markov_row), DA_P(f->candidates), DA_P(st->d2t), DA_P(f->y), DA_P(st->markov_w1),
					DA_P(st->conf_w), DA_P(st->conf_b), DA_P(f->picks->tokens), DA_P(f->picks->scores),
					DA_P(f->picks->alt_tokens), DA_P(f->picks->alt_scores), DA_U32(step),
					DA_U32(MSDS_HIDDEN), DA_U32(MSDS_VOCAB), DA_U32(MSDS_MARKOV), DA_U32(MSDS_CANDS)))
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus MsDsRunBranches(MsDsState *st, uint32_t bsteps, float sc_div)
{
	MsDsForward *f = &st->forward;
	uint32_t *bt = &f->picks->branch_tokens[0][0];
	float *bs = &f->picks->branch_scores[0][0];
	if (!MS_SKL(branch_select_32, 1u, 1u, DSPARK_WARP,
			DA_P(&f->draft->drafts), DA_P(f->picks->tokens), DA_P(f->picks->alt_tokens),
			DA_P(f->picks->alt_scores), DA_P(f->picks->branch_fork), DA_P(f->picks->branch_len),
			DA_P(bt), DA_P(bs), DA_U32(MSDS_BLOCK), DA_U32(MSDS_BRANCHES), DA_U32(MSDS_BLEN),
			DA_F32(SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE)))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (uint32_t off = 1u; off < bsteps; ++off)
	{
		if (!MS_SKL(branch_row_256, MSDS_CANDS / DSPARK_WARPS, MSDS_BRANCHES, DSPARK_THREADS,
					DA_P(&f->draft->drafts), DA_P(f->picks->branch_fork), DA_P(bt), DA_P(f->candidates),
					DA_P(f->logits), DA_P(st->markov_w1), DA_P(st->markov_w2), DA_P(f->markov_row),
					DA_U32(off), DA_U32(MSDS_VOCAB), DA_U32(MSDS_MARKOV), DA_U32(MSDS_CANDS), DA_U32(MSDS_BLEN)) ||
				!MS_SCAP(MSDS_BRANCHES, MSDS_BRANCHES * MSDS_CANDS) ||
				!MS_SKL(branch_pick_1024, MSDS_BRANCHES, 1u, DSPARK_PICK_THREADS,
					DA_P(&f->draft->drafts), DA_P(&f->draft->scale), DA_P(f->markov_row), DA_P(f->candidates),
					DA_P(st->d2t), DA_P(f->picks->branch_fork), DA_P(f->picks->branch_len),
					DA_P(bt), DA_P(bs), DA_U32(off), DA_U32(MSDS_VOCAB), DA_U32(MSDS_CANDS), DA_U32(MSDS_BLEN)))
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus MsDsHeads(MsDsState *st, uint32_t bsteps, uint32_t tree_en)
{
	MsDsForward *f = &st->forward;
	const float sc_div = MSDS_OUT_MULT / st->softcap;
	SparkStatus s = SPARK_STATUS_OK;
	MS_LIN(s, st->head, f->y, f->logits, MSDS_BLOCK, MSDS_HIDDEN, MSDS_VOCAB);
	if (s == SPARK_STATUS_OK)
		s = SparkDrafterTopkBf16Launch(f->logits, MSDS_BLOCK, MSDS_VOCAB, MSDS_CANDS, &f->topk_ws, f->candidates, st->stream);
	if (s == SPARK_STATUS_OK) s = MsDsRunMainChain(st, sc_div);
	if (s == SPARK_STATUS_OK && tree_en) s = MsDsRunBranches(st, bsteps, sc_div);
	if (s != SPARK_STATUS_OK) return s;
	if (SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(MsDsPicks),
			SPARK_GPU_COPY_DEVICE_TO_HOST, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus MsDsClose(void *o)
{
	MsDsState *st = o;
	if (!st) return SPARK_STATUS_OK;
	void *bufs[4] = { st->dev_slab, st->caches, st->rope_inverse, st->res_ab_pool };
	void *hbufs[1] = { st->host_slab };
	return SparkDraftStageClose(st, st->stream, &st->graphs, &st->forward.topk_ws,
		bufs, 4u, hbufs, 1u, st->pack, &st->ring, 0);
}

static SparkStatus MsDsInitCb(void *o, const SparkDrafterModuleLane *l)
{
	MsDsState *st = o;
	SparkStatus s = MsDsWeights(st, l->pack_path);
	if (s == SPARK_STATUS_OK) s = MsDsScratch(st, l->context_bytes);
	return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s;
}

SPARK_DRAFT_STAGE_RING_OPEN(MsDs, MsDsState, MSDS_SEQ_ELEMS * sizeof(uint16_t),
	"lane %s: the pack %s is not a Muse Spark DSpark pack this module reads", MsDsClose, MsDsInitCb)

static SparkStatus MsDsCopyCb(DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{
	return DsparkRingCopyKvRange(MSDS_LAYERS, MSDS_KV_HEADS, MSDS_COLS, MSDS_HEAD_DIM,
		d, s, slot, n, ((MsDsState *)ctx)->stream);
}

static SparkStatus MsDsReplayCb(void *o)
{
	MsDsReplayCtx *rc = o;
	SparkStatus s = MsDsRunForward(rc->state, MSDS_LAYERS, rc->splits);
	return s == SPARK_STATUS_OK ? MsDsHeads(rc->state, rc->bsteps, rc->tree) : s;
}

static SparkStatus MsDsPropose(void *o, const SparkDraftServerRequest *req,
	SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	MsDsState *st = o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	uint32_t spl = 0u, bsteps = 0u;
	const uint64_t first = req->position > MSDS_WINDOW - 1u ? req->position - (MSDS_WINDOW - 1u) : 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, first,
		MSDS_BLOCK, cap, st->stream, MsDsCopyCb, st, &seq, &plan, count);
	if (s != SPARK_STATUS_OK) return s;
	if (plan.tree) bsteps = plan.drafts < MSDS_BLEN ? plan.drafts : MSDS_BLEN;
	s = MsDsPrepare(st, seq, req->anchor_token_id, req->position, plan.checked, &req->sampling, plan.drafts, &spl);
	if (s == SPARK_STATUS_OK)
	{
		MsDsReplayCtx rc = { st, spl, bsteps, plan.tree };
		s = SparkDrafterGraphRun(&st->graphs, st->stream,
			((uint64_t)spl << 8u) | (bsteps << 1u) | plan.tree, MsDsReplayCb, &rc);
	}
	s = DsparkSettle(st->stream, s);
	if (s != SPARK_STATUS_OK) return s;
	const MsDsPicks *p = st->forward.host_picks;
	*count = DsparkPackMarkovTree(req->anchor_token_id, plan.source, p->tokens, p->scores,
		p->alt_tokens, p->alt_scores, p->branch_fork, p->branch_len,
		&p->branch_tokens[0][0], &p->branch_scores[0][0], MSDS_BRANCHES, MSDS_BLEN,
		plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(msds, "muse-spark-dspark", MsDsOpen, MsDsIngest, MsDsPropose, MsDsClose)
SPARK_DRAFT_STAGE_RING_CACHE_EXPORT(spark_muse_spark_dspark_cache, MsDsState, MSDS_LAYERS, MSDS_LAYER_KV)

static SparkStatus MsDsRunDiag(MsDsState *st, const MsDsDiagReq *req, SparkStatus miss)
{
	DsparkRingSequence *seq = st ? DsparkRingLive(&st->ring, req->id) : 0;
	uint32_t spl = 0u;
	SparkRowSampling greedy;
	if (!seq) SPARK_FAIL(miss);
	memset(&greedy, 0, sizeof(greedy));
	const uint64_t first = req->pos > MSDS_WINDOW - 1u ? req->pos - (MSDS_WINDOW - 1u) : 0u;
	SparkStatus s = MsDsPrepare(st, seq, req->anchor, req->pos,
		DsparkRingCheckedFrom(MSDS_WINDOW, seq, first, req->pos), &greedy, MSDS_BLOCK, &spl);
	if (s == SPARK_STATUS_OK) s = MsDsRunForward(st, req->layers, spl);
	return DsparkSettle(st->stream, s);
}

#define MSDS_EXPORT_FORWARD_ABI() \
	__attribute__((visibility("default"))) SparkStatus spark_muse_spark_dspark_forward( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *y, uint64_t *ns) \
	{ \
		MsDsState *st = o; \
		const uint64_t t0 = SparkMonotonicNs(); \
		const MsDsDiagReq r = { id, anchor, pos, MSDS_LAYERS }; \
		SparkStatus s = MsDsRunDiag(st, &r, SPARK_STATUS_NOT_FOUND); \
		if (ns) *ns = SparkMonotonicNs() - t0; \
		return (s == SPARK_STATUS_OK && y) \
			? DsparkReadback(y, st->forward.y, (size_t)MSDS_BLOCK * MSDS_HIDDEN * sizeof(uint16_t)) : s; \
	}

#define MSDS_EXPORT_TRACE_ABI() \
	__attribute__((visibility("default"))) SparkStatus spark_muse_spark_dspark_trace( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, float *h) \
	{ \
		MsDsState *st = o; \
		if (!st || !h || !layers || layers > MSDS_LAYERS) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); \
		const MsDsDiagReq r = { id, anchor, pos, layers }; \
		SparkStatus s = MsDsRunDiag(st, &r, SPARK_STATUS_INVALID_ARGUMENT); \
		return s == SPARK_STATUS_OK \
			? DsparkReadback(h, st->forward.stream_f32, (size_t)MSDS_BLOCK * MSDS_HIDDEN * sizeof(float)) : s; \
	}

MSDS_EXPORT_FORWARD_ABI()
MSDS_EXPORT_TRACE_ABI()
