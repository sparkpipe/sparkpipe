#include "inference/runner/draft_stage.h"
#include "inference/kernels/dense_rows.h"
#include "inference/kernels/hc.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "sparkpipe/spark_ernie55_model.h"
#include "sparkpipe/spark_weight_codec.h"
#include "skl2_ernie55_embedded.h"

#define E55D_HIDDEN SPARK_ERNIE55_MODEL_HIDDEN
#define E55D_TAPS SPARK_ERNIE55_MODEL_MTP_TAPS
#define E55D_TAP_WIDTH (E55D_TAPS * E55D_HIDDEN)
#define E55D_LAYERS SPARK_ERNIE55_MODEL_MTP_LAYERS
#define E55D_HEADS SPARK_ERNIE55_MODEL_HEADS
#define E55D_HEAD_DIM SPARK_ERNIE55_MODEL_HCA_HEAD_DIM
#define E55D_NOPE SPARK_ERNIE55_MODEL_HCA_QK_NOPE
#define E55D_ROPE SPARK_ERNIE55_MODEL_HCA_QK_ROPE
#define E55D_Q_LORA SPARK_ERNIE55_MODEL_Q_LORA
#define E55D_Q_WIDTH (E55D_HEADS * E55D_HEAD_DIM)
#define E55D_O_GROUPS SPARK_ERNIE55_MODEL_O_GROUPS
#define E55D_O_LORA SPARK_ERNIE55_MODEL_O_LORA
#define E55D_O_WIDTH SPARK_ERNIE55_MODEL_O_WIDTH
#define E55D_GRP_IN (E55D_Q_WIDTH / E55D_O_GROUPS)
#define E55D_VHA_RANK SPARK_ERNIE55_MODEL_VHA_RANK
#define E55D_MOE_LATENT SPARK_ERNIE55_MODEL_MOE_LATENT
#define E55D_MOE_INTER SPARK_ERNIE55_MODEL_MOE_INTER
#define E55D_SHARED_INTER SPARK_ERNIE55_MODEL_SHARED_INTER
#define E55D_EXPERTS SPARK_ERNIE55_MODEL_EXPERTS
#define E55D_TOP_K SPARK_ERNIE55_MODEL_TOP_K
#define E55D_HC_MULT SPARK_ERNIE55_MODEL_HC_MULT
#define E55D_HC_MIX SPARK_ERNIE55_MODEL_HC_MIX
#define E55D_HC_FLAT SPARK_ERNIE55_MODEL_HC_FLAT
#define E55D_HC_ITERS SPARK_ERNIE55_MODEL_HC_SINKHORN_ITERS
#define E55D_BLOCK SPARK_ERNIE55_MODEL_MTP_BLOCK
#define E55D_WINDOW SPARK_ERNIE55_MODEL_MTP_WINDOW
#define E55D_COLS (E55D_WINDOW + E55D_BLOCK)
#define E55D_VOCAB SPARK_ERNIE55_MODEL_VOCAB
#define E55D_MARKOV SPARK_ERNIE55_MODEL_MTP_MARKOV_RANK
#define E55D_NOISE SPARK_ERNIE55_MODEL_MTP_NOISE_TOKEN
#define E55D_FP8_BLOCK 128u
#define E55D_CANDS 256u
#define E55D_INGEST_ROWS 128u
#define E55D_SEQ_MAX 256u
#define E55D_ROUTES (E55D_BLOCK * E55D_TOP_K)
#define E55D_LAYER_RING ((uint64_t)E55D_COLS * E55D_HEAD_DIM)
#define E55D_RING_ELEMS ((uint64_t)E55D_LAYERS * E55D_LAYER_RING)
#define E55D_RING_BYTES (E55D_RING_ELEMS * sizeof(uint16_t))
#define E55D_ATTN_SCALE 0.04419417382415922f
#define E55D_SITU_BETA SPARK_ERNIE55_MODEL_SITU_BETA
#define E55D_SITU_LIN SPARK_ERNIE55_MODEL_SITU_LINEAR_BETA

typedef struct E55dFp8 { const void *weight, *scale; } E55dFp8;
typedef struct E55dHc { const float *fn, *base, *scale; } E55dHc;

typedef struct E55dLayer
{
	const uint16_t *input_norm, *post_norm, *q_a_norm, *kv_norm, *vha_u, *vha_v, *router, *latent_norm;
	const float *attn_sink, *router_bias, *router_scale;
	E55dHc attn_hc, ffn_hc;
	E55dFp8 q_a, q_b, kv_a, wo_a, o_gate, wo_b;
	E55dFp8 fc1_latent, fc2_latent, shared_gu, shared_down;
	E55dFp8 moe_w1, moe_w3, moe_w2;
} E55dLayer;

typedef struct E55dDraft
{
	const uint16_t *ring;
	uint32_t positions[E55D_BLOCK], anchor, start, block_at, masked;
	float inverse_temperature;
	uint8_t valid[E55D_WINDOW];
} E55dDraft;

typedef struct E55dPicks
{
	uint32_t tokens[E55D_BLOCK], alt_tokens[E55D_BLOCK];
	float scores[E55D_BLOCK], alt_scores[E55D_BLOCK];
} E55dPicks;

typedef struct E55dState
{
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors, expert_codec;
	float epsilon, hc_epsilon;
	const float *inv_freq, *hc_head_fn, *hc_head_base, *hc_head_scale, *mm_ranges, *mm_ts;
	const uint16_t *embed, *head, *feat_norm, *final_norm, *markov_w1, *markov_w2;
	E55dFp8 feat_proj;
	E55dLayer layers[E55D_LAYERS];
	E55dDraft *host_draft, *draft;
	E55dPicks *host_picks, *picks;
	uint64_t *host_ingest_ring_ptr, *ingest_ring_ptr;
	uint16_t *host_taps, *taps, *main_raw, *main_norm, *kv_raw, *rings;
	uint32_t *host_positions, *positions, *cands;
	uint16_t *streams, *collapsed, *normed, *q_c, *q_buf, *attn_o, *grp_in, *grp_out, *o_gate, *woa_gated, *proj;
	uint16_t *moe_latent, *latent_out, *expert_act, *expert_out, *shared_gu, *shared_act, *shared_out, *logits;
	float *hc_partials, *hc_pre, *hc_post, *hc_comb, *vha_z, *router_f32, *route_wt, *packed_wt, *mrow;
	uint32_t *route_exp, *route_global, *packed_exp, *group_off, *packed_row, *route_src, *tile_up, *tile_down;
	SparkDrafterTopkBf16Workspace topk_ws;
	SparkDrafterGraphCache graphs;
	DsparkRingPool ring;
	uint64_t frames, rows;
} E55dState;

static SparkStatus E55dFp8Gemm(const E55dFp8 *w, const uint16_t *in, uint16_t *out, uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t mps, SparkGpuStream sm)
{
	const LmScaleTensor sc = LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, 1u, out_dim, in_dim, 1u, E55D_FP8_BLOCK);
	if ( LmDenseRowsC(LM_FMT_FP8, w->weight, sc, in, out, 0, rows, in_dim, out_dim, 0u, mps, sm) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus E55dLoadFp8(SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, const char *name, uint64_t rows, uint32_t cols, E55dFp8 *out)
{
	char sname[160];
	SparkStatus s = DsparkTensorBytes(p, d, b, "ernie55 dspark", name, rows * cols, &out->weight);
	if ( s != SPARK_STATUS_OK ) return s;
	snprintf(sname, sizeof(sname), "%s.scale", name);
	return DsparkTensorBytes(p, d, b, "ernie55 dspark", sname, rows * ((cols + E55D_FP8_BLOCK - 1u) / E55D_FP8_BLOCK) * sizeof(float), &out->scale);
}

static SparkStatus E55dLoadLayerFp8(SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, uint32_t l, const char *suf, uint64_t rows, uint32_t cols, E55dFp8 *out)
{
	char nm[128];
	snprintf(nm, sizeof(nm), "layers.%u.%s", l, suf);
	return E55dLoadFp8(p, d, b, nm, rows, cols, out);
}

static SparkStatus E55dLoadLayerF32(SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, uint32_t l, const char *suf, uint64_t elems, const float **out)
{
	char nm[128];
	const void *ptr = 0;
	snprintf(nm, sizeof(nm), "layers.%u.%s", l, suf);
	SparkStatus s = DsparkTensorBytes(p, d, b, "ernie55 dspark", nm, elems * sizeof(float), &ptr);
	if ( s == SPARK_STATUS_OK ) *out = (const float *)ptr;
	return s;
}

static SparkStatus E55dLoadLayerExp(SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, uint32_t codec, uint32_t l, const char *suf, uint32_t rows, uint32_t cols, E55dFp8 *out)
{
	char nm[128], snm[160];
	snprintf(nm, sizeof(nm), "layers.%u.%s", l, suf);
	snprintf(snm, sizeof(snm), "%s.scale", nm);
	const uint64_t wb = codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1
		? SparkWeightCodecPayloadBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, (uint64_t)E55D_EXPERTS * rows, cols)
		: (uint64_t)E55D_EXPERTS * rows * cols;
	const uint64_t sb = codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1
		? SparkWeightCodecScaleBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, E55D_EXPERTS, rows, cols)
		: (uint64_t)E55D_EXPERTS * (rows / E55D_FP8_BLOCK) * (cols / E55D_FP8_BLOCK) * sizeof(float);
	SparkStatus s = DsparkTensorBytes(p, d, b, "ernie55 dspark", nm, wb, &out->weight);
	return s == SPARK_STATUS_OK ? DsparkTensorBytes(p, d, b, "ernie55 dspark", snm, sb, &out->scale) : s;
}

static SparkStatus E55dClose(void *o)
{
	E55dState *st = (E55dState *)o;
	if ( st == 0 ) return SPARK_STATUS_OK;
	SparkDrafterGraphCacheDestroy(&st->graphs);
	SparkDrafterTopkBf16Free(&st->topk_ws);
	DsparkRingPoolDestroy(&st->ring);
	void *const dev[] = {
		st->draft, st->picks, st->ingest_ring_ptr, st->taps, st->main_raw, st->main_norm, st->kv_raw, st->rings,
		st->positions, st->cands, st->streams, st->collapsed, st->normed, st->q_c, st->q_buf, st->attn_o, st->grp_in,
		st->grp_out, st->o_gate, st->woa_gated, st->proj, st->moe_latent, st->latent_out, st->expert_act, st->expert_out,
		st->shared_gu, st->shared_act, st->shared_out, st->logits, st->hc_partials, st->hc_pre, st->hc_post, st->hc_comb,
		st->vha_z, st->router_f32, st->route_wt, st->packed_wt, st->mrow, st->route_exp, st->route_global, st->packed_exp,
		st->group_off, st->packed_row, st->route_src, st->tile_up, st->tile_down
	};
	void *const host[] = { st->host_draft, st->host_picks, st->host_ingest_ring_ptr, st->host_taps, st->host_positions };
	DsparkFreeDeviceBuffers(dev, (uint32_t)(sizeof(dev) / sizeof(dev[0])));
	DsparkFreeHostBuffers(host, (uint32_t)(sizeof(host) / sizeof(host[0])));
	if ( st->stream != 0 ) (void)SparkGpuStreamDestroy(st->stream);
	if ( st->pack != 0 ) (void)SparkWeightdLazyPackDestroy(st->pack);
	free(st);
	return SPARK_STATUS_OK;
}

static SparkStatus E55dLoadWeights(E55dState *st, const char *path)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK )
	{
		const int32_t cfg = DsparkMember(&doc, SparkJsonGetRootToken(&doc), "config");
		const int32_t ckpt = DsparkMember(&doc, cfg, "checkpoint_config");
		const DsparkExpectedU64 exp[] = {
			{ ckpt, "hidden", E55D_HIDDEN }, { ckpt, "vocab", E55D_VOCAB }, { ckpt, "layers", E55D_LAYERS },
			{ ckpt, "block", E55D_BLOCK }, { ckpt, "window", E55D_WINDOW }, { ckpt, "markov_rank", E55D_MARKOV },
			{ ckpt, "taps", E55D_TAPS }, { ckpt, "noise_token", E55D_NOISE }, { ckpt, "experts", E55D_EXPERTS },
			{ ckpt, "top_k", E55D_TOP_K }, { ckpt, "moe_latent", E55D_MOE_LATENT }, { ckpt, "moe_intermediate", E55D_MOE_INTER },
		};
		s = DsparkCheckU64Table(&doc, "ernie55 dspark", exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
		if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(&doc, ckpt, "rms_eps", &st->epsilon, true);
		st->hc_epsilon = DsparkGetFloatOpt(&doc, ckpt, "hc_eps", SPARK_ERNIE55_MODEL_HC_EPS);
	}
	if ( s == SPARK_STATUS_OK )
	{
		const int32_t ts = DsparkMember(&doc, SparkJsonGetRootToken(&doc), "tensors");
		const int32_t w1 = DsparkMember(&doc, ts, "layers.0.moe_w1");
		const int32_t kd = DsparkMember(&doc, w1, "kind");
		char *kind = 0;
		if ( kd < 0 || SparkJsonCopyString(&doc, kd, &kind) != SPARK_STATUS_OK ) s = SPARK_STATUS_SCHEMA_ERROR;
		else if ( strcmp(kind, "mxfp4_e2m1") == 0 ) st->expert_codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
		else if ( strcmp(kind, "fp8_e4m3") == 0 ) st->expert_codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
		else s = SPARK_STATUS_TARGET_MISMATCH;
		free(kind);
	}
	if ( s == SPARK_STATUS_OK )
	{
		const void *p0 = 0, *p1 = 0, *p2 = 0, *p3 = 0, *p4 = 0, *p5 = 0;
		s = DsparkTensorBytes(st->pack, &doc, base, "ernie55 dspark", "dsa_inv_freq", (uint64_t)(E55D_ROPE / 2u) * sizeof(float), &p0);
		if ( s == SPARK_STATUS_OK ) s = DsparkTensorBytes(st->pack, &doc, base, "ernie55 dspark", "mhc_contract_fn", (uint64_t)E55D_HC_MULT * E55D_HC_FLAT * sizeof(float), &p1);
		if ( s == SPARK_STATUS_OK ) s = DsparkTensorBytes(st->pack, &doc, base, "ernie55 dspark", "mhc_contract_base", (uint64_t)E55D_HC_MULT * sizeof(float), &p2);
		if ( s == SPARK_STATUS_OK ) s = DsparkTensorBytes(st->pack, &doc, base, "ernie55 dspark", "mhc_contract_scale", sizeof(float), &p3);
		if ( s == SPARK_STATUS_OK ) s = DsparkTensorBytes(st->pack, &doc, base, "ernie55 dspark", "multimax_ranges", 4u * sizeof(float), &p4);
		if ( s == SPARK_STATUS_OK ) s = DsparkTensorBytes(st->pack, &doc, base, "ernie55 dspark", "multimax_ts", 4u * sizeof(float), &p5);
		st->inv_freq = (const float *)p0; st->hc_head_fn = (const float *)p1; st->hc_head_base = (const float *)p2;
		st->hc_head_scale = (const float *)p3; st->mm_ranges = (const float *)p4; st->mm_ts = (const float *)p5;
	}
	if ( s == SPARK_STATUS_OK ) s = E55dLoadFp8(st->pack, &doc, base, "feature_projection", E55D_HIDDEN, E55D_TAP_WIDTH, &st->feat_proj);
	if ( s == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec top[] = {
			{ "target.embed", (uint64_t)E55D_VOCAB * E55D_HIDDEN, &st->embed },
			{ "target.head", (uint64_t)E55D_VOCAB * E55D_HIDDEN, &st->head },
			{ "feature_norm", E55D_HIDDEN, &st->feat_norm },
			{ "final_norm", E55D_HIDDEN, &st->final_norm },
			{ "markov_w1", (uint64_t)E55D_VOCAB * E55D_MARKOV, &st->markov_w1 },
			{ "markov_w2", (uint64_t)E55D_VOCAB * E55D_MARKOV, &st->markov_w2 },
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "ernie55 dspark", top, (uint32_t)(sizeof(top) / sizeof(top[0])));
	}
	for ( uint32_t l = 0u; l < E55D_LAYERS && s == SPARK_STATUS_OK; ++l )
	{
		E55dLayer *L = &st->layers[l];
		const DsparkBf16Spec sp[] = {
			{ "input_norm", E55D_HIDDEN, &L->input_norm }, { "post_norm", E55D_HIDDEN, &L->post_norm },
			{ "q_a_norm", E55D_Q_LORA, &L->q_a_norm }, { "kv_norm", E55D_HEAD_DIM, &L->kv_norm },
			{ "vha_u", (uint64_t)E55D_HEADS * E55D_VHA_RANK, &L->vha_u },
			{ "vha_v", (uint64_t)E55D_HEADS * E55D_VHA_RANK, &L->vha_v },
			{ "router", 2u * (uint64_t)E55D_EXPERTS * E55D_HIDDEN, &L->router },
			{ "latent_norm", E55D_MOE_LATENT, &L->latent_norm },
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, &doc, base, "ernie55 dspark", "layers.%u.%s", l, sp, (uint32_t)(sizeof(sp) / sizeof(sp[0])));
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerF32(st->pack, &doc, base, l, "attn_hc_fn", (uint64_t)E55D_HC_MIX * E55D_HC_FLAT, &L->attn_hc.fn);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerF32(st->pack, &doc, base, l, "attn_hc_base", E55D_HC_MIX, &L->attn_hc.base);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerF32(st->pack, &doc, base, l, "attn_hc_scale", 3u, &L->attn_hc.scale);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerF32(st->pack, &doc, base, l, "ffn_hc_fn", (uint64_t)E55D_HC_MIX * E55D_HC_FLAT, &L->ffn_hc.fn);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerF32(st->pack, &doc, base, l, "ffn_hc_base", E55D_HC_MIX, &L->ffn_hc.base);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerF32(st->pack, &doc, base, l, "ffn_hc_scale", 3u, &L->ffn_hc.scale);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerF32(st->pack, &doc, base, l, "attn_sink", E55D_HEADS, &L->attn_sink);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerF32(st->pack, &doc, base, l, "router_bias", E55D_EXPERTS, &L->router_bias);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerF32(st->pack, &doc, base, l, "router_scale", E55D_EXPERTS, &L->router_scale);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "q_a", E55D_Q_LORA, E55D_HIDDEN, &L->q_a);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "q_b", E55D_Q_WIDTH, E55D_Q_LORA, &L->q_b);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "kv_a", E55D_HEAD_DIM, E55D_HIDDEN, &L->kv_a);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "wo_a", E55D_O_WIDTH, E55D_GRP_IN, &L->wo_a);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "o_gate", E55D_O_WIDTH, E55D_Q_LORA, &L->o_gate);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "wo_b", E55D_HIDDEN, E55D_O_WIDTH, &L->wo_b);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "fc1_latent", E55D_MOE_LATENT, E55D_HIDDEN, &L->fc1_latent);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "fc2_latent", E55D_HIDDEN, E55D_MOE_LATENT, &L->fc2_latent);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "shared_gate_up", 2u * E55D_SHARED_INTER, E55D_HIDDEN, &L->shared_gu);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerFp8(st->pack, &doc, base, l, "shared_down", E55D_HIDDEN, E55D_SHARED_INTER, &L->shared_down);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerExp(st->pack, &doc, base, st->expert_codec, l, "moe_w1", E55D_MOE_INTER, E55D_MOE_LATENT, &L->moe_w1);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerExp(st->pack, &doc, base, st->expert_codec, l, "moe_w3", E55D_MOE_INTER, E55D_MOE_LATENT, &L->moe_w3);
		if ( s == SPARK_STATUS_OK ) s = E55dLoadLayerExp(st->pack, &doc, base, st->expert_codec, l, "moe_w2", E55D_MOE_LATENT, E55D_MOE_INTER, &L->moe_w2);
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus E55dInit(void *o, const SparkDrafterModuleLane *lane)
{
	E55dState *st = (E55dState *)o;
	int mps = 0;
	SparkStatus s = E55dLoadWeights(st, lane->pack_path);
	if ( s != SPARK_STATUS_OK ) return s;
	const uint64_t groups = E55D_EXPERTS + 2u;
	if ( !DsparkRingPoolInit(&st->ring, E55D_WINDOW, E55D_SEQ_MAX, lane->context_bytes, E55D_RING_ELEMS, &st->rings) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_draft, 1u) || !DSPARK_HOST(st->host_picks, 1u) || !DSPARK_HOST(st->host_ingest_ring_ptr, 1u) ||
		!DSPARK_HOST(st->host_taps, (size_t)E55D_INGEST_ROWS * E55D_TAP_WIDTH) || !DSPARK_HOST(st->host_positions, E55D_INGEST_ROWS) ||
		!DSPARK_DEVICE(st->draft, 1u) || !DSPARK_DEVICE(st->picks, 1u) || !DSPARK_DEVICE(st->ingest_ring_ptr, 1u) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)E55D_INGEST_ROWS * E55D_TAP_WIDTH) || !DSPARK_DEVICE(st->positions, E55D_INGEST_ROWS) ||
		!DSPARK_DEVICE(st->main_raw, (uint64_t)E55D_INGEST_ROWS * E55D_HIDDEN) || !DSPARK_DEVICE(st->main_norm, (uint64_t)E55D_INGEST_ROWS * E55D_HIDDEN) ||
		!DSPARK_DEVICE(st->kv_raw, (uint64_t)E55D_INGEST_ROWS * E55D_HEAD_DIM) || !DSPARK_DEVICE(st->cands, (uint64_t)E55D_BLOCK * E55D_CANDS) ||
		!DSPARK_DEVICE(st->streams, (uint64_t)E55D_BLOCK * E55D_HC_FLAT) || !DSPARK_DEVICE(st->collapsed, (uint64_t)E55D_BLOCK * E55D_HIDDEN) ||
		!DSPARK_DEVICE(st->normed, (uint64_t)E55D_BLOCK * E55D_HIDDEN) || !DSPARK_DEVICE(st->q_c, (uint64_t)E55D_BLOCK * E55D_Q_LORA) ||
		!DSPARK_DEVICE(st->q_buf, (uint64_t)E55D_BLOCK * E55D_Q_WIDTH) || !DSPARK_DEVICE(st->attn_o, (uint64_t)E55D_BLOCK * E55D_Q_WIDTH) ||
		!DSPARK_DEVICE(st->grp_in, (uint64_t)E55D_BLOCK * E55D_GRP_IN) || !DSPARK_DEVICE(st->grp_out, (uint64_t)E55D_BLOCK * E55D_O_LORA) ||
		!DSPARK_DEVICE(st->o_gate, (uint64_t)E55D_BLOCK * E55D_O_WIDTH) || !DSPARK_DEVICE(st->woa_gated, (uint64_t)E55D_BLOCK * E55D_O_WIDTH) ||
		!DSPARK_DEVICE(st->proj, (uint64_t)E55D_BLOCK * E55D_HIDDEN) || !DSPARK_DEVICE(st->moe_latent, (uint64_t)E55D_BLOCK * E55D_MOE_LATENT) ||
		!DSPARK_DEVICE(st->latent_out, (uint64_t)E55D_BLOCK * E55D_MOE_LATENT) || !DSPARK_DEVICE(st->expert_act, (uint64_t)E55D_ROUTES * E55D_MOE_INTER) ||
		!DSPARK_DEVICE(st->expert_out, (uint64_t)E55D_ROUTES * E55D_MOE_LATENT) || !DSPARK_DEVICE(st->shared_gu, (uint64_t)E55D_BLOCK * 2u * E55D_SHARED_INTER) ||
		!DSPARK_DEVICE(st->shared_act, (uint64_t)E55D_BLOCK * E55D_SHARED_INTER) || !DSPARK_DEVICE(st->shared_out, (uint64_t)E55D_BLOCK * E55D_HIDDEN) ||
		!DSPARK_DEVICE(st->logits, (uint64_t)E55D_BLOCK * E55D_VOCAB) || !DSPARK_DEVICE(st->hc_partials, (uint64_t)E55D_BLOCK * LM_HC_SINKHORN_PARTIALS(E55D_HC_MULT)) ||
		!DSPARK_DEVICE(st->hc_pre, (uint64_t)E55D_BLOCK * E55D_HC_MULT) || !DSPARK_DEVICE(st->hc_post, (uint64_t)E55D_BLOCK * E55D_HC_MULT) ||
		!DSPARK_DEVICE(st->hc_comb, (uint64_t)E55D_BLOCK * E55D_HC_MULT * E55D_HC_MULT) || !DSPARK_DEVICE(st->vha_z, (uint64_t)E55D_BLOCK * E55D_VHA_RANK * E55D_HEAD_DIM) ||
		!DSPARK_DEVICE(st->router_f32, (uint64_t)E55D_BLOCK * 2u * E55D_EXPERTS) || !DSPARK_DEVICE(st->route_wt, E55D_ROUTES) ||
		!DSPARK_DEVICE(st->packed_wt, E55D_ROUTES) || !DSPARK_DEVICE(st->mrow, E55D_CANDS) ||
		!DSPARK_DEVICE(st->route_exp, E55D_ROUTES) || !DSPARK_DEVICE(st->route_global, E55D_ROUTES) ||
		!DSPARK_DEVICE(st->packed_exp, E55D_ROUTES) || !DSPARK_DEVICE(st->group_off, groups) ||
		!DSPARK_DEVICE(st->packed_row, E55D_ROUTES) || !DSPARK_DEVICE(st->route_src, E55D_ROUTES) ||
		!DSPARK_DEVICE(st->tile_up, groups) || !DSPARK_DEVICE(st->tile_down, groups) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	st->multiprocessors = (uint32_t)mps;
	return SparkDrafterTopkBf16Alloc(&st->topk_ws, E55D_BLOCK);
}

static uint32_t E55dCap(const void *o) { return ((const E55dState *)o)->ring.capacity; }

static SparkStatus E55dOpen(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	E55dState *st = (E55dState *)calloc(1u, sizeof(*st));
	return DsparkDrafterOpen(lane, E55D_RING_BYTES, "lane %s context cap is below one ERNIE 5.5 DSpark ring window",
		"lane %s: the pack %s is not an ERNIE 5.5 DSpark pack this module reads", true,
		state_out, bind, st, st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0, E55dClose, E55dInit, E55dCap);
}

static SparkStatus E55dIngestRows(DsparkRingSequence *seq, uint32_t part, void *ctx)
{
	E55dState *st = (E55dState *)ctx;
	*st->host_ingest_ring_ptr = (uint64_t)(uintptr_t)seq->cache;
	SparkStatus s = SparkGpuMemcpyAsync(st->ingest_ring_ptr, st->host_ingest_ring_ptr, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	if ( s == SPARK_STATUS_OK ) s = E55dFp8Gemm(&st->feat_proj, st->taps, st->main_raw, part, E55D_TAP_WIDTH, E55D_HIDDEN, st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK && DsparkLaunchRmsBf16(false, st->main_raw, st->feat_norm, st->main_norm, part, E55D_HIDDEN, st->epsilon, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < E55D_LAYERS && s == SPARK_STATUS_OK; ++l )
	{
		const E55dLayer *L = &st->layers[l];
		s = E55dFp8Gemm(&L->kv_a, st->main_norm, st->kv_raw, part, E55D_HIDDEN, E55D_HEAD_DIM, st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_kv_ring_store_256, part, 1u, DSPARK_THREADS, 0u, st->stream,
				DA_P(st->kv_raw), DA_P(L->kv_norm), DA_P(st->inv_freq), DA_P(st->positions), DA_P(st->ingest_ring_ptr), DA_P(0),
				DA_U64((uint64_t)l * E55D_LAYER_RING), DA_U32(part), DA_U32(E55D_WINDOW), DA_U32(1u), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static SparkStatus E55dIngest(void *o, const SparkTapStreamReaderFrame *fr)
{
	E55dState *st = (E55dState *)o;
	return DsparkRingIngestFrame(&st->ring, E55D_TAPS, E55D_HIDDEN, E55D_INGEST_ROWS, fr,
		st->host_taps, st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, E55dIngestRows, st);
}

static SparkStatus E55dCopySlots(DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t count, void *ctx)
{
	E55dState *st = (E55dState *)ctx;
	const size_t bytes = (size_t)count * E55D_HEAD_DIM * sizeof(uint16_t);
	for ( uint32_t l = 0u; l < E55D_LAYERS; ++l )
	{
		const uint64_t off = (uint64_t)l * E55D_LAYER_RING + (uint64_t)slot * E55D_HEAD_DIM;
		if ( SparkGpuMemcpyAsync(dst->cache + off, src->cache + off, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus E55dHcPre(E55dState *st, const E55dHc *hc, const uint16_t *norm_w, SparkGpuStream sm)
{
	if ( Ernie55Skl2_hc_sinkhorn_partial_4_256(8u, 1u, 1u, 0u, 1u, sm, st->streams, hc->fn, st->hc_partials, E55D_HIDDEN, E55D_BLOCK) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_e55_hc_sinkhorn_row_4_32(E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->hc_partials, hc->scale, hc->base, st->hc_pre, st->hc_post, st->hc_comb, E55D_HIDDEN, st->epsilon, E55D_HC_ITERS, st->hc_epsilon) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_hc_collapse_4_256(LmVecBlocksC(E55D_HIDDEN, DSPARK_THREADS), E55D_BLOCK, 1u, 0u, 1u, sm, st->streams, st->hc_pre, st->collapsed, E55D_HIDDEN) != SPARK_GPU_SUCCESS ||
		DsparkLaunchRmsBf16(false, st->collapsed, norm_w, st->normed, E55D_BLOCK, E55D_HIDDEN, st->epsilon, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus E55dReplay(void *ctx)
{
	E55dState *st = (E55dState *)ctx;
	SparkGpuStream sm = st->stream;
	E55dDraft *d = st->draft;
	E55dPicks *pk = st->picks;
	const uint32_t mps = st->multiprocessors;
	const uint32_t tile_m = LmLaunchGroupedTileM(E55D_BLOCK, E55D_TOP_K, E55D_EXPERTS + 1u);
	const uint32_t n_up = (E55D_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (E55D_MOE_LATENT + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	SparkStatus s;
	if ( SparkGpuMemcpyAsync(d, st->host_draft, sizeof(*d), SPARK_GPU_COPY_HOST_TO_DEVICE, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_embed_256, E55D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
			DA_P(st->embed), DA_P(&d->anchor), DA_P(st->streams), DA_U32(E55D_BLOCK), DA_U32(E55D_HIDDEN), DA_U32(E55D_NOISE)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = 0u; l < E55D_LAYERS; ++l )
	{
		const E55dLayer *L = &st->layers[l];
		const uint64_t loff = (uint64_t)l * E55D_LAYER_RING;
		if ( (s = E55dHcPre(st, &L->attn_hc, L->input_norm, sm)) != SPARK_STATUS_OK ) return s;
		if ( (s = E55dFp8Gemm(&L->q_a, st->normed, st->q_c, E55D_BLOCK, E55D_HIDDEN, E55D_Q_LORA, mps, sm)) != SPARK_STATUS_OK ) return s;
		if ( DsparkLaunchRmsBf16(false, st->q_c, L->q_a_norm, st->q_c, E55D_BLOCK, E55D_Q_LORA, st->epsilon, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = E55dFp8Gemm(&L->q_b, st->q_c, st->q_buf, E55D_BLOCK, E55D_Q_LORA, E55D_Q_WIDTH, mps, sm)) != SPARK_STATUS_OK ||
			(s = E55dFp8Gemm(&L->o_gate, st->q_c, st->o_gate, E55D_BLOCK, E55D_Q_LORA, E55D_O_WIDTH, mps, sm)) != SPARK_STATUS_OK ||
			(s = E55dFp8Gemm(&L->kv_a, st->normed, st->kv_raw, E55D_BLOCK, E55D_HIDDEN, E55D_HEAD_DIM, mps, sm)) != SPARK_STATUS_OK )
			return s;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_kv_ring_store_256, E55D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
				DA_P(st->kv_raw), DA_P(L->kv_norm), DA_P(st->inv_freq), DA_P(&d->positions[0]), DA_P(&d->ring), DA_P(&d->block_at),
				DA_U64(loff), DA_U32(E55D_BLOCK), DA_U32(E55D_WINDOW), DA_U32(0u), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_e55_hca_q_kv_rope_256(E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->q_buf, st->kv_raw, st->inv_freq, &d->positions[0], E55D_BLOCK, E55D_HEADS, E55D_HEAD_DIM, E55D_NOPE) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_swa_attn_256, E55D_HEADS, E55D_BLOCK, DSPARK_THREADS, 0u, sm,
				DA_P(st->q_buf), DA_P(&d->ring), DA_P(&d->start), DA_P(&d->block_at), DA_P(&d->masked), DA_P(&d->valid[0]), DA_P(L->attn_sink), DA_P(st->attn_o),
				DA_U64(loff), DA_U32(E55D_BLOCK), DA_U32(E55D_HEADS), DA_F32(E55D_ATTN_SCALE)) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_e55_vha_u_proj_256(E55D_VHA_RANK, E55D_BLOCK, 1u, 0u, 1u, sm, st->attn_o, L->vha_u, st->vha_z, E55D_BLOCK, E55D_HEADS, E55D_HEAD_DIM, E55D_VHA_RANK) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_e55_vha_v_post_256(E55D_HEADS, E55D_BLOCK, 1u, 0u, 1u, sm, st->attn_o, L->vha_v, st->vha_z, st->o_gate, st->inv_freq, &d->positions[0], E55D_BLOCK, E55D_HEADS, E55D_HEAD_DIM, E55D_VHA_RANK, E55D_NOPE, 1u, 1u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		for ( uint32_t g = 0u; g < E55D_O_GROUPS; ++g )
		{
			const E55dFp8 gw = { (const uint8_t *)L->wo_a.weight + (uint64_t)g * E55D_O_LORA * E55D_GRP_IN,
				(const float *)L->wo_a.scale + (uint64_t)g * E55D_O_LORA * (E55D_GRP_IN / E55D_FP8_BLOCK) };
			if ( Ernie55Skl2_e55_slice_cols_256(E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->attn_o, st->grp_in, E55D_BLOCK, E55D_Q_WIDTH, g * E55D_GRP_IN, E55D_GRP_IN) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( (s = E55dFp8Gemm(&gw, st->grp_in, st->grp_out, E55D_BLOCK, E55D_GRP_IN, E55D_O_LORA, mps, sm)) != SPARK_STATUS_OK ) return s;
			if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_group_gate_256, E55D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
					DA_P(st->grp_out), DA_P(st->o_gate), DA_P(st->woa_gated), DA_U32(E55D_BLOCK), DA_U32(g * E55D_O_LORA), DA_U32(E55D_O_LORA), DA_U32(E55D_O_WIDTH)) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( (s = E55dFp8Gemm(&L->wo_b, st->woa_gated, st->proj, E55D_BLOCK, E55D_O_WIDTH, E55D_HIDDEN, mps, sm)) != SPARK_STATUS_OK ) return s;
		if ( Ernie55Skl2_draft_ds41_hc_post_256(E55D_HIDDEN / DSPARK_THREADS, E55D_BLOCK, 1u, 0u, 1u, sm, st->proj, st->streams, st->hc_post, st->hc_comb, st->streams, E55D_HIDDEN) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = E55dHcPre(st, &L->ffn_hc, L->post_norm, sm)) != SPARK_STATUS_OK ) return s;
		if ( (s = DsparkGemmF32(L->router, st->normed, st->router_f32, E55D_BLOCK, E55D_HIDDEN, 2u * E55D_EXPERTS, mps, sm)) != SPARK_STATUS_OK ||
			(s = E55dFp8Gemm(&L->fc1_latent, st->normed, st->moe_latent, E55D_BLOCK, E55D_HIDDEN, E55D_MOE_LATENT, mps, sm)) != SPARK_STATUS_OK ||
			(s = E55dFp8Gemm(&L->shared_gu, st->normed, st->shared_gu, E55D_BLOCK, E55D_HIDDEN, 2u * E55D_SHARED_INTER, mps, sm)) != SPARK_STATUS_OK )
			return s;
		if ( Ernie55Skl2_e55_situ_mul_256(E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->shared_gu, st->shared_act, E55D_BLOCK, E55D_SHARED_INTER, E55D_SITU_BETA, E55D_SITU_LIN) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = E55dFp8Gemm(&L->shared_down, st->shared_act, st->shared_out, E55D_BLOCK, E55D_SHARED_INTER, E55D_HIDDEN, mps, sm)) != SPARK_STATUS_OK ) return s;
		if ( Ernie55Skl2_e55_moe_split_route_256(E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->router_f32, L->router_bias, L->router_scale, st->route_exp, st->route_wt, st->route_global, E55D_BLOCK, E55D_EXPERTS, E55D_TOP_K, 0u, E55D_EXPERTS) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, sm, st->route_exp, st->route_wt, E55D_ROUTES, E55D_TOP_K, E55D_EXPERTS + 1u, st->group_off, st->packed_row, st->route_src, st->packed_exp, st->packed_wt, tile_m, n_up, st->tile_up, n_down, st->tile_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( st->expert_codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1 )
		{
			if ( Ernie55Skl2_e55_moe_mxfp4_w1w3_situ_128(mps * 4u, 1u, 1u, 0u, 1u, sm, L->moe_w1.weight, L->moe_w1.scale, L->moe_w3.weight, L->moe_w3.scale, st->moe_latent, st->route_src, st->group_off, st->expert_act, E55D_EXPERTS, E55D_MOE_LATENT, E55D_MOE_INTER, E55D_SITU_BETA, E55D_SITU_LIN) != SPARK_GPU_SUCCESS ||
				Ernie55Skl2_mimo_moe_fast_w2_128(mps * 4u, 1u, 1u, 0u, 1u, sm, L->moe_w2.weight, L->moe_w2.scale, st->expert_act, st->group_off, st->expert_out, E55D_MOE_INTER, E55D_MOE_LATENT, E55D_EXPERTS) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( Ernie55Skl2_e55_moe_fp8_b128_w1w3_situ_128(mps * 4u, 1u, 1u, 0u, 1u, sm, L->moe_w1.weight, L->moe_w1.scale, L->moe_w3.weight, L->moe_w3.scale, st->moe_latent, st->route_src, st->group_off, st->expert_act, E55D_EXPERTS, E55D_MOE_LATENT, E55D_MOE_INTER, E55D_SITU_BETA, E55D_SITU_LIN) != SPARK_GPU_SUCCESS ||
				Ernie55Skl2_e55_moe_fp8_b128_w2_128(mps * 4u, 1u, 1u, 0u, 1u, sm, L->moe_w2.weight, L->moe_w2.scale, st->expert_act, st->group_off, st->expert_out, E55D_EXPERTS, E55D_MOE_INTER, E55D_MOE_LATENT) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( Ernie55Skl2_e55_moe_latent_reduce_256(E55D_MOE_LATENT / DSPARK_THREADS, E55D_BLOCK, 1u, 0u, 1u, sm, st->expert_out, st->packed_row, st->route_exp, st->route_wt, st->latent_out, E55D_BLOCK, E55D_TOP_K, E55D_EXPERTS, E55D_MOE_LATENT) != SPARK_GPU_SUCCESS ||
			DsparkLaunchRmsBf16(false, st->latent_out, L->latent_norm, st->latent_out, E55D_BLOCK, E55D_MOE_LATENT, st->epsilon, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = E55dFp8Gemm(&L->fc2_latent, st->latent_out, st->proj, E55D_BLOCK, E55D_MOE_LATENT, E55D_HIDDEN, mps, sm)) != SPARK_STATUS_OK ) return s;
		if ( Ernie55Skl2_e55_bf16_add_256(((E55D_BLOCK * E55D_HIDDEN) / 2u + DSPARK_THREADS - 1u) / DSPARK_THREADS, 1u, 1u, 0u, 1u, sm, st->proj, st->shared_out, st->proj, E55D_BLOCK * E55D_HIDDEN) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_draft_ds41_hc_post_256(E55D_HIDDEN / DSPARK_THREADS, E55D_BLOCK, 1u, 0u, 1u, sm, st->proj, st->streams, st->hc_post, st->hc_comb, st->streams, E55D_HIDDEN) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( Ernie55Skl2_e55_hc_head_contract_256(E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->streams, st->hc_head_fn, st->hc_head_scale, st->hc_head_base, st->collapsed, E55D_BLOCK, E55D_HIDDEN, st->epsilon, st->hc_epsilon) != SPARK_GPU_SUCCESS ||
		DsparkLaunchRmsBf16(false, st->collapsed, st->final_norm, st->normed, E55D_BLOCK, E55D_HIDDEN, st->epsilon, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (s = DsparkGemm(st->head, st->normed, st->logits, E55D_BLOCK, E55D_HIDDEN, E55D_VOCAB, mps, sm)) != SPARK_STATUS_OK ||
		(s = SparkDrafterTopkBf16Launch(st->logits, E55D_BLOCK, E55D_VOCAB, E55D_CANDS, &st->topk_ws, st->cands, sm)) != SPARK_STATUS_OK )
		return s;
	for ( uint32_t step = 0u; step < E55D_BLOCK; ++step )
	{
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_markov_row_256, E55D_CANDS / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, sm,
				DA_P(st->cands), DA_P(st->logits), DA_P(st->markov_w1), DA_P(st->markov_w2), DA_P(&d->anchor), DA_P(pk->tokens),
				DA_P(st->mm_ranges), DA_P(st->mm_ts), DA_P(st->mrow), DA_U32(step), DA_U32(E55D_VOCAB), DA_U32(E55D_MARKOV), DA_U32(E55D_CANDS)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_pick_256, 1u, 1u, DSPARK_THREADS, 0u, sm,
				DA_P(st->mrow), DA_P(st->cands), DA_P(&d->inverse_temperature), DA_P(pk->tokens), DA_P(pk->scores), DA_P(pk->alt_tokens), DA_P(pk->alt_scores),
				DA_U32(step), DA_U32(E55D_CANDS)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( SparkGpuMemcpyAsync(st->host_picks, pk, sizeof(*pk), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus E55dPropose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	E55dState *st = (E55dState *)o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	const uint64_t first = req->position > E55D_WINDOW ? req->position - E55D_WINDOW : 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, first, E55D_BLOCK, cap, st->stream, E55dCopySlots, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	E55dDraft *hd = st->host_draft;
	memset(hd, 0, sizeof(*hd));
	hd->ring = seq->cache;
	hd->anchor = req->anchor_token_id;
	hd->inverse_temperature = req->sampling.inverse_temperature;
	for ( uint32_t i = 0u; i < E55D_BLOCK; ++i ) hd->positions[i] = (uint32_t)(req->position + i);
	DsparkRingSpan(E55D_WINDOW, E55D_BLOCK, E55D_WINDOW, true, seq, plan.checked, req->position, &hd->start, &hd->block_at, &hd->masked, hd->valid, sizeof(hd->valid));
	s = SparkDrafterGraphRun(&st->graphs, st->stream, 1u, E55dReplay, st);
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK ) return s;
	const E55dPicks *p = st->host_picks;
	*count = DsparkPackMarkovTree(req->anchor_token_id, plan.source, p->tokens, p->scores, p->alt_tokens, p->alt_scores,
		0, 0, 0, 0, 0u, 0u, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(e55d, "ernie55-dspark", E55dOpen, E55dIngest, E55dPropose, E55dClose)
