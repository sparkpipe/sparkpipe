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

typedef struct E55dFp8 {
	const void *weight, *scale;
} E55dFp8;

typedef struct E55dHc {
	const float *fn, *base, *scale;
} E55dHc;

typedef struct ErnieDims {
	uint32_t rows, in_dim, out_dim;
} ErnieDims;

typedef struct ErnieLoader {
	SparkWeightdLazyPack *pack;
	const SparkJsonDocument *doc;
	uint64_t base, ernie_magic;
	uint32_t codec, layer;
} ErnieLoader;

typedef struct E55dLayer {
	const uint16_t *input_norm, *post_norm, *q_a_norm, *kv_norm, *vha_u, *vha_v, *router, *latent_norm;
	const float *attn_sink, *router_bias, *router_scale;
	E55dHc attn_hc, ffn_hc;
	E55dFp8 q_a, q_b, kv_a, wo_a, o_gate, wo_b;
	E55dFp8 fc1_latent, fc2_latent, shared_gu, shared_down;
	E55dFp8 moe_w1, moe_w3, moe_w2;
} E55dLayer;

typedef struct E55dDraft {
	const uint16_t *ring;
	uint32_t positions[E55D_BLOCK], anchor, start, block_at, masked;
	float inverse_temperature;
	uint8_t valid[E55D_WINDOW];
} E55dDraft;

typedef struct E55dPicks {
	uint32_t tokens[E55D_BLOCK], alt_tokens[E55D_BLOCK];
	float scores[E55D_BLOCK], alt_scores[E55D_BLOCK];
} E55dPicks;

typedef struct E55dState {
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

#define E5G(e) if (SPARK_GPU_SUCCESS != (e)) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR)
#define E5T(e) if (SPARK_STATUS_OK != (s = (e))) return s

static E55dState *ernie_alloc_state(void)
{
	return (E55dState *)calloc(1u, sizeof(E55dState));
}

static void ernie_free_state(E55dState *st)
{
	free(st);
}

static SparkStatus ErnieGemm(
	const E55dState *st, const E55dFp8 *w, const uint16_t *in, uint16_t *out, ErnieDims d)
{
	const LmScaleTensor sc = LmScaleTensorBuild(
		w->scale, LM_SCALE_ENCODING_F32, 1u, d.out_dim, d.in_dim, 1u, E55D_FP8_BLOCK);
	if (LmDenseRowsC(
			LM_FMT_FP8, w->weight, sc, in, out, 0,
			d.rows, d.in_dim, d.out_dim, 0u, st->multiprocessors, st->stream) != LM_LAUNCH_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieLoadMat(const ErnieLoader *ld, const char *name, uint64_t r, uint32_t c, E55dFp8 *out)
{
	char sname[160];
	SparkStatus s = DsparkTensorBytes(ld->pack, ld->doc, ld->base, "ernie55 dspark", name, r * c, &out->weight);
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	snprintf(sname, sizeof(sname), "%s.scale", name);
	uint64_t sbytes = r * ((c + E55D_FP8_BLOCK - 1u) / E55D_FP8_BLOCK) * sizeof(float);
	return DsparkTensorBytes(ld->pack, ld->doc, ld->base, "ernie55 dspark", sname, sbytes, &out->scale);
}

static SparkStatus ErnieLayerMat(const ErnieLoader *ld, const char *suf, uint64_t r, uint32_t c, E55dFp8 *out)
{
	char nm[128];
	snprintf(nm, sizeof(nm), "layers.%u.%s", ld->layer, suf);
	return ErnieLoadMat(ld, nm, r, c, out);
}

static SparkStatus ErnieLayerVec(const ErnieLoader *ld, const char *suf, uint64_t elems, const float **out)
{
	char nm[128];
	const void *ptr = 0;
	snprintf(nm, sizeof(nm), "layers.%u.%s", ld->layer, suf);
	SparkStatus s = DsparkTensorBytes(
		ld->pack, ld->doc, ld->base, "ernie55 dspark", nm, elems * sizeof(float), &ptr);
	if (s == SPARK_STATUS_OK) {
		*out = (const float *)ptr;
	}
	return s;
}

static SparkStatus ErnieLayerExp(const ErnieLoader *ld, const char *suf, uint32_t r, uint32_t c, E55dFp8 *out)
{
	char nm[128], snm[160];
	snprintf(nm, sizeof(nm), "layers.%u.%s", ld->layer, suf);
	snprintf(snm, sizeof(snm), "%s.scale", nm);
	const bool mx = ld->codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	const uint64_t wb = mx
		? SparkWeightCodecPayloadBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, (uint64_t)E55D_EXPERTS * r, c)
		: (uint64_t)E55D_EXPERTS * r * c;
	const uint64_t sb = mx
		? SparkWeightCodecScaleBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, E55D_EXPERTS, r, c)
		: (uint64_t)E55D_EXPERTS * (r / E55D_FP8_BLOCK) * (c / E55D_FP8_BLOCK) * sizeof(float);
	SparkStatus s = DsparkTensorBytes(ld->pack, ld->doc, ld->base, "ernie55 dspark", nm, wb, &out->weight);
	return s == SPARK_STATUS_OK
		? DsparkTensorBytes(ld->pack, ld->doc, ld->base, "ernie55 dspark", snm, sb, &out->scale) : s;
}

#define E5B(f, n) { (uint32_t)offsetof(E55dState, f), (uint64_t)(n) * sizeof(*((E55dState *)0)->f) }

typedef struct ErnieBufDesc {
	uint32_t byte_off;
	uint64_t byte_len;
} ErnieBufDesc;

static bool ErnieApplyDeviceTable(E55dState *st, const ErnieBufDesc *tab, uint32_t cnt, bool create)
{
	for (uint32_t k = 0u; k < cnt; ++k) {
		void *buf = 0;
		uint8_t *slot = (uint8_t *)st + tab[k].byte_off;
		memcpy(&buf, slot, sizeof(buf));
		if (create) {
			if (SparkGpuMalloc(&buf, (size_t)tab[k].byte_len) != SPARK_GPU_SUCCESS) {
				return false;
			}
			memcpy(slot, &buf, sizeof(buf));
		} else {
			(void)SparkGpuFree(buf);
		}
	}
	return true;
}

static const ErnieBufDesc kErnieDevWork[] = {
		E5B(draft, 1u), E5B(picks, 1u), E5B(ingest_ring_ptr, 1u),
		E5B(taps, (uint64_t)E55D_INGEST_ROWS * E55D_TAP_WIDTH), E5B(positions, E55D_INGEST_ROWS),
		E5B(main_raw, (uint64_t)E55D_INGEST_ROWS * E55D_HIDDEN), E5B(main_norm, (uint64_t)E55D_INGEST_ROWS * E55D_HIDDEN),
		E5B(kv_raw, (uint64_t)E55D_INGEST_ROWS * E55D_HEAD_DIM), E5B(cands, (uint64_t)E55D_BLOCK * E55D_CANDS),
		E5B(streams, (uint64_t)E55D_BLOCK * E55D_HC_FLAT), E5B(collapsed, (uint64_t)E55D_BLOCK * E55D_HIDDEN),
		E5B(normed, (uint64_t)E55D_BLOCK * E55D_HIDDEN), E5B(q_c, (uint64_t)E55D_BLOCK * E55D_Q_LORA),
		E5B(q_buf, (uint64_t)E55D_BLOCK * E55D_Q_WIDTH), E5B(attn_o, (uint64_t)E55D_BLOCK * E55D_Q_WIDTH),
		E5B(grp_in, (uint64_t)E55D_BLOCK * E55D_GRP_IN), E5B(grp_out, (uint64_t)E55D_BLOCK * E55D_O_LORA),
		E5B(o_gate, (uint64_t)E55D_BLOCK * E55D_O_WIDTH), E5B(woa_gated, (uint64_t)E55D_BLOCK * E55D_O_WIDTH),
		E5B(proj, (uint64_t)E55D_BLOCK * E55D_HIDDEN), E5B(vha_z, (uint64_t)E55D_BLOCK * E55D_VHA_RANK * E55D_HEAD_DIM),
		E5B(hc_partials, (uint64_t)E55D_BLOCK * LM_HC_SINKHORN_PARTIALS(E55D_HC_MULT)),
		E5B(hc_pre, (uint64_t)E55D_BLOCK * E55D_HC_MULT), E5B(hc_post, (uint64_t)E55D_BLOCK * E55D_HC_MULT),
		E5B(hc_comb, (uint64_t)E55D_BLOCK * E55D_HC_MULT * E55D_HC_MULT),
		E5B(moe_latent, (uint64_t)E55D_BLOCK * E55D_MOE_LATENT), E5B(latent_out, (uint64_t)E55D_BLOCK * E55D_MOE_LATENT),
		E5B(expert_act, (uint64_t)E55D_ROUTES * E55D_MOE_INTER), E5B(expert_out, (uint64_t)E55D_ROUTES * E55D_MOE_LATENT),
		E5B(shared_gu, (uint64_t)E55D_BLOCK * 2u * E55D_SHARED_INTER), E5B(shared_act,
			(uint64_t)E55D_BLOCK * E55D_SHARED_INTER),
		E5B(shared_out, (uint64_t)E55D_BLOCK * E55D_HIDDEN), E5B(logits, (uint64_t)E55D_BLOCK * E55D_VOCAB),
		E5B(router_f32, (uint64_t)E55D_BLOCK * 2u * E55D_EXPERTS), E5B(route_wt, E55D_ROUTES),
		E5B(packed_wt, E55D_ROUTES), E5B(mrow, E55D_CANDS), E5B(route_exp, E55D_ROUTES),
		E5B(route_global, E55D_ROUTES), E5B(packed_exp, E55D_ROUTES), E5B(group_off, E55D_EXPERTS + 2u),
		E5B(packed_row, E55D_ROUTES), E5B(route_src, E55D_ROUTES), E5B(tile_up, E55D_EXPERTS + 2u),
			E5B(tile_down, E55D_EXPERTS + 2u),
};

static bool ErnieSyncDeviceWork(E55dState *st, bool create)
{
	return ErnieApplyDeviceTable(
		st, kErnieDevWork, (uint32_t)(sizeof(kErnieDevWork) / sizeof(kErnieDevWork[0])), create);
}

static SparkStatus ErnieClose(void *o)
{
	E55dState *st = (E55dState *)o;
	if (st == 0) {
		return SPARK_STATUS_OK;
	}
	SparkDrafterGraphCacheDestroy(&st->graphs);
	SparkDrafterTopkBf16Free(&st->topk_ws);
	DsparkRingPoolDestroy(&st->ring);
	(void)SparkGpuFree(st->rings);
	(void)ErnieSyncDeviceWork(st, false);
	void *const host[] = {
		st->host_draft, st->host_picks, st->host_ingest_ring_ptr, st->host_taps, st->host_positions
	};
	DsparkFreeHostBuffers(host, (uint32_t)(sizeof(host) / sizeof(host[0])));
	if (st->stream != 0) {
		(void)SparkGpuStreamDestroy(st->stream);
	}
	if (st->pack != 0) {
		(void)SparkWeightdLazyPackDestroy(st->pack);
	}
	ernie_free_state(st);
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieParseConfig(E55dState *st, const SparkJsonDocument *doc)
{
	const int32_t root = SparkJsonGetRootToken(doc);
	const int32_t cfg = DsparkMember(doc, root, "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "hidden", E55D_HIDDEN }, { ckpt, "vocab", E55D_VOCAB },
		{ ckpt, "layers", E55D_LAYERS }, { ckpt, "block", E55D_BLOCK },
		{ ckpt, "window", E55D_WINDOW }, { ckpt, "markov_rank", E55D_MARKOV },
		{ ckpt, "taps", E55D_TAPS }, { ckpt, "noise_token", E55D_NOISE },
		{ ckpt, "experts", E55D_EXPERTS }, { ckpt, "top_k", E55D_TOP_K },
		{ ckpt, "moe_latent", E55D_MOE_LATENT }, { ckpt, "moe_intermediate", E55D_MOE_INTER },
	};
	SparkStatus s = DsparkCheckU64Table(
		doc, "ernie55 dspark", exp, 12u);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, ckpt, "rms_eps", &st->epsilon, true);
	}
	st->hc_epsilon = DsparkGetFloatOpt(doc, ckpt, "hc_eps", SPARK_ERNIE55_MODEL_HC_EPS);
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	const int32_t ts = DsparkMember(doc, root, "tensors");
	const int32_t kd = DsparkMember(doc, DsparkMember(doc, ts, "layers.0.moe_w1"), "kind");
	if (kd < 0) {
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	if (SparkJsonStringEquals(doc, kd, "mxfp4_e2m1")) {
		st->expert_codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	} else if (SparkJsonStringEquals(doc, kd, "fp8_e4m3")) {
		st->expert_codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
	} else {
		return SPARK_STATUS_TARGET_MISMATCH;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieLoadTopTensors(E55dState *st, const ErnieLoader *ld)
{
	typedef struct ErnieVecSpec {
		const char *n;
		uint64_t bytes;
		const float **dst;
	} ErnieVecSpec;
	const ErnieVecSpec f32s[] = {
		{ "dsa_inv_freq", (uint64_t)(E55D_ROPE / 2u) * sizeof(float), &st->inv_freq },
		{ "mhc_contract_fn", (uint64_t)E55D_HC_MULT * E55D_HC_FLAT * sizeof(float), &st->hc_head_fn },
		{ "mhc_contract_base", (uint64_t)E55D_HC_MULT * sizeof(float), &st->hc_head_base },
		{ "mhc_contract_scale", sizeof(float), &st->hc_head_scale },
		{ "multimax_ranges", 4u * sizeof(float), &st->mm_ranges },
		{ "multimax_ts", 4u * sizeof(float), &st->mm_ts },
	};
	SparkStatus s;
	for (uint32_t i = 0u; i < sizeof(f32s) / sizeof(f32s[0]); ++i) {
		const void *p = 0;
		E5T(DsparkTensorBytes(ld->pack, ld->doc, ld->base, "ernie55 dspark", f32s[i].n, f32s[i].bytes, &p));
		*f32s[i].dst = (const float *)p;
	}
	E5T(ErnieLoadMat(ld, "feature_projection", E55D_HIDDEN, E55D_TAP_WIDTH, &st->feat_proj));
	const DsparkBf16Spec top[] = {
		{ "target.embed", (uint64_t)E55D_VOCAB * E55D_HIDDEN, &st->embed },
		{ "target.head", (uint64_t)E55D_VOCAB * E55D_HIDDEN, &st->head },
		{ "feature_norm", E55D_HIDDEN, &st->feat_norm },
		{ "final_norm", E55D_HIDDEN, &st->final_norm },
		{ "markov_w1", (uint64_t)E55D_VOCAB * E55D_MARKOV, &st->markov_w1 },
		{ "markov_w2", (uint64_t)E55D_VOCAB * E55D_MARKOV, &st->markov_w2 },
	};
	return DsparkLoadBf16Table(
		ld->pack, ld->doc, ld->base, "ernie55 dspark", top, 6u);
}

static SparkStatus ErnieLoadLayerNorms(E55dLayer *layer, const ErnieLoader *ld)
{
	const DsparkBf16Spec sp[] = {
		{ "input_norm", E55D_HIDDEN, &layer->input_norm },
		{ "post_norm", E55D_HIDDEN, &layer->post_norm },
		{ "q_a_norm", E55D_Q_LORA, &layer->q_a_norm },
		{ "kv_norm", E55D_HEAD_DIM, &layer->kv_norm },
		{ "vha_u", (uint64_t)E55D_HEADS * E55D_VHA_RANK, &layer->vha_u },
		{ "vha_v", (uint64_t)E55D_HEADS * E55D_VHA_RANK, &layer->vha_v },
		{ "router", 2u * (uint64_t)E55D_EXPERTS * E55D_HIDDEN, &layer->router },
		{ "latent_norm", E55D_MOE_LATENT, &layer->latent_norm },
	};
	typedef struct ErnieLayerVecSpec {
		const char *n;
		uint64_t elems;
		const float **dst;
	} ErnieLayerVecSpec;
	const ErnieLayerVecSpec vecs[] = {
		{ "attn_hc_fn", (uint64_t)E55D_HC_MIX * E55D_HC_FLAT, &layer->attn_hc.fn },
		{ "attn_hc_base", E55D_HC_MIX, &layer->attn_hc.base },
		{ "attn_hc_scale", 3u, &layer->attn_hc.scale },
		{ "ffn_hc_fn", (uint64_t)E55D_HC_MIX * E55D_HC_FLAT, &layer->ffn_hc.fn },
		{ "ffn_hc_base", E55D_HC_MIX, &layer->ffn_hc.base },
		{ "ffn_hc_scale", 3u, &layer->ffn_hc.scale },
		{ "attn_sink", E55D_HEADS, &layer->attn_sink },
		{ "router_bias", E55D_EXPERTS, &layer->router_bias },
		{ "router_scale", E55D_EXPERTS, &layer->router_scale },
	};
	SparkStatus s = DsparkLoadPrefixedBf16Table(
		ld->pack, ld->doc, ld->base, "ernie55 dspark", "layers.%u.%s", ld->layer,
		sp, 8u);
	for (uint32_t i = 0u; i < sizeof(vecs) / sizeof(vecs[0]) && s == SPARK_STATUS_OK; ++i) {
		s = ErnieLayerVec(ld, vecs[i].n, vecs[i].elems, vecs[i].dst);
	}
	return s;
}

static SparkStatus ErnieLoadOneLayer(E55dLayer *L, const ErnieLoader *ld)
{
	typedef struct ErnieLayerMatSpec {
		const char *n;
		uint64_t r;
		uint32_t c;
		E55dFp8 *dst;
	} ErnieLayerMatSpec;
	const ErnieLayerMatSpec mats[] = {
		{ "q_a", E55D_Q_LORA, E55D_HIDDEN, &L->q_a },
		{ "q_b", E55D_Q_WIDTH, E55D_Q_LORA, &L->q_b },
		{ "kv_a", E55D_HEAD_DIM, E55D_HIDDEN, &L->kv_a },
		{ "wo_a", E55D_O_WIDTH, E55D_GRP_IN, &L->wo_a },
		{ "o_gate", E55D_O_WIDTH, E55D_Q_LORA, &L->o_gate },
		{ "wo_b", E55D_HIDDEN, E55D_O_WIDTH, &L->wo_b },
		{ "fc1_latent", E55D_MOE_LATENT, E55D_HIDDEN, &L->fc1_latent },
		{ "fc2_latent", E55D_HIDDEN, E55D_MOE_LATENT, &L->fc2_latent },
		{ "shared_gate_up", 2u * E55D_SHARED_INTER, E55D_HIDDEN, &L->shared_gu },
		{ "shared_down", E55D_HIDDEN, E55D_SHARED_INTER, &L->shared_down },
	};
	SparkStatus s;
	E5T(ErnieLoadLayerNorms(L, ld));
	for (uint32_t i = 0u; i < sizeof(mats) / sizeof(mats[0]); ++i) {
		E5T(ErnieLayerMat(ld, mats[i].n, mats[i].r, mats[i].c, mats[i].dst));
	}
	E5T(ErnieLayerExp(ld, "moe_w1", E55D_MOE_INTER, E55D_MOE_LATENT, &L->moe_w1));
	E5T(ErnieLayerExp(ld, "moe_w3", E55D_MOE_INTER, E55D_MOE_LATENT, &L->moe_w3));
	return ErnieLayerExp(ld, "moe_w2", E55D_MOE_LATENT, E55D_MOE_INTER, &L->moe_w2);
}

static SparkStatus ErnieLoadWeights(E55dState *st, const char *path)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if (s == SPARK_STATUS_OK) {
		s = ErnieParseConfig(st, &doc);
	}
	ErnieLoader ld = { st->pack, &doc, base, 0x45353544ull, st->expert_codec, 0u };
	if (s == SPARK_STATUS_OK) {
		s = ErnieLoadTopTensors(st, &ld);
	}
	for (uint32_t l = 0u; l < E55D_LAYERS && s == SPARK_STATUS_OK; ++l) {
		ld.layer = l;
		s = ErnieLoadOneLayer(&st->layers[l], &ld);
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static bool ErnieAllocHostIo(E55dState *st)
{
	if (!DSPARK_HOST(st->host_draft, 1u) || !DSPARK_HOST(st->host_picks, 1u) ||
			!DSPARK_HOST(st->host_ingest_ring_ptr, 1u)) {
		return false;
	}
	return DSPARK_HOST(st->host_taps, (size_t)E55D_INGEST_ROWS * E55D_TAP_WIDTH) &&
		DSPARK_HOST(st->host_positions, E55D_INGEST_ROWS);
}

static SparkStatus ErnieInit(void *o, const SparkDrafterModuleLane *lane)
{
	E55dState *st = (E55dState *)o;
	int32_t mps = 0;
	SparkStatus s;
	E5T(ErnieLoadWeights(st, lane->pack_path));
	if (!DsparkRingPoolInit(&st->ring, E55D_WINDOW, E55D_SEQ_MAX, lane->context_bytes, E55D_RING_ELEMS, &st->rings) ||
			SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
			!ErnieAllocHostIo(st) || !ErnieSyncDeviceWork(st, true)) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	st->multiprocessors = (uint32_t)mps;
	return SparkDrafterTopkBf16Alloc(&st->topk_ws, E55D_BLOCK);
}

static uint32_t ErnieCap(const void *o)
{
	return ((const E55dState *)o)->ring.capacity;
}

static SparkStatus ErnieOpen(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	E55dState *st = ernie_alloc_state();
	return DsparkDrafterOpen(
		lane, E55D_RING_BYTES,
		"lane %s context cap is below one ERNIE 5.5 DSpark ring window",
		"lane %s: the pack %s is not an ERNIE 5.5 DSpark pack this module reads",
		true, state_out, bind, st,
		st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0,
		ErnieClose, ErnieInit, ErnieCap);
}

static SparkStatus ErnieIngestStep(E55dState *st, uint32_t part)
{
	SparkStatus s;
	if (SparkGpuMemcpyAsync(st->ingest_ring_ptr, st->host_ingest_ring_ptr, sizeof(uint64_t),
			SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS) {
		return SPARK_STATUS_IO_ERROR;
	}
	E5T(ErnieGemm(st, &st->feat_proj, st->taps, st->main_raw, (ErnieDims){ part, E55D_TAP_WIDTH, E55D_HIDDEN }));
	E5G(DsparkLaunchRmsBf16(false, st->main_raw, st->feat_norm, st->main_norm, part, E55D_HIDDEN,
		st->epsilon, st->stream));
	for (uint32_t l = 0u; l < E55D_LAYERS; ++l) {
		const E55dLayer *L = &st->layers[l];
		E5T(ErnieGemm(st, &L->kv_a, st->main_norm, st->kv_raw, (ErnieDims){ part, E55D_HIDDEN, E55D_HEAD_DIM }));
		E5G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_kv_ring_store_256, part, 1u, DSPARK_THREADS, 0u, st->stream,
			DA_P(st->kv_raw), DA_P(L->kv_norm), DA_P(st->inv_freq), DA_P(st->positions),
			DA_P(st->ingest_ring_ptr), DA_P(0), DA_U64((uint64_t)l * E55D_LAYER_RING),
			DA_U32(part), DA_U32(E55D_WINDOW), DA_U32(1u), DA_F32(st->epsilon)));
	}
	E5G(SparkGpuGetLastError());
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieIngestRows(DsparkRingSequence *seq, uint32_t part, void *ctx)
{
	E55dState *st = (E55dState *)ctx;
	*st->host_ingest_ring_ptr = (uint64_t)(uintptr_t)seq->cache;
	return DsparkSettle(st->stream, ErnieIngestStep(st, part));
}

static SparkStatus ErnieIngest(void *o, const SparkTapStreamReaderFrame *fr)
{
	E55dState *st = (E55dState *)o;
	return DsparkRingIngestFrame(
		&st->ring, E55D_TAPS, E55D_HIDDEN, E55D_INGEST_ROWS, fr,
		st->host_taps, st->host_positions, st->taps, st->positions,
		st->stream, &st->frames, &st->rows, ErnieIngestRows, st);
}

static SparkStatus ErnieCopySlots(
	DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t count, void *ctx)
{
	E55dState *st = (E55dState *)ctx;
	const size_t bytes = (size_t)count * E55D_HEAD_DIM * sizeof(uint16_t);
	for (uint32_t l = 0u; l < E55D_LAYERS; ++l) {
		const uint64_t off = (uint64_t)l * E55D_LAYER_RING + (uint64_t)slot * E55D_HEAD_DIM;
		if (SparkGpuMemcpyAsync(
				dst->cache + off, src->cache + off, bytes,
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieHcPre(E55dState *st, const E55dHc *hc, const uint16_t *norm_w)
{
	SparkGpuStream sm = st->stream;
	E5G(Ernie55Skl2_hc_sinkhorn_partial_4_256(
		8u, 1u, 1u, 0u, 1u, sm, st->streams, hc->fn, st->hc_partials, E55D_HIDDEN, E55D_BLOCK));
	E5G(Ernie55Skl2_e55_hc_sinkhorn_row_4_32(
		E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->hc_partials, hc->scale, hc->base,
		st->hc_pre, st->hc_post, st->hc_comb, E55D_HIDDEN, st->epsilon, E55D_HC_ITERS, st->hc_epsilon));
	E5G(Ernie55Skl2_hc_collapse_4_256(
		LmVecBlocksC(E55D_HIDDEN, DSPARK_THREADS), E55D_BLOCK, 1u, 0u, 1u, sm,
		st->streams, st->hc_pre, st->collapsed, E55D_HIDDEN));
	E5G(DsparkLaunchRmsBf16(false, st->collapsed, norm_w, st->normed, E55D_BLOCK, E55D_HIDDEN, st->epsilon, sm));
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieGroupOut(E55dState *st, const E55dLayer *L)
{
	SparkGpuStream sm = st->stream;
	SparkStatus s;
	for (uint32_t g = 0u; g < E55D_O_GROUPS; ++g) {
		const E55dFp8 gw = {
			(const uint8_t *)L->wo_a.weight + (uint64_t)g * E55D_O_LORA * E55D_GRP_IN,
			(const float *)L->wo_a.scale + (uint64_t)g * E55D_O_LORA * (E55D_GRP_IN / E55D_FP8_BLOCK)
		};
		E5G(Ernie55Skl2_e55_slice_cols_256(
			E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->attn_o, st->grp_in,
			E55D_BLOCK, E55D_Q_WIDTH, g * E55D_GRP_IN, E55D_GRP_IN));
		E5T(ErnieGemm(st, &gw, st->grp_in, st->grp_out, (ErnieDims){ E55D_BLOCK, E55D_GRP_IN, E55D_O_LORA }));
		E5G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_group_gate_256, E55D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
			DA_P(st->grp_out), DA_P(st->o_gate), DA_P(st->woa_gated), DA_U32(E55D_BLOCK),
			DA_U32(g * E55D_O_LORA), DA_U32(E55D_O_LORA), DA_U32(E55D_O_WIDTH)));
	}
	return ErnieGemm(st, &L->wo_b, st->woa_gated, st->proj, (ErnieDims){ E55D_BLOCK, E55D_O_WIDTH, E55D_HIDDEN });
}

static SparkStatus ErnieAttnQkv(E55dState *st, const E55dLayer *L)
{
	SparkStatus s;
	E5T(ErnieHcPre(st, &L->attn_hc, L->input_norm));
	E5T(ErnieGemm(st, &L->q_a, st->normed, st->q_c, (ErnieDims){ E55D_BLOCK, E55D_HIDDEN, E55D_Q_LORA }));
	E5G(DsparkLaunchRmsBf16(false, st->q_c, L->q_a_norm, st->q_c, E55D_BLOCK, E55D_Q_LORA, st->epsilon, st->stream));
	E5T(ErnieGemm(st, &L->q_b, st->q_c, st->q_buf, (ErnieDims){ E55D_BLOCK, E55D_Q_LORA, E55D_Q_WIDTH }));
	E5T(ErnieGemm(st, &L->o_gate, st->q_c, st->o_gate, (ErnieDims){ E55D_BLOCK, E55D_Q_LORA, E55D_O_WIDTH }));
	return ErnieGemm(st, &L->kv_a, st->normed, st->kv_raw, (ErnieDims){ E55D_BLOCK, E55D_HIDDEN, E55D_HEAD_DIM });
}

static SparkStatus ErnieReplayAttn(E55dState *st, const E55dLayer *L, uint64_t loff)
{
	SparkGpuStream sm = st->stream;
	E55dDraft *d = st->draft;
	SparkStatus s;
	E5T(ErnieAttnQkv(st, L));
	E5G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_kv_ring_store_256, E55D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
		DA_P(st->kv_raw), DA_P(L->kv_norm), DA_P(st->inv_freq), DA_P(&d->positions[0]),
		DA_P(&d->ring), DA_P(&d->block_at), DA_U64(loff), DA_U32(E55D_BLOCK),
		DA_U32(E55D_WINDOW), DA_U32(0u), DA_F32(st->epsilon)));
	E5G(Ernie55Skl2_e55_hca_q_kv_rope_256(
		E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->q_buf, st->kv_raw, st->inv_freq,
		&d->positions[0], E55D_BLOCK, E55D_HEADS, E55D_HEAD_DIM, E55D_NOPE));
	E5G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_swa_attn_256, E55D_HEADS, E55D_BLOCK, DSPARK_THREADS, 0u, sm,
		DA_P(st->q_buf), DA_P(&d->ring), DA_P(&d->start), DA_P(&d->block_at),
		DA_P(&d->masked), DA_P(&d->valid[0]), DA_P(L->attn_sink), DA_P(st->attn_o),
		DA_U64(loff), DA_U32(E55D_BLOCK), DA_U32(E55D_HEADS), DA_F32(E55D_ATTN_SCALE)));
	E5G(Ernie55Skl2_e55_vha_u_proj_256(
		E55D_VHA_RANK, E55D_BLOCK, 1u, 0u, 1u, sm, st->attn_o, L->vha_u, st->vha_z,
		E55D_BLOCK, E55D_HEADS, E55D_HEAD_DIM, E55D_VHA_RANK));
	E5G(Ernie55Skl2_e55_vha_v_post_256(
		E55D_HEADS, E55D_BLOCK, 1u, 0u, 1u, sm, st->attn_o, L->vha_v, st->vha_z, st->o_gate,
		st->inv_freq, &d->positions[0], E55D_BLOCK, E55D_HEADS, E55D_HEAD_DIM, E55D_VHA_RANK, E55D_NOPE, 1u, 1u));
	E5T(ErnieGroupOut(st, L));
	E5G(Ernie55Skl2_draft_ds41_hc_post_256(
		E55D_HIDDEN / DSPARK_THREADS, E55D_BLOCK, 1u, 0u, 1u, sm,
		st->proj, st->streams, st->hc_post, st->hc_comb, st->streams, E55D_HIDDEN));
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieLaunchExperts(E55dState *st, const E55dLayer *L)
{
	SparkGpuStream sm = st->stream;
	const uint32_t g = st->multiprocessors * 4u;
	if (st->expert_codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1) {
		E5G(Ernie55Skl2_e55_moe_mxfp4_w1w3_situ_128(
			g, 1u, 1u, 0u, 1u, sm, L->moe_w1.weight, L->moe_w1.scale,
			L->moe_w3.weight, L->moe_w3.scale, st->moe_latent, st->route_src,
			st->group_off, st->expert_act, E55D_EXPERTS, E55D_MOE_LATENT, E55D_MOE_INTER, E55D_SITU_BETA, E55D_SITU_LIN));
		E5G(Ernie55Skl2_mimo_moe_fast_w2_128(
			g, 1u, 1u, 0u, 1u, sm, L->moe_w2.weight, L->moe_w2.scale,
			st->expert_act, st->group_off, st->expert_out, E55D_MOE_INTER, E55D_MOE_LATENT, E55D_EXPERTS));
		return SPARK_STATUS_OK;
	}
	E5G(Ernie55Skl2_e55_moe_fp8_b128_w1w3_situ_128(
		g, 1u, 1u, 0u, 1u, sm, L->moe_w1.weight, L->moe_w1.scale,
		L->moe_w3.weight, L->moe_w3.scale, st->moe_latent, st->route_src,
		st->group_off, st->expert_act, E55D_EXPERTS, E55D_MOE_LATENT, E55D_MOE_INTER, E55D_SITU_BETA, E55D_SITU_LIN));
	E5G(Ernie55Skl2_e55_moe_fp8_b128_w2_128(
		g, 1u, 1u, 0u, 1u, sm, L->moe_w2.weight, L->moe_w2.scale,
		st->expert_act, st->group_off, st->expert_out, E55D_EXPERTS, E55D_MOE_INTER, E55D_MOE_LATENT));
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieMoePrep(E55dState *st, const E55dLayer *L)
{
	SparkGpuStream sm = st->stream;
	SparkStatus s;
	E5T(ErnieHcPre(st, &L->ffn_hc, L->post_norm));
	E5T(DsparkGemmF32(L->router, st->normed, st->router_f32, E55D_BLOCK, E55D_HIDDEN, 2u * E55D_EXPERTS,
		st->multiprocessors, sm));
	E5T(ErnieGemm(st, &L->fc1_latent, st->normed, st->moe_latent, (ErnieDims){ E55D_BLOCK, E55D_HIDDEN,
		E55D_MOE_LATENT }));
	E5T(ErnieGemm(st, &L->shared_gu, st->normed, st->shared_gu, (ErnieDims){ E55D_BLOCK, E55D_HIDDEN,
		2u * E55D_SHARED_INTER }));
	E5G(Ernie55Skl2_e55_situ_mul_256(
		E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->shared_gu, st->shared_act,
		E55D_BLOCK, E55D_SHARED_INTER, E55D_SITU_BETA, E55D_SITU_LIN));
	return ErnieGemm(st, &L->shared_down, st->shared_act, st->shared_out, (ErnieDims){ E55D_BLOCK,
		E55D_SHARED_INTER, E55D_HIDDEN });
}

static SparkStatus ErnieReplayMoe(E55dState *st, const E55dLayer *L)
{
	SparkGpuStream sm = st->stream;
	const uint32_t tile_m = LmLaunchGroupedTileM(E55D_BLOCK, E55D_TOP_K, E55D_EXPERTS + 1u);
	const uint32_t n_up = (E55D_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (E55D_MOE_LATENT + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t add_blks = ((E55D_BLOCK * E55D_HIDDEN) / 2u + DSPARK_THREADS - 1u) / DSPARK_THREADS;
	SparkStatus s;
	E5T(ErnieMoePrep(st, L));
	E5G(Ernie55Skl2_e55_moe_split_route_256(
		E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->router_f32, L->router_bias, L->router_scale,
		st->route_exp, st->route_wt, st->route_global, E55D_BLOCK, E55D_EXPERTS, E55D_TOP_K, 0u, E55D_EXPERTS));
	E5G(Ernie55Skl2_moe_route_build_packed_256(
		1u, 1u, 1u, 0u, 1u, sm, st->route_exp, st->route_wt, E55D_ROUTES, E55D_TOP_K,
		E55D_EXPERTS + 1u, st->group_off, st->packed_row, st->route_src, st->packed_exp,
		st->packed_wt, tile_m, n_up, st->tile_up, n_down, st->tile_down));
	E5T(ErnieLaunchExperts(st, L));
	E5G(Ernie55Skl2_e55_moe_latent_reduce_256(
		E55D_MOE_LATENT / DSPARK_THREADS, E55D_BLOCK, 1u, 0u, 1u, sm,
		st->expert_out, st->packed_row, st->route_exp, st->route_wt, st->latent_out,
		E55D_BLOCK, E55D_TOP_K, E55D_EXPERTS, E55D_MOE_LATENT));
	E5G(DsparkLaunchRmsBf16(false, st->latent_out, L->latent_norm, st->latent_out, E55D_BLOCK,
		E55D_MOE_LATENT, st->epsilon, sm));
	E5T(ErnieGemm(st, &L->fc2_latent, st->latent_out, st->proj, (ErnieDims){ E55D_BLOCK, E55D_MOE_LATENT,
		E55D_HIDDEN }));
	E5G(Ernie55Skl2_e55_bf16_add_256(
		add_blks, 1u, 1u, 0u, 1u, sm, st->proj, st->shared_out, st->proj, E55D_BLOCK * E55D_HIDDEN));
	E5G(Ernie55Skl2_draft_ds41_hc_post_256(
		E55D_HIDDEN / DSPARK_THREADS, E55D_BLOCK, 1u, 0u, 1u, sm,
		st->proj, st->streams, st->hc_post, st->hc_comb, st->streams, E55D_HIDDEN));
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieReplayMarkov(E55dState *st)
{
	SparkGpuStream sm = st->stream;
	E55dDraft *d = st->draft;
	E55dPicks *pk = st->picks;
	for (uint32_t step = 0u; step < E55D_BLOCK; ++step) {
		E5G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_markov_row_256, E55D_CANDS / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, sm,
			DA_P(st->cands), DA_P(st->logits), DA_P(st->markov_w1), DA_P(st->markov_w2),
			DA_P(&d->anchor), DA_P(pk->tokens), DA_P(st->mm_ranges), DA_P(st->mm_ts),
			DA_P(st->mrow), DA_U32(step), DA_U32(E55D_VOCAB), DA_U32(E55D_MARKOV), DA_U32(E55D_CANDS)));
		E5G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_pick_256, 1u, 1u, DSPARK_THREADS, 0u, sm,
			DA_P(st->mrow), DA_P(st->cands), DA_P(&d->inverse_temperature), DA_P(pk->tokens),
			DA_P(pk->scores), DA_P(pk->alt_tokens), DA_P(pk->alt_scores), DA_U32(step), DA_U32(E55D_CANDS)));
	}
	if (SparkGpuMemcpyAsync(st->host_picks, pk, sizeof(*pk), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus ErnieReplay(void *ctx)
{
	E55dState *st = (E55dState *)ctx;
	SparkGpuStream sm = st->stream;
	SparkStatus s;
	if (SparkGpuMemcpyAsync(st->draft, st->host_draft, sizeof(*st->draft), SPARK_GPU_COPY_HOST_TO_DEVICE,
		sm) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	E5G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_e55_embed_256, E55D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
		DA_P(st->embed), DA_P(&st->draft->anchor), DA_P(st->streams), DA_U32(E55D_BLOCK), DA_U32(E55D_HIDDEN),
			DA_U32(E55D_NOISE)));
	for (uint32_t l = 0u; l < E55D_LAYERS; ++l) {
		E5T(ErnieReplayAttn(st, &st->layers[l], (uint64_t)l * E55D_LAYER_RING));
		E5T(ErnieReplayMoe(st, &st->layers[l]));
	}
	E5G(Ernie55Skl2_e55_hc_head_contract_256(
		E55D_BLOCK, 1u, 1u, 0u, 1u, sm, st->streams, st->hc_head_fn, st->hc_head_scale,
		st->hc_head_base, st->collapsed, E55D_BLOCK, E55D_HIDDEN, st->epsilon, st->hc_epsilon));
	E5G(DsparkLaunchRmsBf16(false, st->collapsed, st->final_norm, st->normed, E55D_BLOCK, E55D_HIDDEN, st->epsilon, sm));
	E5T(DsparkGemm(st->head, st->normed, st->logits, E55D_BLOCK, E55D_HIDDEN, E55D_VOCAB, st->multiprocessors, sm));
	E5T(SparkDrafterTopkBf16Launch(st->logits, E55D_BLOCK, E55D_VOCAB, E55D_CANDS, &st->topk_ws, st->cands, sm));
	return ErnieReplayMarkov(st);
}

static void ErniePrepareDraft(
	E55dDraft *hd, DsparkRingSequence *seq, const SparkDraftServerRequest *req, uint64_t checked)
{
	memset(hd, 0, sizeof(*hd));
	hd->ring = seq->cache;
	hd->anchor = req->anchor_token_id;
	hd->inverse_temperature = req->sampling.inverse_temperature;
	for (uint32_t i = 0u; i < E55D_BLOCK; ++i) {
		hd->positions[i] = (uint32_t)(req->position + i);
	}
	DsparkRingSpan(
		E55D_WINDOW, E55D_BLOCK, E55D_WINDOW, true, seq, checked, req->position,
		&hd->start, &hd->block_at, &hd->masked, hd->valid, sizeof(hd->valid));
}

static SparkStatus ErniePropose(
	void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	E55dState *st = (E55dState *)o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	const uint64_t first = req->position > E55D_WINDOW ? req->position - E55D_WINDOW : 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(
		&st->ring, req, first, E55D_BLOCK, cap, st->stream, ErnieCopySlots, st, &seq, &plan, count);
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	ErniePrepareDraft(st->host_draft, seq, req, plan.checked);
	s = SparkDrafterGraphRun(&st->graphs, st->stream, 1u, ErnieReplay, st);
	s = DsparkSettle(st->stream, s);
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	const E55dPicks *p = st->host_picks;
	*count = DsparkPackMarkovTree(
		req->anchor_token_id, plan.source, p->tokens, p->scores, p->alt_tokens, p->alt_scores,
		0, 0, 0, 0, 0u, 0u, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(e55d, "ernie55-dspark", ErnieOpen, ErnieIngest, ErniePropose, ErnieClose)
