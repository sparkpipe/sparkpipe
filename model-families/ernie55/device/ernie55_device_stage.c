#include <math.h>
#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_ernie55_device_stage.h"
#include "sparkpipe/spark_ernie55_model.h"

#define E55_ALIGN 128u
#define E55_LAYERS SPARK_ERNIE55_MODEL_LAYERS
#define E55_FP8_BLOCK 128u

static const uint32_t kHidden = SPARK_ERNIE55_MODEL_HIDDEN, kVocab = SPARK_ERNIE55_MODEL_VOCAB,
	kHeads = SPARK_ERNIE55_MODEL_HEADS;
static const uint32_t kQLora = SPARK_ERNIE55_MODEL_Q_LORA, kKvLora = SPARK_ERNIE55_MODEL_KV_LORA,
	kHcaDim = SPARK_ERNIE55_MODEL_HCA_HEAD_DIM;
static const uint32_t kMlaNope = SPARK_ERNIE55_MODEL_MLA_QK_NOPE, kRope = SPARK_ERNIE55_MODEL_MLA_QK_ROPE;
static const uint32_t kMlaQk = SPARK_ERNIE55_MODEL_MLA_QK_DIM, kMlaV = SPARK_ERNIE55_MODEL_MLA_V_DIM,
	kSlot = SPARK_ERNIE55_MODEL_SLOT;
static const uint32_t kExperts = SPARK_ERNIE55_MODEL_EXPERTS, kTopK = SPARK_ERNIE55_MODEL_TOP_K;
static const uint32_t kMoeLatent = SPARK_ERNIE55_MODEL_MOE_LATENT, kMoeInter = SPARK_ERNIE55_MODEL_MOE_INTER;
static const uint32_t kHcMult = SPARK_ERNIE55_MODEL_HC_MULT, kHcMix = SPARK_ERNIE55_MODEL_HC_MIX,
	kHcFlat = SPARK_ERNIE55_MODEL_HC_FLAT;
static const uint32_t kIdxHeads = SPARK_ERNIE55_MODEL_INDEX_HEADS, kIdxDim = SPARK_ERNIE55_MODEL_INDEX_DIM,
	kIdxTopk = SPARK_ERNIE55_MODEL_INDEX_TOPK;
static const float kEps = SPARK_ERNIE55_MODEL_RMS_EPS, kHcEps = SPARK_ERNIE55_MODEL_HC_EPS;

typedef struct Ernie55Layer
{
	SparkDeviceHyper hyper[2];
	SparkTensor input_norm, post_norm, q_a_norm, kv_norm, sinks, router, router_bias, router_scale, latent_norm;
	SparkDeviceWeight q_a, q_b, kv_a, o_gate, wo_a, wo_b, fc1_latent, fc2_latent;
	SparkDeviceLatentAttentionWeights dsa_attn;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertMatrix gate, up, down;
} Ernie55Layer;

typedef struct Ernie55State
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, local_heads, dense_rows, shared_rows, latent_rows, local_experts;
	SparkDeviceLatentAttentionShape dsa_shape;
	SparkDeviceLatentAttentionRope dsa_rope;
	SparkHeadRopeParams hca_q_rope, hca_k_rope;
	SparkIndexerShape index_shape;
	SparkDeviceHyper head_hc;
	SparkTensor hca_inv_freq, dsa_inv_freq;
	SparkTensor streams, pre, post, comb, mixed, normed, partial, shared_out, router_logits;
	SparkTensor q_lora, hca_q, hca_kv, hca_out, moe_lat, moe_lat_local;
	Ernie55Layer layers[E55_LAYERS];
	SparkDeviceLatentAttentionScratch dsa_scratch;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} Ernie55State;

static void Ernie55PreInit(void *raw,
	const void *variant) { ((Ernie55State *)raw)->tp_degree = *(const uint32_t *)variant; }

static void Ernie55Shapes(void *raw)
{
	Ernie55State *s = (Ernie55State *)raw;
	s->local_heads = kHeads / s->tp_degree;
	s->index_shape = (SparkIndexerShape){ .heads = kIdxHeads, .head_dimension = kIdxDim,
		.key_norm = SPARK_INDEXER_NORM_LAYER,
		.key_norm_epsilon = kEps, .score_scale = 1.0f / sqrtf((float)(kIdxHeads * kIdxDim)), .topk = kIdxTopk,
			.key_ratio = 1u,
		.query_stride = kIdxHeads * kIdxDim, .weight_stride = kIdxHeads, .key_stride = kIdxDim };
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_ernie55_device", .hidden = kHidden, .vocab = kVocab,
		.layers = E55_LAYERS,
		.kv_layers = E55_LAYERS, .kv_heads = 1u, .kv_head_dimension = kSlot, .pack_alignment = E55_ALIGN,
			.epsilon = kEps,
		.projection = SPARK_PROJECTION_GEMV, .index_layers = SPARK_ERNIE55_MODEL_DSA_LAYERS,
		.index_page_bytes = SparkIndexerCacheBytes(&s->index_shape, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS) };
	s->dsa_shape = (SparkDeviceLatentAttentionShape){ .heads = kHeads, .nope = kMlaNope, .rope = kRope,
		.latent = kKvLora,
		.value_dimension = kMlaV, .rope_theta = SPARK_ERNIE55_MODEL_ROPE_THETA, .epsilon = kEps,
			.scale = 1.0f / sqrtf((float)kMlaQk),
		.head_gate = SPARK_LATENT_GATE_ELEMENT, .query_lora = kQLora, .norm_bf16 = 1u, .sinks = 1u, .tensor_prefix = "",
			.norm_a_name = 1u, .gate_query_lora = 1u };
}

static SparkStatus Ernie55Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Ernie55State *state = (Ernie55State *)raw;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = {
		{ "hidden", kHidden }, { "layers", E55_LAYERS },
		{ "hca_layers", SPARK_ERNIE55_MODEL_HCA_LAYERS }, { "dsa_layers", SPARK_ERNIE55_MODEL_DSA_LAYERS },
		{ "vocab_rows", SparkCeilDivU32(kVocab, state->tp_degree) }, { "experts", kExperts },
		{ "top_k", kTopK }, { "moe_intermediate", kMoeInter }
	};
	const SdsMoePackCfg pack_cfg = {
		&state->base.stage, cfg, (uint32_t)(sizeof(cfg) / sizeof(cfg[0])),
		&state->dense_rows, &state->shared_rows, &state->latent_rows, &state->local_experts, 0,
		"ernie55 pack lacks nonzero row dimensions"
	};
	return SdsConfigureMoePack(&pack_cfg);
}

static uint32_t Ernie55ScratchDsa(Ernie55State *state, SparkDeviceStageSlice *slices, uint32_t count)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, heads = state->local_heads;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->shared_rows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * kQLora * 2u, &state->dsa_scratch.query_lora },
		{ rows * heads * kMlaQk * 2u, &state->dsa_scratch.query },
		{ rows * kSlot * 2u, &state->dsa_scratch.kv },
		{ rows * heads * kMlaV * 2u, &state->dsa_scratch.gate },
		{ rows * heads * kSlot * 2u, &state->dsa_scratch.packed },
		{ SparkOpsAttentionScratchBytes(s->max_rows, state->local_heads, kHcaDim, s->max_positions),
			&state->dsa_scratch.records },
		{ rows * heads * kKvLora * 2u, &state->dsa_scratch.latent },
		{ rows * heads * kMlaV * 2u, &state->dsa_scratch.value },
		{ rows * kMoeLatent * 2u, &state->moe_lat },
		{ rows * state->latent_rows * 2u, &state->moe_lat_local },
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up },
		{ rows * ffn * 2u, &state->ffn_scratch.act },
		{ SparkDeviceStageMax(2u * ffn, heads * kHcaDim) * kHidden * 2u, &s->dequant }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan);
}

static uint32_t Ernie55ScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Ernie55State *state = (Ernie55State *)raw;
	const uint64_t rows = state->base.stage.max_rows, heads = state->local_heads, routes = rows * kTopK;
	const SparkDeviceStageSlice plan[] = {
		{ rows * kHcFlat * 2u, &state->streams }, { rows * kHcMult * sizeof(float), &state->pre },
		{ rows * kHcMult * sizeof(float), &state->post }, { rows * kHcMult * kHcMult * sizeof(float), &state->comb },
		{ rows * kHidden * 2u, &state->mixed }, { rows * kHidden * 2u, &state->normed },
		{ rows * kHidden * 2u, &state->partial }, { rows * kHidden * 2u, &state->shared_out },
		{ rows * 2u * kExperts * sizeof(float), &state->router_logits }, { rows * kQLora * 2u, &state->q_lora },
		{ rows * heads * kHcaDim * 2u, &state->hca_q }, { rows * kHcaDim * 2u, &state->hca_kv },
		{ rows * heads * kHcaDim * 2u, &state->hca_out }
	};
	const uint32_t cnt = Ernie55ScratchDsa(state, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, kMoeLatent, slices, cnt);
}

static SparkStatus Ernie55AfterReserve(void *raw, const SparkStageRunnerModelOpen *request) {
	Ernie55State *s = (Ernie55State *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&s->dsa_shape, s->local_heads, &s->dsa_rope);
	s->hca_q_rope = s->dsa_rope.key;
	s->hca_q_rope.heads = s->local_heads;
	s->hca_q_rope.input_stride = s->hca_q_rope.output_stride = s->local_heads * kHcaDim;
	s->hca_q_rope.input_offset = kHcaDim - kRope;
	s->hca_q_rope.input_head_stride = s->hca_q_rope.output_head_stride = kHcaDim;
	s->hca_k_rope = s->hca_q_rope;
	s->hca_k_rope.heads = 1u;
	s->hca_k_rope.input_stride = s->hca_k_rope.output_stride = kHcaDim;
	return SPARK_STATUS_OK;
}

typedef struct Ernie55ExpertSpec
{
	const char *name;
	uint64_t rows;
	uint64_t cols;
	SparkDeviceExpertMatrix *m;
} Ernie55ExpertSpec;

static SparkStatus Ernie55BindExpert(Ernie55State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	Ernie55ExpertSpec spec)
{
	SparkDeviceStage *s = &state->base.stage;
	if ( SparkDeviceStageBindExpertMxfp4(s, w, i, spec.name, ".", state->local_experts, kTopK, spec.rows, spec.cols,
		SPARK_MXFP4_GROUP, spec.m) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	return SparkDeviceStageBindExpertMatrix(s, w, i, spec.name, "fp8_e4m3", ".", "f32", SPARK_WEIGHT_CODEC_FP8_E4M3, 0u,
		state->local_experts, kTopK, (uint64_t)state->local_experts * spec.rows * spec.cols,
		(uint64_t)state->local_experts * (spec.rows / E55_FP8_BLOCK) * (spec.cols / E55_FP8_BLOCK) * sizeof(float),
		spec.m);
}

static SparkStatus Ernie55BindDsa(Ernie55State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	SparkStatus st)
{
	SparkDeviceStage *s = &state->base.stage;
	Ernie55Layer *l = &state->layers[i];
	const uint32_t lh = state->local_heads;
	const SdsWeightSpec ws[] = {
		{ "q_a", kQLora, kHidden, &l->dsa_attn.query_down },
		{ "q_b", lh * kMlaQk, kQLora, &l->dsa_attn.query },
		{ "kv_a", kSlot, kHidden, &l->dsa_attn.kv },
		{ "o_gate", lh * kMlaV, kQLora, &l->dsa_attn.gate },
		{ "wo_b", kHidden, lh * kMlaV, &l->dsa_attn.out }
	};
	const SdsTensorSpec ts[] = {
		{ "q_a_norm", "bf16", (uint64_t)kQLora * 2u, &l->dsa_attn.query_norm },
		{ "kv_norm", "bf16", (uint64_t)kKvLora * 2u, &l->dsa_attn.kv_norm },
		{ "uk", "bf16", (uint64_t)lh * kKvLora * kMlaNope * 2u, &l->dsa_attn.key_up },
		{ "uv", "bf16", (uint64_t)lh * kMlaV * kKvLora * 2u, &l->dsa_attn.value_up },
		{ "attn_sink", "f32", (uint64_t)lh * sizeof(float), &l->dsa_attn.sinks }
	};
	SPARK_TRY(st, SdsBindLayerWeights(s, w, i, ws, 5u));
	SPARK_TRY(st, SdsBindLayerTensors(s, w, i, ts, 5u));
	return st;
}

static SparkStatus Ernie55BindHca(Ernie55State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	SparkStatus st)
{
	SparkDeviceStage *s = &state->base.stage;
	Ernie55Layer *l = &state->layers[i];
	const uint32_t lh = state->local_heads, o_cols = SPARK_ERNIE55_MODEL_O_WIDTH / state->tp_degree;
	const SdsWeightSpec ws[] = {
		{ "q_a", kQLora, kHidden, &l->q_a },
		{ "q_b", lh * kHcaDim, kQLora, &l->q_b },
		{ "kv_a", kHcaDim, kHidden, &l->kv_a },
		{ "o_gate", o_cols, kQLora, &l->o_gate },
		{ "wo_b", kHidden, o_cols, &l->wo_b }
	};
	const SdsTensorSpec ts[] = {
		{ "q_a_norm", "bf16", (uint64_t)kQLora * 2u, &l->q_a_norm },
		{ "kv_norm", "bf16", (uint64_t)kHcaDim * 2u, &l->kv_norm },
		{ "attn_sink", "f32", (uint64_t)lh * sizeof(float), &l->sinks }
	};
	SPARK_TRY(st, SdsBindLayerWeights(s, w, i, ws, 5u));
	SPARK_TRY(st, SdsBindLayerTensors(s, w, i, ts, 3u));
	return st;
}

static SparkStatus Ernie55BindMoe(Ernie55State *state, const SparkStageRunnerDeviceWeights *w,
	uint32_t i, Ernie55Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const SdsTensorSpec mt[] = {
		{ "router", "bf16", (uint64_t)2u * kExperts * kHidden * 2u, &l->router },
		{ "router_bias", "f32", (uint64_t)kExperts * sizeof(float), &l->router_bias },
		{ "router_scale", "f32", (uint64_t)kExperts * sizeof(float), &l->router_scale },
		{ "latent_norm", "bf16", (uint64_t)kMoeLatent * 2u, &l->latent_norm }
	};
	SparkStatus st = SdsBindLayerTensors(s, w, i, mt, 4u);
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "fc1_latent", kMoeLatent, kHidden, &l->fc1_latent));
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "fc2_latent", kHidden, state->latent_rows, &l->fc2_latent));
	SPARK_TRY(st, SparkDeviceFfnBindNamed(s, w, i, "shared_gate_up", "shared_down", state->shared_rows, &l->shared));
	SPARK_TRY(st, Ernie55BindExpert(state, w, i, (Ernie55ExpertSpec){ "moe_w1", kMoeInter, kMoeLatent, &l->gate }));
	SPARK_TRY(st, Ernie55BindExpert(state, w, i, (Ernie55ExpertSpec){ "moe_w3", kMoeInter, kMoeLatent, &l->up }));
	SPARK_TRY(st, Ernie55BindExpert(state, w, i, (Ernie55ExpertSpec){ "moe_w2", kMoeLatent, kMoeInter, &l->down }));
	return st;
}

static SparkStatus Ernie55BindLayer(Ernie55State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	Ernie55Layer *l = &state->layers[i];
	SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, "input_norm", "bf16", (uint64_t)kHidden * 2u,
		&l->input_norm);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "post_norm", "bf16", (uint64_t)kHidden * 2u, &l->post_norm));
	SPARK_TRY(st, SparkDeviceStageBindLayerHyper(s, w, i, "attn_hc", "_", kHcMix, kHcFlat, 3u, &l->hyper[0]));
	SPARK_TRY(st, SparkDeviceStageBindLayerHyper(s, w, i, "ffn_hc", "_", kHcMix, kHcFlat, 3u, &l->hyper[1]));
	st = SparkErnie55IsDsa(i) != 0u ? Ernie55BindDsa(state, w, i, st) : Ernie55BindHca(state, w, i, st);
	if ( st != SPARK_STATUS_OK )
		return st;
	return i == 0u ? SparkDeviceFfnBind(s, w, i, state->dense_rows, &l->ffn) : Ernie55BindMoe(state, w, i, l);
}

static SparkStatus Ernie55BindWeights(void *raw, const SparkStageRunnerDeviceWeights *w) {
	Ernie55State *state = (Ernie55State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus st = SparkDeviceStageTensor(s, w, "hca_inv_freq", "f32", (uint64_t)(kRope / 2u) * sizeof(float),
		&state->hca_inv_freq);
	SPARK_TRY(st, SparkDeviceStageTensor(s, w, "dsa_inv_freq", "f32", (uint64_t)(kRope / 2u) * sizeof(float),
		&state->dsa_inv_freq));
	SPARK_TRY(st, SparkDeviceStageBindHyper(s, w, "mhc_contract", "_", kHcMult, kHcFlat, 1u, &state->head_hc));
	for ( uint32_t i = 0u; i < E55_LAYERS && st == SPARK_STATUS_OK; i++ ) st = Ernie55BindLayer(state, w, i);
	return st;
}

static SparkStatus Ernie55HcaProj(Ernie55State *state, const SparkDeviceFrame *frame, const Ernie55Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, qw = state->local_heads * kHcaDim;
	const uint64_t roff = (uint64_t)(kHcaDim - kRope) * 2u;
	const SparkNormParams qn = SparkDeviceStageNormParams(rows, kQLora, kEps);
	const SparkNormParams kvn = SparkDeviceStageNormParams(rows, kHcaDim, kEps);
	SparkHeadRopeParams qr = state->hca_q_rope, kr = state->hca_k_rope;
	qr.rows = kr.rows = rows;
	SparkStatus st = SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &l->q_a, state->q_lora, kQLora,
		rows, kHidden, kQLora);
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->q_lora, l->q_a_norm, state->q_lora, &qn));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->q_lora, kQLora, &l->q_b, state->hca_q, qw, rows,
		kQLora, qw));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &l->kv_a, state->hca_kv, kHcaDim,
		rows, kHidden, kHcaDim));
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->hca_kv, l->kv_norm, state->hca_kv, &kvn));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->hca_q, state->hca_q, frame->t.positions,
		SparkTensorSlice(state->hca_q, roff, state->hca_q.bytes - roff), &qr));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->hca_kv, state->hca_kv, frame->t.positions,
		SparkTensorSlice(state->hca_kv, roff, state->hca_kv.bytes - roff), &kr));
	return st;
}

static SparkStatus Ernie55HcaAttn(Ernie55State *state, const SparkDeviceFrame *frame, const Ernie55Layer *l,
	uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, lh = state->local_heads, qw = lh * kHcaDim;
	const uint32_t o_cols = SPARK_ERNIE55_MODEL_O_WIDTH / state->tp_degree;
	SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame->t, i);
	const SparkKvParams kvp = SdsMakePagedKvParams(rows, 1u, kHcaDim, kHcaDim, &paged);
	const SparkAttentionParams ap = {
		.rows = rows, .heads = lh, .kv_heads = 1u, .head_dimension = kHcaDim, .page_slots = paged.page_slots,
		.pages_per_sequence = paged.pages_per_sequence, .pool_pages = paged.pool_pages, .query_stride = qw,
		.output_stride = qw, .scale = 1.0f / sqrtf((float)kHcaDim), .row_exact = s->step_exact, .has_sinks = 1u,
		.window = SPARK_ERNIE55_MODEL_SLIDING_WINDOW
	};
	SparkStatus st = Ernie55HcaProj(state, frame, l);
	paged.kv_heads = 1u;
	SPARK_TRY(st, SparkOpsKvStore(s->ops, frame->queue, &paged, state->hca_kv, state->hca_kv, &kvp));
	SPARK_TRY(st, SparkOpsAttention(s->ops, frame->queue, &paged, state->hca_q, state->hca_q, &l->sinks,
		state->dsa_scratch.records, state->hca_out, &ap, frame->t.host_positions, frame->t.host_sequence_of_row));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->q_lora, kQLora, &l->o_gate, state->dsa_scratch.gate,
		o_cols, rows, kQLora, o_cols));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->dsa_scratch.gate, o_cols, &l->wo_b, state->partial,
		kHidden, rows, o_cols, kHidden));
	return st;
}

static SparkStatus Ernie55MoeFinish(Ernie55State *state, const SparkDeviceFrame *frame, const Ernie55Layer *l,
	SparkStatus st)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const uint64_t lat_bytes = (uint64_t)state->latent_rows * sizeof(uint16_t);
	const uint64_t lat_off = (uint64_t)s->tp_rank * lat_bytes;
	for ( uint32_t r = 0u; r < rows && st == SPARK_STATUS_OK; r++ )
		st = SparkDeviceCopy(frame->queue,
			SparkTensorSlice(state->moe_lat_local, (uint64_t)r * lat_bytes, lat_bytes).range,
			SparkTensorSlice(state->moe_lat, (uint64_t)r * kMoeLatent * sizeof(uint16_t) + lat_off, lat_bytes).range,
			lat_bytes);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->moe_lat_local, state->latent_rows, &l->fc2_latent,
		state->partial, kHidden, rows, state->latent_rows, kHidden));
	SPARK_TRY(st, SparkDeviceGatedFfn(s, frame->queue, state->shared_rows, SPARK_GATED_SILU, 0.0f, &frame->t,
		&l->shared, &state->ffn_scratch, state->normed, state->shared_out));
	SPARK_TRY(st, SparkOpsAddRows(s->ops, frame->queue, state->partial, state->shared_out, rows, kHidden, kHidden,
		kHidden));
	return st;
}

static SparkStatus Ernie55Moe(Ernie55State *state, const SparkDeviceFrame *frame, const Ernie55Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkNormParams ln = SparkDeviceStageNormParams(rows, kMoeLatent, kEps);
	const SparkDeviceRoutedFfnShape ffn = {
		state->local_experts, kTopK, kMoeInter, SPARK_GATED_SILU, 1u, 0.0f, 0.0f, kMoeLatent
	};
	SparkRouteParams route;
	SparkTensor router0 = SparkTensorSlice(l->router, 0u, (uint64_t)kExperts * kHidden * 2u);
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, router0, l->router_bias,
		state->router_logits, &state->experts, rows, kHidden, kExperts, state->local_experts, kTopK,
		state->tp_degree, 1.0f, 1u, 0u, 0u, 0u, kMoeLatent, &route);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &l->fc1_latent, state->moe_lat,
		kMoeLatent, rows, kHidden, kMoeLatent));
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->moe_lat, l->latent_norm, state->moe_lat, &ln));
	SPARK_TRY(st, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->gate, &l->up, &l->down, &state->experts,
		state->moe_lat));
	SPARK_TRY(st, SparkOpsRouteCombine(s->ops, frame->queue, state->experts.out, state->moe_lat, &route));
	SPARK_TRY(st, SparkDeviceStageAllReduceWidth(s, frame->queue, state->moe_lat, rows, kMoeLatent));
	return Ernie55MoeFinish(state, frame, l, st);
}

static SparkStatus Ernie55FinishSublayer(Ernie55State *state, const SparkDeviceFrame *frame,
	const SparkHcParams *hcp)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus st = SparkDeviceStageAllReduce(s, frame->queue, state->partial, frame->t.rows);
	SPARK_TRY(st, SparkOpsHcPostComb(s->ops, frame->queue, state->streams, state->post, state->comb, state->partial, hcp));
	return st;
}

static SparkStatus Ernie55LayerStep(Ernie55State *state, const SparkDeviceFrame *frame,
	const SparkHcParams *hcp, const SparkNormParams *norm, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	const Ernie55Layer *l = &state->layers[i];
	SparkStatus st = SparkOpsHcSite(s->ops, frame->queue, state->streams, l->hyper[0].fn, l->hyper[0].base,
		l->hyper[0].scale, state->post, state->comb, state->mixed, hcp);
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->mixed, l->input_norm, state->normed, norm));
	SPARK_TRY(st, SparkErnie55IsDsa(i) != 0u
		? SparkDeviceLatentAttention(s, frame->queue, &state->dsa_shape, &state->dsa_rope, &frame->t, &l->dsa_attn, i,
			&state->dsa_scratch, state->normed, state->partial)
		: Ernie55HcaAttn(state, frame, l, i));
	SPARK_TRY(st, Ernie55FinishSublayer(state, frame, hcp));
	SPARK_TRY(st, SparkOpsHcSite(s->ops, frame->queue, state->streams, l->hyper[1].fn, l->hyper[1].base,
		l->hyper[1].scale, state->post, state->comb, state->mixed, hcp));
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->mixed, l->post_norm, state->normed, norm));
	SPARK_TRY(st, i == 0u
		? SparkDeviceGatedFfn(s, frame->queue, state->dense_rows, SPARK_GATED_SILU, 0.0f, &frame->t, &l->ffn,
			&state->ffn_scratch, state->normed, state->partial)
		: Ernie55Moe(state, frame, l));
	SPARK_TRY(st, Ernie55FinishSublayer(state, frame, hcp));
	if ( st == SPARK_STATUS_OK ) {
		SparkDeviceStageLayerDone(s, i);
		st = SparkDeviceStageDumpRows(s, frame->queue, &frame->t, state->streams, kHcFlat, i);
	}
	return st;
}

static SparkStatus Ernie55Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Ernie55State *state = (Ernie55State *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const SparkHcParams hcp = {
		.rows = frame.t.rows, .streams = kHcMult, .width = kHidden, .mixes = kHcMix, .norm_epsilon = kEps,
		.hc_epsilon = kHcEps, .post_magnitude = 2.0f, .iterations = SPARK_ERNIE55_MODEL_HC_SINKHORN_ITERS
	};
	const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, kHidden, kEps);
	SPARK_TRY(st, SparkDeviceStageHyperExpand(s, frame.queue, frame.t.hidden, state->streams, frame.t.rows, kHcMult,
		kHidden));
	for ( uint32_t i = 0u; i < E55_LAYERS && st == SPARK_STATUS_OK; i++ )
		st = Ernie55LayerStep(state, &frame, &hcp, &norm, i);
	if ( st == SPARK_STATUS_OK ) {
		SparkHcParams head_p = hcp;
		head_p.mixes = kHcMult;
		st = SparkOpsHcMix(s->ops, frame.queue, state->streams, state->head_hc.fn, state->head_hc.base,
			state->head_hc.scale, state->post, frame.t.hidden, &head_p);
	}
	return st;
}

static SparkStatus Ernie55KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue) {
	SparkDeviceStage *s = &((Ernie55State *)model)->base.stage;
	SparkDeviceKeepTensors keep;
	SparkDeviceStepTensors frame;
	SparkStatus st = SparkDeviceStageKeepTables(s, step, kept, &keep);
	if ( st != SPARK_STATUS_OK || step->tree == 0u || keep.moves == 0u ) return st;
	SPARK_TRY(st, SparkDeviceStageStepTables(s, step, &frame));
	for ( uint32_t i = 0u; i < E55_LAYERS && st == SPARK_STATUS_OK; i++ ) {
		SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame, i);
		const uint32_t dsa = SparkErnie55IsDsa(i);
		SparkKvParams mv = { keep.moves, 1u, dsa ? kSlot : kHcaDim, paged.page_slots, paged.pages_per_sequence, 0u, 0u,
			0u, paged.pool_pages, dsa ? kKvLora : kHcaDim, 0u, 0u };
		paged.kv_heads = 1u;
		st = SparkOpsKvMove(s->ops, queue, &paged, keep.move_sources, keep.move_destinations, &mv);
	}
	for ( uint32_t i = 0u; i < SPARK_ERNIE55_MODEL_DSA_LAYERS && st == SPARK_STATUS_OK; i++ ) {
		SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame, 0u);
		SparkKvParams mv = { keep.moves, 1u, kIdxDim / 2u, paged.page_slots, paged.pages_per_sequence, 0u, 0u, 0u,
			paged.pool_pages, kIdxDim / 2u, 0u, 0u };
		paged.pool = SparkDeviceStageIndexCache(s, i).pool;
		paged.kv_heads = 1u;
		st = SparkOpsKvMove(s->ops, queue, &paged, keep.move_sources, keep.move_destinations, &mv);
	}
	return st;
}

static const SparkDeviceStageSpec ernie55_device_spec = { sizeof(Ernie55State), 1u, Ernie55PreInit, Ernie55Shapes,
	Ernie55Configure,
	0, Ernie55ScratchSlices, Ernie55AfterReserve, Ernie55BindWeights, 0, 0 };
static SparkStatus Ernie55BindDevice(void *m, const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&ernie55_device_spec, m, w, g); }

static const uint32_t ernie55_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkErnie55FlashDeviceStageModelAt, Ernie55, ernie55_flash,
	"sparkpipe_ernie55_device", "ernie-5.5-flash",
	&ernie55_device_spec, ernie55_tp_degrees, SparkDeviceStageClose, Ernie55Step, Ernie55KeepRows, Ernie55BindDevice)
