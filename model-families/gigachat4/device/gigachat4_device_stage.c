#include <math.h>
#include <stdio.h>

#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "sparkpipe/spark_device_stage_ext.h"
#include "sparkpipe/spark_gigachat4_device_stage.h"
#include "sparkpipe/spark_gigachat4_model.h"
#include "sparkpipe/spark_rope_plan.h"

#define GC4_ALIGN 128u
#define GC4_FP8_BLOCK 128u
#define GC4_VOCAB SPARK_GIGACHAT4_MODEL_VOCAB
#define GC4_Q_LORA SPARK_GIGACHAT4_MODEL_Q_LORA
#define GC4_KV_LORA SPARK_GIGACHAT4_MODEL_KV_LORA
#define GC4_QK_NOPE SPARK_GIGACHAT4_MODEL_QK_NOPE
#define GC4_QK_ROPE SPARK_GIGACHAT4_MODEL_QK_ROPE
#define GC4_QK_DIM SPARK_GIGACHAT4_MODEL_QK_DIM
#define GC4_V_DIM SPARK_GIGACHAT4_MODEL_V_DIM
#define GC4_SLOT SPARK_GIGACHAT4_MODEL_SLOT
#define GC4_IDX_HEADS SPARK_GIGACHAT4_MODEL_INDEX_HEADS
#define GC4_IDX_DIM SPARK_GIGACHAT4_MODEL_INDEX_DIM
#define GC4_IDX_WIDTH SPARK_GIGACHAT4_MODEL_INDEX_WIDTH
#define GC4_IDX_TOPK SPARK_GIGACHAT4_MODEL_INDEX_TOPK
#define GC4_GDN_K_DIM SPARK_GIGACHAT4_MODEL_GDN_KEY_DIM
#define GC4_GDN_V_DIM SPARK_GIGACHAT4_MODEL_GDN_VAL_DIM
#define GC4_GDN_CONV SPARK_GIGACHAT4_MODEL_GDN_CONV
#define GC4_NORM_RANK SPARK_GIGACHAT4_MODEL_NORM_RANK
#define GC4_TOP_K SPARK_GIGACHAT4_MODEL_TOP_K
#define GC4_EPS SPARK_GIGACHAT4_MODEL_RMS_EPS
#define GC4_NORM_GATE SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT
#define GC4_ROUTED_SCALE SPARK_GIGACHAT4_MODEL_ROUTED_SCALE
#define GC4_SWIGLU_LIMIT SPARK_GIGACHAT4_MODEL_SWIGLU_LIMIT
#define GC4_TAG "sparkpipe_gigachat4_device"

typedef struct Gc4DeviceVariant
{
	uint32_t tp_degree, hidden, layers, full_layers, gdn_layers, dense_layers;
	uint32_t dense_inter, moe_inter, experts, heads, gdn_k_heads, gdn_v_heads;
	float alpha_q, alpha_kv;
} Gc4DeviceVariant;

typedef struct Gc4GatedNormWeights
{
	SparkTensor weight, gate_up, gate_down;
} Gc4GatedNormWeights;

typedef struct Gc4NormCall
{
	SparkTensor src;
	uint32_t in_stride;
	const Gc4GatedNormWeights *norm;
	SparkTensor dst;
	uint32_t out_stride, rows, dim;
	float scale;
	uint32_t mode;
} Gc4NormCall;

typedef struct Gc4DeviceLayer
{
	Gc4GatedNormWeights in_norm, post_attn_norm, pre_mlp_norm, post_mlp_norm, q_a_norm, kv_a_norm;
	SparkDeviceLatentAttentionWeights attn;
	SparkDeviceWeight index_q;
	SparkTensor index_k, index_k_norm, index_weights;
	SparkDeviceGatedDeltaWeights gdn;
	SparkDeviceFfnWeights ffn, shared;
	SparkTensor router, router_bias;
	SparkDeviceExpertMatrix gate, up, down;
	uint32_t is_full, full_slot, gdn_slot;
} Gc4DeviceLayer;

typedef struct Gc4DeviceState
{
	SparkDeviceStageBase base;
	const Gc4DeviceVariant *v;
	uint32_t dense_rows, shared_rows, local_experts, is_fp8;
	SparkDeviceLatentAttentionShape attn_shape;
	SparkDeviceLatentAttentionRope attn_rope;
	SparkDeviceGatedDeltaShape gdn_shape;
	SparkIndexerShape index_shape;
	SparkHeadRopeParams index_query_rope, index_key_rope;
	Gc4GatedNormWeights final_norm;
	Gc4DeviceLayer layers[SPARK_GIGACHAT4_MODEL_MAX_LAYERS];
	SparkTensor normed, partial, shared_out, router_logits, gn_hv, gn_up, gn_gate;
	SparkDeviceLatentAttentionScratch attn;
	SparkDeviceGatedDeltaScratch gdn;
	SparkTensor index_key, index_query, index_weights, index_scores, selected;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} Gc4DeviceState;

SDS_PRE_INIT_PTR(Gc4PreInit, Gc4DeviceState, Gc4DeviceVariant, v)

static uint32_t Gc4LocalHeads(const Gc4DeviceState *s)
{
	return s->v->heads / s->v->tp_degree;
}

static SparkHeadRopeParams Gc4IndexRope(uint32_t heads, const float *table)
{
	SparkHeadRopeParams p = {
		.heads = heads, .head_dimension = GC4_QK_ROPE, .rope_dimension = GC4_QK_ROPE,
		.input_stride = heads * GC4_IDX_DIM, .output_stride = heads * GC4_IDX_DIM,
		.input_head_stride = GC4_IDX_DIM, .output_head_stride = GC4_IDX_DIM,
		.plain = 1u, .interleaved = 1u, .scale = 1.0f
	};
	for ( uint32_t pair = 0u; pair < GC4_QK_ROPE / 2u; pair++ )
		p.inverse_frequency[pair] = table[pair];
	return p;
}

static void Gc4Shapes(void *raw)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	const Gc4DeviceVariant *v = state->v;
	float table[SPARK_KERNEL_ROPE_PAIRS];
	state->index_shape = (SparkIndexerShape){
		.heads = GC4_IDX_HEADS, .head_dimension = GC4_IDX_DIM, .key_norm = SPARK_INDEXER_NORM_NONE,
		.key_norm_epsilon = GC4_EPS, .score_scale = SPARK_GIGACHAT4_MODEL_IDX_QK_SCALE,
		.weight_scale = SPARK_GIGACHAT4_MODEL_IDX_WSCALE, .topk = GC4_IDX_TOPK, .key_ratio = 1u,
		.query_stride = GC4_IDX_WIDTH, .weight_stride = GC4_IDX_HEADS, .key_stride = GC4_IDX_DIM
	};
	state->base.shape = (SparkDeviceStageShape){
		.tag = GC4_TAG, .hidden = v->hidden, .vocab = GC4_VOCAB, .layers = v->layers,
		.kv_layers = v->full_layers, .kv_heads = 1u, .kv_head_dimension = GC4_SLOT, .pack_alignment = GC4_ALIGN,
		.epsilon = GC4_EPS, .projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u,
		.logit_softcap = SPARK_GIGACHAT4_MODEL_LOGIT_SOFTCAP, .logit_scale = 1.0f, .index_layers = v->full_layers,
		.index_page_bytes = SparkIndexerCacheBytes(&state->index_shape, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS)
	};
	state->attn_shape = (SparkDeviceLatentAttentionShape){
		.heads = v->heads, .nope = GC4_QK_NOPE, .rope = GC4_QK_ROPE, .latent = GC4_KV_LORA,
		.value_dimension = GC4_V_DIM, .rope_theta = SPARK_GIGACHAT4_MODEL_ROPE_THETA, .epsilon = GC4_EPS,
		.scale = SPARK_GIGACHAT4_MODEL_MLA_QK_SCALE, .head_gate = SPARK_LATENT_GATE_ELEMENT, .query_lora = GC4_Q_LORA,
		.norm_bf16 = 1u, .tensor_prefix = "attn_", .rope_factor = (float)SPARK_GIGACHAT4_MODEL_YARN_FACTOR,
		.rope_beta_fast = (float)SPARK_GIGACHAT4_MODEL_YARN_BETA_FAST,
		.rope_beta_slow = (float)SPARK_GIGACHAT4_MODEL_YARN_BETA_SLOW,
		.rope_original = (uint32_t)SPARK_GIGACHAT4_MODEL_YARN_ORIG, .norm_a_name = 1u
	};
	state->gdn_shape = (SparkDeviceGatedDeltaShape){
		.key_heads = v->gdn_k_heads / v->tp_degree, .value_heads = v->gdn_v_heads / v->tp_degree,
		.key_dimension = GC4_GDN_K_DIM, .value_dimension = GC4_GDN_V_DIM,
		.conv_taps = GC4_GDN_CONV, .epsilon = GC4_EPS, .sigmoid_gate = 1u
	};
	SparkRopeYarnRampTable(table, GC4_QK_ROPE, (float)SPARK_GIGACHAT4_MODEL_ROPE_THETA,
		(float)SPARK_GIGACHAT4_MODEL_YARN_FACTOR, (float)SPARK_GIGACHAT4_MODEL_YARN_BETA_FAST,
		(float)SPARK_GIGACHAT4_MODEL_YARN_BETA_SLOW, (uint32_t)SPARK_GIGACHAT4_MODEL_YARN_ORIG);
	state->index_query_rope = Gc4IndexRope(GC4_IDX_HEADS, table);
	state->index_key_rope = Gc4IndexRope(1u, table);
}

static uint32_t Gc4RecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	const Gc4DeviceState *state = (const Gc4DeviceState *)raw;
	pools[SPARK_DEVICE_GATED_DELTA_STATE_POOL] = (SparkDeviceStageRecurrentPlan){
		state->v->gdn_layers, SparkDeviceGatedDeltaStateBytes(&state->gdn_shape)
	};
	pools[SPARK_DEVICE_GATED_DELTA_WINDOW_POOL] = (SparkDeviceStageRecurrentPlan){
		state->v->gdn_layers, SparkDeviceGatedDeltaWindowBytes(&state->gdn_shape)
	};
	return SPARK_DEVICE_GATED_DELTA_POOLS;
}

static SparkStatus Gc4Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	if ( v->heads % v->tp_degree != 0u || v->gdn_k_heads % v->tp_degree != 0u || v->gdn_v_heads % v->tp_degree != 0u )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_UNSUPPORTED,
			"gigachat4 tp_degree must divide attention and gdn heads");
	const SparkDeviceStageConfigValue cfg[] = {
		{ "hidden", v->hidden }, { "layers", v->layers }, { "full_layers", v->full_layers },
		{ "gdn_layers", v->gdn_layers }, { "dense_layers", v->dense_layers },
		{ "vocab_rows", SparkCeilDivU32(GC4_VOCAB, v->tp_degree) },
		{ "experts", v->experts }, { "top_k", GC4_TOP_K }, { "moe_intermediate", v->moe_inter }
	};
	const SdsMoePackCfg pack_cfg = {
		s, cfg, 9u, &state->dense_rows, &state->shared_rows, 0, &state->local_experts, &state->is_fp8,
		"gigachat4 pack needs nonzero dense_rows, shared_rows and local_experts"
	};
	return SdsConfigureMoePack(&pack_cfg);
}

static uint32_t Gc4ScratchTail(Gc4DeviceState *state, SparkDeviceStageSlice *slices, uint32_t count)
{
	SparkDeviceStage *s = &state->base.stage;
	const Gc4DeviceVariant *v = state->v;
	const uint32_t lh = Gc4LocalHeads(state), mix = SparkDeviceGatedDeltaMix(&state->gdn_shape);
	const uint32_t vals = SparkDeviceGatedDeltaValues(&state->gdn_shape);
	const uint64_t rows = s->max_rows, hidden = v->hidden, ffn = SparkDeviceStageMax(state->dense_rows,
			state->shared_rows);
	const uint64_t attn_rec = SparkDeviceStageMax(
		SparkOpsAttentionScratchBytes(s->max_rows, lh, GC4_KV_LORA, s->max_positions),
		SparkIndexerAttentionScratchBytes(s->max_rows, lh, GC4_KV_LORA, GC4_IDX_TOPK));
	const uint64_t dq_a = SparkDeviceStageMax(
		SparkDeviceStageMax((uint64_t)GC4_IDX_WIDTH * GC4_Q_LORA, (uint64_t)lh * GC4_QK_DIM * GC4_Q_LORA),
		SparkDeviceStageMax((uint64_t)mix * hidden, 2u * ffn * hidden));
	const uint64_t dq_b = SparkDeviceStageMax(
		hidden * SparkDeviceStageMax((uint64_t)vals, (uint64_t)lh * GC4_V_DIM), (uint64_t)GC4_Q_LORA * hidden);
	const SparkDeviceStageSlice p1[] = {
		{ rows * GC4_IDX_DIM * 2u, &state->index_key }, { rows * GC4_IDX_WIDTH * 2u, &state->index_query },
		{ rows * GC4_IDX_HEADS * 2u, &state->index_weights },
		{ SparkIndexerScoreBytes(s->max_rows, SparkIndexerScoreStride(s->max_positions)), &state->index_scores },
		{ SparkIndexerSelectedBytes(s->max_rows, GC4_IDX_TOPK), &state->selected },
		{ rows * 4u * ffn, &state->ffn_scratch.gate_up }, { rows * 2u * ffn, &state->ffn_scratch.act },
		{ SparkDeviceStageMax(dq_a, dq_b) * 2u, &s->dequant }
	};
	const SdsLatentScratchReq lr = {
		s, lh, GC4_Q_LORA, GC4_QK_DIM, GC4_KV_LORA, GC4_V_DIM, GC4_SLOT, 1u, attn_rec, &state->attn
	};
	count = SdsAppendLatentScratch(&lr, slices, count);
	count = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, p1);
	return SparkDeviceStageAppendRoutedScratch(&state->experts, rows * GC4_TOP_K, v->moe_inter, hidden, slices, count);
}

static uint32_t Gc4ScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const Gc4DeviceVariant *v = state->v;
	const uint32_t mix = SparkDeviceGatedDeltaMix(&state->gdn_shape);
	const uint32_t gates = SparkDeviceGatedDeltaGates(&state->gdn_shape);
	const uint32_t vals = SparkDeviceGatedDeltaValues(&state->gdn_shape);
	const uint64_t rows = s->max_rows, h2 = (uint64_t)v->hidden * 2u;
	const uint64_t gn_b = rows * SparkDeviceStageMax((uint64_t)v->hidden, (uint64_t)GC4_Q_LORA) * 2u;
	const SparkDeviceStageSlice p0[] = {
		{ rows * h2, &state->normed }, { rows * h2, &state->partial }, { rows * h2, &state->shared_out },
		{ rows * v->experts * 4u, &state->router_logits }, { gn_b, &state->gn_hv },
		{ rows * GC4_NORM_RANK * 2u, &state->gn_up }, { gn_b, &state->gn_gate },
		{ rows * mix * 2u, &state->gdn.mix }, { rows * gates * 2u, &state->gdn.gates },
		{ SparkOpsDeltaScratchBytes(s->max_rows, state->gdn_shape.key_heads,
			state->gdn_shape.value_heads, GC4_GDN_K_DIM), &state->gdn.delta },
		{ rows * vals * 2u, &state->gdn.core }, { rows * vals * 2u, &state->gdn.gated },
		{ SparkDeviceGatedDeltaKeepBytes(&state->gdn_shape, s->verify_rows, v->gdn_layers), &state->gdn.keep },
		{ SparkDeviceGatedDeltaSnapshotBytes(&state->gdn_shape), &state->gdn.snapshots }
	};
	return Gc4ScratchTail(state, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, p0));
}

static SparkStatus Gc4AfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&state->attn_shape, Gc4LocalHeads(state), &state->attn_rope);
	return SPARK_STATUS_OK;
}

static SparkStatus Gc4BindNorm(
	SparkDeviceStage *s, const SparkStageRunnerDeviceWeights *weights, const char *prefix, uint32_t dim,
	Gc4GatedNormWeights *out)
{
	char n0[96], n1[96], n2[96];
	snprintf(n0, sizeof(n0), "%s.weight", prefix);
	snprintf(n1, sizeof(n1), "%s.gate_up", prefix);
	snprintf(n2, sizeof(n2), "%s.gate_down", prefix);
	const uint64_t rb = (uint64_t)GC4_NORM_RANK * dim * 2u;
	SparkStatus st = SparkDeviceStageTensor(s, weights, n0, "bf16", (uint64_t)dim * 2u, &out->weight);
	SPARK_TRY(st, SparkDeviceStageTensor(s, weights, n1, "bf16", rb, &out->gate_up));
	SPARK_TRY(st, SparkDeviceStageTensor(s, weights, n2, "bf16", rb, &out->gate_down));
	return st;
}

static SparkStatus Gc4BindLayerNorm(
	Gc4DeviceState *state, const SparkStageRunnerDeviceWeights *w, uint32_t idx, const char *pfx,
	Gc4GatedNormWeights *out)
{
	char full[96];
	const uint32_t dim = pfx[5] == 'q' ? GC4_Q_LORA : (pfx[5] == 'k' ? GC4_KV_LORA : state->v->hidden);
	snprintf(full, sizeof(full), "layers.%u.%s", idx, pfx);
	return Gc4BindNorm(&state->base.stage, w, full, dim, out);
}

static SparkStatus Gc4BindFullAttn(
	Gc4DeviceState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t i, Gc4DeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t hidden = state->v->hidden, lh = Gc4LocalHeads(state);
	const SdsWeightSpec ws[] = {
		{ "attn_q_a", GC4_Q_LORA, hidden, &l->attn.query_down },
		{ "attn_q_b", lh * GC4_QK_DIM, GC4_Q_LORA, &l->attn.query },
		{ "attn_kv_a", GC4_SLOT, hidden, &l->attn.kv },
		{ "attn_gate", lh * GC4_V_DIM, hidden, &l->attn.gate },
		{ "attn_out", hidden, lh * GC4_V_DIM, &l->attn.out },
		{ "index_q", GC4_IDX_WIDTH, GC4_Q_LORA, &l->index_q }
	};
	const SdsTensorSpec ts[] = {
		{ "attn_uk", "bf16", lh * GC4_KV_LORA * GC4_QK_NOPE * 2u, &l->attn.key_up },
		{ "attn_uv", "bf16", lh * GC4_V_DIM * GC4_KV_LORA * 2u, &l->attn.value_up },
		{ "index_k", "bf16", (uint64_t)GC4_IDX_DIM * hidden * 2u, &l->index_k },
		{ "index_k_norm", "bf16", (uint64_t)GC4_IDX_DIM * 2u, &l->index_k_norm },
		{ "index_weights", "bf16", (uint64_t)GC4_IDX_HEADS * hidden * 2u, &l->index_weights }
	};
	SparkStatus st = SdsBindLayerWeights(s, weights, i, ws, 6u);
	SPARK_TRY(st, Gc4BindLayerNorm(state, weights, i, "attn_q_a_norm", &l->q_a_norm));
	SPARK_TRY(st, Gc4BindLayerNorm(state, weights, i, "attn_kv_a_norm", &l->kv_a_norm));
	SPARK_TRY(st, SdsBindLayerTensors(s, weights, i, ts, 5u));
	SPARK_TRY(st, SparkDeviceStageNoteKvRead(s, 0u, (GC4_SLOT + GC4_KV_LORA) * 2u));
	return st;
}

static SparkStatus Gc4BindLayer(
	Gc4DeviceState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	const Gc4DeviceVariant *v = state->v;
	Gc4DeviceLayer *l = &state->layers[i];
	SparkStatus st = Gc4BindLayerNorm(state, weights, i, "input_norm", &l->in_norm);
	SPARK_TRY(st, Gc4BindLayerNorm(state, weights, i, "post_attn_norm", &l->post_attn_norm));
	SPARK_TRY(st, Gc4BindLayerNorm(state, weights, i, "pre_mlp_norm", &l->pre_mlp_norm));
	SPARK_TRY(st, Gc4BindLayerNorm(state, weights, i, "post_mlp_norm", &l->post_mlp_norm));
	if ( l->is_full != 0u )
		SPARK_TRY(st, Gc4BindFullAttn(state, weights, i, l));
	else
		SPARK_TRY(st, SparkDeviceGatedDeltaBind(s, weights, i, &state->gdn_shape, &l->gdn));
	if ( i < v->dense_layers )
		return st == SPARK_STATUS_OK ? SparkDeviceFfnBind(s, weights, i, state->dense_rows, &l->ffn) : st;
	const SdsTensorSpec rt[] = {
		{ "router", "bf16", (uint64_t)v->experts * v->hidden * 2u, &l->router },
		{ "router_bias", "f32", (uint64_t)v->experts * 4u, &l->router_bias }
	};
	const SdsTripletReq tr = {
		s, weights, i, state->local_experts, GC4_TOP_K, v->hidden, v->moe_inter, GC4_FP8_BLOCK,
		state->is_fp8 != 0u ? SDS_EXP_FP8_DOT : SDS_EXP_BF16,
		"moe_w1", "moe_w3", "moe_w2", 0, 0, 0, &l->gate, &l->up, &l->down
	};
	SPARK_TRY(st, SdsBindLayerTensors(s, weights, i, rt, 2u));
	SPARK_TRY(st, SdsBindTriplet(&tr));
	SPARK_TRY(st, SparkDeviceFfnBindNamed(s, weights, i, "shared_gate_up", "shared_down", state->shared_rows,
			&l->shared));
	return st;
}

static SparkStatus Gc4BindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	uint32_t full_slot = 0u, gdn_slot = 0u;
	SparkStatus status = Gc4BindNorm(s, weights, "final_norm", v->hidden, &state->final_norm);
	for ( uint32_t i = 0u; i < v->layers && status == SPARK_STATUS_OK; i++ )
	{
		Gc4DeviceLayer *l = &state->layers[i];
		l->is_full = SparkGigaChat4IsFullAttn(i);
		l->full_slot = l->is_full != 0u ? full_slot++ : 0u;
		l->gdn_slot = l->is_full == 0u ? gdn_slot++ : 0u;
		status = Gc4BindLayer(state, weights, i);
	}
	if ( status == SPARK_STATUS_OK && (full_slot != v->full_layers || gdn_slot != v->gdn_layers) )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_TARGET_MISMATCH,
			"gigachat4 layer counts mismatch full_layers/gdn_layers");
	return status;
}

static SparkHeadGateParams Gc4GateCfg(uint32_t rows, uint32_t dim)
{
	return (SparkHeadGateParams){
		.rows = rows, .heads = 1u, .head_dimension = dim,
		.gate_stride = dim, .gate_head_stride = dim, .activation = SPARK_HEAD_GATE_SIGMOID_BF16
	};
}

static SparkStatus Gc4GatedNorm(Gc4DeviceState *state, SparkDeviceQueue *q, const Gc4NormCall *c)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = c->rows, dim = c->dim;
	const SparkNormParams rms = {
		.rows = rows, .dimension = dim, .input_stride = c->in_stride, .output_stride = dim, .epsilon = GC4_EPS
	};
	const SparkHeadGateParams g1 = Gc4GateCfg(rows, GC4_NORM_RANK), g2 = Gc4GateCfg(rows, dim);
	SparkStatus st = SparkOpsRmsNormBf16(s->ops, q, c->src, c->norm->weight, state->gn_hv, &rms);
	SPARK_TRY(st, SparkDeviceLinear(s, q, state->gn_hv, dim, c->norm->gate_up, state->gn_up,
		GC4_NORM_RANK, rows, dim, GC4_NORM_RANK));
	SPARK_TRY(st, SparkOpsHeadGate(s->ops, q, state->gn_up, state->gn_up, &g1));
	SPARK_TRY(st, SparkDeviceLinear(s, q, state->gn_up, GC4_NORM_RANK, c->norm->gate_down, state->gn_gate,
		dim, rows, GC4_NORM_RANK, dim));
	SPARK_TRY(st, SparkOpsHeadGate(s->ops, q, state->gn_hv, state->gn_gate, &g2));
	SPARK_TRY(st, SparkOpsScaleRows(s->ops, q, state->gn_hv, (uint64_t)rows * dim, c->scale));
	if ( c->mode != 0u )
		return (st == SPARK_STATUS_OK && c->mode == 1u)
			? SparkOpsAddRows(s->ops, q, c->dst, state->gn_hv, rows, dim, c->out_stride, dim) : st;
	if ( c->out_stride == dim )
		return st == SPARK_STATUS_OK
			? SparkDeviceCopy(q, c->dst.range, state->gn_hv.range, (uint64_t)rows * dim * sizeof(uint16_t)) : st;
	SPARK_TRY(st, SparkDeviceFill(q, c->dst.range, 0u, (uint64_t)rows * c->out_stride * sizeof(uint16_t)));
	SPARK_TRY(st, SparkOpsAddRows(s->ops, q, c->dst, state->gn_hv, rows, dim, c->out_stride, dim));
	return st;
}

static uint32_t Gc4MaxPosition(const SparkDeviceFrame *frame)
{
	uint32_t best = 0u;
	for ( uint32_t r = 0u; frame->t.host_positions != 0 && r < frame->t.rows; r++ )
		if ( frame->t.host_positions[r] > best )
			best = frame->t.host_positions[r];
	return best;
}

static SparkStatus Gc4StoreFullKv(
	Gc4DeviceState *state, const SparkDeviceFrame *frame, const Gc4DeviceLayer *l, SparkOpsPaged *paged)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows;
	const Gc4NormCall nc = {
		state->attn.kv, GC4_SLOT, &l->kv_a_norm, state->gn_hv, GC4_KV_LORA, rows, GC4_KV_LORA,
		GC4_NORM_GATE * state->v->alpha_kv, 2u
	};
	const SparkKvParams store_k = SdsMakePagedKvParams(rows, 1u, GC4_SLOT, GC4_KV_LORA, paged);
	const SparkHeadRopeParams copy_rope = {
		.rows = rows, .heads = 1u, .head_dimension = GC4_KV_LORA, .input_stride = GC4_KV_LORA,
		.output_stride = GC4_SLOT, .input_head_stride = GC4_KV_LORA, .output_head_stride = GC4_SLOT,
		.plain = 1u, .scale = 1.0f
	};
	SparkStatus st = Gc4GatedNorm(state, q, &nc);
	SPARK_TRY(st, SparkOpsScaleRows(s->ops, q, state->attn.kv, (uint64_t)rows * GC4_SLOT, 1.0f));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, q, state->gn_hv, state->gn_hv,
		frame->t.positions, state->attn.kv, &copy_rope));
	paged->kv_heads = 1u;
	SPARK_TRY(st, SparkOpsKvStore(s->ops, q, paged, state->attn.kv, state->gn_hv, &store_k));
	return st;
}

static SparkStatus Gc4AttendSparse(
	Gc4DeviceState *state, const SparkDeviceFrame *frame, const Gc4DeviceLayer *l, const SparkIndexerCache *icache,
	uint32_t stride)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows, hidden = state->v->hidden;
	SparkHeadRopeParams iq_rope = state->index_query_rope;
	iq_rope.rows = rows;
	const SparkDeviceLatentSelection sel = {
		.sparse = 1u, .selected = state->selected, .topk = GC4_IDX_TOPK, .key_ratio = 1u
	};
	SparkStatus st = SparkDeviceLinearWeight(s, q, state->attn.query_lora, GC4_Q_LORA, &l->index_q,
		state->index_query, GC4_IDX_WIDTH, rows, GC4_Q_LORA, GC4_IDX_WIDTH);
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, q, state->index_query, state->index_query,
		frame->t.positions, state->index_query, &iq_rope));
	SPARK_TRY(st, SparkDeviceLinear(s, q, state->normed, hidden, l->index_weights,
		state->index_weights, GC4_IDX_HEADS, rows, hidden, GC4_IDX_HEADS));
	SPARK_TRY(st, SparkIndexerSelect(s->ops, q, icache, state->index_query, state->index_weights,
		frame->t.sequence_of_row, frame->t.positions,
		SparkTensorSlice(state->index_scores, 0u, SparkIndexerScoreBytes(rows, stride)),
		state->selected, &state->index_shape, rows, stride));
	SPARK_TRY(st, SparkDeviceLatentAttentionAttendSelected(s, q, &state->attn_shape, &frame->t, &l->attn,
		l->full_slot, &state->attn, &sel, state->attn.records, 0u, rows));
	return st;
}

static SparkStatus Gc4KeyUpHeads(
	Gc4DeviceState *state, const SparkDeviceFrame *frame, const Gc4DeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, lh = Gc4LocalHeads(state);
	const uint64_t uk_bytes = (uint64_t)GC4_KV_LORA * GC4_QK_NOPE * 2u, r_off = (uint64_t)GC4_KV_LORA * 2u;
	SparkHeadRopeParams q_rope = state->attn_rope.query, k_rope = state->attn_rope.key;
	q_rope.rows = k_rope.rows = rows;
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t h = 0u; h < lh && st == SPARK_STATUS_OK; h++ )
	{
		const uint64_t in_at = (uint64_t)h * GC4_QK_DIM * 2u, out_at = (uint64_t)h * GC4_SLOT * 2u;
		st = SparkDeviceLinear(s, frame->queue,
			SparkTensorSlice(state->attn.query, in_at, state->attn.query.bytes - in_at), lh * GC4_QK_DIM,
			SparkTensorSlice(l->attn.key_up, (uint64_t)h * uk_bytes, uk_bytes),
			SparkTensorSlice(state->attn.packed, out_at, state->attn.packed.bytes - out_at),
			lh * GC4_SLOT, rows, GC4_QK_NOPE, GC4_KV_LORA);
	}
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->attn.query, state->attn.query, frame->t.positions,
		SparkTensorSlice(state->attn.packed, r_off, state->attn.packed.bytes - r_off), &q_rope));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->attn.kv, state->attn.kv, frame->t.positions,
		SparkTensorSlice(state->attn.kv, r_off, state->attn.kv.bytes - r_off), &k_rope));
	return st;
}

static SparkStatus Gc4PrepQueries(
	Gc4DeviceState *state, const SparkDeviceFrame *frame, const Gc4DeviceLayer *l, SparkOpsPaged *paged)
{
	SparkDeviceStage *s = &state->base.stage;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows, hidden = v->hidden, lh = Gc4LocalHeads(state);
	const Gc4NormCall qnc = {
		state->attn.query_lora, GC4_Q_LORA, &l->q_a_norm, state->attn.query_lora,
		GC4_Q_LORA, rows, GC4_Q_LORA, GC4_NORM_GATE * v->alpha_q, 0u
	};
	SparkStatus st = SparkDeviceLinearWeight(s, q, state->normed, hidden, &l->attn.query_down,
		state->attn.query_lora, GC4_Q_LORA, rows, hidden, GC4_Q_LORA);
	SPARK_TRY(st, Gc4GatedNorm(state, q, &qnc));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, q, state->attn.query_lora, GC4_Q_LORA, &l->attn.query,
		state->attn.query, lh * GC4_QK_DIM, rows, GC4_Q_LORA, lh * GC4_QK_DIM));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, q, state->normed, hidden, &l->attn.kv,
		state->attn.kv, GC4_SLOT, rows, hidden, GC4_SLOT));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, q, state->normed, hidden, &l->attn.gate,
		state->attn.gate, lh * GC4_V_DIM, rows, hidden, lh * GC4_V_DIM));
	SPARK_TRY(st, Gc4KeyUpHeads(state, frame, l));
	return st == SPARK_STATUS_OK ? Gc4StoreFullKv(state, frame, l, paged) : st;
}

static SparkStatus Gc4FullAttn(Gc4DeviceState *state, const SparkDeviceFrame *frame, const Gc4DeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows, hidden = state->v->hidden, max_pos = Gc4MaxPosition(frame);
	SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame->t, l->full_slot);
	SparkIndexerCache icache = SparkDeviceStageIndexCache(s, l->full_slot);
	SparkHeadRopeParams ik_rope = state->index_key_rope;
	ik_rope.rows = rows;
	const SparkNormParams ik_norm = SparkDeviceStageNormParams(rows, GC4_IDX_DIM, GC4_EPS);
	SparkStatus st = Gc4PrepQueries(state, frame, l, &paged);
	SPARK_TRY(st, SparkDeviceLinear(s, q, state->normed, hidden, l->index_k,
		state->index_key, GC4_IDX_DIM, rows, hidden, GC4_IDX_DIM));
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, q, state->index_key, l->index_k_norm, state->index_key, &ik_norm));
	SPARK_TRY(st, SparkIndexerStoreKeys(s->ops, q, &icache, state->index_key, 0, 0, &ik_rope,
		frame->t.sequence_of_row, frame->t.positions,
		frame->t.tree != 0u ? frame->t.slots : frame->t.positions, &state->index_shape, rows));
	if ( st == SPARK_STATUS_OK && max_pos >= GC4_IDX_TOPK )
		st = Gc4AttendSparse(state, frame, l, &icache, SparkIndexerScoreStride(max_pos + 1u));
	else
		SPARK_TRY(st, SparkDeviceLatentAttentionAttend(s, q, &state->attn_shape, &frame->t, &l->attn, l->full_slot,
			&state->attn, 0u, rows));
	SPARK_TRY(st, SparkDeviceLatentAttentionOutput(s, q, &state->attn_shape, &frame->t, &l->attn, &state->attn,
		state->partial));
	return st;
}

static SparkStatus Gc4MoeMlp(Gc4DeviceState *state, const SparkDeviceFrame *frame, const Gc4DeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = {
		state->local_experts, GC4_TOP_K, v->moe_inter, SPARK_GATED_SILU_GATE_LIMIT, 1u, GC4_SWIGLU_LIMIT, 0.0f, 0u
	};
	SparkRouteParams route;
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, q, state->normed, l->router, l->router_bias,
		state->router_logits, &state->experts, rows, v->hidden, v->experts, state->local_experts, GC4_TOP_K,
		v->tp_degree, GC4_ROUTED_SCALE, 0u, 1u, 1u, 0u, v->hidden, &route);
	SPARK_TRY(st, SparkDeviceRoutedFfn(s, q, &ffn, rows, &l->gate, &l->up, &l->down, &state->experts, state->normed));
	SPARK_TRY(st, SparkDeviceGatedFfn(s, q, state->shared_rows, SPARK_GATED_SILU_GATE_LIMIT, GC4_SWIGLU_LIMIT,
		&frame->t, &l->shared, &state->ffn_scratch, state->normed, state->shared_out));
	SPARK_TRY(st, SparkOpsRouteCombineShared(s->ops, q, state->experts.out, state->shared_out, state->partial, &route));
	return st;
}

static SparkStatus Gc4RunLayer(Gc4DeviceState *state, const SparkDeviceFrame *frame, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	const Gc4DeviceVariant *v = state->v;
	const Gc4DeviceLayer *l = &state->layers[i];
	const uint32_t rows = frame->t.rows, h = v->hidden;
	const Gc4NormCall n_in = { frame->t.hidden, h, &l->in_norm, state->normed, h, rows, h, GC4_NORM_GATE, 0u };
	const Gc4NormCall n_pa = { state->partial, h, &l->post_attn_norm, frame->t.hidden, h, rows, h, GC4_NORM_GATE, 1u };
	const Gc4NormCall n_pm = { frame->t.hidden, h, &l->pre_mlp_norm, state->normed, h, rows, h, GC4_NORM_GATE, 0u };
	const Gc4NormCall n_po = { state->partial, h, &l->post_mlp_norm, frame->t.hidden, h, rows, h, GC4_NORM_GATE, 1u };
	SparkStatus st = Gc4GatedNorm(state, frame->queue, &n_in);
	if ( st == SPARK_STATUS_OK )
		st = l->is_full != 0u
			? Gc4FullAttn(state, frame, l)
			: SparkDeviceGatedDelta(s, frame->queue, &state->gdn_shape, &frame->t, &l->gdn, l->gdn_slot, &state->gdn,
				state->normed, state->partial);
	SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame->queue, state->partial, rows));
	SPARK_TRY(st, Gc4GatedNorm(state, frame->queue, &n_pa));
	SPARK_TRY(st, Gc4GatedNorm(state, frame->queue, &n_pm));
	if ( st == SPARK_STATUS_OK )
		st = i < v->dense_layers
			? SparkDeviceGatedFfn(s, frame->queue, state->dense_rows, SPARK_GATED_SILU_GATE_LIMIT, GC4_SWIGLU_LIMIT,
				&frame->t, &l->ffn, &state->ffn_scratch, state->normed, state->partial)
			: Gc4MoeMlp(state, frame, l);
	SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame->queue, state->partial, rows));
	SPARK_TRY(st, Gc4GatedNorm(state, frame->queue, &n_po));
	SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, frame, i));
	return st;
}

static SparkStatus Gc4Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Gc4DeviceState *state = (Gc4DeviceState *)model;
	const uint32_t h = state->v->hidden;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(&state->base.stage, step, queue, &frame);
	for ( uint32_t i = 0u; i < state->v->layers && st == SPARK_STATUS_OK; i++ )
		st = Gc4RunLayer(state, &frame, i);
	const Gc4NormCall nf = {
		frame.t.hidden, h, &state->final_norm, frame.t.hidden, h, frame.t.rows, h, GC4_NORM_GATE, 0u
	};
	SPARK_TRY(st, Gc4GatedNorm(state, frame.queue, &nf));
	return st;
}

static SparkStatus Gc4Keep(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
		SparkDeviceQueue *queue)
{
	Gc4DeviceState *state = (Gc4DeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceKeepTensors keep;
	SparkStatus st = SparkDeviceStageKeepIndexKv(s, queue, step, kept, state->v->full_layers, GC4_IDX_DIM);
	SPARK_TRY(st, SparkDeviceStageKeepTables(s, step, kept, &keep));
	for ( uint32_t i = 0u; i < state->v->layers && st == SPARK_STATUS_OK; i++ )
		if ( state->layers[i].is_full == 0u )
			st = SparkDeviceGatedDeltaKeep(s, queue, &state->gdn_shape, &keep, &state->layers[i].gdn,
				state->layers[i].gdn_slot, &state->gdn);
	return st;
}

SDS_SPEC_AND_BIND(gc4_device_spec, Gc4BindDevice, Gc4DeviceState, 0u,
	Gc4PreInit, Gc4Shapes, Gc4Configure, Gc4RecurrentPools, Gc4ScratchSlices, Gc4AfterReserve, Gc4BindWeights)

#define GC4_708B_V(tp) { (tp), SPARK_GIGACHAT4_708B_HIDDEN, SPARK_GIGACHAT4_708B_LAYERS, \
	SPARK_GIGACHAT4_708B_FULL_LAYERS, SPARK_GIGACHAT4_708B_GDN_LAYERS, SPARK_GIGACHAT4_708B_DENSE_LAYERS, \
	SPARK_GIGACHAT4_708B_DENSE_INTER, SPARK_GIGACHAT4_708B_MOE_INTER, SPARK_GIGACHAT4_708B_EXPERTS, \
	SPARK_GIGACHAT4_708B_HEADS, SPARK_GIGACHAT4_708B_GDN_K_HEADS, SPARK_GIGACHAT4_708B_GDN_V_HEADS, \
	2.160246899469287f, 3.7416573867739413f }

#define GC4_37B_V(tp) { (tp), SPARK_GIGACHAT4_37B_HIDDEN, SPARK_GIGACHAT4_37B_LAYERS, \
	SPARK_GIGACHAT4_37B_FULL_LAYERS, SPARK_GIGACHAT4_37B_GDN_LAYERS, SPARK_GIGACHAT4_37B_DENSE_LAYERS, \
	SPARK_GIGACHAT4_37B_DENSE_INTER, SPARK_GIGACHAT4_37B_MOE_INTER, SPARK_GIGACHAT4_37B_EXPERTS, \
	SPARK_GIGACHAT4_37B_HEADS, SPARK_GIGACHAT4_37B_GDN_K_HEADS, SPARK_GIGACHAT4_37B_GDN_V_HEADS, \
	1.2909944487358056f, 2.23606797749979f }

static const Gc4DeviceVariant gc4_708b_variants[4] = {
	GC4_708B_V(1u), GC4_708B_V(2u), GC4_708B_V(4u), GC4_708B_V(8u)
};
static const Gc4DeviceVariant gc4_37b_variants[4] = {
	GC4_37B_V(1u), GC4_37B_V(2u), GC4_37B_V(4u), GC4_37B_V(8u)
};

SPARK_DEVICE_STAGE_DEFINE_TP4(SparkGigaChat4_708bDeviceStageModelAt, Gc4, gc4_708b, GC4_TAG, "gigachat4-708b-a41b",
	&gc4_device_spec, gc4_708b_variants, SparkDeviceStageClose, Gc4Step, Gc4Keep, Gc4BindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkGigaChat4_37bDeviceStageModelAt, Gc4, gc4_37b, GC4_TAG, "gigachat4-37b-a4b",
	&gc4_device_spec, gc4_37b_variants, SparkDeviceStageClose, Gc4Step, Gc4Keep, Gc4BindDevice)
