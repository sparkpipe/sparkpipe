#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_mimo26_device_stage.h"
#include "sparkpipe/spark_mimo26_family.h"
#include "sparkpipe/spark_mimo26_flash_tp16_stage_model.h"
#include "sparkpipe/spark_mimo26_pro_tp16_stage_model.h"

#define MIMO_DEVICE_MAX_LAYERS 72u

typedef struct MimoDeviceVariant {
	const char *tag, *name, *full_pattern;
	uint32_t tp_degree, projection, hidden, layers, full_layers, vocab, heads, sliding_kv_heads, full_kv_heads,
		head_dim, value_dim, rope_dim, window;
	float sliding_theta, full_theta, value_scale, attention_scale, epsilon;
	uint32_t dense_layers, dense_inter, experts, top_k, moe_inter;
} MimoDeviceVariant;

typedef struct MimoDeviceLayer {
	SparkTensor input_norm, post_attn_norm, router, router_bias;
	SparkDeviceAttentionWeights attention;
	SparkDeviceFfnWeights ffn;
	SparkDeviceExpertMatrix gate, up, down;
	uint32_t index;
} MimoDeviceLayer;

typedef struct MimoDeviceState {
	SparkDeviceStageBase base;
	const MimoDeviceVariant *v;
	SparkDeviceAttentionShape sliding, full;
	MimoDeviceLayer layers[MIMO_DEVICE_MAX_LAYERS];
	SparkTensor normed, partial, router_logits;
	SparkDeviceAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
	SparkDeviceAttentionRope sliding_rope, full_rope;
} MimoDeviceState;

static bool MimoDeviceFull(const MimoDeviceVariant *v,
	uint32_t i) { return i < v->layers && v->full_pattern[i] == '0'; }
static uint32_t MimoDeviceDenseRows(const MimoDeviceVariant *v) { return v->dense_inter / v->tp_degree; }
static uint32_t MimoDeviceLocalExperts(const MimoDeviceVariant *v) { return v->experts / v->tp_degree; }
static void MimoDevicePreInit(void *raw,
	const void *variant) { ((MimoDeviceState *)raw)->v = (const MimoDeviceVariant *)variant; }

static SparkDeviceAttentionShape MimoDeviceAttentionShape(const MimoDeviceVariant *v, bool full) {
	return (SparkDeviceAttentionShape){
		.heads = v->heads, .kv_heads = full ? v->full_kv_heads : v->sliding_kv_heads, .head_dimension = v->head_dim,
		.value_dimension = v->value_dim, .rope_dimension = v->rope_dim,
			.rope_theta = full ? v->full_theta : v->sliding_theta,
		.epsilon = v->epsilon, .scale = v->attention_scale, .qk_plain = 1u, .rope_rounding = SPARK_ROPE_ROUNDING_TERMS,
		.value_scale = v->value_scale, .sinks = full ? 0u : 1u, .window = full ? 0u : v->window
	};
}

static void MimoDeviceShapes(void *raw) {
	MimoDeviceState *state = (MimoDeviceState *)raw;
	const MimoDeviceVariant *v = state->v;
	state->base.shape = (SparkDeviceStageShape){
		.tag = v->tag, .hidden = v->hidden, .vocab = v->vocab, .layers = v->layers, .kv_layers = v->layers,
		.kv_heads = v->sliding_kv_heads > v->full_kv_heads ? v->sliding_kv_heads : v->full_kv_heads,
		.kv_head_dimension = (v->head_dim + v->value_dim) / 2u, .pack_alignment = MM_PACK_ALIGNMENT,
		.epsilon = v->epsilon, .tied_head = 0u, .projection = v->projection
	};
	state->sliding = MimoDeviceAttentionShape(v, false);
	state->full = MimoDeviceAttentionShape(v, true);
}

static uint32_t MimoDeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices) {
	MimoDeviceState *state = (MimoDeviceState *)raw;
	const MimoDeviceVariant *v = state->v;
	const uint64_t rows = state->base.stage.max_rows, hidden = v->hidden, routes = rows * v->top_k,
		dense_rows = MimoDeviceDenseRows(v);
	const uint64_t fused = SparkDeviceStageMax(SparkDeviceAttentionFusedWidth(&state->sliding),
		SparkDeviceAttentionFusedWidth(&state->full));
	const uint64_t key = SparkDeviceStageMax(SparkDeviceAttentionKvWidth(&state->sliding),
		SparkDeviceAttentionKvWidth(&state->full));
	const uint64_t value = SparkDeviceStageMax(SparkDeviceAttentionValueWidth(&state->sliding),
		SparkDeviceAttentionValueWidth(&state->full));
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial }, { rows * fused * 2u,
			&state->attention.qkv },
		{ v->tp_degree > 1u ? rows * fused / v->tp_degree * 2u : 0u, &state->attention.qkv_local },
		{ v->tp_degree > 1u ? rows * fused * 2u : 0u, &state->attention.qkv_gathered },
		{ rows * SparkDeviceAttentionQueryWidth(&state->full) * 2u, &state->attention.query },
		{ rows * key * 2u, &state->attention.key }, { rows * value * 2u, &state->attention.value },
		{ SparkOpsAttentionScratchBytes(state->base.stage.max_rows, v->heads, v->value_dim,
			state->base.stage.max_positions), &state->attention.records },
		{ rows * SparkDeviceAttentionOutputWidth(&state->full) * 2u, &state->attention.gated },
		{ rows * 2u * dense_rows * 2u, &state->ffn_scratch.gate_up }, { rows * dense_rows * 2u,
			&state->ffn_scratch.act },
		{ rows * v->experts * sizeof(float), &state->router_logits }, { SparkDeviceStageMax(fused,
			2u * dense_rows) * hidden * 2u, &state->base.stage.dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, v->moe_inter, hidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus MimoDeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request) {
	MimoDeviceState *state = (MimoDeviceState *)raw;
	const MimoDeviceVariant *v = state->v;
	(void)request;
	const SparkDeviceStageConfigValue config[] = {
		{ "hidden", v->hidden }, { "layers", v->layers }, { "vocab", v->vocab }, { "vocab_rows", SparkCeilDivU32(v->vocab,
			v->tp_degree) },
		{ "ffn_rows", MimoDeviceDenseRows(v) }, { "sliding_window", v->window }, { "experts", v->experts },
		{ "local_experts", MimoDeviceLocalExperts(v) }, { "top_k", v->top_k }
	};
	return SparkDeviceStageExpectConfig(&state->base.stage, config, sizeof(config) / sizeof(config[0]));
}

static SparkStatus MimoDeviceAfterReserve(void *raw, const SparkStageRunnerModelOpen *request) {
	MimoDeviceState *s = (MimoDeviceState *)raw;
	(void)request;
	SparkDeviceAttentionRopePrepare(&s->sliding, &s->sliding_rope);
	SparkDeviceAttentionRopePrepare(&s->full, &s->full_rope);
	return SPARK_STATUS_OK;
}

static SparkStatus MimoDeviceBindLayer(MimoDeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index) {
	SparkDeviceStage *s = &state->base.stage;
	const MimoDeviceVariant *v = state->v;
	const uint32_t local_experts = MimoDeviceLocalExperts(v);
	MimoDeviceLayer *layer = &state->layers[index];
	layer->index = index;
	SparkStatus status = SparkDeviceStageLayerTensor(s, weights, index, "input_norm", "bf16", (uint64_t)v->hidden * 2u,
		&layer->input_norm);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "post_attn_norm", "bf16",
		(uint64_t)v->hidden * 2u, &layer->post_attn_norm));
	SPARK_TRY(status, SparkDeviceAttentionBind(s, weights, index, MimoDeviceFull(v,
		index) ? &state->full : &state->sliding, &layer->attention));
	if ( status == SPARK_STATUS_OK && index < v->dense_layers ) return SparkDeviceFfnBind(s, weights, index,
		MimoDeviceDenseRows(v), &layer->ffn);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "router", "bf16",
		(uint64_t)v->experts * v->hidden * 2u, &layer->router));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "router_bias", "f32",
		(uint64_t)v->experts * sizeof(float), &layer->router_bias));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(s, weights, index, "moe_w1", ".", local_experts, v->top_k,
		v->moe_inter, v->hidden, SPARK_MXFP4_GROUP, &layer->gate));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(s, weights, index, "moe_w3", ".", local_experts, v->top_k,
		v->moe_inter, v->hidden, SPARK_MXFP4_GROUP, &layer->up));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(s, weights, index, "moe_w2", ".", local_experts, v->top_k,
		v->hidden, v->moe_inter, SPARK_MXFP4_GROUP, &layer->down));
	return status;
}

static SparkStatus MimoDeviceBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights) {
	MimoDeviceState *state = (MimoDeviceState *)raw;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < state->v->layers && status == SPARK_STATUS_OK; i++ ) status = MimoDeviceBindLayer(state,
		weights, i);
	return status;
}

static SparkStatus MimoDeviceRmsNorm(MimoDeviceState *state, const SparkDeviceFrame *frame, SparkTensor weight) {
	const SparkNormParams params = SparkDeviceStageNormParams(frame->t.rows, state->v->hidden, state->v->epsilon);
	return SparkOpsRmsNormBf16(state->base.stage.ops, frame->queue, frame->t.hidden, weight, state->normed, &params);
}

static SparkStatus MimoDeviceExperts(MimoDeviceState *state, const SparkDeviceFrame *frame,
	const MimoDeviceLayer *layer) {
	SparkDeviceStage *s = &state->base.stage;
	const MimoDeviceVariant *v = state->v;
	const uint32_t rows = frame->t.rows, local_experts = MimoDeviceLocalExperts(v);
	const SparkDeviceRoutedFfnShape ffn = { local_experts, v->top_k, v->moe_inter, SPARK_GATED_SILU_ROUNDED, 0u, 0.0f,
		0.0f, 0u };
	SparkRouteParams route;
	SparkStatus status = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, layer->router,
		layer->router_bias, state->router_logits,
		&state->experts, rows, v->hidden, v->experts, local_experts, v->top_k, v->tp_degree, 0.0f, 0u, 0u, 0u, 0u,
			v->hidden, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &layer->gate, &layer->up, &layer->down,
		&state->experts, state->normed));
	SPARK_TRY(status, SparkOpsRouteCombineWeighted(s->ops, frame->queue, state->experts.out, state->experts.weights,
		state->partial, &route));
	return status;
}

static SparkStatus MimoDeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue) {
	MimoDeviceState *state = (MimoDeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	const MimoDeviceVariant *v = state->v;
	SparkDeviceFrame frame;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	for ( uint32_t index = 0u; index < v->layers && status == SPARK_STATUS_OK; index++ ) {
		const MimoDeviceLayer *layer = &state->layers[index];
		const bool full = MimoDeviceFull(v, index);
		status = MimoDeviceRmsNorm(state, &frame, layer->input_norm);
		SPARK_TRY(status, SparkDeviceAttention(s, frame.queue, full ? &state->full : &state->sliding,
			full ? &state->full_rope : &state->sliding_rope, &frame.t, &layer->attention, layer->index, &state->attention,
				state->normed, state->partial));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(status, MimoDeviceRmsNorm(state, &frame, layer->post_attn_norm));
		SPARK_TRY(status, index < v->dense_layers ?
			SparkDeviceGatedFfn(s, frame.queue, MimoDeviceDenseRows(v), SPARK_GATED_SILU_ROUNDED, 0.0f, &frame.t,
				&layer->ffn, &state->ffn_scratch, state->normed, state->partial) :
			MimoDeviceExperts(state, &frame, layer));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame, index));
	}
	return status;
}

static const SparkDeviceAttentionShape *MimoDeviceKeepShape(const void *raw, uint32_t i)
{ const MimoDeviceState *s = (const MimoDeviceState *)raw;
	return MimoDeviceFull(s->v, i) ? &s->full : &s->sliding;
}
static SparkStatus MimoDeviceKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue)
{ MimoDeviceState *s = (MimoDeviceState *)model;
	return SparkDeviceStageKeepAttentionKv(&s->base.stage, queue, step, kept, s->v->layers, MimoDeviceKeepShape, s);
}
static const SparkDeviceStageSpec mimo_device_spec = { sizeof(MimoDeviceState), 1u, MimoDevicePreInit,
	MimoDeviceShapes, MimoDeviceConfigure, 0,
	MimoDeviceScratchSlices, MimoDeviceAfterReserve, MimoDeviceBindWeights, 0, 0 };
static SparkStatus MimoDeviceBindDevice(void *model, const SparkStageRunnerDeviceWeights *weights,
	SparkStageRunnerModelGeometry *geometry)
{ return SparkDeviceStageModelBindDevice(&mimo_device_spec, model, weights, geometry); }

#define MIMO_VARIANT(tag_s, name_s, pat, tp, pfx, vscale, eps, nexp) \
	{ (tag_s), (name_s), (pat), (tp), SPARK_PROJECTION_ROW_TILES, pfx##_HIDDEN, pfx##_LAYERS, pfx##_FULL_LAYERS, \
		152576u, \
	  pfx##_HEADS, pfx##_SLIDING_KV_HEADS, pfx##_FULL_KV_HEADS, pfx##_HEAD_DIM, pfx##_VALUE_DIM, 64u, 128u, \
	  10000.0f, 10000000.0f, (vscale), 0.07216878364870322f, (eps), 1u, 16384u, (nexp), 8u, 2048u }
#define MIMO_FLASH_V(tp) MIMO_VARIANT("sparkpipe_mimo26_flash_device", "mimo-v2.6-flash", \
	"011110111110111110111110111110111110111110111110", tp, SPARK_MIMO26_FLASH_TP16_STAGE, 0.707f, 1e-6f, 256u)
#define MIMO_PRO_V(tp) MIMO_VARIANT("sparkpipe_mimo26_pro_device", "mimo-v2.6-pro", \
	"0111111011111110111111101111111011111110111111101111111011111101111110", tp, SPARK_MIMO26_PRO_TP16_STAGE, \
	0.612f, 1e-5f, 384u)
#define MIMO_MODEL(fn_name, id, tag_s, name_s, V) \
	static const MimoDeviceVariant mimo_##id##_variants[4] = { V(1u), V(2u), V(4u), V(8u)  }; \
	SPARK_DEVICE_STAGE_DEFINE_TP4(fn_name, Mimo, id, tag_s, name_s, &mimo_device_spec, mimo_##id##_variants, \
		SparkDeviceStageClose, MimoDeviceStep, MimoDeviceKeepRows, MimoDeviceBindDevice)

MIMO_MODEL(SparkMimo26FlashDeviceStageModelAt, flash, "sparkpipe_mimo26_flash_device", "mimo-v2.6-flash",
	MIMO_FLASH_V)
MIMO_MODEL(SparkMimo26ProDeviceStageModelAt, pro, "sparkpipe_mimo26_pro_device", "mimo-v2.6-pro", MIMO_PRO_V)
