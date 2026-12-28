#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_motif_device_stage.h"
#include "sparkpipe/spark_motif_family.h"

#define MOTIF_LAYERS SPARK_MOTIF_MODEL_LAYER_COUNT
#define MOTIF_STREAMS SPARK_MOTIF_MODEL_HC_STREAMS
#define MOTIF_EPSILON SPARK_MOTIF_MODEL_RMS_NORM_EPSILON

static const uint32_t kHidden = SPARK_MOTIF_MODEL_HIDDEN_DIMENSION, kVocab = SPARK_MOTIF_MODEL_VOCABULARY_SIZE,
	kGroup = SPARK_MOTIF_MODEL_HEAD_GROUP_SIZE;
static const uint32_t kNope = SPARK_MOTIF_MODEL_NOPE_DIMENSION, kRope = SPARK_MOTIF_MODEL_ROPE_DIMENSION,
	kLatent = SPARK_MOTIF_MODEL_KV_LORA_RANK;
static const uint32_t kSlot = SPARK_MOTIF_MODEL_LATENT_ROW_DIMENSION, kValueDim = SPARK_MOTIF_MODEL_VALUE_DIMENSION,
	kQueryLora = SPARK_MOTIF_MODEL_QUERY_LORA_RANK;
static const uint32_t kExperts = SPARK_MOTIF_MODEL_MOE_EXPERT_COUNT, kTopK = SPARK_MOTIF_MODEL_MOE_TOP_K,
	kExpertRows = SPARK_MOTIF_MODEL_MOE_EXPERT_INTERMEDIATE;
static const uint32_t kDenseRows = SPARK_MOTIF_MODEL_DENSE_INTERMEDIATE,
	kResidual = MOTIF_STREAMS * SPARK_MOTIF_MODEL_HIDDEN_DIMENSION;

_Static_assert(MOTIF_STREAMS == SPARK_HC_MAX_STREAMS && SPARK_MOTIF_MODEL_HC_MIX_DIMENSION == SPARK_HC_COMB_MIXES,
	"four mHC streams with 24 mixes");

typedef struct MotifDeviceLayer {
	SparkDeviceHyper hyper[2];
	SparkTensor norm[2], ffn_poly, router, expert_bias, expert_poly, shared_poly;
	SparkDeviceLatentAttentionWeights attention;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertMatrix gate_up, down;
	uint32_t owner;
} MotifDeviceLayer;

typedef struct MotifDeviceState {
	SparkDeviceStageBase base;
	uint32_t tp;
	SparkDeviceLatentAttentionShape window_shape, full_shape;
	SparkDeviceLatentAttentionRope window_rope, full_rope;
	MotifDeviceLayer layers[MOTIF_LAYERS];
	SparkTensor head_norm, streams, post, comb, mixed, normed, partial, shared_out, router_logits;
	SparkDeviceLatentAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} MotifDeviceState;

static uint32_t MotifDeviceGroups(uint32_t tp) { return SPARK_MOTIF_MODEL_NOISE_HEAD_COUNT / tp; }
static uint32_t MotifDeviceHeads(uint32_t tp) { return MotifDeviceGroups(tp) * kGroup; }
static uint32_t MotifDeviceSignals(uint32_t tp) { return MotifDeviceGroups(tp) * (kGroup - 1u); }
static uint32_t MotifDeviceLocalExperts(uint32_t tp) { return kExperts / tp; }
static void MotifDevicePreInit(void *raw,
	const void *variant) { ((MotifDeviceState *)raw)->tp = *(const uint32_t *)variant; }
static SparkHcParams MotifDeviceHcParams(const SparkDeviceFrame *frame) {
	return (SparkHcParams){ .rows = frame->t.rows, .streams = MOTIF_STREAMS, .width = kHidden,
		.mixes = SPARK_HC_COMB_MIXES,
		.norm_epsilon = SPARK_MOTIF_MODEL_HC_NORM_EPSILON, .post_magnitude = SPARK_MOTIF_MODEL_HC_POST_COEFFICIENT,
		.iterations = SPARK_MOTIF_MODEL_HC_SINKHORN_ITERATIONS, .gate_clamp = SPARK_MOTIF_MODEL_HC_GATE_CLAMP,
		.residual_clamp = SPARK_MOTIF_MODEL_HC_RESIDUAL_CLAMP, .sum_floor = SPARK_MOTIF_MODEL_HC_SUM_FLOOR };
}
static SparkDeviceLatentAttentionShape MotifDeviceAttentionShape(uint32_t w) {
	return (SparkDeviceLatentAttentionShape){ .heads = SPARK_MOTIF_MODEL_QUERY_HEAD_COUNT, .nope = kNope,
		.rope = kRope, .latent = kLatent,
		.value_dimension = kValueDim, .epsilon = MOTIF_EPSILON, .query_lora = kQueryLora, .query_norm_once = 1u,
			.tensor_prefix = "attn_", .rope_half = 1u,
		.rope_rounding = SPARK_ROPE_ROUNDING_BF16_TRIG, .differential = kGroup, .window = w,
		.rope_theta = w != 0u ? SPARK_MOTIF_MODEL_WINDOW_ROPE_THETA : SPARK_MOTIF_MODEL_ROPE_THETA,
		.scale = w != 0u ? SPARK_MOTIF_MODEL_WINDOW_SOFTMAX_SCALE : SPARK_MOTIF_MODEL_FULL_SOFTMAX_SCALE,
		.rope_factor = w != 0u ? 0.0f : SPARK_MOTIF_MODEL_YARN_FACTOR,
			.rope_beta_fast = w != 0u ? 0.0f : SPARK_MOTIF_MODEL_YARN_BETA_FAST,
		.rope_beta_slow = w != 0u ? 0.0f : SPARK_MOTIF_MODEL_YARN_BETA_SLOW,
			.rope_original = w != 0u ? 0u : SPARK_MOTIF_MODEL_YARN_ORIGINAL_CONTEXT };
}

static void MotifDeviceShapes(void *raw) {
	MotifDeviceState *state = (MotifDeviceState *)raw;
	state->base.shape = (SparkDeviceStageShape){
		.tag = "sparkpipe_motif3_device", .hidden = kHidden, .vocab = kVocab, .layers = MOTIF_LAYERS,
			.kv_layers = MOTIF_LAYERS,
		.kv_heads = 1u, .kv_head_dimension = (kSlot + kLatent) / 2u, .pack_alignment = 128u, .epsilon = MOTIF_EPSILON,
		.projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u, .norm_round_first = 1u };
	state->window_shape = MotifDeviceAttentionShape(SPARK_MOTIF_MODEL_WINDOW_TOKENS);
	state->full_shape = MotifDeviceAttentionShape(0u);
}

static uint32_t MotifDeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices) {
	MotifDeviceState *state = (MotifDeviceState *)raw;
	const uint32_t heads_u32 = MotifDeviceHeads(state->tp);
	const uint64_t rows = state->base.stage.max_rows, hidden = kHidden, routes = rows * kTopK, heads = heads_u32;
	const uint64_t signals = MotifDeviceSignals(state->tp), ffn = SparkDeviceStageMax(kDenseRows, kExpertRows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * kResidual * 2u, &state->streams }, { rows * MOTIF_STREAMS * sizeof(float), &state->post },
		{ rows * MOTIF_STREAMS * MOTIF_STREAMS * sizeof(float), &state->comb }, { rows * hidden * 2u, &state->mixed },
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial }, { rows * hidden * 2u,
			&state->shared_out },
		{ rows * kExperts * sizeof(float), &state->router_logits }, { rows * kQueryLora * 2u,
			&state->attention.query_lora },
		{ rows * heads * (kNope + kRope) * 2u, &state->attention.query }, { rows * kSlot * 2u, &state->attention.kv },
		{ rows * signals * kValueDim * 2u, &state->attention.gate }, { rows * heads * kSlot * 2u,
			&state->attention.packed },
		{ SparkOpsAttentionScratchBytes(state->base.stage.max_rows, heads_u32, kLatent, state->base.stage.max_positions),
			&state->attention.records },
		{ rows * heads * kLatent * 2u, &state->attention.latent }, { rows * heads * kValueDim * 2u,
			&state->attention.value },
		{ rows * SPARK_MOTIF_MODEL_SIGNAL_HEAD_COUNT * 2u, &state->attention.lambda }, { rows * signals * kValueDim * 2u,
			&state->attention.differential },
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up }, { rows * ffn * 2u, &state->ffn_scratch.act } };
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kExpertRows, hidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus MotifDeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request) {
	MotifDeviceState *s = (MotifDeviceState *)raw;
	(void)request;
	const SparkDeviceStageConfigValue config[] = { { "hidden", kHidden }, { "layers", MOTIF_LAYERS }, { "vocab_rows",
		SparkCeilDivU32(kVocab, s->tp) },
		{ "head_groups", MotifDeviceGroups(s->tp) }, { "experts", kExperts }, { "local_experts",
			MotifDeviceLocalExperts(s->tp) } };
	return SparkDeviceStageExpectConfig(&s->base.stage, config, sizeof(config) / sizeof(config[0]));
}

static SparkStatus MotifDeviceAfterReserve(void *raw, const SparkStageRunnerModelOpen *request) {
	MotifDeviceState *s = (MotifDeviceState *)raw;
	const uint32_t heads = MotifDeviceHeads(s->tp);
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&s->window_shape, heads, &s->window_rope);
	SparkDeviceLatentAttentionRopePrepare(&s->full_shape, heads, &s->full_rope);
	return SPARK_STATUS_OK;
}

typedef struct MotifOwnedSpec {
	const char *prefix;
	uint32_t rows;
	SparkDeviceFfnWeights *ffn;
	SparkTensor *poly;
} MotifOwnedSpec;

typedef struct MotifMlpReq {
	const SparkDeviceFfnWeights *ffn;
	SparkTensor poly;
	uint32_t rows_out;
	SparkTensor output;
} MotifMlpReq;

static SparkStatus MotifDeviceBindOwned(MotifDeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index, MotifOwnedSpec spec) {
	char gate_up[48], down[48], params[48];
	snprintf(gate_up, sizeof(gate_up), "%s_gate_up", spec.prefix);
	snprintf(down, sizeof(down), "%s_down", spec.prefix);
	snprintf(params, sizeof(params), "%s_poly", spec.prefix);
	SparkStatus status = SparkDeviceFfnBindNamed(&state->base.stage, weights, index, gate_up, down, spec.rows, spec.ffn);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(&state->base.stage, weights, index, params, "f32",
		4u * sizeof(float), spec.poly));
	return status;
}

static SparkStatus MotifDeviceBindRouted(MotifDeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index) {
	SparkDeviceStage *s = &state->base.stage;
	MotifDeviceLayer *layer = &state->layers[index];
	const uint32_t le = MotifDeviceLocalExperts(state->tp);
	layer->gate_up.codec = layer->down.codec = SPARK_WEIGHT_CODEC_BF16;
	SparkStatus status = SparkDeviceStageLayerTensor(s, weights, index, "router_proj", "bf16",
		(uint64_t)kExperts * kHidden * 2u, &layer->router);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "expert_bias", "f32",
		(uint64_t)kExperts * sizeof(float), &layer->expert_bias));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "moe_w13", "bf16",
		(uint64_t)le * 2u * kExpertRows * kHidden * 2u, &layer->gate_up.values));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "moe_w2", "bf16",
		(uint64_t)le * kHidden * kExpertRows * 2u, &layer->down.values));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "moe_poly", "f32",
		(uint64_t)le * 4u * sizeof(float), &layer->expert_poly));
	if ( status == SPARK_STATUS_OK )
		SparkDeviceStageNoteRouted(s, layer->gate_up.values.bytes + layer->down.values.bytes, le, kTopK);
	if ( layer->owner != 0u )
		SPARK_TRY(status, MotifDeviceBindOwned(state, weights, index,
			(MotifOwnedSpec){ "shared", kExpertRows, &layer->shared, &layer->shared_poly }));
	return status;
}

static SparkStatus MotifDeviceBindLayer(MotifDeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index) {
	SparkDeviceStage *s = &state->base.stage;
	MotifDeviceLayer *layer = &state->layers[index];
	layer->owner = index % state->tp == s->tp_rank;
	SparkStatus status = SparkDeviceStageBindLayerHyper(s, weights, index, "hc_attn", "_", SPARK_HC_COMB_MIXES,
		kResidual, 3u, &layer->hyper[MOTIF_ATTENTION_PART]);
	SPARK_TRY(status, SparkDeviceStageBindLayerHyper(s, weights, index, "hc_ffn", "_", SPARK_HC_COMB_MIXES, kResidual,
		3u, &layer->hyper[MOTIF_FFN_PART]));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "attn_norm", "f32", kHidden * sizeof(float),
		&layer->norm[MOTIF_ATTENTION_PART]));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "ffn_norm", "f32", kHidden * sizeof(float),
		&layer->norm[MOTIF_FFN_PART]));
	SPARK_TRY(status, SparkDeviceLatentAttentionBind(s, weights, index,
		MOTIF_LAYER_IS_WINDOW(index) ? &state->window_shape : &state->full_shape, &layer->attention));
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( !MOTIF_LAYER_IS_ROUTED(index) )
		return layer->owner != 0u
			? MotifDeviceBindOwned(state, weights, index, (MotifOwnedSpec){ "ffn", kDenseRows, &layer->ffn, &layer->ffn_poly })
			: SPARK_STATUS_OK;
	return MotifDeviceBindRouted(state, weights, index);
}

static SparkStatus MotifDeviceBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights) {
	MotifDeviceState *s = (MotifDeviceState *)raw;
	SparkStatus status = SparkDeviceStageTensor(&s->base.stage, weights, "head_norm", "f32", kHidden * sizeof(float),
		&s->head_norm);
	for ( uint32_t i = 0u; i < MOTIF_LAYERS && status == SPARK_STATUS_OK; i++ ) status = MotifDeviceBindLayer(s,
		weights, i);
	return status;
}

static SparkStatus MotifDeviceHyperNorm(MotifDeviceState *state, const SparkDeviceFrame *frame,
	const MotifDeviceLayer *layer, uint32_t part) {
	const SparkDeviceHyper *h = &layer->hyper[part];
	const SparkHcParams params = MotifDeviceHcParams(frame);
	const SparkNormParams norm = SparkDeviceStageNormParamsEx(frame->t.rows, kHidden, MOTIF_EPSILON, 1u, 0u, 0u);
	SparkStatus status = SparkOpsHcSiteClamped(state->base.stage.ops, frame->queue, state->streams, h->fn, h->base,
		h->scale, state->post, state->comb, state->mixed, &params);
	SPARK_TRY(status, SparkOpsRmsNormResidual(state->base.stage.ops, frame->queue, state->mixed, 0, layer->norm[part],
		state->normed, &norm));
	return status;
}

static SparkStatus MotifDeviceHyperPost(MotifDeviceState *state, const SparkDeviceFrame *frame, uint32_t index,
	uint32_t part) {
	const SparkHcParams params = MotifDeviceHcParams(frame);
	SparkStatus status = SparkOpsHcPostCombF32(state->base.stage.ops, frame->queue, state->streams, state->post,
		state->comb, state->partial, &params);
	return status != SPARK_STATUS_OK || part != MOTIF_FFN_PART ? status : SparkDeviceStageDumpRows(&state->base.stage,
		frame->queue, &frame->t, state->streams, kResidual, index);
}

static SparkStatus MotifDeviceOwnedMlp(MotifDeviceState *state, const SparkDeviceFrame *frame, MotifMlpReq req) {
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkPolyNormParams params = {
		.rows = rows, .width = req.rows_out, .input_stride = 2u * req.rows_out,
		.output_stride = req.rows_out, .param_count = 1u,
		.clamp = SPARK_MOTIF_MODEL_HIDDEN_CLAMP, .bias_clamp = SPARK_MOTIF_MODEL_POLYNORM_ROUTED_BIAS_CLAMP,
		.output_scale = SPARK_MOTIF_MODEL_POLYNORM_OUTPUT_SCALE, .epsilon = SPARK_MOTIF_MODEL_POLYNORM_EPSILON
	};
	SparkStatus status = SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &req.ffn->gate_up,
		state->ffn_scratch.gate_up, 2u * req.rows_out, rows, kHidden, 2u * req.rows_out);
	SPARK_TRY(status, SparkOpsPolyNormMul(s->ops, frame->queue, state->ffn_scratch.gate_up, req.poly, 0,
		state->ffn_scratch.act, &params));
	SPARK_TRY(status, SparkDeviceLinearWeight(s, frame->queue, state->ffn_scratch.act, req.rows_out, &req.ffn->down,
		req.output, kHidden, rows, req.rows_out, kHidden));
	return status;
}

static SparkStatus MotifDeviceRoutedMlp(MotifDeviceState *state, const SparkDeviceFrame *frame,
	const MotifDeviceLayer *layer) {
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, local_experts = MotifDeviceLocalExperts(state->tp);
	const SparkDeviceRoutedFfnShape ffn = { .experts = local_experts, .top_k = kTopK, .intermediate = kExpertRows };
	const SparkDeviceRoutedPoly poly = {
		layer->expert_poly, SPARK_MOTIF_MODEL_HIDDEN_CLAMP,
		SPARK_MOTIF_MODEL_POLYNORM_ROUTED_BIAS_CLAMP,
		SPARK_MOTIF_MODEL_POLYNORM_OUTPUT_SCALE, SPARK_MOTIF_MODEL_POLYNORM_EPSILON
	};
	SparkRouteParams route;
	SparkStatus status = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, layer->router,
		layer->expert_bias, state->router_logits,
		&state->experts, rows, kHidden, kExperts, local_experts, kTopK, state->tp,
		SPARK_MOTIF_MODEL_MOE_ROUTED_SCALE, 0u, 0u, 0u, 0u, kHidden, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfnPoly(s, frame->queue, &ffn, rows, &layer->gate_up, 0, &layer->down, &poly,
		&state->experts, state->normed));
	SPARK_TRY(status, layer->owner != 0u
		? MotifDeviceOwnedMlp(state, frame,
			(MotifMlpReq){ &layer->shared, layer->shared_poly, kExpertRows, state->shared_out })
		: SparkDeviceFill(frame->queue, state->shared_out.range, 0u, (uint64_t)rows * kHidden * 2u));
	SPARK_TRY(status, SparkOpsRouteCombineWeightedShared(s->ops, frame->queue, state->experts.out,
		state->experts.weights, state->shared_out, state->partial, &route));
	return status;
}

static SparkStatus MotifDeviceLayerFfn(MotifDeviceState *state, const SparkDeviceFrame *frame,
	const MotifDeviceLayer *layer, uint32_t index) {
	if ( MOTIF_LAYER_IS_ROUTED(index) )
		return MotifDeviceRoutedMlp(state, frame, layer);
	if ( layer->owner != 0u )
		return MotifDeviceOwnedMlp(state, frame,
			(MotifMlpReq){ &layer->ffn, layer->ffn_poly, kDenseRows, state->partial });
	return SparkDeviceFill(frame->queue, state->partial.range, 0u, (uint64_t)frame->t.rows * kHidden * 2u);
}

static SparkStatus MotifDeviceLayerStep(MotifDeviceState *state, const SparkDeviceFrame *frame, uint32_t index) {
	SparkDeviceStage *s = &state->base.stage;
	const MotifDeviceLayer *layer = &state->layers[index];
	const bool window = MOTIF_LAYER_IS_WINDOW(index);
	SparkStatus status = MotifDeviceHyperNorm(state, frame, layer, MOTIF_ATTENTION_PART);
	SPARK_TRY(status, SparkDeviceLatentAttention(s, frame->queue, window ? &state->window_shape : &state->full_shape,
		window ? &state->window_rope : &state->full_rope, &frame->t, &layer->attention, index, &state->attention,
		state->normed, state->partial));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->queue, state->partial, frame->t.rows));
	SPARK_TRY(status, MotifDeviceHyperPost(state, frame, index, MOTIF_ATTENTION_PART));
	SPARK_TRY(status, MotifDeviceHyperNorm(state, frame, layer, MOTIF_FFN_PART));
	if ( status == SPARK_STATUS_OK ) {
		status = MotifDeviceLayerFfn(state, frame, layer, index);
		SparkDeviceStageLayerDone(s, index);
	}
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->queue, state->partial, frame->t.rows));
	SPARK_TRY(status, MotifDeviceHyperPost(state, frame, index, MOTIF_FFN_PART));
	return status;
}

static SparkStatus MotifDeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue) {
	MotifDeviceState *state = (MotifDeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	SPARK_TRY(status, SparkDeviceStageHyperExpand(s, frame.queue, frame.t.hidden, state->streams, frame.t.rows,
		MOTIF_STREAMS, kHidden));
	for ( uint32_t index = 0u; index < MOTIF_LAYERS && status == SPARK_STATUS_OK; index++ )
		status = MotifDeviceLayerStep(state, &frame, index);
	if ( status == SPARK_STATUS_OK ) {
		const SparkHcParams params = MotifDeviceHcParams(&frame);
		const SparkNormParams norm = SparkDeviceStageNormParamsEx(frame.t.rows, kHidden, MOTIF_EPSILON, 1u, 0u, 0u);
		status = SparkOpsStreamMean(s->ops, frame.queue, state->streams, state->mixed, &params);
		SPARK_TRY(status, SparkOpsRmsNormResidual(s->ops, frame.queue, state->mixed, 0, state->head_norm, frame.t.hidden,
			&norm));
	}
	return status;
}

static const SparkDeviceStageSpec motif_device_spec = { sizeof(MotifDeviceState), 1u, MotifDevicePreInit,
	MotifDeviceShapes, MotifDeviceConfigure, 0,
	MotifDeviceScratchSlices, MotifDeviceAfterReserve, MotifDeviceBindWeights, 0, 0 };
static SparkStatus MotifDeviceBindDevice(void *model, const SparkStageRunnerDeviceWeights *weights,
	SparkStageRunnerModelGeometry *geometry)
{ return SparkDeviceStageModelBindDevice(&motif_device_spec, model, weights, geometry); }
static const uint32_t motif3_tps[4] = { 1u, 2u, 4u, 8u  };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkMotif3DeviceStageModelAt, Motif, motif3, "sparkpipe_motif3_device", "motif-3",
	&motif_device_spec, motif3_tps, SparkDeviceStageClose, MotifDeviceStep, SparkDeviceStageKeepRelocateOnly,
		MotifDeviceBindDevice)
