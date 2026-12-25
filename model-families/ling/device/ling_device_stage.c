#include <math.h>

#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_ling_device_stage.h"
#include "sparkpipe/spark_ling_family.h"
#include "sparkpipe/spark_ling3_stage_model.h"
#include "sparkpipe/spark_solar_open2_tp16_stage_model.h"

#define LING_DEVICE_MAX_LAYERS 72u

typedef struct LingDeviceVariant {
	const char *tag, *name;
	uint32_t tp_degree, projection, hidden, layers, vocab, period, phase, dense_layers, kda_heads, kda_dim, kda_rank,
		conv;
	float kda_lower_bound;
	uint32_t attention, mla_heads, nope, rope, value_dim, latent, q_lora;
	float rope_theta;
	uint32_t gqa_heads, gqa_kv_heads, gqa_head_dim, experts, local_experts, top_k, groups, topk_groups, moe_inter,
		shared_rows;
	float route_scale, norm_epsilon;
	uint32_t norm_round_first, kda_doubled_beta, kda_conv_rounded_sum, kda_norm_round_once, ffn_silu_rounded,
		expert_weight_after_down, tp_partials_f32;
	float (*routed_limit)(uint32_t layer), (*shared_limit)(uint32_t layer);
} LingDeviceVariant;

typedef struct LingDeviceLayer {
	SparkTensor input_norm, post_norm;
	SparkDeviceChannelDeltaWeights delta;
	SparkDeviceLatentAttentionWeights attention;
	SparkDeviceAttentionWeights gqa;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertsWeights experts;
	uint32_t index, recurrent_index, kv_index;
} LingDeviceLayer;

typedef struct LingDeviceState {
	SparkDeviceStageBase base;
	const LingDeviceVariant *v;
	SparkDeviceChannelDeltaShape delta_shape;
	SparkDeviceLatentAttentionShape attention_shape;
	SparkDeviceLatentAttentionRope rope;
	SparkDeviceAttentionShape gqa_shape;
	SparkDeviceAttentionRope gqa_rope;
	SparkDeviceExpertsShape experts_shape;
	LingDeviceLayer layers[LING_DEVICE_MAX_LAYERS];
	uint32_t ffn;
	SparkTensor normed, partial, partial_f32, shared_out;
	SparkDeviceChannelDeltaScratch delta;
	SparkDeviceLatentAttentionScratch attention;
	SparkDeviceAttentionScratch gqa;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} LingDeviceState;

static float Ling3RoutedLimit(uint32_t layer) { return layer >= 35u ? 4.0f : 0.0f; }
static float Ling3SharedLimit(uint32_t layer) { return layer >= 40u ? 7.0f : layer >= 34u ? 5.0f : 0.0f; }
static float Ling31RoutedLimit(uint32_t layer) { return layer >= 65u ? 10.0f : 0.0f; }
static float Ling31SharedLimit(uint32_t layer) { return layer >= 64u ? 10.0f : 0.0f; }
static float LingZeroLimit(uint32_t layer) { (void)layer;
	return 0.0f;
}
static bool LingDeviceIsGqa(const LingDeviceVariant *v) { return v->attention == LING_ATTENTION_GQA; }
static bool LingDeviceIsAttn(const LingDeviceVariant *v, uint32_t i) { return i % v->period == v->phase; }
static uint32_t LingDeviceAttnLayers(const LingDeviceVariant *v) { return v->layers / v->period; }
static uint32_t LingDeviceKdaLayers(const LingDeviceVariant *v) { return v->layers - LingDeviceAttnLayers(v); }
static uint32_t LingDeviceKdaRankHeads(const LingDeviceVariant *v) { return v->kda_heads / v->tp_degree; }
static uint32_t LingDeviceMlaRankHeads(const LingDeviceVariant *v) { return v->mla_heads / v->tp_degree; }
static uint32_t LingDeviceQkDim(const LingDeviceVariant *v) { return v->nope + v->rope; }
static uint64_t LingDevicePartialBytes(const LingDeviceVariant *v) { return v->tp_partials_f32 != 0u ? 4u : 2u; }
static SparkTensor LingDevicePartial(const LingDeviceState *s) { return s->v->tp_partials_f32 != 0u ?
	s->partial_f32 : s->partial; }
static void LingDevicePreInit(void *raw,
	const void *variant) { ((LingDeviceState *)raw)->v = (const LingDeviceVariant *)variant; }

static void LingDeviceShapes(void *raw) {
	LingDeviceState *state = (LingDeviceState *)raw;
	const LingDeviceVariant *v = state->v;
	const bool gqa = LingDeviceIsGqa(v);
	state->base.shape = (SparkDeviceStageShape){
		.tag = v->tag, .hidden = v->hidden, .vocab = v->vocab, .layers = v->layers, .kv_layers = LingDeviceAttnLayers(v),
		.kv_heads = gqa ? v->gqa_kv_heads : 1u,
			.kv_head_dimension = gqa ? v->gqa_head_dim : (v->latent + v->rope + v->latent) / 2u,
		.pack_alignment = LG_PACK_ALIGNMENT, .epsilon = v->norm_epsilon, .projection = v->projection,
			.norm_round_first = v->norm_round_first
	};
	state->delta_shape = (SparkDeviceChannelDeltaShape){
		.heads = LingDeviceKdaRankHeads(v), .dimension = v->kda_dim, .conv_taps = v->conv, .low_rank = v->kda_rank,
		.epsilon = v->norm_epsilon, .l2_epsilon = 1e-6f, .minimum_log_decay = v->kda_lower_bound,
		.beta_mode = v->kda_doubled_beta != 0u ? SPARK_DELTA_BETA_DOUBLED : SPARK_DELTA_BETA_SIGMOID,
		.conv_swish_once = v->kda_conv_rounded_sum != 0u ? 0u : 1u, .norm_round_once = v->kda_norm_round_once,
			.output_f32 = v->tp_partials_f32
	};
	state->attention_shape = (SparkDeviceLatentAttentionShape){
		.heads = v->mla_heads, .nope = v->nope, .rope = v->rope, .latent = v->latent, .value_dimension = v->value_dim,
		.rope_theta = v->rope_theta, .rope_rounding = SPARK_ROPE_ROUNDING_TERMS, .epsilon = v->norm_epsilon,
		.scale = LingDeviceQkDim(v) != 0u ? 1.0f / sqrtf((float)LingDeviceQkDim(v)) : 0.0f, .head_gate = 1u,
			.query_lora = v->q_lora
	};
	state->gqa_shape = (SparkDeviceAttentionShape){
		.heads = v->gqa_heads, .kv_heads = v->gqa_kv_heads, .head_dimension = v->gqa_head_dim,
			.epsilon = v->norm_epsilon,
		.scale = gqa ? 1.0f / sqrtf((float)v->gqa_head_dim) : 0.0f, .qk_plain = 1u,
			.output_gate = SPARK_ATTENTION_GATE_SIGMOID_BF16,
		.gate_projection = 1u, .tensor_prefix = "gqa", .output_f32 = v->tp_partials_f32
	};
	state->experts_shape = (SparkDeviceExpertsShape){
		.experts = v->experts, .top_k = v->top_k, .intermediate = v->moe_inter,
		.activation = v->ffn_silu_rounded != 0u ? SPARK_GATED_SILU_ROUNDED_CLAMP : SPARK_GATED_SILU_CLAMP,
		.epsilon = v->norm_epsilon, .routed_scale = v->route_scale, .groups = v->groups, .topk_groups = v->topk_groups,
		.router = "router", .tensor_parallel = v->local_experts == v->experts ? 1u : 0u,
		.weight_after_down = v->expert_weight_after_down, .output_f32 = v->tp_partials_f32
	};
}

static uint32_t LingDeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices) {
	LingDeviceState *state = (LingDeviceState *)raw;
	const LingDeviceVariant *v = state->v;
	const uint64_t rows = state->base.stage.max_rows, hidden = v->hidden, heads = LingDeviceMlaRankHeads(v);
	const uint64_t slot = (uint64_t)v->latent + v->rope, ffn = SparkDeviceStageMax(state->ffn, v->shared_rows),
		pb = LingDevicePartialBytes(v);
	const uint64_t fused = SparkDeviceAttentionFusedWidth(&state->gqa_shape),
		query = SparkDeviceAttentionQueryWidth(&state->gqa_shape);
	const uint64_t kv = SparkDeviceAttentionKvWidth(&state->gqa_shape);
	const SparkDeviceStageSlice latent[] = {
		{ rows * v->q_lora * 2u, &state->attention.query_lora },
		{ rows * heads * LingDeviceQkDim(v) * 2u, &state->attention.query }, { rows * slot * 2u, &state->attention.kv },
		{ rows * heads * 2u, &state->attention.gate }, { rows * heads * slot * 2u, &state->attention.packed },
		{ SparkOpsAttentionScratchBytes(state->base.stage.max_rows, LingDeviceMlaRankHeads(v), v->latent,
			state->base.stage.max_positions), &state->attention.records },
		{ rows * heads * v->latent * 2u, &state->attention.latent }, { rows * heads * v->value_dim * 2u,
			&state->attention.value }
	};
	const SparkDeviceStageSlice grouped[] = {
		{ rows * fused * 2u, &state->gqa.qkv }, { rows * query * 2u, &state->gqa.query },
		{ rows * kv * 2u, &state->gqa.key }, { rows * kv * 2u, &state->gqa.value },
		{ SparkOpsAttentionScratchBytes(state->base.stage.max_rows, v->gqa_heads, v->gqa_head_dim,
			state->base.stage.max_positions), &state->gqa.records },
		{ rows * query * 2u, &state->gqa.gate }, { rows * query * 2u, &state->gqa.gated },
		{ rows * fused * 2u, &state->gqa.qkv_local }, { rows * fused * 2u, &state->gqa.qkv_gathered }
	};
	const uint64_t kda_w = (uint64_t)LingDeviceKdaRankHeads(v) * v->kda_dim;
	const uint64_t dequant_r = SparkDeviceStageMax(2u * ffn, SparkDeviceStageMax(3u * kda_w,
		SparkDeviceStageMax(heads * LingDeviceQkDim(v), hidden)));
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial },
		{ rows * hidden * pb, &state->partial_f32 }, { rows * hidden * pb, &state->shared_out },
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up }, { rows * ffn * 2u, &state->ffn_scratch.act },
		{ dequant_r * SparkDeviceStageMax(hidden, v->q_lora) * sizeof(uint16_t), &state->base.stage.dequant } };
	uint32_t count = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan);
	count = SparkDeviceStageAppendChannelDeltaScratch(&state->base.stage, &state->delta_shape, LingDeviceKdaLayers(v),
		SparkDeviceStageMax(v->kda_rank, 64u), &state->delta, slices, count);
	count = LingDeviceIsGqa(v) ? SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count,
		grouped) : SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, latent);
	return SparkDeviceStageAppendExpertsScratch(&state->base.stage, &state->experts_shape, &state->experts, slices,
		count);
}

static uint32_t LingDeviceRecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools) {
	const LingDeviceState *state = (const LingDeviceState *)raw;
	pools[0] = (SparkDeviceStageRecurrentPlan){ LingDeviceKdaLayers(state->v),
		SparkDeviceChannelDeltaStateBytes(&state->delta_shape) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ LingDeviceKdaLayers(state->v),
		SparkDeviceChannelDeltaWindowBytes(&state->delta_shape) };
	return SPARK_DEVICE_GATED_DELTA_POOLS;
}
static SparkStatus LingDeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request) {
	LingDeviceState *state = (LingDeviceState *)raw;
	const LingDeviceVariant *v = state->v;
	(void)request;
	const SparkDeviceStageConfigValue config[] = { { "hidden", v->hidden }, { "layers", v->layers }, { "vocab",
		v->vocab },
		{ "vocab_rows", SparkCeilDivU32(v->vocab, v->tp_degree) }, { "experts", v->experts }, { "local_experts",
			v->local_experts },
		{ "top_k", v->top_k }, { "shared_rows", v->shared_rows } };
	if ( SparkNamedPackConfigU32(&state->base.stage.pack, "ffn_rows", &state->ffn) != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(&state->base.stage, SPARK_STATUS_PARSE_ERROR,
			"the pack configuration lacks ffn_rows");
	return SparkDeviceStageExpectConfig(&state->base.stage, config, sizeof(config) / sizeof(config[0]));
}
static SparkStatus LingDeviceAfterReserve(void *raw, const SparkStageRunnerModelOpen *request) {
	LingDeviceState *state = (LingDeviceState *)raw;
	(void)request;
	if ( LingDeviceIsGqa(state->v) ) SparkDeviceAttentionRopePrepare(&state->gqa_shape, &state->gqa_rope);
	else SparkDeviceLatentAttentionRopePrepare(&state->attention_shape, LingDeviceMlaRankHeads(state->v),
		&state->rope);
	return SPARK_STATUS_OK;
}

static SparkStatus LingDeviceBindLayer(LingDeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index, uint32_t *recurrent, uint32_t *kv) {
	SparkDeviceStage *s = &state->base.stage;
	const LingDeviceVariant *v = state->v;
	LingDeviceLayer *layer = &state->layers[index];
	layer->index = index;
	SparkStatus status = SparkDeviceStageLayerTensor(s, weights, index, "input_norm", "f32",
		(uint64_t)v->hidden * sizeof(float), &layer->input_norm);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "post_norm", "f32",
		(uint64_t)v->hidden * sizeof(float), &layer->post_norm));
	if ( status == SPARK_STATUS_OK && LingDeviceIsAttn(v, index) ) {
		layer->kv_index = (*kv)++;
		status = LingDeviceIsGqa(v) ? SparkDeviceAttentionBind(s, weights, index, &state->gqa_shape, &layer->gqa) :
			SparkDeviceLatentAttentionBind(s, weights, index, &state->attention_shape, &layer->attention);
	} else if ( status == SPARK_STATUS_OK ) {
		layer->recurrent_index = (*recurrent)++;
		status = SparkDeviceChannelDeltaBind(s, weights, index, &state->delta_shape, &layer->delta);
	}
	if ( status == SPARK_STATUS_OK && index < v->dense_layers ) return SparkDeviceFfnBind(s, weights, index,
		state->ffn, &layer->ffn);
	SPARK_TRY(status, SparkDeviceSigmoidExpertsBind(s, weights, index, &state->experts_shape, &layer->experts));
	SPARK_TRY(status, SparkDeviceFfnBindNamed(s, weights, index, "shared_gate_up", "shared_down", v->shared_rows,
		&layer->shared));
	return status;
}

static SparkStatus LingDeviceBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights) {
	LingDeviceState *state = (LingDeviceState *)raw;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t recurrent = 0u, kv = 0u;
	for ( uint32_t index = 0u; index < state->v->layers && status == SPARK_STATUS_OK; index++ )
		status = LingDeviceBindLayer(state, weights, index, &recurrent, &kv);
	return status;
}

static SparkStatus LingDeviceAllReduce(LingDeviceState *state, const SparkDeviceFrame *frame) {
	return state->v->tp_partials_f32 != 0u ?
		SparkDeviceStageAllReduceF32(&state->base.stage, frame->queue, state->partial_f32, state->partial,
			frame->t.rows) :
		SparkDeviceStageAllReduce(&state->base.stage, frame->queue, state->partial, frame->t.rows);
}

static SparkStatus LingDeviceExperts(LingDeviceState *state, const SparkDeviceFrame *frame,
	const LingDeviceLayer *layer, uint32_t index) {
	SparkDeviceStage *s = &state->base.stage;
	const LingDeviceVariant *v = state->v;
	const float routed = v->routed_limit(index), shared = v->shared_limit(index);
	const uint32_t activation = v->ffn_silu_rounded != 0u ? SPARK_GATED_SILU_ROUNDED_CLAMP : SPARK_GATED_SILU_CLAMP;
	SparkDeviceExpertsShape shape = state->experts_shape;
	shape.limit = routed > 0.0f ? routed : INFINITY;
	SparkStatus status = (v->tp_partials_f32 != 0u ? SparkDeviceGatedFfnF32 : SparkDeviceGatedFfn)(s, frame->queue,
		v->shared_rows, activation,
		shared > 0.0f ? shared : INFINITY, &frame->t, &layer->shared, &state->ffn_scratch, state->normed,
			state->shared_out);
	SPARK_TRY(status, SparkDeviceSigmoidExperts(s, frame->queue, &shape, &frame->t, index, &layer->experts,
		&state->experts, state->normed, state->shared_out, LingDevicePartial(state)));
	return status;
}

static SparkStatus LingDeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue) {
	LingDeviceState *state = (LingDeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	const LingDeviceVariant *v = state->v;
	SparkDeviceFrame frame;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	for ( uint32_t index = 0u; index < v->layers && status == SPARK_STATUS_OK; index++ ) {
		const LingDeviceLayer *layer = &state->layers[index];
		status = index == 0u ? SparkDeviceStageRmsNorm(s, &frame, layer->input_norm, state->normed) :
			SparkDeviceStageAddRmsNorm(s, &frame, state->partial, layer->input_norm, state->normed);
		SPARK_TRY(status, LingDeviceIsAttn(v, index) ?
			(LingDeviceIsGqa(v) ?
				SparkDeviceAttention(s, frame.queue, &state->gqa_shape, &state->gqa_rope, &frame.t, &layer->gqa,
					layer->kv_index, &state->gqa, state->normed, LingDevicePartial(state)) :
				SparkDeviceLatentAttention(s, frame.queue, &state->attention_shape, &state->rope, &frame.t, &layer->attention,
					layer->kv_index, &state->attention, state->normed, state->partial)) :
			SparkDeviceChannelDelta(s, frame.queue, &state->delta_shape, &frame.t, &layer->delta, layer->recurrent_index,
				&state->delta, state->normed, LingDevicePartial(state)));
		SPARK_TRY(status, LingDeviceAllReduce(state, &frame));
		SPARK_TRY(status, SparkDeviceStageAddRmsNorm(s, &frame, state->partial, layer->post_norm, state->normed));
		SPARK_TRY(status, index < v->dense_layers ?
			SparkDeviceGatedFfn(s, frame.queue, state->ffn,
				v->ffn_silu_rounded != 0u ? SPARK_GATED_SILU_ROUNDED : SPARK_GATED_SILU,
				0.0f, &frame.t, &layer->ffn, &state->ffn_scratch, state->normed, state->partial) :
			LingDeviceExperts(state, &frame, layer, index));
		SPARK_TRY(status, LingDeviceAllReduce(state, &frame));
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame, index));
	}
	SPARK_TRY(status, SparkDeviceStageAddRows(s, &frame, state->partial));
	return status;
}

static SparkStatus LingDeviceKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue) {
	LingDeviceState *state = (LingDeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = (SparkDeviceQueue *)queue;
	SparkDeviceKeepTensors keep;
	SparkStatus status = SparkDeviceStageKeepTables(s, step, kept, &keep);
	for ( uint32_t i = 0u; i < state->v->layers && status == SPARK_STATUS_OK; i++ )
		if ( !LingDeviceIsAttn(state->v, i) )
			status = SparkDeviceChannelDeltaKeep(s, q, &state->delta_shape, &keep, &state->layers[i].delta,
				state->layers[i].recurrent_index, &state->delta);
	if ( status == SPARK_STATUS_OK && step->tree != 0u ) status = SparkDeviceStageKeepRelocate(s, q, step, &keep);
	return status;
}

static const SparkDeviceStageSpec ling_device_spec = { sizeof(LingDeviceState), 0u, LingDevicePreInit,
	LingDeviceShapes, LingDeviceConfigure,
	LingDeviceRecurrentPools, LingDeviceScratchSlices, LingDeviceAfterReserve, LingDeviceBindWeights, 0, 0 };
static SparkStatus LingDeviceBindDevice(void *model, const SparkStageRunnerDeviceWeights *weights,
	SparkStageRunnerModelGeometry *geometry)
{ return SparkDeviceStageModelBindDevice(&ling_device_spec, model, weights, geometry); }

#define LING3_VARIANT(tag_s, name_s, tp) \
	{ (tag_s), (name_s), (tp), SPARK_PROJECTION_GEMV, SPARK_LING3_STAGE_HIDDEN, SPARK_LING3_STAGE_LAYERS, 157184u, \
		SPARK_LING3_STAGE_PERIOD, 5u, 2u, \
	  32u, 128u, 0u, 4u, -5.0f, LING_ATTENTION_MLA, 32u, 128u, SPARK_LING3_STAGE_ROPE, 128u, \
	  	SPARK_LING3_STAGE_LATENT, 0u, 6000000.0f, 0u, 0u, 0u, \
	  512u, 512u / (tp), 8u, 8u, 4u, 768u, (768u / (tp) + 63u) / 64u * 64u, 2.5f, LG_EPSILON, 1u, 0u, 0u, 1u, 1u, 1u, \
	  	0u, Ling3RoutedLimit, Ling3SharedLimit }
#define LING31_VARIANT(tag_s, name_s, tp) \
	{ (tag_s), (name_s), (tp), SPARK_PROJECTION_GEMV, 4096u, 72u, 157184u, 8u, 7u, 4u, \
	  64u, 128u, 0u, 4u, -5.0f, LING_ATTENTION_MLA, 64u, 128u, 64u, 128u, 512u, 1536u, 6000000.0f, 0u, 0u, 0u, \
	  512u, 512u / (tp), 8u, 8u, 4u, 1280u, (1280u / (tp) + 63u) / 64u * 64u, 2.5f, LG_EPSILON, 1u, 0u, 0u, 1u, 1u, \
	  	1u, 0u, Ling31RoutedLimit, Ling31SharedLimit }
#define SOLAR_VARIANT(tp) \
	{ "sparkpipe_solar_open2_device", "solar-open-2", (tp), SPARK_PROJECTION_GEMV, \
		SPARK_SOLAR_OPEN2_TP16_STAGE_HIDDEN, \
	  SPARK_SOLAR_OPEN2_TP16_STAGE_LAYERS, 196608u, SPARK_SOLAR_OPEN2_TP16_STAGE_PERIOD, 0u, 0u, 64u, 128u, 128u, 4u, \
	  	-5.0f, LING_ATTENTION_GQA, \
	  0u, 0u, 0u, 0u, 0u, 0u, 0.0f, SPARK_SOLAR_OPEN2_TP16_STAGE_HEADS, SPARK_SOLAR_OPEN2_TP16_STAGE_KV_HEADS, \
	  	SPARK_SOLAR_OPEN2_TP16_STAGE_HEAD_DIM, \
	  320u, 320u, 8u, 1u, 1u, 1280u / (tp), (1280u / (tp) + 63u) / 64u * 64u, 1.0f, 1e-5f, 1u, 1u, 1u, 1u, 1u, 1u, \
	  	1u, LingZeroLimit, LingZeroLimit }
#define LING_MODEL(fn_name, id, tag_s, name_s, V) \
	static const LingDeviceVariant ling_##id##_variants[4] = { V(tag_s, name_s, 1u), V(tag_s, name_s, 2u), V(tag_s, \
		name_s, 4u), V(tag_s, name_s, 8u) }; \
	SPARK_DEVICE_STAGE_DEFINE_TP4(fn_name, Ling, id, tag_s, name_s, &ling_device_spec, ling_##id##_variants, \
		SparkDeviceStageClose, LingDeviceStep, LingDeviceKeepRows, LingDeviceBindDevice)

LING_MODEL(SparkLing3FlashDeviceStageModelAt, flash, "sparkpipe_ling3_device", "ling-3.0-flash", LING3_VARIANT)
LING_MODEL(SparkLing3FinDeviceStageModelAt, fin, "sparkpipe_ling3_fin_device", "ling-3.0-flash-fin", LING3_VARIANT)
LING_MODEL(SparkLing31FlashDeviceStageModelAt, ling31, "sparkpipe_ling31_device", "ling-3.1-flash", LING31_VARIANT)
LING_MODEL(SparkLing32FlashDeviceStageModelAt, ling32, "sparkpipe_ling32_device", "ling-3.2-flash", LING31_VARIANT)
LING_MODEL(SparkLingSante31FlashDeviceStageModelAt, sante31, "sparkpipe_lingsante31_flash_device",
	"lingsante-3.1-flash", LING31_VARIANT)
LING_MODEL(SparkLing32AirDeviceStageModelAt, air32, "sparkpipe_ling32_air_device", "ling-3.2-air", LING3_VARIANT)
LING_MODEL(SparkLingSante31AirVlDeviceStageModelAt, sante31_air, "sparkpipe_lingsante31_air_vl_device",
	"lingsante-3.1-air-vl", LING3_VARIANT)
static const LingDeviceVariant ling_solar_variants[4] = { SOLAR_VARIANT(1u), SOLAR_VARIANT(2u), SOLAR_VARIANT(4u),
	SOLAR_VARIANT(8u)  };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkSolarOpen2DeviceStageModelAt, Ling, solar, "sparkpipe_solar_open2_device",
	"solar-open-2", &ling_device_spec, ling_solar_variants, SparkDeviceStageClose, LingDeviceStep, LingDeviceKeepRows,
	LingDeviceBindDevice)
