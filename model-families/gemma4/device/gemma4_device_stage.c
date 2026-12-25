#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_gemma4_26b_stage_model.h"
#include "sparkpipe/spark_gemma4_31b_stage_model.h"
#include "sparkpipe/spark_gemma4_device_stage.h"
#include "sparkpipe/spark_gemma4_family.h"
#include "sparkpipe/spark_kexaone2_tp16_stage_model.h"
#include "sparkpipe/spark_laguna_tp16_stage_model.h"
#include "sparkpipe/spark_muse_tp16_stage_model.h"

#define GEMMA_DEVICE_MAX_LAYERS 78u

typedef struct GemmaDeviceVariant {
	const char *tag;
	uint32_t tp_degree, projection, hidden, layers, vocab, period, phase;
	uint32_t sliding_heads, full_heads, sliding_kv_heads, sliding_dim, full_kv_heads, full_dim, key_is_value, window;
	float sliding_theta, full_theta, full_rope_scale, yarn_factor, yarn_original, yarn_beta_fast, yarn_beta_slow;
	uint32_t full_rope_dim, full_rope_pairs, embed_norm, embed_alias_first, embed_alias_count, embed_alias_row;
	float embed_scale, logit_softcap, logit_scale, norm_epsilon, post_epsilon, query_multiply, attention_scale,
		routed_scale;
	uint32_t norm_round_first, qk_weightless, qk_plain, value_norm, output_gate, head_gate, gelu_mlp, tied_head,
		layer_scalar, pre_norm;
	uint32_t moe, experts, local_experts, top_k, moe_inter, first_moe_layer, sigmoid_router, router_float;
	uint32_t (*layer_window)(uint32_t index);
	float (*layer_swiglu_limit)(uint32_t index);
} GemmaDeviceVariant;

typedef struct GemmaDeviceLayer {
	SparkTensor input_norm, post_attn_norm, pre_ff_norm, post_ff_norm, post_ff_norm_1, post_ff_norm_2, layer_scalar;
	SparkDeviceAttentionWeights attention;
	SparkDeviceFfnWeights ffn_weights;
	SparkDeviceExpertsWeights experts;
	uint32_t index, ffn;
	float limit;
} GemmaDeviceLayer;

typedef struct GemmaDeviceState {
	SparkDeviceStageBase base;
	const GemmaDeviceVariant *v;
	SparkDeviceAttentionShape sliding, full;
	SparkDeviceExpertsShape experts_shape;
	uint32_t ffn;
	GemmaDeviceLayer layers[GEMMA_DEVICE_MAX_LAYERS];
	SparkTensor normed, partial, expert_out;
	SparkDeviceAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
	SparkDeviceAttentionRope sliding_rope, full_rope;
} GemmaDeviceState;

static uint32_t Kexaone2LayerWindow(uint32_t i) { return i == 0u ? 0u : i == 1u ?
	SPARK_KEXAONE2_TP16_STAGE_WIDE_WINDOW : i % 4u == 1u ? 0u : SPARK_KEXAONE2_TP16_STAGE_WINDOW; }
static uint32_t AionLayerWindow(uint32_t i) { return i < 28u && ((0x1A21Cu >> i) & 1u) != 0u ? 0u : 2048u; }
static float Kexaone2SwigluLimit(uint32_t i) { return i >= 62u ? 7.0f : INFINITY; }
static bool GemmaDeviceFull(const GemmaDeviceVariant *v,
	uint32_t i) { return v->layer_window != 0 ? v->layer_window(i) == 0u : i % v->period == v->phase; }
static uint32_t GemmaDeviceWindow(const GemmaDeviceVariant *v,
	uint32_t i) { return v->layer_window != 0 ? v->layer_window(i) : GemmaDeviceFull(v, i) ? 0u : v->window; }
static float GemmaDeviceSwigluLimit(const GemmaDeviceVariant *v,
	uint32_t i) { return v->layer_swiglu_limit != 0 ? v->layer_swiglu_limit(i) : INFINITY; }
static uint32_t GemmaDeviceActivationOf(const GemmaDeviceVariant *v,
	const GemmaDeviceLayer *l) { return v->gelu_mlp != 0u ? SPARK_GATED_GELU_TANH : isfinite(l->limit) ?
	SPARK_GATED_SILU_GATE_LIMIT : SPARK_GATED_SILU; }
static void GemmaDevicePreInit(void *raw,
	const void *variant) { ((GemmaDeviceState *)raw)->v = (const GemmaDeviceVariant *)variant; }
static SparkDeviceAttentionShape GemmaDeviceAttentionOf(const GemmaDeviceState *s, uint32_t i)
{ SparkDeviceAttentionShape a = GemmaDeviceFull(s->v, i) ? s->full : s->sliding;
	a.window = GemmaDeviceWindow(s->v, i);
	return a;
}
static SparkDeviceExpertsShape GemmaDeviceExpertsOf(const GemmaDeviceState *s, const GemmaDeviceLayer *l)
{ SparkDeviceExpertsShape e = s->experts_shape;
	e.activation = GemmaDeviceActivationOf(s->v, l);
	e.limit = isfinite(l->limit) ? l->limit : 0.0f;
	return e;
}

static void GemmaDeviceShapes(void *raw) {
	GemmaDeviceState *state = (GemmaDeviceState *)raw;
	const GemmaDeviceVariant *v = state->v;
	const bool sl = v->sliding_kv_heads * v->sliding_dim >= v->full_kv_heads * v->full_dim;
	state->base.shape = (SparkDeviceStageShape){
		.tag = v->tag, .hidden = v->hidden, .vocab = v->vocab, .layers = v->layers, .kv_layers = v->layers,
		.kv_heads = sl ? v->sliding_kv_heads : v->full_kv_heads, .kv_head_dimension = sl ? v->sliding_dim : v->full_dim,
		.pack_alignment = GEMMA_PACK_ALIGNMENT, .epsilon = v->norm_epsilon, .post_epsilon = v->post_epsilon,
		.norm_round_first = v->norm_round_first, .tied_head = v->tied_head, .logit_softcap = v->logit_softcap,
			.logit_scale = v->logit_scale,
		.embed_alias_first = v->embed_alias_first, .embed_alias_count = v->embed_alias_count,
			.embed_alias_row = v->embed_alias_row, .projection = v->projection };
	state->sliding = (SparkDeviceAttentionShape){
		.heads = v->sliding_heads, .kv_heads = v->sliding_kv_heads, .head_dimension = v->sliding_dim,
			.rope_dimension = v->sliding_dim,
		.rope_theta = v->sliding_theta, .epsilon = v->norm_epsilon, .scale = v->attention_scale,
		.output_gate = v->output_gate != 0u ? SPARK_ATTENTION_GATE_SIGMOID_BF16 : 0u, .gate_projection = v->output_gate,
		.value_norm = v->value_norm, .qk_weightless = v->qk_weightless, .qk_plain = v->qk_plain,
			.query_multiply = v->query_multiply, .window = v->window,
		.rope_rounding = SPARK_ROPE_ROUNDING_TERMS, .head_gate = v->head_gate, .norm_round_first = v->norm_round_first };
	state->full = state->sliding;
	state->full.heads = v->full_heads;
	state->full.kv_heads = v->full_kv_heads;
	state->full.head_dimension = v->full_dim;
	state->full.rope_dimension = v->full_rope_dim;
	state->full.rope_theta = v->full_theta;
	state->full.window = 0u;
	state->full.key_is_value = v->key_is_value;
	state->full.rope_pairs = v->full_rope_pairs;
	state->full.rope_scale = v->full_rope_scale;
	state->full.yarn_factor = v->yarn_factor;
	state->full.yarn_original = v->yarn_original;
	state->full.yarn_beta_fast = v->yarn_beta_fast;
	state->full.yarn_beta_slow = v->yarn_beta_slow;
	state->experts_shape = (SparkDeviceExpertsShape){
		.experts = v->experts, .top_k = v->top_k, .intermediate = v->moe_inter,
			.activation = v->gelu_mlp != 0u ? SPARK_GATED_GELU_TANH : SPARK_GATED_SILU,
		.epsilon = v->norm_epsilon, .routed_scale = v->routed_scale, .round_logits = v->router_float != 0u ? 0u : 1u,
			.tensor_parallel = v->local_experts == v->experts ? 1u : 0u };
}

static uint32_t GemmaDeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices) {
	GemmaDeviceState *state = (GemmaDeviceState *)raw;
	const GemmaDeviceVariant *v = state->v;
	const uint64_t rows = state->base.stage.max_rows, hidden = v->hidden;
	const uint64_t fused = SparkDeviceStageMax(SparkDeviceAttentionFusedWidth(&state->sliding),
		SparkDeviceAttentionFusedWidth(&state->full));
	const uint64_t query = SparkDeviceStageMax(SparkDeviceAttentionQueryWidth(&state->sliding),
		SparkDeviceAttentionQueryWidth(&state->full));
	const uint64_t kv = SparkDeviceStageMax(SparkDeviceAttentionKvWidth(&state->sliding),
		SparkDeviceAttentionKvWidth(&state->full));
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial }, { rows * hidden * 2u,
			&state->expert_out },
		{ rows * fused * 2u, &state->attention.qkv }, { rows * query * 2u, &state->attention.query }, { rows * kv * 2u,
			&state->attention.key },
		{ rows * kv * 2u, &state->attention.value }, { rows * query * 2u, &state->attention.gated },
		{ SparkDeviceStageMax(SparkOpsAttentionScratchBytes(state->base.stage.max_rows, state->full.heads,
			state->full.head_dimension, state->base.stage.max_positions),
			SparkOpsAttentionScratchBytes(state->base.stage.max_rows, state->sliding.heads, state->sliding.head_dimension,
				state->base.stage.max_positions)), &state->attention.records },
		{ rows * SparkDeviceStageMax(query, SparkDeviceStageMax(SparkDeviceAttentionHeadGateRows(&state->sliding,
			v->tp_degree),
			SparkDeviceAttentionHeadGateRows(&state->full, v->tp_degree))) * 2u, &state->attention.gate },
		{ rows * fused / v->tp_degree * 2u, &state->attention.qkv_local }, { rows * fused * 2u,
			&state->attention.qkv_gathered },
		{ rows * 2u * state->ffn * 2u, &state->ffn_scratch.gate_up }, { rows * state->ffn * 2u,
			&state->ffn_scratch.act } };
	uint32_t count = 0u;
	for ( uint32_t i = 0u; i < sizeof(plan) / sizeof(plan[0]); i++ )
		if ( (v->moe != 0u || plan[i].target != &state->expert_out) && (v->output_gate != 0u || v->head_gate != 0u ||
			plan[i].target != &state->attention.gate) &&
			(v->tp_degree > 1u || (plan[i].target != &state->attention.qkv_local && plan[i].target !=
				&state->attention.qkv_gathered)) )
			slices[count++] = plan[i];
	return v->moe != 0u ? SparkDeviceStageAppendExpertsScratch(&state->base.stage, &state->experts_shape,
		&state->experts, slices, count) : count;
}

static SparkStatus GemmaDeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request) {
	GemmaDeviceState *state = (GemmaDeviceState *)raw;
	const GemmaDeviceVariant *v = state->v;
	(void)request;
	const SparkDeviceStageConfigValue config[] = {
		{ "hidden", v->hidden }, { "layers", v->layers }, { "vocab", v->vocab }, { "vocab_rows", SparkCeilDivU32(v->vocab,
			v->tp_degree) },
		{ "sliding_window", v->window }, { "experts", v->experts }, { "top_k", v->top_k }, { "full_period",
			v->period } };
	if ( SparkNamedPackConfigU32(&state->base.stage.pack, "ffn_rows", &state->ffn) != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(&state->base.stage, SPARK_STATUS_PARSE_ERROR,
			"the pack configuration lacks ffn_rows");
	SparkStatus status = SparkDeviceStageExpectConfig(&state->base.stage, config,
		v->moe != 0u ? 7u : (v->window != 0u ? 5u : 4u));
	if ( v->layer_window == 0 && v->window != 0u ) SPARK_TRY(status, SparkDeviceStageExpectConfig(&state->base.stage,
		&config[7], 1u));
	return status;
}

static SparkStatus GemmaDeviceAfterReserve(void *raw, const SparkStageRunnerModelOpen *request) {
	GemmaDeviceState *s = (GemmaDeviceState *)raw;
	(void)request;
	SparkDeviceAttentionRopePrepare(&s->sliding, &s->sliding_rope);
	SparkDeviceAttentionRopePrepare(&s->full, &s->full_rope);
	return SPARK_STATUS_OK;
}
static SparkStatus GemmaDeviceBindLayer(GemmaDeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index) {
	static const char *const norms[] = { "input_norm", "pre_ff_norm", "post_attn_norm", "post_ff_norm",
		"post_ff_norm_1", "post_ff_norm_2" };
	SparkDeviceStage *s = &state->base.stage;
	const GemmaDeviceVariant *v = state->v;
	GemmaDeviceLayer *layer = &state->layers[index];
	SparkTensor *targets[] = { &layer->input_norm, &layer->pre_ff_norm, &layer->post_attn_norm, &layer->post_ff_norm,
		&layer->post_ff_norm_1, &layer->post_ff_norm_2 };
	const uint32_t norm_count = v->pre_norm != 0u ? 2u : v->moe != 0u ? 6u : 4u;
	char key[64];
	uint64_t offset = 0u, bytes = 0u;
	uint32_t gate_up_rows = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	const SparkDeviceAttentionShape attention = GemmaDeviceAttentionOf(state, index);
	layer->index = index;
	layer->limit = GemmaDeviceSwigluLimit(v, index);
	for ( uint32_t n = 0u; n < norm_count && status == SPARK_STATUS_OK; n++ )
		status = SparkDeviceStageLayerTensor(s, weights, index, norms[n], "f32", (uint64_t)v->hidden * sizeof(float),
			targets[n]);
	snprintf(key, sizeof(key), "layers.%u.ffn_gate_up", index);
	SPARK_TRY(status, SparkDeviceStageEntry(s, key, "bf16", &offset, &bytes, &gate_up_rows));
	layer->ffn = gate_up_rows / 2u;
	if ( status == SPARK_STATUS_OK && (gate_up_rows % 2u != 0u || layer->ffn > state->ffn) )
		status = SparkDeviceStageRefuse(s, SPARK_STATUS_SCHEMA_ERROR, "a layer's MLP is wider than the pack's ffn_rows");
	if ( v->layer_scalar != 0u ) SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "layer_scalar",
		"f32", sizeof(float), &layer->layer_scalar));
	SPARK_TRY(status, SparkDeviceAttentionBind(s, weights, index, &attention, &layer->attention));
	SPARK_TRY(status, SparkDeviceFfnBind(s, weights, index, layer->ffn, &layer->ffn_weights));
	if ( v->moe != 0u && index >= v->first_moe_layer )
		SPARK_TRY(status, (v->sigmoid_router != 0u ? SparkDeviceSigmoidExpertsBind : SparkDeviceExpertsBind)(s, weights,
			index, &state->experts_shape, &layer->experts));
	return status;
}

static SparkStatus GemmaDeviceBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights) {
	GemmaDeviceState *s = (GemmaDeviceState *)raw;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < s->v->layers && status == SPARK_STATUS_OK; i++ ) status = GemmaDeviceBindLayer(s,
		weights, i);
	return status;
}

static SparkStatus GemmaDeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue) {
	GemmaDeviceState *state = (GemmaDeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	const GemmaDeviceVariant *v = state->v;
	const bool pre = v->pre_norm != 0u;
	SparkDeviceFrame frame;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	if ( status == SPARK_STATUS_OK && v->embed_norm != 0u ) {
		const SparkNormParams params = SparkDeviceStageNormParamsEx(frame.t.rows, v->hidden, v->norm_epsilon, 0u, 0u,
			1u);
		status = SparkOpsRmsNormResidual(s->ops, frame.queue, frame.t.hidden, 0, frame.t.hidden, frame.t.hidden,
			&params);
	} else if ( status == SPARK_STATUS_OK && v->embed_scale != 0.0f )
		status = SparkOpsScaleRows(s->ops, frame.queue, frame.t.hidden, (uint64_t)frame.t.rows * v->hidden,
			v->embed_scale);
	if ( pre ) SPARK_TRY(status, SparkDeviceStageRmsNorm(s, &frame, state->layers[0].input_norm, state->normed));
	for ( uint32_t index = 0u; index < v->layers && status == SPARK_STATUS_OK; index++ ) {
		const GemmaDeviceLayer *l = &state->layers[index];
		const bool moe = v->moe != 0u && index >= v->first_moe_layer;
		const SparkDeviceAttentionShape attn = GemmaDeviceAttentionOf(state, index);
		if ( !pre ) status = SparkDeviceStageRmsNorm(s, &frame, l->input_norm, state->normed);
		SPARK_TRY(status, SparkDeviceAttention(s, frame.queue, &attn, GemmaDeviceFull(v,
			index) ? &state->full_rope : &state->sliding_rope,
			&frame.t, &l->attention, index, &state->attention, state->normed, state->partial));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		if ( pre ) SPARK_TRY(status, SparkDeviceStageAddRmsNorm(s, &frame, state->partial, l->pre_ff_norm,
			state->normed));
		else {
			SPARK_TRY(status, SparkDeviceBranchNorm(s, frame.queue, &frame.t, state->partial, 0, 0, 0, l->post_attn_norm,
				0));
			SPARK_TRY(status, SparkDeviceStageRmsNorm(s, &frame, l->pre_ff_norm, state->normed));
		}
		SPARK_TRY(status, SparkDeviceGatedFfn(s, frame.queue, l->ffn, GemmaDeviceActivationOf(v, l),
			isfinite(l->limit) ? l->limit : 0.0f,
			&frame.t, &l->ffn_weights, &state->ffn_scratch, state->normed, state->partial));
		if ( moe && status == SPARK_STATUS_OK && (!pre || v->sigmoid_router != 0u) ) {
			const SparkDeviceExpertsShape e = GemmaDeviceExpertsOf(state, l);
			status = pre ? SparkDeviceSigmoidExperts(s, frame.queue, &e, &frame.t, index, &l->experts, &state->experts,
				state->normed, state->partial, state->expert_out) :
				SparkDeviceExperts(s, frame.queue, &e, &frame.t, index, &l->experts, &state->experts, state->expert_out);
		}
		if ( pre ) {
			const SparkTensor ffn = moe ? state->expert_out : state->partial;
			SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, ffn, frame.t.rows));
			SPARK_TRY(status, index + 1u < v->layers ?
				SparkDeviceStageAddRmsNorm(s, &frame, ffn, state->layers[index + 1u].input_norm,
					state->normed) : SparkDeviceStageAddRows(s, &frame, ffn));
		} else {
			SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
			if ( moe ) SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->expert_out, frame.t.rows));
			SPARK_TRY(status, SparkDeviceBranchNorm(s, frame.queue, &frame.t, state->partial, moe ? &state->expert_out : 0,
				moe ? &l->post_ff_norm_1 : 0, moe ? &l->post_ff_norm_2 : 0, l->post_ff_norm,
					moe || v->layer_scalar != 0u ? &l->layer_scalar : 0));
		}
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame, index));
	}
	return status;
}

static const SparkDeviceAttentionShape *GemmaDeviceKeepShape(const void *raw,
	uint32_t i) { const GemmaDeviceState *s = (const GemmaDeviceState *)raw;
	return GemmaDeviceFull(s->v, i) ? &s->full : &s->sliding;
}
static SparkStatus GemmaDeviceKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue) { GemmaDeviceState *s = (GemmaDeviceState *)model;
	return SparkDeviceStageKeepAttentionKv(&s->base.stage, queue, step, kept, s->v->layers, GemmaDeviceKeepShape, s);
}
static const SparkDeviceStageSpec gemma_device_spec = { sizeof(GemmaDeviceState), 1u, GemmaDevicePreInit,
	GemmaDeviceShapes, GemmaDeviceConfigure, 0, GemmaDeviceScratchSlices, GemmaDeviceAfterReserve,
	GemmaDeviceBindWeights, 0, 0 };
static SparkStatus GemmaDeviceBindDevice(void *model, const SparkStageRunnerDeviceWeights *weights,
	SparkStageRunnerModelGeometry *geometry) { return SparkDeviceStageModelBindDevice(&gemma_device_spec, model,
	weights, geometry); }

#define GEMMA4_BASE(tag_s, tp, proj, pfx, h, emb) \
	.tag = (tag_s), .tp_degree = (tp), .projection = (proj), .hidden = pfx##_HIDDEN, .layers = pfx##_LAYERS, \
		.vocab = 262144u, .period = pfx##_PERIOD, \
	.phase = 5u, .sliding_heads = (h), .full_heads = (h), .sliding_kv_heads = pfx##_SLIDING_KV_HEADS, \
		.sliding_dim = pfx##_SLIDING_DIM, \
	.full_kv_heads = pfx##_FULL_KV_HEADS, .full_dim = pfx##_FULL_DIM, .key_is_value = 1u, .window = 1024u, \
		.sliding_theta = 10000.0f, .full_theta = 1000000.0f, \
	.full_rope_dim = pfx##_FULL_DIM, .full_rope_pairs = 64u, .full_rope_scale = 1.0f, .embed_scale = (emb), \
		.logit_softcap = 30.0f, .norm_epsilon = 1e-6f, \
	.post_epsilon = 1e-6f, .value_norm = 1u, .attention_scale = 1.0f, .gelu_mlp = 1u, .tied_head = 1u, \
		.layer_scalar = 1u
#define GEMMA4_DENSE_CUSTOM(tag_s, tp, H, L, h, skvh, fkvh, kiv, win, emb) \
	.tag = (tag_s), .tp_degree = (tp), .projection = SPARK_PROJECTION_ROW_TILES, .hidden = (H), .layers = (L), \
		.vocab = 262144u, .period = 6u, \
	.phase = 5u, .sliding_heads = (h), .full_heads = (h), .sliding_kv_heads = (skvh), .sliding_dim = 256u, \
		.full_kv_heads = (fkvh), .full_dim = 512u, \
	.key_is_value = (kiv), .window = (win), .sliding_theta = 10000.0f, .full_theta = 1000000.0f, \
		.full_rope_dim = 512u, .full_rope_pairs = 64u, \
	.full_rope_scale = 1.0f, .embed_scale = (emb), .logit_softcap = 30.0f, .norm_epsilon = 1e-6f, \
		.post_epsilon = 1e-6f, .value_norm = 1u, \
	.attention_scale = 1.0f, .gelu_mlp = 1u, .tied_head = 1u, .layer_scalar = 1u
#define GEMMA_MOE_PRE_BASE(tag_s, tp, pfx) \
	.tag = (tag_s), .tp_degree = (tp), .projection = SPARK_PROJECTION_GEMV, .hidden = pfx##_HIDDEN, \
		.layers = pfx##_LAYERS, \
	.sliding_kv_heads = pfx##_KV_HEADS, .sliding_dim = pfx##_HEAD_DIM, .full_kv_heads = pfx##_KV_HEADS, \
		.full_dim = pfx##_HEAD_DIM, \
	.norm_round_first = 1u, .post_epsilon = 1e-6f, .attention_scale = 0.08838834764831845f, .pre_norm = 1u, \
		.moe = 1u, .experts = 256u, .sigmoid_router = 1u, .routed_scale = 2.5f
#define GEMMA4_26B_VARIANT(tp) { GEMMA4_BASE("sparkpipe_gemma4_26b_device", tp, SPARK_PROJECTION_GEMV, \
	SPARK_GEMMA4_26B_STAGE, 16u, 53.0f), \
	.moe = 1u, .experts = 128u, .local_experts = 128u / (tp), .top_k = 8u, .moe_inter = 704u }
#define GEMMA4_31B_VARIANT(tp) { GEMMA4_BASE("sparkpipe_gemma4_31b_device", tp, SPARK_PROJECTION_ROW_TILES, \
	SPARK_GEMMA4_31B_STAGE, 32u, 73.5f) }
#define GEMMA4_12B_VARIANT(tp) { GEMMA4_DENSE_CUSTOM("sparkpipe_gemma4_12b_device", tp, 3840u, 48u, 16u, 8u, 1u, \
	1u, 1024u, 61.96773353931867f) }
#define GEMMA4_E4B_VARIANT(tp) { GEMMA4_DENSE_CUSTOM("sparkpipe_gemma4_e4b_device", tp, 2560u, 42u, 8u, 2u, 2u, \
	0u, 512u, 50.59644256269407f) }
#define DSV2_PROVER_7B_VARIANT(tp) { .tag = "sparkpipe_dsv2_prover_7b_device", .tp_degree = (tp), \
	.projection = SPARK_PROJECTION_ROW_TILES, \
	.hidden = 4096u, .layers = 30u, .vocab = 102400u, .period = 1u, .phase = 0u, .sliding_heads = 32u, \
		.full_heads = 32u, .sliding_kv_heads = 32u, \
	.sliding_dim = 128u, .full_kv_heads = 32u, .full_dim = 128u, .full_rope_dim = 128u, .sliding_theta = 10000.0f, \
		.full_theta = 10000.0f, \
	.full_rope_scale = 1.0f, .norm_epsilon = 1e-6f, .post_epsilon = 1e-6f, .qk_plain = 1u, \
		.attention_scale = 0.08838834764831845f, .pre_norm = 1u }
#define JOYAI_VL_VARIANT(tp) { .tag = "sparkpipe_joyai_vl_device", .tp_degree = (tp), \
	.projection = SPARK_PROJECTION_ROW_TILES, \
	.hidden = 4096u, .layers = 36u, .vocab = 151936u, .period = 1u, .phase = 0u, .sliding_heads = 32u, \
		.full_heads = 32u, .sliding_kv_heads = 8u, \
	.sliding_dim = 128u, .full_kv_heads = 8u, .full_dim = 128u, .full_rope_dim = 128u, .sliding_theta = 5000000.0f, \
		.full_theta = 5000000.0f, \
	.full_rope_scale = 1.0f, .norm_epsilon = 1e-6f, .post_epsilon = 1e-6f, .attention_scale = 0.08838834764831845f, \
		.pre_norm = 1u }
#define AION_23B_VARIANT(tp) { .tag = "sparkpipe_aion_23b_device", .tp_degree = (tp), \
	.projection = SPARK_PROJECTION_ROW_TILES, \
	.hidden = 2048u, .layers = 28u, .vocab = 200029u, .period = 4u, .phase = 3u, .sliding_heads = 24u, \
		.full_heads = 24u, .sliding_kv_heads = 8u, \
	.sliding_dim = 128u, .full_kv_heads = 8u, .full_dim = 128u, .full_rope_dim = 128u, .window = 2048u, \
		.sliding_theta = 32000.0f, \
	.full_theta = 32000.0f, .full_rope_scale = 1.0f, .yarn_factor = 16.0f, .yarn_original = 2048.0f, \
		.yarn_beta_fast = 32.0f, .yarn_beta_slow = 1.0f, \
	.norm_epsilon = 1e-6f, .post_epsilon = 1e-6f, .attention_scale = 0.08838834764831845f, .tied_head = 1u, \
		.pre_norm = 1u, .layer_window = AionLayerWindow }
#define MUSE_GLIMMER_VARIANT(tp) { .tag = "sparkpipe_muse_glimmer_device", .tp_degree = (tp), \
	.projection = SPARK_PROJECTION_ROW_TILES, \
	.hidden = SPARK_MUSE_TP16_STAGE_HIDDEN, .layers = SPARK_MUSE_TP16_STAGE_LAYERS, .vocab = 202048u, \
		.period = SPARK_MUSE_TP16_STAGE_PERIOD, .phase = 3u, \
	.sliding_heads = 32u, .full_heads = 32u, .sliding_kv_heads = SPARK_MUSE_TP16_STAGE_SLIDING_KV_HEADS, \
		.sliding_dim = SPARK_MUSE_TP16_STAGE_SLIDING_DIM, \
	.full_kv_heads = SPARK_MUSE_TP16_STAGE_FULL_KV_HEADS, .full_dim = SPARK_MUSE_TP16_STAGE_FULL_DIM, \
		.window = 2048u, .sliding_theta = 500000.0f, \
	.full_theta = 500000.0f, .full_rope_scale = 1.0f, .embed_norm = 1u, .logit_softcap = 20.0f, \
		.logit_scale = 0.19611613513818404f, .embed_alias_first = 200091u, \
	.embed_alias_count = 2u, .norm_epsilon = 1e-5f, .post_epsilon = 1e-8f, .qk_weightless = 1u, \
		.query_multiply = 3.87f, .attention_scale = 0.08838834764831845f, .output_gate = 1u }
#define LAGUNA_VARIANT(tp) { GEMMA_MOE_PRE_BASE("sparkpipe_laguna_device", tp, SPARK_LAGUNA_TP16_STAGE), \
	.vocab = 100352u, .period = SPARK_LAGUNA_TP16_STAGE_PERIOD, \
	.sliding_heads = SPARK_LAGUNA_TP16_STAGE_SLIDING_HEADS, .full_heads = SPARK_LAGUNA_TP16_STAGE_FULL_HEADS, \
		.window = 512u, .sliding_theta = 10000.0f, \
	.full_theta = 500000.0f, .full_rope_dim = 64u, .full_rope_scale = 1.4852030263919618f, .yarn_factor = 128.0f, \
		.yarn_original = 8192.0f, .yarn_beta_fast = 32.0f, \
	.yarn_beta_slow = 1.0f, .norm_epsilon = 1e-6f, .head_gate = 1u, .local_experts = 256u / (tp), .top_k = 10u, \
		.moe_inter = 1024u, .first_moe_layer = 1u }
#define KEXAONE2_VARIANT(tp) { GEMMA_MOE_PRE_BASE("sparkpipe_kexaone2_device", tp, SPARK_KEXAONE2_TP16_STAGE), \
	.vocab = 153600u, .period = 4u, .phase = 1u, \
	.sliding_heads = SPARK_KEXAONE2_TP16_STAGE_HEADS, .full_heads = SPARK_KEXAONE2_TP16_STAGE_HEADS, \
		.window = SPARK_KEXAONE2_TP16_STAGE_WINDOW, .sliding_theta = 1000000.0f, \
	.full_theta = 1000000.0f, .full_rope_scale = 1.0f, .norm_epsilon = 1e-5f, .local_experts = 256u, .top_k = 8u, \
		.moe_inter = 2048u / (tp), .first_moe_layer = 2u, \
	.router_float = 1u, .layer_window = Kexaone2LayerWindow, .layer_swiglu_limit = Kexaone2SwigluLimit }
#define GEMMA_MODEL(fn_name, id, tag_s, name_s, V) \
	static const GemmaDeviceVariant id##_variants[4] = { V(1u), V(2u), V(4u), V(8u) }; \
	SPARK_DEVICE_STAGE_DEFINE_TP4(fn_name, Gemma, id, tag_s, name_s, &gemma_device_spec, id##_variants, \
		SparkDeviceStageClose, GemmaDeviceStep, GemmaDeviceKeepRows, GemmaDeviceBindDevice)

GEMMA_MODEL(SparkGemma4_26bDeviceStageModelAt, gemma4_26b, "sparkpipe_gemma4_26b_device", "gemma4-26b-a4b",
	GEMMA4_26B_VARIANT)
GEMMA_MODEL(SparkGemma4_31bDeviceStageModelAt, gemma4_31b, "sparkpipe_gemma4_31b_device", "gemma4-31b",
	GEMMA4_31B_VARIANT)
GEMMA_MODEL(SparkGemma4_12bDeviceStageModelAt, gemma4_12b, "sparkpipe_gemma4_12b_device", "gemma-4-12b",
	GEMMA4_12B_VARIANT)
GEMMA_MODEL(SparkGemma4_E4bDeviceStageModelAt, gemma4_e4b, "sparkpipe_gemma4_e4b_device", "gemma-4-e4b",
	GEMMA4_E4B_VARIANT)
GEMMA_MODEL(SparkDeepSeekProverV2_7bDeviceStageModelAt, dsv2_prover_7b, "sparkpipe_dsv2_prover_7b_device",
	"deepseek-prover-v2-7b", DSV2_PROVER_7B_VARIANT)
GEMMA_MODEL(SparkJoyAiVlInteractionDeviceStageModelAt, joyai_vl, "sparkpipe_joyai_vl_device",
	"joyai-vl-interaction", JOYAI_VL_VARIANT)
GEMMA_MODEL(SparkAion10Instruct23bDeviceStageModelAt, aion_23b, "sparkpipe_aion_23b_device",
	"aion-1.0-instruct-2.3b", AION_23B_VARIANT)
GEMMA_MODEL(SparkMuseGlimmerDeviceStageModelAt, muse, "sparkpipe_muse_glimmer_device", "muse-glimmer-30b",
	MUSE_GLIMMER_VARIANT)
GEMMA_MODEL(SparkLagunaDeviceStageModelAt, laguna, "sparkpipe_laguna_device", "laguna-s-2.1", LAGUNA_VARIANT)
GEMMA_MODEL(SparkKexaone2DeviceStageModelAt, kexaone2, "sparkpipe_kexaone2_device", "k-exaone-2.0",
	KEXAONE2_VARIANT)
const SparkStageRunnerModelInterface *SparkGemma4_26bDeviceStageModel(
	void) { return SparkGemma4_26bDeviceStageModelAt(1u); }
const SparkStageRunnerModelInterface *SparkGemma4_31bDeviceStageModel(
	void) { return SparkGemma4_31bDeviceStageModelAt(1u); }
const SparkStageRunnerModelInterface *SparkMuseGlimmerDeviceStageModel(
	void) { return SparkMuseGlimmerDeviceStageModelAt(1u); }
