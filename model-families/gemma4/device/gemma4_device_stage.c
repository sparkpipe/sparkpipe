#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "model-families/common/include/sparkpipe/spark_device_stage_ext.h"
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
SDS_PRE_INIT_PTR(GemmaDevicePreInit, GemmaDeviceState, GemmaDeviceVariant, v)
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

static SparkDeviceAttentionShape GemmaFullShape(const GemmaDeviceVariant *v, SparkDeviceAttentionShape f)
{
	f.heads = v->full_heads;
	f.kv_heads = v->full_kv_heads;
	f.head_dimension = v->full_dim;
	f.rope_dimension = v->full_rope_dim;
	f.rope_theta = v->full_theta;
	f.window = 0u;
	f.key_is_value = v->key_is_value;
	f.rope_pairs = v->full_rope_pairs;
	f.rope_scale = v->full_rope_scale;
	f.yarn_factor = v->yarn_factor;
	f.yarn_original = v->yarn_original;
	f.yarn_beta_fast = v->yarn_beta_fast;
	f.yarn_beta_slow = v->yarn_beta_slow;
	return f;
}

static void GemmaDeviceShapes(void *raw) {
	GemmaDeviceState *state = (GemmaDeviceState *)raw;
	const GemmaDeviceVariant *v = state->v;
	const bool sl = v->sliding_kv_heads * v->sliding_dim >= v->full_kv_heads * v->full_dim;
	state->base.shape = (SparkDeviceStageShape){
		.tag = v->tag, .hidden = v->hidden, .vocab = v->vocab, .layers = v->layers, .kv_layers = v->layers,
		.kv_heads = sl ? v->sliding_kv_heads : v->full_kv_heads,
			.kv_head_dimension = sl ? v->sliding_dim : v->full_dim,
		.pack_alignment = GEMMA_PACK_ALIGNMENT, .epsilon = v->norm_epsilon, .post_epsilon = v->post_epsilon,
		.norm_round_first = v->norm_round_first, .tied_head = v->tied_head, .logit_softcap = v->logit_softcap,
			.logit_scale = v->logit_scale,
		.embed_alias_first = v->embed_alias_first, .embed_alias_count = v->embed_alias_count,
			.embed_alias_row = v->embed_alias_row, .projection = v->projection };
	state->sliding = (SparkDeviceAttentionShape){
		.heads = v->sliding_heads, .kv_heads = v->sliding_kv_heads, .head_dimension = v->sliding_dim,
			.rope_dimension = v->sliding_dim,
		.rope_theta = v->sliding_theta, .epsilon = v->norm_epsilon, .scale = v->attention_scale,
		.output_gate = v->output_gate != 0u ? SPARK_ATTENTION_GATE_SIGMOID_BF16 : 0u,
			.gate_projection = v->output_gate,
		.value_norm = v->value_norm, .qk_weightless = v->qk_weightless, .qk_plain = v->qk_plain,
			.query_multiply = v->query_multiply, .window = v->window,
		.rope_rounding = SPARK_ROPE_ROUNDING_TERMS, .head_gate = v->head_gate,
			.norm_round_first = v->norm_round_first };
	state->full = GemmaFullShape(v, state->sliding);
	state->experts_shape = (SparkDeviceExpertsShape){
		.experts = v->experts, .top_k = v->top_k, .intermediate = v->moe_inter,
			.activation = v->gelu_mlp != 0u ? SPARK_GATED_GELU_TANH : SPARK_GATED_SILU,
		.epsilon = v->norm_epsilon, .routed_scale = v->routed_scale, .round_logits = v->router_float != 0u ? 0u : 1u,
			.tensor_parallel = v->local_experts == v->experts ? 1u : 0u };
}

static bool GemmaKeepSlice(const GemmaDeviceState *st, const SparkTensor *t)
{
	const GemmaDeviceVariant *v = st->v;
	if ( t == &st->expert_out ) return v->moe != 0u;
	if ( t == &st->attention.gate ) return v->output_gate != 0u || v->head_gate != 0u;
	if ( t == &st->attention.qkv_local || t == &st->attention.qkv_gathered ) return v->tp_degree > 1u;
	return true;
}

static uint64_t GemmaRecBytes(const GemmaDeviceState *st)
{
	const SparkDeviceStage *s = &st->base.stage;
	return SparkDeviceStageMax(
		SparkOpsAttentionScratchBytes(s->max_rows, st->full.heads, st->full.head_dimension, s->max_positions),
		SparkOpsAttentionScratchBytes(s->max_rows, st->sliding.heads, st->sliding.head_dimension, s->max_positions));
}

static uint64_t GemmaGateRows(const GemmaDeviceState *st, uint64_t qu)
{
	return SparkDeviceStageMax(qu, SparkDeviceStageMax(
		SparkDeviceAttentionHeadGateRows(&st->sliding, st->v->tp_degree),
		SparkDeviceAttentionHeadGateRows(&st->full, st->v->tp_degree)));
}

static uint32_t GemmaDeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	GemmaDeviceState *st = (GemmaDeviceState *)raw;
	SparkDeviceStage *s = &st->base.stage;
	const GemmaDeviceVariant *v = st->v;
	const uint64_t r = s->max_rows, hb = r * v->hidden * 2u;
	const uint64_t fu = SparkDeviceStageMax(SparkDeviceAttentionFusedWidth(&st->sliding),
		SparkDeviceAttentionFusedWidth(&st->full));
	const uint64_t qu = SparkDeviceStageMax(SparkDeviceAttentionQueryWidth(&st->sliding),
		SparkDeviceAttentionQueryWidth(&st->full));
	const uint64_t kv = SparkDeviceStageMax(SparkDeviceAttentionKvWidth(&st->sliding),
		SparkDeviceAttentionKvWidth(&st->full));
	const uint64_t rec = GemmaRecBytes(st), hg = GemmaGateRows(st, qu);
	const SparkDeviceStageSlice plan[] = {
		{ hb, &st->normed }, { hb, &st->partial }, { hb, &st->expert_out },
		{ r * fu * 2u, &st->attention.qkv }, { r * qu * 2u, &st->attention.query },
		{ r * kv * 2u, &st->attention.key }, { r * kv * 2u, &st->attention.value },
		{ r * qu * 2u, &st->attention.gated }, { rec, &st->attention.records },
		{ r * hg * 2u, &st->attention.gate }, { r * fu / v->tp_degree * 2u, &st->attention.qkv_local },
		{ r * fu * 2u, &st->attention.qkv_gathered },
		{ r * 4u * st->ffn, &st->ffn_scratch.gate_up }, { r * 2u * st->ffn, &st->ffn_scratch.act }
	};
	uint32_t c = 0u;
	for ( uint32_t i = 0u; i < sizeof(plan) / sizeof(plan[0]); i++ )
		if ( GemmaKeepSlice(st, plan[i].target) )
			slices[c++] = plan[i];
	return v->moe != 0u ? SparkDeviceStageAppendExpertsScratch(s, &st->experts_shape, &st->experts, slices, c) : c;
}
static SparkStatus GemmaDeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request) {
	GemmaDeviceState *state = (GemmaDeviceState *)raw;
	const GemmaDeviceVariant *v = state->v;
	(void)request;
	const SparkDeviceStageConfigValue config[] = {
		{ "hidden", v->hidden }, { "layers", v->layers }, { "vocab", v->vocab }, { "vocab_rows",
			SparkCeilDivU32(v->vocab,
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

SDS_AFTER_RESERVE_ATTN2(GemmaDeviceAfterReserve, GemmaDeviceState, sliding, sliding_rope, full, full_rope)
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
		status = SparkDeviceStageRefuse(s, SPARK_STATUS_SCHEMA_ERROR,
			"a layer's MLP is wider than the pack's ffn_rows");
	if ( v->layer_scalar != 0u ) SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "layer_scalar",
		"f32", sizeof(float), &layer->layer_scalar));
	SPARK_TRY(status, SparkDeviceAttentionBind(s, weights, index, &attention, &layer->attention));
	SPARK_TRY(status, SparkDeviceFfnBind(s, weights, index, layer->ffn, &layer->ffn_weights));
	if ( v->moe != 0u && index >= v->first_moe_layer )
		SPARK_TRY(status,
			(v->sigmoid_router != 0u ? SparkDeviceSigmoidExpertsBind : SparkDeviceExpertsBind)(s, weights,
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

static SparkStatus GemmaEmbedPrep(GemmaDeviceState *st, SparkDeviceFrame *f, SparkStatus status)
{
	SparkDeviceStage *s = &st->base.stage;
	const GemmaDeviceVariant *v = st->v;
	if ( status == SPARK_STATUS_OK && v->embed_norm != 0u ) {
		const SparkNormParams np = SparkDeviceStageNormParamsEx(f->t.rows, v->hidden, v->norm_epsilon, 0u, 0u, 1u);
		status = SparkOpsRmsNormResidual(s->ops, f->queue, f->t.hidden, 0, f->t.hidden, f->t.hidden, &np);
	} else if ( status == SPARK_STATUS_OK && v->embed_scale != 0.0f ) {
		status = SparkOpsScaleRows(s->ops, f->queue, f->t.hidden, (uint64_t)f->t.rows * v->hidden, v->embed_scale);
	}
	if ( v->pre_norm != 0u )
		SPARK_TRY(status, SparkDeviceStageRmsNorm(s, f, st->layers[0].input_norm, st->normed));
	return status;
}

static SparkStatus GemmaLayerFinish(
	GemmaDeviceState *st, SparkDeviceFrame *f, const GemmaDeviceLayer *l, bool moe, SparkStatus status)
{
	SparkDeviceStage *s = &st->base.stage;
	const GemmaDeviceVariant *v = st->v;
	if ( v->pre_norm != 0u ) {
		const SparkTensor ffn = moe ? st->expert_out : st->partial;
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, f->queue, ffn, f->t.rows));
		SPARK_TRY(status, l->index + 1u < v->layers
			? SparkDeviceStageAddRmsNorm(s, f, ffn, st->layers[l->index + 1u].input_norm, st->normed)
			: SparkDeviceStageAddRows(s, f, ffn));
	} else {
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, f->queue, st->partial, f->t.rows));
		if ( moe )
			SPARK_TRY(status, SparkDeviceStageAllReduce(s, f->queue, st->expert_out, f->t.rows));
		SPARK_TRY(status, SparkDeviceBranchNorm(s, f->queue, &f->t, st->partial,
			moe ? &st->expert_out : 0, moe ? &l->post_ff_norm_1 : 0, moe ? &l->post_ff_norm_2 : 0,
			l->post_ff_norm, (moe || v->layer_scalar != 0u) ? &l->layer_scalar : 0));
	}
	SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, f, l->index));
	return status;
}

static SparkStatus GemmaLayerStep(GemmaDeviceState *st, SparkDeviceFrame *f, uint32_t idx)
{
	SparkDeviceStage *s = &st->base.stage;
	const GemmaDeviceVariant *v = st->v;
	const GemmaDeviceLayer *l = &st->layers[idx];
	const bool pre = v->pre_norm != 0u, moe = v->moe != 0u && idx >= v->first_moe_layer;
	const SparkDeviceAttentionShape attn = GemmaDeviceAttentionOf(st, idx);
	SparkStatus status = pre ? SPARK_STATUS_OK : SparkDeviceStageRmsNorm(s, f, l->input_norm, st->normed);
	SPARK_TRY(status, SparkDeviceAttention(s, f->queue, &attn,
		GemmaDeviceFull(v, idx) ? &st->full_rope : &st->sliding_rope,
		&f->t, &l->attention, idx, &st->attention, st->normed, st->partial));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, f->queue, st->partial, f->t.rows));
	if ( pre ) {
		SPARK_TRY(status, SparkDeviceStageAddRmsNorm(s, f, st->partial, l->pre_ff_norm, st->normed));
	} else {
		SPARK_TRY(status, SparkDeviceBranchNorm(s, f->queue, &f->t, st->partial, 0, 0, 0, l->post_attn_norm, 0));
		SPARK_TRY(status, SparkDeviceStageRmsNorm(s, f, l->pre_ff_norm, st->normed));
	}
	SPARK_TRY(status, SparkDeviceGatedFfn(s, f->queue, l->ffn, GemmaDeviceActivationOf(v, l),
		isfinite(l->limit) ? l->limit : 0.0f, &f->t, &l->ffn_weights, &st->ffn_scratch, st->normed, st->partial));
	if ( moe && status == SPARK_STATUS_OK && (!pre || v->sigmoid_router != 0u) ) {
		const SparkDeviceExpertsShape e = GemmaDeviceExpertsOf(st, l);
		status = pre
			? SparkDeviceSigmoidExperts(s, f->queue, &e, &f->t, idx, &l->experts, &st->experts,
				st->normed, st->partial, st->expert_out)
			: SparkDeviceExperts(s, f->queue, &e, &f->t, idx, &l->experts, &st->experts, st->expert_out);
	}
	return GemmaLayerFinish(st, f, l, moe, status);
}

static SparkStatus GemmaDeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	GemmaDeviceState *st = (GemmaDeviceState *)model;
	SparkDeviceFrame frame;
	SparkStatus status = GemmaEmbedPrep(st, &frame, SparkDeviceStageBeginFrame(&st->base.stage, step, queue, &frame));
	for ( uint32_t i = 0u; i < st->v->layers && status == SPARK_STATUS_OK; i++ )
		status = GemmaLayerStep(st, &frame, i);
	return status;
}

SDS_KEEP_ATTN_FNS(GemmaDeviceKeepRows, GemmaDeviceKeepShape, GemmaDeviceState, s->v->layers, GemmaDeviceFull(s->v, i),
	full, sliding)
SDS_SPEC_AND_BIND(gemma_device_spec, GemmaDeviceBindDevice, GemmaDeviceState, 1u, GemmaDevicePreInit,
	GemmaDeviceShapes, GemmaDeviceConfigure, 0, GemmaDeviceScratchSlices, GemmaDeviceAfterReserve,
		GemmaDeviceBindWeights)
#define GEMMA4_DENSE_CUSTOM(tag_s, tp, proj, H, L, per, h, skvh, sdim, fkvh, fdim, kiv, win, emb) \
	.tag = (tag_s), .tp_degree = (tp), .projection = (proj), .hidden = (H), .layers = (L), .vocab = 262144u, \
	.period = (per), .phase = 5u, .sliding_heads = (h), .full_heads = (h), .sliding_kv_heads = (skvh), \
	.sliding_dim = (sdim), .full_kv_heads = (fkvh), .full_dim = (fdim), .key_is_value = (kiv), .window = (win), \
	.sliding_theta = 10000.0f, .full_theta = 1000000.0f, .full_rope_dim = (fdim), .full_rope_pairs = 64u, \
	.full_rope_scale = 1.0f, .embed_scale = (emb), .logit_softcap = 30.0f, .norm_epsilon = 1e-6f, \
	.post_epsilon = 1e-6f, .value_norm = 1u, .attention_scale = 1.0f, .gelu_mlp = 1u, .tied_head = 1u, \
		.layer_scalar = 1u
#define GEMMA4_BASE(tag_s, tp, proj, pfx, h, emb) \
	GEMMA4_DENSE_CUSTOM(tag_s, tp, proj, pfx##_HIDDEN, pfx##_LAYERS, pfx##_PERIOD, h, \
		pfx##_SLIDING_KV_HEADS, pfx##_SLIDING_DIM, pfx##_FULL_KV_HEADS, pfx##_FULL_DIM, 1u, 1024u, emb)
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
#define GEMMA4_12B_VARIANT(tp) { GEMMA4_DENSE_CUSTOM("sparkpipe_gemma4_12b_device", tp, \
	SPARK_PROJECTION_ROW_TILES, 3840u, 48u, \
	6u, 16u, 8u, 256u, 1u, 512u, 1u, 1024u, 61.96773353931867f) }
#define GEMMA4_E4B_VARIANT(tp) { GEMMA4_DENSE_CUSTOM("sparkpipe_gemma4_e4b_device", tp, \
	SPARK_PROJECTION_ROW_TILES, 2560u, 42u, \
	6u, 8u, 2u, 256u, 2u, 512u, 0u, 512u, 50.59644256269407f) }
#define GEMMA_PLAIN_PRE(tag_s, tp, H, L, voc, per, ph, h, kvh, th) \
	.tag = (tag_s), .tp_degree = (tp), .projection = SPARK_PROJECTION_ROW_TILES, .hidden = (H), .layers = (L), \
	.vocab = (voc), .period = (per), .phase = (ph), .sliding_heads = (h), .full_heads = (h), \
	.sliding_kv_heads = (kvh), .sliding_dim = 128u, .full_kv_heads = (kvh), .full_dim = 128u, \
	.full_rope_dim = 128u, .sliding_theta = (th), .full_theta = (th), .full_rope_scale = 1.0f, \
	.norm_epsilon = 1e-6f, .post_epsilon = 1e-6f, .attention_scale = 0.08838834764831845f, .pre_norm = 1u
#define DSV2_PROVER_7B_VARIANT(tp) { \
	GEMMA_PLAIN_PRE("sparkpipe_dsv2_prover_7b_device", tp, 4096u, 30u, 102400u, 1u, 0u, 32u, 32u, 10000.0f), \
	.qk_plain = 1u }
#define JOYAI_VL_VARIANT(tp) { \
	GEMMA_PLAIN_PRE("sparkpipe_joyai_vl_device", tp, 4096u, 36u, 151936u, 1u, 0u, 32u, 8u, 5000000.0f) }
#define AION_23B_VARIANT(tp) { \
	GEMMA_PLAIN_PRE("sparkpipe_aion_23b_device", tp, 2048u, 28u, 200029u, 4u, 3u, 24u, 8u, 32000.0f), \
	.window = 2048u, .yarn_factor = 16.0f, .yarn_original = 2048.0f, .yarn_beta_fast = 32.0f, \
	.yarn_beta_slow = 1.0f, .tied_head = 1u, .layer_window = AionLayerWindow }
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
	SDS_DEFINE_TP4_VAR(fn_name, Gemma, id, tag_s, name_s, gemma_device_spec, GemmaDeviceVariant, V, \
		GemmaDeviceStep, GemmaDeviceKeepRows, GemmaDeviceBindDevice)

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
SDS_DEFINE_TP1_ALIAS(SparkGemma4_26bDeviceStageModel, SparkGemma4_26bDeviceStageModelAt)
SDS_DEFINE_TP1_ALIAS(SparkGemma4_31bDeviceStageModel, SparkGemma4_31bDeviceStageModelAt)
SDS_DEFINE_TP1_ALIAS(SparkMuseGlimmerDeviceStageModel, SparkMuseGlimmerDeviceStageModelAt)
