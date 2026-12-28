#include <math.h>

#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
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
	uint32_t index_heads, index_dim, index_ratio, index_topk;
	float (*routed_limit)(uint32_t layer), (*shared_limit)(uint32_t layer);
} LingDeviceVariant;

typedef struct LingDeviceIndexer {
	SparkDeviceWeight query, key, gate, head;
	SparkTensor norm, bias, ape;
} LingDeviceIndexer;

typedef struct LingDeviceIndexScratch {
	SparkTensor query, key, gate, head, scores, pools, selected, partial;
} LingDeviceIndexScratch;

typedef struct LingDeviceLayer {
	SparkTensor input_norm, post_norm;
	SparkDeviceChannelDeltaWeights delta;
	SparkDeviceLatentAttentionWeights attention;
	LingDeviceIndexer indexer;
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
	SparkIndexerShape index_shape, index_store_shape;
	SparkHeadRopeParams index_query_rope, index_key_rope;
	SparkDeviceAttentionShape gqa_shape;
	SparkDeviceAttentionRope gqa_rope;
	SparkDeviceExpertsShape experts_shape;
	LingDeviceLayer layers[LING_DEVICE_MAX_LAYERS];
	uint32_t ffn, score_stride;
	SparkTensor normed, partial, partial_f32, shared_out;
	SparkDeviceChannelDeltaScratch delta;
	SparkDeviceLatentAttentionScratch attention;
	LingDeviceIndexScratch index;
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

static void LingDeviceIndexShape(LingDeviceState *state) {
	const LingDeviceVariant *v = state->v;
	state->index_shape = (SparkIndexerShape){
		.heads = v->index_heads, .head_dimension = v->index_dim, .key_norm = SPARK_INDEXER_NORM_LAYER,
		.key_norm_epsilon = v->norm_epsilon, .score_scale = 1.0f,
		.topk = v->index_ratio != 0u ? v->index_topk / v->index_ratio : 0u, .key_ratio = v->index_ratio,
		.query_stride = v->index_heads * v->index_dim, .weight_stride = v->index_heads, .weight_scale = 1.0f,
		.key_stride = v->index_dim, .gate_stride = v->index_dim
	};
	state->index_store_shape = state->index_shape;
	state->index_store_shape.key_norm = SPARK_INDEXER_NORM_NONE;
	if ( v->index_heads != 0u ) {
		state->base.shape.index_layers = LingDeviceAttnLayers(v);
		state->base.shape.index_page_bytes = (uint64_t)SPARK_DEVICE_RUNNER_PAGE_SLOTS *
			SparkIndexerSlotPitch(&state->index_shape, 1u) * sizeof(uint16_t);
	}
}

static void LingDeviceAttnShapes(LingDeviceState *state, uint32_t gqa) {
	const LingDeviceVariant *v = state->v;
	state->attention_shape = (SparkDeviceLatentAttentionShape){
		.heads = v->mla_heads, .nope = v->nope, .rope = v->rope, .latent = v->latent, .value_dimension = v->value_dim,
		.rope_theta = v->rope_theta, .rope_rounding = SPARK_ROPE_ROUNDING_TERMS, .epsilon = v->norm_epsilon,
		.scale = LingDeviceQkDim(v) != 0u ? 1.0f / sqrtf((float)LingDeviceQkDim(v)) : 0.0f, .head_gate = 1u,
		.query_lora = v->q_lora
	};
	state->gqa_shape = (SparkDeviceAttentionShape){
		.heads = v->gqa_heads, .kv_heads = v->gqa_kv_heads, .head_dimension = v->gqa_head_dim,
		.epsilon = v->norm_epsilon, .scale = gqa ? 1.0f / sqrtf((float)v->gqa_head_dim) : 0.0f, .qk_plain = 1u,
		.output_gate = SPARK_ATTENTION_GATE_SIGMOID_BF16, .gate_projection = 1u, .tensor_prefix = "gqa",
		.output_f32 = v->tp_partials_f32
	};
}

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
	LingDeviceIndexShape(state);
	state->delta_shape = (SparkDeviceChannelDeltaShape){
		.heads = LingDeviceKdaRankHeads(v), .dimension = v->kda_dim, .conv_taps = v->conv, .low_rank = v->kda_rank,
		.epsilon = v->norm_epsilon, .l2_epsilon = 1e-6f, .minimum_log_decay = v->kda_lower_bound,
		.beta_mode = v->kda_doubled_beta != 0u ? SPARK_DELTA_BETA_DOUBLED : SPARK_DELTA_BETA_SIGMOID,
		.conv_swish_once = v->kda_conv_rounded_sum != 0u ? 0u : 1u, .norm_round_once = v->kda_norm_round_once,
		.output_f32 = v->tp_partials_f32
	};
	LingDeviceAttnShapes(state, gqa);
	state->experts_shape = (SparkDeviceExpertsShape){
		.experts = v->experts, .top_k = v->top_k, .intermediate = v->moe_inter,
		.activation = v->ffn_silu_rounded != 0u ? SPARK_GATED_SILU_ROUNDED_CLAMP : SPARK_GATED_SILU_CLAMP,
		.epsilon = v->norm_epsilon, .routed_scale = v->route_scale, .groups = v->groups, .topk_groups = v->topk_groups,
		.router = "router", .tensor_parallel = v->local_experts == v->experts ? 1u : 0u,
		.weight_after_down = v->expert_weight_after_down, .output_f32 = v->tp_partials_f32
	};
}

static uint32_t LingDeviceIndexScratchSlices(LingDeviceState *state, SparkDeviceStageSlice *slices, uint32_t count) {
	const LingDeviceVariant *v = state->v;
	if ( v->index_heads == 0u ) return count;
	const uint64_t rows = state->base.stage.max_rows;
	const uint32_t expanded = SparkIndexerExpandWidth(&state->index_shape);
	state->score_stride = SparkIndexerScoreStride(state->base.stage.max_positions / v->index_ratio);
	const SparkDeviceStageSlice idx[] = {
		{ rows * v->index_heads * v->index_dim * 2u, &state->index.query },
		{ rows * v->index_dim * 2u, &state->index.key }, { rows * v->index_dim * 2u, &state->index.gate },
		{ rows * v->index_heads * 2u, &state->index.head },
		{ SparkIndexerScoreBytes(state->base.stage.max_rows, state->score_stride), &state->index.scores },
		{ SparkIndexerSelectedBytes(state->base.stage.max_rows, state->index_shape.topk), &state->index.pools },
		{ SparkIndexerSelectedBytes(state->base.stage.max_rows, expanded), &state->index.selected },
		{ SparkIndexerAttentionScratchBytes(state->base.stage.max_rows, LingDeviceMlaRankHeads(v), v->latent, expanded),
			&state->index.partial }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, idx);
}

static uint32_t LingDeviceAttnScratchSlices(LingDeviceState *state, SparkDeviceStageSlice *slices, uint32_t count) {
	const LingDeviceVariant *v = state->v;
	const uint64_t rows = state->base.stage.max_rows, heads = LingDeviceMlaRankHeads(v);
	const uint64_t slot = (uint64_t)v->latent + v->rope;
	if ( LingDeviceIsGqa(v) ) {
		const uint64_t fused = SparkDeviceAttentionFusedWidth(&state->gqa_shape),
			query = SparkDeviceAttentionQueryWidth(&state->gqa_shape),
			kv = SparkDeviceAttentionKvWidth(&state->gqa_shape);
		const SparkDeviceStageSlice grouped[] = {
			{ rows * fused * 2u, &state->gqa.qkv }, { rows * query * 2u, &state->gqa.query },
			{ rows * kv * 2u, &state->gqa.key }, { rows * kv * 2u, &state->gqa.value },
			{ SparkOpsAttentionScratchBytes(state->base.stage.max_rows, v->gqa_heads, v->gqa_head_dim,
				state->base.stage.max_positions), &state->gqa.records },
			{ rows * query * 2u, &state->gqa.gate }, { rows * query * 2u, &state->gqa.gated },
			{ rows * fused * 2u, &state->gqa.qkv_local }, { rows * fused * 2u, &state->gqa.qkv_gathered }
		};
		return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, grouped);
	}
	const SparkDeviceStageSlice latent[] = {
		{ rows * v->q_lora * 2u, &state->attention.query_lora },
		{ rows * heads * LingDeviceQkDim(v) * 2u, &state->attention.query }, { rows * slot * 2u, &state->attention.kv },
		{ rows * heads * 2u, &state->attention.gate }, { rows * heads * slot * 2u, &state->attention.packed },
		{ SparkOpsAttentionScratchBytes(state->base.stage.max_rows, LingDeviceMlaRankHeads(v), v->latent,
			state->base.stage.max_positions), &state->attention.records },
		{ rows * heads * v->latent * 2u, &state->attention.latent }, { rows * heads * v->value_dim * 2u,
			&state->attention.value }
	};
	return LingDeviceIndexScratchSlices(state, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, latent));
}

static uint32_t LingDeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices) {
	LingDeviceState *state = (LingDeviceState *)raw;
	const LingDeviceVariant *v = state->v;
	const uint64_t rows = state->base.stage.max_rows, hidden = v->hidden, heads = LingDeviceMlaRankHeads(v);
	const uint64_t ffn = SparkDeviceStageMax(state->ffn, v->shared_rows), pb = LingDevicePartialBytes(v);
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
	count = LingDeviceAttnScratchSlices(state, slices, count);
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
	const LingDeviceVariant *v = state->v;
	(void)request;
	if ( LingDeviceIsGqa(v) ) { SparkDeviceAttentionRopePrepare(&state->gqa_shape, &state->gqa_rope);
		return SPARK_STATUS_OK;
	}
	SparkDeviceLatentAttentionRopePrepare(&state->attention_shape, LingDeviceMlaRankHeads(v), &state->rope);
	if ( v->index_heads != 0u ) {
		SparkHeadRopeParams *q = &state->index_query_rope, *k = &state->index_key_rope;
		*q = state->rope.key;
		q->heads = v->index_heads;
		q->head_dimension = q->rope_dimension = v->rope;
		q->input_offset = 0u;
		q->input_stride = q->output_stride = v->index_heads * v->index_dim;
		q->input_head_stride = q->output_head_stride = v->index_dim;
		*k = *q;
		k->heads = 1u;
		k->input_stride = k->output_stride = v->index_dim;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus LingDeviceBindIndexer(LingDeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index, LingDeviceIndexer *idx) {
	SparkDeviceStage *s = &state->base.stage;
	const LingDeviceVariant *v = state->v;
	const uint64_t iw = (uint64_t)v->index_heads * v->index_dim;
	SparkStatus st = SparkDeviceStageLayerWeight(s, weights, index, "index_q", iw, v->q_lora, &idx->query);
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, weights, index, "index_k", v->index_dim, v->hidden, &idx->key));
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, weights, index, "index_k_gate", v->index_dim, v->hidden, &idx->gate));
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, weights, index, "index_weights", v->index_heads, v->hidden,
		&idx->head));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, weights, index, "index_k_norm", "f32", (uint64_t)v->index_dim * 4u,
		&idx->norm));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, weights, index, "index_k_bias", "f32", (uint64_t)v->index_dim * 4u,
		&idx->bias));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, weights, index, "index_k_ape", "f32",
		(uint64_t)v->index_ratio * v->index_dim * 4u, &idx->ape));
	SPARK_TRY(st, SparkDeviceStageNoteKvRead(s, 0u, (uint64_t)SparkIndexerSlotPitch(&state->index_shape, 1u) * 2u));
	return st;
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
		if ( status == SPARK_STATUS_OK && v->index_heads != 0u )
			status = LingDeviceBindIndexer(state, weights, index, &layer->indexer);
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

static bool LingDeviceRowSparse(const LingDeviceState *state, uint32_t position) {
	return SparkIndexerVisibleKeys(&state->index_shape, position) > state->index_shape.topk;
}

static SparkStatus LingDeviceIndexSelect(LingDeviceState *state, const SparkDeviceFrame *frame,
	const LingDeviceLayer *layer, const SparkIndexerCache *cache) {
	SparkDeviceStage *s = &state->base.stage;
	const LingDeviceVariant *v = state->v;
	SparkDeviceQueue *q = frame->queue;
	const LingDeviceIndexer *idx = &layer->indexer;
	const uint32_t rows = frame->t.rows, iw = v->index_heads * v->index_dim;
	SparkHeadRopeParams iq = state->index_query_rope;
	iq.rows = rows;
	SparkStatus st = SparkDeviceLinearWeight(s, q, state->attention.query_lora, v->q_lora, &idx->query,
		state->index.query, iw, rows, v->q_lora, iw);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, q, state->normed, v->hidden, &idx->head, state->index.head,
		v->index_heads, rows, v->hidden, v->index_heads));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, q, state->index.query, state->index.query, frame->t.positions,
		state->index.query, &iq));
	const SparkIndexerPooledNorm pnorm = { &idx->norm, &idx->bias, &state->index_key_rope };
	SPARK_TRY(st, SparkIndexerScorePooledNorm(s->ops, q, cache, state->index.query, state->index.head, idx->ape,
		&pnorm, frame->t.sequence_of_row, frame->t.positions, state->index.scores, &state->index_shape, rows,
		state->score_stride));
	SPARK_TRY(st, SparkIndexerTopk(s->ops, q, state->index.scores, state->index.pools, rows, state->score_stride,
		state->index_shape.topk));
	SPARK_TRY(st, SparkIndexerExpandPools(s->ops, q, state->index.pools, frame->t.positions, state->index.selected,
		&state->index_shape, rows, SparkIndexerExpandWidth(&state->index_shape)));
	return st;
}

static SparkStatus LingDeviceAttendSparse(LingDeviceState *state, const SparkDeviceFrame *frame,
	const LingDeviceLayer *layer) {
	SparkDeviceStage *s = &state->base.stage;
	const SparkDeviceLatentSelection sel = { .sparse = 1u, .selected = state->index.selected,
		.topk = SparkIndexerExpandWidth(&state->index_shape), .key_ratio = 1u };
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t first = 0u, row = 1u; st == SPARK_STATUS_OK && row <= frame->t.rows; row++ ) {
		const bool sp = LingDeviceRowSparse(state, frame->t.host_positions[first]);
		if ( row < frame->t.rows && LingDeviceRowSparse(state, frame->t.host_positions[row]) == sp ) continue;
		st = sp ? SparkDeviceLatentAttentionAttendSelected(s, frame->queue, &state->attention_shape, &frame->t,
			&layer->attention, layer->kv_index, &state->attention, &sel, state->index.partial, first, row - first) :
			SparkDeviceLatentAttentionAttend(s, frame->queue, &state->attention_shape, &frame->t, &layer->attention,
				layer->kv_index, &state->attention, first, row - first);
		first = row;
	}
	return st;
}

static SparkStatus LingDeviceMlaIndexed(LingDeviceState *state, const SparkDeviceFrame *frame,
	const LingDeviceLayer *layer, uint32_t sparse_rows) {
	SparkDeviceStage *s = &state->base.stage;
	const LingDeviceVariant *v = state->v;
	SparkDeviceQueue *q = frame->queue;
	const LingDeviceIndexer *idx = &layer->indexer;
	const uint32_t rows = frame->t.rows;
	SparkIndexerCache cache = SparkDeviceStageIndexCache(s, layer->kv_index);
	cache.slot_pitch = SparkIndexerSlotPitch(&state->index_shape, 1u);
	SparkStatus st = SparkDeviceLatentAttentionProject(s, q, &state->attention_shape, &state->rope, &frame->t,
		&layer->attention, layer->kv_index, &state->attention, state->normed);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, q, state->normed, v->hidden, &idx->key, state->index.key, v->index_dim,
		rows, v->hidden, v->index_dim));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, q, state->normed, v->hidden, &idx->gate, state->index.gate, v->index_dim,
		rows, v->hidden, v->index_dim));
	SPARK_TRY(st, SparkIndexerStoreGatedKeys(s->ops, q, &cache, state->index.key, state->index.gate, 0, 0, 0,
		frame->t.sequence_of_row, frame->t.positions, frame->t.tree != 0u ? frame->t.slots : frame->t.positions,
		&state->index_store_shape, rows));
	if ( sparse_rows != 0u ) SPARK_TRY(st, LingDeviceIndexSelect(state, frame, layer, &cache));
	SPARK_TRY(st, sparse_rows == 0u ? SparkDeviceLatentAttentionAttend(s, q, &state->attention_shape, &frame->t,
		&layer->attention, layer->kv_index, &state->attention, 0u, rows) : LingDeviceAttendSparse(state, frame, layer));
	SPARK_TRY(st, SparkDeviceLatentAttentionOutput(s, q, &state->attention_shape, &frame->t, &layer->attention,
		&state->attention, state->partial));
	return st;
}

static SparkStatus LingDeviceAttn(LingDeviceState *state, const SparkDeviceFrame *frame, const LingDeviceLayer *layer,
	uint32_t sparse_rows) {
	SparkDeviceStage *s = &state->base.stage;
	if ( !LingDeviceIsAttn(state->v, layer->index) )
		return SparkDeviceChannelDelta(s, frame->queue, &state->delta_shape, &frame->t, &layer->delta,
			layer->recurrent_index, &state->delta, state->normed, LingDevicePartial(state));
	if ( LingDeviceIsGqa(state->v) )
		return SparkDeviceAttention(s, frame->queue, &state->gqa_shape, &state->gqa_rope, &frame->t, &layer->gqa,
			layer->kv_index, &state->gqa, state->normed, LingDevicePartial(state));
	if ( state->v->index_heads != 0u ) return LingDeviceMlaIndexed(state, frame, layer, sparse_rows);
	return SparkDeviceLatentAttention(s, frame->queue, &state->attention_shape, &state->rope, &frame->t,
		&layer->attention, layer->kv_index, &state->attention, state->normed, state->partial);
}

static SparkStatus LingDeviceExperts(LingDeviceState *state, const SparkDeviceFrame *frame,
	const LingDeviceLayer *layer, uint32_t index) {
	SparkDeviceStage *s = &state->base.stage;
	const LingDeviceVariant *v = state->v;
	const float routed = v->routed_limit(index), shared = v->shared_limit(index);
	const uint32_t activation = v->ffn_silu_rounded != 0u ? SPARK_GATED_SILU_ROUNDED_CLAMP : SPARK_GATED_SILU_CLAMP;
	SparkDeviceExpertsShape shape = state->experts_shape;
	shape.limit = routed > 0.0f ? routed : INFINITY;
	const float sh_lim = shared > 0.0f ? shared : INFINITY;
	SparkStatus status = SPARK_LG(v->tp_partials_f32 != 0u, s, frame->queue, v->shared_rows, activation, sh_lim, 0.0f,
		&frame->t, &layer->shared, &state->ffn_scratch, state->normed, state->shared_out);
	SPARK_TRY(status, SparkDeviceSigmoidExperts(s, frame->queue, &shape, &frame->t, index, &layer->experts,
		&state->experts, state->normed, state->shared_out, LingDevicePartial(state)));
	return status;
}

static SparkStatus LingDeviceCountSparse(LingDeviceState *state, const SparkDeviceFrame *frame, uint32_t *sparse_rows) {
	if ( state->v->index_heads == 0u ) return SPARK_STATUS_OK;
	for ( uint32_t r = 0u; r < frame->t.rows; r++ )
		if ( LingDeviceRowSparse(state, frame->t.host_positions[r]) ) (*sparse_rows)++;
	if ( *sparse_rows != 0u && frame->t.tree != 0u )
		return SparkDeviceStageRefuse(&state->base.stage, SPARK_STATUS_UNSUPPORTED,
			"a tree frame attends densely: every row must see at most the indexer's top-k keys");
	return SPARK_STATUS_OK;
}

static SparkStatus LingDeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue) {
	LingDeviceState *state = (LingDeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	const LingDeviceVariant *v = state->v;
	SparkDeviceFrame frame;
	uint32_t sparse_rows = 0u;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	SPARK_TRY(status, LingDeviceCountSparse(state, &frame, &sparse_rows));
	for ( uint32_t index = 0u; index < v->layers && status == SPARK_STATUS_OK; index++ ) {
		const LingDeviceLayer *layer = &state->layers[index];
		status = index == 0u ? SparkDeviceStageRmsNorm(s, &frame, layer->input_norm, state->normed) :
			SparkDeviceStageAddRmsNorm(s, &frame, state->partial, layer->input_norm, state->normed);
		SPARK_TRY(status, LingDeviceAttn(state, &frame, layer, sparse_rows));
		SPARK_TRY(status, LingDeviceAllReduce(state, &frame));
		SPARK_TRY(status, SparkDeviceStageAddRmsNorm(s, &frame, state->partial, layer->post_norm, state->normed));
		const uint32_t d_act = v->ffn_silu_rounded != 0u ? SPARK_GATED_SILU_ROUNDED : SPARK_GATED_SILU;
		SPARK_TRY(status, index < v->dense_layers ? SparkDeviceGatedFfn(s, frame.queue, state->ffn, d_act, 0.0f,
			&frame.t, &layer->ffn, &state->ffn_scratch, state->normed, state->partial) :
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
	if ( status == SPARK_STATUS_OK && state->v->index_heads != 0u )
		return SparkDeviceStageKeepIndexKv(s, q, step, kept, LingDeviceAttnLayers(state->v),
			SparkIndexerSlotPitch(&state->index_shape, 1u));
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
	  	0u, 0u, 0u, 0u, 0u, Ling3RoutedLimit, Ling3SharedLimit }
#define LING31_VARIANT(tag_s, name_s, tp) \
	{ (tag_s), (name_s), (tp), SPARK_PROJECTION_GEMV, 4096u, 72u, 157184u, 8u, 7u, 4u, \
	  64u, 128u, 0u, 4u, -5.0f, LING_ATTENTION_MLA, 64u, 128u, 64u, 128u, 512u, 1536u, 6000000.0f, 0u, 0u, 0u, \
	  512u, 512u / (tp), 8u, 8u, 4u, 1280u, (1280u / (tp) + 63u) / 64u * 64u, 2.5f, LG_EPSILON, 1u, 0u, 0u, 1u, 1u, \
	  	1u, 0u, 0u, 0u, 0u, 0u, Ling31RoutedLimit, Ling31SharedLimit }
#define LING33_VARIANT(tag_s, name_s, tp) \
	{ (tag_s), (name_s), (tp), SPARK_PROJECTION_GEMV, 4096u, 72u, 157184u, 8u, 7u, 4u, \
	  64u, 128u, 0u, 4u, -5.0f, LING_ATTENTION_MLA, 64u, 128u, 64u, 128u, 512u, 1536u, 20000000.0f, 0u, 0u, 0u, \
	  512u, 512u / (tp), 8u, 8u, 4u, 1280u, (1280u / (tp) + 63u) / 64u * 64u, 2.5f, LG_EPSILON, 1u, 0u, 0u, 1u, 1u, \
	  	1u, 0u, 32u, 128u, 4u, 2048u, Ling31SharedLimit, Ling31SharedLimit }
#define SOLAR_VARIANT(tp) \
	{ "sparkpipe_solar_open2_device", "solar-open-2", (tp), SPARK_PROJECTION_GEMV, \
		SPARK_SOLAR_OPEN2_TP16_STAGE_HIDDEN, \
	  SPARK_SOLAR_OPEN2_TP16_STAGE_LAYERS, 196608u, SPARK_SOLAR_OPEN2_TP16_STAGE_PERIOD, 0u, 0u, 64u, 128u, 128u, 4u, \
	  	-5.0f, LING_ATTENTION_GQA, \
	  0u, 0u, 0u, 0u, 0u, 0u, 0.0f, SPARK_SOLAR_OPEN2_TP16_STAGE_HEADS, SPARK_SOLAR_OPEN2_TP16_STAGE_KV_HEADS, \
	  	SPARK_SOLAR_OPEN2_TP16_STAGE_HEAD_DIM, \
	  320u, 320u, 8u, 1u, 1u, 1280u / (tp), (1280u / (tp) + 63u) / 64u * 64u, 1.0f, 1e-5f, 1u, 1u, 1u, 1u, 1u, 1u, \
	  	1u, 0u, 0u, 0u, 0u, LingZeroLimit, LingZeroLimit }
#define LING_MODEL(fn_name, id, tag_s, name_s, V) \
	static const LingDeviceVariant ling_##id##_variants[4] = { V(tag_s, name_s, 1u), V(tag_s, name_s, 2u), V(tag_s, \
		name_s, 4u), V(tag_s, name_s, 8u) }; \
	SPARK_DEVICE_STAGE_DEFINE_TP4(fn_name, Ling, id, tag_s, name_s, &ling_device_spec, ling_##id##_variants, \
		SparkDeviceStageClose, LingDeviceStep, LingDeviceKeepRows, LingDeviceBindDevice)

LING_MODEL(SparkLing3FlashDeviceStageModelAt, flash, "sparkpipe_ling3_device", "ling-3.0-flash", LING3_VARIANT)
LING_MODEL(SparkLing3FinDeviceStageModelAt, fin, "sparkpipe_ling3_fin_device", "ling-3.0-flash-fin", LING3_VARIANT)
LING_MODEL(SparkLing31FlashDeviceStageModelAt, ling31, "sparkpipe_ling31_device", "ling-3.1-flash", LING31_VARIANT)
LING_MODEL(SparkLing32FlashDeviceStageModelAt, ling32, "sparkpipe_ling32_device", "ling-3.2-flash", LING31_VARIANT)
LING_MODEL(SparkLing33FlashDeviceStageModelAt, ling33, "sparkpipe_ling33_device", "ling-3.3-flash", LING33_VARIANT)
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
