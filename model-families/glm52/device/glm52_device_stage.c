#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_glm52_device_stage.h"
#include "sparkpipe/spark_glm52_family.h"
#include "sparkpipe/spark_glm52_model.h"
#include "sparkpipe/spark_glm52_stagepack.h"
#include "sparkpipe/spark_axk2_tp16_stage_model.h"

#define GF_ALIGNMENT 128u
#define GF_INDEX_ROWS 16u
#define GF_SCALE_BLOCK 128u
#define GF_MAX_LAYERS 78u

typedef struct Glm52DeviceVariant
{
	const char *tag;
	uint32_t tp_degree, hidden, layers, first_routed, vocab, heads, latent, rope, nope, value_dim, query_a, selected;
	uint32_t experts, top_k, expert_inter, dense_inter, query_gate, query_concat, norm_gate_rank, expert_groups,
		top_groups;
	uint32_t rope_original, index_heads, index_dim, index_rope_half;
	float rms_epsilon, rope_theta, qk_scale, routed_scale, rope_factor, rope_beta_fast, rope_beta_slow, index_epsilon,
		index_scale;
	bool (*has_indexer)(uint32_t layer);
} Glm52DeviceVariant;

typedef struct Glm52DeviceLayer
{
	SparkTensor input_norm, post_norm, router, router_bias, index_norm, index_norm_bias;
	SparkDeviceLowRankGateWeights input_gate, post_gate;
	SparkDeviceLatentAttentionWeights attention;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertMatrix gate, up, down;
	SparkDeviceWeight index_query, index_key, index_head;
} Glm52DeviceLayer;

typedef struct Glm52DeviceState
{
	SparkDeviceStageBase base;
	const Glm52DeviceVariant *v;
	SparkDeviceLatentAttentionShape attention_shape;
	SparkDeviceLatentAttentionRope rope;
	Glm52DeviceLayer layers[GF_MAX_LAYERS];
	SparkTensor head_norm, normed, partial, shared_out, router_logits, index_query, index_key, index_weight,
		index_scores, selected;
	SparkDeviceLowRankGateScratch gate;
	SparkDeviceLatentAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
	SparkIndexerShape indexer;
	SparkHeadRopeParams index_query_rope, index_key_rope;
	uint32_t index_ordinal[GF_MAX_LAYERS], index_layers, index_rows, score_stride;
} Glm52DeviceState;

typedef struct Glm52DeviceFrame { SparkDeviceFrame base;
	bool sparse;
	} Glm52DeviceFrame;
typedef struct Glm52DeviceSelect { Glm52DeviceState *state;
	Glm52DeviceFrame *frame;
	uint32_t layer;
	} Glm52DeviceSelect;

static bool Glm53FullHasIndexer(uint32_t layer) { return SparkGlm52StagePackLayerHasFullIndexer(layer) != 0u; }
static bool Axk2HasIndexer(uint32_t layer) { return layer < SPARK_AXK2_TP16_STAGE_LAYERS; }
static bool Glm52DeviceIsRouted(const Glm52DeviceVariant *v, uint32_t layer) { return layer >= v->first_routed; }
static uint32_t Glm52DeviceHeads(const Glm52DeviceVariant *v) { return v->heads / v->tp_degree; }
static uint32_t Glm52DeviceQueryHead(const Glm52DeviceVariant *v) { return v->nope + v->rope + v->query_gate; }
static uint32_t Glm52DeviceSlot(const Glm52DeviceVariant *v) { return v->latent + v->rope; }
static uint32_t Glm52DeviceQueryInput(const Glm52DeviceVariant *v) { return v->query_concat != 0u ? 2u *
	v->query_a : v->query_a; }
static uint32_t Glm52DeviceMoeRows(const Glm52DeviceVariant *v) { return v->expert_inter / v->tp_degree; }
static uint32_t Glm52DeviceDenseRows(const Glm52DeviceVariant *v) { return v->dense_inter / v->tp_degree; }
static uint32_t Glm52DeviceIndexQuery(const Glm52DeviceVariant *v) { return v->index_heads * v->index_dim; }
static void Glm52DevicePreInit(void *raw,
	const void *variant) { ((Glm52DeviceState *)raw)->v = (const Glm52DeviceVariant *)variant; }

static void Glm52DeviceShapes(void *raw)
{
	Glm52DeviceState *state = (Glm52DeviceState *)raw;
	const Glm52DeviceVariant *v = state->v;
	state->indexer = (SparkIndexerShape){ .heads = v->index_heads, .head_dimension = v->index_dim,
		.key_norm = SPARK_INDEXER_NORM_LAYER,
		.key_norm_epsilon = v->index_epsilon, .score_scale = v->index_scale / sqrtf((float)v->index_heads),
			.topk = v->selected,
		.key_ratio = 1u, .query_stride = Glm52DeviceIndexQuery(v), .weight_stride = v->index_heads, .weight_f32 = 1u,
			.key_stride = v->index_dim };
	state->index_layers = 0u;
	for ( uint32_t layer = 0u; layer < v->layers; layer++ )
		state->index_ordinal[layer] = v->has_indexer(layer) ? state->index_layers++ : SPARK_INDEXER_NONE;
	state->base.shape = (SparkDeviceStageShape){ .tag = v->tag, .hidden = v->hidden, .vocab = v->vocab,
		.layers = v->layers,
		.kv_layers = v->layers, .kv_heads = 1u, .kv_head_dimension = (Glm52DeviceSlot(v) + v->latent) / 2u,
			.pack_alignment = GF_ALIGNMENT,
		.epsilon = v->rms_epsilon, .projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u, .norm_round_first = 1u,
		.index_layers = state->index_layers, .index_page_bytes = SparkIndexerCacheBytes(&state->indexer, 1u,
			SPARK_DEVICE_RUNNER_PAGE_SLOTS) };
	state->attention_shape = (SparkDeviceLatentAttentionShape){ .heads = v->heads, .nope = v->nope, .rope = v->rope,
		.latent = v->latent,
		.value_dimension = v->value_dim, .rope_theta = v->rope_theta, .rope_rounding = SPARK_ROPE_ROUNDING_TERMS,
			.epsilon = v->rms_epsilon,
		.scale = v->qk_scale, .query_lora = v->query_a, .query_concat = v->query_concat, .query_gate = v->query_gate,
		.rope_factor = v->rope_factor > 1.0f ? v->rope_factor : 0.0f, .rope_beta_fast = v->rope_beta_fast,
			.rope_beta_slow = v->rope_beta_slow,
		.rope_original = v->rope_original };
}

static uint32_t Glm52DeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Glm52DeviceState *state = (Glm52DeviceState *)raw;
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, hidden = v->hidden, routes = rows * v->top_k, heads = Glm52DeviceHeads(v);
	const uint64_t slot = Glm52DeviceSlot(v), qhead = Glm52DeviceQueryHead(v), qin = Glm52DeviceQueryInput(v),
		iq = Glm52DeviceIndexQuery(v);
	const uint64_t moe = Glm52DeviceMoeRows(v), ffn = SparkDeviceStageMax(Glm52DeviceDenseRows(v), moe);
	const uint64_t records = SparkDeviceStageMax(SparkOpsAttentionScratchBytes(s->max_rows, Glm52DeviceHeads(v),
		v->latent, s->max_positions),
		SparkIndexerAttentionScratchBytes(s->max_rows, Glm52DeviceHeads(v), v->latent, v->selected));
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial }, { rows * hidden * 2u,
			&state->shared_out },
		{ rows * v->experts * sizeof(float), &state->router_logits }, { rows * SparkDeviceStageMax(v->norm_gate_rank,
			8u) * 2u, &state->gate.bottleneck },
		{ rows * hidden * 2u, &state->gate.gate }, { rows * qin * 2u, &state->attention.query_lora },
			{ rows * heads * qhead * 2u, &state->attention.query },
		{ rows * slot * 2u, &state->attention.kv }, { rows * heads * slot * 2u, &state->attention.packed }, { records,
			&state->attention.records },
		{ rows * heads * v->latent * 2u, &state->attention.latent }, { rows * heads * v->value_dim * 2u,
			&state->attention.value },
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up }, { rows * ffn * 2u, &state->ffn_scratch.act },
		{ rows * iq * 2u, &state->index_query }, { rows * v->index_dim * 2u, &state->index_key },
			{ rows * v->index_heads * sizeof(float), &state->index_weight },
		{ SparkIndexerScoreBytes(state->index_rows, state->score_stride), &state->index_scores },
			{ SparkIndexerSelectedBytes(s->max_rows, v->selected), &state->selected },
		{ SparkDeviceStageMax(2u * ffn, SparkDeviceStageMax((uint64_t)v->query_a,
			SparkDeviceStageMax(SparkDeviceStageMax(heads * qhead, iq),
			SparkDeviceStageMax(slot, hidden)))) * SparkDeviceStageMax(hidden, qin) * 2u, &s->dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, moe, hidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus Glm52DeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Glm52DeviceState *state = (Glm52DeviceState *)raw;
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue config[] = {
		{ "hidden", v->hidden }, { "layers", v->layers }, { "vocab", v->vocab }, { "vocab_rows", SparkCeilDivU32(v->vocab,
			v->tp_degree) }, { "experts", v->experts },
		{ "local_experts", v->experts }, { "top_k", v->top_k }, { "ffn_rows", Glm52DeviceDenseRows(v) }, { "shared_rows",
			Glm52DeviceMoeRows(v) }, { "moe_rows", Glm52DeviceMoeRows(v) }
	};
	if ( state->base.shape.index_page_bytes == 0u ) return SparkDeviceStageRefuse(s, SPARK_STATUS_UNSUPPORTED,
		"the indexer's key cache needs a page size");
	state->index_rows = s->max_rows < GF_INDEX_ROWS ? s->max_rows : GF_INDEX_ROWS;
	state->score_stride = SparkIndexerScoreStride(s->max_positions);
	return SparkDeviceStageExpectConfig(s, config, sizeof(config) / sizeof(config[0]));
}

static SparkStatus Glm52DeviceAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	Glm52DeviceState *state = (Glm52DeviceState *)raw;
	const Glm52DeviceVariant *v = state->v;
	SparkHeadRopeParams *query = &state->index_query_rope, *key = &state->index_key_rope;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&state->attention_shape, Glm52DeviceHeads(v), &state->rope);
	*query = state->rope.query;
	query->heads = v->index_heads;
	query->head_dimension = query->rope_dimension = v->rope;
	query->input_stride = query->output_stride = Glm52DeviceIndexQuery(v);
	query->input_offset = 0u;
	query->input_head_stride = query->output_head_stride = v->index_dim;
	query->interleaved = v->index_rope_half != 0u ? 0u : 1u;
	*key = *query;
	key->heads = 1u;
	key->input_stride = key->output_stride = v->index_dim;
	return SPARK_STATUS_OK;
}

static SparkStatus Glm52DeviceBindIndexer(Glm52DeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index)
{
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	Glm52DeviceLayer *l = &state->layers[index];
	SparkStatus status = SparkDeviceStageLayerWeight(s, weights, index, "index_q", Glm52DeviceIndexQuery(v),
		v->query_a, &l->index_query);
	SPARK_TRY(status, SparkDeviceStageLayerWeight(s, weights, index, "index_k", v->index_dim, v->hidden,
		&l->index_key));
	SPARK_TRY(status, SparkDeviceStageLayerWeight(s, weights, index, "index_head", v->index_heads, v->hidden,
		&l->index_head));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "index_norm", "f32",
		(uint64_t)v->index_dim * sizeof(float), &l->index_norm));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "index_norm_bias", "f32",
		(uint64_t)v->index_dim * sizeof(float), &l->index_norm_bias));
	SPARK_TRY(status, SparkDeviceStageNoteKvRead(s, 0u,
		state->base.shape.index_page_bytes / SPARK_DEVICE_RUNNER_PAGE_SLOTS));
	return status;
}

static SparkStatus Glm52DeviceBindLayer(Glm52DeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index)
{
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	Glm52DeviceLayer *l = &state->layers[index];
	const uint32_t moe = Glm52DeviceMoeRows(v);
	SparkStatus status = SparkDeviceStageLayerTensor(s, weights, index, "input_norm", "f32",
		(uint64_t)v->hidden * sizeof(float), &l->input_norm);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "post_norm", "f32",
		(uint64_t)v->hidden * sizeof(float), &l->post_norm));
	if ( v->norm_gate_rank != 0u ) SPARK_TRY(status, SparkDeviceLowRankGateBind(s, weights, index, "input_gate",
		v->norm_gate_rank, &l->input_gate));
	if ( v->norm_gate_rank != 0u && Glm52DeviceIsRouted(v, index) ) SPARK_TRY(status, SparkDeviceLowRankGateBind(s,
		weights, index, "post_gate", v->norm_gate_rank, &l->post_gate));
	SPARK_TRY(status, SparkDeviceLatentAttentionBind(s, weights, index, &state->attention_shape, &l->attention));
	if ( v->has_indexer(index) ) SPARK_TRY(status, Glm52DeviceBindIndexer(state, weights, index));
	if ( status == SPARK_STATUS_OK && !Glm52DeviceIsRouted(v, index) ) return SparkDeviceFfnBind(s, weights, index,
		Glm52DeviceDenseRows(v), &l->ffn);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "router", "bf16",
		(uint64_t)v->experts * v->hidden * 2u, &l->router));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "router_bias", "f32",
		(uint64_t)v->experts * sizeof(float), &l->router_bias));
	SPARK_TRY(status, SparkDeviceStageBindExpertFp8(s, weights, index, "moe_w1", v->experts, v->top_k, moe, v->hidden,
		GF_SCALE_BLOCK, &l->gate));
	SPARK_TRY(status, SparkDeviceStageBindExpertFp8(s, weights, index, "moe_w3", v->experts, v->top_k, moe, v->hidden,
		GF_SCALE_BLOCK, &l->up));
	SPARK_TRY(status, SparkDeviceStageBindExpertFp8(s, weights, index, "moe_w2", v->experts, v->top_k, v->hidden, moe,
		GF_SCALE_BLOCK, &l->down));
	SPARK_TRY(status, SparkDeviceFfnBindNamed(s, weights, index, "shared_gate_up", "shared_down", moe, &l->shared));
	return status;
}

static SparkStatus Glm52DeviceBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	Glm52DeviceState *state = (Glm52DeviceState *)raw;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < state->v->layers && status == SPARK_STATUS_OK; i++ ) status = Glm52DeviceBindLayer(
		state, weights, i);
	SPARK_TRY(status, SparkDeviceStageTensor(&state->base.stage, weights, "head_norm", "f32",
		(uint64_t)state->v->hidden * sizeof(float), &state->head_norm));
	return status;
}

static SparkStatus Glm52DeviceIndexSelect(Glm52DeviceState *state, Glm52DeviceFrame *frame, uint32_t layer,
	SparkTensor query_input, uint32_t query_input_stride)
{
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->base.queue;
	const SparkDeviceStepTensors *t = &frame->base.t;
	const Glm52DeviceLayer *w = &state->layers[layer];
	const SparkIndexerCache cache = SparkDeviceStageIndexCache(s, state->index_ordinal[layer]);
	const uint32_t rows = t->rows, iq = Glm52DeviceIndexQuery(v);
	SparkHeadRopeParams rope = state->index_query_rope;
	rope.rows = rows;
	SparkStatus status = SparkDeviceLinearWeight(s, q, query_input, query_input_stride, &w->index_query,
		state->index_query, iq, rows, v->query_a, iq);
	if ( status == SPARK_STATUS_OK && w->index_head.scale.bytes != 0u )
		status = SparkDeviceStageRefuse(s, SPARK_STATUS_INVALID_ARGUMENT,
			"the index head projection must be BF16 to give FP32 head weights");
	SPARK_TRY(status, SparkDeviceStageLinearF32(s, q, state->normed, w->index_head.values, state->index_weight, rows,
		v->hidden, v->index_heads));
	SPARK_TRY(status, SparkOpsHeadRmsNormRope(s->ops, q, state->index_query, state->index_query, t->positions,
		state->index_query, &rope));
	for ( uint32_t first = 0u; status == SPARK_STATUS_OK && first < rows; first += state->index_rows )
	{
		const uint32_t count = rows - first < state->index_rows ? rows - first : state->index_rows;
		status = SparkIndexerSelect(s->ops, q, &cache,
			SparkTensorSlice(state->index_query, (uint64_t)first * iq * 2u, (uint64_t)count * iq * 2u),
			SparkTensorSlice(state->index_weight, (uint64_t)first * v->index_heads * sizeof(float),
				(uint64_t)count * v->index_heads * sizeof(float)),
			SparkTensorSlice(t->sequence_of_row, (uint64_t)first * sizeof(uint32_t), (uint64_t)count * sizeof(uint32_t)),
			SparkTensorSlice(t->positions, (uint64_t)first * sizeof(uint32_t), (uint64_t)count * sizeof(uint32_t)),
				state->index_scores,
			SparkTensorSlice(state->selected, SparkIndexerSelectedBytes(first, v->selected), SparkIndexerSelectedBytes(count,
				v->selected)),
			&state->indexer, count, state->score_stride);
	}
	return status;
}

static SparkStatus Glm52DeviceIndexLayer(void *context, SparkDeviceQueue *queue, SparkTensor query_input,
	uint32_t query_input_stride)
{
	const Glm52DeviceSelect *sel = (const Glm52DeviceSelect *)context;
	Glm52DeviceState *state = sel->state;
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const SparkDeviceStepTensors *t = &sel->frame->base.t;
	const Glm52DeviceLayer *w = &state->layers[sel->layer];
	(void)queue;
	if ( !v->has_indexer(sel->layer) ) return SPARK_STATUS_OK;
	const SparkIndexerCache cache = SparkDeviceStageIndexCache(s, state->index_ordinal[sel->layer]);
	SparkHeadRopeParams rope = state->index_key_rope;
	rope.rows = t->rows;
	SparkStatus status = SparkDeviceLinearWeight(s, sel->frame->base.queue, state->normed, v->hidden, &w->index_key,
		state->index_key, v->index_dim, t->rows, v->hidden, v->index_dim);
	SPARK_TRY(status, SparkIndexerStoreKeys(s->ops, sel->frame->base.queue, &cache, state->index_key, &w->index_norm,
		&w->index_norm_bias, &rope,
		t->sequence_of_row, t->positions, t->tree != 0u ? t->slots : t->positions, &state->indexer, t->rows));
	if ( sel->frame->sparse ) SPARK_TRY(status, Glm52DeviceIndexSelect(state, sel->frame, sel->layer, query_input,
		query_input_stride));
	return status;
}

static SparkStatus Glm52DeviceAttention(Glm52DeviceState *state, Glm52DeviceFrame *frame, uint32_t layer)
{
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	Glm52DeviceSelect select = { state, frame, layer };
	const SparkDeviceLatentSelection selection = { .select = Glm52DeviceIndexLayer, .context = &select,
		.sparse = frame->sparse ? 1u : 0u,
		.selected = state->selected, .topk = v->selected, .key_ratio = 1u };
	SparkStatus status = layer == 0u ? SparkDeviceStageRmsNorm(s, &frame->base, state->layers[layer].input_norm,
		state->normed) :
		SparkDeviceStageAddRmsNorm(s, &frame->base, state->partial, state->layers[layer].input_norm, state->normed);
	if ( v->norm_gate_rank != 0u ) SPARK_TRY(status, SparkDeviceLowRankGate(s, frame->base.queue, frame->base.t.rows,
		v->norm_gate_rank, &state->layers[layer].input_gate, &state->gate, state->normed));
	SPARK_TRY(status, SparkDeviceLatentAttentionSelected(s, frame->base.queue, &state->attention_shape, &state->rope,
		&frame->base.t, &state->layers[layer].attention, layer, &state->attention, &selection, state->normed,
		state->partial));
	return status;
}

static SparkStatus Glm52DeviceRoutedMlp(Glm52DeviceState *state, Glm52DeviceFrame *frame, uint32_t layer)
{
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->base.queue;
	const Glm52DeviceLayer *w = &state->layers[layer];
	const uint32_t rows = frame->base.t.rows, moe = Glm52DeviceMoeRows(v);
	const SparkDeviceRoutedFfnShape ffn = { v->experts, v->top_k, moe, SPARK_GATED_SILU, 0u, 0.0f, 0.0f, 0u };
	SparkRouteParams route;
	SparkStatus status = SparkDeviceStageRouteSigmoid(s, q, state->normed, w->router, w->router_bias,
		state->router_logits, &state->experts,
		rows, v->hidden, v->experts, v->experts, v->top_k, v->tp_degree, v->routed_scale, 1u, v->expert_groups,
			v->top_groups, 0u, v->hidden, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfn(s, q, &ffn, rows, &w->gate, &w->up, &w->down, &state->experts,
		state->normed));
	SPARK_TRY(status, SparkOpsRouteCombineWeighted(s->ops, q, state->experts.out, state->experts.weights,
		state->partial, &route));
	SPARK_TRY(status, SparkDeviceGatedFfn(s, q, moe, SPARK_GATED_SILU, 0.0f, &frame->base.t, &w->shared,
		&state->ffn_scratch, state->normed, state->shared_out));
	SPARK_TRY(status, SparkOpsAddRows(s->ops, q, state->partial, state->shared_out, rows, v->hidden, v->hidden,
		v->hidden));
	return status;
}

static SparkStatus Glm52DeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Glm52DeviceState *state = (Glm52DeviceState *)model;
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	Glm52DeviceFrame frame = { .sparse = false };
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame.base);
	for ( uint32_t row = 0u; status == SPARK_STATUS_OK && row < frame.base.t.rows; row++ )
		frame.sparse = frame.sparse || SparkIndexerVisibleKeys(&state->indexer,
			frame.base.t.host_positions[row]) > v->selected;
	if ( status == SPARK_STATUS_OK && frame.sparse && frame.base.t.tree != 0u )
		status = SparkDeviceStageRefuse(s, SPARK_STATUS_UNSUPPORTED,
			"a tree step sees its keys through its ancestors, which the indexer's selection does not follow");
	for ( uint32_t layer = 0u; layer < v->layers && status == SPARK_STATUS_OK; layer++ )
	{
		status = Glm52DeviceAttention(state, &frame, layer);
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.base.queue, state->partial, frame.base.t.rows));
		SPARK_TRY(status, SparkDeviceStageAddRmsNorm(s, &frame.base, state->partial, state->layers[layer].post_norm,
			state->normed));
		if ( v->norm_gate_rank != 0u && Glm52DeviceIsRouted(v, layer) )
			SPARK_TRY(status, SparkDeviceLowRankGate(s, frame.base.queue, frame.base.t.rows, v->norm_gate_rank,
				&state->layers[layer].post_gate, &state->gate, state->normed));
		SPARK_TRY(status, Glm52DeviceIsRouted(v, layer) ? Glm52DeviceRoutedMlp(state, &frame, layer) :
			SparkDeviceGatedFfn(s, frame.base.queue, Glm52DeviceDenseRows(v), SPARK_GATED_SILU, 0.0f, &frame.base.t,
				&state->layers[layer].ffn, &state->ffn_scratch, state->normed, state->partial));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.base.queue, state->partial, frame.base.t.rows));
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame.base, layer));
	}
	if ( status == SPARK_STATUS_OK )
	{
		const SparkNormParams norm = SparkDeviceStageNormParamsEx(frame.base.t.rows, v->hidden, v->rms_epsilon,
			s->shape->norm_round_first, 1u, 0u);
		status = SparkOpsRmsNormResidual(s->ops, frame.base.queue, frame.base.t.hidden, &state->partial, state->head_norm,
			frame.base.t.hidden, &norm);
	}
	return status;
}

static SparkStatus Glm52DeviceKeepRows(void *m, const SparkStageRunnerStep *st, const uint32_t *k,
	SparkDeviceQueue *q)
{ Glm52DeviceState *s = (Glm52DeviceState *)m;
	return SparkDeviceStageKeepIndexKv(&s->base.stage, q, st, k, s->index_layers, s->v->index_dim);
}

static const SparkDeviceStageSpec glm52_device_spec = { sizeof(Glm52DeviceState), 1u, Glm52DevicePreInit,
	Glm52DeviceShapes, Glm52DeviceConfigure,
	0, Glm52DeviceScratchSlices, Glm52DeviceAfterReserve, Glm52DeviceBindWeights, 0, 0 };
static SparkStatus Glm52DeviceBindDevice(void *m, const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&glm52_device_spec, m, w, g); }

#define GLM53_FULL_VARIANT(tp) \
	{ "sparkpipe_glm53_full_device", (tp), SPARK_GLM52_MODEL_HIDDEN_DIMENSION, SPARK_GLM52_MODEL_LAYER_COUNT, \
		SPARK_GLM52_MODEL_FIRST_ROUTED_LAYER, \
	  SPARK_GLM52_MODEL_OUTPUT_VOCAB_COUNT, SPARK_GLM52_MODEL_HEAD_COUNT, SPARK_GLM52_MODEL_LATENT_DIMENSION, \
	  	SPARK_GLM52_MODEL_ROPE_DIMENSION, \
	  SPARK_GLM52_MODEL_QK_NOPE_HEAD_DIMENSION, SPARK_GLM52_MODEL_VALUE_HEAD_DIMENSION, \
	  	SPARK_GLM52_MODEL_QUERY_A_DIMENSION, \
	  SPARK_GLM52_MODEL_DSA_SELECTED_TOKEN_COUNT, SPARK_GLM52_MODEL_MOE_EXPERT_COUNT, SPARK_GLM52_MODEL_MOE_TOP_K, \
	  SPARK_GLM52_MODEL_MOE_INTERMEDIATE_DIMENSION, SPARK_GLM52_MODEL_DENSE_INTERMEDIATE_DIMENSION, 0u, 0u, 0u, 1u, \
	  	1u, 0u, \
	  SPARK_GLM52_MODEL_DSA_INDEX_HEAD_COUNT, SPARK_GLM52_MODEL_DSA_INDEX_HEAD_DIMENSION, \
	  	SPARK_GLM52_MODEL_DSA_ROPE_INTERLEAVE == 0u ? 1u : 0u, \
	  SPARK_GLM52_MODEL_RMS_NORM_EPSILON, SPARK_GLM52_MODEL_ROPE_THETA, SPARK_GLM52_MODEL_QK_SCALE, \
	  	SPARK_GLM52_MODEL_MOE_ROUTED_SCALING_FACTOR, \
	  1.0f, 0.0f, 0.0f, SPARK_GLM52_MODEL_DSA_INDEX_NORM_EPSILON, SPARK_GLM52_MODEL_DSA_INDEX_SOFTMAX_SCALE, \
	  	Glm53FullHasIndexer }

#define AXK2_VARIANT(tp) \
	{ "sparkpipe_axk2_device", (tp), SPARK_AXK2_TP16_STAGE_HIDDEN, SPARK_AXK2_TP16_STAGE_LAYERS, 1u, 163840u, 64u, \
		SPARK_AXK2_TP16_STAGE_LATENT, \
	  SPARK_AXK2_TP16_STAGE_ROPE, 128u, 128u, 1536u, 2048u, 256u, 8u, 2048u, 18432u, 128u, 1u, 16u, 8u, 4u, 131072u, \
	  	64u, \
	  SPARK_AXK2_TP16_STAGE_INDEX_DIM, 1u, 1e-06f, 1000000.0f, 0.0825202391f, 2.5f, 2.0f, 32.0f, 1.0f, 1e-06f, \
	  	0.0883883476f, Axk2HasIndexer }

static const Glm52DeviceVariant glm53_full_variants[4] = { GLM53_FULL_VARIANT(1u), GLM53_FULL_VARIANT(2u),
	GLM53_FULL_VARIANT(4u), GLM53_FULL_VARIANT(8u)  };
static const Glm52DeviceVariant axk2_variants[4] = { AXK2_VARIANT(1u), AXK2_VARIANT(2u), AXK2_VARIANT(4u),
	AXK2_VARIANT(8u)  };

SPARK_DEVICE_STAGE_DEFINE_TP4(SparkGlm53FullDeviceStageModelAt, Glm52, glm53, "sparkpipe_glm53_full_device",
	"glm-5.3-full", &glm52_device_spec, glm53_full_variants, SparkDeviceStageClose, Glm52DeviceStep,
	Glm52DeviceKeepRows, Glm52DeviceBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkAxk2DeviceStageModelAt, Glm52, axk2, "sparkpipe_axk2_device", "ax-k2",
	&glm52_device_spec, axk2_variants, SparkDeviceStageClose, Glm52DeviceStep, Glm52DeviceKeepRows,
	Glm52DeviceBindDevice)
