#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "model-families/common/include/sparkpipe/spark_device_stage_ext.h"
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
SDS_PRE_INIT_PTR(Glm52DevicePreInit, Glm52DeviceState, Glm52DeviceVariant, v)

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

static uint64_t Glm52DequantRows(const Glm52DeviceVariant *v, uint64_t ffn)
{
	const uint64_t hq = (uint64_t)Glm52DeviceHeads(v) * Glm52DeviceQueryHead(v);
	const uint64_t d0 = SparkDeviceStageMax(
		SparkDeviceStageMax(hq, Glm52DeviceIndexQuery(v)), SparkDeviceStageMax(Glm52DeviceSlot(v), v->hidden));
	return SparkDeviceStageMax(2u * ffn, SparkDeviceStageMax((uint64_t)v->query_a, d0));
}

static uint32_t Glm52DeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Glm52DeviceState *st = (Glm52DeviceState *)raw;
	const Glm52DeviceVariant *v = st->v;
	SparkDeviceStage *s = &st->base.stage;
	const uint32_t hd = Glm52DeviceHeads(v), sl = Glm52DeviceSlot(v), qh = Glm52DeviceQueryHead(v);
	const uint32_t qi = Glm52DeviceQueryInput(v), iq = Glm52DeviceIndexQuery(v), moe = Glm52DeviceMoeRows(v);
	const uint64_t r = s->max_rows, H = v->hidden, hb = r * H * 2u,
		ffn = SparkDeviceStageMax(Glm52DeviceDenseRows(v), moe);
	const SparkDeviceStageSlice pre[] = {
		{ hb, &st->normed }, { hb, &st->partial }, { hb, &st->shared_out },
		{ r * v->experts * sizeof(float), &st->router_logits },
		{ r * SparkDeviceStageMax(v->norm_gate_rank, 8u) * 2u, &st->gate.bottleneck }, { hb, &st->gate.gate }
	};
	const SdsLatentScratchReq lr = {
		s, hd, qi, qh, v->latent, v->value_dim, sl, 0u,
		SparkIndexerAttentionScratchBytes(s->max_rows, hd, v->latent, v->selected), &st->attention
	};
	const uint64_t dq = Glm52DequantRows(v, ffn);
	const SparkDeviceStageSlice post[] = {
		{ r * 2u * ffn * 2u, &st->ffn_scratch.gate_up }, { r * ffn * 2u, &st->ffn_scratch.act },
		{ r * iq * 2u, &st->index_query }, { r * v->index_dim * 2u, &st->index_key },
		{ r * v->index_heads * sizeof(float), &st->index_weight },
		{ SparkIndexerScoreBytes(st->index_rows, st->score_stride), &st->index_scores },
		{ SparkIndexerSelectedBytes(s->max_rows, v->selected), &st->selected },
		{ dq * SparkDeviceStageMax(H, qi) * 2u, &s->dequant }
	};
	uint32_t c = SdsAppendLatentScratch(&lr, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, pre));
	return SparkDeviceStageAppendRoutedScratch(&st->experts, r * v->top_k, moe, H, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, c, post));
}
static SparkStatus Glm52DeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Glm52DeviceState *state = (Glm52DeviceState *)raw;
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue config[] = {
		{ "hidden", v->hidden }, { "layers", v->layers }, { "vocab", v->vocab }, { "vocab_rows",
			SparkCeilDivU32(v->vocab,
			v->tp_degree) }, { "experts", v->experts },
		{ "local_experts", v->experts }, { "top_k", v->top_k }, { "ffn_rows", Glm52DeviceDenseRows(v) },
			{ "shared_rows",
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

static SparkStatus Glm52DeviceBindIndexer(
	Glm52DeviceState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index)
{
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	Glm52DeviceLayer *l = &state->layers[index];
	const uint64_t nb = (uint64_t)v->index_dim * sizeof(float);
	const SdsWeightSpec ws[3] = {
		{ "index_q", Glm52DeviceIndexQuery(v), v->query_a, &l->index_query },
		{ "index_k", v->index_dim, v->hidden, &l->index_key },
		{ "index_head", v->index_heads, v->hidden, &l->index_head }
	};
	const SdsTensorSpec ts[2] = {
		{ "index_norm", "f32", nb, &l->index_norm }, { "index_norm_bias", "f32", nb, &l->index_norm_bias }
	};
	SparkStatus st = SdsBindLayerWeights(s, weights, index, ws, 3u);
	SPARK_TRY(st, SdsBindLayerTensors(s, weights, index, ts, 2u));
	SPARK_TRY(st, SparkDeviceStageNoteKvRead(s, 0u,
		state->base.shape.index_page_bytes / SPARK_DEVICE_RUNNER_PAGE_SLOTS));
	return st;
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
	const SdsTripletReq tr = {
		s, weights, index, v->experts, v->top_k, v->hidden, moe, GF_SCALE_BLOCK, SDS_EXP_FP8_UNDER,
		"moe_w1", "moe_w3", "moe_w2", 0, 0, 0, &l->gate, &l->up, &l->down
	};
	SPARK_TRY(status, SdsBindTriplet(&tr));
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
			SparkTensorSlice(t->sequence_of_row, (uint64_t)first * sizeof(uint32_t),
				(uint64_t)count * sizeof(uint32_t)),
			SparkTensorSlice(t->positions, (uint64_t)first * sizeof(uint32_t), (uint64_t)count * sizeof(uint32_t)),
				state->index_scores,
			SparkTensorSlice(state->selected, SparkIndexerSelectedBytes(first, v->selected),
				SparkIndexerSelectedBytes(count,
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

static SparkStatus Glm52DeviceRoutedMlp(Glm52DeviceState *st, Glm52DeviceFrame *f, uint32_t layer)
{
	const Glm52DeviceVariant *v = st->v;
	const Glm52DeviceLayer *w = &st->layers[layer];
	const SdsSharedMoeReq req = {
		&st->base.stage, f->base.queue, &f->base.t, st->normed, st->partial, st->shared_out,
		w->router, w->router_bias, st->router_logits, &st->experts, &st->ffn_scratch,
		&w->gate, &w->up, &w->down, &w->shared, v->hidden, v->experts, v->top_k,
		Glm52DeviceMoeRows(v), v->tp_degree, SPARK_GATED_SILU, v->expert_groups, v->top_groups, v->routed_scale, 0.0f
	};
	return SdsRunSharedMoe(&req);
}
static SparkStatus Glm52LayerStep(Glm52DeviceState *state, Glm52DeviceFrame *f, uint32_t layer)
{
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const Glm52DeviceLayer *l = &state->layers[layer];
	SparkStatus status = Glm52DeviceAttention(state, f, layer);
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, f->base.queue, state->partial, f->base.t.rows));
	SPARK_TRY(status, SparkDeviceStageAddRmsNorm(s, &f->base, state->partial, l->post_norm, state->normed));
	if ( v->norm_gate_rank != 0u && Glm52DeviceIsRouted(v, layer) )
		SPARK_TRY(status, SparkDeviceLowRankGate(s, f->base.queue, f->base.t.rows, v->norm_gate_rank,
			&l->post_gate, &state->gate, state->normed));
	SPARK_TRY(status, Glm52DeviceIsRouted(v, layer) ? Glm52DeviceRoutedMlp(state, f, layer)
		: SparkDeviceGatedFfn(s, f->base.queue, Glm52DeviceDenseRows(v), SPARK_GATED_SILU, 0.0f,
			&f->base.t, &l->ffn, &state->ffn_scratch, state->normed, state->partial));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, f->base.queue, state->partial, f->base.t.rows));
	SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &f->base, layer));
	return status;
}

static SparkStatus Glm52DeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Glm52DeviceState *state = (Glm52DeviceState *)model;
	const Glm52DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	Glm52DeviceFrame f = { .sparse = false };
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &f.base);
	for ( uint32_t r = 0u; status == SPARK_STATUS_OK && r < f.base.t.rows; r++ )
		f.sparse = f.sparse || SparkIndexerVisibleKeys(&state->indexer, f.base.t.host_positions[r]) > v->selected;
	if ( status == SPARK_STATUS_OK && f.sparse && f.base.t.tree != 0u )
		status = SparkDeviceStageRefuse(s, SPARK_STATUS_UNSUPPORTED,
			"a tree step sees its keys through its ancestors, which the indexer's selection does not follow");
	for ( uint32_t layer = 0u; layer < v->layers && status == SPARK_STATUS_OK; layer++ )
		status = Glm52LayerStep(state, &f, layer);
	if ( status == SPARK_STATUS_OK ) {
		const SparkNormParams np = SparkDeviceStageNormParamsEx(
			f.base.t.rows, v->hidden, v->rms_epsilon, s->shape->norm_round_first, 1u, 0u);
		status = SparkOpsRmsNormResidual(
			s->ops, f.base.queue, f.base.t.hidden, &state->partial, state->head_norm, f.base.t.hidden, &np);
	}
	return status;
}
SDS_KEEP_INDEX_FN(Glm52DeviceKeepRows, Glm52DeviceState,
	((Glm52DeviceState *)m)->index_layers, ((Glm52DeviceState *)m)->v->index_dim)
SDS_SPEC_AND_BIND(glm52_device_spec, Glm52DeviceBindDevice, Glm52DeviceState, 1u, Glm52DevicePreInit,
	Glm52DeviceShapes, Glm52DeviceConfigure, 0, Glm52DeviceScratchSlices, Glm52DeviceAfterReserve,
		Glm52DeviceBindWeights)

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

SDS_DEFINE_TP4_VAR(SparkGlm53FullDeviceStageModelAt, Glm52, glm53, "sparkpipe_glm53_full_device",
	"glm-5.3-full", glm52_device_spec, Glm52DeviceVariant, GLM53_FULL_VARIANT,
	Glm52DeviceStep, Glm52DeviceKeepRows, Glm52DeviceBindDevice)
SDS_DEFINE_TP4_VAR(SparkAxk2DeviceStageModelAt, Glm52, axk2, "sparkpipe_axk2_device",
	"ax-k2", glm52_device_spec, Glm52DeviceVariant, AXK2_VARIANT,
	Glm52DeviceStep, Glm52DeviceKeepRows, Glm52DeviceBindDevice)
