#include <math.h>

#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_hy4_device_stage.h"
#include "sparkpipe/spark_hy4_family.h"
#include "sparkpipe/spark_hy4_tp16_stage_model.h"

#define HD_MIXES 8u
#define HD_SELECT_ROWS 64u
#define HD_LAYERS SPARK_HY4_TP16_STAGE_LAYERS

static const uint32_t kHidden = SPARK_HY4_TP16_STAGE_HIDDEN, kVocab = 120832u, kStreams = 4u, kHeads = 64u,
	kNope = 192u;
static const uint32_t kRope = SPARK_HY4_TP16_STAGE_ROPE, kValueDim = 256u, kLatent = SPARK_HY4_TP16_STAGE_LATENT,
	kQLora = 2048u;
static const uint32_t kIndexHeads = 32u, kIndexDim = SPARK_HY4_TP16_STAGE_INDEX_DIM, kIndexTopk = 2048u,
	kIndexLayers = SPARK_HY4_TP16_STAGE_INDEX_LAYERS;
static const uint32_t kDenseLayers = 1u, kExperts = 256u, kTopK = 8u, kMoeInter = 2048u;
static const uint32_t kQkDim = 192u + SPARK_HY4_TP16_STAGE_ROPE,
	kSlot = SPARK_HY4_TP16_STAGE_LATENT + SPARK_HY4_TP16_STAGE_ROPE;
static const uint32_t kResidual = 4u * SPARK_HY4_TP16_STAGE_HIDDEN,
	kIndexWidth = 32u * SPARK_HY4_TP16_STAGE_INDEX_DIM;
static const float kRopeTheta = 10000000.0f, kRouteScale = 2.827f, kSwigluLimit = 10.0f, kEpsilon = 1e-5f;
static const float kIndexNormEpsilon = 1e-6f, kHcEpsilon = 1e-6f, kHcMagnitude = 2.0f;

typedef struct HyDeviceIndexer { SparkDeviceWeight query, key;
	SparkTensor key_norm, key_bias, weights;
	} HyDeviceIndexer;

typedef struct HyDeviceLayer {
	SparkDeviceHyper hyper[2];
	SparkTensor input_norm, post_norm, router, router_bias;
	SparkDeviceLatentAttentionWeights attention;
	HyDeviceIndexer indexer;
	uint32_t index_slot, index;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertMatrix gate, up, down;
} HyDeviceLayer;

typedef struct HyDeviceState {
	SparkDeviceStageBase base;
	uint32_t tp_degree, score_stride, ffn_rows, shared_rows;
	SparkDeviceLatentAttentionShape attention_shape;
	SparkDeviceLatentAttentionRope rope;
	SparkIndexerShape index_shape;
	SparkHeadRopeParams index_query_rope, index_key_rope;
	HyDeviceLayer layers[HD_LAYERS];
	SparkDeviceHyper head;
	SparkTensor streams, post, mixed, normed, partial, shared_out, router_logits;
	SparkTensor index_query, index_key, index_weights, index_scores, selected;
	SparkDeviceLatentAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} HyDeviceState;

typedef struct HyDeviceFrame { SparkDeviceStepTensors t;
	SparkDeviceQueue *queue;
	uint32_t sparse;
	} HyDeviceFrame;
typedef struct HyDeviceIndexStep { HyDeviceState *state;
	const HyDeviceFrame *frame;
	const HyDeviceLayer *layer;
	} HyDeviceIndexStep;

static bool HyDeviceIndexerLayer(uint32_t layer) { return layer == 0u || layer % 4u == 1u; }
static uint32_t HyDeviceRankHeads(const HyDeviceState *s) { return kHeads / s->tp_degree; }
static uint32_t HyDeviceLocalExperts(const HyDeviceState *s) { return kExperts / s->tp_degree; }
static uint32_t HyDeviceSelectRows(const HyDeviceState *s) { return s->base.stage.max_rows < HD_SELECT_ROWS ?
	s->base.stage.max_rows : HD_SELECT_ROWS; }
static void HyDevicePreInit(void *raw,
	const void *variant) { ((HyDeviceState *)raw)->tp_degree = *(const uint32_t *)variant; }
static SparkTensor HyDeviceRows(SparkTensor t, uint32_t first, uint64_t row_bytes) { return SparkTensorSlice(t,
	(uint64_t)first * row_bytes, t.bytes - (uint64_t)first * row_bytes); }
static SparkHcParams HyDeviceHcParams(const HyDeviceFrame *f, uint32_t mixes) {
	return (SparkHcParams){ .rows = f->t.rows, .streams = kStreams, .width = kHidden, .mixes = mixes,
		.norm_epsilon = kEpsilon, .hc_epsilon = kHcEpsilon, .post_magnitude = kHcMagnitude };
}

static void HyDeviceShapes(void *raw) {
	HyDeviceState *state = (HyDeviceState *)raw;
	state->index_shape = (SparkIndexerShape){
		.heads = kIndexHeads, .head_dimension = kIndexDim, .key_norm = SPARK_INDEXER_NORM_LAYER,
			.key_norm_epsilon = kIndexNormEpsilon,
		.score_scale = (float)(1.0 / sqrt((double)kIndexHeads * kIndexDim)), .topk = kIndexTopk, .key_ratio = 1u,
		.query_stride = kIndexWidth, .weight_stride = kIndexHeads, .weight_f32 = 1u, .key_stride = kIndexDim
	};
	state->base.shape = (SparkDeviceStageShape){
		.tag = "sparkpipe_hy4_device", .hidden = kHidden, .vocab = kVocab, .layers = HD_LAYERS, .kv_layers = HD_LAYERS,
		.kv_heads = 1u, .kv_head_dimension = (kSlot + kLatent) / 2u, .pack_alignment = HY_PACK_ALIGNMENT,
			.epsilon = kEpsilon,
		.projection = SPARK_PROJECTION_GEMV, .index_layers = kIndexLayers,
			.index_page_bytes = SparkIndexerCacheBytes(&state->index_shape, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS)
	};
	state->attention_shape = (SparkDeviceLatentAttentionShape){
		.heads = kHeads, .nope = kNope, .rope = kRope, .rope_rounding = SPARK_ROPE_ROUNDING_TERMS, .latent = kLatent,
		.value_dimension = kValueDim, .rope_theta = kRopeTheta, .epsilon = kEpsilon,
			.scale = 1.0f / sqrtf((float)kQkDim),
		.head_gate = SPARK_LATENT_GATE_ELEMENT, .query_lora = kQLora, .norm_bf16 = 1u, .sinks = 1u, .tensor_prefix = ""
	};
}

static uint64_t HyDeviceDequantBytes(uint64_t ffn, uint64_t heads) {
	uint64_t m = SparkDeviceStageMax(2u * ffn, (uint64_t)kQLora);
	m = SparkDeviceStageMax(m, heads * kQkDim);
	m = SparkDeviceStageMax(m, SparkDeviceStageMax((uint64_t)kSlot, (uint64_t)kHidden));
	m = SparkDeviceStageMax(m, (uint64_t)kIndexWidth);
	return m * SparkDeviceStageMax((uint64_t)kHidden, (uint64_t)kQLora) * 2u;
}

static uint32_t HyDeviceScratchIdx(HyDeviceState *state, SparkDeviceStageSlice *slices, uint32_t count) {
	const uint64_t rows = state->base.stage.max_rows, heads = HyDeviceRankHeads(state);
	const uint64_t ffn = SparkDeviceStageMax(state->ffn_rows, state->shared_rows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up }, { rows * ffn * 2u, &state->ffn_scratch.act },
		{ rows * kIndexWidth * 2u, &state->index_query }, { rows * kIndexDim * 2u, &state->index_key },
		{ rows * kIndexHeads * sizeof(float), &state->index_weights },
		{ SparkIndexerScoreBytes(HyDeviceSelectRows(state), state->score_stride), &state->index_scores },
		{ SparkIndexerSelectedBytes(state->base.stage.max_rows, kIndexTopk), &state->selected },
		{ HyDeviceDequantBytes(ffn, heads), &state->base.stage.dequant }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan);
}

static uint32_t HyDeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices) {
	HyDeviceState *state = (HyDeviceState *)raw;
	const uint32_t r32 = state->base.stage.max_rows, h32 = HyDeviceRankHeads(state);
	const uint64_t rows = r32, hidden = kHidden, routes = rows * kTopK, heads = h32;
	const uint64_t rec = SparkDeviceStageMax(
		SparkOpsAttentionScratchBytes(r32, h32, kLatent, state->base.stage.max_positions),
		SparkIndexerAttentionScratchBytes(r32, h32, kLatent, kIndexTopk));
	const SparkDeviceStageSlice plan[] = {
		{ rows * kResidual * 2u, &state->streams }, { rows * kStreams * sizeof(float), &state->post },
		{ rows * hidden * 2u, &state->mixed }, { rows * hidden * 2u, &state->normed },
		{ rows * hidden * 2u, &state->partial }, { rows * hidden * 2u, &state->shared_out },
		{ rows * kExperts * sizeof(float), &state->router_logits }, { rows * kQLora * 2u, &state->attention.query_lora },
		{ rows * heads * kQkDim * 2u, &state->attention.query }, { rows * kSlot * 2u, &state->attention.kv },
		{ rows * heads * kValueDim * 2u, &state->attention.gate }, { rows * heads * kSlot * 2u, &state->attention.packed },
		{ rec, &state->attention.records },
		{ rows * heads * kLatent * 2u, &state->attention.latent }, { rows * heads * kValueDim * 2u, &state->attention.value }
	};
	const uint32_t cnt = HyDeviceScratchIdx(state, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, hidden, slices, cnt);
}

static SparkStatus HyDeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request) {
	HyDeviceState *state = (HyDeviceState *)raw;
	(void)request;
	const SparkDeviceStageConfigValue config[] = {
		{ "hidden", kHidden }, { "layers", HD_LAYERS }, { "vocab", kVocab }, { "vocab_rows", SparkCeilDivU32(kVocab,
			state->tp_degree) },
		{ "experts", kExperts }, { "local_experts", HyDeviceLocalExperts(state) }, { "top_k", kTopK }
	};
	if ( SparkNamedPackConfigU32(&state->base.stage.pack, "ffn_rows", &state->ffn_rows) != SPARK_STATUS_OK ||
		SparkNamedPackConfigU32(&state->base.stage.pack, "shared_rows", &state->shared_rows) != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(&state->base.stage, SPARK_STATUS_PARSE_ERROR,
			"the pack configuration lacks ffn_rows or shared_rows");
	state->score_stride = SparkIndexerScoreStride(state->base.stage.max_positions);
	return SparkDeviceStageExpectConfig(&state->base.stage, config, sizeof(config) / sizeof(config[0]));
}

static SparkStatus HyDeviceAfterReserve(void *raw, const SparkStageRunnerModelOpen *request) {
	HyDeviceState *state = (HyDeviceState *)raw;
	SparkHeadRopeParams *q = &state->index_query_rope, *k = &state->index_key_rope;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&state->attention_shape, HyDeviceRankHeads(state), &state->rope);
	*q = state->rope.key;
	q->heads = kIndexHeads;
	q->head_dimension = q->rope_dimension = kRope;
	q->input_stride = q->output_stride = kIndexWidth;
	q->input_offset = kIndexDim - kRope;
	q->input_head_stride = q->output_head_stride = kIndexDim;
	*k = *q;
	k->heads = 1u;
	k->input_stride = k->output_stride = kIndexDim;
	return SPARK_STATUS_OK;
}

static SparkStatus HyDeviceBindIndexer(HyDeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index, HyDeviceIndexer *indexer) {
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus status = SparkDeviceStageLayerWeight(s, weights, index, "index_q", kIndexWidth, kQLora,
		&indexer->query);
	SPARK_TRY(status, SparkDeviceStageLayerWeight(s, weights, index, "index_k", kIndexDim, kHidden, &indexer->key));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "index_k_norm", "f32",
		(uint64_t)kIndexDim * sizeof(float), &indexer->key_norm));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "index_k_bias", "f32",
		(uint64_t)kIndexDim * sizeof(float), &indexer->key_bias));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "index_weights", "bf16",
		(uint64_t)kIndexHeads * kHidden * 2u, &indexer->weights));
	if ( status == SPARK_STATUS_OK && (indexer->query.scale_group != SPARK_MXFP8_GROUP || indexer->key.scale_group !=
		SPARK_MXFP8_GROUP) )
		status = SparkDeviceStageRefuse(s, SPARK_STATUS_SCHEMA_ERROR,
			"the indexer's query and key projections are MXFP8");
	SPARK_TRY(status, SparkDeviceStageNoteKvRead(s, 0u, (uint64_t)kIndexDim * 2u));
	return status;
}

static SparkStatus HyDeviceBindLayer(HyDeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index) {
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t local_experts = HyDeviceLocalExperts(state);
	HyDeviceLayer *layer = &state->layers[index];
	layer->index = index;
	SparkStatus status = SparkDeviceStageBindLayerHyper(s, weights, index, "attn_hc", "_", HD_MIXES, kResidual, 2u,
		&layer->hyper[HY_ATTENTION_PART]);
	SPARK_TRY(status, SparkDeviceStageBindLayerHyper(s, weights, index, "mlp_hc", "_", HD_MIXES, kResidual, 2u,
		&layer->hyper[HY_FFN_PART]));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "input_norm", "bf16", (uint64_t)kHidden * 2u,
		&layer->input_norm));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "post_norm", "bf16", (uint64_t)kHidden * 2u,
		&layer->post_norm));
	SPARK_TRY(status, SparkDeviceLatentAttentionBind(s, weights, index, &state->attention_shape, &layer->attention));
	if ( HyDeviceIndexerLayer(index) ) SPARK_TRY(status, HyDeviceBindIndexer(state, weights, index, &layer->indexer));
	if ( status == SPARK_STATUS_OK && index < kDenseLayers ) return SparkDeviceFfnBind(s, weights, index,
		state->ffn_rows, &layer->ffn);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "router", "bf16",
		(uint64_t)kExperts * kHidden * 2u, &layer->router));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, index, "router_bias", "f32",
		(uint64_t)kExperts * sizeof(float), &layer->router_bias));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp8(s, weights, index, "moe_w1", local_experts, kTopK, kMoeInter,
		kHidden, SPARK_MXFP8_GROUP, &layer->gate));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp8(s, weights, index, "moe_w3", local_experts, kTopK, kMoeInter,
		kHidden, SPARK_MXFP8_GROUP, &layer->up));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp8(s, weights, index, "moe_w2", local_experts, kTopK, kHidden,
		kMoeInter, SPARK_MXFP8_GROUP, &layer->down));
	SPARK_TRY(status, SparkDeviceFfnBindNamed(s, weights, index, "shared_gate_up", "shared_down", state->shared_rows,
		&layer->shared));
	return status;
}

static SparkStatus HyDeviceBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights) {
	HyDeviceState *state = (HyDeviceState *)raw;
	SparkStatus status = SparkDeviceStageBindHyper(&state->base.stage, weights, "head_hc", "_", kStreams, kResidual,
		1u, &state->head);
	uint32_t indexers = 0u;
	for ( uint32_t i = 0u; i < HD_LAYERS && status == SPARK_STATUS_OK; i++ ) {
		state->layers[i].index_slot = HyDeviceIndexerLayer(i) ? indexers++ : indexers == 0u ? 0u : indexers - 1u;
		status = HyDeviceBindLayer(state, weights, i);
	}
	if ( status == SPARK_STATUS_OK && (indexers != kIndexLayers || !HyDeviceIndexerLayer(0u)) )
		return SparkDeviceStageRefuse(&state->base.stage, SPARK_STATUS_SCHEMA_ERROR,
			"the indexer layers must number the model's and include the first layer");
	return status;
}

static SparkStatus HyDeviceHyperNorm(HyDeviceState *state, const HyDeviceFrame *frame, const HyDeviceLayer *layer,
	HyHyperPart part) {
	const SparkDeviceHyper *h = &layer->hyper[part];
	const SparkHcParams params = HyDeviceHcParams(frame, HD_MIXES);
	const SparkNormParams norm = SparkDeviceStageNormParams(frame->t.rows, kHidden, kEpsilon);
	SparkStatus status = SparkOpsHcMix(state->base.stage.ops, frame->queue, state->streams, h->fn, h->base, h->scale,
		state->post, state->mixed, &params);
	SPARK_TRY(status, SparkOpsRmsNormBf16(state->base.stage.ops, frame->queue, state->mixed,
		part == HY_ATTENTION_PART ? layer->input_norm : layer->post_norm, state->normed, &norm));
	return status;
}

static SparkStatus HyDeviceHyperPost(HyDeviceState *state, const HyDeviceFrame *frame) {
	const SparkHcParams params = HyDeviceHcParams(frame, HD_MIXES);
	return SparkOpsHcPost(state->base.stage.ops, frame->queue, state->streams, state->post, state->partial, &params);
}

static SparkStatus HyDeviceSelectChunks(HyDeviceState *state, SparkDeviceQueue *queue,
	const HyDeviceFrame *frame, const SparkIndexerCache *cache) {
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, chunk = HyDeviceSelectRows(state);
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t first = 0u; status == SPARK_STATUS_OK && frame->sparse != 0u && first < rows; first += chunk ) {
		const uint32_t n = rows - first < chunk ? rows - first : chunk;
		status = SparkIndexerSelect(s->ops, queue, cache,
			HyDeviceRows(state->index_query, first, (uint64_t)kIndexWidth * 2u),
			HyDeviceRows(state->index_weights, first, (uint64_t)kIndexHeads * sizeof(float)),
			HyDeviceRows(frame->t.sequence_of_row, first, sizeof(uint32_t)),
			HyDeviceRows(frame->t.positions, first, sizeof(uint32_t)),
			state->index_scores,
			HyDeviceRows(state->selected, first, (uint64_t)kIndexTopk * sizeof(uint32_t)),
			&state->index_shape, n, state->score_stride);
	}
	return status;
}

static SparkStatus HyDeviceIndex(void *context, SparkDeviceQueue *queue, SparkTensor query_lora,
	uint32_t query_lora_stride) {
	const HyDeviceIndexStep *index = (const HyDeviceIndexStep *)context;
	HyDeviceState *state = index->state;
	SparkDeviceStage *s = &state->base.stage;
	const HyDeviceFrame *frame = index->frame;
	const HyDeviceIndexer *indexer = &index->layer->indexer;
	const uint32_t rows = frame->t.rows;
	const uint64_t nope_bytes = (uint64_t)(kIndexDim - kRope) * 2u;
	const SparkIndexerCache cache = SparkDeviceStageIndexCache(s, index->layer->index_slot);
	SparkHeadRopeParams query = state->index_query_rope, key = state->index_key_rope;
	query.rows = key.rows = rows;
	SparkStatus status = SparkDeviceLinearWeight(s, queue, query_lora, query_lora_stride, &indexer->query,
		state->index_query, kIndexWidth, rows, kQLora, kIndexWidth);
	SPARK_TRY(status, SparkDeviceLinearWeight(s, queue, state->normed, kHidden, &indexer->key, state->index_key,
		kIndexDim, rows, kHidden, kIndexDim));
	SPARK_TRY(status, SparkDeviceStageLinearF32(s, queue, state->normed, indexer->weights, state->index_weights, rows,
		kHidden, kIndexHeads));
	SPARK_TRY(status, SparkOpsHeadRmsNormRope(s->ops, queue, state->index_query, state->index_query,
		frame->t.positions,
		SparkTensorSlice(state->index_query, nope_bytes, state->index_query.bytes - nope_bytes), &query));
	if ( status == SPARK_STATUS_OK && cache.pool.bytes == 0u )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_INVALID_ARGUMENT,
			"the indexer needs the attached index-key pool");
	SPARK_TRY(status, SparkIndexerStoreKeys(s->ops, queue, &cache, state->index_key, &indexer->key_norm,
		&indexer->key_bias, &key, frame->t.sequence_of_row, frame->t.positions,
		frame->t.tree != 0u ? frame->t.slots : frame->t.positions, &state->index_shape, rows));
	return status == SPARK_STATUS_OK ? HyDeviceSelectChunks(state, queue, frame, &cache) : status;
}

static SparkStatus HyDeviceExperts(HyDeviceState *state, const HyDeviceFrame *frame, const HyDeviceLayer *layer) {
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, local_experts = HyDeviceLocalExperts(state);
	const SparkDeviceRoutedFfnShape ffn = { local_experts, kTopK, kMoeInter, SPARK_GATED_SILU_GATE_LIMIT, 1u,
		kSwigluLimit, 0.0f, 0u };
	SparkRouteParams route;
	SparkStatus status = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, layer->router,
		layer->router_bias, state->router_logits,
		&state->experts, rows, kHidden, kExperts, local_experts, kTopK, state->tp_degree, kRouteScale, 0u, 0u, 0u, 0u,
			kHidden, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &layer->gate, &layer->up, &layer->down,
		&state->experts, state->normed));
	SPARK_TRY(status, SparkDeviceGatedFfn(s, frame->queue, state->shared_rows, SPARK_GATED_SILU, 0.0f, &frame->t,
		&layer->shared, &state->ffn_scratch, state->normed, state->shared_out));
	SPARK_TRY(status, SparkOpsRouteCombineShared(s->ops, frame->queue, state->experts.out, state->shared_out,
		state->partial, &route));
	return status;
}

static SparkStatus HyDeviceLayerStep(HyDeviceState *state, const HyDeviceFrame *frame, uint32_t index) {
	SparkDeviceStage *s = &state->base.stage;
	const HyDeviceLayer *layer = &state->layers[index];
	HyDeviceIndexStep idx = { state, frame, layer };
	SparkDeviceLatentSelection sel = {
		.select = HyDeviceIndexerLayer(index) ? HyDeviceIndex : 0, .context = &idx,
		.sparse = frame->sparse, .selected = state->selected, .topk = kIndexTopk,
		.key_ratio = state->index_shape.key_ratio
	};
	SparkStatus status = HyDeviceHyperNorm(state, frame, layer, HY_ATTENTION_PART);
	SPARK_TRY(status, SparkDeviceLatentAttentionSelected(s, frame->queue, &state->attention_shape, &state->rope,
		&frame->t, &layer->attention, index, &state->attention, &sel, state->normed, state->partial));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->queue, state->partial, frame->t.rows));
	SPARK_TRY(status, HyDeviceHyperPost(state, frame));
	SPARK_TRY(status, HyDeviceHyperNorm(state, frame, layer, HY_FFN_PART));
	SPARK_TRY(status, index < kDenseLayers
		? SparkDeviceGatedFfn(s, frame->queue, state->ffn_rows, SPARK_GATED_SILU, 0.0f, &frame->t, &layer->ffn,
			&state->ffn_scratch, state->normed, state->partial)
		: HyDeviceExperts(state, frame, layer));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->queue, state->partial, frame->t.rows));
	SPARK_TRY(status, HyDeviceHyperPost(state, frame));
	if ( status == SPARK_STATUS_OK ) {
		SparkDeviceStageLayerDone(s, index);
		status = SparkDeviceStageDumpRows(s, frame->queue, &frame->t, state->streams, kResidual, index);
	}
	return status;
}

static SparkStatus HyDeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue) {
	HyDeviceState *state = (HyDeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	HyDeviceFrame frame = { .queue = (SparkDeviceQueue *)queue };
	SparkStatus status = SparkDeviceStageStepTables(s, step, &frame.t);
	for ( uint32_t row = 0u; status == SPARK_STATUS_OK && row < frame.t.rows; row++ )
		if ( SparkIndexerVisibleKeys(&state->index_shape, frame.t.host_positions[row]) > kIndexTopk ) frame.sparse = 1u;
	if ( status == SPARK_STATUS_OK && frame.sparse != 0u && frame.t.tree != 0u )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_UNSUPPORTED,
			"the indexer scores a row's whole prefix, so a tree frame must keep every row within the indexer's top-k keys");
	SPARK_TRY(status, SparkDeviceStageHyperExpand(s, frame.queue, frame.t.hidden, state->streams, frame.t.rows,
		kStreams, kHidden));
	for ( uint32_t index = 0u; index < HD_LAYERS && status == SPARK_STATUS_OK; index++ )
		status = HyDeviceLayerStep(state, &frame, index);
	if ( status == SPARK_STATUS_OK ) {
		const SparkHcParams params = HyDeviceHcParams(&frame, kStreams);
		status = SparkOpsHcMix(s->ops, frame.queue, state->streams, state->head.fn, state->head.base, state->head.scale,
			state->post, frame.t.hidden, &params);
	}
	return status;
}

static SparkStatus HyDeviceKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue)
{ return SparkDeviceStageKeepIndexKv(&((HyDeviceState *)model)->base.stage, queue, step, kept, kIndexLayers,
	kIndexDim); }
static const SparkDeviceStageSpec hy_device_spec = { sizeof(HyDeviceState), 1u, HyDevicePreInit, HyDeviceShapes,
	HyDeviceConfigure, 0,
	HyDeviceScratchSlices, HyDeviceAfterReserve, HyDeviceBindWeights, 0, 0 };
static SparkStatus HyDeviceBindDevice(void *model, const SparkStageRunnerDeviceWeights *weights,
	SparkStageRunnerModelGeometry *geometry)
{ return SparkDeviceStageModelBindDevice(&hy_device_spec, model, weights, geometry); }
static const uint32_t hy_tp_degrees[4] = { 1u, 2u, 4u, 8u  };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkHy4DeviceStageModelAt, Hy, hy4, "sparkpipe_hy4_device", "hy4-preview",
	&hy_device_spec, hy_tp_degrees, SparkDeviceStageClose, HyDeviceStep, HyDeviceKeepRows, HyDeviceBindDevice)
