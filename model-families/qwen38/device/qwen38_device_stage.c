#include <math.h>
#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_qwen38_27b_stage_model.h"
#include "sparkpipe/spark_qwen38_device_stage.h"
#include "sparkpipe/spark_qwen38_family.h"
#include "sparkpipe/spark_qwen38_flash_stage_model.h"
#include "sparkpipe/spark_qwen38_max_stage_model.h"

#define QD_MAX_LAYERS 92u
#define QD_PLE_HISTORY_POOL 3u
#define QD_INDEX_WINDOW_POOL 4u
#define QD_INDEX_RATIO SPARK_QWEN38_FLASH_STAGE_INDEX_RATIO
#define QD_COUNT(a) (sizeof(a) / sizeof((a)[0]))

_Static_assert(QD_INDEX_WINDOW_POOL == QD_PLE_HISTORY_POOL + 1u, "the index key window follows the n-gram pools");
_Static_assert(SPARK_DEVICE_RUNNER_PAGE_SLOTS % QD_INDEX_RATIO == 0u, "a KV page holds whole index blocks");

static const uint32_t kPeriod = 4u, kPhase = 3u, kGdnKeyHeads = 16u, kHeadDim = 256u, kRopeDim = 64u;
static const uint32_t kPleWindowPool = 2u, kPleHistory = 4u, kPleLayer = 1u, kPleOrders = 2u, kPleHeads = 8u, kPleColumns = 16u;
static const uint32_t kPleConv = 4u, kPleDilation = 3u, kPleEos = 248044u, kIndexHeads = 4u, kIndexBudget = 2048u;
static const uint32_t kIndexDim = SPARK_QWEN38_FLASH_STAGE_INDEX_DIM, kIndexWidth = 5u * SPARK_QWEN38_FLASH_STAGE_INDEX_DIM;
static const uint32_t kIndexBlocks = 2048u / QD_INDEX_RATIO, kIndexExpanded = (2048u / QD_INDEX_RATIO) * QD_INDEX_RATIO + QD_INDEX_RATIO - 1u;
static const uint32_t kDenseIndexPositions = (2048u / QD_INDEX_RATIO + 1u) * QD_INDEX_RATIO - 1u;
static const float kRopeTheta = 10000000.0f;

typedef struct QdVariant
{
	const char *tag;
	uint32_t tp_degree, hidden, layers, vocab, gdn_value_heads, heads, kv_heads, rank_heads, moe, experts, local_experts;
	uint32_t top_k, moe_inter, expert_bf16, gdn_sigmoid_gate, rope_rounded_terms, tied_head, streams, hc_low_rank, ple, ple_head_dim, indexer;
} QdVariant;

typedef struct QdHyper { SparkTensor norm, down, up, inject; } QdHyper;
typedef struct QdPleWeights { SparkTensor key, value, norm_key, norm_query, norm_conv, conv, multipliers, primes, offsets, table, table_scale; uint64_t table_rows; } QdPleWeights;
typedef struct QdFrame { SparkDeviceFrame base; uint32_t sparse; } QdFrame;
typedef struct QdTensorSpec { const char *name, *kind; uint64_t bytes; SparkTensor *out; } QdTensorSpec;

typedef struct QdLayer
{
	SparkTensor input_norm, post_norm, router, shared_gate, shared_gate_up, shared_down, index_qk, index_q_norm, index_k_norm;
	SparkDeviceFfnWeights ffn;
	SparkDeviceGatedDeltaWeights delta;
	SparkDeviceAttentionWeights attention;
	QdHyper hyper[2];
	SparkDeviceExpertMatrix gate, up, down;
	uint32_t recurrent_index, kv_index;
} QdLayer;

typedef struct QdState
{
	SparkDeviceStageBase base;
	const QdVariant *v;
	SparkDeviceGatedDeltaShape delta_shape;
	SparkDeviceAttentionShape attention_shape;
	SparkDeviceGatedDeltaScratch delta;
	SparkDeviceAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceAttentionRope rope;
	SparkDeviceExpertsScratch experts;
	SparkIndexerShape index_shape, index_store_shape;
	SparkHeadRopeParams index_query_rope, index_key_rope;
	QdHyper final_hyper;
	QdPleWeights ple;
	QdLayer layers[QD_MAX_LAYERS];
	uint32_t ffn, fp8, shared_rows, index_score_stride;
	SparkTensor normed, partial, residual, hc_normed, hc_low, hc_up, hc_inject, router_logits, shared_gate_up, shared_act, shared_out, shared_logit;
	SparkTensor ple_ids, ple_embed, ple_key, ple_value, ple_query, ple_gated, ple_conv_in, ple_conv_out, ple_keep;
	SparkTensor index_qk, index_query, index_pooled, index_store, index_rope, index_last, index_scores, index_selected, index_expanded, index_keep;
} QdState;

static bool QdIsAttn(uint32_t index) { return index % kPeriod == kPhase; }
static uint32_t QdAttnLayers(const QdVariant *v) { return v->layers / kPeriod; }
static uint32_t QdGdnLayers(const QdVariant *v) { return v->layers - QdAttnLayers(v); }
static bool QdIsHyper(const QdVariant *v) { return v->streams > 1u; }
static uint32_t QdResidual(const QdVariant *v) { return v->streams * v->hidden; }
static void QdPreInit(void *raw, const void *variant) { ((QdState *)raw)->v = (const QdVariant *)variant; }
static uint32_t QdTreeVerify(const void *raw) { const QdVariant *v = ((const QdState *)raw)->v; return v->ple == 0u && v->indexer == 0u ? 1u : 0u; }
static uint32_t QdMixWidth(const QdState *s) { return (uint32_t)SparkDeviceStageMax(SparkDeviceGatedDeltaMix(&s->delta_shape), SparkDeviceAttentionFusedWidth(&s->attention_shape)); }
static uint32_t QdGatedWidth(const QdState *s) { return (uint32_t)SparkDeviceStageMax(SparkDeviceGatedDeltaValues(&s->delta_shape), SparkDeviceAttentionQueryWidth(&s->attention_shape)); }
static SparkHyperParams QdHyperShape(uint32_t rows, uint32_t streams, uint32_t width) { return (SparkHyperParams){ .rows = rows, .streams = streams, .width = width, .epsilon = QH_EPSILON }; }
static void QdAfterAllocate(void *raw) { QdState *s = (QdState *)raw; s->attention.qkv = s->delta.mix; s->attention.gated = s->delta.gated; }
static SparkStatus QdAfterReserve(void *raw, const SparkStageRunnerModelOpen *r) { (void)r; SparkDeviceAttentionRopePrepare(&((QdState *)raw)->attention_shape, &((QdState *)raw)->rope); return SPARK_STATUS_OK; }
static SparkTensor QdIndexKeep(const QdState *s, uint32_t kv) { const uint64_t b = (uint64_t)s->base.stage.verify_rows * kIndexWidth * 2u; return SparkTensorSlice(s->index_keep, (uint64_t)kv * b, b); }

static void QdIndexRope(SparkHeadRopeParams *p, uint32_t heads, uint32_t in_s, uint32_t out_s)
{
	*p = (SparkHeadRopeParams){ .heads = heads, .head_dimension = kIndexDim, .input_stride = in_s, .input_head_stride = kIndexDim,
		.output_stride = out_s, .rope_dimension = kRopeDim, .epsilon = QH_EPSILON, .has_weight = 1u, .rope_rounding = SPARK_ROPE_ROUNDING_FP32, .scale = 1.0f };
	for ( uint32_t i = 0u; i < kRopeDim / 2u; i++ ) p->inverse_frequency[i] = (float)(1.0 / pow((double)kRopeTheta, (double)(2u * i) / (double)kRopeDim));
}

static void QdShapes(void *raw)
{
	QdState *state = (QdState *)raw;
	const QdVariant *v = state->v;
	state->base.shape = (SparkDeviceStageShape){ .tag = v->tag, .hidden = v->hidden, .vocab = v->vocab, .layers = v->layers,
		.kv_layers = QdAttnLayers(v), .index_layers = v->indexer != 0u ? QdAttnLayers(v) : 0u,
		.index_page_bytes = v->indexer != 0u ? (uint64_t)(SPARK_DEVICE_RUNNER_PAGE_SLOTS / QD_INDEX_RATIO) * kIndexDim * 2u : 0u,
		.kv_heads = v->kv_heads, .kv_head_dimension = kHeadDim, .pack_alignment = QH_PACK_ALIGNMENT, .epsilon = QH_EPSILON,
		.projection = SPARK_PROJECTION_ROW_TILES, .prenormed_head = QdIsHyper(v) ? 1u : 0u, .tied_head = v->tied_head };
	state->delta_shape = (SparkDeviceGatedDeltaShape){ .key_heads = kGdnKeyHeads / v->tp_degree, .value_heads = v->gdn_value_heads / v->tp_degree,
		.key_dimension = QH_KEY_DIM, .value_dimension = QH_VALUE_DIM, .conv_taps = QH_CONV, .epsilon = QH_EPSILON, .sigmoid_gate = v->gdn_sigmoid_gate };
	state->attention_shape = (SparkDeviceAttentionShape){ .heads = v->heads, .kv_heads = v->kv_heads, .head_dimension = kHeadDim,
		.rope_dimension = kRopeDim, .rope_theta = kRopeTheta, .rope_rounding = v->rope_rounded_terms != 0u ? SPARK_ROPE_ROUNDING_TERMS : SPARK_ROPE_ROUNDING_FP32,
		.epsilon = QH_EPSILON, .scale = (float)(1.0 / sqrt((double)kHeadDim)), .output_gate = SPARK_ATTENTION_GATE_SIGMOID_BF16 };
	if ( v->indexer == 0u ) return;
	state->index_shape = (SparkIndexerShape){ .heads = kIndexHeads, .head_dimension = kIndexDim, .key_norm = SPARK_INDEXER_NORM_RMS,
		.key_norm_epsilon = QH_EPSILON, .score_scale = (float)(1.0 / sqrt((double)kIndexDim)), .topk = kIndexBlocks, .key_ratio = QD_INDEX_RATIO,
		.query_stride = kIndexHeads * kIndexDim, .weight_f32 = 1u, .weight_shared = 1u, .heads_in_order = 1u, .key_stride = kIndexWidth };
	state->index_store_shape = state->index_shape;
	state->index_store_shape.key_stride = kIndexDim;
	QdIndexRope(&state->index_query_rope, kIndexHeads, kIndexWidth, kIndexHeads * kIndexDim);
	QdIndexRope(&state->index_key_rope, 1u, kIndexDim, kIndexDim);
}

static uint32_t QdScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	QdState *state = (QdState *)raw;
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const bool hyper = QdIsHyper(v), ple = v->ple != 0u, idx = v->indexer != 0u;
	const uint64_t rows = s->max_rows, hidden = v->hidden, res_w = QdResidual(v), residual = hyper ? rows * res_w * 2u : 0u, ple_b = ple ? residual : 0u;
	const SparkDeviceGatedDeltaShape *d = &state->delta_shape;
	const SparkDeviceAttentionShape *a = &state->attention_shape;
	const uint64_t records = SparkDeviceStageMax(SparkOpsAttentionScratchBytes(s->max_rows, a->heads / v->tp_degree, a->head_dimension, s->max_positions),
		idx ? SparkIndexerAttentionScratchBytes(s->max_rows, a->heads / v->tp_degree, a->head_dimension, kIndexExpanded) : 0u);
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial }, { rows * QdMixWidth(state) * 2u, &state->delta.mix },
		{ rows * SparkDeviceGatedDeltaGates(d) * 2u, &state->delta.gates }, { SparkOpsDeltaScratchBytes(s->max_rows, d->key_heads, d->value_heads, d->key_dimension), &state->delta.delta },
		{ rows * SparkDeviceGatedDeltaValues(d) * 2u, &state->delta.core }, { rows * QdGatedWidth(state) * 2u, &state->delta.gated },
		{ rows * SparkDeviceAttentionQueryWidth(a) * 2u, &state->attention.query }, { rows * SparkDeviceAttentionKvWidth(a) * 2u, &state->attention.key },
		{ records, &state->attention.records }, { rows * 2u * state->ffn * 2u, &state->ffn_scratch.gate_up }, { rows * state->ffn * 2u, &state->ffn_scratch.act },
		{ SparkDeviceGatedDeltaKeepBytes(d, s->verify_rows, QdGdnLayers(v)), &state->delta.keep }, { ple ? 0u : SparkDeviceGatedDeltaSnapshotBytes(d), &state->delta.snapshots },
		{ state->fp8 != 0u ? SparkDeviceStageMax(SparkDeviceStageMax(2u * (uint64_t)state->ffn, QdMixWidth(state)), SparkDeviceStageMax(QdGatedWidth(state), state->ffn)) * hidden * 2u : 0u, &s->dequant },
		{ residual, &state->residual }, { residual, &state->hc_normed }, { hyper ? rows * v->hc_low_rank * 2u : 0u, &state->hc_low },
		{ residual, &state->hc_up }, { hyper ? rows * v->streams * sizeof(float) : 0u, &state->hc_inject },
		{ v->moe != 0u ? rows * v->experts * 2u : 0u, &state->router_logits }, { rows * 2u * state->shared_rows * 2u, &state->shared_gate_up },
		{ rows * state->shared_rows * 2u, &state->shared_act }, { v->moe != 0u ? rows * hidden * 2u : 0u, &state->shared_out }, { v->moe != 0u ? rows * 2u : 0u, &state->shared_logit },
		{ ple ? rows * kPleColumns * sizeof(int64_t) : 0u, &state->ple_ids }, { ple ? rows * kPleColumns * v->ple_head_dim * 2u : 0u, &state->ple_embed },
		{ ple_b, &state->ple_key }, { ple ? rows * hidden * 2u : 0u, &state->ple_value }, { ple_b, &state->ple_query }, { ple_b, &state->ple_gated },
		{ ple_b, &state->ple_conv_in }, { ple_b, &state->ple_conv_out }, { ple ? (uint64_t)s->verify_rows * res_w * 2u : 0u, &state->ple_keep },
		{ v->tp_degree > 1u ? rows * SparkDeviceAttentionFusedWidth(a) / v->tp_degree * 2u : 0u, &state->attention.qkv_local },
		{ v->tp_degree > 1u ? rows * SparkDeviceAttentionFusedWidth(a) * 2u : 0u, &state->attention.qkv_gathered },
		{ idx ? rows * kIndexWidth * 2u : 0u, &state->index_qk }, { idx ? rows * kIndexHeads * kIndexDim * 2u : 0u, &state->index_query },
		{ idx ? rows * kIndexDim * 2u : 0u, &state->index_pooled }, { idx ? rows * sizeof(uint32_t) : 0u, &state->index_store },
		{ idx ? rows * sizeof(uint32_t) : 0u, &state->index_rope }, { idx ? rows * sizeof(uint32_t) : 0u, &state->index_last },
		{ idx ? SparkIndexerScoreBytes(s->max_rows, state->index_score_stride) : 0u, &state->index_scores }, { idx ? SparkIndexerSelectedBytes(s->max_rows, kIndexBlocks) : 0u, &state->index_selected },
		{ idx ? SparkIndexerSelectedBytes(s->max_rows, kIndexExpanded) : 0u, &state->index_expanded }, { idx ? (uint64_t)s->verify_rows * kIndexWidth * 2u * QdAttnLayers(v) : 0u, &state->index_keep }
	};
	uint32_t count = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan);
	return v->moe != 0u ? SparkDeviceStageAppendRoutedScratch(&state->experts, rows * v->top_k, v->moe_inter, hidden, slices, count) : count;
}

static uint32_t QdRecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	const QdState *s = (const QdState *)raw;
	const QdVariant *v = s->v;
	pools[0] = (SparkDeviceStageRecurrentPlan){ QdGdnLayers(v), SparkDeviceGatedDeltaStateBytes(&s->delta_shape) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ QdGdnLayers(v), SparkDeviceGatedDeltaWindowBytes(&s->delta_shape) };
	pools[2] = (SparkDeviceStageRecurrentPlan){ 1u, (uint64_t)QdResidual(v) * SPARK_CONV_SPAN(kPleConv, kPleDilation) * 2u };
	pools[3] = (SparkDeviceStageRecurrentPlan){ 1u, kPleHistory * sizeof(int32_t) };
	pools[4] = (SparkDeviceStageRecurrentPlan){ QdAttnLayers(v), v->indexer != 0u ? SparkIndexerPoolWindowBytes(&s->index_shape) : 0u };
	return v->indexer != 0u ? 5u : v->ple != 0u ? 4u : SPARK_DEVICE_GATED_DELTA_POOLS;
}

static SparkStatus QdConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	QdState *state = (QdState *)raw;
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const SparkDeviceStageConfigValue config[] = { { "hidden", v->hidden }, { "layers", v->layers }, { "vocab_rows", SparkCeilDivU32(v->vocab, v->tp_degree) } };
	const SparkDeviceStageConfigValue moe[] = { { "experts", v->experts }, { "local_experts", v->local_experts }, { "top_k", v->top_k }, { "moe_inter", v->moe_inter } };
	const SparkDeviceStageConfigValue hyper[] = { { "hc_streams", v->streams }, { "hc_lowrank", v->hc_low_rank }, { "index_heads", kIndexHeads },
		{ "index_dim", kIndexDim }, { "index_budget", kIndexBudget }, { "index_ratio", QD_INDEX_RATIO }, { "ple_table_first", 0u } };
	const SparkDeviceStageConfigValue windows[] = { { "attn_rank_heads", 0u } };
	SparkStatus status = SPARK_STATUS_OK;
	(void)request;
	if ( v->moe != 0u )
	{
		if ( SparkNamedPackConfigU32(&s->pack, "shared_rows", &state->shared_rows) != SPARK_STATUS_OK )
			status = SparkDeviceStageRefuse(s, SPARK_STATUS_PARSE_ERROR, "the pack configuration lacks shared_rows");
		SPARK_TRY(status, SparkDeviceStageExpectConfig(s, moe, QD_COUNT(moe)));
	}
	else
	{
		SparkNamedPackEntry entry;
		if ( SparkNamedPackConfigU32(&s->pack, "ffn_rows", &state->ffn) != SPARK_STATUS_OK )
			status = SparkDeviceStageRefuse(s, SPARK_STATUS_PARSE_ERROR, "the pack configuration lacks ffn_rows");
		else state->fp8 = SparkNamedPackEntryLoad(&s->pack, "layers.0.ffn_gate_up", &entry) == SPARK_STATUS_OK && strcmp(entry.kind, "fp8_e4m3") == 0 ? 1u : 0u;
	}
	if ( QdIsHyper(v) ) SPARK_TRY(status, SparkDeviceStageExpectConfig(s, hyper, QD_COUNT(hyper)));
	if ( v->rank_heads != 0u && v->tp_degree > 1u ) SPARK_TRY(status, SparkDeviceStageExpectConfig(s, windows, QD_COUNT(windows)));
	SPARK_TRY(status, SparkDeviceStageExpectConfig(s, config, QD_COUNT(config)));
	if ( v->indexer != 0u && status == SPARK_STATUS_OK ) state->index_score_stride = SparkIndexerScoreStride(s->max_positions / QD_INDEX_RATIO);
	return status;
}

static SparkStatus QdBindTensors(SparkDeviceStage *s, const SparkStageRunnerDeviceWeights *w, uint32_t layer, const QdTensorSpec *items, uint32_t count)
{
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < count && status == SPARK_STATUS_OK; i++ )
		status = SparkDeviceStageLayerTensor(s, w, layer, items[i].name, items[i].kind, items[i].bytes, items[i].out);
	return status;
}

static SparkStatus QdBindHyper(QdState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index, const char *prefix, uint32_t inject, QdHyper *bound)
{
	const QdVariant *v = state->v;
	const uint64_t width = QdResidual(v);
	const QdTensorSpec items[] = {
		{ "norm", "f32", width * sizeof(float), &bound->norm }, { "down", "bf16", (uint64_t)v->hc_low_rank * width * 2u, &bound->down },
		{ "up", "bf16", width * v->hc_low_rank * 2u, &bound->up }, { "inject", "bf16", (uint64_t)v->streams * width * 2u, &bound->inject }
	};
	char name[64];
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < (inject != 0u ? 4u : 3u) && status == SPARK_STATUS_OK; i++ )
	{
		if ( index == v->layers ) snprintf(name, sizeof(name), "%s%s", prefix, items[i].name);
		else snprintf(name, sizeof(name), "layers.%u.%s%s", index, prefix, items[i].name);
		status = SparkDeviceStageTensor(&state->base.stage, weights, name, items[i].kind, items[i].bytes, items[i].out);
	}
	return status;
}

static SparkStatus QdBindNvfp4(QdState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index, const char *name, uint64_t rows,
	uint64_t columns, SparkDeviceExpertMatrix *bound)
{
	const QdVariant *v = state->v;
	const uint64_t experts = v->local_experts, plane = experts * rows * (columns / SPARK_NVFP4_GROUP);
	char scale_name[64];
	SparkTensor scale;
	SparkStatus status = SparkDeviceStageLayerTensor(&state->base.stage, weights, index, name, "nvfp4_e2m1", experts * rows * (columns / 2u), &bound->values);
	bound->codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	snprintf(scale_name, sizeof(scale_name), "%s.scale", name);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(&state->base.stage, weights, index, scale_name, "ue4m3_f32_global", experts * sizeof(float) + plane, &scale));
	if ( status != SPARK_STATUS_OK ) return status;
	bound->global = SparkTensorSlice(scale, 0u, experts * sizeof(float));
	bound->scale = SparkTensorSlice(scale, experts * sizeof(float), plane);
	SparkDeviceStageNoteRouted(&state->base.stage, bound->values.bytes + scale.bytes, v->local_experts, v->top_k);
	return status;
}

static SparkStatus QdBindBf16Expert(QdState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index, const char *name, uint64_t rows,
	uint64_t columns, SparkDeviceExpertMatrix *bound)
{
	const QdVariant *v = state->v;
	SparkStatus status = SparkDeviceStageLayerTensor(&state->base.stage, weights, index, name, "bf16", (uint64_t)v->local_experts * rows * columns * 2u, &bound->values);
	bound->codec = SPARK_WEIGHT_CODEC_BF16;
	if ( status == SPARK_STATUS_OK ) SparkDeviceStageNoteRouted(&state->base.stage, bound->values.bytes, v->local_experts, v->top_k);
	return status;
}

static SparkStatus QdBindExpert(QdState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index, const char *name, uint64_t rows,
	uint64_t columns, SparkDeviceExpertMatrix *bound)
{
	SparkDeviceStage *s = &state->base.stage;
	const QdVariant *v = state->v;
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	snprintf(key, sizeof(key), "layers.%u.%s", index, name);
	if ( SparkNamedPackEntryLoad(&s->pack, key, &entry) == SPARK_STATUS_OK && strcmp(entry.kind, "fp8_e4m3") == 0 )
		return SparkDeviceStageBindExpertMatrix(s, weights, index, name, "fp8_e4m3", ".", "f32", SPARK_WEIGHT_CODEC_FP8_E4M3, 0u,
			v->local_experts, v->top_k, (uint64_t)v->local_experts * rows * columns,
			(uint64_t)v->local_experts * rows * ((columns + SPARK_FP8_SCALE_K - 1u) / SPARK_FP8_SCALE_K) * sizeof(float), bound);
	return (v->expert_bf16 != 0u ? QdBindBf16Expert : QdBindNvfp4)(state, weights, index, name, rows, columns, bound);
}

static SparkStatus QdBindMoe(QdState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index, QdLayer *layer)
{
	const QdVariant *v = state->v;
	const uint64_t hidden = v->hidden, shared = state->shared_rows;
	const QdTensorSpec items[] = {
		{ "moe_router", "bf16", (uint64_t)v->experts * hidden * 2u, &layer->router }, { "moe_shared_gate", "bf16", hidden * 2u, &layer->shared_gate },
		{ "moe_shared_gate_up", "bf16", 2u * shared * hidden * 2u, &layer->shared_gate_up }, { "moe_shared_down", "bf16", hidden * shared * 2u, &layer->shared_down }
	};
	SparkStatus status = QdBindTensors(&state->base.stage, weights, index, items, QD_COUNT(items));
	SPARK_TRY(status, QdBindExpert(state, weights, index, "moe_w1", v->moe_inter, hidden, &layer->gate));
	SPARK_TRY(status, QdBindExpert(state, weights, index, "moe_w3", v->moe_inter, hidden, &layer->up));
	SPARK_TRY(status, QdBindExpert(state, weights, index, "moe_w2", hidden, v->moe_inter, &layer->down));
	return status;
}

static SparkStatus QdBindPle(QdState *state, const SparkStageRunnerDeviceWeights *weights)
{
	const QdVariant *v = state->v;
	const uint64_t width = QdResidual(v), hidden = v->hidden;
	QdPleWeights *ple = &state->ple;
	uint64_t offset = 0u, bytes = 0u;
	char name[64];
	snprintf(name, sizeof(name), "layers.%u.ple_table", kPleLayer);
	SparkStatus status = SparkDeviceStageEntry(&state->base.stage, name, "fp8_e4m3", &offset, &bytes, 0);
	ple->table_rows = bytes / v->ple_head_dim;
	const QdTensorSpec items[] = {
		{ "ple_table", "fp8_e4m3", ple->table_rows * v->ple_head_dim, &ple->table }, { "ple_table_scale", "f32", sizeof(float), &ple->table_scale },
		{ "ple_key", "bf16", width * hidden * 2u, &ple->key }, { "ple_value", "bf16", hidden * hidden * 2u, &ple->value },
		{ "ple_norm_key", "f32", width * sizeof(float), &ple->norm_key }, { "ple_norm_query", "f32", width * sizeof(float), &ple->norm_query },
		{ "ple_norm_conv", "f32", width * sizeof(float), &ple->norm_conv }, { "ple_conv", "bf16", width * kPleConv * 2u, &ple->conv },
		{ "ple_multipliers", "i64", (kPleOrders + 1u) * sizeof(int64_t), &ple->multipliers },
		{ "ple_vocab_sizes", "i64", kPleColumns * sizeof(int64_t), &ple->primes }, { "ple_offsets", "i64", kPleColumns * sizeof(int64_t), &ple->offsets }
	};
	SPARK_TRY(status, QdBindTensors(&state->base.stage, weights, kPleLayer, items, QD_COUNT(items)));
	SPARK_TRY(status, QdBindHyper(state, weights, v->layers, "final_hc_", 0u, &state->final_hyper));
	return status;
}

static SparkStatus QdBindLayer(QdState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index)
{
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	QdLayer *layer = &state->layers[index];
	SparkStatus status;
	if ( QdIsHyper(v) )
	{
		status = QdBindHyper(state, weights, index, "attn_hc_", 1u, &layer->hyper[0]);
		SPARK_TRY(status, QdBindHyper(state, weights, index, "mlp_hc_", 1u, &layer->hyper[1]));
	}
	else
	{
		const QdTensorSpec norms[] = { { "input_norm", "f32", (uint64_t)v->hidden * sizeof(float), &layer->input_norm },
			{ "post_norm", "f32", (uint64_t)v->hidden * sizeof(float), &layer->post_norm } };
		status = QdBindTensors(s, weights, index, norms, QD_COUNT(norms));
	}
	SPARK_TRY(status, v->moe != 0u ? QdBindMoe(state, weights, index, layer) : SparkDeviceFfnBind(s, weights, index, state->ffn, &layer->ffn));
	if ( v->indexer != 0u && QdIsAttn(index) )
	{
		const QdTensorSpec idx[] = { { "attn_index_qk", "bf16", (uint64_t)kIndexWidth * v->hidden * 2u, &layer->index_qk },
			{ "attn_index_q_norm", "f32", (uint64_t)kIndexDim * sizeof(float), &layer->index_q_norm },
			{ "attn_index_k_norm", "f32", (uint64_t)kIndexDim * sizeof(float), &layer->index_k_norm } };
		SPARK_TRY(status, QdBindTensors(s, weights, index, idx, QD_COUNT(idx)));
	}
	if ( status != SPARK_STATUS_OK ) return status;
	return QdIsAttn(index) ? SparkDeviceAttentionBind(s, weights, index, &state->attention_shape, &layer->attention) :
		SparkDeviceGatedDeltaBind(s, weights, index, &state->delta_shape, &layer->delta);
}

static SparkStatus QdBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	QdState *state = (QdState *)raw;
	uint32_t recurrent = 0u, attention = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < state->v->layers && status == SPARK_STATUS_OK; i++ )
	{
		status = QdBindLayer(state, weights, i);
		if ( QdIsAttn(i) ) state->layers[i].kv_index = attention++;
		else state->layers[i].recurrent_index = recurrent++;
	}
	if ( state->v->ple != 0u ) SPARK_TRY(status, QdBindPle(state, weights));
	return status;
}

static SparkStatus QdIndexPool(QdState *s, SparkDeviceQueue *q, const SparkOpsSequences *seq, uint32_t kv, uint32_t rows)
{ const uint64_t off = (uint64_t)kIndexHeads * kIndexDim * 2u; return SparkIndexerPoolKeys(s->base.stage.ops, q, SparkDeviceStageRecurrent(&s->base.stage, QD_INDEX_WINDOW_POOL, kv), seq, SparkTensorSlice(s->index_qk, off, s->index_qk.bytes - off), s->index_pooled, &s->index_shape, rows); }

static SparkStatus QdIndex(QdState *state, const QdFrame *frame, const QdLayer *layer)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceOps *ops = s->ops;
	SparkDeviceQueue *q = frame->base.queue;
	const SparkDeviceStepTensors *t = &frame->base.t;
	const uint32_t rows = t->rows;
	SparkIndexerCache cache = SparkDeviceStageIndexCache(s, layer->kv_index);
	const SparkCompressParams blocks = { .rows = rows, .ratio = QD_INDEX_RATIO };
	SparkHeadRopeParams query = state->index_query_rope;
	cache.page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS / QD_INDEX_RATIO;
	query.rows = rows;
	SparkStatus status = SparkDeviceLinear(s, q, state->normed, state->v->hidden, layer->index_qk, state->index_qk, kIndexWidth, rows, state->v->hidden, kIndexWidth);
	if ( t->sequences.commit == 0u ) SPARK_TRY(status, SparkOpsGather(ops, q, state->index_qk, t->row_identity, QdIndexKeep(state, layer->kv_index), rows, kIndexWidth, rows));
	SPARK_TRY(status, QdIndexPool(state, q, &t->sequences, layer->kv_index, rows));
	SPARK_TRY(status, SparkOpsCompressedPositions(ops, q, t->positions, state->index_store, state->index_rope, state->index_last, &blocks));
	SPARK_TRY(status, SparkIndexerStoreKeys(ops, q, &cache, state->index_pooled, &layer->index_k_norm, 0, &state->index_key_rope, t->sequence_of_row, state->index_rope, state->index_store, &state->index_store_shape, rows));
	if ( status != SPARK_STATUS_OK || frame->sparse == 0u ) return status;
	status = SparkOpsHeadRmsNormRope(ops, q, state->index_qk, layer->index_q_norm, t->positions, state->index_query, &query);
	SPARK_TRY(status, SparkIndexerSelect(ops, q, &cache, state->index_query, SparkDeviceStageUnitScale(s), t->sequence_of_row, t->positions, state->index_scores, state->index_selected, &state->index_shape, rows, state->index_score_stride));
	SPARK_TRY(status, SparkIndexerExpandPools(ops, q, state->index_selected, t->positions, state->index_expanded, &state->index_shape, rows, kIndexExpanded));
	return status;
}

static SparkStatus QdMixer(QdState *state, const QdFrame *frame, uint32_t index)
{
	SparkDeviceStage *s = &state->base.stage;
	const QdLayer *layer = &state->layers[index];
	if ( !QdIsAttn(index) ) return SparkDeviceGatedDelta(s, frame->base.queue, &state->delta_shape, &frame->base.t, &layer->delta, layer->recurrent_index, &state->delta, state->normed, state->partial);
	if ( state->v->indexer != 0u )
	{
		const SparkDeviceAttentionSelection sel = { state->index_expanded, kIndexExpanded, 1u };
		const SparkStatus status = QdIndex(state, frame, layer);
		if ( status != SPARK_STATUS_OK ) return status;
		if ( frame->sparse != 0u ) return SparkDeviceAttentionSelected(s, frame->base.queue, &state->attention_shape, &state->rope, &frame->base.t, &layer->attention, layer->kv_index, &state->attention, &sel, state->normed, state->partial);
	}
	return SparkDeviceAttention(s, frame->base.queue, &state->attention_shape, &state->rope, &frame->base.t, &layer->attention, layer->kv_index, &state->attention, state->normed, state->partial);
}

static SparkStatus QdHyperMix(QdState *state, const QdFrame *frame, const QdHyper *w, SparkTensor mixed, uint32_t inject)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->base.queue;
	const QdVariant *v = state->v;
	const uint32_t rows = frame->base.t.rows, res = QdResidual(v);
	const SparkHyperParams streams = QdHyperShape(rows, v->streams, v->hidden);
	SparkHyperParams low = QdHyperShape(rows, 1u, v->hc_low_rank);
	low.divisor = (float)v->streams;
	SparkStatus status = SparkOpsGroupRmsNorm(s->ops, q, state->residual, w->norm, state->hc_normed, &streams);
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->hc_normed, res, w->down, state->hc_low, v->hc_low_rank, rows, res, v->hc_low_rank));
	SPARK_TRY(status, SparkOpsHyperGate(s->ops, q, state->hc_low, &low));
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->hc_low, v->hc_low_rank, w->up, state->hc_up, res, rows, v->hc_low_rank, res));
	SPARK_TRY(status, SparkOpsHyperMix(s->ops, q, state->hc_up, state->hc_normed, mixed, &streams));
	if ( inject != 0u ) SPARK_TRY(status, SparkOpsHyperInjectWeights(s->ops, q, state->hc_normed, w->inject, state->hc_inject, &streams));
	return status;
}

static SparkNgramParams QdNgramShape(const QdState *s, uint32_t rows, const SparkOpsSequences *seq)
{ return (SparkNgramParams){ .rows = rows, .sequences = seq->sequences, .orders = kPleOrders, .heads = kPleHeads, .pad_token = (int32_t)kPleEos, .block_token = (int32_t)kPleEos, .block_from = 1u, .history_stride = kPleHistory, .head_dimension = s->v->ple_head_dim, .commit = seq->commit, .table_rows = s->ple.table_rows }; }

static SparkConvParams QdPleConvShape(const QdVariant *v, const SparkOpsSequences *seq)
{ return (SparkConvParams){ .channels = QdResidual(v), .row_stride = QdResidual(v), .sequences = seq->sequences, .kernel_taps = kPleConv, .dilation = kPleDilation, .commit = seq->commit }; }

static SparkStatus QdPle(QdState *state, const QdFrame *frame)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceOps *ops = s->ops;
	SparkDeviceQueue *q = frame->base.queue;
	const SparkDeviceStepTensors *t = &frame->base.t;
	const QdVariant *v = state->v;
	const QdPleWeights *ple = &state->ple;
	const uint32_t rows = t->rows, residual = QdResidual(v);
	const SparkHyperParams streams = QdHyperShape(rows, v->streams, v->hidden);
	const SparkNgramParams ngram = QdNgramShape(state, rows, &t->sequences);
	const SparkConvParams conv = QdPleConvShape(v, &t->sequences);
	const SparkTensor history = SparkDeviceStageRecurrent(s, QD_PLE_HISTORY_POOL, 0u);
	SparkStatus status = SparkOpsNgramHash(ops, q, t->token_ids, t->positions, &t->sequences, history, ple->multipliers, ple->primes, ple->offsets, state->ple_ids, &ngram);
	SPARK_TRY(status, SparkOpsNgramGatherFp8(ops, q, state->ple_ids, ple->table, ple->table_scale, state->ple_embed, &ngram));
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->ple_embed, v->hidden, ple->key, state->ple_key, residual, rows, v->hidden, residual));
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->ple_embed, v->hidden, ple->value, state->ple_value, v->hidden, rows, v->hidden, v->hidden));
	SPARK_TRY(status, SparkOpsGroupRmsNorm(ops, q, state->ple_key, ple->norm_key, state->ple_key, &streams));
	SPARK_TRY(status, SparkOpsGroupRmsNorm(ops, q, state->residual, ple->norm_query, state->ple_query, &streams));
	SPARK_TRY(status, SparkOpsHyperKeyGate(ops, q, state->ple_key, state->ple_query, state->ple_value, state->ple_gated, &streams));
	SPARK_TRY(status, SparkOpsGroupRmsNorm(ops, q, state->ple_gated, ple->norm_conv, state->ple_conv_in, &streams));
	if ( t->sequences.commit == 0u ) SPARK_TRY(status, SparkOpsGather(ops, q, state->ple_conv_in, t->row_identity, state->ple_keep, rows, residual, rows));
	SPARK_TRY(status, SparkOpsCausalConv(ops, q, SparkDeviceStageRecurrent(s, kPleWindowPool, 0u), &t->sequences, state->ple_conv_in, ple->conv, state->ple_conv_out, &conv));
	SPARK_TRY(status, SparkOpsHyperAdd(ops, q, state->residual, state->ple_gated, state->ple_conv_out, &streams));
	SPARK_TRY(status, SparkOpsNgramHistory(ops, q, t->token_ids, 0, &t->sequences, history, &ngram));
	return status;
}

static SparkStatus QdMoe(QdState *state, const QdFrame *frame, const QdLayer *layer)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceOps *ops = s->ops;
	SparkDeviceQueue *q = frame->base.queue;
	const QdVariant *v = state->v;
	const uint32_t rows = frame->base.t.rows, hidden = v->hidden, shared = state->shared_rows;
	const SparkDeviceRoutedFfnShape ffn = { v->local_experts, v->top_k, v->moe_inter, SPARK_GATED_SILU, 1u, 0.0f, 0.0f, 0u };
	SparkRouteParams route = { .rows = rows, .experts = v->experts, .top_k = v->top_k, .width = hidden, .logit_stride = v->experts };
	const SparkSiluMulParams act = { .rows = rows, .dimension = shared, .input_stride = 2u * shared, .output_stride = shared };
	SparkStatus status = SparkDeviceLinear(s, q, state->normed, hidden, layer->router, state->router_logits, v->experts, rows, hidden, v->experts);
	SPARK_TRY(status, SparkOpsRouteTopk(ops, q, state->router_logits, SparkDeviceStageUnitScale(s), 0, state->experts.experts, state->experts.weights, &route));
	if ( v->tp_degree > 1u )
	{
		route.local_experts = v->local_experts;
		route.first_expert = s->tp_rank * v->local_experts;
		SPARK_TRY(status, SparkOpsRouteLocal(ops, q, state->experts.experts, &route));
	}
	SPARK_TRY(status, SparkDeviceRoutedFfn(s, q, &ffn, rows, &layer->gate, &layer->up, &layer->down, &state->experts, state->normed));
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->normed, hidden, layer->shared_gate_up, state->shared_gate_up, 2u * shared, rows, hidden, 2u * shared));
	SPARK_TRY(status, SparkOpsGatedMul(ops, q, state->shared_gate_up, state->shared_act, &act, SPARK_GATED_SILU));
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->shared_act, shared, layer->shared_down, state->shared_out, hidden, rows, shared, hidden));
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->normed, hidden, layer->shared_gate, state->shared_logit, 1u, rows, hidden, 1u));
	route.logit_stride = 1u;
	SPARK_TRY(status, SparkOpsSigmoidGateRows(ops, q, state->shared_out, state->shared_logit, &route));
	SPARK_TRY(status, SparkOpsRouteCombineShared(ops, q, state->experts.out, state->shared_out, state->partial, &route));
	return status;
}

static SparkStatus QdFfn(QdState *s, const QdFrame *f, const QdLayer *l)
{ return s->v->moe != 0u ? QdMoe(s, f, l) : SparkDeviceGatedFfn(&s->base.stage, f->base.queue, s->ffn, SPARK_GATED_SILU, 0.0f, &f->base.t, &l->ffn, &s->ffn_scratch, s->normed, s->partial); }

static SparkStatus QdBegin(QdState *state, const SparkStageRunnerStep *step, void *queue, QdFrame *frame)
{
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame->base);
	if ( status == SPARK_STATUS_OK && v->moe != 0u && frame->base.t.route_override_width != 0u ) return SparkDeviceStageRefuse(s, SPARK_STATUS_UNSUPPORTED, "route overrides are not built for these experts");
	if ( status == SPARK_STATUS_OK && v->ple != 0u && frame->base.t.token_ids.bytes == 0u ) return SparkDeviceStageRefuse(s, SPARK_STATUS_INVALID_ARGUMENT, "the n-gram embedding needs the step's token ids");
	if ( status == SPARK_STATUS_OK && v->ple != 0u && frame->base.t.tree != 0u ) return SparkDeviceStageRefuse(s, SPARK_STATUS_UNSUPPORTED, "the n-gram embedding hashes chains of rows; tree frames are refused");
	if ( status == SPARK_STATUS_OK && v->indexer != 0u && frame->base.t.tree != 0u )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_UNSUPPORTED, "index keys pool at logical positions and a kept tree path does not store them again; tree frames are refused");
	frame->sparse = 0u;
	for ( uint32_t row = 0u; v->indexer != 0u && status == SPARK_STATUS_OK && row < frame->base.t.rows; row++ )
		if ( frame->base.t.host_positions[row] >= kDenseIndexPositions ) frame->sparse = 1u;
	if ( QdIsHyper(v) )
	{
		const SparkHyperParams streams = QdHyperShape(frame->base.t.rows, v->streams, v->hidden);
		SPARK_TRY(status, SparkOpsHyperExpand(s->ops, frame->base.queue, frame->base.t.hidden, state->residual, &streams));
	}
	return status;
}

static SparkStatus QdHyperLayer(QdState *state, const QdFrame *frame, uint32_t index)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->base.queue;
	const QdVariant *v = state->v;
	const QdLayer *layer = &state->layers[index];
	const SparkHyperParams streams = QdHyperShape(frame->base.t.rows, v->streams, v->hidden);
	SparkStatus status = v->ple != 0u && index == kPleLayer ? QdPle(state, frame) : SPARK_STATUS_OK;
	for ( uint32_t part = 0u; part < 2u && status == SPARK_STATUS_OK; ++part )
	{
		status = QdHyperMix(state, frame, &layer->hyper[part], state->normed, 1u);
		SPARK_TRY(status, part == 1u ? QdFfn(state, frame, layer) : QdMixer(state, frame, index));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, q, state->partial, frame->base.t.rows));
		SPARK_TRY(status, SparkOpsHyperInject(s->ops, q, state->residual, state->partial, state->hc_inject, &streams));
	}
	if ( status != SPARK_STATUS_OK ) return status;
	SparkDeviceStageLayerDone(s, index);
	return SparkDeviceStageDumpRows(s, q, &frame->base.t, state->residual, QdResidual(v), index);
}

static SparkStatus QdPlainLayer(QdState *state, const QdFrame *frame, uint32_t index)
{
	SparkDeviceStage *s = &state->base.stage;
	const QdLayer *layer = &state->layers[index];
	SparkStatus status = index == 0u ? SparkDeviceStageRmsNorm(s, &frame->base, layer->input_norm, state->normed) :
		SparkDeviceStageAddRmsNorm(s, &frame->base, state->partial, layer->input_norm, state->normed);
	SPARK_TRY(status, QdMixer(state, frame, index));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->base.queue, state->partial, frame->base.t.rows));
	SPARK_TRY(status, SparkDeviceStageAddRmsNorm(s, &frame->base, state->partial, layer->post_norm, state->normed));
	SPARK_TRY(status, QdFfn(state, frame, layer));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->base.queue, state->partial, frame->base.t.rows));
	SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame->base, index));
	return status;
}

static SparkStatus QdStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	QdState *state = (QdState *)model;
	const bool hyper = QdIsHyper(state->v);
	QdFrame frame;
	SparkStatus status = QdBegin(state, step, queue, &frame);
	for ( uint32_t i = 0u; i < state->v->layers && status == SPARK_STATUS_OK; ++i )
		status = hyper ? QdHyperLayer(state, &frame, i) : QdPlainLayer(state, &frame, i);
	if ( status != SPARK_STATUS_OK ) return status;
	return hyper ? QdHyperMix(state, &frame, &state->final_hyper, frame.base.t.hidden, 0u) : SparkDeviceStageAddRows(&state->base.stage, &frame.base, state->partial);
}

static SparkStatus QdKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *queue)
{
	QdState *state = (QdState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = (SparkDeviceQueue *)queue;
	const QdVariant *v = state->v;
	SparkDeviceKeepTensors keep;
	SparkDeviceStepTensors frame;
	SparkStatus status = v->ple != 0u ? SparkDeviceStageStepTables(s, step, &frame) : SPARK_STATUS_OK;
	SPARK_TRY(status, SparkDeviceStageKeepTables(s, step, kept, &keep));
	for ( uint32_t i = 0u; i < v->layers && status == SPARK_STATUS_OK; i++ )
		if ( !QdIsAttn(i) ) status = SparkDeviceGatedDeltaKeep(s, q, &state->delta_shape, &keep, &state->layers[i].delta, state->layers[i].recurrent_index, &state->delta);
	if ( v->ple != 0u && keep.rows != 0u && status == SPARK_STATUS_OK )
	{
		const SparkNgramParams ngram = QdNgramShape(state, keep.rows, &keep.sequences);
		const SparkConvParams conv = QdPleConvShape(v, &keep.sequences);
		status = SparkOpsGather(s->ops, q, state->ple_keep, keep.kept_rows, state->ple_conv_in, keep.rows, QdResidual(v), keep.frame_rows);
		SPARK_TRY(status, SparkOpsCausalConv(s->ops, q, SparkDeviceStageRecurrent(s, kPleWindowPool, 0u), &keep.sequences, state->ple_conv_in, state->ple.conv, state->ple_conv_out, &conv));
		SPARK_TRY(status, SparkOpsNgramHistory(s->ops, q, frame.token_ids, &keep.kept_rows, &keep.sequences, SparkDeviceStageRecurrent(s, QD_PLE_HISTORY_POOL, 0u), &ngram));
	}
	for ( uint32_t kv = 0u; v->indexer != 0u && kv < QdAttnLayers(v) && status == SPARK_STATUS_OK && keep.rows != 0u; kv++ )
	{
		status = SparkOpsGather(s->ops, q, QdIndexKeep(state, kv), keep.kept_rows, state->index_qk, keep.rows, kIndexWidth, keep.frame_rows);
		SPARK_TRY(status, QdIndexPool(state, q, &keep.sequences, kv, keep.rows));
	}
	if ( step->tree != 0u ) SPARK_TRY(status, SparkDeviceStageKeepRelocate(s, q, step, &keep));
	return status;
}

static const SparkDeviceStageSpec qd_spec = { sizeof(QdState), 0u, QdPreInit, QdShapes, QdConfigure, QdRecurrentPools, QdScratchSlices, QdAfterReserve, QdBindWeights, QdAfterAllocate, QdTreeVerify };
static SparkStatus QdBindDevice(void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g) { return SparkDeviceStageModelBindDevice(&qd_spec, m, w, g); }

#define QD_DENSE_VARIANT(tag_s, tp, hidden_v, layers_v, gdn_v_heads, heads_v, kv_heads_v, tied_v) \
	{ (tag_s), (tp), (hidden_v), (layers_v), 248320u, (gdn_v_heads), (heads_v), (kv_heads_v), 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, (tied_v), 1u, 0u, 0u, 0u, 0u }
#define QD_FLASH_VARIANT(tp) \
	{ "sparkpipe_qwen38_flash_device", (tp), SPARK_QWEN38_FLASH_STAGE_HIDDEN, SPARK_QWEN38_FLASH_STAGE_LAYERS, 248320u, 48u, 24u, SPARK_QWEN38_FLASH_STAGE_KV_HEADS, 0u, 1u, 512u, 512u / (tp), 10u, 640u, 0u, 1u, 0u, 0u, 4u, 320u, 1u, 160u, 1u }
#define QD_MAX_VARIANT(tp) \
	{ "sparkpipe_qwen38_max_device", (tp), SPARK_QWEN38_MAX_STAGE_HIDDEN, SPARK_QWEN38_MAX_STAGE_LAYERS, 248320u, 128u, 64u, SPARK_QWEN38_MAX_STAGE_KV_HEADS, 1u, 1u, 512u, 512u / (tp), 10u, 2048u, 0u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u }
#define QD_INTERN_S2_VARIANT(tp) \
	{ "sparkpipe_intern_s2_397b_device", (tp), 4096u, 60u, 251392u, 64u, 32u, 2u, 0u, 1u, 512u, 512u / (tp), 10u, 1024u, 1u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u }
#define QD_QWEN4_35B_VARIANT(tp) \
	{ "sparkpipe_qwen4_35b_device", (tp), 2048u, 40u, 248320u, 32u, 16u, 2u, 0u, 1u, 256u, 256u / (tp), 8u, 512u, 0u, 1u, 0u, 0u, 4u, 256u, 1u, 128u, 1u }
#define QD_EXPORT(fn, id, tag_s, name_s, var_ptr) \
	SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP(Qd, id, 1, tag_s, name_s, &qd_spec, var_ptr, SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice) \
	const SparkStageRunnerModelInterface *fn(void) { return Qd_##id##_tp1_Interface(); }

static const QdVariant qd_27b[4] = {
	QD_DENSE_VARIANT("sparkpipe_qwen38_27b_device", 1u, SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u),
	QD_DENSE_VARIANT("sparkpipe_qwen38_27b_device", 2u, SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u),
	QD_DENSE_VARIANT("sparkpipe_qwen38_27b_device", 4u, SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u),
	QD_DENSE_VARIANT("sparkpipe_qwen38_27b_device", 8u, SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u)
};
static const QdVariant qd_daisyrose[4] = {
	QD_DENSE_VARIANT("sparkpipe_daisyrose_27b_device", 1u, SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u),
	QD_DENSE_VARIANT("sparkpipe_daisyrose_27b_device", 2u, SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u),
	QD_DENSE_VARIANT("sparkpipe_daisyrose_27b_device", 4u, SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u),
	QD_DENSE_VARIANT("sparkpipe_daisyrose_27b_device", 8u, SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u)
};
static const QdVariant qd_distill_9b[4] = {
	QD_DENSE_VARIANT("sparkpipe_mimo26_distill_qwen_9b_device", 1u, 4096u, 32u, 32u, 16u, 4u, 0u),
	QD_DENSE_VARIANT("sparkpipe_mimo26_distill_qwen_9b_device", 2u, 4096u, 32u, 32u, 16u, 4u, 0u),
	QD_DENSE_VARIANT("sparkpipe_mimo26_distill_qwen_9b_device", 4u, 4096u, 32u, 32u, 16u, 4u, 0u),
	QD_DENSE_VARIANT("sparkpipe_mimo26_distill_qwen_9b_device", 8u, 4096u, 32u, 32u, 16u, 4u, 0u)
};
static const QdVariant qd_flash[4] = { QD_FLASH_VARIANT(1u), QD_FLASH_VARIANT(2u), QD_FLASH_VARIANT(4u), QD_FLASH_VARIANT(8u) };
static const QdVariant qd_qwen4_35b[4] = { QD_QWEN4_35B_VARIANT(1u), QD_QWEN4_35B_VARIANT(2u), QD_QWEN4_35B_VARIANT(4u), QD_QWEN4_35B_VARIANT(8u) };
static const QdVariant qd_max[4] = { QD_MAX_VARIANT(1u), QD_MAX_VARIANT(2u), QD_MAX_VARIANT(4u), QD_MAX_VARIANT(8u) };
static const QdVariant qd_intern_s2[4] = { QD_INTERN_S2_VARIANT(1u), QD_INTERN_S2_VARIANT(2u), QD_INTERN_S2_VARIANT(4u), QD_INTERN_S2_VARIANT(8u) };
static const QdVariant qd_4b = QD_DENSE_VARIANT("sparkpipe_qwen35_4b_device", 1u, 2560u, 32u, 32u, 16u, 4u, 1u);
static const QdVariant qd_2b = QD_DENSE_VARIANT("sparkpipe_qwen35_2b_device", 1u, 2048u, 24u, 16u, 8u, 2u, 1u);

SPARK_DEVICE_STAGE_DEFINE_TP4(SparkQwen38_27bDeviceStageModelAt, Qd, 27b, "sparkpipe_qwen38_27b_device", "qwen3.8-27b", &qd_spec, qd_27b, SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkDaisyrose27bDeviceStageModelAt, Qd, daisyrose, "sparkpipe_daisyrose_27b_device", "daisyrose-27b", &qd_spec, qd_daisyrose, SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkMimo26DistillQwen9bDeviceStageModelAt, Qd, distill9b, "sparkpipe_mimo26_distill_qwen_9b_device", "mimo-v2.6-distill-qwen-9b", &qd_spec, qd_distill_9b, SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkQwen38FlashDeviceStageModelAt, Qd, flash, "sparkpipe_qwen38_flash_device", "qwen3.8-flash", &qd_spec, qd_flash, SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkQwen4_35bDeviceStageModelAt, Qd, qwen4_35b, "sparkpipe_qwen4_35b_device", "qwen4-35b-a3b", &qd_spec, qd_qwen4_35b, SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkQwen38MaxDeviceStageModelAt, Qd, max, "sparkpipe_qwen38_max_device", "qwen3.8-max", &qd_spec, qd_max, SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkInternS2_397bDeviceStageModelAt, Qd, intern_s2, "sparkpipe_intern_s2_397b_device", "intern-s2-397b", &qd_spec, qd_intern_s2, SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
const SparkStageRunnerModelInterface *SparkQwen38_27bDeviceStageModel(void) { return SparkQwen38_27bDeviceStageModelAt(1u); }
const SparkStageRunnerModelInterface *SparkDaisyrose27bDeviceStageModel(void) { return SparkDaisyrose27bDeviceStageModelAt(1u); }
const SparkStageRunnerModelInterface *SparkMimo26DistillQwen9bDeviceStageModel(void) { return SparkMimo26DistillQwen9bDeviceStageModelAt(1u); }
const SparkStageRunnerModelInterface *SparkQwen38FlashDeviceStageModel(void) { return SparkQwen38FlashDeviceStageModelAt(1u); }
QD_EXPORT(SparkQwen35_4bDeviceStageModel, 4b, "sparkpipe_qwen35_4b_device", "qwen3.5-4b", &qd_4b)
QD_EXPORT(SparkQwen35_2bDeviceStageModel, 2b, "sparkpipe_qwen35_2b_device", "qwen3.5-2b", &qd_2b)
