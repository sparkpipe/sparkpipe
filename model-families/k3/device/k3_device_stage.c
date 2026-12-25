#include <math.h>

#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_k3_device_stage.h"
#include "sparkpipe/spark_k3_family.h"

#define KD_ALIGNMENT 128u
#define KD_SCORE_BUDGET (256ull << 20)
#define KD_QK_DIM (K3_QK_NOPE_DIM + K3_QK_UNROTATED_DIM)
#define KD_SLOT (K3_KV_LORA_RANK + K3_QK_UNROTATED_DIM)
#define KD_DECAY_RANK 128u
#define KD_BANKS (K3_LAYERS / K3_ATTNRES_BLOCK_SIZE + 1u)

typedef struct K3DeviceVariant
{
	const char *tag;
	uint32_t tp_degree, has_indexer, kda_heads, kda_width, mla_heads, latent_slice, moe_rows, shared_rows, dense_rows;
} K3DeviceVariant;
typedef struct K3DeviceIndexer { SparkDeviceWeight query, key, weight;
	SparkTensor norm, bias;
	} K3DeviceIndexer;
typedef SdsTensorSpec K3TensorBind;
typedef SdsWeightSpec K3WeightBind;

typedef struct K3DeviceLayer
{
	SparkTensor attn_norm, mlp_norm, attnres_attn, attnres_mlp, router, router_bias, routed_norm;
	SparkDeviceChannelDeltaWeights delta;
	SparkDeviceLatentAttentionWeights attention;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceWeight routed_down, routed_up;
	SparkDeviceExpertMatrix gate, up, down;
	K3DeviceIndexer indexer;
	uint32_t index, recurrent_index, kv_index;
} K3DeviceLayer;

typedef struct K3DeviceState
{
	SparkDeviceStageBase base;
	const K3DeviceVariant *v;
	SparkDeviceChannelDeltaShape delta_shape;
	SparkDeviceLatentAttentionShape attention_shape;
	SparkDeviceLatentAttentionRope rope;
	K3DeviceLayer layers[K3_LAYERS];
	SparkTensor attnres_out, bank, partial, scores, normed, branch, shared_out, router_logits;
	SparkTensor latent, latent_local, latent_lanes, latent_out, latent_normed;
	SparkTensor index_query, index_key, index_weight, index_scores, index_selected;
	SparkDeviceChannelDeltaScratch delta;
	SparkDeviceLatentAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
	SparkIndexerShape index_shape;
	uint32_t score_stride, score_rows;
} K3DeviceState;

typedef struct K3DeviceContext { K3DeviceState *state;
	SparkDeviceStepTensors t;
	SparkDeviceQueue *queue;
	const K3DeviceLayer *layer;
	SparkStatus status;
	} K3DeviceContext;

static bool K3DeviceIsKda(uint32_t layer) { return K3_LAYER_KIND(layer) == LM_LAYER_RECURRENT; }
static bool K3DeviceIsRouted(uint32_t layer) { return layer >= K3_FIRST_ROUTED_LAYER; }
static bool K3DeviceIsBoundary(uint32_t layer) { return (layer % K3_ATTNRES_BLOCK_SIZE) == 0u; }
static void K3DevicePreInit(void *raw,
	const void *variant) { ((K3DeviceState *)raw)->v = (const K3DeviceVariant *)variant; }

static SparkStatus K3BindTensors(SparkDeviceStage *st, const SparkStageRunnerDeviceWeights *w, uint32_t l,
	const K3TensorBind *b, uint32_t n)
{ SparkStatus s = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < n && s == SPARK_STATUS_OK; i++ ) s = SparkDeviceStageLayerTensor(st, w, l, b[i].name,
		b[i].kind, b[i].bytes, b[i].out);
	return s;
}
static SparkStatus K3BindWeights(SparkDeviceStage *st, const SparkStageRunnerDeviceWeights *w, uint32_t l,
	const K3WeightBind *b, uint32_t n)
{ SparkStatus s = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < n && s == SPARK_STATUS_OK; i++ ) s = SparkDeviceStageLayerWeight(st, w, l, b[i].name,
		b[i].rows, b[i].cols, b[i].out);
	return s;
}

static void K3DeviceShapes(void *raw)
{
	K3DeviceState *s = (K3DeviceState *)raw;
	const K3DeviceVariant *v = s->v;
	s->index_shape = v->has_indexer == 0u ? (SparkIndexerShape){ 0 } : (SparkIndexerShape){
		.heads = K3_INDEX_HEADS, .head_dimension = K3_INDEX_DIM, .key_norm = SPARK_INDEXER_NORM_LAYER,
		.key_norm_epsilon = K3_INDEX_EPSILON,
			.score_scale = K3_INDEX_SCALE * (float)(1.0 / sqrt((double)K3_INDEX_HEADS)),
		.topk = K3_INDEX_TOPK, .key_ratio = 1u, .query_stride = K3_INDEX_QUERY, .weight_stride = K3_INDEX_HEADS,
			.key_stride = K3_INDEX_DIM };
	s->base.shape = (SparkDeviceStageShape){
		.tag = v->tag, .hidden = K3_HIDDEN, .vocab = K3_VOCAB, .layers = K3_LAYERS, .kv_layers = K3_MLA_LAYER_COUNT,
		.kv_heads = 1u, .kv_head_dimension = (KD_SLOT + K3_KV_LORA_RANK) / 2u, .pack_alignment = KD_ALIGNMENT,
		.epsilon = K3_RMS_EPSILON, .projection = SPARK_PROJECTION_GEMV, .norm_round_first = 1u,
		.index_layers = v->has_indexer != 0u ? K3_MLA_LAYER_COUNT : 0u,
		.index_page_bytes = v->has_indexer != 0u ? SparkIndexerCacheBytes(&s->index_shape, 1u,
			SPARK_DEVICE_RUNNER_PAGE_SLOTS) : 0u };
	s->delta_shape = (SparkDeviceChannelDeltaShape){
		.heads = v->kda_heads, .dimension = K3_KDA_KEY_DIM, .conv_taps = K3_KDA_CONV_KERNEL, .low_rank = KD_DECAY_RANK,
		.epsilon = K3_RMS_EPSILON, .l2_epsilon = 1e-6f, .minimum_log_decay = K3_KDA_GATE_LOWER_BOUND,
			.beta_mode = SPARK_DELTA_BETA_SIGMOID,
		.norm_f32 = 1u, .norm_round = 1u, .conv_f32 = 1u, .gate_full_rank = K3_KDA_FULL_RANK_GATE,
			.prenorm_epsilon = K3_RMS_EPSILON };
	s->attention_shape = (SparkDeviceLatentAttentionShape){
		.heads = K3_MLA_HEADS, .nope = K3_QK_NOPE_DIM, .rope = K3_QK_UNROTATED_DIM, .latent = K3_KV_LORA_RANK,
		.value_dimension = K3_V_HEAD_DIM, .rope_theta = 1.0, .epsilon = K3_LORA_RMS_EPSILON, .scale = K3_MLA_QK_SCALE,
		.head_gate = SPARK_LATENT_GATE_ELEMENT, .query_lora = K3_Q_LORA_RANK, .rope_unrotated = 1u,
			.gate_unrounded = 1u };
}

static uint32_t K3DeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	K3DeviceState *s = (K3DeviceState *)raw;
	const K3DeviceVariant *v = s->v;
	const uint64_t r = s->base.stage.max_rows, h = K3_HIDDEN, ffn = SparkDeviceStageMax(v->dense_rows,
		v->shared_rows);
	const uint64_t heads = v->mla_heads, w = v->kda_width, ls = v->latent_slice, rh = K3_ROUTED_EXPERT_HIDDEN;
	const SparkDeviceStageSlice plan[] =
	{
		{ (uint64_t)KD_BANKS * r * h * 2u, &s->bank }, { r * h * 2u, &s->partial }, { r * 16u * sizeof(float),
			&s->scores },
		{ r * h * 2u, &s->normed }, { r * h * 2u, &s->branch }, { r * h * 2u, &s->shared_out },
		{ r * K3_EXPERTS * sizeof(float), &s->router_logits }, { r * rh * 2u, &s->latent }, { r * ls * 2u,
			&s->latent_local },
		{ (uint64_t)v->tp_degree * r * ls * 2u, &s->latent_lanes }, { r * rh * 2u, &s->latent_out }, { r * rh * 2u,
			&s->latent_normed },
		{ r * K3_Q_LORA_RANK * 2u, &s->attention.query_lora }, { r * heads * KD_QK_DIM * 2u, &s->attention.query },
			{ r * KD_SLOT * 2u, &s->attention.kv },
		{ r * heads * K3_V_HEAD_DIM * 2u, &s->attention.gate }, { r * heads * KD_SLOT * 2u, &s->attention.packed },
		{ SparkDeviceStageMax(SparkOpsAttentionScratchBytes(s->base.stage.max_rows, v->mla_heads, K3_KV_LORA_RANK,
			s->base.stage.max_positions),
			v->has_indexer != 0u ? SparkIndexerAttentionScratchBytes(s->base.stage.max_rows, v->mla_heads, K3_KV_LORA_RANK,
				K3_INDEX_TOPK) : 0u),
			&s->attention.records },
		{ r * heads * K3_KV_LORA_RANK * 2u, &s->attention.latent }, { r * heads * K3_V_HEAD_DIM * 2u,
			&s->attention.value },
		{ r * 2u * ffn * 2u, &s->ffn_scratch.gate_up }, { r * ffn * 2u, &s->ffn_scratch.act },
		{ SparkDeviceStageMax(2u * ffn, SparkDeviceStageMax(3u * w, h)) * h * 2u, &s->base.stage.dequant }
	};
	uint32_t n = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan);
	n = SparkDeviceStageAppendChannelDeltaScratch(&s->base.stage, &s->delta_shape, K3_KDA_LAYER_COUNT, KD_DECAY_RANK,
		&s->delta, slices, n);
	n = SparkDeviceStageAppendRoutedScratch(&s->experts, r * K3_TOP_K, v->moe_rows, rh, slices, n);
	if ( v->has_indexer != 0u )
	{
		const SparkDeviceStageSlice idx[] = { { r * K3_INDEX_QUERY * 2u, &s->index_query }, { r * K3_INDEX_DIM * 2u,
			&s->index_key },
			{ r * K3_INDEX_HEADS * 2u, &s->index_weight }, { SparkIndexerScoreBytes(s->score_rows, s->score_stride),
				&s->index_scores },
			{ SparkIndexerSelectedBytes(s->base.stage.max_rows, K3_INDEX_TOPK), &s->index_selected } };
		n = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, n, idx);
	}
	return n;
}

static uint32_t K3DeviceRecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	const K3DeviceState *s = (const K3DeviceState *)raw;
	pools[0] = (SparkDeviceStageRecurrentPlan){ K3_KDA_LAYER_COUNT,
		SparkDeviceChannelDeltaStateBytes(&s->delta_shape) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ K3_KDA_LAYER_COUNT,
		SparkDeviceChannelDeltaWindowBytes(&s->delta_shape) };
	return SPARK_DEVICE_GATED_DELTA_POOLS;
}

static SparkStatus K3DeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	K3DeviceState *s = (K3DeviceState *)raw;
	const K3DeviceVariant *v = s->v;
	uint32_t value = 0u;
	const SparkDeviceStageConfigValue config[] = { { "hidden", K3_HIDDEN }, { "layers", K3_LAYERS }, { "vocab",
		K3_VOCAB },
		{ "vocab_rows", SparkCeilDivU32(K3_VOCAB, v->tp_degree) }, { "experts", K3_EXPERTS }, { "local_experts",
			K3_EXPERTS }, { "top_k", K3_TOP_K },
		{ "ffn_rows", v->dense_rows }, { "shared_rows", v->shared_rows }, { "moe_rows", v->moe_rows }, { "latent_rows",
			v->latent_slice } };
	const SparkDeviceStageConfigValue idx_cfg[] = { { "index_topk", K3_INDEX_TOPK }, { "index_heads", K3_INDEX_HEADS },
		{ "index_dim", K3_INDEX_DIM } };
	SparkStatus status = SparkDeviceStageExpectConfig(&s->base.stage, config, sizeof(config) / sizeof(config[0]));
	(void)request;
	if ( status == SPARK_STATUS_OK && v->has_indexer != 0u )
		status = SparkDeviceStageExpectConfig(&s->base.stage, idx_cfg, sizeof(idx_cfg) / sizeof(idx_cfg[0]));
	else if ( status == SPARK_STATUS_OK && SparkNamedPackConfigU32(&s->base.stage.pack, "index_topk",
		&value) == SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_TARGET_MISMATCH,
			"the pack carries the MLA indexer (Kimi K3.1 Pro): open it as kimi-k3.1-pro, not kimi-k3");
	if ( status == SPARK_STATUS_OK && v->has_indexer != 0u )
	{
		s->score_stride = SparkIndexerScoreStride(s->base.stage.max_positions);
		const uint64_t rb = SparkIndexerScoreBytes(1u, s->score_stride),
			fit = rb == 0u ? s->base.stage.max_rows : KD_SCORE_BUDGET / rb;
		s->score_rows = fit == 0u ? 1u : fit < s->base.stage.max_rows ? (uint32_t)fit : s->base.stage.max_rows;
	}
	return status;
}

static SparkStatus K3DeviceAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	K3DeviceState *s = (K3DeviceState *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&s->attention_shape, s->v->mla_heads, &s->rope);
	return SPARK_STATUS_OK;
}

static SparkStatus K3BindRoutedLayer(
	K3DeviceState *s,
	const SparkStageRunnerDeviceWeights *w,
	uint32_t index,
	SparkStatus status)
{
	const K3DeviceVariant *v = s->v;
	SparkDeviceStage *st = &s->base.stage;
	K3DeviceLayer *l = &s->layers[index];
	const K3TensorBind rt[] = {
		{ "router", "bf16", (uint64_t)K3_EXPERTS * K3_HIDDEN * 2u, &l->router },
		{ "router_bias", "f32", (uint64_t)K3_EXPERTS * sizeof(float), &l->router_bias },
		{ "routed_norm", "f32", (uint64_t)K3_ROUTED_EXPERT_HIDDEN * sizeof(float), &l->routed_norm }
	};
	const K3WeightBind rw[] = {
		{ "routed_down", v->latent_slice, K3_HIDDEN, &l->routed_down },
		{ "routed_up", K3_HIDDEN, v->latent_slice, &l->routed_up }
	};
	SPARK_TRY(status, K3BindTensors(st, w, index, rt, 3u));
	SPARK_TRY(status, K3BindWeights(st, w, index, rw, 2u));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(
		st, w, index, "moe_w1", "_", K3_EXPERTS, K3_TOP_K,
		v->moe_rows, K3_ROUTED_EXPERT_HIDDEN, K3_MXFP4_GROUP, &l->gate));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(
		st, w, index, "moe_w3", "_", K3_EXPERTS, K3_TOP_K,
		v->moe_rows, K3_ROUTED_EXPERT_HIDDEN, K3_MXFP4_GROUP, &l->up));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(
		st, w, index, "moe_w2", "_", K3_EXPERTS, K3_TOP_K,
		K3_ROUTED_EXPERT_HIDDEN, v->moe_rows, K3_MXFP4_GROUP, &l->down));
	SPARK_TRY(status, SparkDeviceFfnBindNamed(
		st, w, index, "shared_gate_up", "shared_down", v->shared_rows, &l->shared));
	return status;
}

static SparkStatus K3DeviceBindLayer(void *raw, const SparkStageRunnerDeviceWeights *w, uint32_t index,
	SdsLayerSlots *slots)
{
	K3DeviceState *s = (K3DeviceState *)raw;
	uint32_t *recurrent = &slots->first;
	uint32_t *kv = &slots->second;
	const K3DeviceVariant *v = s->v;
	SparkDeviceStage *st = &s->base.stage;
	K3DeviceLayer *l = &s->layers[index];
	const K3TensorBind base_t[] = { { "attn_norm", "f32", (uint64_t)K3_HIDDEN * sizeof(float), &l->attn_norm },
		{ "mlp_norm", "f32", (uint64_t)K3_HIDDEN * sizeof(float), &l->mlp_norm },
		{ "attnres_attn", "bf16", (uint64_t)K3_HIDDEN * 2u, &l->attnres_attn }, { "attnres_mlp", "bf16",
			(uint64_t)K3_HIDDEN * 2u, &l->attnres_mlp } };
	l->index = index;
	SparkStatus status = K3BindTensors(st, w, index, base_t, 4u);
	if ( status == SPARK_STATUS_OK && K3DeviceIsKda(index) )
	{
		l->recurrent_index = (*recurrent)++;
		status = SparkDeviceChannelDeltaBind(st, w, index, &s->delta_shape, &l->delta);
	}
	else if ( status == SPARK_STATUS_OK )
	{
		l->kv_index = (*kv)++;
		status = SparkDeviceLatentAttentionBind(st, w, index, &s->attention_shape, &l->attention);
		if ( status == SPARK_STATUS_OK && v->has_indexer != 0u )
		{
			const K3WeightBind iw[] = { { "mla_index_q", K3_INDEX_QUERY, K3_Q_LORA_RANK, &l->indexer.query },
				{ "mla_index_k", K3_INDEX_DIM, K3_HIDDEN, &l->indexer.key }, { "mla_index_w", K3_INDEX_HEADS, K3_HIDDEN,
					&l->indexer.weight } };
			const K3TensorBind it[] = { { "mla_index_norm", "f32", (uint64_t)K3_INDEX_DIM * sizeof(float),
				&l->indexer.norm },
				{ "mla_index_norm_bias", "f32", (uint64_t)K3_INDEX_DIM * sizeof(float), &l->indexer.bias } };
			status = K3BindWeights(st, w, index, iw, 3u);
			SPARK_TRY(status, K3BindTensors(st, w, index, it, 2u));
			SPARK_TRY(status, SparkDeviceStageNoteKvRead(st, 0u,
				st->shape->index_page_bytes / SPARK_DEVICE_RUNNER_PAGE_SLOTS));
		}
	}
	if ( status == SPARK_STATUS_OK && !K3DeviceIsRouted(index) ) return SparkDeviceFfnBind(st, w, index, v->dense_rows,
		&l->ffn);
	return K3BindRoutedLayer(s, w, index, status);
}

static SparkStatus K3DeviceBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	K3DeviceState *s = (K3DeviceState *)raw;
	const SdsBindPlan plan = {
		&s->base.stage, weights, "attnres_out", "bf16",
		(uint64_t)K3_HIDDEN * 2u, &s->attnres_out,
		K3_LAYERS, s, K3DeviceBindLayer
	};
	return SdsBindModelLayers(&plan);
}

static SparkStatus K3DeviceNote(K3DeviceContext *c, SparkStatus status)
{ if ( c->status == SPARK_STATUS_OK && status != SPARK_STATUS_OK ) c->status = status;
	return status;
}
static SparkTensor K3DeviceRows(SparkTensor tensor, uint32_t first, uint32_t rows, uint64_t row_bytes)
{ return SparkTensorSlice(tensor, (uint64_t)first * row_bytes, (uint64_t)rows * row_bytes); }
static SparkStatus K3DeviceCopy(K3DeviceContext *c, SparkTensor from, SparkTensor to)
{ const uint64_t bytes = (uint64_t)c->t.rows * K3_HIDDEN * sizeof(uint16_t);
	return SparkDeviceCopy(c->queue, SparkTensorSlice(to, 0u, bytes).range, SparkTensorSlice(from, 0u, bytes).range,
		bytes);
}
static SparkStatus K3DeviceFailure(K3DeviceContext *c, uint32_t layer, const char *phase, SparkStatus status)
{
	fprintf(stderr, "k3 device stage: %s failed at layer %u (status %" PRId32 ")\n", phase, layer, (int32_t)status);
	SPARK_FAIL(c->status != SPARK_STATUS_OK ? c->status : status);
}
static bool K3DeviceSparse(const SparkDeviceStepTensors *t)
{ for ( uint32_t r = 0u; t->host_positions != 0 && r < t->rows; r++ ) if ( t->host_positions[r] >=
	K3_INDEX_TOPK ) return true;
	return false;
}

static void K3DeviceAttnRes(K3DeviceContext *c, uint32_t site, uint32_t sources)
{
	K3DeviceState *s = c->state;
	const SparkTensor weight = site == K3_ATTNRES_ATTENTION ? c->layer->attnres_attn : site == K3_ATTNRES_MLP ?
		c->layer->attnres_mlp : s->attnres_out;
	const SparkAttnResParams params = { .rows = c->t.rows,
		.sources = sources > K3_ATTNRES_MAX_SOURCES ? K3_ATTNRES_MAX_SOURCES : sources,
		.dimension = K3_HIDDEN, .score_stride = 16u, .epsilon = K3_RMS_EPSILON };
	if ( c->status == SPARK_STATUS_OK ) K3DeviceNote(c, SparkOpsAttnResScore(s->base.stage.ops, c->queue, s->bank,
		s->partial, weight, s->scores, &params));
	if ( c->status == SPARK_STATUS_OK ) K3DeviceNote(c, SparkOpsAttnResMix(s->base.stage.ops, c->queue, s->bank,
		s->partial, s->scores, c->t.hidden, &params));
}

static SparkStatus K3DeviceSelect(void *context, SparkDeviceQueue *queue, SparkTensor query_input,
	uint32_t query_input_stride)
{
	K3DeviceContext *c = (K3DeviceContext *)context;
	K3DeviceState *s = c->state;
	SparkDeviceStage *st = &s->base.stage;
	const K3DeviceIndexer *idx = &c->layer->indexer;
	const uint32_t rows = c->t.rows;
	const SparkIndexerCache cache = SparkDeviceStageIndexCache(st, c->layer->kv_index);
	if ( cache.pool.bytes == 0u )
		return SparkDeviceStageRefuse(st, SPARK_STATUS_INVALID_ARGUMENT,
			"the MLA indexer needs its key pool in the stage's second KV region");
	if ( c->t.host_positions == 0 )
		return SparkDeviceStageRefuse(st, SPARK_STATUS_INVALID_ARGUMENT,
			"the MLA indexer needs the step's host positions");
	SparkStatus status = SparkDeviceLinearWeight(st, queue, s->normed, K3_HIDDEN, &idx->key, s->index_key,
		K3_INDEX_DIM, rows, K3_HIDDEN, K3_INDEX_DIM);
	SPARK_TRY(status, SparkIndexerStoreKeys(st->ops, queue, &cache, s->index_key, &idx->norm, &idx->bias, 0,
		c->t.sequence_of_row,
		c->t.positions, c->t.positions, &s->index_shape, rows));
	if ( status != SPARK_STATUS_OK || !K3DeviceSparse(&c->t) ) return status;
	status = SparkDeviceLinearWeight(st, queue, s->normed, K3_HIDDEN, &idx->weight, s->index_weight, K3_INDEX_HEADS,
		rows, K3_HIDDEN, K3_INDEX_HEADS);
	SPARK_TRY(status, SparkDeviceLinearWeight(st, queue, query_input, query_input_stride, &idx->query, s->index_query,
		K3_INDEX_QUERY, rows,
		K3_Q_LORA_RANK, K3_INDEX_QUERY));
	for ( uint32_t first = 0u; status == SPARK_STATUS_OK && first < rows; first += s->score_rows )
	{
		const uint32_t count = rows - first < s->score_rows ? rows - first : s->score_rows;
		status = SparkIndexerSelect(st->ops, queue, &cache, K3DeviceRows(s->index_query, first, count,
			K3_INDEX_QUERY * sizeof(uint16_t)),
			K3DeviceRows(s->index_weight, first, count, K3_INDEX_HEADS * sizeof(uint16_t)),
				K3DeviceRows(c->t.sequence_of_row, first, count, sizeof(uint32_t)),
			K3DeviceRows(c->t.positions, first, count, sizeof(uint32_t)), s->index_scores,
			K3DeviceRows(s->index_selected, first, count, SparkIndexerSelectedBytes(1u, K3_INDEX_TOPK)), &s->index_shape,
				count, s->score_stride);
	}
	return status;
}

static SparkStatus K3DeviceAttention(K3DeviceContext *c, uint32_t layer)
{
	K3DeviceState *s = c->state;
	SparkDeviceStage *st = &s->base.stage;
	SparkStatus status = SparkDeviceResidualNorm(st, c->queue, &c->t, 0, c->layer->attn_norm, s->normed);
	if ( status == SPARK_STATUS_OK && K3DeviceIsKda(layer) )
		status = SparkDeviceChannelDelta(st, c->queue, &s->delta_shape, &c->t, &c->layer->delta,
			c->layer->recurrent_index, &s->delta, s->normed, s->branch);
	else if ( status == SPARK_STATUS_OK )
	{
		const SparkDeviceLatentSelection sel = { .select = K3DeviceSelect, .context = c,
			.sparse = K3DeviceSparse(&c->t) ? 1u : 0u,
			.selected = s->index_selected, .topk = K3_INDEX_TOPK, .key_ratio = 1u };
		status = SparkDeviceLatentAttentionSelected(st, c->queue, &s->attention_shape, &s->rope, &c->t,
			&c->layer->attention,
			c->layer->kv_index, &s->attention, s->v->has_indexer != 0u ? &sel : 0, s->normed, s->branch);
	}
	return K3DeviceNote(c, status);
}

static SparkStatus K3DeviceLatentUp(K3DeviceContext *c)
{
	K3DeviceState *s = c->state;
	SparkDeviceStage *st = &s->base.stage;
	const uint32_t ls = s->v->latent_slice, first = st->tp_rank * ls;
	const SparkNormParams norm = SparkDeviceStageNormParamsEx(c->t.rows, K3_ROUTED_EXPERT_HIDDEN, K3_RMS_EPSILON,
		st->shape->norm_round_first, 0u, 0u);
	SparkStatus status = SparkOpsRmsNormResidual(st->ops, c->queue, s->latent_out, 0, c->layer->routed_norm,
		s->latent_normed, &norm);
	SPARK_TRY(status, SparkDeviceLinearWeight(st, c->queue,
		SparkTensorSlice(s->latent_normed, (uint64_t)first * sizeof(uint16_t),
			s->latent_normed.bytes - (uint64_t)first * sizeof(uint16_t)),
		K3_ROUTED_EXPERT_HIDDEN, &c->layer->routed_up, s->branch, K3_HIDDEN, c->t.rows, ls, K3_HIDDEN));
	SPARK_TRY(status, SparkOpsAddRows(st->ops, c->queue, s->branch, s->shared_out, c->t.rows, K3_HIDDEN, K3_HIDDEN,
		K3_HIDDEN));
	return status;
}

static SparkStatus K3DeviceRoutedMlp(K3DeviceContext *c)
{
	K3DeviceState *s = c->state;
	SparkDeviceStage *st = &s->base.stage;
	const K3DeviceVariant *v = s->v;
	const K3DeviceLayer *l = c->layer;
	SparkStatus status = SparkDeviceResidualNorm(st, c->queue, &c->t, 0, l->mlp_norm, s->normed);
	SPARK_TRY(status, SparkDeviceStageRouteSigmoid(st, c->queue, s->normed, l->router, l->router_bias,
		s->router_logits, &s->experts, c->t.rows,
		K3_HIDDEN, K3_EXPERTS, K3_EXPERTS, K3_TOP_K, v->tp_degree, K3_ROUTED_SCALE, 1u, 0u, 0u, 0u,
			K3_ROUTED_EXPERT_HIDDEN, 0));
	SPARK_TRY(status, SparkDeviceLinearWeight(st, c->queue, s->normed, K3_HIDDEN, &l->routed_down,
		v->tp_degree > 1u ? s->latent_local : s->latent,
		v->latent_slice, c->t.rows, K3_HIDDEN, v->latent_slice));
	status = K3DeviceNote(c, status);
	if ( status == SPARK_STATUS_OK && v->tp_degree > 1u && c->status == SPARK_STATUS_OK )
		status = K3DeviceNote(c, SparkDeviceStageGatherRows(st, c->queue, s->latent_local, s->latent_lanes, s->latent,
			c->t.rows, v->latent_slice));
	if ( status == SPARK_STATUS_OK )
	{
		const SparkDeviceRoutedFfnShape ffn = { .experts = K3_EXPERTS, .top_k = K3_TOP_K, .intermediate = v->moe_rows,
			.activation = SPARK_GATED_SITU, .limit = K3_SITU_BETA, .up_limit = K3_SITU_LINEAR_BETA,
				.width = K3_ROUTED_EXPERT_HIDDEN };
		const SparkRouteParams route = { .rows = c->t.rows, .top_k = K3_TOP_K, .width = K3_ROUTED_EXPERT_HIDDEN };
		status = SparkDeviceRoutedFfn(st, c->queue, &ffn, c->t.rows, &l->gate, &l->up, &l->down, &s->experts, s->latent);
		SPARK_TRY(status, SparkOpsRouteCombineWeighted(st->ops, c->queue, s->experts.out, s->experts.weights,
			s->latent_out, &route));
		SPARK_TRY(status, SparkDeviceGatedFfnLimits(st, c->queue, v->shared_rows, SPARK_GATED_SITU, K3_SITU_BETA,
			K3_SITU_LINEAR_BETA, &c->t,
			&l->shared, &s->ffn_scratch, s->normed, s->shared_out));
		if ( status == SPARK_STATUS_OK && v->tp_degree == 1u ) status = K3DeviceLatentUp(c);
		status = K3DeviceNote(c, status);
	}
	if ( status == SPARK_STATUS_OK && v->tp_degree > 1u )
	{
		if ( c->status == SPARK_STATUS_OK )
			status = K3DeviceNote(c, SparkDeviceStageAllReduceWidth(st, c->queue, s->latent_out, c->t.rows,
				K3_ROUTED_EXPERT_HIDDEN));
		if ( status == SPARK_STATUS_OK )
			status = K3DeviceNote(c, K3DeviceLatentUp(c));
	}
	return status;
}

static SparkStatus K3DeviceRound(K3DeviceContext *c, uint32_t layer, bool replace, const char *phase)
{
	K3DeviceState *s = c->state;
	SparkStatus st = SparkDeviceStageAllReduce(&s->base.stage, c->queue, s->branch, c->t.rows);
	SPARK_TRY(st, replace ? K3DeviceCopy(c, s->branch, s->partial) :
		SparkOpsAddRows(s->base.stage.ops, c->queue, s->partial, s->branch, c->t.rows, K3_HIDDEN, K3_HIDDEN, K3_HIDDEN));
	return (st = K3DeviceNote(c, st)) != SPARK_STATUS_OK ? K3DeviceFailure(c, layer, phase, st) : SPARK_STATUS_OK;
}

static SparkStatus K3DeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	K3DeviceState *s = (K3DeviceState *)model;
	SparkDeviceStage *st = &s->base.stage;
	K3DeviceContext c = { .state = s, .queue = (SparkDeviceQueue *)queue, .status = SPARK_STATUS_OK };
	SparkStatus status = SparkDeviceStageStepTables(st, step, &c.t);
	if ( status != SPARK_STATUS_OK ) return status;
	for ( uint32_t layer = 0u; layer < K3_LAYERS; layer++ )
	{
		c.layer = &s->layers[layer];
		if ( layer > 0u ) K3DeviceAttnRes(&c, K3_ATTNRES_ATTENTION, ((layer - 1u) / K3_ATTNRES_BLOCK_SIZE) + 2u);
		if ( K3DeviceIsBoundary(layer) )
		{
			if ( layer == 0u && c.status == SPARK_STATUS_OK ) K3DeviceNote(&c, K3DeviceCopy(&c, c.t.hidden, s->partial));
			if ( c.status == SPARK_STATUS_OK )
				K3DeviceNote(&c, K3DeviceCopy(&c, s->partial, K3DeviceRows(s->bank, layer / K3_ATTNRES_BLOCK_SIZE, 1u,
					(uint64_t)c.t.rows * K3_HIDDEN * sizeof(uint16_t))));
		}
		status = K3DeviceAttention(&c, layer);
		if ( status != SPARK_STATUS_OK ) return K3DeviceFailure(&c, layer, "attention", status);
		status = K3DeviceRound(&c, layer, K3DeviceIsBoundary(layer), "attention-round");
		if ( status != SPARK_STATUS_OK ) return status;
		K3DeviceAttnRes(&c, K3_ATTNRES_MLP, (layer / K3_ATTNRES_BLOCK_SIZE) + 2u);
		if ( K3DeviceIsRouted(layer) ) status = K3DeviceRoutedMlp(&c);
		else
		{
			status = SparkDeviceResidualNorm(st, c.queue, &c.t, 0, c.layer->mlp_norm, s->normed);
			SPARK_TRY(status, SparkDeviceGatedFfnLimits(st, c.queue, s->v->dense_rows, SPARK_GATED_SITU, K3_SITU_BETA,
				K3_SITU_LINEAR_BETA, &c.t,
				&c.layer->ffn, &s->ffn_scratch, s->normed, s->branch));
			status = K3DeviceNote(&c, status);
		}
		if ( status != SPARK_STATUS_OK ) return K3DeviceFailure(&c, layer, K3DeviceIsRouted(layer) ? "routed" : "dense",
			status);
		status = K3DeviceRound(&c, layer, false, "mlp-round");
		if ( status != SPARK_STATUS_OK ) return status;
		SparkDeviceStageLayerDone(st, layer);
		if ( c.status == SPARK_STATUS_OK ) K3DeviceNote(&c, SparkDeviceStageDumpRows(st, c.queue, &c.t, s->partial,
			K3_HIDDEN, layer));
	}
	K3DeviceAttnRes(&c, K3_ATTNRES_OUT, ((K3_LAYERS - 1u) / K3_ATTNRES_BLOCK_SIZE) + 2u);
	if ( c.status != SPARK_STATUS_OK ) SPARK_FAIL(c.status);
	return SPARK_STATUS_OK;
}

static SparkStatus K3DeviceKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue)
{
	K3DeviceState *s = (K3DeviceState *)model;
	SparkDeviceStage *st = &s->base.stage;
	SparkDeviceQueue *q = (SparkDeviceQueue *)queue;
	SparkDeviceKeepTensors keep;
	SparkStatus status = SparkDeviceStageKeepTables(st, step, kept, &keep);
	for ( uint32_t i = 0u; i < K3_LAYERS && status == SPARK_STATUS_OK; i++ )
		if ( K3DeviceIsKda(i) )
			status = SparkDeviceChannelDeltaKeep(st, q, &s->delta_shape, &keep, &s->layers[i].delta,
				s->layers[i].recurrent_index, &s->delta);
	if ( status == SPARK_STATUS_OK && step->tree != 0u )
		status = s->v->has_indexer != 0u ?
			SparkDeviceStageKeepIndexKv(st, q, step, kept, K3_MLA_LAYER_COUNT, SparkIndexerSlotPitch(&s->index_shape, 1u)) :
			SparkDeviceStageKeepRelocate(st, q, step, &keep);
	return status;
}

static const SparkDeviceStageSpec k3_device_spec = { sizeof(K3DeviceState), 0u, K3DevicePreInit, K3DeviceShapes,
	K3DeviceConfigure,
	K3DeviceRecurrentPools, K3DeviceScratchSlices, K3DeviceAfterReserve, K3DeviceBindWeights, 0, 0 };

static SparkStatus K3DeviceBindDevice(void *model, const SparkStageRunnerDeviceWeights *weights,
	SparkStageRunnerModelGeometry *geometry)
{ return SparkDeviceStageModelBindDevice(&k3_device_spec, model, weights, geometry); }

#define KD_VARIANT(tag, tp, idx) { (tag), (tp), (idx), K3_KDA_HEADS / (tp), \
	(K3_KDA_HEADS / (tp)) * K3_KDA_KEY_DIM, K3_MLA_HEADS / (tp), \
	K3_ROUTED_EXPERT_HIDDEN / (tp), K3_EXPERT_INTERMEDIATE / (tp), K3_SHARED_EXPERTS * K3_EXPERT_INTERMEDIATE / (tp), \
		K3_DENSE_INTERMEDIATE / (tp) }

static const K3DeviceVariant k3_variants[4] = { KD_VARIANT("sparkpipe_k3_device", 1u, 0u),
	KD_VARIANT("sparkpipe_k3_device", 2u, 0u),
	KD_VARIANT("sparkpipe_k3_device", 4u, 0u), KD_VARIANT("sparkpipe_k3_device", 8u, 0u) };
static const K3DeviceVariant k31_pro_variants[4] = { KD_VARIANT("sparkpipe_k31_pro_device", 1u, 1u),
	KD_VARIANT("sparkpipe_k31_pro_device", 2u, 1u),
	KD_VARIANT("sparkpipe_k31_pro_device", 4u, 1u), KD_VARIANT("sparkpipe_k31_pro_device", 8u, 1u) };

SPARK_DEVICE_STAGE_DEFINE_TP4(SparkK3DeviceStageModelAt, K3, base, "sparkpipe_k3_device", "kimi-k3",
	&k3_device_spec, k3_variants,
	SparkDeviceStageClose, K3DeviceStep, K3DeviceKeepRows, K3DeviceBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkK31ProDeviceStageModelAt, K3, pro, "sparkpipe_k31_pro_device", "kimi-k3.1-pro",
	&k3_device_spec, k31_pro_variants,
	SparkDeviceStageClose, K3DeviceStep, K3DeviceKeepRows, K3DeviceBindDevice)
