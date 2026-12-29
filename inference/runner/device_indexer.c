#include "inference/runner/device_indexer.h"

#include <stdio.h>
#include <string.h>

static SparkStatus IndexerRefuse(const char *operation, const char *reason)
{
	fprintf(stderr, "device_indexer: %s refused: %s\n", operation, reason);
	return SPARK_STATUS_INVALID_ARGUMENT;
}

static uint32_t IndexerRatio(const SparkIndexerShape *shape)
{
	return shape->key_ratio != 0u ? shape->key_ratio : 1u;
}

static uint32_t IndexerShapeKnown(const SparkIndexerShape *shape)
{
	if (shape == 0 || shape->heads == 0u || shape->heads > SPARK_INDEXER_MAX_HEADS)
		return 0u;
	if (shape->head_dimension == 0u || shape->head_dimension > SPARK_INDEXER_MAX_HEAD_DIM)
		return 0u;
	return shape->key_norm <= SPARK_INDEXER_NORM_LAYER ? 1u : 0u;
}

static uint32_t IndexerCacheKnown(const SparkIndexerCache *cache)
{
	if (cache == 0 || cache->page_slots == 0u)
		return 0u;
	return (cache->pages_per_sequence != 0u && cache->pool_pages != 0u) ? 1u : 0u;
}

uint32_t SparkIndexerSlotPitch(const SparkIndexerShape *shape, uint32_t gated)
{
	const uint32_t mult = gated != 0u ? 2u : 1u;
	return shape != 0 ? shape->head_dimension * mult : 0u;
}

uint32_t SparkIndexerExpandWidth(const SparkIndexerShape *shape)
{
	return shape != 0 ? shape->topk * IndexerRatio(shape) + IndexerRatio(shape) - 1u : 0u;
}

static void IndexerParams(const SparkIndexerShape *shape, const SparkIndexerCache *cache,
	uint32_t rows, uint32_t gated, SparkIndexerParams *params)
{
	const uint32_t ws = shape->weight_stride != 0u ? shape->weight_stride : shape->heads;
	memset(params, 0, sizeof(*params));
	params->rows = rows;
	params->heads = shape->heads;
	params->head_dimension = shape->head_dimension;
	params->key_norm = shape->key_norm;
	params->key_norm_epsilon = shape->key_norm_epsilon;
	params->score_scale = shape->score_scale;
	params->topk = shape->topk;
	params->key_ratio = IndexerRatio(shape);
	params->query_stride = shape->query_stride != 0u ? shape->query_stride : shape->heads * shape->head_dimension;
	params->weight_stride = shape->weight_shared != 0u ? 0u : ws;
	params->weight_f32 = shape->weight_f32 != 0u ? 1u : 0u;
	params->heads_in_order = shape->heads_in_order != 0u ? 1u : 0u;
	params->round_bf16 = shape->round_bf16 != 0u ? 1u : 0u;
	params->key_stride = shape->key_stride != 0u ? shape->key_stride : shape->head_dimension;
	params->weight_scale = shape->weight_scale;
	params->gate_stride = shape->gate_stride != 0u ? shape->gate_stride : shape->head_dimension;
	if (cache != 0) {
		params->sequences = cache->sequences;
		params->page_slots = cache->page_slots;
		params->pages_per_sequence = cache->pages_per_sequence;
		params->pool_pages = cache->pool_pages;
		params->slot_pitch = cache->slot_pitch != 0u ? cache->slot_pitch : SparkIndexerSlotPitch(shape, gated);
		params->page_pitch = cache->page_pitch != 0u ? cache->page_pitch : cache->page_slots * params->slot_pitch;
	}
}

uint64_t SparkIndexerCacheBytes(const SparkIndexerShape *shape, uint32_t pool_pages, uint32_t page_slots)
{
	if (IndexerShapeKnown(shape) == 0u)
		return 0u;
	return (uint64_t)pool_pages * page_slots * shape->head_dimension * sizeof(uint16_t);
}

uint32_t SparkIndexerScoreStride(uint32_t positions)
{
	const uint64_t align = SPARK_INDEXER_SCORE_ALIGN;
	const uint64_t stride = ((uint64_t)positions + align - 1u) / align * align;
	return (positions != 0u && stride <= 0xffffffffu) ? (uint32_t)stride : 0u;
}

uint64_t SparkIndexerScoreBytes(uint32_t rows, uint32_t score_stride)
{
	return (uint64_t)rows * score_stride * sizeof(float);
}

uint64_t SparkIndexerSelectedBytes(uint32_t rows, uint32_t topk)
{
	return (uint64_t)rows * topk * sizeof(uint32_t);
}

uint32_t SparkIndexerVisibleKeys(const SparkIndexerShape *shape, uint32_t position)
{
	return position == SPARK_INDEXER_NONE ? 0u : (position + 1u) / IndexerRatio(shape);
}

uint64_t SparkIndexerPoolWindowBytes(const SparkIndexerShape *shape)
{
	if (IndexerShapeKnown(shape) == 0u || IndexerRatio(shape) < 2u)
		return 0u;
	return (uint64_t)(IndexerRatio(shape) - 1u) * shape->head_dimension * sizeof(uint16_t);
}

uint32_t SparkIndexerBlockStride(uint32_t score_stride, uint32_t block_size)
{
	if (block_size == 0u)
		return 0u;
	return SparkIndexerScoreStride((uint32_t)(((uint64_t)score_stride + block_size - 1u) / block_size));
}

static void IndexerFillRope(const SparkHeadRopeParams *rope, SparkIndexerParams *params)
{
	if (rope == 0)
		return;
	params->rope_dimension = rope->rope_dimension;
	params->rope_rounding = rope->rope_rounding;
	params->rope_interleaved = rope->interleaved;
	params->rope_scale = rope->scale;
	memcpy(params->inverse_frequency, rope->inverse_frequency, sizeof(params->inverse_frequency));
}

static uint32_t IndexerRopeValid(const SparkHeadRopeParams *rope, const SparkIndexerShape *shape)
{
	if (rope == 0)
		return 1u;
	return (rope->rope_dimension <= shape->head_dimension && rope->rope_dimension % 2u == 0u) ? 1u : 0u;
}

static SparkStatus IdxStore(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkIndexerParams params;
	const uint32_t rows = c->u[0], gated = c->u[1] != 0u ? 1u : 0u;
	const SparkTensor *gates = gated != 0u ? &c->t[4] : 0;
	if (IndexerShapeKnown(c->ish) == 0u || IndexerCacheKnown(c->ica) == 0u || rows == 0u)
		return IndexerRefuse("store_keys", "a known index shape, a configured cache and rows");
	if (IndexerRopeValid(c->irope, c->ish) == 0u)
		return IndexerRefuse("store_keys", "the rope part is an even width inside the index key");
	IndexerParams(c->ish, c->ica, rows, gated, &params);
	params.has_gate = gated;
	params.has_weight = c->opt[1] != 0 ? 1u : 0u;
	params.has_bias = c->opt[2] != 0 ? 1u : 0u;
	IndexerFillRope(c->irope, &params);
	return SparkOpsIndexerStoreKeys(ops, queue, c->t[0], gates, c->opt[1], c->opt[2], c->t[1],
		c->t[2], c->t[3], c->ica->page_table, c->ica->pool, &params);
}

static SparkStatus IdxScorePooled(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkIndexerParams params;
	SparkIndexerShape raw;
	const SparkIndexerShape *sh = c->ish;
	const SparkIndexerPooledNorm *norm = c->u[2] != 0u ? 0 : c->pnorm;
	const SparkHeadRopeParams *rope = norm != 0 ? norm->rope : 0;
	if (sh != 0 && c->u[2] != 0u) {
		raw = *sh;
		raw.key_norm = SPARK_INDEXER_NORM_NONE;
		sh = &raw;
	}
	if (IndexerShapeKnown(sh) == 0u || IndexerCacheKnown(c->ica) == 0u)
		return IndexerRefuse("score_pooled", "a known index shape, a cache, rows and a score stride");
	if (c->u[0] == 0u || c->u[1] == 0u || IndexerRatio(sh) < 2u)
		return IndexerRefuse("score_pooled", "at least two positions per pool, rows and a score stride");
	if (IndexerRopeValid(rope, sh) == 0u)
		return IndexerRefuse("score_pooled", "the rope part is an even width inside the index key");
	IndexerParams(sh, c->ica, c->u[0], 1u, &params);
	params.score_stride = c->u[1];
	params.has_weight = (norm != 0 && norm->weight != 0) ? 1u : 0u;
	params.has_bias = (norm != 0 && norm->bias != 0) ? 1u : 0u;
	IndexerFillRope(rope, &params);
	return SparkOpsIndexerScorePooled(ops, queue, c->t[0], c->t[1], c->t[2], norm, c->ica->pool,
		c->ica->page_table, c->t[3], c->t[4], c->t[5], &params);
}

static SparkStatus IdxExpandPools(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkIndexerParams params;
	if (c->ish == 0 || c->u[0] == 0u || c->ish->topk == 0u)
		return IndexerRefuse("expand_pools", "a shape with selected pools and rows");
	if (c->u[1] < SparkIndexerExpandWidth(c->ish))
		return IndexerRefuse("expand_pools", "a width holding every pool position and open pool");
	memset(&params, 0, sizeof(params));
	params.rows = c->u[0];
	params.topk = c->ish->topk;
	params.key_ratio = IndexerRatio(c->ish);
	params.expand_width = c->u[1];
	return SparkOpsIndexerExpandPools(ops, queue, c->t[0], c->t[1], c->t[2], &params);
}

static SparkStatus IdxScore(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkIndexerParams params;
	if (IndexerShapeKnown(c->ish) == 0u || IndexerCacheKnown(c->ica) == 0u)
		return IndexerRefuse("score", "a known index shape and a configured cache");
	if (c->u[0] == 0u || c->u[1] == 0u)
		return IndexerRefuse("score", "rows and a score stride");
	if (c->ish->round_bf16 != 0u && (c->ish->heads_in_order == 0u || c->ish->weight_scale != 0.0f))
		return IndexerRefuse("score", "BF16 rounding only on the in-order head sum");
	IndexerParams(c->ish, c->ica, c->u[0], 0u, &params);
	params.score_stride = c->u[1];
	return SparkOpsIndexerScore(ops, queue, c->t[0], c->t[1], c->ica->pool, c->ica->page_table,
		c->t[2], c->t[3], c->t[4], &params);
}

static SparkStatus IdxTopk(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkIndexerParams params;
	if (c->u[0] == 0u || c->u[1] == 0u || c->u[2] == 0u || c->u[2] > SPARK_INDEXER_MAX_TOPK)
		return IndexerRefuse("topk", "rows, a score stride and between 1 and 2048 selected keys");
	memset(&params, 0, sizeof(params));
	params.rows = c->u[0];
	params.score_stride = c->u[1];
	params.topk = c->u[2];
	return SparkOpsIndexerTopk(ops, queue, c->t[0], c->t[1], &params);
}

static SparkStatus IdxSelect(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	const SparkStatus status = IdxScore(ops, queue, c);
	if (status != SPARK_STATUS_OK)
		return status;
	return SparkIndexerTopk(ops, queue, c->t[4], c->t[5], c->u[0], c->u[1], c->ish->topk);
}

static SparkStatus IdxAttention(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkAttentionParams launch;
	const uint32_t max_tk = SPARK_INDEXER_MAX_TOPK + SPARK_INDEXER_MAX_RATIO;
	if (c->pg == 0 || c->p == 0 || c->u[0] == 0u || c->u[0] > max_tk)
		return IndexerRefuse("attention", "a paged cache, attention parameters and selected keys");
	launch = *(const SparkAttentionParams *)c->p;
	launch.gather_keys = c->u[0];
	launch.gather_ratio = c->u[1] != 0u ? c->u[1] : 1u;
	return SparkOpsAttentionGather(ops, queue, c->pg, c->t[0], c->t[1], c->opt[0],
		c->t[2], c->t[3], c->t[4], &launch);
}

static SparkStatus IdxPoolKeys(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkIndexerParams params;
	if (IndexerShapeKnown(c->ish) == 0u || IndexerRatio(c->ish) < 2u || c->u[0] == 0u)
		return IndexerRefuse("pool_keys", "a known index shape with at least two keys per pool and rows");
	IndexerParams(c->ish, 0, c->u[0], 0u, &params);
	return SparkOpsIndexerPoolKeys(ops, queue, c->t[0], c->seq, c->t[1], c->t[2], &params);
}

static SparkStatus IdxAttentionExtra(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkAttentionParams launch;
	if (c->pg == 0 || c->pg2 == 0 || c->p == 0)
		return IndexerRefuse("attention_extra", "both paged ranges and attention parameters");
	if (c->u[0] == 0u || c->u[0] > SPARK_INDEXER_MAX_TOPK)
		return IndexerRefuse("attention_extra", "between 1 and 2048 selected keys");
	launch = *(const SparkAttentionParams *)c->p;
	launch.gather_keys = c->u[0];
	launch.gather_ratio = 1u;
	return SparkOpsAttentionExtraGather(ops, queue, c->pg, c->pg2, c->t[0], c->opt[0],
		c->t[1], c->t[2], c->t[3], &launch, c->host[0]);
}

static SparkStatus IdxCandBlocks(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkIndexerParams params;
	SparkStatus status;
	if (c->ish == 0 || c->u[0] == 0u || c->u[1] == 0u || c->u[2] == 0u)
		return IndexerRefuse("candidate_blocks", "a shape, rows, a score stride and block size");
	if (c->u[3] == 0u || c->u[4] == 0u || c->u[4] > SPARK_INDEXER_MAX_TOPK)
		return IndexerRefuse("candidate_blocks", "a block stride and between 1 and 2048 candidate blocks");
	memset(&params, 0, sizeof(params));
	params.rows = c->u[0];
	params.score_stride = c->u[1];
	params.key_ratio = IndexerRatio(c->ish);
	params.candidate_block = c->u[2];
	params.block_stride = c->u[3];
	status = SparkOpsIndexerBlockMax(ops, queue, c->t[0], c->t[1], c->t[2], &params);
	if (status != SPARK_STATUS_OK)
		return status;
	return SparkIndexerTopk(ops, queue, c->t[2], c->t[3], c->u[0], c->u[3], c->u[4]);
}

static SparkStatus IdxApplyCand(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	SparkIndexerParams params;
	if (c->ish == 0 || c->u[0] == 0u || c->u[1] == 0u || c->u[2] == 0u)
		return IndexerRefuse("apply_candidates", "a shape, rows, a score stride and a block size");
	if (c->u[3] == 0u || c->u[3] > SPARK_INDEXER_MAX_TOPK)
		return IndexerRefuse("apply_candidates", "between 1 and 2048 candidate blocks");
	memset(&params, 0, sizeof(params));
	params.rows = c->u[0];
	params.score_stride = c->u[1];
	params.key_ratio = IndexerRatio(c->ish);
	params.candidate_block = c->u[2];
	params.topk = c->u[3];
	return SparkOpsIndexerCandidateMask(ops, queue, c->t[0], c->t[1], c->t[2], &params);
}

static SparkDeviceBinding IndexerBind(SparkTensor t, uint32_t access)
{
	SparkDeviceBinding b = { t.range, t.bytes, access };
	return b;
}

static uint32_t IndexerThreads(uint32_t width, uint32_t limit)
{
	const uint32_t n = (width + 31u) & ~31u;
	return n > limit ? limit : n;
}

static uint64_t IndexerRowBytes(uint32_t rows, uint32_t stride, uint32_t width)
{
	return ((uint64_t)(rows - 1u) * stride + width) * 2u;
}

static SparkStatus IdxHeadScale(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	const SparkPosHeadScaleParams *params = (const SparkPosHeadScaleParams *)c->p;
	const SparkTensor *bias = c->opt[0];
	SparkPosHeadScaleParams launch = *params;
	const uint64_t w = (uint64_t)params->heads * params->head_dimension;
	const uint64_t vbytes = IndexerRowBytes(params->rows, params->row_stride, (uint32_t)w);
	const uint64_t hbytes = (uint64_t)params->heads * 4u;
	if (params->rows == 0u || params->heads == 0u || params->head_dimension == 0u || params->row_stride < w)
		return IndexerRefuse("head_scale", "rows, heads, head dimension and stride");
	if (c->t[0].bytes < vbytes || c->t[1].bytes < hbytes || c->t[2].bytes < (uint64_t)params->rows * 4u)
		return IndexerRefuse("head_scale", "valid buffers");
	if (bias != 0 && bias->bytes < hbytes)
		return IndexerRefuse("head_scale", "valid bias buffer");
	launch.has_bias = bias != 0 ? 1u : 0u;
	const SparkDeviceBinding b[4] = {
		IndexerBind(c->t[0], SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE),
		IndexerBind(c->t[1], SPARK_DEVICE_BIND_READ),
		IndexerBind(bias != 0 ? *bias : c->t[1], SPARK_DEVICE_BIND_READ),
		IndexerBind(c->t[2], SPARK_DEVICE_BIND_READ)
	};
	return SparkOpsLaunch(ops, queue, SPARK_OPS_POS_HEAD_SCALE, params->heads, params->rows, 1u,
		IndexerThreads(params->head_dimension, 256u), &launch, sizeof(launch), b, 4u);
}

static SparkStatus IdxLayerNorm(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	const SparkNormParams *params = (const SparkNormParams *)c->p;
	const SparkTensor *bias = c->opt[0];
	SparkNormParams launch = *params;
	const uint64_t ibytes = IndexerRowBytes(params->rows, params->input_stride, params->dimension);
	const uint64_t obytes = IndexerRowBytes(params->rows, params->output_stride, params->dimension);
	const uint64_t wbytes = (uint64_t)params->dimension * 2u;
	if (params->rows == 0u || params->dimension == 0u)
		return IndexerRefuse("layernorm_bf16", "rows and dimension");
	if (c->t[0].bytes < ibytes || c->t[1].bytes < wbytes || c->t[2].bytes < obytes)
		return IndexerRefuse("layernorm_bf16", "valid buffers");
	if (bias != 0 && bias->bytes < wbytes)
		return IndexerRefuse("layernorm_bf16", "valid bias buffer");
	launch.has_addend = bias != 0 ? 1u : 0u;
	const SparkDeviceBinding b[4] = {
		IndexerBind(c->t[0], SPARK_DEVICE_BIND_READ), IndexerBind(c->t[1], SPARK_DEVICE_BIND_READ),
		IndexerBind(bias != 0 ? *bias : c->t[1], SPARK_DEVICE_BIND_READ),
		IndexerBind(c->t[2], SPARK_DEVICE_BIND_WRITE)
	};
	return SparkOpsLaunch(ops, queue, SPARK_OPS_LAYERNORM_BF16, params->rows, 1u, 1u,
		IndexerThreads(params->dimension, 1024u), &launch, sizeof(launch), b, 4u);
}

static SparkStatus IdxAffineNorm(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	const SparkAffineNormParams *params = (const SparkAffineNormParams *)c->p;
	const SparkTensor *weight = c->opt[0], *res_ab = c->opt[1];
	const uint32_t ie = (params->flags & SPARK_AFFINE_NORM_INPUT_F32) != 0u ? 4u : 2u;
	const uint32_t f32_out = SPARK_AFFINE_NORM_MIX_F32 | SPARK_AFFINE_NORM_OUT_F32 | SPARK_AFFINE_NORM_ADD_OUT;
	const uint32_t oe = (params->flags & f32_out) != 0u ? 4u : 2u;
	const uint64_t ib = ((uint64_t)(params->rows - 1u) * params->input_stride + params->dimension) * ie;
	const uint64_t ob = ((uint64_t)(params->rows - 1u) * params->output_stride + params->dimension) * oe;
	const uint64_t wb = (uint64_t)params->dimension * 4u;
	const uint32_t rw_flags = SPARK_AFFINE_NORM_MIX_F32 | SPARK_AFFINE_NORM_ADD_OUT;
	const uint32_t oa = (params->flags & rw_flags) != 0u
		? (SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE) : SPARK_DEVICE_BIND_WRITE;
	if (params->rows == 0u || params->dimension == 0u || c->t[0].bytes < ib || c->t[1].bytes < ob)
		return IndexerRefuse("affine_norm", "rows, dimension and valid input/output buffers");
	if ((params->flags & SPARK_AFFINE_NORM_HAS_WEIGHT) != 0u && (weight == 0 || weight->bytes < wb))
		return IndexerRefuse("affine_norm", "valid weight buffer");
	if ((params->flags & SPARK_AFFINE_NORM_MIX_F32) != 0u && (res_ab == 0 || res_ab->bytes < 2u * wb))
		return IndexerRefuse("affine_norm", "valid residual coefficient buffer");
	const SparkDeviceBinding b[4] = {
		IndexerBind(c->t[0], SPARK_DEVICE_BIND_READ),
		IndexerBind(weight != 0 ? *weight : c->t[0], SPARK_DEVICE_BIND_READ),
		IndexerBind(res_ab != 0 ? *res_ab : c->t[0], SPARK_DEVICE_BIND_READ),
		IndexerBind(c->t[1], oa)
	};
	return SparkOpsLaunch(ops, queue, SPARK_OPS_RMSNORM_AFFINE, params->rows, 1u, 1u,
		IndexerThreads(params->dimension, 1024u), params, sizeof(*params), b, 4u);
}

static uint32_t IndexerWindowOk(const SparkOpsCall *c, const SparkCompressParams *p)
{
	const uint32_t coff = p->overlap != 0u ? 2u : 1u;
	const uint32_t need_st = p->overlap != 0u ? 9u : 3u;
	if (p->rows == 0u || p->width == 0u || p->sequences == 0u || p->ratio < 2u)
		return 0u;
	if (p->state_stride < need_st * p->width || c->t[3].bytes < (uint64_t)p->state_stride * 4u)
		return 0u;
	if (c->t[2].bytes < (uint64_t)p->ratio * coff * p->width * 4u)
		return 0u;
	if (c->opt[0] != 0)
		return 1u;
	const uint64_t fbytes = (uint64_t)p->rows * coff * p->width * 4u;
	return c->t[0].bytes >= fbytes && c->t[1].bytes >= fbytes && c->t[5].bytes >= (uint64_t)p->rows * p->width * 2u;
}

static SparkStatus IdxCompressWin(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsCall *c)
{
	const SparkCompressParams *params = (const SparkCompressParams *)c->p;
	const SparkTensor *row_map = c->opt[0];
	SparkCompressParams launch = *params;
	if (c->seq == 0 || params->sequences != c->seq->sequences || IndexerWindowOk(c, params) == 0u)
		return IndexerRefuse("kv_compress_window", "valid window compression parameters and buffers");
	launch.mapped = row_map != 0 ? 1u : 0u;
	const SparkDeviceBinding b[9] = {
		IndexerBind(c->t[0], SPARK_DEVICE_BIND_READ), IndexerBind(c->t[1], SPARK_DEVICE_BIND_READ),
		IndexerBind(c->t[2], SPARK_DEVICE_BIND_READ),
		IndexerBind(c->t[3], SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE),
		IndexerBind(c->t[4], SPARK_DEVICE_BIND_READ), IndexerBind(c->seq->row_begin, SPARK_DEVICE_BIND_READ),
		IndexerBind(c->seq->state_index, SPARK_DEVICE_BIND_READ),
		IndexerBind(row_map != 0 ? *row_map : c->t[4], SPARK_DEVICE_BIND_READ),
		IndexerBind(row_map == 0 ? c->t[5] : c->t[0],
			row_map == 0 ? SPARK_DEVICE_BIND_WRITE : SPARK_DEVICE_BIND_READ)
	};
	return SparkOpsLaunch(ops, queue, SPARK_OPS_KV_COMPRESS_WINDOW, (params->width + 255u) / 256u,
		params->sequences, 1u, 256u, &launch, sizeof(launch), b, 9u);
}

SparkStatus SparkOpsHadamard128(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor data, uint64_t rows)
{
	const SparkScaleParams p = { .count = rows, .scale = 0.08838834764831845f, .multiply = 0.0f };
	if (rows == 0u || rows > UINT32_MAX || data.bytes < rows * 128u * 2u)
		return IndexerRefuse("hadamard_128", "positive rows and valid bf16 buffer");
	const SparkDeviceBinding b[1] = { IndexerBind(data, SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE) };
	return SparkOpsLaunch(ops, queue, SPARK_OPS_HADAMARD_128, (uint32_t)rows, 1u, 1u, 128u, &p, sizeof(p), b, 1u);
}

SparkStatus SparkIndexerDispatch(SparkDeviceOps *ops, SparkDeviceQueue *queue, uint32_t id, const SparkOpsCall *c)
{
	typedef SparkStatus (*IdxFn)(SparkDeviceOps *, SparkDeviceQueue *, const SparkOpsCall *);
	static const IdxFn kFns[15] = {
		IdxHeadScale, IdxLayerNorm, IdxAffineNorm, IdxCompressWin, IdxStore,
		IdxScore, IdxTopk, IdxSelect, IdxAttention, IdxScorePooled,
		IdxExpandPools, IdxAttentionExtra, IdxPoolKeys, IdxCandBlocks, IdxApplyCand
	};
	return (c != 0 && id < 15u) ? kFns[id](ops, queue, c) : SPARK_STATUS_INVALID_ARGUMENT;
}
