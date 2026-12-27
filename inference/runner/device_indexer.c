#include "inference/runner/device_indexer.h"

#include <stdio.h>
#include <string.h>

static SparkStatus IndexerRefuse(const char *operation, const char *reason)
{
	fprintf(stderr,"device_indexer: %s refused: %s\n",operation,reason);
	return(SPARK_STATUS_INVALID_ARGUMENT);
}

static uint32_t IndexerRatio(const SparkIndexerShape *shape)
{
	return(shape->key_ratio != 0u ? shape->key_ratio : 1u);
}

static uint32_t IndexerShapeKnown(const SparkIndexerShape *shape)
{
	return(shape != 0 && shape->heads != 0u && shape->heads <= SPARK_INDEXER_MAX_HEADS && shape->head_dimension != 0u &&
		shape->head_dimension <= SPARK_INDEXER_MAX_HEAD_DIM && shape->key_norm <= SPARK_INDEXER_NORM_LAYER ? 1u : 0u);
}

static uint32_t IndexerCacheKnown(const SparkIndexerCache *cache)
{
	return(cache != 0 && cache->page_slots != 0u && cache->pages_per_sequence != 0u && cache->pool_pages != 0u ? 1u : 0u);
}

uint32_t SparkIndexerSlotPitch(const SparkIndexerShape *shape, uint32_t gated)
{
	return(shape != 0 ? shape->head_dimension * (gated != 0u ? 2u : 1u) : 0u);
}

uint32_t SparkIndexerExpandWidth(const SparkIndexerShape *shape)
{
	return(shape != 0 ? shape->topk * IndexerRatio(shape) + IndexerRatio(shape) - 1u : 0u);
}

static void IndexerParams(const SparkIndexerShape *shape, const SparkIndexerCache *cache, uint32_t rows, uint32_t score_stride, uint32_t gated,
	SparkIndexerParams *params)
{
	memset(params,0,sizeof(*params));
	params->rows = rows;
	params->heads = shape->heads;
	params->head_dimension = shape->head_dimension;
	params->key_norm = shape->key_norm;
	params->key_norm_epsilon = shape->key_norm_epsilon;
	params->score_scale = shape->score_scale;
	params->topk = shape->topk;
	params->key_ratio = IndexerRatio(shape);
	params->query_stride = shape->query_stride != 0u ? shape->query_stride : shape->heads * shape->head_dimension;
	params->weight_stride = shape->weight_shared != 0u ? 0u : shape->weight_stride != 0u ? shape->weight_stride : shape->heads;
	params->weight_f32 = shape->weight_f32 != 0u ? 1u : 0u;
	params->heads_in_order = shape->heads_in_order != 0u ? 1u : 0u;
	params->round_bf16 = shape->round_bf16 != 0u ? 1u : 0u;
	params->key_stride = shape->key_stride != 0u ? shape->key_stride : shape->head_dimension;
	params->score_stride = score_stride;
	params->weight_scale = shape->weight_scale;
	params->gate_stride = shape->gate_stride != 0u ? shape->gate_stride : shape->head_dimension;
	if ( cache != 0 )
	{
		params->page_slots = cache->page_slots;
		params->pages_per_sequence = cache->pages_per_sequence;
		params->pool_pages = cache->pool_pages;
		params->slot_pitch = cache->slot_pitch != 0u ? cache->slot_pitch : SparkIndexerSlotPitch(shape,gated);
		params->page_pitch = cache->page_pitch != 0u ? cache->page_pitch : cache->page_slots * params->slot_pitch;
	}
}

uint64_t SparkIndexerCacheBytes(const SparkIndexerShape *shape, uint32_t pool_pages, uint32_t page_slots)
{
	if ( IndexerShapeKnown(shape) == 0u )
		return(0u);
	return((uint64_t)pool_pages * page_slots * shape->head_dimension * sizeof(uint16_t));
}

uint32_t SparkIndexerScoreStride(uint32_t positions)
{
	const uint64_t stride = ((uint64_t)positions + SPARK_INDEXER_SCORE_ALIGN - 1u) / SPARK_INDEXER_SCORE_ALIGN * SPARK_INDEXER_SCORE_ALIGN;
	return(positions != 0u && stride <= 0xffffffffu ? (uint32_t)stride : 0u);
}

uint64_t SparkIndexerScoreBytes(uint32_t rows, uint32_t score_stride)
{
	return((uint64_t)rows * score_stride * sizeof(float));
}

uint64_t SparkIndexerSelectedBytes(uint32_t rows, uint32_t topk)
{
	return((uint64_t)rows * topk * sizeof(uint32_t));
}

uint64_t SparkIndexerAttentionScratchBytes(uint32_t rows, uint32_t heads, uint32_t value_dimension, uint32_t topk)
{
	return(SparkOpsAttentionGatherScratchBytes(rows,heads,value_dimension,topk));
}

uint32_t SparkIndexerVisibleKeys(const SparkIndexerShape *shape, uint32_t position)
{
	return(position == SPARK_INDEXER_NONE ? 0u : (position + 1u) / IndexerRatio(shape));
}

static void IndexerFillRope(const SparkHeadRopeParams *rope, SparkIndexerParams *params)
{
	if ( rope == 0 ) return;
	params->rope_dimension = rope->rope_dimension;
	params->rope_rounding = rope->rope_rounding;
	params->rope_interleaved = rope->interleaved;
	params->rope_scale = rope->scale;
	memcpy(params->inverse_frequency,rope->inverse_frequency,sizeof(params->inverse_frequency));
}

static SparkStatus IndexerStore(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkIndexerCache *cache, SparkTensor keys,
	const SparkTensor *gates, const SparkTensor *norm_weight, const SparkTensor *norm_bias, const SparkHeadRopeParams *rope, SparkTensor sequence_of_row,
	SparkTensor rope_positions, SparkTensor store_positions, const SparkIndexerShape *shape, uint32_t rows)
{
	SparkIndexerParams params;
	if ( IndexerShapeKnown(shape) == 0u || IndexerCacheKnown(cache) == 0u || rows == 0u )
		return(IndexerRefuse("store_keys","a known index shape, a configured cache and rows"));
	if ( rope != 0 && (rope->rope_dimension > shape->head_dimension || rope->rope_dimension % 2u != 0u) )
		return(IndexerRefuse("store_keys","the rope part is an even width inside the index key"));
	IndexerParams(shape,cache,rows,0u,gates != 0 ? 1u : 0u,&params);
	params.has_gate = gates != 0 ? 1u : 0u;
	params.has_weight = norm_weight != 0 ? 1u : 0u;
	params.has_bias = norm_bias != 0 ? 1u : 0u;
	IndexerFillRope(rope,&params);
	return(SparkOpsIndexerStoreKeys(ops,queue,keys,gates,norm_weight,norm_bias,sequence_of_row,rope_positions,store_positions,cache->page_table,cache->pool,
		&params));
}

SparkStatus SparkIndexerStoreKeys(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkIndexerCache *cache, SparkTensor keys,
	const SparkTensor *norm_weight, const SparkTensor *norm_bias, const SparkHeadRopeParams *rope, SparkTensor sequence_of_row,
	SparkTensor rope_positions, SparkTensor store_positions, const SparkIndexerShape *shape, uint32_t rows)
{
	return(IndexerStore(ops,queue,cache,keys,0,norm_weight,norm_bias,rope,sequence_of_row,rope_positions,store_positions,shape,rows));
}

SparkStatus SparkIndexerStoreGatedKeys(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkIndexerCache *cache, SparkTensor keys,
	SparkTensor gates, const SparkTensor *norm_weight, const SparkTensor *norm_bias, const SparkHeadRopeParams *rope, SparkTensor sequence_of_row,
	SparkTensor rope_positions, SparkTensor store_positions, const SparkIndexerShape *shape, uint32_t rows)
{
	return(IndexerStore(ops,queue,cache,keys,&gates,norm_weight,norm_bias,rope,sequence_of_row,rope_positions,store_positions,shape,rows));
}

SparkStatus SparkIndexerScorePooledNorm(SparkDeviceOps *ops, SparkDeviceQueue *queue,
	const SparkIndexerCache *cache, SparkTensor query, SparkTensor head_weight, SparkTensor ape,
	const SparkIndexerPooledNorm *norm, SparkTensor sequence_of_row, SparkTensor row_positions,
	SparkTensor scores, const SparkIndexerShape *shape, uint32_t rows, uint32_t score_stride)
{
	SparkIndexerParams params;
	const SparkHeadRopeParams *rope = norm != 0 ? norm->rope : 0;
	if ( IndexerShapeKnown(shape) == 0u || IndexerCacheKnown(cache) == 0u || rows == 0u ||
		score_stride == 0u || IndexerRatio(shape) < 2u )
		return(IndexerRefuse("score_pooled",
			"a known index shape with at least two positions per pool, a cache, rows and a score stride"));
	if ( rope != 0 && (rope->rope_dimension > shape->head_dimension || rope->rope_dimension % 2u != 0u) )
		return(IndexerRefuse("score_pooled","the rope part is an even width inside the index key"));
	IndexerParams(shape,cache,rows,score_stride,1u,&params);
	params.has_weight = norm != 0 && norm->weight != 0 ? 1u : 0u;
	params.has_bias = norm != 0 && norm->bias != 0 ? 1u : 0u;
	IndexerFillRope(rope,&params);
	return(SparkOpsIndexerScorePooled(ops,queue,query,head_weight,ape,norm,cache->pool,
		cache->page_table,sequence_of_row,row_positions,scores,&params));
}

SparkStatus SparkIndexerScorePooled(SparkDeviceOps *ops, SparkDeviceQueue *queue,
	const SparkIndexerCache *cache, SparkTensor query, SparkTensor head_weight, SparkTensor ape,
	SparkTensor sequence_of_row, SparkTensor row_positions, SparkTensor scores,
	const SparkIndexerShape *shape, uint32_t rows, uint32_t score_stride)
{
	SparkIndexerShape raw = *shape;
	raw.key_norm = SPARK_INDEXER_NORM_NONE;
	return SparkIndexerScorePooledNorm(ops,queue,cache,query,head_weight,ape,0,sequence_of_row,
		row_positions,scores,&raw,rows,score_stride);
}

SparkStatus SparkIndexerExpandPools(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor selected_pools, SparkTensor row_positions,
	SparkTensor selected, const SparkIndexerShape *shape, uint32_t rows, uint32_t width)
{
	SparkIndexerParams params;
	if ( shape == 0 || rows == 0u || shape->topk == 0u || width < SparkIndexerExpandWidth(shape) )
		return(IndexerRefuse("expand_pools","a shape with selected pools, rows and a width that holds every pool's positions and the open pool"));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.topk = shape->topk;
	params.key_ratio = IndexerRatio(shape);
	params.expand_width = width;
	return(SparkOpsIndexerExpandPools(ops,queue,selected_pools,row_positions,selected,&params));
}

SparkStatus SparkIndexerScore(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkIndexerCache *cache, SparkTensor query,
	SparkTensor head_weight, SparkTensor sequence_of_row, SparkTensor row_positions, SparkTensor scores, const SparkIndexerShape *shape,
	uint32_t rows, uint32_t score_stride)
{
	SparkIndexerParams params;
	if ( IndexerShapeKnown(shape) == 0u || IndexerCacheKnown(cache) == 0u || rows == 0u || score_stride == 0u ||
		(shape->round_bf16 != 0u && (shape->heads_in_order == 0u || shape->weight_scale != 0.0f)) )
		return(IndexerRefuse("score","a known index shape, a configured cache, rows, a score stride and BF16 rounding only on the in-order head sum"));
	IndexerParams(shape,cache,rows,score_stride,0u,&params);
	return(SparkOpsIndexerScore(ops,queue,query,head_weight,cache->pool,cache->page_table,sequence_of_row,row_positions,scores,&params));
}

SparkStatus SparkIndexerTopk(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor scores, SparkTensor selected, uint32_t rows,
	uint32_t score_stride, uint32_t topk)
{
	SparkIndexerParams params;
	if ( rows == 0u || score_stride == 0u || topk == 0u || topk > SPARK_INDEXER_MAX_TOPK )
		return(IndexerRefuse("topk","rows, a score stride and between 1 and 2048 selected keys"));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.score_stride = score_stride;
	params.topk = topk;
	return(SparkOpsIndexerTopk(ops,queue,scores,selected,&params));
}

SparkStatus SparkIndexerSelect(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkIndexerCache *cache, SparkTensor query,
	SparkTensor head_weight, SparkTensor sequence_of_row, SparkTensor row_positions, SparkTensor scores, SparkTensor selected,
	const SparkIndexerShape *shape, uint32_t rows, uint32_t score_stride)
{
	SparkStatus status = SparkIndexerScore(ops,queue,cache,query,head_weight,sequence_of_row,row_positions,scores,shape,rows,score_stride);
	if ( status != SPARK_STATUS_OK )
		return(status);
	return(SparkIndexerTopk(ops,queue,scores,selected,rows,score_stride,shape->topk));
}

SparkStatus SparkIndexerAttention(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsPaged *paged, SparkTensor query, SparkTensor gate,
	const SparkTensor *sinks, SparkTensor selected, uint32_t topk, uint32_t key_ratio, SparkTensor partial, SparkTensor output,
	const SparkAttentionParams *params)
{
	SparkAttentionParams launch;
	if ( paged == 0 || params == 0 || topk == 0u || topk > SPARK_INDEXER_MAX_TOPK + SPARK_INDEXER_MAX_RATIO )
		return(IndexerRefuse("attention","a paged cache, attention parameters and between 1 and 2048 selected keys, plus an expanded open pool"));
	launch = *params;
	launch.gather_keys = topk;
	launch.gather_ratio = key_ratio != 0u ? key_ratio : 1u;
	return(SparkOpsAttentionGather(ops,queue,paged,query,gate,sinks,selected,partial,output,&launch));
}

uint64_t SparkIndexerPoolWindowBytes(const SparkIndexerShape *shape)
{
	if ( IndexerShapeKnown(shape) == 0u || IndexerRatio(shape) < 2u )
		return(0u);
	return((uint64_t)(IndexerRatio(shape) - 1u) * shape->head_dimension * sizeof(uint16_t));
}

SparkStatus SparkIndexerPoolKeys(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor window, const SparkOpsSequences *sequences, SparkTensor keys,
	SparkTensor pooled, const SparkIndexerShape *shape, uint32_t rows)
{
	SparkIndexerParams params;
	if ( IndexerShapeKnown(shape) == 0u || IndexerRatio(shape) < 2u || rows == 0u )
		return(IndexerRefuse("pool_keys","a known index shape with at least two keys per pool and rows"));
	IndexerParams(shape,0,rows,0u,0u,&params);
	return(SparkOpsIndexerPoolKeys(ops,queue,window,sequences,keys,pooled,&params));
}

uint64_t SparkIndexerAttentionExtraScratchBytes(uint32_t rows, uint32_t heads, uint32_t positions, uint32_t window, uint32_t topk)
{
	return(SparkOpsAttentionExtraGatherScratchBytes(rows,heads,positions,window,topk));
}

SparkStatus SparkIndexerAttentionExtra(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsPaged *paged, const SparkOpsPaged *extra,
	SparkTensor query, const SparkTensor *sinks, SparkTensor selected, uint32_t topk, SparkTensor partial, SparkTensor output,
	const SparkAttentionParams *params, const uint32_t *host_positions)
{
	SparkAttentionParams launch;
	if ( paged == 0 || extra == 0 || params == 0 || topk == 0u || topk > SPARK_INDEXER_MAX_TOPK )
		return(IndexerRefuse("attention_extra","both paged ranges, attention parameters and between 1 and 2048 selected keys"));
	launch = *params;
	launch.gather_keys = topk;
	launch.gather_ratio = 1u;
	return(SparkOpsAttentionExtraGather(ops,queue,paged,extra,query,sinks,selected,partial,output,&launch,host_positions));
}

uint32_t SparkIndexerBlockStride(uint32_t score_stride, uint32_t block_size)
{
	return(block_size != 0u ? SparkIndexerScoreStride((uint32_t)(((uint64_t)score_stride + block_size - 1u) / block_size)) : 0u);
}

SparkStatus SparkIndexerCandidateBlocks(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor scores, SparkTensor row_positions, SparkTensor blocks,
	SparkTensor candidates, const SparkIndexerShape *shape, uint32_t rows, uint32_t score_stride, uint32_t block_size, uint32_t block_stride,
	uint32_t candidate_blocks)
{
	SparkIndexerParams params;
	SparkStatus status;
	if ( shape == 0 || rows == 0u || score_stride == 0u || block_size == 0u || block_stride == 0u || candidate_blocks == 0u ||
		candidate_blocks > SPARK_INDEXER_MAX_TOPK )
		return(IndexerRefuse("candidate_blocks","a shape, rows, a score stride, a block size and stride and between 1 and 2048 candidate blocks"));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.score_stride = score_stride;
	params.key_ratio = IndexerRatio(shape);
	params.candidate_block = block_size;
	params.block_stride = block_stride;
	status = SparkOpsIndexerBlockMax(ops,queue,scores,row_positions,blocks,&params);
	if ( status != SPARK_STATUS_OK )
		return(status);
	return(SparkIndexerTopk(ops,queue,blocks,candidates,rows,block_stride,candidate_blocks));
}

SparkStatus SparkIndexerApplyCandidates(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor scores, SparkTensor row_positions, SparkTensor candidates,
	const SparkIndexerShape *shape, uint32_t rows, uint32_t score_stride, uint32_t block_size, uint32_t candidate_blocks)
{
	SparkIndexerParams params;
	if ( shape == 0 || rows == 0u || score_stride == 0u || block_size == 0u || candidate_blocks == 0u || candidate_blocks > SPARK_INDEXER_MAX_TOPK )
		return(IndexerRefuse("apply_candidates","a shape, rows, a score stride, a block size and between 1 and 2048 candidate blocks"));
	memset(&params,0,sizeof(params));
	params.rows = rows;
	params.score_stride = score_stride;
	params.key_ratio = IndexerRatio(shape);
	params.candidate_block = block_size;
	params.topk = candidate_blocks;
	return(SparkOpsIndexerCandidateMask(ops,queue,scores,row_positions,candidates,&params));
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

SparkStatus SparkOpsHeadScale(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor values, SparkTensor scale,
	const SparkTensor *bias, SparkTensor positions, const SparkPosHeadScaleParams *params)
{
	SparkPosHeadScaleParams launch = *params;
	const uint64_t w = (uint64_t)params->heads * params->head_dimension;
	const uint64_t vbytes = IndexerRowBytes(params->rows,params->row_stride,(uint32_t)w);
	const uint64_t hbytes = (uint64_t)params->heads * 4u;
	if ( params->rows == 0u || params->heads == 0u || params->head_dimension == 0u || params->row_stride < w )
		return IndexerRefuse("head_scale","rows, heads, head dimension and stride");
	if ( values.bytes < vbytes || scale.bytes < hbytes || positions.bytes < (uint64_t)params->rows * 4u ||
		(bias != 0 && bias->bytes < hbytes) )
		return IndexerRefuse("head_scale","valid buffers");
	launch.has_bias = bias != 0 ? 1u : 0u;
	const SparkDeviceBinding b[4] = {
		IndexerBind(values,SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE),
		IndexerBind(scale,SPARK_DEVICE_BIND_READ),
		IndexerBind(bias != 0 ? *bias : scale,SPARK_DEVICE_BIND_READ),
		IndexerBind(positions,SPARK_DEVICE_BIND_READ)
	};
	return SparkOpsLaunch(ops,queue,SPARK_OPS_POS_HEAD_SCALE,params->heads,params->rows,1u,
		IndexerThreads(params->head_dimension,256u),&launch,sizeof(launch),b,4u);
}

SparkStatus SparkOpsLayerNorm(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input, SparkTensor weight,
	const SparkTensor *bias, SparkTensor output, const SparkNormParams *params)
{
	SparkNormParams launch = *params;
	const uint64_t ibytes = IndexerRowBytes(params->rows,params->input_stride,params->dimension);
	const uint64_t obytes = IndexerRowBytes(params->rows,params->output_stride,params->dimension);
	const uint64_t wbytes = (uint64_t)params->dimension * 2u;
	if ( params->rows == 0u || params->dimension == 0u )
		return IndexerRefuse("layernorm_bf16","rows and dimension");
	if ( input.bytes < ibytes || weight.bytes < wbytes || output.bytes < obytes || (bias != 0 && bias->bytes < wbytes) )
		return IndexerRefuse("layernorm_bf16","valid buffers");
	launch.has_addend = bias != 0 ? 1u : 0u;
	const SparkDeviceBinding b[4] = {
		IndexerBind(input,SPARK_DEVICE_BIND_READ), IndexerBind(weight,SPARK_DEVICE_BIND_READ),
		IndexerBind(bias != 0 ? *bias : weight,SPARK_DEVICE_BIND_READ),
		IndexerBind(output,SPARK_DEVICE_BIND_WRITE)
	};
	return SparkOpsLaunch(ops,queue,SPARK_OPS_LAYERNORM_BF16,params->rows,1u,1u,
		IndexerThreads(params->dimension,1024u),&launch,sizeof(launch),b,4u);
}

SparkStatus SparkOpsAffineNorm(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input,
	const SparkTensor *weight, const SparkTensor *res_ab, SparkTensor output, const SparkAffineNormParams *params)
{
	const uint32_t ie = (params->flags & SPARK_AFFINE_NORM_INPUT_F32) != 0u ? 4u : 2u;
	const uint32_t f32_out = SPARK_AFFINE_NORM_MIX_F32 | SPARK_AFFINE_NORM_OUT_F32 | SPARK_AFFINE_NORM_ADD_OUT;
	const uint32_t oe = (params->flags & f32_out) != 0u ? 4u : 2u;
	const uint64_t ib = ((uint64_t)(params->rows - 1u) * params->input_stride + params->dimension) * ie;
	const uint64_t ob = ((uint64_t)(params->rows - 1u) * params->output_stride + params->dimension) * oe;
	const uint64_t wb = (uint64_t)params->dimension * 4u;
	const uint32_t oa = (params->flags & (SPARK_AFFINE_NORM_MIX_F32 | SPARK_AFFINE_NORM_ADD_OUT)) != 0u
		? (SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE) : SPARK_DEVICE_BIND_WRITE;
	if ( params->rows == 0u || params->dimension == 0u || input.bytes < ib || output.bytes < ob )
		return IndexerRefuse("affine_norm","rows, dimension and valid input/output buffers");
	if ( ((params->flags & SPARK_AFFINE_NORM_HAS_WEIGHT) != 0u && (weight == 0 || weight->bytes < wb)) ||
		((params->flags & SPARK_AFFINE_NORM_MIX_F32) != 0u && (res_ab == 0 || res_ab->bytes < 2u * wb)) )
		return IndexerRefuse("affine_norm","valid weight and residual coefficient buffers");
	const SparkDeviceBinding b[4] = {
		IndexerBind(input,SPARK_DEVICE_BIND_READ),
		IndexerBind(weight != 0 ? *weight : input,SPARK_DEVICE_BIND_READ),
		IndexerBind(res_ab != 0 ? *res_ab : input,SPARK_DEVICE_BIND_READ),
		IndexerBind(output,oa)
	};
	return SparkOpsLaunch(ops,queue,SPARK_OPS_RMSNORM_AFFINE,params->rows,1u,1u,
		IndexerThreads(params->dimension,1024u),params,sizeof(*params),b,4u);
}

static uint32_t IndexerWindowOk(SparkTensor kv, SparkTensor score, SparkTensor ape, SparkTensor state,
	const SparkTensor *row_map, SparkTensor pooled, const SparkCompressParams *p)
{
	const uint32_t coff = p->overlap != 0u ? 2u : 1u;
	const uint32_t need_st = p->overlap != 0u ? 9u : 3u;
	if ( p->rows == 0u || p->width == 0u || p->sequences == 0u || p->ratio < 2u )
		return 0u;
	if ( p->state_stride < need_st * p->width || state.bytes < (uint64_t)p->state_stride * 4u )
		return 0u;
	if ( ape.bytes < (uint64_t)p->ratio * coff * p->width * 4u )
		return 0u;
	if ( row_map != 0 )
		return 1u;
	const uint64_t fbytes = (uint64_t)p->rows * coff * p->width * 4u;
	return kv.bytes >= fbytes && score.bytes >= fbytes && pooled.bytes >= (uint64_t)p->rows * p->width * 2u;
}

SparkStatus SparkOpsKvCompressWindow(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor kv, SparkTensor score,
	SparkTensor ape, SparkTensor state, const SparkOpsSequences *sequences, SparkTensor positions,
	const SparkTensor *row_map, SparkTensor pooled, const SparkCompressParams *params)
{
	SparkCompressParams launch = *params;
	if ( sequences == 0 || params->sequences != sequences->sequences ||
		IndexerWindowOk(kv,score,ape,state,row_map,pooled,params) == 0u )
		return IndexerRefuse("kv_compress_window","valid window compression parameters and buffers");
	launch.mapped = row_map != 0 ? 1u : 0u;
	const SparkDeviceBinding b[9] = {
		IndexerBind(kv,SPARK_DEVICE_BIND_READ), IndexerBind(score,SPARK_DEVICE_BIND_READ),
		IndexerBind(ape,SPARK_DEVICE_BIND_READ), IndexerBind(state,SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE),
		IndexerBind(positions,SPARK_DEVICE_BIND_READ), IndexerBind(sequences->row_begin,SPARK_DEVICE_BIND_READ),
		IndexerBind(sequences->state_index,SPARK_DEVICE_BIND_READ),
		IndexerBind(row_map != 0 ? *row_map : positions,SPARK_DEVICE_BIND_READ),
		IndexerBind(row_map == 0 ? pooled : kv,row_map == 0 ? SPARK_DEVICE_BIND_WRITE : SPARK_DEVICE_BIND_READ)
	};
	return SparkOpsLaunch(ops,queue,SPARK_OPS_KV_COMPRESS_WINDOW,(params->width + 255u) / 256u,
		params->sequences,1u,256u,&launch,sizeof(launch),b,9u);
}

SparkStatus SparkOpsHadamard128(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor data, uint64_t rows)
{
	const SparkScaleParams p = { .count = rows, .scale = 0.08838834764831845f, .multiply = 0.0f };
	if ( rows == 0u || rows > UINT32_MAX || data.bytes < rows * 128u * 2u )
		return IndexerRefuse("hadamard_128","positive rows and valid bf16 buffer");
	const SparkDeviceBinding b[1] = { IndexerBind(data,SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE) };
	return SparkOpsLaunch(ops,queue,SPARK_OPS_HADAMARD_128,(uint32_t)rows,1u,1u,128u,&p,sizeof(p),b,1u);
}
