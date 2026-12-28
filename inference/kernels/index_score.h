#pragma once

#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/route_skl2.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include <math.h>
#include <stdint.h>

#define LM_INDEX_SCORE_WARPS 8u
#define LM_INDEX_SCORE_THREADS (LM_INDEX_SCORE_WARPS * LM_WARP_LANES)
#define LM_INDEX_SCORE_TILE_POSITIONS 8u
#define LM_INDEX_SCORE_BLOCK_TILES 32u
#define LM_INDEX_SCORE_BLOCK_POSITIONS (LM_INDEX_SCORE_BLOCK_TILES * LM_INDEX_SCORE_TILE_POSITIONS)
#define LM_INDEX_SCORE_SHARED_ROWS 8u
#define LM_INDEX_SCORE_SHARED_MIN_ROWS 64u
#define LM_INDEX_SCORE_SLOTS_MIN_ROWS 8u
#define LM_INDEX_SCORE_STAGED_KEYS 128u
#define LM_INDEX_SCORE_STAGED_ROWS 64u
#define LM_INDEX_SCORE_STAGED_PAD 16u
#define LM_INDEX_FP8_KEY_FLOOR 1e-4f
#define LM_INDEX_FP8_QUERY_FLOOR 1e-10f
#define LM_INDEX_SCORE_STAGE_POSITIONS 32u
#define LM_INDEX_SCORE_STAGES 3u
#define LM_INDEX_SCORE_STAGE_PAD 16u

typedef struct LmIndexScorePackedView
{
	LmKvView pages;
	SparkKvShard shard;
	const uint8_t *keys;
} LmIndexScorePackedView;

typedef struct LmIndexScoreFp8Keys
{
	LmKvView pages;
	const uint8_t *values;
	const float *scales;
} LmIndexScoreFp8Keys;

static inline uint32_t LmIndexScoreBlocks(uint32_t positions)
{
	return (positions + LM_INDEX_SCORE_BLOCK_POSITIONS - 1u) / LM_INDEX_SCORE_BLOCK_POSITIONS;
}

static inline uint32_t LmIndexRowsPerBlock(uint32_t rows)
{
	return rows >= LM_INDEX_SCORE_SHARED_MIN_ROWS ? LM_INDEX_SCORE_SHARED_ROWS : 1u;
}

#define LmIndexScoreRowsPerBlock LmIndexRowsPerBlock

typedef struct LmIdxKeysReq
{
	uint32_t index_dim;
	const uint16_t *keys_bf16;
	uint32_t count;
	uint8_t *keys_fp8;
	float *key_scales;
	SparkGpuStream stream;
} LmIdxKeysReq;

static inline SparkGpuError LmIdxKeysRun(const LmIdxKeysReq *q)
{
	if ( q->keys_bf16 == 0 || q->keys_fp8 == 0 || q->key_scales == 0 )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( q->count == 0u )
		return SPARK_GPU_SUCCESS;
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	return RouteSkl2_idx_keys_fp8_256(
		(q->count + 7u) / 8u, 1u, 1u, 0u, 1u, q->stream,
		q->keys_bf16, q->count, q->keys_fp8, q->key_scales, q->index_dim);
#else
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#define LmIndexKeysFp8LaunchC(id_, kb_, cnt_, kf_, ks_, sm_) \
	LmIdxKeysRun(&(const LmIdxKeysReq){ (id_), (kb_), (cnt_), (kf_), (ks_), (sm_) })

typedef struct LmIdxQueryReq
{
	uint32_t index_heads;
	uint32_t index_dim;
	const uint16_t *query_bf16;
	const uint16_t *head_weight_bf16;
	uint32_t rows;
	float weight_scale;
	uint8_t *query_fp8;
	float *head_weight;
	SparkGpuStream stream;
} LmIdxQueryReq;

static inline SparkGpuError LmIdxQueryRun(const LmIdxQueryReq *q)
{
	const uint64_t pairs = (uint64_t)q->rows * q->index_heads;
	if ( q->query_bf16 == 0 || q->head_weight_bf16 == 0 || q->query_fp8 == 0 || q->head_weight == 0 )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( q->rows == 0u )
		return SPARK_GPU_SUCCESS;
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	return RouteSkl2_idx_query_fp8_256(
		(uint32_t)((pairs + 7u) / 8u), 1u, 1u, 0u, 1u, q->stream,
		q->query_bf16, q->head_weight_bf16, (uint32_t)pairs, q->weight_scale,
		q->query_fp8, q->head_weight, q->index_dim);
#else
	(void)pairs;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#define LmIndexQueryFp8LaunchC(ih_, id_, qb_, hwb_, rw_, ws_, qf_, hw_, sm_) \
	LmIdxQueryRun(&(const LmIdxQueryReq){ (ih_), (id_), (qb_), (hwb_), (rw_), (ws_), (qf_), (hw_), (sm_) })

typedef struct LmIdxScoreFpReq
{
	uint32_t index_heads;
	uint32_t index_dim;
	const uint8_t *query_fp8;
	const float *head_weight;
	LmIndexScoreFp8Keys keys;
	const uint32_t *sequence_of_row;
	const uint32_t *context_length;
	const uint32_t *row_position;
	uint32_t rows;
	uint32_t score_stride;
	float *scores;
	SparkGpuStream stream;
} LmIdxScoreFpReq;

static inline SparkGpuError LmIdxScoreFpRun(const LmIdxScoreFpReq *q)
{
	if ( q->rows == 0u || q->score_stride == 0u )
		return SPARK_GPU_SUCCESS;
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	const LmKvShardView shard_view = { q->keys.pages, { 1u, 0u, 1u } };
	return RouteSkl2_idx_score_fp8_256(
		LmIndexScoreBlocks(q->score_stride), q->rows, 1u, 0u, 1u, q->stream,
		q->query_fp8, q->head_weight, &shard_view, q->keys.values, q->keys.scales,
		q->sequence_of_row, q->context_length, q->row_position,
		q->rows, q->score_stride, q->scores, q->index_heads, q->index_dim);
#else
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#define LmWeightedSparseScoreFp8LaunchC(ih_, id_, qf_, hw_, ky_, sq_, cl_, rp_, rw_, ss_, sc_, sm_) \
	LmIdxScoreFpRun(&(const LmIdxScoreFpReq){ \
		(ih_), (id_), (qf_), (hw_), (ky_), (sq_), (cl_), (rp_), (rw_), (ss_), (sc_), (sm_) })

typedef struct LmIdxScoreReq
{
	uint32_t page_slots;
	uint32_t slot_bytes;
	uint32_t index_heads;
	uint32_t index_dim;
	uint32_t round_bf16;
	uint32_t weight_f32;
	const uint8_t *packed_keys;
	LmKvShardView shard_view;
	const uint16_t *index_query_bf16;
	const void *head_weight;
	const uint32_t *sequence_of_row;
	const uint32_t *context_length;
	const uint32_t *row_position;
	uint32_t rows;
	uint32_t score_stride;
	float qk_scale;
	float *scores;
	SparkGpuStream stream;
	const uint32_t *fork_positions;
	const uint32_t *slot_offsets;
	uint32_t dense_limit;
} LmIdxScoreReq;

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#define LM_IDX_PACKED_CALL(fn_, q_, gx_) \
	fn_((gx_), (q_)->rows, 1u, 0u, 1u, (q_)->stream, (q_)->index_query_bf16, (q_)->head_weight, \
		&(q_)->shard_view, (q_)->packed_keys, (q_)->sequence_of_row, (q_)->context_length, \
		(q_)->row_position, (q_)->rows, (q_)->score_stride, (q_)->qk_scale, (q_)->scores, \
		(q_)->fork_positions, (q_)->slot_offsets, (q_)->dense_limit, \
		(q_)->index_heads, (q_)->index_dim, (q_)->page_slots, (q_)->slot_bytes)

#define LM_IDX_PAGED_CALL(fn_, q_, gx_) \
	fn_((gx_), (q_)->rows, 1u, 0u, 1u, (q_)->stream, (q_)->index_query_bf16, (q_)->head_weight, \
		&(q_)->shard_view, (q_)->sequence_of_row, (q_)->context_length, \
		(q_)->row_position, (q_)->rows, (q_)->score_stride, (q_)->qk_scale, (q_)->scores, \
		(q_)->fork_positions, (q_)->slot_offsets, (q_)->dense_limit, \
		(q_)->index_heads, (q_)->index_dim, (q_)->page_slots, (q_)->slot_bytes)

static inline SparkGpuError LmIdxScorePacked(const LmIdxScoreReq *q, uint32_t gx)
{
	if ( q->fork_positions != 0 )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( q->weight_f32 != 0u )
		return q->round_bf16 != 0u
			? LM_IDX_PACKED_CALL(RouteSkl2_idx_score_bf16_packed_r16_w32, q, gx)
			: LM_IDX_PACKED_CALL(RouteSkl2_idx_score_bf16_packed_f32_w32, q, gx);
	return q->round_bf16 != 0u
		? LM_IDX_PACKED_CALL(RouteSkl2_idx_score_bf16_packed_r16_w16, q, gx)
		: LM_IDX_PACKED_CALL(RouteSkl2_idx_score_bf16_packed_f32_w16, q, gx);
}

static inline SparkGpuError LmIdxScorePaged(const LmIdxScoreReq *q, uint32_t gx)
{
	if ( q->weight_f32 != 0u )
		return q->round_bf16 != 0u
			? LM_IDX_PAGED_CALL(RouteSkl2_idx_score_bf16_paged_r16_w32, q, gx)
			: LM_IDX_PAGED_CALL(RouteSkl2_idx_score_bf16_paged_f32_w32, q, gx);
	return q->round_bf16 != 0u
		? LM_IDX_PAGED_CALL(RouteSkl2_idx_score_bf16_paged_r16_w16, q, gx)
		: LM_IDX_PAGED_CALL(RouteSkl2_idx_score_bf16_paged_f32_w16, q, gx);
}

#undef LM_IDX_PACKED_CALL
#undef LM_IDX_PAGED_CALL
#endif

static inline SparkGpuError LmIdxScoreRun(const LmIdxScoreReq *q)
{
	if ( (q->fork_positions == 0) != (q->slot_offsets == 0) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( q->rows == 0u || q->score_stride == 0u )
		return SPARK_GPU_SUCCESS;
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	const uint32_t gx = LmIndexScoreBlocks(q->score_stride);
	if ( q->packed_keys != 0 )
		return LmIdxScorePacked(q, gx);
	return LmIdxScorePaged(q, gx);
#else
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#define LmWeightedSparseScoreLaunchC( \
		ps_, sb_, ih_, id_, rb_, wf_, pk_, sv_, qb_, hw_, sq_, cl_, rp_, rw_, ss_, sc_, out_, sm_, fp_, so_, dl_) \
	LmIdxScoreRun(&(const LmIdxScoreReq){ \
		(ps_), (sb_), (ih_), (id_), (rb_), (wf_), (pk_), (sv_), (qb_), (hw_), (sq_), (cl_), \
		(rp_), (rw_), (ss_), (sc_), (out_), (sm_), (fp_), (so_), (dl_) })
