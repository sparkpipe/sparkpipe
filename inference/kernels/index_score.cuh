#pragma once

#include "runtime/launch.h"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/route_skl2.cuh"
#include <math.h>
#include <stdint.h>
#ifdef __cplusplus
#include <type_traits>
#endif
#include "sparkpipe/spark_gpu.h"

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

static inline uint32_t LmIndexScoreRowsPerBlock(uint32_t rows)
{
	return rows >= LM_INDEX_SCORE_SHARED_MIN_ROWS ? LM_INDEX_SCORE_SHARED_ROWS : 1u;
}

static inline SparkGpuError LmIndexKeysFp8LaunchC(uint32_t index_dim, const uint16_t *keys_bf16, uint32_t count, uint8_t *keys_fp8, float *key_scales, SparkGpuStream stream)
{
	if ( keys_bf16 == 0 || keys_fp8 == 0 || key_scales == 0 )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( count == 0u )
		return SPARK_GPU_SUCCESS;
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2_idx_keys_fp8_256((count + 7u) / 8u, 1u, 1u, 0u, 1u, stream, keys_bf16, count, keys_fp8, key_scales, index_dim);
#else
	(void)index_dim; (void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline SparkGpuError LmIndexQueryFp8LaunchC(uint32_t index_heads, uint32_t index_dim, const uint16_t *query_bf16, const uint16_t *head_weight_bf16, uint32_t rows, float weight_scale, uint8_t *query_fp8, float *head_weight, SparkGpuStream stream)
{
	const uint64_t pairs = (uint64_t)rows * index_heads;
	if ( query_bf16 == 0 || head_weight_bf16 == 0 || query_fp8 == 0 || head_weight == 0 )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( rows == 0u )
		return SPARK_GPU_SUCCESS;
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2_idx_query_fp8_256((uint32_t)((pairs + 7u) / 8u), 1u, 1u, 0u, 1u, stream, query_bf16, head_weight_bf16, (uint32_t)pairs, weight_scale, query_fp8, head_weight, index_dim);
#else
	(void)index_dim; (void)weight_scale; (void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline SparkGpuError LmWeightedSparseScoreFp8LaunchC(uint32_t index_heads, uint32_t index_dim, const uint8_t *query_fp8, const float *head_weight, LmIndexScoreFp8Keys keys, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t rows, uint32_t score_stride, float *scores, SparkGpuStream stream)
{
	if ( rows == 0u || score_stride == 0u )
		return SPARK_GPU_SUCCESS;
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	const LmKvShardView shard_view = { keys.pages, { 1u, 0u, 1u } };
	return RouteSkl2_idx_score_fp8_256(LmIndexScoreBlocks(score_stride), rows, 1u, 0u, 1u, stream,
		query_fp8, head_weight, &shard_view, keys.values, keys.scales,
		sequence_of_row, context_length, row_position, rows, score_stride, scores, index_heads, index_dim);
#else
	(void)index_heads; (void)index_dim; (void)query_fp8; (void)head_weight; (void)keys;
	(void)sequence_of_row; (void)context_length; (void)row_position; (void)scores; (void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline SparkGpuError LmWeightedSparseScoreLaunchC(
	uint32_t page_slots, uint32_t slot_bytes, uint32_t index_heads, uint32_t index_dim,
	uint32_t round_bf16, uint32_t weight_f32, const uint8_t *packed_keys, LmKvShardView shard_view,
	const uint16_t *index_query_bf16, const void *head_weight, const uint32_t *sequence_of_row,
	const uint32_t *context_length, const uint32_t *row_position, uint32_t rows, uint32_t score_stride,
	float qk_scale, float *scores, SparkGpuStream stream, const uint32_t *fork_positions, const uint32_t *slot_offsets, uint32_t dense_limit)
{
	if ( (fork_positions == 0) != (slot_offsets == 0) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( rows == 0u || score_stride == 0u )
		return SPARK_GPU_SUCCESS;
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	const uint32_t gx = LmIndexScoreBlocks(score_stride);
	if ( packed_keys != 0 )
	{
		if ( fork_positions != 0 )
			return SPARK_GPU_ERROR_INVALID_VALUE;
		if ( weight_f32 != 0u )
			return round_bf16 != 0u
				? RouteSkl2_idx_score_bf16_packed_r16_w32(gx, rows, 1u, 0u, 1u, stream, index_query_bf16, head_weight, &shard_view, packed_keys, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores, fork_positions, slot_offsets, dense_limit, index_heads, index_dim, page_slots, slot_bytes)
				: RouteSkl2_idx_score_bf16_packed_f32_w32(gx, rows, 1u, 0u, 1u, stream, index_query_bf16, head_weight, &shard_view, packed_keys, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores, fork_positions, slot_offsets, dense_limit, index_heads, index_dim, page_slots, slot_bytes);
		return round_bf16 != 0u
			? RouteSkl2_idx_score_bf16_packed_r16_w16(gx, rows, 1u, 0u, 1u, stream, index_query_bf16, head_weight, &shard_view, packed_keys, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores, fork_positions, slot_offsets, dense_limit, index_heads, index_dim, page_slots, slot_bytes)
			: RouteSkl2_idx_score_bf16_packed_f32_w16(gx, rows, 1u, 0u, 1u, stream, index_query_bf16, head_weight, &shard_view, packed_keys, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores, fork_positions, slot_offsets, dense_limit, index_heads, index_dim, page_slots, slot_bytes);
	}
	if ( weight_f32 != 0u )
		return round_bf16 != 0u
			? RouteSkl2_idx_score_bf16_paged_r16_w32(gx, rows, 1u, 0u, 1u, stream, index_query_bf16, head_weight, &shard_view, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores, fork_positions, slot_offsets, dense_limit, index_heads, index_dim, page_slots, slot_bytes)
			: RouteSkl2_idx_score_bf16_paged_f32_w32(gx, rows, 1u, 0u, 1u, stream, index_query_bf16, head_weight, &shard_view, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores, fork_positions, slot_offsets, dense_limit, index_heads, index_dim, page_slots, slot_bytes);
	return round_bf16 != 0u
		? RouteSkl2_idx_score_bf16_paged_r16_w16(gx, rows, 1u, 0u, 1u, stream, index_query_bf16, head_weight, &shard_view, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores, fork_positions, slot_offsets, dense_limit, index_heads, index_dim, page_slots, slot_bytes)
		: RouteSkl2_idx_score_bf16_paged_f32_w16(gx, rows, 1u, 0u, 1u, stream, index_query_bf16, head_weight, &shard_view, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores, fork_positions, slot_offsets, dense_limit, index_heads, index_dim, page_slots, slot_bytes);
#else
	(void)page_slots; (void)slot_bytes; (void)index_heads; (void)index_dim; (void)round_bf16; (void)weight_f32;
	(void)packed_keys; (void)shard_view; (void)index_query_bf16; (void)head_weight; (void)sequence_of_row;
	(void)context_length; (void)row_position; (void)qk_scale; (void)scores; (void)stream; (void)dense_limit;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#ifdef __cplusplus
static inline const LmKvView &LmIndexScorePages(const LmKvView &view) { return view; }
static inline const LmKvView &LmIndexScorePages(const LmKvShardView &view) { return view.pages; }
static inline const LmKvView &LmIndexScorePages(const LmIndexScorePackedView &view) { return view.pages; }

static inline LmKvShardView LmIndexScoreToShardView(const LmKvView &view) { LmKvShardView out = { view, { 1u, 0u, 1u } }; return out; }
static inline LmKvShardView LmIndexScoreToShardView(const LmKvShardView &view) { return view; }
static inline LmKvShardView LmIndexScoreToShardView(const LmIndexScorePackedView &view) { LmKvShardView out = { view.pages, view.shard }; return out; }

template<class Pages> static constexpr uint32_t LmIndexScoreStagedView(void) { return 0u; }
template<> constexpr uint32_t LmIndexScoreStagedView<LmIndexScorePackedView>(void) { return 1u; }

template<uint32_t INDEX_DIM>
static inline SparkGpuError LmIndexKeysFp8Launch(const uint16_t *keys_bf16, uint32_t count, uint8_t *keys_fp8, float *key_scales, SparkGpuStream stream)
{
	static_assert(INDEX_DIM % (4u * LM_WARP_LANES) == 0u, "whole four-byte groups a lane");
	return LmIndexKeysFp8LaunchC(INDEX_DIM, keys_bf16, count, keys_fp8, key_scales, stream);
}

template<uint32_t INDEX_HEADS, uint32_t INDEX_DIM>
static inline SparkGpuError LmIndexQueryFp8Launch(const uint16_t *query_bf16, const uint16_t *head_weight_bf16, uint32_t rows, float weight_scale, uint8_t *query_fp8, float *head_weight, SparkGpuStream stream)
{
	static_assert(INDEX_DIM % (4u * LM_WARP_LANES) == 0u, "whole four-byte groups a lane");
	return LmIndexQueryFp8LaunchC(INDEX_HEADS, INDEX_DIM, query_bf16, head_weight_bf16, rows, weight_scale, query_fp8, head_weight, stream);
}

template<uint32_t INDEX_HEADS, uint32_t INDEX_DIM>
static inline SparkGpuError LmWeightedSparseScoreFp8Launch(const uint8_t *query_fp8, const float *head_weight, LmIndexScoreFp8Keys keys, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t rows, uint32_t score_stride, float *scores, SparkGpuStream stream)
{
	static_assert(INDEX_HEADS % 16u == 0u && INDEX_DIM % 16u == 0u, "whole 16-wide tiles");
	return LmWeightedSparseScoreFp8LaunchC(INDEX_HEADS, INDEX_DIM, query_fp8, head_weight, keys, sequence_of_row, context_length, row_position, rows, score_stride, scores, stream);
}

template<class Geometry, uint32_t INDEX_HEADS, uint32_t INDEX_DIM, class Pages, bool ROUND_BF16 = false, class Weight = uint16_t>
static inline SparkGpuError LmWeightedSparseScoreLaunch(const uint16_t *index_query_bf16, const Weight *head_weight, Pages index_view, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t rows, uint32_t score_stride, float qk_scale, float *scores, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0, uint32_t dense_limit = 0u)
{
	static_assert(INDEX_HEADS % 16u == 0u && INDEX_DIM % 16u == 0u, "whole 16-wide tiles");
	const uint8_t *packed = 0;
	if constexpr ( LmIndexScoreStagedView<Pages>() != 0u )
		packed = index_view.keys;
	return LmWeightedSparseScoreLaunchC(Geometry::kPageSlots, Geometry::kSlotBytes, INDEX_HEADS, INDEX_DIM,
		ROUND_BF16 ? 1u : 0u, std::is_same<Weight, float>::value ? 1u : 0u, packed, LmIndexScoreToShardView(index_view),
		index_query_bf16, head_weight, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores,
		stream, fork_positions, slot_offsets, dense_limit);
}
#endif
