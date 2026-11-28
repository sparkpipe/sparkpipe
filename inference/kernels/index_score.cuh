#pragma once

#include "runtime/launch.h"
#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/mma.cuh"
#include "inference/kernels/activation.cuh"
#include "inference/kernels/route_skl2.cuh"
#include <math.h>
#include <stdint.h>
#include <type_traits>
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

struct LmIndexScorePackedView
{
	LmKvView pages;
	SparkKvShard shard;
	const uint8_t *keys;
};

struct LmIndexScoreFp8Keys
{
	LmKvView pages;
	const uint8_t *values;
	const float *scales;
};

static __host__ __device__ __forceinline__ uint32_t LmIndexScoreBlocks(uint32_t positions)
{
	return((positions + LM_INDEX_SCORE_BLOCK_POSITIONS - 1u) / LM_INDEX_SCORE_BLOCK_POSITIONS);
}

static __host__ __device__ __forceinline__ uint32_t LmIndexScoreRowsPerBlock(uint32_t rows)
{
	return(rows >= LM_INDEX_SCORE_SHARED_MIN_ROWS ? LM_INDEX_SCORE_SHARED_ROWS : 1u);
}

static __host__ __device__ __forceinline__ const LmKvView &LmIndexScorePages(const LmKvView &view) { return(view); }
static __host__ __device__ __forceinline__ const LmKvView &LmIndexScorePages(const LmKvShardView &view) { return(view.pages); }
static __host__ __device__ __forceinline__ const LmKvView &LmIndexScorePages(const LmIndexScorePackedView &view) { return(view.pages); }

static __host__ __device__ __forceinline__ LmKvShardView LmIndexScoreToShardView(const LmKvView &view)
{
	LmKvShardView out = { view, { 1u, 0u, 1u } };
	return(out);
}
static __host__ __device__ __forceinline__ LmKvShardView LmIndexScoreToShardView(const LmKvShardView &view) { return(view); }
static __host__ __device__ __forceinline__ LmKvShardView LmIndexScoreToShardView(const LmIndexScorePackedView &view)
{
	LmKvShardView out = { view.pages, view.shard };
	return(out);
}

template<class Pages>
static constexpr uint32_t LmIndexScoreStagedView(void) { return(0u); }
template<>
constexpr uint32_t LmIndexScoreStagedView<LmIndexScorePackedView>(void) { return(1u); }

template<uint32_t INDEX_DIM>
static inline SparkGpuError LmIndexKeysFp8Launch(const uint16_t *keys_bf16, uint32_t count, uint8_t *keys_fp8, float *key_scales, SparkGpuStream stream)
{
	static_assert(INDEX_DIM % (4u * LM_WARP_LANES) == 0u, "whole four-byte groups a lane");
	if ( keys_bf16 == 0 || keys_fp8 == 0 || key_scales == 0 )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( count == 0u )
		return(SPARK_GPU_SUCCESS);
#if defined(__CUDACC__) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2Launch(ROUTESKL2_idx_keys_fp8_256, dim3((count + 7u) / 8u), 256u, stream,
		(const uint32_t *)keys_bf16, count, (uint32_t *)keys_fp8, key_scales, INDEX_DIM);
#else
	(void)stream;
	return(SPARK_GPU_ERROR_NOT_SUPPORTED);
#endif
}

template<uint32_t INDEX_HEADS, uint32_t INDEX_DIM>
static inline SparkGpuError LmIndexQueryFp8Launch(const uint16_t *query_bf16, const uint16_t *head_weight_bf16, uint32_t rows, float weight_scale, uint8_t *query_fp8,
	float *head_weight, SparkGpuStream stream)
{
	static_assert(INDEX_DIM % (4u * LM_WARP_LANES) == 0u, "whole four-byte groups a lane");
	const uint64_t pairs = (uint64_t)rows * INDEX_HEADS;
	if ( query_bf16 == 0 || head_weight_bf16 == 0 || query_fp8 == 0 || head_weight == 0 )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( rows == 0u )
		return(SPARK_GPU_SUCCESS);
#if defined(__CUDACC__) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2Launch(ROUTESKL2_idx_query_fp8_256, dim3((uint32_t)((pairs + 7u) / 8u)), 256u, stream,
		(const uint32_t *)query_bf16, head_weight_bf16, (uint32_t)pairs, weight_scale, (uint32_t *)query_fp8, head_weight, INDEX_DIM);
#else
	(void)weight_scale; (void)stream;
	return(SPARK_GPU_ERROR_NOT_SUPPORTED);
#endif
}

template<uint32_t INDEX_HEADS, uint32_t INDEX_DIM>
static inline SparkGpuError LmWeightedSparseScoreFp8Launch(const uint8_t *query_fp8, const float *head_weight, LmIndexScoreFp8Keys keys,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t rows, uint32_t score_stride, float *scores,
	SparkGpuStream stream)
{
	static_assert(INDEX_HEADS % 16u == 0u && INDEX_DIM % 16u == 0u, "whole 16-wide tiles");
	if ( rows == 0u || score_stride == 0u )
		return(SPARK_GPU_SUCCESS);
#if defined(__CUDACC__) && !defined(LM_HOST_CUDA_PRELUDE)
	const LmKvShardView shard_view = LmIndexScoreToShardView(keys.pages);
	return RouteSkl2Launch(ROUTESKL2_idx_score_fp8_256, dim3(LmIndexScoreBlocks(score_stride), rows), 256u, stream,
		(const uint32_t *)query_fp8, (const uint32_t *)head_weight, shard_view, keys.values, keys.scales,
		sequence_of_row, context_length, row_position, rows, score_stride, scores, INDEX_HEADS, INDEX_DIM);
#else
	(void)query_fp8; (void)head_weight; (void)keys; (void)sequence_of_row; (void)context_length; (void)row_position; (void)scores; (void)stream;
	return(SPARK_GPU_ERROR_NOT_SUPPORTED);
#endif
}

template<class Geometry, uint32_t INDEX_HEADS, uint32_t INDEX_DIM, class Pages, bool ROUND_BF16 = false, class Weight = uint16_t>
static inline SparkGpuError LmWeightedSparseScoreLaunch(const uint16_t *index_query_bf16, const Weight *head_weight, Pages index_view, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t rows, uint32_t score_stride, float qk_scale, float *scores, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0, uint32_t dense_limit = 0u)
{
	static_assert(INDEX_HEADS % 16u == 0u && INDEX_DIM % 16u == 0u, "whole 16-wide tiles");
	if ( (fork_positions == 0) != (slot_offsets == 0) )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( rows == 0u || score_stride == 0u )
		return(SPARK_GPU_SUCCESS);
#if defined(__CUDACC__) && !defined(LM_HOST_CUDA_PRELUDE)
	const LmKvShardView shard_view = LmIndexScoreToShardView(index_view);
	constexpr bool kWeightF32 = std::is_same<Weight, float>::value;
	if constexpr ( LmIndexScoreStagedView<Pages>() != 0u )
	{
		if ( fork_positions != 0 )
			return(SPARK_GPU_ERROR_INVALID_VALUE);
		constexpr uint32_t kid = kWeightF32
			? (ROUND_BF16 ? ROUTESKL2_idx_score_bf16_packed_r16_w32 : ROUTESKL2_idx_score_bf16_packed_f32_w32)
			: (ROUND_BF16 ? ROUTESKL2_idx_score_bf16_packed_r16_w16 : ROUTESKL2_idx_score_bf16_packed_f32_w16);
		return RouteSkl2Launch(kid, dim3(LmIndexScoreBlocks(score_stride), rows), 256u, stream,
			(const uint32_t *)index_query_bf16, (const uint32_t *)head_weight, shard_view, index_view.keys,
			sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores,
			fork_positions, slot_offsets, dense_limit, INDEX_HEADS, INDEX_DIM, Geometry::kPageSlots, Geometry::kSlotBytes);
	}
	else
	{
		constexpr uint32_t kid = kWeightF32
			? (ROUND_BF16 ? ROUTESKL2_idx_score_bf16_paged_r16_w32 : ROUTESKL2_idx_score_bf16_paged_f32_w32)
			: (ROUND_BF16 ? ROUTESKL2_idx_score_bf16_paged_r16_w16 : ROUTESKL2_idx_score_bf16_paged_f32_w16);
		return RouteSkl2Launch(kid, dim3(LmIndexScoreBlocks(score_stride), rows), 256u, stream,
			(const uint32_t *)index_query_bf16, (const uint32_t *)head_weight, shard_view,
			sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores,
			fork_positions, slot_offsets, dense_limit, INDEX_HEADS, INDEX_DIM, Geometry::kPageSlots, Geometry::kSlotBytes);
	}
#else
	(void)index_query_bf16; (void)head_weight; (void)index_view; (void)sequence_of_row; (void)context_length; (void)row_position; (void)qk_scale; (void)scores; (void)stream; (void)dense_limit;
	return(SPARK_GPU_ERROR_NOT_SUPPORTED);
#endif
}
