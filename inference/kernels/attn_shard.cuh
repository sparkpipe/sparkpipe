#pragma once

#include <stdint.h>
#include <math.h>

#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/dtype.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/shard_reduce.cuh"
#include "sparkpipe/spark_gpu.h"

#define LM_LATENT_SHARD_WARPS 8u
#define LM_LATENT_SHARD_THREADS (LM_LATENT_SHARD_WARPS * 32u)
#define LM_LATENT_SHARD_UNROLL 2u
#define LM_LATENT_SHARD_LIST_CAPACITY 4096u
#define LM_LATENT_SHARD_RECORD_FLOATS(latent) ((latent) + 2u)

static inline uint32_t LmLatentShardHeadsPerBlock(uint32_t heads_per_rank)
{
	return heads_per_rank % 4u == 0u ? 4u : heads_per_rank % 2u == 0u ? 2u : 1u;
}

#if defined(__CUDACC__) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmLatentShardSplitLaunch(
	SparkKvShard shard,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	const uint32_t *row_position,
	uint32_t *split_positions,
	uint32_t *split_offsets,
	uint32_t rows,
	SparkGpuStream stream)
{
	if (rows == 0u || selected_positions == 0 || split_positions == 0 || split_offsets == 0 || shard.degree == 0u ||
		shard.degree > SPARK_KV_SHARD_MAX_DEGREE || shard.grain == 0u || selected_count > LM_LATENT_SHARD_LIST_CAPACITY)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_latent_shard_split_256, dim3(rows, 1u, 1u), LM_LATENT_SHARD_THREADS, 0u, stream,
		shard.degree, shard.rank, shard.grain, selected_positions, selected_count, row_position, split_positions, split_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardPartialHeadsLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint64_t query_rank_stride,
	uint32_t heads_per_rank,
	uint32_t total_heads,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	uint32_t dense_limit,
	float qk_scale,
	float *partials,
	uint64_t partial_rank_stride,
	uint32_t record_heads,
	uint32_t record_copies,
	uint32_t rows,
	SparkGpuStream stream,
	const uint32_t *split_positions = 0,
	const uint32_t *split_offsets = 0,
	uint32_t heads_per_block_limit = 4u,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0)
{
	static_assert(LATENT == 512u && (ROPE == 64u || ROPE == 0u), "shared latent shard partial serves 512+(0|64)");
	uint32_t per_block;
	if (rows == 0u || heads_per_rank == 0u || query_bf16 == 0 || partials == 0 ||
		record_heads == 0u || record_copies == 0u || total_heads % record_heads != 0u ||
		(fork_positions == 0) != (slot_offsets == 0) ||
		SparkKvShardValid(cache.shard, Geometry::kPageSlots) == 0u ||
		(selected_positions != 0 && selected_count > LM_LATENT_SHARD_LIST_CAPACITY) ||
		query_rank_stride < (uint64_t)rows * heads_per_rank * (LATENT + ROPE) ||
		partial_rank_stride < (uint64_t)rows * record_heads * LM_LATENT_SHARD_RECORD_FLOATS(LATENT))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	per_block = heads_per_block_limit >= 2u && total_heads % 2u == 0u ? 2u : 1u;
	while (per_block > 1u && (uint64_t)rows * (total_heads / per_block) < 48u)
		per_block /= 2u;
	const LmKvAnyView any_cache = LmKvToAnyView(cache);
	const uint32_t shared = selected_positions != 0 && split_positions == 0 ? (selected_count + 32u) * 4u : 0u;
	const uint32_t kid = ROPE == 64u
		? (per_block == 2u ? (uint32_t)ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h2 : (uint32_t)ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h1)
		: (per_block == 2u ? (uint32_t)ATTNSHAREDSKL2_sh_attn_latent_partial_512_0_h2 : (uint32_t)ATTNSHAREDSKL2_sh_attn_latent_partial_512_0_h1);
	return AttnSharedSkl2Launch(kid, dim3(total_heads / per_block, rows, 1u), LM_LATENT_SHARD_THREADS, shared, stream,
		any_cache, query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position,
		selected_positions, selected_count, dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies,
		split_positions, split_offsets, fork_positions, slot_offsets, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardPartialLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint64_t query_rank_stride,
	uint32_t heads_per_rank,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	uint32_t dense_limit,
	float qk_scale,
	float *partials,
	uint64_t partial_rank_stride,
	uint32_t rows,
	SparkGpuStream stream,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0)
{
	return LmLatentShardPartialHeadsLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, query_rank_stride, heads_per_rank,
		heads_per_rank * cache.shard.degree, sequence_of_row, context_length, row_position, selected_positions, selected_count,
		dense_limit, qk_scale, partials, partial_rank_stride, heads_per_rank, 1u, rows, stream, (const uint32_t *)0, (const uint32_t *)0,
		4u, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardPartialOwnHeadsLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint32_t heads_per_rank,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	uint32_t dense_limit,
	float qk_scale,
	float *partials,
	uint32_t rows,
	SparkGpuStream stream)
{
	return LmLatentShardPartialHeadsLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, (uint64_t)rows * heads_per_rank * (LATENT + ROPE),
		heads_per_rank, heads_per_rank, sequence_of_row, context_length, row_position, selected_positions, selected_count, dense_limit,
		qk_scale, partials, (uint64_t)rows * heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(LATENT), heads_per_rank, 1u, rows, stream);
}

template<uint32_t LATENT>
static inline SparkGpuError LmLatentShardFoldLaunch(
	const float *partials,
	uint64_t source_stride,
	uint32_t sources,
	uint32_t heads_per_rank,
	float *running,
	uint32_t rows,
	uint32_t first,
	SparkGpuStream stream)
{
	if (rows == 0u || heads_per_rank == 0u || sources == 0u || sources > SPARK_KV_SHARD_MAX_DEGREE || partials == 0 || running == 0 ||
		source_stride < (uint64_t)rows * heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(LATENT))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_latent_fold_256, dim3(rows, heads_per_rank, 1u), LM_LATENT_SHARD_THREADS, 0u, stream,
		partials, source_stride, sources, heads_per_rank, running, LATENT, first);
}

template<uint32_t LATENT>
static inline SparkGpuError LmLatentShardMergeLaunch(
	const float *partials,
	uint64_t source_stride,
	uint32_t sources,
	uint32_t heads_per_rank,
	uint16_t *output_bf16,
	uint32_t rows,
	SparkGpuStream stream,
	const float *sinks = 0)
{
	if (rows == 0u || heads_per_rank == 0u || sources == 0u || sources > SPARK_KV_SHARD_MAX_DEGREE || partials == 0 || output_bf16 == 0 ||
		source_stride < (uint64_t)rows * heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(LATENT))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_latent_merge_256, dim3(rows, heads_per_rank, 1u), LM_LATENT_SHARD_THREADS, 0u, stream,
		partials, source_stride, sources, heads_per_rank, output_bf16, LATENT, sinks);
}
#endif
