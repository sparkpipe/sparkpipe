#pragma once

#include <stdint.h>
#include <math.h>
#include "inference/kernels/kv_shard.h"
#include "sparkpipe/spark_gpu.h"

#define LM_LATENT_SHARD_WARPS 8u
#define LM_LATENT_SHARD_THREADS (LM_LATENT_SHARD_WARPS * 32u)
#define LM_LATENT_SHARD_UNROLL 2u
#define LM_LATENT_SHARD_LIST_CAPACITY 4096u
#define LM_LATENT_SHARD_RECORD_FLOATS(latent) ((latent) + 2u)

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmLatentShardSplitLaunch(
	SparkKvShard shard, const uint32_t *selected_positions, uint32_t selected_count, const uint32_t *row_position,
	uint32_t *split_positions, uint32_t *split_offsets, uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u || selected_positions == 0 || split_positions == 0 || split_offsets == 0 || shard.degree == 0u ||
		shard.degree > SPARK_KV_SHARD_MAX_DEGREE || shard.grain == 0u || selected_count > LM_LATENT_SHARD_LIST_CAPACITY )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_attn_latent_shard_split_256(rows, 1u, 1u, 0u, 1u, stream,
		shard.degree, shard.rank, shard.grain, selected_positions, selected_count, row_position, split_positions,
			split_offsets);
}

static inline SparkGpuError LmLatentShardPartialHeadsLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t latent, uint32_t rope,
	LmKvAnyView any_cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank,
	uint32_t total_heads, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale,
	float *partials, uint64_t partial_rank_stride, uint32_t record_heads, uint32_t record_copies,
	uint32_t rows, SparkGpuStream stream, const uint32_t *split_positions, const uint32_t *split_offsets,
	uint32_t heads_per_block_limit, const uint32_t *fork_positions, const uint32_t *slot_offsets)
{
	uint32_t per_block;
	if ( rows == 0u || heads_per_rank == 0u || query_bf16 == 0 || partials == 0 ||
		record_heads == 0u || record_copies == 0u || total_heads % record_heads != 0u ||
		(fork_positions == 0) != (slot_offsets == 0) ||
		SparkKvShardValid(any_cache.shard, page_slots) == 0u ||
		(selected_positions != 0 && selected_count > LM_LATENT_SHARD_LIST_CAPACITY) ||
		query_rank_stride < (uint64_t)rows * heads_per_rank * (latent + rope) ||
		partial_rank_stride < (uint64_t)rows * record_heads * LM_LATENT_SHARD_RECORD_FLOATS(latent) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	per_block = heads_per_block_limit >= 2u && total_heads % 2u == 0u ? 2u : 1u;
	while ( per_block > 1u && (uint64_t)rows * (total_heads / per_block) < 48u )
		per_block /= 2u;
	const uint32_t shared = selected_positions != 0 && split_positions == 0 ? (selected_count + 32u) * 4u : 0u;
	const uint32_t gx = total_heads / per_block;
	if ( rope == 64u )
		return per_block == 2u
			? AttnSharedSkl2_sh_attn_latent_partial_512_64_h2(gx, rows, 1u, shared, 1u, stream, &any_cache, query_bf16,
				query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, selected_positions,
				selected_count, dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies, split_positions,
				split_offsets, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes)
			: AttnSharedSkl2_sh_attn_latent_partial_512_64_h1(gx, rows, 1u, shared, 1u, stream, &any_cache, query_bf16,
				query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, selected_positions,
				selected_count, dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies, split_positions,
				split_offsets, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes);
	return per_block == 2u
		? AttnSharedSkl2_sh_attn_latent_partial_512_0_h2(gx, rows, 1u, shared, 1u, stream, &any_cache, query_bf16,
			query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, selected_positions, selected_count,
			dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies, split_positions, split_offsets,
			fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes)
		: AttnSharedSkl2_sh_attn_latent_partial_512_0_h1(gx, rows, 1u, shared, 1u, stream, &any_cache, query_bf16,
			query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, selected_positions, selected_count,
			dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies, split_positions, split_offsets,
			fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes);
}

static inline SparkGpuError LmLatentShardFoldLaunchC(uint32_t latent, const float *partials, uint64_t source_stride,
	uint32_t sources, uint32_t heads_per_rank, float *running, uint32_t rows, uint32_t first, SparkGpuStream stream)
{
	if ( rows == 0u || heads_per_rank == 0u || sources == 0u || sources > SPARK_KV_SHARD_MAX_DEGREE || partials == 0 ||
		running == 0 ||
		source_stride < (uint64_t)rows * heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(latent) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_attn_latent_fold_256(rows, heads_per_rank, 1u, 0u, 1u, stream,
		partials, source_stride, sources, heads_per_rank, running, latent, first);
}

static inline SparkGpuError LmLatentShardMergeLaunchC(uint32_t latent, const float *partials, uint64_t source_stride,
	uint32_t sources, uint32_t heads_per_rank, uint16_t *output_bf16, uint32_t rows, SparkGpuStream stream,
	const float *sinks)
{
	if ( rows == 0u || heads_per_rank == 0u || sources == 0u || sources > SPARK_KV_SHARD_MAX_DEGREE || partials == 0 ||
		output_bf16 == 0 ||
		source_stride < (uint64_t)rows * heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(latent) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_attn_latent_merge_256(rows, heads_per_rank, 1u, 0u, 1u, stream,
		partials, source_stride, sources, heads_per_rank, output_bf16, latent, sinks);
}

#endif
