#pragma once

#include "inference/kernels/attn.cuh"
#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/mma.cuh"
#include "runtime/launch.h"
#include <math.h>
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

#define LM_PREFILL_ATTN_THREADS 256u
#define LM_PREFILL_ATTN_WARPS 8u
#define LM_PREFILL_ATTN_QUERIES 16u
#define LM_PREFILL_ATTN_TILE 32u
#define LM_PREFILL_ATTN_SCORE_STRIDE (LM_PREFILL_ATTN_TILE + 1u)
#define LM_PREFILL_ATTN_WEIGHT_STRIDE (LM_PREFILL_ATTN_TILE + 8u)
#define LM_PREFILL_ATTN_SHARED_LIMIT 101376u
#define LM_PREFILL_ATTN_COUNT_SHIFT 24u
#define LM_PREFILL_ATTN_ROW_MASK ((1u << LM_PREFILL_ATTN_COUNT_SHIFT) - 1u)
#define LM_PREFILL_ATTN_EMPTY_BLOCK 0xffffffffu
#define LM_PREFILL_ATTN_BLOCK_ROWS(heads) (LM_PREFILL_ATTN_QUERIES / (heads))
#define LM_PREFILL_ATTN_PARTIAL_STRIDE (LM_PREFILL_ATTN_TILE + 8u)
#define LM_PREFILL_UNION_THREADS 256u
#define LM_PREFILL_UNION_WINDOW 32768u

template<uint32_t DIM, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static __host__ __device__ constexpr uint32_t LmPrefillAttnSharedBytes(void)
{
	return(2u * LM_PREFILL_ATTN_TILE * DIM * 2u
		+ 2u * QUERIES * LM_PREFILL_ATTN_PARTIAL_STRIDE * 4u
		+ QUERIES * LM_PREFILL_ATTN_WEIGHT_STRIDE * 2u
		+ 3u * QUERIES * 4u
		+ 2u * LM_PREFILL_ATTN_TILE * 8u
		+ 2u * LM_PREFILL_ATTN_TILE * 4u);
}

template<uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static __host__ __device__ __forceinline__ uint64_t LmPrefillSparseUnionEntries(uint32_t table_blocks, uint32_t heads, uint32_t selected_count)
{
	return(heads == 0u || heads > QUERIES ? 0u : (uint64_t)table_blocks * (QUERIES / heads) * selected_count);
}

#if defined(__CUDACC__) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"
#include "inference/kernels/kv_shard.cuh"

template<uint32_t ROWS_PER_BLOCK, uint32_t SELECTED>
static inline SparkGpuError LmPrefillSparseUnionLaunch(
	uint32_t blocks,
	const uint32_t *selected,
	const uint32_t *row_position,
	uint32_t rows,
	const uint32_t *block_table,
	uint32_t union_capacity,
	uint32_t *union_positions,
	uint8_t *union_masks,
	uint32_t *union_counts,
	SparkGpuStream stream)
{
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_prefill_sparse_union_256, dim3(blocks, 1u, 1u), LM_PREFILL_UNION_THREADS, 0u, stream,
		selected, row_position, rows, block_table, union_capacity, union_positions, union_masks, union_counts, ROWS_PER_BLOCK, SELECTED);
}

template<uint32_t HEADS, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline SparkGpuError LmPrefillBlockTableLaunch(
	LmKvView cache,
	const uint32_t *sequence_of_row,
	uint32_t rows,
	uint32_t *block_table,
	uint32_t table_blocks,
	uint32_t *segment_ends,
	uint32_t segment_capacity,
	SparkGpuStream stream)
{
	constexpr uint32_t ROWS_PER_BLOCK = QUERIES / HEADS;
	static_assert(QUERIES % HEADS == 0u && ROWS_PER_BLOCK < (1u << (32u - LM_PREFILL_ATTN_COUNT_SHIFT)), "a block's row count fits its table entry");
	if (rows == 0u || sequence_of_row == 0 || block_table == 0 || table_blocks < (rows + ROWS_PER_BLOCK - 1u) / ROWS_PER_BLOCK)
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if (segment_ends != 0 && segment_capacity == 0u)
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_prefill_block_table_32, dim3(1u, 1u, 1u), 32u, 0u, stream,
		cache, sequence_of_row, rows, block_table, table_blocks, segment_ends, segment_capacity, ROWS_PER_BLOCK);
}

template<class Geometry, uint32_t LATENT, uint32_t ROPE, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline SparkGpuError LmLatentAttentionPrefillLaunch(
	const uint16_t *query_latent_bf16,
	const uint16_t *query_rope_bf16,
	LmKvView cache,
	const uint32_t *sequence_of_row,
	const uint32_t *row_position,
	uint32_t heads,
	float qk_scale,
	uint16_t *output_bf16,
	uint32_t rows,
	const uint32_t *block_table,
	uint32_t table_blocks,
	SparkGpuStream stream)
{
	static_assert(LATENT == 512u && ROPE == 64u && (QUERIES == 16u || QUERIES == 32u), "shared prefill attention serves 512+64 latent+rope");
	constexpr uint32_t ROWS_PER_BLOCK = QUERIES / 4u;
	constexpr uint32_t shared = 80000u;
	if (rows == 0u || query_latent_bf16 == 0 || query_rope_bf16 == 0 || sequence_of_row == 0 || row_position == 0 || output_bf16 == 0 ||
		(block_table != 0 && table_blocks == 0u) || heads != 4u)
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	const LmKvShardView single = { cache, { 1u, 0u, 1u } };
	const uint32_t blocks = block_table != 0 ? table_blocks : (rows + ROWS_PER_BLOCK - 1u) / ROWS_PER_BLOCK;
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_latent_prefill_q16_dense, dim3(blocks, QUERIES / 16u, 1u), LM_PREFILL_ATTN_THREADS, shared, stream,
		query_latent_bf16, query_rope_bf16, single, sequence_of_row, row_position, qk_scale, output_bf16, rows, block_table,
		(const uint32_t *)0, (const uint8_t *)0, (const uint32_t *)0, 0u, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
}

template<class Geometry, uint32_t LATENT, uint32_t ROPE, uint32_t SELECTED, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline SparkGpuError LmLatentAttentionSparsePrefillLaunch(
	const uint16_t *query_latent_bf16,
	const uint16_t *query_rope_bf16,
	LmKvView cache,
	const uint32_t *sequence_of_row,
	const uint32_t *row_position,
	uint32_t heads,
	float qk_scale,
	uint16_t *output_bf16,
	uint32_t rows,
	const uint32_t *block_table,
	uint32_t table_blocks,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	uint32_t *union_positions,
	uint8_t *union_masks,
	uint32_t *union_counts,
	uint64_t union_entries,
	SparkGpuStream stream)
{
	static_assert(LATENT == 512u && ROPE == 64u && (QUERIES == 16u || QUERIES == 32u), "shared sparse prefill attention serves 512+64 latent+rope");
	constexpr uint32_t ROWS_PER_BLOCK = QUERIES / 4u;
	constexpr uint32_t shared = 80000u;
	const uint32_t blocks = block_table != 0 ? table_blocks : (rows + ROWS_PER_BLOCK - 1u) / ROWS_PER_BLOCK;
	const uint32_t capacity = ROWS_PER_BLOCK * selected_count;
	if (heads != 4u || rows == 0u || query_latent_bf16 == 0 || query_rope_bf16 == 0 || sequence_of_row == 0 || row_position == 0 || output_bf16 == 0 ||
		selected_positions == 0 || selected_count == 0u || union_positions == 0 || union_masks == 0 || union_counts == 0 ||
		(block_table != 0 && table_blocks == 0u) || (uint64_t)blocks * capacity > union_entries || selected_count != SELECTED)
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	const SparkGpuError err = LmPrefillSparseUnionLaunch<ROWS_PER_BLOCK, SELECTED>(blocks, selected_positions, row_position, rows, block_table,
		capacity, union_positions, union_masks, union_counts, stream);
	if (err != SPARK_GPU_SUCCESS)
		return err;
	const LmKvShardView single = { cache, { 1u, 0u, 1u } };
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_latent_prefill_q16_sparse, dim3(blocks, QUERIES / 16u, 1u), LM_PREFILL_ATTN_THREADS, shared, stream,
		query_latent_bf16, query_rope_bf16, single, sequence_of_row, row_position, qk_scale, output_bf16, rows, block_table,
		union_positions, union_masks, union_counts, capacity, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
}
#endif
