#pragma once

#include "inference/kernels/attn.cuh"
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

static inline uint32_t LmPrefillAttnSharedBytesC(uint32_t dim, uint32_t queries)
{
	return 2u * LM_PREFILL_ATTN_TILE * dim * 2u
		+ 2u * queries * LM_PREFILL_ATTN_PARTIAL_STRIDE * 4u
		+ queries * LM_PREFILL_ATTN_WEIGHT_STRIDE * 2u
		+ 3u * queries * 4u
		+ 2u * LM_PREFILL_ATTN_TILE * 8u
		+ 2u * LM_PREFILL_ATTN_TILE * 4u;
}

static inline uint64_t LmPrefillSparseUnionEntriesC(uint32_t queries, uint32_t table_blocks, uint32_t heads, uint32_t selected_count)
{
	return heads == 0u || heads > queries ? 0u : (uint64_t)table_blocks * (queries / heads) * selected_count;
}

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"
#include "inference/kernels/kv_shard.cuh"

static inline SparkGpuError LmPrefillSparseUnionLaunchC(
	uint32_t rows_per_block, uint32_t selected_n, uint32_t blocks,
	const uint32_t *selected, const uint32_t *row_position, uint32_t rows, const uint32_t *block_table,
	uint32_t union_capacity, uint32_t *union_positions, uint8_t *union_masks, uint32_t *union_counts, SparkGpuStream stream)
{
	return AttnSharedSkl2_sh_attn_prefill_sparse_union_256(blocks, 1u, 1u, 0u, 1u, stream,
		selected, row_position, rows, block_table, union_capacity, union_positions, union_masks, union_counts, rows_per_block, selected_n);
}

static inline SparkGpuError LmPrefillBlockTableLaunchC(
	uint32_t heads, uint32_t queries, LmKvView cache, const uint32_t *sequence_of_row, uint32_t rows,
	uint32_t *block_table, uint32_t table_blocks, uint32_t *segment_ends, uint32_t segment_capacity, SparkGpuStream stream)
{
	const uint32_t rpb = queries / heads;
	if ( rows == 0u || sequence_of_row == 0 || block_table == 0 || table_blocks < (rows + rpb - 1u) / rpb )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( segment_ends != 0 && segment_capacity == 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return AttnSharedSkl2_sh_attn_prefill_block_table_32(1u, 1u, 1u, 0u, 1u, stream,
		&cache, sequence_of_row, rows, block_table, table_blocks, segment_ends, segment_capacity, rpb);
}

static inline SparkGpuError LmLatentAttentionPrefillLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t queries,
	const uint16_t *query_latent_bf16, const uint16_t *query_rope_bf16, LmKvView cache,
	const uint32_t *sequence_of_row, const uint32_t *row_position, uint32_t heads, float qk_scale,
	uint16_t *output_bf16, uint32_t rows, const uint32_t *block_table, uint32_t table_blocks, SparkGpuStream stream)
{
	const uint32_t rpb = queries / 4u;
	if ( rows == 0u || query_latent_bf16 == 0 || query_rope_bf16 == 0 || sequence_of_row == 0 || row_position == 0 || output_bf16 == 0 ||
		(block_table != 0 && table_blocks == 0u) || heads != 4u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	const LmKvShardView single = { cache, { 1u, 0u, 1u } };
	const uint32_t blocks = block_table != 0 ? table_blocks : (rows + rpb - 1u) / rpb;
	return AttnSharedSkl2_sh_attn_latent_prefill_q16_dense(blocks, queries / 16u, 1u, 80000u, 1u, stream,
		query_latent_bf16, query_rope_bf16, &single, sequence_of_row, row_position, qk_scale, output_bf16, rows, block_table,
		(const uint32_t *)0, (const uint8_t *)0, (const uint32_t *)0, 0u, page_slots, page_bytes, slot_bytes);
}

static inline SparkGpuError LmLatentAttentionSparsePrefillLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t selected_n, uint32_t queries,
	const uint16_t *query_latent_bf16, const uint16_t *query_rope_bf16, LmKvView cache,
	const uint32_t *sequence_of_row, const uint32_t *row_position, uint32_t heads, float qk_scale,
	uint16_t *output_bf16, uint32_t rows, const uint32_t *block_table, uint32_t table_blocks,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t *union_positions, uint8_t *union_masks,
	uint32_t *union_counts, uint64_t union_entries, SparkGpuStream stream)
{
	const uint32_t rpb = queries / 4u;
	const uint32_t blocks = block_table != 0 ? table_blocks : (rows + rpb - 1u) / rpb;
	const uint32_t capacity = rpb * selected_count;
	if ( heads != 4u || rows == 0u || query_latent_bf16 == 0 || query_rope_bf16 == 0 || sequence_of_row == 0 || row_position == 0 || output_bf16 == 0 ||
		selected_positions == 0 || selected_count == 0u || union_positions == 0 || union_masks == 0 || union_counts == 0 ||
		(block_table != 0 && table_blocks == 0u) || (uint64_t)blocks * capacity > union_entries || selected_count != selected_n )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	const SparkGpuError err = LmPrefillSparseUnionLaunchC(rpb, selected_n, blocks, selected_positions, row_position, rows, block_table,
		capacity, union_positions, union_masks, union_counts, stream);
	if ( err != SPARK_GPU_SUCCESS )
		return err;
	const LmKvShardView single = { cache, { 1u, 0u, 1u } };
	return AttnSharedSkl2_sh_attn_latent_prefill_q16_sparse(blocks, queries / 16u, 1u, 80000u, 1u, stream,
		query_latent_bf16, query_rope_bf16, &single, sequence_of_row, row_position, qk_scale, output_bf16, rows, block_table,
		union_positions, union_masks, union_counts, capacity, page_slots, page_bytes, slot_bytes);
}
#endif

#ifdef __cplusplus
template<uint32_t DIM, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static constexpr uint32_t LmPrefillAttnSharedBytes(void)
{
	return 2u * LM_PREFILL_ATTN_TILE * DIM * 2u + 2u * QUERIES * LM_PREFILL_ATTN_PARTIAL_STRIDE * 4u
		+ QUERIES * LM_PREFILL_ATTN_WEIGHT_STRIDE * 2u + 3u * QUERIES * 4u
		+ 2u * LM_PREFILL_ATTN_TILE * 8u + 2u * LM_PREFILL_ATTN_TILE * 4u;
}

template<uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline uint64_t LmPrefillSparseUnionEntries(uint32_t table_blocks, uint32_t heads, uint32_t selected_count)
{
	return LmPrefillSparseUnionEntriesC(QUERIES, table_blocks, heads, selected_count);
}

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
template<uint32_t ROWS_PER_BLOCK, uint32_t SELECTED>
static inline SparkGpuError LmPrefillSparseUnionLaunch(uint32_t blocks, const uint32_t *selected, const uint32_t *row_position, uint32_t rows, const uint32_t *block_table, uint32_t union_capacity, uint32_t *union_positions, uint8_t *union_masks, uint32_t *union_counts, SparkGpuStream stream)
{
	return LmPrefillSparseUnionLaunchC(ROWS_PER_BLOCK, SELECTED, blocks, selected, row_position, rows, block_table, union_capacity, union_positions, union_masks, union_counts, stream);
}

template<uint32_t HEADS, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline SparkGpuError LmPrefillBlockTableLaunch(LmKvView cache, const uint32_t *sequence_of_row, uint32_t rows, uint32_t *block_table, uint32_t table_blocks, uint32_t *segment_ends, uint32_t segment_capacity, SparkGpuStream stream)
{
	static_assert(QUERIES % HEADS == 0u && (QUERIES / HEADS) < (1u << (32u - LM_PREFILL_ATTN_COUNT_SHIFT)), "a block's row count fits its table entry");
	return LmPrefillBlockTableLaunchC(HEADS, QUERIES, cache, sequence_of_row, rows, block_table, table_blocks, segment_ends, segment_capacity, stream);
}

template<class Geometry, uint32_t LATENT, uint32_t ROPE, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline SparkGpuError LmLatentAttentionPrefillLaunch(const uint16_t *query_latent_bf16, const uint16_t *query_rope_bf16, LmKvView cache, const uint32_t *sequence_of_row, const uint32_t *row_position, uint32_t heads, float qk_scale, uint16_t *output_bf16, uint32_t rows, const uint32_t *block_table, uint32_t table_blocks, SparkGpuStream stream)
{
	static_assert(LATENT == 512u && ROPE == 64u && (QUERIES == 16u || QUERIES == 32u), "shared prefill attention serves 512+64 latent+rope");
	return LmLatentAttentionPrefillLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, QUERIES,
		query_latent_bf16, query_rope_bf16, cache, sequence_of_row, row_position, heads, qk_scale, output_bf16, rows, block_table, table_blocks, stream);
}

template<class Geometry, uint32_t LATENT, uint32_t ROPE, uint32_t SELECTED, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline SparkGpuError LmLatentAttentionSparsePrefillLaunch(const uint16_t *query_latent_bf16, const uint16_t *query_rope_bf16, LmKvView cache, const uint32_t *sequence_of_row, const uint32_t *row_position, uint32_t heads, float qk_scale, uint16_t *output_bf16, uint32_t rows, const uint32_t *block_table, uint32_t table_blocks, const uint32_t *selected_positions, uint32_t selected_count, uint32_t *union_positions, uint8_t *union_masks, uint32_t *union_counts, uint64_t union_entries, SparkGpuStream stream)
{
	static_assert(LATENT == 512u && ROPE == 64u && (QUERIES == 16u || QUERIES == 32u), "shared sparse prefill attention serves 512+64 latent+rope");
	return LmLatentAttentionSparsePrefillLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, SELECTED, QUERIES,
		query_latent_bf16, query_rope_bf16, cache, sequence_of_row, row_position, heads, qk_scale, output_bf16, rows, block_table, table_blocks,
		selected_positions, selected_count, union_positions, union_masks, union_counts, union_entries, stream);
}
#endif
#endif
