#pragma once
#define SPARKPIPE_DSV41_FLASH_ATTEND_H 1

#include "inference/kernels/attn_shard_prefill.cuh"
#include "dsv41_flash_stage_kernels.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define D41A_QUERIES 16u
#define D41A_TILE 32u
#define D41A_WARPS 8u
#define D41A_CONSUMERS (D41A_WARPS * 32u)
#define D41A_THREADS D41A_CONSUMERS
#define D41A_WINDOW 128u
#define D41A_WINDOW_TILES (D41A_WINDOW / D41A_TILE)
#define D41A_FIXED_BYTES 77632u

static inline uint64_t D41AttendSharedBytesC(uint32_t listed)
{
	return (uint64_t)D41A_FIXED_BYTES + (uint64_t)listed * sizeof(uint32_t);
}

static inline SparkGpuError D41AttendLaunchC(uint32_t page_slots, uint32_t slot_bytes, uint32_t dim, uint32_t qtiles, uint32_t use_rope_table,
	LmKvShardView cache, uint32_t compressed, const uint16_t *query, const uint32_t *sequence_of_row,
	const uint32_t *length, const uint32_t *bound, const uint32_t *selected, uint32_t topk, const uint16_t *wave_kv, const uint16_t *ring,
	uint64_t ring_slot_stride, uint32_t ring_rows, const uint32_t *positions, const uint32_t *row_lane, const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot, const float *sink, float qk_scale, uint16_t *output, const float *frequency,
	uint32_t rope_offset, uint32_t group_heads, uint8_t *codes, uint32_t rows, uint32_t live, uint32_t row_base, SparkGpuStream stream,
	uint64_t query_part_stride, uint64_t output_part_stride, uint64_t codes_part_stride,
	const uint32_t *fork_positions, const uint32_t *slot_offsets, const uint32_t *parent_rows,
	const D41Float2 *rope_sc, uint32_t passes)
{
	if ( dim != 512u || (qtiles != 1u && qtiles != 2u) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint64_t shared = D41AttendSharedBytesC(compressed != 0u && selected != 0 ? topk : 0u);
	const uint32_t tree = (fork_positions != 0 || parent_rows != 0) ? 1u : 0u;
	if ( live == 0u )
		return SPARK_GPU_SUCCESS;
	if ( rows == 0u || live > rows || passes == 0u || query == 0 || (output == 0) == (codes == 0) ||
		((qtiles > 1u || passes > 1u) && query_part_stride == 0u) ||
		((qtiles > 1u || passes > 1u) && (output != 0 ? output_part_stride : codes_part_stride) == 0u) || (fork_positions == 0) != (slot_offsets == 0) ||
		(tree != 0u && (codes != 0 || passes != 1u)) ||
		(codes != 0 && ((use_rope_table != 0u ? rope_sc == 0 : frequency == 0) || group_heads == 0u || D41A_QUERIES % group_heads != 0u ||
		rope_offset % (dim / D41A_WARPS) != 0u || rope_offset >= dim || (dim - rope_offset) / 2u > D41K_ROPE_PAIRS)) || wave_kv == 0 || ring == 0 ||
		positions == 0 || row_lane == 0 || sequence_row_begin == 0 || sequence_row_indices == 0 || recurrent_slot == 0 || sink == 0 || ring_rows == 0u ||
		shared > LM_PREFILL_ATTN_SHARED_LIMIT ||
		(compressed != 0u && (length == 0 || bound == 0 || sequence_of_row == 0 || SparkKvShardValid(cache.shard, page_slots) == 0u)) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint32_t resident = LmLatentShardPrefillMultiprocessors();
	if ( tree != 0u )
	{
		if ( qtiles == 1u )
		{
			const uint32_t grid = live < resident ? live : resident;
			return D41Skl2_d41_attend_tree_qt1_256(grid, 1u, 1u, (size_t)shared, 1u, stream,
				&cache, compressed, query, query_part_stride, sequence_of_row, length, bound, selected, topk,
				wave_kv, ring, ring_slot_stride, ring_rows, positions, row_lane, sequence_row_begin, sequence_row_indices,
				recurrent_slot, sink, qk_scale, output, output_part_stride, (const float *)0, (const D41Float2 *)0,
				0u, 0u, (uint8_t *)0, (uint64_t)0u, rows, live, row_base, fork_positions, slot_offsets, parent_rows,
				page_slots, slot_bytes);
		}
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	const uint32_t per_pass = resident / passes > 0u ? resident / passes : 1u;
	const uint32_t gx = live < per_pass ? live : per_pass;
	if ( qtiles == 1u )
	{
		if ( use_rope_table != 0u )
			return D41Skl2_d41_attend_qt1_table_256(gx, passes, 1u, (size_t)shared, 1u, stream,
				&cache, compressed, query, query_part_stride, sequence_of_row, length, bound, selected, topk,
				wave_kv, ring, ring_slot_stride, ring_rows, positions, row_lane, sequence_row_begin, sequence_row_indices,
				recurrent_slot, sink, qk_scale, output, output_part_stride, frequency, rope_sc,
				rope_offset, group_heads, codes, codes_part_stride, rows, live, row_base,
				(const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, page_slots, slot_bytes);
		return D41Skl2_d41_attend_qt1_freq_256(gx, passes, 1u, (size_t)shared, 1u, stream,
			&cache, compressed, query, query_part_stride, sequence_of_row, length, bound, selected, topk,
			wave_kv, ring, ring_slot_stride, ring_rows, positions, row_lane, sequence_row_begin, sequence_row_indices,
			recurrent_slot, sink, qk_scale, output, output_part_stride, frequency, rope_sc,
			rope_offset, group_heads, codes, codes_part_stride, rows, live, row_base,
			(const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, page_slots, slot_bytes);
	}
	if ( use_rope_table != 0u )
		return D41Skl2_d41_attend_qt2_table_256(gx, passes, 1u, (size_t)shared, 1u, stream,
			&cache, compressed, query, query_part_stride, sequence_of_row, length, bound, selected, topk,
			wave_kv, ring, ring_slot_stride, ring_rows, positions, row_lane, sequence_row_begin, sequence_row_indices,
			recurrent_slot, sink, qk_scale, output, output_part_stride, frequency, rope_sc,
			rope_offset, group_heads, codes, codes_part_stride, rows, live, row_base,
			(const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, page_slots, slot_bytes);
	return D41Skl2_d41_attend_qt2_freq_256(gx, passes, 1u, (size_t)shared, 1u, stream,
		&cache, compressed, query, query_part_stride, sequence_of_row, length, bound, selected, topk,
		wave_kv, ring, ring_slot_stride, ring_rows, positions, row_lane, sequence_row_begin, sequence_row_indices,
		recurrent_slot, sink, qk_scale, output, output_part_stride, frequency, rope_sc,
		rope_offset, group_heads, codes, codes_part_stride, rows, live, row_base,
		(const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, page_slots, slot_bytes);
}

static inline SparkGpuError D41AttendSplitDecodeLaunchC(uint32_t page_slots, uint32_t slot_bytes, uint32_t dim, uint32_t mode,
	LmKvShardView cache, uint32_t compressed, const uint16_t *query, const uint32_t *sequence_of_row,
	const uint32_t *length, const uint32_t *bound, const uint32_t *selected, uint32_t topk,
	const uint16_t *wave_kv, uint16_t *ring, uint64_t ring_slot_stride, uint32_t ring_rows,
	const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_indices,
	const uint32_t *recurrent_slot, const float *sink, float qk_scale,
	const D41Float2 *rope_sc, uint32_t group_heads, uint16_t *group_input, uint8_t *codes,
	float *partials, uint32_t *counters, uint32_t rows, uint32_t splits, uint32_t commit, SparkGpuStream stream,
	uint32_t row_base, const uint32_t *fork_positions, const uint32_t *slot_offsets, const uint32_t *parent_rows,
	uint32_t out_rows)
{
	if ( dim != 512u || (mode != 0u && mode != 1u) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( mode == 0u )
		return D41Skl2_d41_attend_split_decode_m0_128(rows * splits, 1u, 1u, 0u, 1u, stream,
			&cache, compressed, query, sequence_of_row, length, bound, selected, topk, wave_kv, ring, ring_slot_stride, ring_rows,
			positions, row_lane, row_ordinal, sequence_row_begin, sequence_row_indices, recurrent_slot, sink, qk_scale, rope_sc,
			group_heads, group_input, codes, partials, counters, rows, splits, commit, row_base, fork_positions, slot_offsets, parent_rows, out_rows,
			page_slots, slot_bytes);
	return D41Skl2_d41_attend_split_decode_m1_128(rows * splits, 1u, 1u, 0u, 1u, stream,
		&cache, compressed, query, sequence_of_row, length, bound, selected, topk, wave_kv, ring, ring_slot_stride, ring_rows,
		positions, row_lane, row_ordinal, sequence_row_begin, sequence_row_indices, recurrent_slot, sink, qk_scale, rope_sc,
		group_heads, group_input, codes, partials, counters, rows, splits, commit, row_base, fork_positions, slot_offsets, parent_rows, out_rows,
		page_slots, slot_bytes);
}
