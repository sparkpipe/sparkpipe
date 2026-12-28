#ifndef SPARKPIPE_DSV41_FLASH_ATTEND_H
#define SPARKPIPE_DSV41_FLASH_ATTEND_H

#include "inference/kernels/attn_shard_prefill.h"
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

typedef struct D41AttendReq {
	uint32_t page_slots, slot_bytes, dim, qtiles, use_rope_table, compressed, topk, ring_rows;
	uint32_t rope_offset, group_heads, rows, live, row_base, passes;
	uint64_t ring_slot_stride, query_part_stride, output_part_stride, codes_part_stride;
	float qk_scale;
	LmKvShardView cache;
	const uint16_t *query, *wave_kv, *ring;
	const uint32_t *sequence_of_row, *length, *bound, *selected, *positions, *row_lane;
	const uint32_t *sequence_row_begin, *sequence_row_indices, *recurrent_slot;
	const uint32_t *fork_positions, *slot_offsets, *parent_rows;
	const float *sink, *frequency;
	const D41Float2 *rope_sc;
	uint16_t *output;
	uint8_t *codes;
} D41AttendReq;

typedef struct D41SplitDecodeReq {
	uint32_t page_slots, slot_bytes, dim, mode, compressed, topk, ring_rows;
	uint32_t group_heads, rows, splits, commit, row_base, out_rows;
	uint64_t ring_slot_stride;
	float qk_scale;
	LmKvShardView cache;
	const uint16_t *query, *wave_kv;
	uint16_t *ring, *group_input;
	const uint32_t *sequence_of_row, *length, *bound, *selected, *positions, *row_lane, *row_ordinal;
	const uint32_t *sequence_row_begin, *sequence_row_indices, *recurrent_slot;
	const uint32_t *fork_positions, *slot_offsets, *parent_rows;
	const float *sink;
	const D41Float2 *rope_sc;
	uint8_t *codes;
	float *partials;
	uint32_t *counters;
} D41SplitDecodeReq;

static inline uint32_t DfAttendPtrsOk(const D41AttendReq *a)
{
	if (!a->query || !a->wave_kv || !a->ring || !a->positions)
		return 0u;
	if (!a->row_lane || !a->sequence_row_begin || !a->sequence_row_indices)
		return 0u;
	return a->recurrent_slot && a->sink && a->ring_rows;
}

static inline uint32_t DfAttendCodesOk(const D41AttendReq *a)
{
	if (!a->codes)
		return 1u;
	uint32_t rp_ok = a->use_rope_table ? (a->rope_sc != 0) : (a->frequency != 0);
	if (!rp_ok || !a->group_heads || D41A_QUERIES % a->group_heads != 0u)
		return 0u;
	if (a->rope_offset % (a->dim / D41A_WARPS) != 0u || a->rope_offset >= a->dim)
		return 0u;
	return (a->dim - a->rope_offset) / 2u <= D41K_ROPE_PAIRS;
}

static inline uint32_t DfAttendStridesOk(const D41AttendReq *a, uint32_t tree)
{
	uint32_t multi = a->qtiles > 1u || a->passes > 1u;
	uint64_t out_s = a->output ? a->output_part_stride : a->codes_part_stride;
	if (multi && (!a->query_part_stride || !out_s))
		return 0u;
	if ((!a->fork_positions) != (!a->slot_offsets))
		return 0u;
	return !tree || (!a->codes && a->passes == 1u);
}

static inline uint32_t DfAttendValid(const D41AttendReq *a, uint64_t shared, uint32_t tree)
{
	if (!a->rows || a->live > a->rows || !a->passes || (!a->output) == (!a->codes))
		return 0u;
	if (!DfAttendPtrsOk(a) || !DfAttendCodesOk(a) || shared > LM_PREFILL_ATTN_SHARED_LIMIT)
		return 0u;
	if (!DfAttendStridesOk(a, tree))
		return 0u;
	if (!a->compressed)
		return 1u;
	if (!a->length || !a->bound || !a->sequence_of_row)
		return 0u;
	return SparkKvShardValid(a->cache.shard, a->page_slots) != 0u;
}

static inline SparkGpuError DfAttendTree(const D41AttendReq *a, uint32_t res, size_t shared, SparkGpuStream st)
{
	if (a->qtiles != 1u)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	uint32_t gx = a->live < res ? a->live : res;
	return D41Skl2_d41_attend_tree_qt1_256(gx, 1u, 1u, shared, 1u, st,
		&a->cache, a->compressed, a->query, a->query_part_stride, a->sequence_of_row,
		a->length, a->bound, a->selected, a->topk, a->wave_kv, a->ring, a->ring_slot_stride,
		a->ring_rows, a->positions, a->row_lane, a->sequence_row_begin, a->sequence_row_indices,
		a->recurrent_slot, a->sink, a->qk_scale, a->output, a->output_part_stride, 0, 0,
		0u, 0u, 0, 0u, a->rows, a->live, a->row_base, a->fork_positions, a->slot_offsets,
		a->parent_rows, a->page_slots, a->slot_bytes);
}

static inline SparkGpuError DfAttendLaunch(const D41AttendReq *a, SparkGpuStream st)
{
	if (a->dim != 512u || (a->qtiles != 1u && a->qtiles != 2u))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (!a->live)
		return SPARK_GPU_SUCCESS;
	uint32_t listed = (a->compressed && a->selected) ? a->topk : 0u;
	uint64_t shared = (uint64_t)D41A_FIXED_BYTES + (uint64_t)listed * 4u;
	uint32_t tree = a->fork_positions || a->parent_rows;
	if (!DfAttendValid(a, shared, tree))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	uint32_t res = LmLatentShardPrefillMultiprocessors();
	if (tree)
		return DfAttendTree(a, res, (size_t)shared, st);
	uint32_t pp = 1u, gx = a->live < pp ? a->live : pp;
	if (res / a->passes)
		pp = res / a->passes;
	uint32_t idx = (a->qtiles == 2u ? 2u : 0u) | (a->use_rope_table ? 1u : 0u);
	__typeof__(D41Skl2_d41_attend_qt1_freq_256) * const fns[4] = {
		D41Skl2_d41_attend_qt1_freq_256, D41Skl2_d41_attend_qt1_table_256,
		D41Skl2_d41_attend_qt2_freq_256, D41Skl2_d41_attend_qt2_table_256
	};
	return fns[idx](gx, a->passes, 1u, (size_t)shared, 1u, st,
		&a->cache, a->compressed, a->query, a->query_part_stride, a->sequence_of_row,
		a->length, a->bound, a->selected, a->topk, a->wave_kv, a->ring, a->ring_slot_stride,
		a->ring_rows, a->positions, a->row_lane, a->sequence_row_begin, a->sequence_row_indices,
		a->recurrent_slot, a->sink, a->qk_scale, a->output, a->output_part_stride, a->frequency,
		a->rope_sc, a->rope_offset, a->group_heads, a->codes, a->codes_part_stride,
		a->rows, a->live, a->row_base, 0, 0, 0, a->page_slots, a->slot_bytes);
}

static inline SparkGpuError DfSplitDecode(const D41SplitDecodeReq *a, SparkGpuStream st)
{
	if (a->dim != 512u || a->mode > 1u)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	__typeof__(D41Skl2_d41_attend_split_decode_m0_128) *fn = a->mode ?
		D41Skl2_d41_attend_split_decode_m1_128 : D41Skl2_d41_attend_split_decode_m0_128;
	return fn(a->rows * a->splits, 1u, 1u, 0u, 1u, st,
		&a->cache, a->compressed, a->query, a->sequence_of_row, a->length, a->bound,
		a->selected, a->topk, a->wave_kv, a->ring, a->ring_slot_stride, a->ring_rows,
		a->positions, a->row_lane, a->row_ordinal, a->sequence_row_begin, a->sequence_row_indices,
		a->recurrent_slot, a->sink, a->qk_scale, a->rope_sc, a->group_heads, a->group_input,
		a->codes, a->partials, a->counters, a->rows, a->splits, a->commit, a->row_base,
		a->fork_positions, a->slot_offsets, a->parent_rows, a->out_rows, a->page_slots, a->slot_bytes);
}

#endif
