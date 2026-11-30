#pragma once

#include "model-families/dsv41_flash/source/dsv41_flash_stage_kernels.h"
#include "model-families/dsv41_flash/source/dsv41_flash_attend.h"

static inline D41Grid D41ToGrid(dim3 g) { return D41Grid3(g.x, g.y, g.z); }
static inline dim3 D41ItemGrid(uint32_t blocks, uint32_t items)
{
	const D41Grid g = D41ItemGridC(blocks, items);
	return dim3(g.x, g.y, g.z);
}

static inline SparkGpuError D41RopeTableLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *positions, const float *freq,
	void *sc_full, void *sc_compress, uint32_t rows)
{ (void)block; return D41RopeTableLaunchC(D41ToGrid(grid), stream, positions, freq, (D41Float2 *)sc_full, (D41Float2 *)sc_compress, rows); }

static inline SparkGpuError D41RopeRowsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint16_t *data, uint32_t heads, uint32_t head_stride,
	uint32_t rope_offset, const uint32_t *positions, int32_t shift, const float *frequency, uint32_t inverse, const uint32_t *row_valid,
	const void *rope_sc = 0)
{ (void)block; return D41RopeRowsLaunchC(D41ToGrid(grid), stream, data, heads, head_stride, rope_offset, positions, shift, frequency, inverse, row_valid, (const D41Float2 *)rope_sc); }

static inline SparkGpuError D41Fp8SliceLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *payload, const uint8_t *block_scale,
	uint8_t *weight_out, uint8_t *scale_out, uint16_t *wide_out, uint32_t source_columns, uint32_t row_first, uint32_t column_first, uint32_t columns)
{ (void)block; return D41Fp8SliceLaunchC(D41ToGrid(grid), stream, payload, block_scale, weight_out, scale_out, wide_out, source_columns, row_first, column_first, columns); }

static inline SparkGpuError D41CompressorRowsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *kv, const float *score, uint16_t *pooled,
	uint32_t *emit_row, float *state, const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *seq_row_begin,
	const uint32_t *seq_row_indices, const uint32_t *recurrent_slot, uint32_t ratio, uint32_t state_stride, uint32_t dim, const uint32_t *tree_slots = 0,
	const uint32_t *tree_parents = 0, const uint16_t *norm_weight = 0, float eps = 0.0f, uint32_t save_state = 0u)
{ (void)block; return D41CompressorRowsLaunchC(D41ToGrid(grid), stream, kv, score, pooled, emit_row, state, positions, row_lane, row_ordinal, seq_row_begin, seq_row_indices, recurrent_slot, ratio, state_stride, dim, tree_slots, tree_parents, norm_weight, eps, save_state); }

static inline SparkGpuError D41CompressorSaveLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *kv, const float *score, float *state,
	const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *seq_row_begin, const uint32_t *recurrent_slot,
	uint32_t rows, uint32_t ratio, uint32_t state_stride, uint32_t dim, uint32_t commit, const uint32_t *kept = 0, const uint32_t *path_rows = 0)
{ (void)block; return D41CompressorSaveLaunchC(D41ToGrid(grid), stream, kv, score, state, positions, row_lane, row_ordinal, seq_row_begin, recurrent_slot, rows, ratio, state_stride, dim, commit, kept, path_rows); }

static inline SparkGpuError D41CompressedTreeMapLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *fork_positions,
	const uint32_t *slot_offsets, uint32_t *fork_out, uint32_t *offset_out, uint32_t rows, uint32_t ratio)
{ (void)block; return D41CompressedTreeMapLaunchC(D41ToGrid(grid), stream, fork_positions, slot_offsets, fork_out, offset_out, rows, ratio); }

template<class Geometry>
static inline SparkGpuError D41CompressedPathMoveLaunch(dim3 grid, dim3 block, SparkGpuStream stream, LmKvShardView view,
	const uint32_t *sequence_of_row, const uint32_t *positions, const uint32_t *path_rows, const uint32_t *kept, const uint32_t *slots,
	uint32_t ratio, uint32_t elements)
{ (void)block; return D41CompressedPathMoveLaunchC(Geometry::kPageSlots, Geometry::kSlotBytes, D41ToGrid(grid), stream, view, sequence_of_row, positions, path_rows, kept, slots, ratio, elements); }

static inline SparkGpuError D41TreeNgramHashLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *token_ids, const int32_t *token_map,
	const uint32_t *positions, const uint32_t *parent_rows, const uint32_t *recurrent_slot, const int32_t *history, uint32_t history_stride,
	const int64_t *multipliers, const int64_t *primes, const int64_t *offsets, int64_t *ids, uint32_t rows, uint32_t orders, uint32_t heads, int32_t pad)
{ (void)block; return D41TreeNgramHashLaunchC(D41ToGrid(grid), stream, token_ids, token_map, positions, parent_rows, recurrent_slot, history, history_stride, multipliers, primes, offsets, ids, rows, orders, heads, pad); }

static inline SparkGpuError D41RowLanesLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *seq_row_begin,
	const uint32_t *seq_row_indices, uint32_t *row_lane, uint32_t *row_ordinal)
{ (void)block; return D41RowLanesLaunchC(D41ToGrid(grid), stream, seq_row_begin, seq_row_indices, row_lane, row_ordinal); }

static inline SparkGpuError D41NgramHashLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *token_ids, const int32_t *token_map,
	const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *seq_row_begin, const uint32_t *seq_row_indices,
	const uint32_t *recurrent_slot, const int32_t *history, uint32_t history_stride, const int64_t *multipliers, const int64_t *primes,
	const int64_t *offsets, int64_t *ids, uint32_t rows, uint32_t orders, uint32_t heads, int32_t pad, int32_t extra_pad = -1, uint32_t extra_mode = 0u)
{ (void)block; return D41NgramHashLaunchC(D41ToGrid(grid), stream, token_ids, token_map, positions, row_lane, row_ordinal, seq_row_begin, seq_row_indices, recurrent_slot, history, history_stride, multipliers, primes, offsets, ids, rows, orders, heads, pad, extra_pad, extra_mode); }

static inline SparkGpuError D41NgramHistoryLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *token_ids, const int32_t *token_map,
	const uint32_t *seq_row_begin, const uint32_t *seq_row_indices, const uint32_t *recurrent_slot, int32_t *history, uint32_t history_stride,
	uint32_t sequences, uint32_t orders, uint32_t commit, const uint32_t *kept = 0)
{ (void)block; return D41NgramHistoryLaunchC(D41ToGrid(grid), stream, token_ids, token_map, seq_row_begin, seq_row_indices, recurrent_slot, history, history_stride, sequences, orders, commit, kept); }

static inline SparkGpuError D41NgramGatherE8m0Launch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, const uint8_t *payload,
	const uint8_t *scale, uint16_t *output, uint64_t first_row, uint64_t local_rows, uint32_t columns, uint32_t head_dim)
{ (void)block; return D41NgramGatherE8m0LaunchC(D41ToGrid(grid), stream, ids, payload, scale, output, first_row, local_rows, columns, head_dim); }

static inline SparkGpuError D41NgramGatherFetchedE8m0Launch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, const uint8_t *fetched,
	const uint8_t *scale, uint16_t *output, uint64_t first_row, uint64_t local_rows, uint32_t columns, uint32_t head_dim)
{ (void)block; return D41NgramGatherFetchedE8m0LaunchC(D41ToGrid(grid), stream, ids, fetched, scale, output, first_row, local_rows, columns, head_dim); }

static inline SparkGpuError D41CompressedEmitPositionLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *positions,
	uint32_t *out, uint32_t rows, uint32_t ratio)
{ (void)block; return D41CompressedEmitPositionLaunchC(D41ToGrid(grid), stream, positions, out, rows, ratio); }

static inline SparkGpuError D41CompressedLengthLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *context_length,
	uint32_t *out, uint32_t slots, uint32_t ratio)
{ (void)block; return D41CompressedLengthLaunchC(D41ToGrid(grid), stream, context_length, out, slots, ratio); }

template<class Geometry>
static inline SparkGpuError D41StoreCompressedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, LmKvShardView view,
	const uint16_t *latent, const uint16_t *index_key, const uint32_t *emit_row, const uint32_t *sequence_of_row, uint32_t index_width)
{ (void)block; return D41StoreCompressedLaunchC(Geometry::kPageSlots, Geometry::kSlotBytes, D41ToGrid(grid), stream, view, latent, index_key, emit_row, sequence_of_row, index_width); }

template<class Geometry>
static inline SparkGpuError D41CompressFinishStoreLaunch(dim3 grid, dim3 block, SparkGpuStream stream, LmKvShardView view, const uint16_t *latent,
	const uint16_t *idx_key, const uint16_t *idx_norm, const uint32_t *positions, int32_t shift, const float *frequency, const uint32_t *emit_row,
	const uint32_t *sequence_of_row, uint32_t idx_dim, float eps)
{ (void)block; return D41CompressFinishStoreLaunchC(Geometry::kPageSlots, Geometry::kSlotBytes, D41ToGrid(grid), stream, view, latent, idx_key, idx_norm, positions, shift, frequency, emit_row, sequence_of_row, idx_dim, eps); }

static inline SparkGpuError D41IndexQueryPrepLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint16_t *query, uint16_t *weight,
	const uint32_t *positions, const float *frequency, uint32_t heads, uint32_t dim, float weight_scale,
	const uint32_t *skip_seq = 0, const uint32_t *skip_len = 0, const uint32_t *skip_bound = 0, uint32_t skip_max = 0u, const void *rope_sc = 0)
{ (void)block; return D41IndexQueryPrepLaunchC(D41ToGrid(grid), stream, query, weight, positions, frequency, heads, dim, weight_scale, skip_seq, skip_len, skip_bound, skip_max, (const D41Float2 *)rope_sc); }

static inline SparkGpuError D41RingPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *rings, const uint32_t *recurrent_slot,
	uint64_t slot_stride, uint32_t layer_elements, uint16_t *output)
{ (void)block; return D41RingPackLaunchC(D41ToGrid(grid), stream, rings, recurrent_slot, slot_stride, layer_elements, output); }

static inline SparkGpuError D41WindowFoldLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *records, uint64_t destination_stride,
	uint32_t local_heads, const uint16_t *query, uint64_t query_rank_stride, const uint16_t *wave_kv, const uint16_t *ring,
	const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *seq_row_begin,
	const uint32_t *seq_row_indices, const uint32_t *recurrent_slot, uint64_t ring_slot_stride, uint32_t ring_rows, uint32_t window,
	uint32_t tp_degree, uint32_t tp_rank, float qk_scale, uint32_t record_heads, uint32_t record_copies, const uint32_t *parent_rows = 0)
{ (void)block; return D41WindowFoldLaunchC(D41ToGrid(grid), stream, records, destination_stride, local_heads, query, query_rank_stride, wave_kv, ring, positions, row_lane, row_ordinal, seq_row_begin, seq_row_indices, recurrent_slot, ring_slot_stride, ring_rows, window, tp_degree, tp_rank, qk_scale, record_heads, record_copies, parent_rows); }

static inline SparkGpuError D41WindowFoldWholeLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *records, uint32_t heads,
	const uint16_t *query, const uint16_t *wave_kv, const uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane,
	const uint32_t *row_ordinal, const uint32_t *seq_row_begin, const uint32_t *seq_row_indices, const uint32_t *recurrent_slot,
	uint64_t ring_slot_stride, uint32_t window, float qk_scale)
{ (void)block; return D41WindowFoldWholeLaunchC(D41ToGrid(grid), stream, records, heads, query, wave_kv, ring, positions, row_lane, row_ordinal, seq_row_begin, seq_row_indices, recurrent_slot, ring_slot_stride, window, qk_scale); }

template<uint32_t BLOCK_HEADS = 4u>
static inline SparkGpuError D41WindowFoldWholeTiledLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *records, uint32_t heads,
	const uint16_t *query, const uint16_t *wave_kv, const uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane,
	const uint32_t *row_ordinal, const uint32_t *seq_row_begin, const uint32_t *seq_row_indices, const uint32_t *recurrent_slot,
	uint64_t ring_slot_stride, uint32_t window, float qk_scale)
{ (void)block; (void)BLOCK_HEADS; return D41WindowFoldWholeTiled4LaunchC(D41ToGrid(grid), stream, records, heads, query, wave_kv, ring, positions, row_lane, row_ordinal, seq_row_begin, seq_row_indices, recurrent_slot, ring_slot_stride, window, qk_scale); }

static inline SparkGpuError D41WindowFoldClusterLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *records, uint32_t heads,
	const uint16_t *query, const uint16_t *wave_kv, const uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane,
	const uint32_t *row_ordinal, const uint32_t *seq_row_begin, const uint32_t *seq_row_indices, const uint32_t *recurrent_slot,
	uint64_t ring_slot_stride, uint32_t window, float qk_scale)
{ (void)block; return D41WindowFoldClusterLaunchC(D41ToGrid(grid), stream, records, heads, query, wave_kv, ring, positions, row_lane, row_ordinal, seq_row_begin, seq_row_indices, recurrent_slot, ring_slot_stride, window, qk_scale); }

static inline SparkGpuError D41WindowRingStoreLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *wave_kv, uint16_t *ring,
	const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *seq_row_begin,
	const uint32_t *recurrent_slot, uint64_t ring_slot_stride, uint32_t ring_rows, uint32_t window, uint32_t tp_degree, uint32_t tp_rank,
	uint32_t rows, uint32_t commit, const uint32_t *kept = 0, const uint32_t *path_rows = 0)
{ (void)block; return D41WindowRingStoreLaunchC(D41ToGrid(grid), stream, wave_kv, ring, positions, row_lane, row_ordinal, seq_row_begin, recurrent_slot, ring_slot_stride, ring_rows, window, tp_degree, tp_rank, rows, commit, kept, path_rows); }

static inline SparkGpuError D41MergeSinkLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *partials, uint64_t source_stride,
	uint32_t sources, uint32_t heads, const float *sink, uint16_t *output)
{ (void)block; return D41MergeSinkLaunchC(D41ToGrid(grid), stream, partials, source_stride, sources, heads, sink, output); }

template<uint32_t THREADS = 256u>
static inline SparkGpuError D41SpreadOutputLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *partials, uint64_t source_stride,
	uint32_t heads, const float *sink, const uint32_t *positions, const float *frequency, uint16_t *output, uint32_t qdq)
{ (void)block; (void)THREADS; return D41SpreadOutputLaunchC(D41ToGrid(grid), stream, partials, source_stride, heads, sink, positions, frequency, output, qdq); }

template<uint32_t THREADS = 256u>
static inline SparkGpuError D41SpreadOutputRingLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *partials, uint64_t source_stride,
	uint32_t heads, const float *sink, const uint32_t *positions, const float *frequency, uint16_t *output, uint32_t qdq, const uint16_t *wave_kv,
	uint16_t *ring, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *seq_row_begin, const uint32_t *recurrent_slot,
	uint64_t ring_slot_stride, uint32_t ring_rows, uint32_t window, uint32_t rows, uint32_t commit)
{ (void)block; (void)THREADS; return D41SpreadOutputRingLaunchC(D41ToGrid(grid), stream, partials, source_stride, heads, sink, positions, frequency, output, qdq, wave_kv, ring, row_lane, row_ordinal, seq_row_begin, recurrent_slot, ring_slot_stride, ring_rows, window, rows, commit); }

template<uint32_t HEADS, uint32_t BLOCK_HEADS = 2u>
static inline SparkGpuError D41WindowFoldSpreadLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *records, uint32_t has_carried,
	const uint16_t *query, const uint16_t *wave_kv, uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal,
	const uint32_t *seq_row_begin, const uint32_t *seq_row_indices, const uint32_t *recurrent_slot, uint64_t ring_slot_stride, uint32_t ring_rows,
	uint32_t window, float qk_scale, const float *sink, const void *rope_sc, uint16_t *output, uint32_t qdq, uint32_t rows, uint32_t commit)
{ (void)block; (void)BLOCK_HEADS; return D41WindowFoldSpreadLaunchC(HEADS, D41ToGrid(grid), stream, records, has_carried, query, wave_kv, ring, positions, row_lane, row_ordinal, seq_row_begin, seq_row_indices, recurrent_slot, ring_slot_stride, ring_rows, window, qk_scale, sink, (const D41Float2 *)rope_sc, output, qdq, rows, commit); }

template<uint32_t HEADS>
static inline SparkGpuError D41WindowFoldSpreadClusterLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *records, uint32_t has_carried,
	const uint16_t *query, const uint16_t *wave_kv, uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal,
	const uint32_t *seq_row_begin, const uint32_t *seq_row_indices, const uint32_t *recurrent_slot, uint64_t ring_slot_stride, uint32_t ring_rows,
	uint32_t window, float qk_scale, const float *sink, const void *rope_sc, uint16_t *output, uint32_t qdq, uint32_t rows, uint32_t commit)
{ (void)block; (void)HEADS; return D41WindowFoldSpreadClusterLaunchC(D41ToGrid(grid), stream, records, has_carried, query, wave_kv, ring, positions, row_lane, row_ordinal, seq_row_begin, seq_row_indices, recurrent_slot, ring_slot_stride, ring_rows, window, qk_scale, sink, (const D41Float2 *)rope_sc, output, qdq, rows, commit); }

static inline SparkGpuError D41SwigluRowsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate, const uint16_t *up, uint16_t *output, uint32_t width, float limit)
{ (void)block; return D41SwigluRowsLaunchC(D41ToGrid(grid), stream, gate, up, output, width, limit); }
static inline SparkGpuError D41SwigluQdqRowsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate, const uint16_t *up, uint16_t *output, uint32_t width, float limit)
{ (void)block; return D41SwigluQdqRowsLaunchC(D41ToGrid(grid), stream, gate, up, output, width, limit); }
static inline SparkGpuError D41SwigluMxLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate, const uint16_t *up, uint8_t *codes, uint8_t *scales, uint32_t width, float limit)
{ (void)block; return D41SwigluMxLaunchC(D41ToGrid(grid), stream, gate, up, codes, scales, width, limit); }
static inline SparkGpuError D41RankMajorMxLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gathered, uint8_t *codes, uint8_t *scales, uint32_t rows, uint32_t width, uint32_t ranks, uint32_t first_rank)
{ (void)block; return D41RankMajorMxLaunchC(D41ToGrid(grid), stream, gathered, codes, scales, rows, width, ranks, first_rank); }
static inline SparkGpuError D41RankMajorQdqLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gathered, uint16_t *target, uint32_t rows, uint32_t width, uint32_t ranks, uint32_t first_rank)
{ (void)block; return D41RankMajorQdqLaunchC(D41ToGrid(grid), stream, gathered, target, rows, width, ranks, first_rank); }

template<uint32_t STREAMS, uint32_t MODE>
static inline SparkGpuError D41HcPostFusedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const void *gathered, const float *post, const float *comb, uint16_t *streams, uint32_t rows, uint32_t width, uint32_t degree, uint32_t slice_width)
{ (void)block; (void)STREAMS; return D41HcPostFusedLaunchC(MODE, D41ToGrid(grid), stream, gathered, post, comb, streams, rows, width, degree, slice_width); }

static inline SparkGpuError D41ColumnsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *source, uint32_t source_stride, uint16_t *destination, uint32_t destination_stride, uint32_t width)
{ (void)block; return D41ColumnsLaunchC(D41ToGrid(grid), stream, source, source_stride, destination, destination_stride, width); }
static inline SparkGpuError D41IndexPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *query, const uint16_t *weight, uint16_t *packed, uint32_t query_width, uint32_t weight_width, uint32_t pack_width)
{ (void)block; return D41IndexPackLaunchC(D41ToGrid(grid), stream, query, weight, packed, query_width, weight_width, pack_width); }
static inline SparkGpuError D41IndexUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *packed, uint64_t rank_stride, uint16_t *query, uint16_t *weight, uint32_t query_width, uint32_t weight_width, uint32_t pack_width)
{ (void)block; return D41IndexUnpackLaunchC(D41ToGrid(grid), stream, packed, rank_stride, query, weight, query_width, weight_width, pack_width); }
static inline SparkGpuError D41MoeSendLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate_up, const float *packed_weight, const uint16_t *shared, uint16_t *send, uint32_t routes, uint32_t rows, uint32_t slice, uint32_t hidden_slice, uint32_t degree, uint64_t destination_stride, float limit, uint32_t route_elements, uint32_t codes)
{ (void)block; return D41MoeSendLaunchC(D41ToGrid(grid), stream, gate_up, packed_weight, shared, send, routes, rows, slice, hidden_slice, degree, destination_stride, limit, route_elements, codes); }
static inline SparkGpuError D41ActAssembleMxLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint8_t *codes, uint32_t slice, uint32_t width, uint64_t source_stride, uint32_t routes)
{ (void)block; return D41ActAssembleMxLaunchC(D41ToGrid(grid), stream, received, codes, slice, width, source_stride, routes); }
static inline SparkGpuError D41ActAssembleQdqLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint16_t *act, uint32_t slice, uint32_t width, uint64_t source_stride, uint32_t routes, uint32_t codes)
{ (void)block; return D41ActAssembleQdqLaunchC(D41ToGrid(grid), stream, received, act, slice, width, source_stride, routes, codes); }
static inline SparkGpuError D41MoeSendVecLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate_up, const float *packed_weight, const uint16_t *shared, uint16_t *send, uint32_t routes, uint32_t rows, uint32_t slice, uint32_t hidden_slice, uint32_t degree, uint64_t destination_stride, float limit, uint32_t route_elements, uint32_t codes)
{ (void)block; return D41MoeSendVecLaunchC(D41ToGrid(grid), stream, gate_up, packed_weight, shared, send, routes, rows, slice, hidden_slice, degree, destination_stride, limit, route_elements, codes); }
static inline SparkGpuError D41ActAssembleQdqVecLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint16_t *act, uint32_t slice, uint32_t width, uint64_t source_stride, uint32_t routes, uint32_t codes)
{ (void)block; return D41ActAssembleQdqVecLaunchC(D41ToGrid(grid), stream, received, act, slice, width, source_stride, routes, codes); }
static inline SparkGpuError D41ActAssembleCodesLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint8_t *codes, uint32_t slice, uint32_t width, uint64_t source_stride, uint32_t routes)
{ (void)block; return D41ActAssembleCodesLaunchC(D41ToGrid(grid), stream, received, codes, slice, width, source_stride, routes); }
static inline SparkGpuError D41SharedSendLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate, const uint16_t *up, uint16_t *send, uint32_t rows, uint32_t width, uint32_t degree, uint64_t destination_stride, float limit)
{ (void)block; return D41SharedSendLaunchC(D41ToGrid(grid), stream, gate, up, send, rows, width, degree, destination_stride, limit); }
static inline SparkGpuError D41SharedDequantAllLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint16_t *act, uint32_t rows, uint64_t stride, uint32_t degree, uint32_t total_granules, uint32_t granule)
{ (void)block; return D41SharedDequantAllLaunchC(D41ToGrid(grid), stream, received, act, rows, stride, degree, total_granules, granule); }
static inline SparkGpuError D41L2PrefetchLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *ptr0, uint64_t bytes0, const uint8_t *ptr1, uint64_t bytes1)
{ (void)block; return D41L2PrefetchLaunchC(D41ToGrid(grid), stream, ptr0, bytes0, ptr1, bytes1); }
static inline SparkGpuError D41WaveRowIndicesLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint32_t *indices, uint32_t count)
{ (void)block; return D41WaveRowIndicesLaunchC(D41ToGrid(grid), stream, indices, count); }
static inline SparkGpuError D41RmsNormQdqLaunch(dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, const uint16_t *input,
	const uint16_t *streams, const float *pre, const uint16_t *weight, uint16_t *output, uint16_t *quantized, uint32_t dimension, float epsilon,
	uint8_t *mx_codes = 0, uint8_t *mx_scales = 0)
{ (void)block; return D41RmsNormQdqLaunchC(D41ToGrid(grid), shared, stream, input, streams, pre, weight, output, quantized, dimension, epsilon, mx_codes, mx_scales); }
static inline SparkGpuError D41QKvNormRopeQdqLaunch(dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, const uint16_t *q_in,
	const uint16_t *q_w, uint16_t *q_qdq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t q_dim, uint32_t q_parts, const uint16_t *kv_in,
	const uint16_t *kv_w, const uint32_t *positions, const float *inv_freq, uint16_t *kv_out, uint32_t kv_dim, uint32_t rope_offset,
	float epsilon, const void *rope_sc = 0)
{ (void)block; return D41QKvNormRopeQdqLaunchC(D41ToGrid(grid), shared, stream, q_in, q_w, q_qdq, mx_codes, mx_scales, q_dim, q_parts, kv_in, kv_w, positions, inv_freq, kv_out, kv_dim, rope_offset, epsilon, (const D41Float2 *)rope_sc); }
static inline SparkGpuError D41SharedDequantLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *bytes, uint16_t *act, uint32_t rows, uint32_t width)
{ (void)block; return D41SharedDequantLaunchC(D41ToGrid(grid), stream, bytes, act, rows, width); }
static inline SparkGpuError D41FfnPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *route_expert, const float *route_weight, uint8_t *block_out, uint32_t own, uint32_t routed, uint32_t hidden, uint32_t top_k)
{ (void)block; return D41FfnPackLaunchC(D41ToGrid(grid), stream, route_expert, route_weight, block_out, own, routed, hidden, top_k); }
static inline SparkGpuError D41FfnUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *received, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t *route_expert, float *route_weight, uint32_t own, uint32_t hidden, uint32_t top_k, uint64_t block_bytes)
{ (void)block; return D41FfnUnpackLaunchC(D41ToGrid(grid), stream, received, xq, mx_codes, mx_scales, route_expert, route_weight, own, hidden, top_k, block_bytes); }

template <uint32_t RANKS, uint32_t EXPERTS>
struct D41ExchangeCounts
{
	uint32_t pair[RANKS * RANKS];
	uint32_t direct_pair[RANKS];
	uint16_t routes[EXPERTS];
	uint16_t direct_sole[EXPERTS];
	uint8_t sole[RANKS * EXPERTS];
};

template <uint32_t RANKS, uint32_t EXPERTS>
struct D41ExchangeTotals
{
	uint32_t pair[RANKS * RANKS];
	uint32_t direct_pair[RANKS * RANKS];
	uint32_t routes[EXPERTS];
	uint16_t sole[RANKS * EXPERTS];
	uint16_t direct_sole[RANKS * EXPERTS];
};

template <uint32_t RANKS>
struct D41ReceivedRows
{
	uint32_t first[RANKS + 1u];
};

template <uint32_t RANKS, uint32_t EXPERTS>
static inline SparkGpuError D41ExchangeCountsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *route_expert, uint32_t rows,
	uint32_t first, uint32_t top_k, const uint8_t *owner, uint32_t backups, D41ExchangeCounts<RANKS, EXPERTS> *counts)
{ (void)block; return D41ExchangeCountsLaunchC(RANKS, D41ToGrid(grid), stream, route_expert, rows, first, top_k, owner, backups, counts); }

template <uint32_t RANKS, uint32_t EXPERTS>
static inline SparkGpuError D41ExchangeTotalsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *gathered, uint64_t stride,
	uint32_t backups, D41ExchangeTotals<RANKS, EXPERTS> *totals)
{ (void)block; return D41ExchangeTotalsLaunchC(RANKS, D41ToGrid(grid), stream, gathered, stride, backups, totals); }

template <uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t COPIES>
static inline uint32_t D41BackupPlanFor(const uint32_t *base_pair, const uint32_t *routes, const uint16_t *sole, const uint8_t *owner,
	const uint8_t *backup, const uint16_t *expert_at, uint32_t limit, uint16_t *quota, uint32_t *pair)
{ return D41BackupPlanForC(RANKS, EXPERTS, LOCAL, COPIES, base_pair, routes, sole, owner, backup, expert_at, limit, quota, pair); }

template <uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t COPIES>
static inline uint32_t D41BackupPlan(const D41ExchangeTotals<RANKS, EXPERTS> *totals, const uint8_t *owner, const uint8_t *backup,
	const uint16_t *expert_at, uint32_t limit, uint16_t *quota, uint32_t *pair)
{ return D41BackupPlanForC(RANKS, EXPERTS, LOCAL, COPIES, totals->pair, totals->routes, totals->sole, owner, backup, expert_at, limit, quota, pair); }

template <uint32_t RANKS, uint32_t EXPERTS, uint32_t TOPK, uint32_t COPIES>
static inline SparkGpuError D41ExchangeSlotsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *route_expert, uint32_t rows,
	const uint8_t *owner, const uint8_t *backup, const uint16_t *quota, uint32_t capacity, uint32_t *slot, uint32_t *count)
{ (void)block; return D41ExchangeSlotsLaunchC(RANKS, COPIES, D41ToGrid(grid), stream, route_expert, rows, owner, backup, quota, capacity, slot, count); }

static inline SparkGpuError D41RouteLocalLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint32_t *route_expert, float *route_weight,
	uint32_t *route_global, uint32_t routes, const uint8_t *group, uint32_t local_experts, uint32_t groups, uint32_t experts)
{ (void)block; return D41RouteLocalLaunchC(D41ToGrid(grid), stream, route_expert, route_weight, route_global, routes, group, local_experts, groups, experts); }

template<uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t THREADS, uint32_t HELD_PLUS_ONE>
static inline SparkGpuError D41BalanceRouteLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint32_t *route_expert, float *route_weight,
	uint32_t *route_global, uint32_t rows, uint32_t top_k, uint32_t rank, uint32_t copies, uint32_t row_invariant, const uint8_t *owner,
	const uint8_t *backup, const uint8_t *group, uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token,
	uint32_t tile_m, uint32_t neuron_tiles_up, uint32_t *tile_prefix_up, uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight)
{ (void)block; return D41BalanceRouteLaunchC(RANKS, LOCAL, HELD_PLUS_ONE, D41ToGrid(grid), stream, route_expert, route_weight, route_global, rows, top_k, rank, copies, row_invariant, owner, backup, group, group_row_offset, route_packed_row, route_source_token, tile_m, neuron_tiles_up, tile_prefix_up, neuron_tiles_down, tile_prefix_down, packed_weight); }

template<uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t THREADS, uint32_t HELD_PLUS_ONE, uint32_t TOP_K, uint32_t MAX_COPIES = 2u, bool DO_TOPK = true>
static inline SparkGpuError D41TopkBalanceRouteLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *router_logits,
	const float *router_bias, float route_scale, uint32_t *fault, uint32_t *route_expert, float *route_weight, uint32_t *route_global, uint32_t rows,
	uint32_t rank, uint32_t copies, uint32_t row_invariant, const uint8_t *owner, const uint8_t *backup, const uint8_t *group,
	uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token, uint32_t tile_m, uint32_t neuron_tiles_up,
	uint32_t *tile_prefix_up, uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight)
{ (void)block; return D41TopkBalanceRouteLaunchC(RANKS, LOCAL, HELD_PLUS_ONE, DO_TOPK ? 1u : 0u, D41ToGrid(grid), stream, router_logits, router_bias, route_scale, fault, route_expert, route_weight, route_global, rows, rank, copies, row_invariant, owner, backup, group, group_row_offset, route_packed_row, route_source_token, tile_m, neuron_tiles_up, tile_prefix_up, neuron_tiles_down, tile_prefix_down, packed_weight); }

template<uint32_t MAX_R, uint32_t UNROLL, uint32_t SPLITS, uint32_t HIDDEN>
static inline SparkGpuError D41HcMixNormLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *fn,
	const float *scale, const float *base, float *partials, float *pre, float *post, float *comb, uint32_t *counters, const float *collapse_pre,
	const uint16_t *norm, uint16_t *x, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t rows, float rms_eps, uint32_t hc_iters, float hc_eps)
{ (void)block; return D41HcMixNormLaunchC(MAX_R, D41ToGrid(grid), stream, streams, fn, scale, base, partials, pre, post, comb, counters, collapse_pre, norm, x, xq, mx_codes, mx_scales, rows, rms_eps, hc_iters, hc_eps); }

template<uint32_t MAX_R, uint32_t HIDDEN>
static inline SparkGpuError D41HcMixNormStagedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *fn,
	const float *scale, const float *base, float *partials, float *pre, float *post, float *comb, uint32_t *counters, const float *collapse_pre,
	const uint16_t *norm, uint16_t *x, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t rows, float rms_eps, uint32_t hc_iters, float hc_eps)
{ (void)block; return D41HcMixNormStagedLaunchC(MAX_R, D41ToGrid(grid), stream, streams, fn, scale, base, partials, pre, post, comb, counters, collapse_pre, norm, x, xq, mx_codes, mx_scales, rows, rms_eps, hc_iters, hc_eps); }

template<uint32_t MAX_R, uint32_t HIDDEN>
static inline SparkGpuError D41HcMixNormK32Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *fn,
	const float *scale, const float *base, float *partials, float *pre, float *post, float *comb, uint32_t *counters, const float *collapse_pre,
	const uint16_t *norm, uint16_t *x, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t rows, float rms_eps, uint32_t hc_iters, float hc_eps)
{ (void)block; return D41HcMixNormKSplitLaunchC(MAX_R, D41ToGrid(grid), stream, streams, fn, scale, base, partials, pre, post, comb, counters, collapse_pre, norm, x, xq, mx_codes, mx_scales, rows, rms_eps, hc_iters, hc_eps, 32u); }

template<uint32_t MAX_R, uint32_t HIDDEN>
static inline SparkGpuError D41HcMixNormK40Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *fn,
	const float *scale, const float *base, float *partials, float *pre, float *post, float *comb, uint32_t *counters, const float *collapse_pre,
	const uint16_t *norm, uint16_t *x, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t rows, float rms_eps, uint32_t hc_iters, float hc_eps)
{ (void)block; return D41HcMixNormKSplitLaunchC(MAX_R, D41ToGrid(grid), stream, streams, fn, scale, base, partials, pre, post, comb, counters, collapse_pre, norm, x, xq, mx_codes, mx_scales, rows, rms_eps, hc_iters, hc_eps, 40u); }

template<uint32_t QLORA>
static inline SparkGpuError D41UnpackQCodesLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *received, uint8_t *codes, uint8_t *scales, uint32_t own, uint64_t segment)
{ (void)block; return D41UnpackQCodesLaunchC(QLORA, D41ToGrid(grid), stream, received, codes, scales, own, segment); }

template<uint32_t TILE_M, uint32_t TILE_N, uint32_t WARPS_M, uint32_t WARPS_N, uint32_t STAGES, bool OUT_F32>
static inline SparkGpuError D41MxGemmSmallLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *act, const uint8_t *act_scale,
	const uint8_t *w0, const uint8_t *ws0, void *out0, uint32_t dim0, const uint8_t *w1, const uint8_t *ws1, void *out1, uint32_t dim1,
	uint32_t rows, uint32_t input_dim, uint32_t out_stride0 = 0u, uint32_t out_col0 = 0u, const uint32_t *skip_seq = 0,
	const uint32_t *skip_len = 0, const uint32_t *skip_bound = 0, uint32_t skip_max_context = 0u)
{ (void)block; return D41MxGemmSmallLaunchC(TILE_M, OUT_F32 ? 1u : 0u, D41ToGrid(grid), stream, act, act_scale, w0, ws0, out0, dim0, w1, ws1, out1, dim1, rows, input_dim, out_stride0, out_col0, skip_seq, skip_len, skip_bound, skip_max_context); }

static inline SparkGpuError D41ExchangePackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *codes, const uint8_t *scales, const uint32_t *route_expert, const float *route_weight, const uint32_t *slot, const uint8_t *owner, uint32_t ranks, uint32_t capacity, uint32_t hidden, uint32_t top_k, uint32_t experts, uint64_t record_bytes, uint8_t *send)
{ (void)block; return D41ExchangePackLaunchC(D41ToGrid(grid), stream, codes, scales, route_expert, route_weight, slot, owner, ranks, capacity, hidden, top_k, experts, record_bytes, send); }

template <uint32_t RANKS>
static inline SparkGpuError D41ExchangeUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *received_bytes, D41ReceivedRows<RANKS> received, uint32_t capacity, uint32_t hidden, uint32_t top_k, uint64_t record_bytes, uint8_t *codes, uint8_t *scales, uint32_t *route_expert, float *route_weight)
{ (void)block; return D41ExchangeUnpackLaunchC(RANKS, D41ToGrid(grid), stream, received_bytes, received.first, capacity, hidden, top_k, record_bytes, codes, scales, route_expert, route_weight); }

template <uint32_t RANKS>
static inline SparkGpuError D41RecordPlaceLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint32_t *source_token, uint32_t count, D41ReceivedRows<RANKS> received, uint32_t capacity)
{ (void)block; return D41RecordPlaceLaunchC(RANKS, D41ToGrid(grid), stream, source_token, count, received.first, capacity); }

template <uint32_t RANKS>
static inline SparkGpuError D41ExchangeFinalizeLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *packed, const uint32_t *route_packed_row, const uint32_t *route_expert, D41ReceivedRows<RANKS> received, uint32_t capacity, uint32_t top_k, uint32_t local_experts, uint32_t width, uint32_t skip_single, uint16_t *output)
{ (void)block; return D41ExchangeFinalizeLaunchC(RANKS, D41ToGrid(grid), stream, packed, route_packed_row, route_expert, received.first, capacity, top_k, local_experts, width, skip_single, output); }

template <uint32_t RANKS>
static inline SparkGpuError D41FinalizeMapLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *route_expert, const uint32_t *route_packed_row, D41ReceivedRows<RANKS> received, uint32_t capacity, uint32_t top_k, uint32_t local_experts, uint32_t rows, uint32_t mapped, uint32_t *output_row)
{ (void)block; return D41FinalizeMapLaunchC(RANKS, D41ToGrid(grid), stream, route_expert, route_packed_row, received.first, capacity, top_k, local_experts, rows, mapped, output_row); }

static inline SparkGpuError D41ShufflePackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *codes, const uint8_t *scales, const uint32_t *route_expert, const float *route_weight, uint32_t first, uint32_t ranks, uint32_t capacity, uint32_t hidden, uint32_t top_k, uint64_t record_bytes, uint8_t *send)
{ (void)block; return D41ShufflePackLaunchC(D41ToGrid(grid), stream, codes, scales, route_expert, route_weight, first, ranks, capacity, hidden, top_k, record_bytes, send); }

template <uint32_t RANKS>
static inline SparkGpuError D41ShuffleUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *received_bytes, D41ReceivedRows<RANKS> received, uint32_t capacity, uint32_t hidden, uint32_t top_k, uint64_t record_bytes, uint8_t *codes, uint8_t *scales, uint32_t *route_expert, float *route_weight)
{ (void)block; return D41ShuffleUnpackLaunchC(RANKS, D41ToGrid(grid), stream, received_bytes, received.first, capacity, hidden, top_k, record_bytes, codes, scales, route_expert, route_weight); }

template <uint32_t RANKS>
static inline SparkGpuError D41ShuffleSumLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *landing, const uint32_t *slot, D41ReceivedRows<RANKS> received, uint32_t shuffle, uint32_t hidden, uint16_t *output)
{ (void)block; return D41ShuffleSumLaunchC(RANKS, D41ToGrid(grid), stream, landing, slot, received.first, shuffle, hidden, output); }

static inline SparkGpuError D41ShuffleFinishLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *back, const uint16_t *shared, uint32_t live, uint32_t first, uint32_t ranks, uint32_t shuffle, uint32_t hidden, uint16_t *output)
{ (void)block; return D41ShuffleFinishLaunchC(D41ToGrid(grid), stream, back, shared, live, first, ranks, shuffle, hidden, output); }

template <uint32_t RANKS>
static inline SparkGpuError D41DirectFinishLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *landing, const uint32_t *slot, const uint16_t *shared, uint32_t live, uint32_t hidden, uint16_t *output)
{ (void)block; return D41DirectFinishLaunchC(RANKS, D41ToGrid(grid), stream, landing, slot, shared, live, hidden, output); }

static inline SparkGpuError D41WindowAssembleLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *own_kv, const uint16_t *edges, uint16_t *window_kv, uint32_t own, uint32_t edge, uint32_t first)
{ (void)block; return D41WindowAssembleLaunchC(D41ToGrid(grid), stream, own_kv, edges, window_kv, own, edge, first); }

static inline SparkGpuError D41TailPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *pre, uint32_t rank, uint32_t rows, uint32_t source_first, uint32_t own, uint32_t first, uint32_t tail_own, uint32_t capacity, uint32_t width, uint4 *send, uint4 *send_pre)
{ (void)block; return D41TailPackLaunchC(D41ToGrid(grid), stream, streams, pre, rank, rows, source_first, own, first, tail_own, capacity, width, (D41U32x4 *)send, (D41U32x4 *)send_pre); }

static inline SparkGpuError D41TailUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint4 *received, const uint4 *received_pre, uint32_t rank, uint32_t rows, uint32_t source_first, uint32_t own, uint32_t first, uint32_t tail_own, uint32_t capacity, uint32_t width, uint16_t *streams, float *pre)
{ (void)block; return D41TailUnpackLaunchC(D41ToGrid(grid), stream, (const D41U32x4 *)received, (const D41U32x4 *)received_pre, rank, rows, source_first, own, first, tail_own, capacity, width, streams, pre); }

static inline SparkGpuError D41TailRowsPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint4 *rows_data, uint32_t row_vectors, uint32_t record_vectors, uint32_t rank, uint32_t rows, uint32_t source_first, uint32_t own, uint32_t first, uint32_t tail_own, uint32_t capacity, uint4 *send)
{ (void)block; return D41TailRowsPackLaunchC(D41ToGrid(grid), stream, (const D41U32x4 *)rows_data, row_vectors, record_vectors, rank, rows, source_first, own, first, tail_own, capacity, (D41U32x4 *)send); }

static inline SparkGpuError D41TailRowsUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint4 *received, uint32_t row_vectors, uint32_t record_vectors, uint32_t rank, uint32_t rows, uint32_t source_first, uint32_t own, uint32_t first, uint32_t tail_own, uint32_t capacity, uint4 *rows_data)
{ (void)block; return D41TailRowsUnpackLaunchC(D41ToGrid(grid), stream, (const D41U32x4 *)received, row_vectors, record_vectors, rank, rows, source_first, own, first, tail_own, capacity, (D41U32x4 *)rows_data); }

template <uint32_t RANKS>
static inline SparkGpuError D41EngramSlotsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, uint32_t rows, uint32_t own, uint32_t columns, uint64_t part, uint64_t table_rows, uint32_t *slot, uint32_t *counts)
{ (void)block; return D41EngramSlotsLaunchC(RANKS, D41ToGrid(grid), stream, ids, rows, own, columns, part, table_rows, slot, counts); }

static inline SparkGpuError D41EngramPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, const uint32_t *slot, const uint8_t *payload, const uint8_t *scale, uint32_t own, uint32_t columns, uint64_t first_row, uint64_t local_rows, uint32_t capacity, uint8_t *send)
{ (void)block; return D41EngramPackLaunchC(D41ToGrid(grid), stream, ids, slot, payload, scale, own, columns, first_row, local_rows, capacity, send); }

static inline SparkGpuError D41EngramUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, const uint32_t *slot, const uint8_t *received, uint32_t rows, uint32_t own_first, uint32_t columns, uint64_t part, uint64_t table_rows, uint32_t capacity, uint16_t *embed)
{ (void)block; return D41EngramUnpackLaunchC(D41ToGrid(grid), stream, ids, slot, received, rows, own_first, columns, part, table_rows, capacity, embed); }

static inline SparkGpuError D41FinalizeSliceLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *slice_out, const uint16_t *received, const uint32_t *route_expert, const uint32_t *route_packed_row, uint16_t *output, uint32_t top_k, uint32_t local_experts, uint32_t degree, uint32_t hidden_slice, uint64_t source_stride, uint64_t shared_offset, const uint16_t *shared_partial)
{ (void)block; return D41FinalizeSliceLaunchC(D41ToGrid(grid), stream, slice_out, received, route_expert, route_packed_row, output, top_k, local_experts, degree, hidden_slice, source_stride, shared_offset, shared_partial); }

static inline SparkGpuError D41SliceGatherLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gathered, uint16_t *output, uint32_t rows, uint32_t hidden_slice, uint32_t degree)
{ (void)block; return D41SliceGatherLaunchC(D41ToGrid(grid), stream, gathered, output, rows, hidden_slice, degree); }

static inline SparkGpuError D41ExpertActLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate_up, const float *packed_weight, const uint32_t *group_row_offset, uint32_t local_experts, uint8_t *codes, uint16_t *act, uint32_t routes, uint32_t width, float limit)
{ (void)block; return D41ExpertActLaunchC(D41ToGrid(grid), stream, gate_up, packed_weight, group_row_offset, local_experts, codes, act, routes, width, limit); }

static inline SparkGpuError D41MoeFinalizeF32Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *packed, const uint32_t *route_packed_row, const uint32_t *route_expert, const float *shared, float *output, uint32_t top_k, uint32_t local_experts, uint32_t width)
{ (void)block; return D41MoeFinalizeF32LaunchC(D41ToGrid(grid), stream, packed, route_packed_row, route_expert, shared, output, top_k, local_experts, width); }

static inline SparkGpuError D41MoeFinalizeF32ToBf16Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *packed, const uint32_t *route_packed_row, const uint32_t *route_expert, const float *shared, uint16_t *output, uint32_t top_k, uint32_t local_experts, uint32_t width)
{ (void)block; return D41MoeFinalizeF32ToBf16LaunchC(D41ToGrid(grid), stream, packed, route_packed_row, route_expert, shared, output, top_k, local_experts, width); }

static inline SparkGpuError D41SumSourcesF32Launch(dim3 grid, dim3 block, SparkGpuStream stream, const float *gathered, uint16_t *output, uint64_t elements, uint32_t degree)
{ (void)block; return D41SumSourcesF32LaunchC(D41ToGrid(grid), stream, gathered, output, elements, degree); }

static inline SparkGpuError D41SumGatheredLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gathered, uint16_t *output, uint64_t elements, uint32_t degree)
{ (void)block; return D41SumGatheredLaunchC(D41ToGrid(grid), stream, gathered, output, elements, degree); }

static inline SparkGpuError D41PackIndexQueriesMxfp4Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *src, uint32_t *codes, uint8_t *scales, uint64_t octets)
{ (void)block; return D41PackIndexQueriesMxfp4LaunchC(D41ToGrid(grid), stream, src, codes, scales, octets); }

template<class Geometry>
static inline SparkGpuError D41PackIndexKeysMxfp4Launch(dim3 grid, dim3 block, SparkGpuStream stream, LmKvShardView view,
	const uint32_t *sequences, const uint32_t *lengths, uint32_t stride, uint32_t *codes, uint32_t *scales)
{ (void)block; return D41PackIndexKeysMxfp4LaunchC(Geometry::kPageSlots, Geometry::kSlotBytes, D41ToGrid(grid), stream, view, sequences, lengths, stride, codes, scales); }

template<bool ROUND_BF16>
static inline SparkGpuError D41IndexScoreMxfp4Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *q_codes,
	const uint32_t *q_scales, const uint16_t *head_weight, const uint32_t *k_codes, const uint32_t *k_scales, SparkKvShard shard,
	const uint32_t *seq_of_row, const uint32_t *ctx_len, const uint32_t *row_pos, const uint8_t *mask, uint32_t block_stride,
	uint32_t rows, uint32_t score_stride, float *scores, uint32_t dense_limit = 0u)
{ (void)block; return D41IndexScoreMxfp4LaunchC(ROUND_BF16 ? 1u : 0u, D41ToGrid(grid), stream, q_codes, q_scales, head_weight, k_codes, k_scales, shard, seq_of_row, ctx_len, row_pos, mask, block_stride, rows, score_stride, scores, dense_limit); }

static inline SparkGpuError D41WholeBlockMaxLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *scores, uint64_t score_stride, const uint32_t *seq, const uint32_t *len, const uint32_t *bound, float *block_scores, uint32_t block_stride, uint32_t grain, uint32_t dense_rows)
{ (void)block; return D41WholeBlockMaxLaunchC(D41ToGrid(grid), stream, scores, score_stride, seq, len, bound, block_scores, block_stride, grain, dense_rows); }

static inline SparkGpuError D41WholeBlockApplyLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *scores, uint64_t score_stride, uint32_t grain, const uint8_t *mask, uint32_t block_stride, const uint32_t *seq, const uint32_t *len, const uint32_t *bound, uint32_t dense_rows)
{ (void)block; return D41WholeBlockApplyLaunchC(D41ToGrid(grid), stream, scores, score_stride, grain, mask, block_stride, seq, len, bound, dense_rows); }

static inline SparkGpuError D41WholeBlockMaskLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *block_scores, const uint32_t *chosen, uint32_t keep, uint8_t *mask, uint32_t block_stride, const uint32_t *seq = 0, const uint32_t *len = 0, const uint32_t *bound = 0, uint32_t grain = 0u, uint32_t dense_rows = 0u)
{ (void)block; return D41WholeBlockMaskLaunchC(D41ToGrid(grid), stream, block_scores, chosen, keep, mask, block_stride, seq, len, bound, grain, dense_rows); }

template<class Geometry, bool ROUND_BF16 = false>
static inline SparkGpuError D41IndexScoreDirectLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *index_query_bf16,
	const uint16_t *head_weight, LmKvShardView index_view, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position,
	const uint8_t *mask, uint32_t block_stride, uint32_t rows, uint32_t score_stride, float qk_scale, float *scores,
	const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0, uint32_t dense_limit = 0u)
{ (void)block; (void)ROUND_BF16; return D41IndexScoreDirectLaunchC(Geometry::kPageSlots, Geometry::kSlotBytes, D41ToGrid(grid), stream, index_query_bf16, head_weight, index_view, sequence_of_row, context_length, row_position, mask, block_stride, rows, score_stride, qk_scale, scores, fork_positions, slot_offsets, dense_limit); }

static inline SparkGpuError D41TopkExactLaunch(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t *out_indices,
	SparkGpuStream stream, const uint32_t *sequence_of_row = 0, const uint32_t *context_length = 0, const uint32_t *row_position = 0,
	uint32_t dense_limit = 0u, uint32_t pool_stride = 1u, float *scratch_values = 0, uint32_t *scratch_positions = 0, uint64_t scratch_entries = 0u)
{ return D41TopkExactLaunchC(scores, rows, n, k, out_indices, stream, sequence_of_row, context_length, row_position, dense_limit, pool_stride, scratch_values, scratch_positions, scratch_entries); }

template<uint32_t EXPERTS, uint32_t TOP_K>
static inline SparkGpuError D41TopkRoutePackedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *router_logits,
	const float *router_bias, float route_scale, uint32_t *fault, uint32_t *route_expert, float *route_weight, uint32_t *group_row_offset,
	uint32_t *route_packed_row, uint32_t *route_source_token, uint32_t tile_m, uint32_t neuron_tiles_up, uint32_t *tile_prefix_up,
	uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight, uint32_t rows, const uint32_t *row_valid = 0, uint32_t *active_out = 0)
{ (void)block; return D41TopkRoutePackedLaunchC(D41ToGrid(grid), stream, router_logits, router_bias, route_scale, fault, route_expert, route_weight, group_row_offset, route_packed_row, route_source_token, tile_m, neuron_tiles_up, tile_prefix_up, neuron_tiles_down, tile_prefix_down, packed_weight, rows, row_valid, active_out); }

template<uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t THREADS, uint32_t HELD_PLUS_ONE, uint32_t TOP_K, uint32_t MAX_COPIES, uint32_t HIDDEN, uint32_t MAX_R, uint32_t EPB = 1u>
static inline SparkGpuError D41FusedRouterBalanceLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *router_w, const uint16_t *x,
	float *router_logits, const float *router_bias, float route_scale, uint32_t *fault, uint32_t *route_expert, float *route_weight,
	uint32_t *route_global, uint32_t rows, uint32_t rank, uint32_t copies, uint32_t row_invariant, const uint8_t *owner, const uint8_t *backup,
	const uint8_t *group, uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token, uint32_t tile_m,
	uint32_t neuron_tiles_up, uint32_t *tile_prefix_up, uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight,
	uint32_t *counter, const uint32_t *row_valid = 0)
{ (void)block; return D41FusedRouterBalanceLaunchC(RANKS, LOCAL, HELD_PLUS_ONE, MAX_R, D41ToGrid(grid), stream, router_w, x, router_logits, router_bias, route_scale, fault, route_expert, route_weight, route_global, rows, rank, copies, row_invariant, owner, backup, group, group_row_offset, route_packed_row, route_source_token, tile_m, neuron_tiles_up, tile_prefix_up, neuron_tiles_down, tile_prefix_down, packed_weight, counter, row_valid); }

template<uint32_t EXPERTS, uint32_t TOP_K, uint32_t HIDDEN, uint32_t MAX_R, uint32_t EPB = 1u>
static inline SparkGpuError D41FusedRouterPackedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *router_w, const uint16_t *x,
	float *router_logits, const float *router_bias, float route_scale, uint32_t *fault, uint32_t *route_expert, float *route_weight,
	uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token, uint32_t tile_m, uint32_t neuron_tiles_up,
	uint32_t *tile_prefix_up, uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight, uint32_t rows, uint32_t *counter,
	const uint32_t *row_valid = 0, uint32_t *active_out = 0)
{ (void)block; return D41FusedRouterPackedLaunchC(MAX_R, D41ToGrid(grid), stream, router_w, x, router_logits, router_bias, route_scale, fault, route_expert, route_weight, group_row_offset, route_packed_row, route_source_token, tile_m, neuron_tiles_up, tile_prefix_up, neuron_tiles_down, tile_prefix_down, packed_weight, rows, counter, row_valid, active_out); }

template<uint32_t EXPERTS>
static inline SparkGpuError D41CompactActiveExpertsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *group_row_offset, uint32_t *active_out, uint32_t count = EXPERTS)
{ (void)block; return D41CompactActiveExpertsLaunchC(EXPERTS, D41ToGrid(grid), stream, group_row_offset, active_out, count); }

template<uint32_t STAGES, uint32_t TILE_N = 16u>
static inline SparkGpuError D41MxGemmBatch16Launch(dim3 grid, dim3 block, SparkGpuStream stream, const D41MxBatchDesc desc, uint32_t rows)
{ (void)block; return D41MxGemmBatch16LaunchC(TILE_N, D41ToGrid(grid), stream, &desc, rows); }

template<uint32_t MAX_R, uint32_t OUT_DIM, uint32_t MAX_WIDTH>
static inline SparkGpuError D41SharedPartialsFusedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const D41SharedPartialsDesc desc,
	const uint16_t *received, uint64_t stride, uint32_t rows)
{ (void)block; return D41SharedPartialsFusedLaunchC(MAX_R, OUT_DIM, D41ToGrid(grid), stream, &desc, received, stride, rows); }

template<uint32_t WARP_CHUNKS, uint32_t STAGES, uint32_t EXPERTS, uint32_t SLICE, uint32_t INTER, uint32_t OUT_DIM>
static inline SparkGpuError D41CellMxW2DirectLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *w2_cells,
	const uint16_t *recv_base, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *active_experts,
	uint32_t routes, uint64_t recv_stride)
{ (void)block; return D41CellMxW2DirectLaunchC(WARP_CHUNKS, EXPERTS, SLICE, INTER, OUT_DIM, D41ToGrid(grid), stream, w2_cells, recv_base, output_bf16, group_row_offset, active_experts, routes, recv_stride); }

template<uint32_t WARP_CHUNKS, uint32_t STAGES, uint32_t EXPERTS, uint32_t IN_DIM, uint32_t OUT_DIM>
static inline SparkGpuError D41CellMxW13DirectLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *w13_cells,
	const uint8_t *act_codes, const uint8_t *act_scales, uint16_t *output_bf16, const uint32_t *group_row_offset,
	const uint32_t *route_source_token, const uint32_t *active_experts, uint32_t routes)
{ (void)block; return D41CellMxW13DirectLaunchC(WARP_CHUNKS, EXPERTS, IN_DIM, OUT_DIM, D41ToGrid(grid), stream, w13_cells, act_codes, act_scales, output_bf16, group_row_offset, route_source_token, active_experts, routes); }

template<uint32_t EXPERTS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t MODE_RECV, uint32_t SLICE, uint32_t CELLS_PER_BLK = 4u, uint32_t STAGES = 3u>
static inline SparkGpuError D41CellFp4GemvLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *cells, const uint16_t *act_bf16,
	const uint16_t *recv_base, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token,
	const uint32_t *active_experts, uint32_t routes, uint64_t recv_stride)
{ (void)block; return D41CellFp4GemvLaunchC(EXPERTS, IN_DIM, OUT_DIM, MODE_RECV, SLICE, CELLS_PER_BLK, D41ToGrid(grid), stream, cells, act_bf16, recv_base, output_bf16, group_row_offset, route_source_token, active_experts, routes, recv_stride); }

static inline int32_t D41CellMxExpertsSplit(const void *weight, const void *upper, uint32_t split, D41CellMxCodes mx, uint16_t *output_bf16,
	const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t activation_packed,
	uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{ return D41CellMxExpertsSplitC(weight, upper, split, &mx, output_bf16, group_row_offset, route_source_token, groups, packed_rows, activation_packed, input_dimension, output_dimension, stream); }

template<uint32_t DIM, uint32_t QTILES>
static inline uint64_t D41AttendSharedBytes(uint32_t listed)
{ (void)DIM; (void)QTILES; return D41AttendSharedBytesC(listed); }

template<class Geometry, uint32_t DIM, uint32_t QTILES = 1u, bool USE_ROPE_TABLE = false>
static inline SparkGpuError D41AttendLaunch(LmKvShardView cache, uint32_t compressed, const uint16_t *query, const uint32_t *sequence_of_row,
	const uint32_t *length, const uint32_t *bound, const uint32_t *selected, uint32_t topk, const uint16_t *wave_kv, const uint16_t *ring,
	uint64_t ring_slot_stride, uint32_t ring_rows, const uint32_t *positions, const uint32_t *row_lane, const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot, const float *sink, float qk_scale, uint16_t *output, const float *frequency,
	uint32_t rope_offset, uint32_t group_heads, uint8_t *codes, uint32_t rows, uint32_t live, uint32_t row_base, SparkGpuStream stream,
	uint64_t query_part_stride = 0u, uint64_t output_part_stride = 0u, uint64_t codes_part_stride = 0u,
	const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0, const uint32_t *parent_rows = 0,
	const void *rope_sc = 0, uint32_t passes = 1u)
{
	return D41AttendLaunchC(Geometry::kPageSlots, Geometry::kSlotBytes, DIM, QTILES, USE_ROPE_TABLE ? 1u : 0u, cache, compressed, query,
		sequence_of_row, length, bound, selected, topk, wave_kv, ring, ring_slot_stride, ring_rows, positions, row_lane, sequence_row_begin,
		sequence_row_indices, recurrent_slot, sink, qk_scale, output, frequency, rope_offset, group_heads, codes, rows, live, row_base, stream,
		query_part_stride, output_part_stride, codes_part_stride, fork_positions, slot_offsets, parent_rows, (const D41Float2 *)rope_sc, passes);
}

template<class Geometry, uint32_t DIM, uint32_t MODE>
static inline SparkGpuError D41AttendSplitDecodeLaunch(LmKvShardView cache, uint32_t compressed, const uint16_t *query, const uint32_t *sequence_of_row,
	const uint32_t *length, const uint32_t *bound, const uint32_t *selected, uint32_t topk, const uint16_t *wave_kv, uint16_t *ring,
	uint64_t ring_slot_stride, uint32_t ring_rows, const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot, const float *sink, float qk_scale,
	const void *rope_sc, uint32_t group_heads, uint16_t *group_input, uint8_t *codes, float *partials, uint32_t *counters, uint32_t rows,
	uint32_t splits, uint32_t commit, SparkGpuStream stream, uint32_t row_base = 0u, const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0, const uint32_t *parent_rows = 0, uint32_t out_rows = 0u)
{
	return D41AttendSplitDecodeLaunchC(Geometry::kPageSlots, Geometry::kSlotBytes, DIM, MODE, cache, compressed, query, sequence_of_row, length,
		bound, selected, topk, wave_kv, ring, ring_slot_stride, ring_rows, positions, row_lane, row_ordinal, sequence_row_begin, sequence_row_indices,
		recurrent_slot, sink, qk_scale, (const D41Float2 *)rope_sc, group_heads, group_input, codes, partials, counters, rows, splits, commit, stream,
		row_base, fork_positions, slot_offsets, parent_rows, out_rows);
}
