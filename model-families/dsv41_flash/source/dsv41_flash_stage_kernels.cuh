#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/dtype.cuh"
#include "inference/kernels/fused/arrival.cuh"
#include "inference/kernels/hc.cuh"
#include "inference/kernels/index_score.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/mma.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_exact.cuh"
#include "inference/kernels/topk_warp.cuh"
#include "dsv41_flash_kernels.cuh"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define D41K_THREADS 256u
#define D41K_HC 4u
#define D41K_ROPE_PAIRS 32u
#define D41K_LATENT 512u
#define D41K_RECORD (D41K_LATENT + 2u)
#define D41K_NO_ROW 0xffffffffu
#define D41K_FOLD_KEYS 8u
#define D41K_WINDOW_KEYS 128u
#define D41K_WINDOW_BATCH 16u
#define D41K_WINDOW_PARTS 8u
#define D41K_WINDOW_PART_KEYS (D41K_WINDOW_KEYS / D41K_WINDOW_PARTS)
#define D41K_WINDOW_PART_SLICE (D41K_LATENT / D41K_WINDOW_PARTS)
#define D41K_GRID_ITEMS 32768u
#define D41K_BACKUP_FLAG 0x80000000u
#define D41K_BACKUP_EXPERT_ROUTES 93u
#define D41K_BACKUP_ROUNDS 64u
#define D41K_BACKUP_PAIR_SLACK (2u * D41K_BACKUP_EXPERT_ROUTES)
#define D41K_SLOT_WARPS 32u
#define D41K_ENGRAM_DIM 256u
#define D41K_ENGRAM_SCALES (D41K_ENGRAM_DIM / 32u)
#define D41K_ENGRAM_RECORD_BYTES (D41K_ENGRAM_DIM + 16u)

static inline float D41Powf(float a, float b)
{
	const double lg = log2((double)a);
	const float hi = (float)lg, lo = (float)(lg - (double)hi), ph = b * hi;
	const float pl = fmaf(b, lo, fmaf(b, hi, -ph)), ri = nearbyintf(ph), f = (ph - ri) + pl;
	float p = 0x1.3f971cp-13f;
	p = fmaf(f, p, 0.0013391353422775864601f);
	p = fmaf(f, p, 0.0096188392490148544312f);
	p = fmaf(f, p, 0.055503588169813156128f);
	p = fmaf(f, p, 0.24022644758224487305f);
	p = fmaf(f, p, 0.69314718246459960938f);
	p = fmaf(f, p, 1.0f);
	return ldexpf(p, (int)ri);
}

static inline SparkGpuError D41LaunchFrequencies(float *table, double theta, double compress_theta, double factor, double original,
	double beta_fast, double beta_slow)
{
	const double rope = 2.0 * D41K_ROPE_PAIRS;
	const double low_raw = rope * log(original / (beta_fast * 2.0 * M_PI)) / (2.0 * log(compress_theta));
	const double high_raw = rope * log(original / (beta_slow * 2.0 * M_PI)) / (2.0 * log(compress_theta));
	const double low = floor(low_raw) > 0.0 ? floor(low_raw) : 0.0;
	const double high = ceil(high_raw) < rope - 1.0 ? ceil(high_raw) : rope - 1.0;
	const double span = high - low > 1e-3 ? high - low : 1e-3;
	float host[2u * D41K_ROPE_PAIRS];
	const float inv_rope = 1.0f / (float)(2u * D41K_ROPE_PAIRS), inv_factor = 1.0f / (float)factor;
	const float low_f = (float)low, inv_span = 1.0f / (float)span;
	for ( uint32_t pair = 0u; pair < D41K_ROPE_PAIRS; ++pair )
	{
		const float exp_v = (float)(2u * pair) * inv_rope;
		host[pair] = 1.0f / D41Powf((float)theta, exp_v);
		const float cf = 1.0f / D41Powf((float)compress_theta, exp_v);
		const float ramp = fminf(fmaxf(((float)pair - low_f) * inv_span, 0.0f), 1.0f);
		const float smooth = 1.0f - ramp;
		host[D41K_ROPE_PAIRS + pair] = (cf * inv_factor) * (1.0f - smooth) + cf * smooth;
	}
	return SparkGpuMemcpy(table, host, sizeof(host), SPARK_GPU_COPY_HOST_TO_DEVICE);
}

static __device__ __forceinline__ void D41RopeTurn(uint32_t position, int32_t shift, float inverse_frequency, uint32_t inverse, float *sine,
	float *cosine)
{
	const float angle = __fmul_rn((float)((int64_t)position + shift), inverse_frequency);
	*sine = sinf(angle);
	*cosine = cosf(angle);
	if ( inverse != 0u )
		*sine = -*sine;
}

static inline SparkGpuError D41RopeTableLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *positions, const float *freq,
	float2 *full_sc, float2 *comp_sc, uint32_t rows)
{ return D41Skl2Launch(D41SKL2_d41_rope_table_32, grid, block, 0, stream, positions, freq, full_sc, comp_sc, rows); }

static inline SparkGpuError D41RopeRowsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint16_t *data, uint32_t heads, uint32_t head_stride,
	uint32_t rope_offset, const uint32_t *positions, int32_t shift, const float *inverse_frequency, uint32_t inverse, const uint32_t *row_valid,
	const float2 *rope_sc = 0)
{ return D41Skl2Launch(D41SKL2_d41_rope_rows_32, grid, block, 0, stream, data, heads, head_stride, rope_offset, positions, shift, inverse_frequency, inverse, row_valid, rope_sc); }

static inline SparkGpuError D41Fp8SliceLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *payload, const uint8_t *block_scale,
	uint8_t *weight, uint8_t *row_scale, uint16_t *wide, uint32_t columns, uint32_t row_first, uint32_t column_first, uint32_t output_columns)
{ return D41Skl2Launch(D41SKL2_d41_fp8_slice_256, grid, block, 0, stream, payload, block_scale, weight, row_scale, wide, columns, row_first, column_first, output_columns); }

static inline SparkGpuError D41CompressorRowsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *kv, const float *score, uint16_t *pooled,
	uint32_t *emit_row, float *state, const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot, uint32_t ratio,
	uint32_t state_stride_floats, uint32_t width, const uint32_t *slots = 0, const uint32_t *parent_rows = 0,
	const uint16_t *norm = 0, float norm_eps = 0.0f, uint32_t save_inline = 0u)
{
	return D41Skl2Launch(D41SKL2_d41_compressor_rows_256, grid, block, 0, stream, kv, score, pooled, emit_row, state, positions, row_lane, row_ordinal,
		sequence_row_begin, sequence_row_indices, recurrent_slot, ratio, state_stride_floats, width, slots, parent_rows, norm, norm_eps, save_inline);
}

static inline SparkGpuError D41CompressorSaveLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *kv, const float *score, float *state,
	const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *sequence_row_begin, const uint32_t *recurrent_slot,
	uint32_t rows, uint32_t ratio, uint32_t state_stride_floats, uint32_t width, uint32_t commit, const uint32_t *lane_count, const uint32_t *path_rows = 0)
{ return D41Skl2Launch(D41SKL2_d41_compressor_save_256, grid, block, 0, stream, kv, score, state, positions, row_lane, row_ordinal, sequence_row_begin, recurrent_slot, rows, ratio, state_stride_floats, width, commit, lane_count, path_rows); }

static inline SparkGpuError D41CompressedTreeMapLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *fork_positions,
	const uint32_t *slot_offsets, uint32_t *compressed_fork, uint32_t *compressed_offset, uint32_t rows, uint32_t ratio)
{ return D41Skl2Launch(D41SKL2_d41_compressed_tree_map_256, grid, block, 0, stream, fork_positions, slot_offsets, compressed_fork, compressed_offset, rows, ratio); }

template<class Geometry>
static inline SparkGpuError D41CompressedPathMoveLaunch(dim3 grid, dim3 block, SparkGpuStream stream, LmKvShardView view,
	const uint32_t *sequence_of_row, const uint32_t *positions, const uint32_t *path_rows, const uint32_t *path_count,
	const uint32_t *slots, uint32_t ratio, uint32_t elements)
{
	return D41Skl2Launch(D41SKL2_d41_compressed_path_move_256, grid, block, 0, stream, view, sequence_of_row, positions, path_rows, path_count,
		slots, ratio, elements, (uint32_t)Geometry::kPageSlots, (uint32_t)Geometry::kSlotBytes);
}

static inline SparkGpuError D41TreeNgramHashLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *token_ids, const int32_t *token_map,
	const uint32_t *positions, const uint32_t *parent_rows, const uint32_t *recurrent_slot, const int32_t *history, uint32_t history_stride,
	const int64_t *multipliers, const int64_t *primes, const int64_t *offsets, int64_t *ids, uint32_t rows, uint32_t orders, uint32_t heads, int32_t pad)
{
	return D41Skl2Launch(D41SKL2_d41_tree_ngram_hash_64, grid, block, 0, stream, token_ids, token_map, positions, parent_rows, recurrent_slot,
		history, history_stride, multipliers, primes, offsets, ids, rows, orders, heads, (uint32_t)pad);
}

static inline SparkGpuError D41RowLanesLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *seq_row_begin,
	const uint32_t *seq_row_indices, uint32_t *row_lane, uint32_t *row_ordinal)
{
	return D41Skl2Launch(D41SKL2_ngram_row_lanes_256, grid, block, 0, stream, seq_row_begin, seq_row_indices, row_lane, row_ordinal);
}

static inline SparkGpuError D41NgramHashLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *token_ids, const int32_t *token_map,
	const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *seq_row_begin, const uint32_t *seq_row_indices,
	const uint32_t *recurrent_slot, const int32_t *history, uint32_t history_stride, const int64_t *multipliers, const int64_t *primes,
	const int64_t *offsets, int64_t *ids, uint32_t rows, uint32_t orders, uint32_t heads, int32_t pad, int32_t block_token, uint32_t block_from)
{
	return D41Skl2Launch(D41SKL2_ngram_hash_64, grid, block, 0, stream, token_ids, token_map, positions, row_lane, row_ordinal, seq_row_begin,
		seq_row_indices, recurrent_slot, history, history_stride, multipliers, primes, offsets, ids, rows, orders, heads, (uint32_t)pad,
		(uint32_t)block_token, block_from);
}

static inline SparkGpuError D41NgramHistoryLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *token_ids, const int32_t *token_map,
	const uint32_t *seq_row_begin, const uint32_t *seq_row_indices, const uint32_t *recurrent_slot, int32_t *history, uint32_t history_stride,
	uint32_t sequences, uint32_t orders, uint32_t commit, const uint32_t *lane_count)
{
	return D41Skl2Launch(D41SKL2_ngram_history_64, grid, block, 0, stream, token_ids, token_map, seq_row_begin, seq_row_indices, recurrent_slot,
		history, history_stride, sequences, orders, commit, lane_count);
}

static inline SparkGpuError D41NgramGatherE8m0Launch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, const uint8_t *payload,
	const uint8_t *scale, uint16_t *embed, uint64_t first_row, uint64_t local_rows, uint32_t columns, uint32_t head_dim)
{
	return D41Skl2Launch(D41SKL2_ngram_gather_e8m0_256, grid, block, 0, stream, ids, payload, scale, embed, first_row, local_rows, columns, head_dim);
}

static inline SparkGpuError D41NgramGatherFetchedE8m0Launch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, const uint8_t *fetched,
	const uint8_t *scale, uint16_t *embed, uint64_t first_row, uint64_t local_rows, uint32_t columns, uint32_t head_dim)
{
	return D41Skl2Launch(D41SKL2_ngram_gather_fetched_e8m0_256, grid, block, 0, stream, ids, fetched, scale, embed, first_row, local_rows, columns, head_dim);
}

static inline SparkGpuError D41CompressedEmitPositionLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *positions,
	uint32_t *bound_position, uint32_t rows, uint32_t ratio)
{ return D41Skl2Launch(D41SKL2_d41_compressed_emit_position_256, grid, block, 0, stream, positions, bound_position, rows, ratio); }

static inline SparkGpuError D41CompressedLengthLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *context_length,
	uint32_t *compressed_length, uint32_t sequences, uint32_t ratio)
{ return D41Skl2Launch(D41SKL2_d41_compressed_length_256, grid, block, 0, stream, context_length, compressed_length, sequences, ratio); }

template<class Geometry>
static inline SparkGpuError D41StoreCompressedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, LmKvShardView view,
	const uint16_t *latent, const uint16_t *index_key, const uint32_t *emit_row, const uint32_t *sequence_of_row, uint32_t index_width)
{
	return D41Skl2Launch(D41SKL2_d41_store_compressed_256, grid, block, 0, stream, view, latent, index_key, emit_row, sequence_of_row,
		index_width, (uint32_t)Geometry::kPageSlots, (uint32_t)Geometry::kSlotBytes);
}

template<class Geometry>
static inline SparkGpuError D41CompressFinishStoreLaunch(dim3 grid, dim3 block, SparkGpuStream stream, LmKvShardView view, const uint16_t *latent,
	const uint16_t *index_key, const uint16_t *idx_kn, const uint32_t *positions, int32_t shift, const float *freq, const uint32_t *emit_row,
	const uint32_t *sequence_of_row, uint32_t index_width, float eps)
{
	return D41Skl2Launch(D41SKL2_d41_compress_finish_store_256, grid, block, 0, stream, view, latent, index_key, idx_kn, positions, shift, freq,
		emit_row, sequence_of_row, index_width, eps, (uint32_t)Geometry::kPageSlots, (uint32_t)Geometry::kSlotBytes);
}

static inline SparkGpuError D41IndexQueryPrepLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint16_t *query, uint16_t *weight,
	const uint32_t *positions, const float *freq, uint32_t heads, uint32_t dim, float weight_scale, const uint32_t *skip_seq,
	const uint32_t *skip_len, const uint32_t *skip_bound, uint32_t skip_max_context, const float2 *rope_sc = 0)
{
	return D41Skl2Launch(D41SKL2_d41_index_query_prep_64, grid, block, 0, stream, query, weight, positions, freq, heads, dim, weight_scale,
		skip_seq, skip_len, skip_bound, skip_max_context, rope_sc);
}

static inline SparkGpuError D41GatherPlanLaunch(SparkGpuStream stream, uint32_t *plan, uint32_t capacity, const uint32_t *sequence_of_row,
	const uint32_t *length)
{ return D41Skl2Launch(D41SKL2_d41_gather_plan_32, 1u, 32u, 0, stream, plan, capacity, sequence_of_row, length); }

static inline SparkGpuError D41RingPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *rings, const uint32_t *recurrent_slot,
	uint64_t slot_stride, uint32_t ring_elements, uint16_t *send)
{ return D41Skl2Launch(D41SKL2_d41_ring_pack_256, grid, block, 0, stream, rings, recurrent_slot, slot_stride, ring_elements, send); }

static inline void D41InitRecords(float *records, uint64_t destination_stride, uint32_t rows, uint32_t heads_per_destination, uint32_t destinations,
	SparkGpuStream stream)
{
	const uint32_t span = rows * heads_per_destination * D41K_RECORD, blocks = (span + D41K_THREADS - 1u) / D41K_THREADS;
	D41Skl2Launch(D41SKL2_d41_init_records_256, blocks < 1024u ? (blocks == 0u ? 1u : blocks) : 1024u, D41K_THREADS, 0, stream, records, destination_stride, span, destinations);
}

static inline SparkGpuError D41WindowFoldLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *records, uint64_t destination_stride,
	uint32_t heads_per_destination, const uint16_t *query, uint64_t query_rank_stride, const uint16_t *wave_kv, const uint16_t *ring,
	const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot, uint64_t ring_slot_stride, uint32_t ring_rows, uint32_t window,
	uint32_t degree, uint32_t rank, float qk_scale, uint32_t record_heads, uint32_t record_copies, const uint32_t *parent_rows = 0)
{
	return D41Skl2Launch(D41SKL2_d41_window_fold_256, grid, block, 0, stream, records, destination_stride, heads_per_destination, query,
		query_rank_stride, wave_kv, ring, positions, row_lane, row_ordinal, sequence_row_begin, sequence_row_indices, recurrent_slot,
		ring_slot_stride, ring_rows, window, degree, rank, qk_scale, record_heads, record_copies, parent_rows);
}

static inline SparkGpuError D41WindowFoldWholeLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *records, uint32_t heads,
	const uint16_t *query, const uint16_t *wave_kv, const uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane,
	const uint32_t *row_ordinal, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot,
	uint64_t ring_slot_stride, uint32_t window, float qk_scale)
{
	return D41Skl2Launch(D41SKL2_d41_window_fold_whole_256, grid, block, 0, stream, records, heads, query, wave_kv, ring, positions, row_lane,
		row_ordinal, sequence_row_begin, sequence_row_indices, recurrent_slot, ring_slot_stride, window, qk_scale);
}

template<uint32_t BLOCK_HEADS = 4u>
static inline SparkGpuError D41WindowFoldWholeTiledLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *records, uint32_t heads,
	const uint16_t *query, const uint16_t *wave_kv, const uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane,
	const uint32_t *row_ordinal, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot,
	uint64_t ring_slot_stride, uint32_t window, float qk_scale)
{
	static_assert(BLOCK_HEADS == 4u, "tiled window fold skl2 supports 4 heads per block");
	return D41Skl2Launch(D41SKL2_d41_window_fold_whole_tiled4_256, grid, block, 0, stream, records, heads, query, wave_kv, ring, positions,
		row_lane, row_ordinal, sequence_row_begin, sequence_row_indices, recurrent_slot, ring_slot_stride, window, qk_scale);
}

static inline SparkGpuError D41WindowFoldClusterLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *records, uint32_t heads,
	const uint16_t *query, const uint16_t *wave_kv, const uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane,
	const uint32_t *row_ordinal, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot,
	uint64_t ring_slot_stride, uint32_t window, float qk_scale)
{
	return D41Skl2Launch(D41SKL2_d41_window_fold_cluster_256, grid, block, 0, stream, records, heads, query, wave_kv, ring, positions, row_lane,
		row_ordinal, sequence_row_begin, sequence_row_indices, recurrent_slot, ring_slot_stride, window, qk_scale);
}

static inline SparkGpuError D41WindowRingStoreLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *wave_kv, uint16_t *ring,
	const uint32_t *positions, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *sequence_row_begin,
	const uint32_t *recurrent_slot, uint64_t ring_slot_stride, uint32_t ring_rows, uint32_t window, uint32_t degree, uint32_t rank,
	uint32_t rows, uint32_t commit, const uint32_t *lane_count, const uint32_t *path_rows = 0)
{
	return D41Skl2Launch(D41SKL2_d41_window_ring_store_256, grid, block, 0, stream, wave_kv, ring, positions, row_lane, row_ordinal,
		sequence_row_begin, recurrent_slot, ring_slot_stride, ring_rows, window, degree, rank, rows, commit, lane_count, path_rows);
}

static inline SparkGpuError D41MergeSinkLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *partials, uint64_t source_stride,
	uint32_t sources, uint32_t heads, const float *sink, uint16_t *output)
{ return D41Skl2Launch(D41SKL2_d41_merge_sink_256, grid, block, 0, stream, partials, source_stride, sources, heads, sink, output); }

template<uint32_t THREADS = 256u>
static inline SparkGpuError D41SpreadOutputLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *partials, uint64_t source_stride,
	uint32_t heads, const float *sink, const uint32_t *positions, const float *inverse_frequency, uint16_t *output, uint32_t qdq)
{
	static_assert(THREADS == 256u, "spread output skl2 uses 256 threads");
	return D41Skl2Launch(D41SKL2_d41_spread_output_256, grid, block, 0, stream, partials, source_stride, heads, sink, positions, inverse_frequency,
		output, qdq);
}

template<uint32_t THREADS = 256u>
static inline SparkGpuError D41SpreadOutputRingLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *partials, uint64_t source_stride,
	uint32_t heads, const float *sink, const uint32_t *positions, const float *inverse_frequency, uint16_t *output, uint32_t qdq,
	const uint16_t *wave_kv, uint16_t *ring, const uint32_t *row_lane, const uint32_t *row_ordinal, const uint32_t *sequence_row_begin,
	const uint32_t *recurrent_slot, uint64_t ring_slot_stride, uint32_t ring_rows, uint32_t window, uint32_t rows, uint32_t commit)
{
	static_assert(THREADS == 256u, "spread output ring skl2 uses 256 threads");
	return D41Skl2Launch(D41SKL2_d41_spread_output_ring_256, grid, block, 0, stream, partials, source_stride, heads, sink, positions,
		inverse_frequency, output, qdq, wave_kv, ring, row_lane, row_ordinal, sequence_row_begin, recurrent_slot, ring_slot_stride, ring_rows,
		window, rows, commit);
}

template<uint32_t HEADS, uint32_t BLOCK_HEADS = 2u>
static inline SparkGpuError D41WindowFoldSpreadLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *records, uint32_t has_carried,
	const uint16_t *query, const uint16_t *wave_kv, uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane,
	const uint32_t *row_ordinal, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot,
	uint64_t ring_slot_stride, uint32_t ring_rows, uint32_t window, float qk_scale, const float *sink, const float2 *rope_sc,
	uint16_t *output, uint32_t qdq, uint32_t rows, uint32_t commit)
{
	static_assert(HEADS % BLOCK_HEADS == 0u && BLOCK_HEADS == 2u, "window fold spread skl2 processes two heads per block");
	return D41Skl2Launch(D41SKL2_d41_window_fold_spread_256, grid, block, 0, stream, records, has_carried, HEADS, query, wave_kv, ring, positions,
		row_lane, row_ordinal, sequence_row_begin, sequence_row_indices, recurrent_slot, ring_slot_stride, ring_rows, window, qk_scale,
		sink, rope_sc, output, qdq, rows, commit);
}

template<uint32_t HEADS>
static inline SparkGpuError D41WindowFoldSpreadClusterLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *records, uint32_t has_carried,
	const uint16_t *query, const uint16_t *wave_kv, uint16_t *ring, const uint32_t *positions, const uint32_t *row_lane,
	const uint32_t *row_ordinal, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_indices, const uint32_t *recurrent_slot,
	uint64_t ring_slot_stride, uint32_t ring_rows, uint32_t window, float qk_scale, const float *sink, const float2 *rope_sc,
	uint16_t *output, uint32_t qdq, uint32_t rows, uint32_t commit)
{
	static_assert(HEADS == 4u, "window fold spread cluster skl2 targets 4 heads");
	return D41Skl2Launch(D41SKL2_d41_window_fold_spread_cluster_256, grid, block, 0, stream, records, has_carried, query, wave_kv, ring, positions,
		row_lane, row_ordinal, sequence_row_begin, sequence_row_indices, recurrent_slot, ring_slot_stride, ring_rows, window, qk_scale,
		sink, rope_sc, output, qdq, rows, commit);
}

static inline SparkGpuError D41SwigluRowsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate, const uint16_t *up, uint16_t *output, uint32_t width, float limit)
{ return D41Skl2Launch(D41SKL2_d41_swiglu_rows_256, grid, block, 0, stream, gate, up, output, width, limit); }

static inline SparkGpuError D41SwigluQdqRowsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate, const uint16_t *up, uint16_t *output, uint32_t width, float limit)
{ return D41Skl2Launch(D41SKL2_d41_swiglu_qdq_rows_256, grid, block, 0, stream, gate, up, output, width, limit); }

static inline SparkGpuError D41SwigluMxLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate, const uint16_t *up, uint8_t *codes, uint8_t *scales, uint32_t width, float limit)
{ return D41Skl2Launch(D41SKL2_d41_swiglu_mx_256, grid, block, 0, stream, gate, up, codes, scales, width, limit); }

static inline SparkGpuError D41RankMajorMxLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gathered, uint8_t *codes, uint8_t *scales, uint32_t rows, uint32_t width, uint32_t ranks, uint32_t first_rank)
{ return D41Skl2Launch(D41SKL2_d41_rank_major_mx_256, grid, block, 0, stream, gathered, codes, scales, rows, width, ranks, first_rank); }

static inline SparkGpuError D41RankMajorQdqLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gathered, uint16_t *target, uint32_t rows, uint32_t width, uint32_t ranks, uint32_t first_rank)
{ return D41Skl2Launch(D41SKL2_d41_rank_major_qdq_256, grid, block, 0, stream, gathered, target, rows, width, ranks, first_rank); }

template<uint32_t STREAMS, uint32_t MODE>
static inline SparkGpuError D41HcPostFusedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const void *gathered, const float *post, const float *comb, uint16_t *streams, uint32_t rows, uint32_t width, uint32_t degree, uint32_t slice_width)
{
	static_assert(STREAMS == 4u && MODE >= 1u && MODE <= 3u, "hc post fused skl2 supports 4 streams and modes 1..3");
	const uint32_t id = MODE == 1u ? (uint32_t)D41SKL2_d41_hc_post_fused_m1_256 : MODE == 2u ? (uint32_t)D41SKL2_d41_hc_post_fused_m2_256 : (uint32_t)D41SKL2_d41_hc_post_fused_m3_256;
	return D41Skl2Launch(id, grid, block, 0, stream, gathered, post, comb, streams, rows, width, degree, slice_width);
}

static inline SparkGpuError D41ColumnsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *source, uint32_t source_stride,
	uint16_t *target, uint32_t target_stride, uint32_t width)
{ return D41Skl2Launch(D41SKL2_d41_columns_256, grid, block, 0, stream, source, source_stride, target, target_stride, width); }

static inline SparkGpuError D41IndexPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *query, const uint16_t *weight, uint16_t *packed, uint32_t query_width, uint32_t weight_width, uint32_t pack_width)
{ return D41Skl2Launch(D41SKL2_d41_index_pack_256, grid, block, 0, stream, query, weight, packed, query_width, weight_width, pack_width); }

static inline SparkGpuError D41IndexUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *packed, uint64_t rank_stride, uint16_t *query, uint16_t *weight, uint32_t query_width, uint32_t weight_width, uint32_t pack_width)
{ return D41Skl2Launch(D41SKL2_d41_index_unpack_256, grid, block, 0, stream, packed, rank_stride, query, weight, query_width, weight_width, pack_width); }

static inline dim3 D41ItemGrid(uint32_t blocks, uint32_t items) { const uint32_t span = items < D41K_GRID_ITEMS ? (items != 0u ? items : 1u) : D41K_GRID_ITEMS; return dim3(blocks, span, (items + span - 1u) / span); }

static inline SparkGpuError D41MoeSendLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate_up, const float *packed_weight, const uint16_t *shared, uint16_t *send, uint32_t routes, uint32_t rows, uint32_t slice, uint32_t hidden_slice, uint32_t degree, uint64_t destination_stride, float limit, uint32_t route_elements, uint32_t codes)
{ return D41Skl2Launch(D41SKL2_d41_moe_send_256, grid, block, 0, stream, gate_up, packed_weight, shared, send, routes, rows, slice, hidden_slice, degree, destination_stride, limit, route_elements, codes); }

static inline SparkGpuError D41ActAssembleMxLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint8_t *codes, uint32_t slice, uint32_t width, uint64_t source_stride, uint32_t routes)
{ return D41Skl2Launch(D41SKL2_d41_act_assemble_mx_256, grid, block, 0, stream, received, codes, slice, width, source_stride, routes); }

static inline SparkGpuError D41ActAssembleQdqLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint16_t *act, uint32_t slice, uint32_t width, uint64_t source_stride, uint32_t routes, uint32_t codes)
{ return D41Skl2Launch(D41SKL2_d41_act_assemble_qdq_256, grid, block, 0, stream, received, act, slice, width, source_stride, routes, codes); }

static inline SparkGpuError D41MoeSendVecLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate_up, const float *packed_weight, const uint16_t *shared, uint16_t *send, uint32_t routes, uint32_t rows, uint32_t slice, uint32_t hidden_slice, uint32_t degree, uint64_t destination_stride, float limit, uint32_t route_elements, uint32_t codes)
{ return D41Skl2Launch(D41SKL2_d41_moe_send_vec_256, grid, block, 0, stream, gate_up, packed_weight, shared, send, routes, rows, slice, hidden_slice, degree, destination_stride, limit, route_elements, codes); }

static inline SparkGpuError D41ActAssembleQdqVecLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint16_t *act, uint32_t slice, uint32_t width, uint64_t source_stride, uint32_t routes, uint32_t codes)
{ return D41Skl2Launch(D41SKL2_d41_act_assemble_qdq_vec_256, grid, block, 0, stream, received, act, slice, width, source_stride, routes, codes); }

static inline SparkGpuError D41ActAssembleCodesLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint8_t *codes, uint32_t slice, uint32_t width, uint64_t source_stride, uint32_t routes)
{ return D41Skl2Launch(D41SKL2_d41_act_assemble_codes_256, grid, block, 0, stream, received, codes, slice, width, source_stride, routes); }

static inline SparkGpuError D41SharedSendLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate, const uint16_t *up, uint16_t *send, uint32_t rows, uint32_t width, uint32_t degree, uint64_t destination_stride, float limit)
{ return D41Skl2Launch(D41SKL2_d41_shared_send_256, grid, block, 0, stream, gate, up, send, rows, width, degree, destination_stride, limit); }

static inline SparkGpuError D41SharedDequantAllLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *received, uint16_t *act, uint32_t rows, uint64_t stride, uint32_t degree, uint32_t total_granules, uint32_t granule)
{ return D41Skl2Launch(D41SKL2_d41_shared_dequant_all_256, grid, block, 0, stream, received, act, rows, stride, degree, total_granules, granule); }

static inline SparkGpuError D41L2PrefetchLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *ptr0, uint64_t bytes0, const uint8_t *ptr1, uint64_t bytes1)
{ return D41Skl2Launch(D41SKL2_d41_l2_prefetch_64, grid, block, 0, stream, ptr0, bytes0, ptr1, bytes1); }

static inline SparkGpuError D41WaveRowIndicesLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint32_t *indices, uint32_t count)
{ return D41Skl2Launch(D41SKL2_d41_wave_row_indices_256, grid, block, 0, stream, indices, count); }

static inline SparkGpuError D41RmsNormQdqLaunch(dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, const uint16_t *input,
	const uint16_t *streams, const float *pre, const uint16_t *weight, uint16_t *output, uint16_t *quantized, uint32_t dimension,
	float epsilon, uint8_t *mx_codes = 0, uint8_t *mx_scales = 0)
{
	return D41Skl2Launch(D41SKL2_d41_rms_norm_qdq_256, grid, block, shared, stream, input, streams, pre, weight, output, quantized,
		dimension, epsilon, mx_codes, mx_scales);
}

static inline SparkGpuError D41QKvNormRopeQdqLaunch(dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, const uint16_t *q_in,
	const uint16_t *q_w, uint16_t *q_qdq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t q_dim, uint32_t q_parts, const uint16_t *kv_in,
	const uint16_t *kv_w, const uint32_t *positions, const float *inv_freq, uint16_t *kv_out, uint32_t kv_dim, uint32_t rope_offset,
	float epsilon, const float2 *rope_sc = 0)
{
	return D41Skl2Launch(D41SKL2_d41_qkv_norm_rope_qdq_256, grid, block, shared, stream, q_in, q_w, q_qdq, mx_codes, mx_scales, q_dim, q_parts,
		kv_in, kv_w, positions, inv_freq, kv_out, kv_dim, rope_offset, epsilon, rope_sc);
}

static inline SparkGpuError D41SharedDequantLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *bytes, uint16_t *act, uint32_t rows, uint32_t width)
{ return D41Skl2Launch(D41SKL2_d41_shared_dequant_256, grid, block, 0, stream, bytes, act, rows, width); }

static inline SparkGpuError D41FfnPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *route_expert, const float *route_weight, uint8_t *block_out, uint32_t own, uint32_t routed, uint32_t hidden, uint32_t top_k)
{ return D41Skl2Launch(D41SKL2_d41_ffn_pack_256, grid, block, 0, stream, route_expert, route_weight, block_out, own, routed, hidden, top_k); }

static inline SparkGpuError D41FfnUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *received, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t *route_expert, float *route_weight, uint32_t own, uint32_t hidden, uint32_t top_k, uint64_t block_bytes)
{ return D41Skl2Launch(D41SKL2_d41_ffn_unpack_256, grid, block, 0, stream, received, xq, mx_codes, mx_scales, route_expert, route_weight, own, hidden, top_k, block_bytes); }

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

template <uint32_t RANKS, uint32_t EXPERTS>
static inline SparkGpuError D41ExchangeCountsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *route_expert, uint32_t rows,
	uint32_t first, uint32_t top_k, const uint8_t *owner, uint32_t backups, D41ExchangeCounts<RANKS, EXPERTS> *counts)
{
	static_assert((RANKS == 4u || RANKS == 16u) && EXPERTS == 384u, "exchange counts skl2 supports 4 or 16 ranks and 384 experts");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_exchange_counts_r4_e384 : D41SKL2_d41_exchange_counts_r16_e384, grid, block, 0, stream,
		route_expert, rows, first, top_k, owner, backups, (uint8_t *)counts);
}

template <uint32_t RANKS, uint32_t EXPERTS>
static inline SparkGpuError D41ExchangeTotalsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *gathered, uint64_t stride, uint32_t backups, D41ExchangeTotals<RANKS, EXPERTS> *totals)
{
	static_assert((RANKS == 4u || RANKS == 16u) && EXPERTS == 384u, "exchange totals skl2 supports 4 or 16 ranks and 384 experts");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_exchange_totals_r4_e384 : D41SKL2_d41_exchange_totals_r16_e384, grid, block, 0, stream, gathered, stride, backups, totals);
}

template <uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t COPIES>
static inline uint32_t D41BackupPlanFor(const uint32_t *base_pair, const uint32_t *routes, const uint16_t *sole, const uint8_t *owner,
	const uint8_t *backup, const uint16_t *expert_at, uint32_t limit, uint16_t *quota, uint32_t *pair)
{
	uint64_t load[RANKS] = {0};
	uint32_t avail[EXPERTS], left[RANKS * EXPERTS], moved[COPIES][EXPERTS], any = 0u;
	uint8_t paid[COPIES][EXPERTS];
	memcpy(pair, base_pair, (size_t)RANKS * RANKS * sizeof(uint32_t));
	memset(quota, 0, (size_t)COPIES * RANKS * EXPERTS * sizeof(uint16_t));
	memset(moved, 0, sizeof(moved));
	memset(paid, 0, sizeof(paid));
	for ( uint32_t expert = 0u; expert < EXPERTS; ++expert )
	{
		uint32_t total = 0u, usable = 0u;
		for ( uint32_t target = 0u; target < RANKS; ++target )
		{
			total += sole[target * EXPERTS + expert];
			left[target * EXPERTS + expert] = sole[target * EXPERTS + expert];
		}
		for ( uint32_t copy = 0u; copy < COPIES; ++copy )
			usable |= backup[copy * EXPERTS + expert] < RANKS && backup[copy * EXPERTS + expert] != owner[expert] ? 1u : 0u;
		avail[expert] = usable != 0u ? total : 0u;
		if ( routes[expert] != 0u )
			load[owner[expert]] += D41K_BACKUP_EXPERT_ROUTES + routes[expert];
	}
	for ( uint32_t round = 0u; round < D41K_BACKUP_ROUNDS * COPIES; ++round )
	{
		uint32_t busiest = 0u, best = EXPERTS, best_copy = 0u;
		for ( uint32_t rank = 1u; rank < RANKS; ++rank )
			busiest = load[rank] > load[busiest] ? rank : busiest;
		for ( uint32_t place = 0u; place < LOCAL; ++place )
		{
			const uint32_t expert = expert_at[busiest * LOCAL + place];
			for ( uint32_t copy = 0u; copy < COPIES && expert < EXPERTS && avail[expert] != 0u; ++copy )
			{
				const uint32_t target = backup[copy * EXPERTS + expert];
				if ( target >= RANKS || target == owner[expert] )
					continue;
				if ( best == EXPERTS || load[target] < load[backup[best_copy * EXPERTS + best]] ||
					(load[target] == load[backup[best_copy * EXPERTS + best]] && avail[expert] > avail[best]) )
				{
					best = expert;
					best_copy = copy;
				}
			}
		}
		if ( best == EXPERTS )
			break;
		const uint32_t target = backup[best_copy * EXPERTS + best];
		const uint64_t extra = paid[best_copy][best] != 0u ? 0u : D41K_BACKUP_EXPERT_ROUTES, other = load[target] + extra;
		const uint64_t half = load[busiest] > other ? (load[busiest] - other) / 2u : 0u;
		const uint32_t take = half < avail[best] ? (uint32_t)half : avail[best];
		if ( take == 0u )
			break;
		load[busiest] -= take;
		load[target] += take + extra;
		paid[best_copy][best] = 1u;
		avail[best] -= take;
		moved[best_copy][best] += take;
		any = 1u;
	}
	for ( uint32_t copy = 0u; copy < COPIES && any != 0u; ++copy )
		for ( uint32_t expert = 0u; expert < EXPERTS; ++expert )
		{
			uint32_t given = 0u, remaining = 0u;
			uint16_t *share = quota + (uint64_t)copy * RANKS * EXPERTS;
			if ( moved[copy][expert] == 0u )
				continue;
			for ( uint32_t target = 0u; target < RANKS; ++target )
				remaining += left[target * EXPERTS + expert];
			for ( uint32_t target = 0u; target < RANKS; ++target )
			{
				const uint32_t part = (uint32_t)((uint64_t)moved[copy][expert] * left[target * EXPERTS + expert] / remaining);
				share[target * EXPERTS + expert] = (uint16_t)part;
				given += part;
			}
			for ( uint32_t target = 0u; given < moved[copy][expert]; target = (target + 1u) % RANKS )
				if ( share[target * EXPERTS + expert] < left[target * EXPERTS + expert] )
				{
					share[target * EXPERTS + expert]++;
					given++;
				}
			for ( uint32_t target = 0u; target < RANKS; ++target )
			{
				left[target * EXPERTS + expert] -= share[target * EXPERTS + expert];
				pair[target * RANKS + owner[expert]] -= share[target * EXPERTS + expert];
				pair[target * RANKS + backup[copy * EXPERTS + expert]] += share[target * EXPERTS + expert];
			}
		}
	uint64_t ceiling = 0u;
	for ( uint32_t rank = 0u; rank < RANKS; ++rank )
		ceiling = load[rank] > ceiling ? load[rank] : ceiling;
	ceiling += D41K_BACKUP_PAIR_SLACK;
	for ( ;; )
	{
		uint32_t top = 0u, from = 0u, to = 0u, best = EXPERTS, best_copy = 0u;
		for ( uint32_t index = 0u; index < RANKS * RANKS; ++index )
			if ( pair[index] > top )
			{
				top = pair[index];
				from = index / RANKS;
				to = index % RANKS;
			}
		for ( uint32_t place = 0u; place < LOCAL; ++place )
		{
			const uint32_t expert = expert_at[to * LOCAL + place];
			if ( expert >= EXPERTS || left[from * EXPERTS + expert] == 0u )
				continue;
			for ( uint32_t copy = 0u; copy < COPIES; ++copy )
			{
				const uint32_t target = backup[copy * EXPERTS + expert];
				if ( target >= RANKS || target == owner[expert] || pair[from * RANKS + target] + 1u >= top ||
					load[target] + 1u + (paid[copy][expert] != 0u ? 0u : D41K_BACKUP_EXPERT_ROUTES) > ceiling )
					continue;
				if ( best == EXPERTS || pair[from * RANKS + target] < pair[from * RANKS + backup[best_copy * EXPERTS + best]] )
				{
					best = expert;
					best_copy = copy;
				}
			}
		}
		if ( best == EXPERTS )
			break;
		const uint32_t target = backup[best_copy * EXPERTS + best];
		quota[((uint64_t)best_copy * RANKS + from) * EXPERTS + best]++;
		left[from * EXPERTS + best]--;
		pair[from * RANKS + to]--;
		pair[from * RANKS + target]++;
		load[to] -= 1u;
		load[target] += 1u + (paid[best_copy][best] != 0u ? 0u : D41K_BACKUP_EXPERT_ROUTES);
		paid[best_copy][best] = 1u;
		any = 1u;
	}
	for ( uint32_t index = 0u; index < RANKS * RANKS && any != 0u; ++index )
		if ( pair[index] > limit )
		{
			memcpy(pair, base_pair, (size_t)RANKS * RANKS * sizeof(uint32_t));
			memset(quota, 0, (size_t)COPIES * RANKS * EXPERTS * sizeof(uint16_t));
			return 0u;
		}
	return any;
}

template <uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t COPIES>
static inline uint32_t D41BackupPlan(const D41ExchangeTotals<RANKS, EXPERTS> *totals, const uint8_t *owner, const uint8_t *backup,
	const uint16_t *expert_at, uint32_t limit, uint16_t *quota, uint32_t *pair)
{
	return D41BackupPlanFor<RANKS, EXPERTS, LOCAL, COPIES>(totals->pair, totals->routes, totals->sole, owner, backup, expert_at, limit, quota, pair);
}

template <uint32_t RANKS, uint32_t EXPERTS, uint32_t TOPK, uint32_t COPIES>
static inline SparkGpuError D41ExchangeSlotsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *route_expert, uint32_t rows,
	const uint8_t *owner, const uint8_t *backup, const uint16_t *quota, uint32_t capacity, uint32_t *slot, uint32_t *count)
{
	static_assert((RANKS == 4u || RANKS == 16u) && EXPERTS == 384u && TOPK == 6u && (COPIES == 1u || COPIES == 2u), "exchange slots skl2 supports r4/r16 e384 k6 c1/c2");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_exchange_slots_r4_e384 : D41SKL2_d41_exchange_slots_r16_e384, grid, block, 0, stream,
		route_expert, rows, owner, backup, quota, capacity, slot, count, COPIES);
}

static inline SparkGpuError D41RouteLocalLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint32_t *route_expert, float *route_weight,
	uint32_t *route_global, uint32_t routes, const uint8_t *group, uint32_t local_experts, uint32_t groups, uint32_t experts)
{ return D41Skl2Launch(D41SKL2_d41_route_local_256, grid, block, 0, stream, route_expert, route_weight, route_global, routes, group, local_experts, groups, experts); }

template<uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t THREADS, uint32_t HELD_PLUS_ONE>
static inline SparkGpuError D41BalanceRouteLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint32_t *route_expert, float *route_weight,
	uint32_t *route_global, uint32_t rows, uint32_t top_k, uint32_t rank, uint32_t copies, uint32_t row_invariant, const uint8_t *owner,
	const uint8_t *backup, const uint8_t *group, uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token,
	uint32_t tile_m, uint32_t neuron_tiles_up, uint32_t *tile_prefix_up, uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight)
{
	static_assert(EXPERTS == 384u && THREADS == 256u && RANKS <= 16u && HELD_PLUS_ONE <= 256u, "balance route skl2 supports e384 t256");
	return D41Skl2Launch(D41SKL2_d41_balance_route_256, grid, block, 0, stream, route_expert, route_weight, route_global, rows, top_k, rank, copies,
		row_invariant, owner, backup, group, group_row_offset, route_packed_row, route_source_token, tile_m, neuron_tiles_up, tile_prefix_up,
		neuron_tiles_down, tile_prefix_down, packed_weight, RANKS, LOCAL, HELD_PLUS_ONE);
}

template<uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t THREADS, uint32_t HELD_PLUS_ONE, uint32_t TOP_K, uint32_t MAX_COPIES = 2u, bool DO_TOPK = true>
static inline SparkGpuError D41TopkBalanceRouteLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *router_logits,
	const float *router_bias, float route_scale, uint32_t *fault, uint32_t *route_expert, float *route_weight, uint32_t *route_global, uint32_t rows,
	uint32_t rank, uint32_t copies, uint32_t row_invariant, const uint8_t *owner, const uint8_t *backup, const uint8_t *group,
	uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token, uint32_t tile_m, uint32_t neuron_tiles_up,
	uint32_t *tile_prefix_up, uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight)
{
	static_assert(EXPERTS == 384u && TOP_K == 6u && THREADS == 256u && RANKS <= 16u && MAX_COPIES <= 2u && HELD_PLUS_ONE <= 256u, "topk balance skl2");
	return D41Skl2Launch(D41SKL2_d41_topk_balance_route_256, grid, block, 0, stream, router_logits, router_bias, route_scale, fault, route_expert,
		route_weight, route_global, rows, rank, copies, row_invariant, owner, backup, group, group_row_offset, route_packed_row, route_source_token,
		tile_m, neuron_tiles_up, tile_prefix_up, neuron_tiles_down, tile_prefix_down, packed_weight, RANKS, LOCAL, HELD_PLUS_ONE, DO_TOPK ? 1u : 0u);
}

template<uint32_t MAX_R, uint32_t UNROLL, uint32_t SPLITS, uint32_t HIDDEN>
static inline SparkGpuError D41HcMixNormLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *fn,
	const float *scale, const float *base, float *partials, float *pre, float *post, float *comb, uint32_t *counters, const float *collapse_pre,
	const uint16_t *norm, uint16_t *x, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t rows, float rms_eps, uint32_t hc_iters,
	float hc_eps)
{
	static_assert((MAX_R == 1u || MAX_R == 8u) && SPLITS == 2u && HIDDEN == 5120u, "hc mix norm s2 skl2 supports max_r 1/8");
	const uint32_t id = MAX_R == 1u ? (uint32_t)D41SKL2_d41_hc_mix_norm_r1_128 : (uint32_t)D41SKL2_d41_hc_mix_norm_r8_128;
	return D41Skl2Launch(id, grid, block, 0, stream, streams, fn, scale, base, partials, pre, post, comb, counters, collapse_pre, norm, x, xq,
		mx_codes, mx_scales, rows, rms_eps, hc_iters, hc_eps);
}

template<uint32_t MAX_R, uint32_t HIDDEN>
static inline SparkGpuError D41HcMixNormStagedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *fn,
	const float *scale, const float *base, float *partials, float *pre, float *post, float *comb, uint32_t *counters, const float *collapse_pre,
	const uint16_t *norm, uint16_t *x, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t rows, float rms_eps, uint32_t hc_iters,
	float hc_eps)
{
	static_assert((MAX_R == 4u || MAX_R == 8u || MAX_R == 16u) && HIDDEN == 5120u, "hc mix norm staged skl2 supports max_r 4/8/16");
	const uint32_t id = MAX_R == 4u ? (uint32_t)D41SKL2_d41_hc_mix_norm_staged_r4_256 :
		MAX_R == 8u ? (uint32_t)D41SKL2_d41_hc_mix_norm_staged_r8_256 : (uint32_t)D41SKL2_d41_hc_mix_norm_staged_r16_256;
	return D41Skl2Launch(id, grid, block, 0, stream, streams, fn, scale, base, partials, pre, post, comb, counters, collapse_pre, norm, x, xq,
		mx_codes, mx_scales, rows, rms_eps, hc_iters, hc_eps);
}

template<uint32_t MAX_R, uint32_t HIDDEN>
static inline SparkGpuError D41HcMixNormKSplitLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *fn,
	const float *scale, const float *base, float *partials, float *pre, float *post, float *comb, uint32_t *counters, const float *collapse_pre,
	const uint16_t *norm, uint16_t *x, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t rows, float rms_eps, uint32_t hc_iters,
	float hc_eps, uint32_t k_splits)
{
	static_assert((MAX_R == 1u || MAX_R == 4u || MAX_R == 8u || MAX_R == 16u) && HIDDEN == 5120u, "hc mix norm ksplit skl2 supports max_r 1/4/8/16");
	const uint32_t id = MAX_R == 1u ? (uint32_t)D41SKL2_d41_hc_mix_norm_ksplit_r1_256 :
		MAX_R == 4u ? (uint32_t)D41SKL2_d41_hc_mix_norm_ksplit_r4_256 :
		MAX_R == 8u ? (uint32_t)D41SKL2_d41_hc_mix_norm_ksplit_r8_256 : (uint32_t)D41SKL2_d41_hc_mix_norm_ksplit_r16_256;
	return D41Skl2Launch(id, grid, block, 0, stream, streams, fn, scale, base, partials, pre, post, comb, counters, collapse_pre, norm, x, xq,
		mx_codes, mx_scales, rows, rms_eps, hc_iters, hc_eps, k_splits);
}

template<uint32_t MAX_R, uint32_t HIDDEN>
static inline SparkGpuError D41HcMixNormK32Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *fn,
	const float *scale, const float *base, float *partials, float *pre, float *post, float *comb, uint32_t *counters, const float *collapse_pre,
	const uint16_t *norm, uint16_t *x, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t rows, float rms_eps, uint32_t hc_iters,
	float hc_eps)
{ return D41HcMixNormKSplitLaunch<MAX_R, HIDDEN>(grid, block, stream, streams, fn, scale, base, partials, pre, post, comb, counters, collapse_pre, norm, x, xq, mx_codes, mx_scales, rows, rms_eps, hc_iters, hc_eps, 32u); }

template<uint32_t MAX_R, uint32_t HIDDEN>
static inline SparkGpuError D41HcMixNormK40Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *fn,
	const float *scale, const float *base, float *partials, float *pre, float *post, float *comb, uint32_t *counters, const float *collapse_pre,
	const uint16_t *norm, uint16_t *x, uint16_t *xq, uint8_t *mx_codes, uint8_t *mx_scales, uint32_t rows, float rms_eps, uint32_t hc_iters,
	float hc_eps)
{ return D41HcMixNormKSplitLaunch<MAX_R, HIDDEN>(grid, block, stream, streams, fn, scale, base, partials, pre, post, comb, counters, collapse_pre, norm, x, xq, mx_codes, mx_scales, rows, rms_eps, hc_iters, hc_eps, 40u); }

template<uint32_t QLORA>
static inline SparkGpuError D41UnpackQCodesLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *received, uint8_t *codes, uint8_t *scales, uint32_t own, uint64_t segment)
{ return D41Skl2Launch(D41SKL2_d41_unpack_q_codes_128, grid, block, 0, stream, received, codes, scales, own, segment, QLORA); }

template<uint32_t TILE_M, uint32_t TILE_N, uint32_t WARPS_M, uint32_t WARPS_N, uint32_t STAGES, bool OUT_F32>
static inline SparkGpuError D41MxGemmSmallLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *act, const uint8_t *act_scale,
	const uint8_t *w0, const uint8_t *ws0, void *out0, uint32_t dim0, const uint8_t *w1, const uint8_t *ws1, void *out1, uint32_t dim1,
	uint32_t rows, uint32_t input_dim, uint32_t out_stride0 = 0u, uint32_t out_col0 = 0u, const uint32_t *skip_seq = 0,
	const uint32_t *skip_len = 0, const uint32_t *skip_bound = 0, uint32_t skip_max_context = 0u)
{
	static_assert((TILE_M == 32u && TILE_N == 64u && WARPS_M == 2u && WARPS_N == 2u && STAGES == 3u) ||
		(TILE_M == 16u && TILE_N == 32u && WARPS_M == 1u && WARPS_N == 2u && STAGES == 4u), "mx gemm small skl2 geometry");
	const uint32_t id = TILE_M == 32u
		? (OUT_F32 ? (uint32_t)D41SKL2_d41_mx_gemm_small_32x64_f32 : (uint32_t)D41SKL2_d41_mx_gemm_small_32x64_bf16)
		: (OUT_F32 ? (uint32_t)D41SKL2_d41_mx_gemm_small_16x32_f32 : (uint32_t)D41SKL2_d41_mx_gemm_small_16x32_bf16);
	return D41Skl2Launch(id, grid, block, 0, stream, act, act_scale, w0, ws0, (uint8_t *)out0, dim0, w1, ws1, (uint8_t *)out1, dim1,
		rows, input_dim, out_stride0, out_col0, skip_seq, skip_len, skip_bound, skip_max_context);
}

static inline SparkGpuError D41ExchangePackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *codes, const uint8_t *scales, const uint32_t *route_expert, const float *route_weight, const uint32_t *slot, const uint8_t *owner, uint32_t ranks, uint32_t capacity, uint32_t hidden, uint32_t top_k, uint32_t experts, uint64_t record_bytes, uint8_t *send)
{ return D41Skl2Launch(D41SKL2_d41_exchange_pack_256, grid, block, 0, stream, codes, scales, route_expert, route_weight, slot, owner, ranks, capacity, hidden, top_k, experts, record_bytes, send); }

template <uint32_t RANKS>
struct D41ReceivedRows
{
	uint32_t first[RANKS + 1u];
};

template <uint32_t RANKS>
static inline SparkGpuError D41ExchangeUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *received_bytes, D41ReceivedRows<RANKS> received, uint32_t capacity, uint32_t hidden, uint32_t top_k, uint64_t record_bytes, uint8_t *codes, uint8_t *scales, uint32_t *route_expert, float *route_weight)
{
	static_assert(RANKS == 4u || RANKS == 16u, "exchange unpack skl2 supports 4 or 16 ranks");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_exchange_unpack_r4 : D41SKL2_d41_exchange_unpack_r16, grid, block, 0, stream, received_bytes, received, capacity, hidden, top_k, record_bytes, codes, scales, route_expert, route_weight);
}

template <uint32_t RANKS>
static inline SparkGpuError D41RecordPlaceLaunch(dim3 grid, dim3 block, SparkGpuStream stream, uint32_t *source_token, uint32_t count, D41ReceivedRows<RANKS> received, uint32_t capacity)
{
	static_assert(RANKS == 4u || RANKS == 16u, "record place skl2 supports 4 or 16 ranks");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_record_place_r4 : D41SKL2_d41_record_place_r16, grid, block, 0, stream, source_token, count, received, capacity);
}

template <uint32_t RANKS>
static inline SparkGpuError D41ExchangeFinalizeLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *packed, const uint32_t *route_packed_row, const uint32_t *route_expert, D41ReceivedRows<RANKS> received, uint32_t capacity, uint32_t top_k, uint32_t local_experts, uint32_t width, uint32_t skip_single, uint16_t *output)
{
	static_assert(RANKS == 4u || RANKS == 16u, "exchange finalize skl2 supports 4 or 16 ranks");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_exchange_finalize_r4 : D41SKL2_d41_exchange_finalize_r16, grid, block, 0, stream, packed, route_packed_row, route_expert, received, capacity, top_k, local_experts, width, skip_single, output);
}

template <uint32_t RANKS>
static inline SparkGpuError D41FinalizeMapLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *route_expert, const uint32_t *route_packed_row, D41ReceivedRows<RANKS> received, uint32_t capacity, uint32_t top_k, uint32_t local_experts, uint32_t rows, uint32_t mapped, uint32_t *output_row)
{
	static_assert(RANKS == 4u || RANKS == 16u, "finalize map skl2 supports 4 or 16 ranks");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_finalize_map_r4 : D41SKL2_d41_finalize_map_r16, grid, block, 0, stream, route_expert, route_packed_row, received, capacity, top_k, local_experts, rows, mapped, output_row);
}

static __host__ __device__ __forceinline__ uint32_t D41ShuffleLive(uint32_t source, uint32_t rows, uint32_t own)
{
	const uint32_t first = source * own;
	return first < rows ? (rows - first < own ? rows - first : own) : 0u;
}

static __host__ __device__ __forceinline__ uint32_t D41ShuffleCount(uint32_t source, uint32_t target, uint32_t rows, uint32_t own, uint32_t ranks)
{
	const uint32_t live = D41ShuffleLive(source, rows, own), offset = (target + ranks - (source * own) % ranks) % ranks;
	return live > offset ? (live - offset - 1u) / ranks + 1u : 0u;
}

static inline SparkGpuError D41ShufflePackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *codes, const uint8_t *scales, const uint32_t *route_expert, const float *route_weight, uint32_t first, uint32_t ranks, uint32_t capacity, uint32_t hidden, uint32_t top_k, uint64_t record_bytes, uint8_t *send)
{ return D41Skl2Launch(D41SKL2_d41_shuffle_pack_256, grid, block, 0, stream, codes, scales, route_expert, route_weight, first, ranks, capacity, hidden, top_k, record_bytes, send); }

template <uint32_t RANKS>
static inline SparkGpuError D41ShuffleUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *received_bytes, D41ReceivedRows<RANKS> received, uint32_t capacity, uint32_t hidden, uint32_t top_k, uint64_t record_bytes, uint8_t *codes, uint8_t *scales, uint32_t *route_expert, float *route_weight)
{
	static_assert(RANKS == 4u || RANKS == 16u, "shuffle unpack skl2 supports 4 or 16 ranks");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_shuffle_unpack_r4 : D41SKL2_d41_shuffle_unpack_r16, grid, block, 0, stream, received_bytes, received, capacity, hidden, top_k, record_bytes, codes, scales, route_expert, route_weight);
}

template <uint32_t RANKS>
static inline SparkGpuError D41ShuffleSumLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *landing, const uint32_t *slot, D41ReceivedRows<RANKS> received, uint32_t shuffle, uint32_t hidden, uint16_t *output)
{
	static_assert(RANKS == 4u || RANKS == 16u, "shuffle sum skl2 supports 4 or 16 ranks");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_shuffle_sum_r4 : D41SKL2_d41_shuffle_sum_r16, grid, block, 0, stream, landing, slot, received, shuffle, hidden, output);
}

static inline SparkGpuError D41ShuffleFinishLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *back, const uint16_t *shared, uint32_t live, uint32_t first, uint32_t ranks, uint32_t shuffle, uint32_t hidden, uint16_t *output)
{ return D41Skl2Launch(D41SKL2_d41_shuffle_finish_256, grid, block, 0, stream, back, shared, live, first, ranks, shuffle, hidden, output); }

template <uint32_t RANKS>
static inline SparkGpuError D41DirectFinishLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *landing, const uint32_t *slot, const uint16_t *shared, uint32_t live, uint32_t hidden, uint16_t *output)
{
	static_assert(RANKS == 4u || RANKS == 16u, "direct finish skl2 supports 4 or 16 ranks");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_direct_finish_r4 : D41SKL2_d41_direct_finish_r16, grid, block, 0, stream, landing, slot, shared, live, hidden, output);
}

static inline SparkGpuError D41WindowAssembleLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *own_kv, const uint16_t *edges, uint16_t *window_kv, uint32_t own, uint32_t edge, uint32_t first)
{ return D41Skl2Launch(D41SKL2_d41_window_assemble_256, grid, block, 0, stream, own_kv, edges, window_kv, own, edge, first); }

static_assert(D41K_HC * sizeof(float) == sizeof(uint4), "a row's four stream weights travel as one 16-byte vector after its streams");

static __host__ __device__ inline uint32_t D41TailSpan(uint32_t source, uint32_t target, uint32_t rows, uint32_t source_first, uint32_t own,
	uint32_t first, uint32_t tail_own, uint32_t *low)
{
	const uint32_t tail_rows = rows - first, source_rows = rows - source_first;
	const uint32_t source_begin = source_first + (source * own < source_rows ? source * own : source_rows);
	const uint32_t source_end = source_first + ((source + 1u) * own < source_rows ? (source + 1u) * own : source_rows);
	const uint32_t target_begin = first + (target * tail_own < tail_rows ? target * tail_own : tail_rows);
	const uint32_t target_end = first + ((target + 1u) * tail_own < tail_rows ? (target + 1u) * tail_own : tail_rows);
	const uint32_t begin = source_begin > target_begin ? source_begin : target_begin;
	const uint32_t end = source_end < target_end ? source_end : target_end;
	*low = begin;
	return end > begin ? end - begin : 0u;
}

static inline SparkGpuError D41TailPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *streams, const float *pre, uint32_t rank, uint32_t rows, uint32_t source_first, uint32_t own, uint32_t first, uint32_t tail_own, uint32_t capacity, uint32_t width, uint4 *send, uint4 *send_pre)
{ return D41Skl2Launch(D41SKL2_d41_tail_pack_256, grid, block, 0, stream, streams, pre, rank, rows, source_first, own, first, tail_own, capacity, width, send, send_pre); }

static inline SparkGpuError D41TailUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint4 *received, const uint4 *received_pre, uint32_t rank, uint32_t rows, uint32_t source_first, uint32_t own, uint32_t first, uint32_t tail_own, uint32_t capacity, uint32_t width, uint16_t *streams, float *pre)
{ return D41Skl2Launch(D41SKL2_d41_tail_unpack_256, grid, block, 0, stream, received, received_pre, rank, rows, source_first, own, first, tail_own, capacity, width, streams, pre); }

static inline SparkGpuError D41TailRowsPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint4 *rows_data, uint32_t row_vectors, uint32_t record_vectors, uint32_t rank, uint32_t rows, uint32_t source_first, uint32_t own, uint32_t first, uint32_t tail_own, uint32_t capacity, uint4 *send)
{ return D41Skl2Launch(D41SKL2_d41_tail_rows_pack_256, grid, block, 0, stream, rows_data, row_vectors, record_vectors, rank, rows, source_first, own, first, tail_own, capacity, send); }

static inline SparkGpuError D41TailRowsUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint4 *received, uint32_t row_vectors, uint32_t record_vectors, uint32_t rank, uint32_t rows, uint32_t source_first, uint32_t own, uint32_t first, uint32_t tail_own, uint32_t capacity, uint4 *rows_data)
{ return D41Skl2Launch(D41SKL2_d41_tail_rows_unpack_256, grid, block, 0, stream, received, row_vectors, record_vectors, rank, rows, source_first, own, first, tail_own, capacity, rows_data); }

template<uint32_t RANKS>
static inline SparkGpuError D41EngramSlotsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, uint32_t rows,
	uint32_t own, uint32_t columns, uint64_t part, uint64_t table_rows, uint32_t *slot, uint32_t *counts)
{
	static_assert(RANKS == 4u || RANKS == 16u, "engram slots skl2 supports 4 or 16 ranks");
	return D41Skl2Launch(RANKS == 4u ? D41SKL2_d41_engram_slots_r4 : D41SKL2_d41_engram_slots_r16, grid, block, 0, stream,
		ids, rows, own, columns, part, table_rows, slot, counts);
}

static inline SparkGpuError D41EngramPackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, const uint32_t *slot,
	const uint8_t *payload, const uint8_t *scale, uint32_t own, uint32_t columns, uint64_t first_row, uint64_t local_rows,
	uint32_t capacity, uint8_t *send)
{
	return D41Skl2Launch(D41SKL2_d41_engram_pack_256, grid, block, 0, stream, ids, slot, payload, scale, own, columns, first_row, local_rows, capacity, send);
}

static inline SparkGpuError D41EngramUnpackLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const int64_t *ids, const uint32_t *slot,
	const uint8_t *received, uint32_t rows, uint32_t first, uint32_t columns, uint64_t part, uint64_t table_rows, uint32_t capacity, uint16_t *embed)
{
	return D41Skl2Launch(D41SKL2_d41_engram_unpack_256, grid, block, 0, stream, ids, slot, received, rows, first, columns, part, table_rows, capacity, embed);
}

static inline SparkGpuError D41FinalizeSliceLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *slice_out, const uint16_t *received, const uint32_t *route_expert, const uint32_t *route_packed_row, uint16_t *output, uint32_t top_k, uint32_t local_experts, uint32_t degree, uint32_t hidden_slice, uint64_t source_stride, uint64_t shared_offset, const uint16_t *shared_partial)
{ return D41Skl2Launch(D41SKL2_d41_finalize_slice_256, grid, block, 0, stream, slice_out, received, route_expert, route_packed_row, output, top_k, local_experts, degree, hidden_slice, source_stride, shared_offset, shared_partial); }

static inline SparkGpuError D41SliceGatherLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gathered, uint16_t *output, uint32_t rows, uint32_t hidden_slice, uint32_t degree)
{ return D41Skl2Launch(D41SKL2_d41_slice_gather_256, grid, block, 0, stream, gathered, output, rows, hidden_slice, degree); }

static inline SparkGpuError D41ExpertActLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gate_up, const float *packed_weight, const uint32_t *group_row_offset, uint32_t local_experts, uint8_t *codes, uint16_t *act, uint32_t routes, uint32_t width, float limit)
{ return D41Skl2Launch(D41SKL2_d41_expert_act_256, grid, block, 0, stream, gate_up, packed_weight, group_row_offset, local_experts, codes, act, routes, width, limit); }

static void D41SharedPart(uint32_t part, uint32_t parts, uint32_t granules, uint32_t granule, uint32_t *first, uint32_t *width)
{
	const uint32_t base = granules / parts, extra = granules % parts;
	*first = (part * base + (part < extra ? part : extra)) * granule;
	*width = (base + (part < extra ? 1u : 0u)) * granule;
}

static inline SparkGpuError D41MoeFinalizeF32Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *packed, const uint32_t *route_packed_row, const uint32_t *route_expert, const float *shared, float *output, uint32_t top_k, uint32_t local_experts, uint32_t width)
{ return D41Skl2Launch(D41SKL2_d41_moe_finalize_f32_256, grid, block, 0, stream, packed, route_packed_row, route_expert, shared, output, top_k, local_experts, width); }

static inline SparkGpuError D41MoeFinalizeF32ToBf16Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *packed, const uint32_t *route_packed_row, const uint32_t *route_expert, const float *shared, uint16_t *output, uint32_t top_k, uint32_t local_experts, uint32_t width)
{ return D41Skl2Launch(D41SKL2_d41_moe_finalize_f32_bf16_256, grid, block, 0, stream, packed, route_packed_row, route_expert, shared, output, top_k, local_experts, width); }

static inline SparkGpuError D41SumSourcesF32Launch(dim3 grid, dim3 block, SparkGpuStream stream, const float *gathered, uint16_t *output, uint64_t elements, uint32_t degree)
{ return D41Skl2Launch(D41SKL2_d41_sum_sources_f32_256, grid, block, 0, stream, gathered, output, elements, degree); }

static inline SparkGpuError D41SumGatheredLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *gathered, uint16_t *output, uint64_t elements, uint32_t degree)
{ return D41Skl2Launch(D41SKL2_d41_sum_gathered_256, grid, block, 0, stream, gathered, output, elements, degree); }

static inline SparkGpuError D41PackIndexQueriesMxfp4Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *src, uint32_t *codes, uint8_t *scales, uint64_t octets)
{ return D41Skl2Launch(D41SKL2_d41_pack_index_queries_mxfp4_256, grid, block, 0, stream, src, codes, scales, octets); }

template<class Geometry>
static inline SparkGpuError D41PackIndexKeysMxfp4Launch(dim3 grid, dim3 block, SparkGpuStream stream, LmKvShardView view,
	const uint32_t *sequence_of_row, const uint32_t *length, uint32_t stride, uint32_t *out_codes, uint32_t *out_scales)
{
	return D41Skl2Launch(D41SKL2_d41_pack_index_keys_mxfp4_256, grid, block, 0, stream, view, sequence_of_row, length, stride,
		out_codes, out_scales, (uint32_t)Geometry::kPageSlots, (uint32_t)Geometry::kSlotBytes);
}

template<bool ROUND_BF16>
static inline SparkGpuError D41IndexScoreMxfp4Launch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *q_codes,
	const uint32_t *q_scales, const uint16_t *head_weight, const uint32_t *k_codes, const uint32_t *k_scales, SparkKvShard shard,
	const uint32_t *sequence_of_row, const uint32_t *length, const uint32_t *row_bound, const uint8_t *block_mask, uint32_t block_stride,
	uint32_t rows, uint32_t score_stride, float *scores, uint32_t dense_limit = 0u)
{
	const uint32_t id = ROUND_BF16 ? (uint32_t)D41SKL2_d41_index_score_mxfp4_bf16 : (uint32_t)D41SKL2_d41_index_score_mxfp4_f32;
	return D41Skl2Launch(id, grid, block, 0, stream, q_codes, q_scales, head_weight, k_codes, k_scales, shard, sequence_of_row, length,
		row_bound, block_mask, block_stride, rows, score_stride, scores, dense_limit);
}

static inline SparkGpuError D41WholeBlockMaxLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *scores, uint64_t score_stride, const uint32_t *seq, const uint32_t *len, const uint32_t *bound, float *block_scores, uint32_t block_stride, uint32_t grain, uint32_t dense_rows)
{ return D41Skl2Launch(D41SKL2_d41_whole_block_max_256, grid, block, 0, stream, scores, score_stride, seq, len, bound, block_scores, block_stride, grain, dense_rows); }

static inline SparkGpuError D41WholeBlockApplyLaunch(dim3 grid, dim3 block, SparkGpuStream stream, float *scores, uint64_t score_stride, uint32_t grain, const uint8_t *mask, uint32_t block_stride, const uint32_t *seq, const uint32_t *len, const uint32_t *bound, uint32_t dense_rows)
{ return D41Skl2Launch(D41SKL2_d41_whole_block_apply_256, grid, block, 0, stream, scores, score_stride, grain, mask, block_stride, seq, len, bound, dense_rows); }

static inline SparkGpuError D41WholeBlockMaskLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *block_scores, const uint32_t *chosen, uint32_t keep, uint8_t *mask, uint32_t block_stride, const uint32_t *seq = 0, const uint32_t *len = 0, const uint32_t *bound = 0, uint32_t grain = 0u, uint32_t dense_rows = 0u)
{ return D41Skl2Launch(D41SKL2_d41_whole_block_mask_256, grid, block, 0, stream, block_scores, chosen, keep, mask, block_stride, seq, len, bound, grain, dense_rows); }

template<class Geometry, bool ROUND_BF16 = false>
static inline SparkGpuError D41IndexScoreDirectLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *index_query_bf16,
	const uint16_t *head_weight, LmKvShardView index_view, const uint32_t *sequence_of_row, const uint32_t *context_length,
	const uint32_t *row_position, const uint8_t *block_mask, uint32_t block_stride, uint32_t rows, uint32_t score_stride,
	float qk_scale, float *scores, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0, uint32_t dense_limit = 0u)
{
	static_assert(!ROUND_BF16, "index score direct skl2 uses unrounded f32 scoring");
	return D41Skl2Launch(D41SKL2_d41_index_score_direct_256, grid, block, 0, stream, index_query_bf16, head_weight, index_view,
		sequence_of_row, context_length, row_position, block_mask, block_stride, rows, score_stride, qk_scale, scores,
		fork_positions, slot_offsets, dense_limit, (uint32_t)Geometry::kPageSlots, (uint32_t)Geometry::kSlotBytes);
}

static inline SparkGpuError D41TopkExactLaunch(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t *out_indices,
	SparkGpuStream stream, const uint32_t *seq = 0, const uint32_t *len = 0, const uint32_t *bound = 0, uint32_t dense_limit = 0u,
	uint32_t pool_stride = 1u, float *topk_values = 0, uint32_t *topk_positions = 0, uint64_t topk_entries = 0u)
{
	if ( rows == 0u ) return SPARK_GPU_SUCCESS;
	if ( rows <= 16u && n > 4096u && topk_values != 0 && topk_positions != 0 )
	{
		const uint32_t chunk = (uint64_t)rows * ((n + 4095u) / 4096u) * k <= topk_entries ? 4096u :
			(uint64_t)rows * ((n + 8191u) / 8192u) * k <= topk_entries ? 8192u : 0u;
		if ( chunk != 0u )
		{
			const uint32_t chunks = (n + chunk - 1u) / chunk;
			SparkGpuError status = D41Skl2Launch(D41SKL2_d41_topk_exact_chunk_reg_256, dim3(chunks, rows), 256u, 0, stream, scores, topk_values, topk_positions, n, k, chunk, chunks, (uint32_t *)0,
				seq, len, bound, dense_limit, pool_stride);
			if ( status != SPARK_GPU_SUCCESS ) return status;
			return D41Skl2Launch(D41SKL2_d41_topk_exact_gather_reg_256, rows, 256u, 0, stream, scores, topk_values, topk_positions, n, k, chunk, chunks, out_indices,
				seq, len, bound, dense_limit, pool_stride);
		}
	}
	return D41Skl2Launch(D41SKL2_d41_topk_exact_fast_256, rows, 256u, 0, stream, scores, (const float *)0, (const uint32_t *)0, n, k, 0u, 0u, out_indices, seq, len, bound, dense_limit, pool_stride);
}

template<uint32_t EXPERTS, uint32_t TOP_K>
static inline SparkGpuError D41TopkRoutePackedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const float *router_logits,
	const float *router_bias, float route_scale, uint32_t *fault, uint32_t *route_expert, float *route_weight, uint32_t *group_row_offset,
	uint32_t *route_packed_row, uint32_t *route_source_token, uint32_t tile_m, uint32_t neuron_tiles_up, uint32_t *tile_prefix_up,
	uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight, uint32_t rows, const uint32_t *row_valid = 0,
	uint32_t *active_out = 0)
{
	static_assert(EXPERTS == 384u && TOP_K == 6u, "topk route packed skl2 targets 384 experts top-6");
	return D41Skl2Launch(D41SKL2_d41_topk_route_packed_256, grid, block, 0, stream, router_logits, router_bias, route_scale, fault, route_expert,
		route_weight, group_row_offset, route_packed_row, route_source_token, tile_m, neuron_tiles_up, tile_prefix_up, neuron_tiles_down,
		tile_prefix_down, packed_weight, rows, row_valid, active_out);
}

template<uint32_t RANKS, uint32_t EXPERTS, uint32_t LOCAL, uint32_t THREADS, uint32_t HELD_PLUS_ONE, uint32_t TOP_K, uint32_t MAX_COPIES, uint32_t HIDDEN, uint32_t MAX_R, uint32_t EPB = 1u>
static inline SparkGpuError D41FusedRouterBalanceLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *router_w, const uint16_t *x,
	float *router_logits, const float *router_bias, float route_scale, uint32_t *fault, uint32_t *route_expert, float *route_weight,
	uint32_t *route_global, uint32_t rows, uint32_t rank, uint32_t copies, uint32_t row_invariant, const uint8_t *owner, const uint8_t *backup,
	const uint8_t *group, uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token, uint32_t tile_m,
	uint32_t neuron_tiles_up, uint32_t *tile_prefix_up, uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight,
	uint32_t *counter, const uint32_t *row_valid = 0)
{
	static_assert(EXPERTS == 384u && TOP_K == 6u && HIDDEN == 5120u && THREADS == 256u && EPB == 1u &&
		(MAX_R == 1u || MAX_R == 4u || MAX_R == 8u || MAX_R == 12u), "fused router balance skl2 supports max_r 1/4/8/12");
	const uint32_t id = MAX_R == 1u ? (uint32_t)D41SKL2_d41_fused_router_balance_r1_256 :
		MAX_R == 4u ? (uint32_t)D41SKL2_d41_fused_router_balance_r4_256 :
		MAX_R == 8u ? (uint32_t)D41SKL2_d41_fused_router_balance_r8_256 : (uint32_t)D41SKL2_d41_fused_router_balance_r12_256;
	return D41Skl2Launch(id, grid, block, 0, stream, router_w, x, router_logits, router_bias, route_scale, fault, route_expert, route_weight,
		route_global, rows, rank, copies, row_invariant, owner, backup, group, group_row_offset, route_packed_row, route_source_token, tile_m,
		neuron_tiles_up, tile_prefix_up, neuron_tiles_down, tile_prefix_down, packed_weight, counter, row_valid, RANKS, LOCAL, HELD_PLUS_ONE);
}

template<uint32_t EXPERTS, uint32_t TOP_K, uint32_t HIDDEN, uint32_t MAX_R, uint32_t EPB = 1u>
static inline SparkGpuError D41FusedRouterPackedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint16_t *router_w, const uint16_t *x,
	float *router_logits, const float *router_bias, float route_scale, uint32_t *fault, uint32_t *route_expert, float *route_weight,
	uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token, uint32_t tile_m, uint32_t neuron_tiles_up,
	uint32_t *tile_prefix_up, uint32_t neuron_tiles_down, uint32_t *tile_prefix_down, float *packed_weight, uint32_t rows, uint32_t *counter,
	const uint32_t *row_valid = 0, uint32_t *active_out = 0)
{
	static_assert(EXPERTS == 384u && TOP_K == 6u && HIDDEN == 5120u && EPB == 1u && (MAX_R == 1u || MAX_R == 4u || MAX_R == 8u),
		"fused router packed skl2 supports max_r 1/4/8");
	const uint32_t id = MAX_R == 1u ? (uint32_t)D41SKL2_d41_fused_router_packed_r1_256 :
		MAX_R == 4u ? (uint32_t)D41SKL2_d41_fused_router_packed_r4_256 : (uint32_t)D41SKL2_d41_fused_router_packed_r8_256;
	return D41Skl2Launch(id, grid, block, 0, stream, router_w, x, router_logits, router_bias, route_scale, fault, route_expert, route_weight,
		group_row_offset, route_packed_row, route_source_token, tile_m, neuron_tiles_up, tile_prefix_up, neuron_tiles_down, tile_prefix_down,
		packed_weight, rows, counter, row_valid, active_out);
}

template<uint32_t EXPERTS>
static inline SparkGpuError D41CompactActiveExpertsLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint32_t *group_row_offset, uint32_t *active_out, uint32_t count = EXPERTS)
{ return D41Skl2Launch(D41SKL2_d41_compact_active_experts_256, grid, block, 0, stream, group_row_offset, active_out, EXPERTS, count); }

struct D41MxBatchDesc
{
	const uint8_t *act[4];
	const uint8_t *act_scale[4];
	const uint8_t *w[4];
	const uint8_t *ws[4];
	uint16_t *out[4];
	uint32_t in_dim[4];
	uint32_t out_dim[4];
	uint32_t out_stride[4];
	uint32_t out_col[4];
	uint32_t tile_end[4];
	const uint32_t *skip_seq;
	const uint32_t *skip_len;
	const uint32_t *skip_bound;
	uint32_t skip_max;
	uint32_t skip_grp;
};

static_assert(sizeof(D41MxBatchDesc) == 272u && alignof(D41MxBatchDesc) == 8u, "d41 mx batch desc layout");

template<uint32_t STAGES, uint32_t TILE_N = 16u>
static inline SparkGpuError D41MxGemmBatch16Launch(dim3 grid, dim3 block, SparkGpuStream stream, const D41MxBatchDesc desc, uint32_t rows)
{
	static_assert(STAGES == 4u && (TILE_N == 8u || TILE_N == 16u), "mx gemm batch16 skl2 supports 4 stages and tile_n 8/16");
	const uint32_t id = TILE_N == 8u ? (uint32_t)D41SKL2_d41_mx_gemm_batch16_n8 : (uint32_t)D41SKL2_d41_mx_gemm_batch16_n16;
	return D41Skl2Launch(id, grid, block, 0, stream, desc, rows);
}

struct D41SharedPartialsDesc
{
	const uint8_t *w[4];
	const uint8_t *ws[4];
	uint16_t *out[4];
	uint32_t width[4];
};

template<uint32_t MAX_R, uint32_t OUT_DIM, uint32_t MAX_WIDTH>
static inline SparkGpuError D41SharedPartialsFusedLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const D41SharedPartialsDesc desc,
	const uint16_t *received, uint64_t stride, uint32_t rows)
{
	static_assert((MAX_R == 1u || MAX_R == 8u) && MAX_WIDTH <= 640u && OUT_DIM % 16u == 0u, "shared partials skl2 supports r1/r8 w<=640");
	return D41Skl2Launch(MAX_R == 1u ? D41SKL2_d41_shared_partials_r1_256 : D41SKL2_d41_shared_partials_r8_256, grid, block, 0, stream,
		desc, received, stride, rows, OUT_DIM);
}

template<uint32_t WARP_CHUNKS, uint32_t STAGES, uint32_t EXPERTS, uint32_t SLICE, uint32_t INTER, uint32_t OUT_DIM>
static inline SparkGpuError D41CellMxW2DirectLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *w2_cells,
	const uint16_t *recv_base, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *active_experts,
	uint32_t routes, uint64_t recv_stride)
{
	static_assert((WARP_CHUNKS == 1u && STAGES == 3u) || (WARP_CHUNKS == 2u && STAGES == 2u), "cell mx w2 direct skl2 geometry");
	const uint32_t id = WARP_CHUNKS == 1u ? (uint32_t)D41SKL2_d41_cell_mx_w2recv_c1s3 : (uint32_t)D41SKL2_d41_cell_mx_w2recv_c2s2;
	return D41Skl2Launch(id, grid, block, 0, stream, w2_cells, (const uint8_t *)0, (const uint8_t *)0, recv_base, output_bf16,
		group_row_offset, (const uint32_t *)0, active_experts, routes, recv_stride, (const uint8_t *)0, 0u, EXPERTS, SLICE, INTER, OUT_DIM);
}

template<uint32_t WARP_CHUNKS, uint32_t STAGES, uint32_t EXPERTS, uint32_t IN_DIM, uint32_t OUT_DIM>
static inline SparkGpuError D41CellMxW13DirectLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *w13_cells,
	const uint8_t *act_codes, const uint8_t *act_scales, uint16_t *output_bf16, const uint32_t *group_row_offset,
	const uint32_t *route_source_token, const uint32_t *active_experts, uint32_t routes)
{
	static_assert((WARP_CHUNKS == 1u && STAGES == 3u) || (WARP_CHUNKS == 2u && STAGES == 2u), "cell mx w13 direct skl2 geometry");
	const uint32_t id = WARP_CHUNKS == 1u ? (uint32_t)D41SKL2_d41_cell_mx_w13_c1s3 : (uint32_t)D41SKL2_d41_cell_mx_w13_c2s2;
	return D41Skl2Launch(id, grid, block, 0, stream, w13_cells, act_codes, act_scales, (const uint16_t *)0, output_bf16,
		group_row_offset, route_source_token, active_experts, routes, (uint64_t)0u, (const uint8_t *)0, 0u, EXPERTS, 128u, IN_DIM, OUT_DIM);
}

template<uint32_t WARP_CHUNKS, uint32_t STAGES, uint32_t EXPERTS, uint32_t IN_DIM, uint32_t OUT_DIM>
static inline SparkGpuError D41CellMxSplitW13DirectLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *w13_cells,
	const uint8_t *backup_cells, uint32_t split_at, const uint8_t *act_codes, const uint8_t *act_scales, uint16_t *output_bf16,
	const uint32_t *group_row_offset, const uint32_t *route_source_token, const uint32_t *active_experts, uint32_t routes)
{
	static_assert((WARP_CHUNKS == 1u && STAGES == 3u) || (WARP_CHUNKS == 2u && STAGES == 2u), "cell mx split w13 direct skl2 geometry");
	const uint32_t id = WARP_CHUNKS == 1u ? (uint32_t)D41SKL2_d41_cell_mx_w13_c1s3 : (uint32_t)D41SKL2_d41_cell_mx_w13_c2s2;
	return D41Skl2Launch(id, grid, block, 0, stream, w13_cells, act_codes, act_scales, (const uint16_t *)0, output_bf16,
		group_row_offset, route_source_token, active_experts, routes, (uint64_t)0u, backup_cells, split_at, EXPERTS, 128u, IN_DIM, OUT_DIM);
}

template<uint32_t WARP_CHUNKS, uint32_t STAGES, uint32_t EXPERTS, uint32_t IN_DIM, uint32_t OUT_DIM>
static inline SparkGpuError D41CellMxSplitW2DirectLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *w2_cells,
	const uint8_t *backup_cells, uint32_t split_at, const uint8_t *act_codes, const uint8_t *act_scales, uint16_t *output_bf16,
	const uint32_t *group_row_offset, const uint32_t *active_experts, uint32_t routes)
{
	static_assert(WARP_CHUNKS == 1u && STAGES == 3u, "cell mx split w2 direct skl2 geometry");
	return D41Skl2Launch(D41SKL2_d41_cell_mx_w2act_c1s3, grid, block, 0, stream, w2_cells, act_codes, act_scales, (const uint16_t *)0, output_bf16,
		group_row_offset, (const uint32_t *)0, active_experts, routes, (uint64_t)0u, backup_cells, split_at, EXPERTS, 128u, IN_DIM, OUT_DIM);
}

template<uint32_t EXPERTS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t MODE_RECV, uint32_t SLICE, uint32_t CELLS_PER_BLK = 4u, uint32_t STAGES = 3u>
static inline SparkGpuError D41CellFp4GemvLaunch(dim3 grid, dim3 block, SparkGpuStream stream, const uint8_t *cells, const uint16_t *act_bf16,
	const uint16_t *recv_base, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token,
	const uint32_t *active_experts, uint32_t routes, uint64_t recv_stride)
{
	static_assert((CELLS_PER_BLK == 4u || CELLS_PER_BLK == 8u) && (MODE_RECV == 0u || MODE_RECV == 1u) && STAGES >= 2u, "cell fp4 gemv skl2 geometry");
	const uint32_t id = CELLS_PER_BLK == 4u
		? (MODE_RECV == 0u ? (uint32_t)D41SKL2_d41_cell_fp4_gemv_c4_m0 : (uint32_t)D41SKL2_d41_cell_fp4_gemv_c4_m1)
		: (MODE_RECV == 0u ? (uint32_t)D41SKL2_d41_cell_fp4_gemv_c8_m0 : (uint32_t)D41SKL2_d41_cell_fp4_gemv_c8_m1);
	return D41Skl2Launch(id, grid, block, 0, stream, cells, act_bf16, recv_base, output_bf16, group_row_offset, route_source_token,
		active_experts, routes, recv_stride, EXPERTS, IN_DIM, OUT_DIM, SLICE);
}

#define D41_MX_TILE_K 128u
#define D41_MX_BLOCK 32u
#define D41_MX_QUANTIZE_GRID 4096u
#define D41_MX_MAX_GROUPS 8u
#define D41_CELL_MX_MAPPED 0x80000000u

static inline uint64_t D41CellPackBytes(uint32_t groups, uint32_t output_dimension, uint32_t input_dimension)
{
	return (uint64_t)groups * (input_dimension / 32u) * (output_dimension / 16u) * 17u * 16u;
}

static inline int32_t D41CellPackMxfp4(const void *payload, const void *scales, void *cells, uint32_t groups, uint32_t output_dimension,
	uint32_t input_dimension, SparkGpuStream stream)
{
	if ( payload == 0 || scales == 0 || cells == 0 || groups == 0u || output_dimension == 0u || input_dimension == 0u ||
		(output_dimension % 16u) != 0u || (input_dimension % 32u) != 0u || (((uintptr_t)cells) & 15u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const uint64_t chunks = D41CellPackBytes(groups, output_dimension, input_dimension) / 16u;
	return D41Skl2Launch(D41SKL2_d41_cell_pack_mxfp4_256, (uint32_t)((chunks + 255u) / 256u), 256u, 0, stream, (const uint8_t *)payload,
		(const uint8_t *)scales, (uint8_t *)cells, output_dimension, input_dimension, (uint32_t)chunks) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t D41MxQuantize(const uint16_t *source, uint8_t *codes, uint8_t *scales, uint64_t elements, SparkGpuStream stream)
{
	if ( source == 0 || codes == 0 || scales == 0 || elements == 0u || (elements % D41_MX_BLOCK) != 0u ||
		(((uintptr_t)source) & 15u) != 0u || (((uintptr_t)codes) & 7u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const uint64_t octets = elements / 8u, blocks = (octets + 255u) / 256u;
	return D41Skl2Launch(D41SKL2_d41_mx_quantize_rows_256, (uint32_t)(blocks < D41_MX_QUANTIZE_GRID ? blocks : D41_MX_QUANTIZE_GRID), 256u, 0,
		stream, source, codes, scales, 1u, (uint32_t)octets, 0u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t D41MxQuantizeRows(const uint16_t *source, uint64_t row_stride, uint8_t *codes, uint8_t *scales, uint32_t rows,
	uint32_t width, SparkGpuStream stream)
{
	if ( source == 0 || codes == 0 || scales == 0 || rows == 0u || width == 0u || (width % D41_MX_BLOCK) != 0u || row_stride < width ||
		(row_stride % 8u) != 0u || (((uintptr_t)source) & 15u) != 0u || (((uintptr_t)codes) & 7u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( row_stride == width )
		return D41MxQuantize(source, codes, scales, (uint64_t)rows * width, stream);
	const uint32_t row_octets = width / 8u, blocks_x = (row_octets + 255u) / 256u;
	return D41Skl2Launch(D41SKL2_d41_mx_quantize_rows_256, dim3(blocks_x, LmLaunchGridRows(rows)), 256u, 0, stream, source, codes, scales,
		rows, row_octets, (uint32_t)(row_stride * 2u)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

struct D41MxGemmDesc
{
	const uint8_t *activation[D41_MX_MAX_GROUPS];
	const uint8_t *activation_scale[D41_MX_MAX_GROUPS];
	const uint8_t *weight[D41_MX_MAX_GROUPS];
	const uint8_t *weight_scale[D41_MX_MAX_GROUPS];
	uint32_t output_column_offset[D41_MX_MAX_GROUPS];
	uint32_t count;
	uint32_t pad;
};

static_assert(sizeof(D41MxGemmDesc) == 296u && alignof(D41MxGemmDesc) == 8u, "d41 mx gemm desc layout");

static inline int32_t D41MxGemmValidate(const uint8_t *act, const uint8_t *act_s, const uint8_t *w, const uint8_t *ws, uint16_t *out,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t out_stride, uint32_t out_col, uint32_t sms)
{
	if ( act == 0 || act_s == 0 || w == 0 || ws == 0 || out == 0 || sms == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( rows == 0u || in_dim == 0u || (in_dim % D41_MX_TILE_K) != 0u || out_dim == 0u || (out_dim & 1u) != 0u ||
		(out_col & 1u) != 0u || (out_stride & 1u) != 0u || out_stride < out_col + out_dim )
		return LM_LAUNCH_ERR_SHAPE;
	if ( ((((uintptr_t)act | (uintptr_t)w) & 15u) != 0u) || ((((uintptr_t)act_s | (uintptr_t)ws) & 3u) != 0u) ||
		(((uintptr_t)out & 3u) != 0u) )
		return LM_LAUNCH_ERR_SHAPE;
	return LM_LAUNCH_OK;
}

static inline int32_t D41MxGemmLaunchTile(uint32_t id, uint32_t tile_m, uint32_t tile_n, uint32_t threads, const D41MxGemmDesc &desc,
	uint16_t *out, uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t out_stride, uint32_t grid_cap, SparkGpuStream stream)
{
	const uint64_t tiles = (uint64_t)((rows + tile_m - 1u) / tile_m) * ((out_dim + tile_n - 1u) / tile_n) * desc.count;
	const size_t shared = (size_t)(3u * ((tile_m + tile_n) * 128u + (tile_m + tile_n) * 4u));
	return D41Skl2Launch(id, (uint32_t)(tiles < grid_cap ? tiles : grid_cap), threads, shared, stream, desc, out, rows, in_dim, out_dim,
		out_stride) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t D41MxGemmDispatch(const D41MxGemmDesc &desc, uint16_t *out, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	uint32_t out_stride, uint32_t sms, uint32_t grid, SparkGpuStream stream)
{
	const uint64_t n128 = (uint64_t)((out_dim + 127u) / 128u) * desc.count;
	const uint64_t n64 = (uint64_t)((out_dim + 63u) / 64u) * desc.count;
	if ( rows <= 16u )
		return n64 < 2u * sms
			? D41MxGemmLaunchTile(D41SKL2_d41_mx_gemm_dense_16x32, 16u, 32u, 128u, desc, out, rows, in_dim, out_dim, out_stride, grid, stream)
			: D41MxGemmLaunchTile(D41SKL2_d41_mx_gemm_dense_16x64, 16u, 64u, 128u, desc, out, rows, in_dim, out_dim, out_stride, grid, stream);
	if ( rows <= 32u )
		return n64 < 2u * sms
			? D41MxGemmLaunchTile(D41SKL2_d41_mx_gemm_dense_32x32, 32u, 32u, 128u, desc, out, rows, in_dim, out_dim, out_stride, grid, stream)
			: D41MxGemmLaunchTile(D41SKL2_d41_mx_gemm_dense_32x64, 32u, 64u, 256u, desc, out, rows, in_dim, out_dim, out_stride, grid, stream);
	if ( (uint64_t)((rows + 127u) / 128u) * n128 >= 2u * sms )
		return D41MxGemmLaunchTile(D41SKL2_d41_mx_gemm_dense_128x128, 128u, 128u, 256u, desc, out, rows, in_dim, out_dim, out_stride, grid, stream);
	if ( (uint64_t)((rows + 63u) / 64u) * n128 >= 2u * sms )
		return D41MxGemmLaunchTile(D41SKL2_d41_mx_gemm_dense_64x128, 64u, 128u, 256u, desc, out, rows, in_dim, out_dim, out_stride, grid, stream);
	if ( (uint64_t)((rows + 63u) / 64u) * n64 >= sms )
		return D41MxGemmLaunchTile(D41SKL2_d41_mx_gemm_dense_64x64, 64u, 64u, 256u, desc, out, rows, in_dim, out_dim, out_stride, grid, stream);
	if ( rows <= 64u )
		return D41MxGemmLaunchTile(D41SKL2_d41_mx_gemm_dense_32x32, 32u, 32u, 128u, desc, out, rows, in_dim, out_dim, out_stride, grid, stream);
	return D41MxGemmLaunchTile(D41SKL2_d41_mx_gemm_dense_64x64, 64u, 64u, 256u, desc, out, rows, in_dim, out_dim, out_stride, grid, stream);
}

static inline int32_t D41MxGemmDenseGrid(const uint8_t *activation, const uint8_t *activation_scale, const uint8_t *weight,
	const uint8_t *weight_scale, uint16_t *output_bf16, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension,
	uint32_t output_row_stride, uint32_t output_column_offset, uint32_t multiprocessors, uint32_t grid_limit, SparkGpuStream stream)
{
	const uint32_t stride = output_row_stride != 0u ? output_row_stride : output_dimension;
	const int32_t status = D41MxGemmValidate(activation, activation_scale, weight, weight_scale, output_bf16, rows, input_dimension,
		output_dimension, stride, output_column_offset, multiprocessors);
	if ( status != LM_LAUNCH_OK || grid_limit == 0u )
		return status != LM_LAUNCH_OK ? status : LM_LAUNCH_ERR_SHAPE;
	D41MxGemmDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.activation[0] = activation; desc.activation_scale[0] = activation_scale;
	desc.weight[0] = weight; desc.weight_scale[0] = weight_scale;
	desc.output_column_offset[0] = output_column_offset; desc.count = 1u;
	return D41MxGemmDispatch(desc, output_bf16, rows, input_dimension, output_dimension, stride, multiprocessors,
		grid_limit < multiprocessors ? grid_limit : UINT32_MAX, stream);
}

static inline int32_t D41MxGemmDense(const uint8_t *activation, const uint8_t *activation_scale, const uint8_t *weight,
	const uint8_t *weight_scale, uint16_t *output_bf16, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension,
	uint32_t output_row_stride, uint32_t output_column_offset, uint32_t multiprocessors, SparkGpuStream stream)
{
	return D41MxGemmDenseGrid(activation, activation_scale, weight, weight_scale, output_bf16, rows, input_dimension, output_dimension,
		output_row_stride, output_column_offset, multiprocessors, multiprocessors, stream);
}

static inline int32_t D41MxGemmGrouped(const uint8_t *const *activation, const uint8_t *const *activation_scale, const uint8_t *const *weight,
	const uint8_t *const *weight_scale, const uint32_t *output_column_offset, uint32_t count, uint16_t *output_bf16, uint32_t rows,
	uint32_t input_dimension, uint32_t output_dimension, uint32_t output_row_stride, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( count == 0u || count > D41_MX_MAX_GROUPS || activation == 0 || activation_scale == 0 || weight == 0 || weight_scale == 0 ||
		output_column_offset == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	const uint32_t stride = output_row_stride != 0u ? output_row_stride : output_dimension;
	D41MxGemmDesc desc;
	memset(&desc, 0, sizeof(desc));
	for ( uint32_t m = 0u; m < count; ++m )
	{
		const int32_t st = D41MxGemmValidate(activation[m], activation_scale[m], weight[m], weight_scale[m], output_bf16, rows, input_dimension,
			output_dimension, stride, output_column_offset[m], multiprocessors);
		if ( st != LM_LAUNCH_OK )
			return st;
		desc.activation[m] = activation[m]; desc.activation_scale[m] = activation_scale[m];
		desc.weight[m] = weight[m]; desc.weight_scale[m] = weight_scale[m];
		desc.output_column_offset[m] = output_column_offset[m];
	}
	desc.count = count;
	return D41MxGemmDispatch(desc, output_bf16, rows, input_dimension, output_dimension, stride, multiprocessors, UINT32_MAX, stream);
}

struct D41CellMxCodes
{
	const uint8_t *codes;
	const uint8_t *scales;
	uint64_t code_stride;
	uint64_t scale_stride;
	const uint32_t *output_rows;
	uint16_t *mapped_output;
};

static inline D41CellMxCodes D41CellMxPacked(const uint8_t *codes, const uint8_t *code_scales, uint32_t input_dimension)
{
	D41CellMxCodes mx;
	mx.codes = codes; mx.scales = code_scales;
	mx.code_stride = input_dimension; mx.scale_stride = input_dimension / 32u;
	mx.output_rows = 0; mx.mapped_output = 0;
	return mx;
}

static inline int32_t D41CellMxExpertsSplit(const void *weight, const void *upper, uint32_t split, const D41CellMxCodes &mx,
	uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows,
	uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{
	if ( weight == 0 || (((uintptr_t)weight) & 15u) != 0u || mx.codes == 0 || mx.scales == 0 || (((uintptr_t)mx.codes) & 15u) != 0u ||
		(((uintptr_t)mx.scales) & 3u) != 0u || output_bf16 == 0 || group_row_offset == 0 ||
		(activation_packed == 0u && route_source_token == 0) || groups == 0u || packed_rows == 0u || input_dimension == 0u ||
		(input_dimension % 128u) != 0u || output_dimension == 0u || (output_dimension % 32u) != 0u || mx.code_stride < input_dimension ||
		(mx.code_stride % 16u) != 0u || mx.scale_stride < input_dimension / 32u || (mx.scale_stride % 4u) != 0u ||
		(mx.output_rows != 0 && mx.mapped_output == 0) ||
		(upper != 0 && ((((uintptr_t)upper) & 15u) != 0u || split == 0u || split >= groups)) )
		return LM_LAUNCH_ERR_SHAPE;
	const uint32_t cells = output_dimension / 16u, k_tiles = input_dimension / 32u;
	const uint64_t wide_blocks = (uint64_t)groups * (cells / 16u);
	if ( (cells % 16u) == 0u &&
		((uint64_t)packed_rows <= (uint64_t)groups * 4u || ((uint64_t)packed_rows <= (uint64_t)groups * 20u && wide_blocks >= 48u)) )
	{
		const bool small = (uint64_t)packed_rows <= (uint64_t)groups * 16u;
		const uint32_t id = small ? (uint32_t)D41SKL2_d41_cell_mx_exp_wide_c1 : (uint32_t)D41SKL2_d41_cell_mx_exp_wide_c2;
		const size_t shared = small ? 58496u : 64768u;
		return D41Skl2Launch(id, (uint32_t)wide_blocks, 256u, shared, stream, (const uint8_t *)weight, (const uint8_t *)upper,
			upper != 0 ? split : 0u, mx.codes, mx.scales, (uint32_t)mx.code_stride, (uint32_t)mx.scale_stride, output_bf16, mx.output_rows,
			mx.mapped_output, group_row_offset, route_source_token, groups, activation_packed, input_dimension, output_dimension) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	uint32_t tile_m = 128u, id = (uint32_t)D41SKL2_d41_cell_mx_exp_c4;
	size_t shared = 76288u;
	if ( (uint64_t)packed_rows <= (uint64_t)groups * 32u ) { tile_m = 32u; id = (uint32_t)D41SKL2_d41_cell_mx_exp_c1; shared = 38656u; }
	else if ( (uint64_t)packed_rows <= (uint64_t)groups * 64u ) { tile_m = 64u; id = (uint32_t)D41SKL2_d41_cell_mx_exp_c2; shared = 51200u; }
	uint64_t slots = ((uint64_t)packed_rows + (uint64_t)groups * tile_m - 1u) / ((uint64_t)groups * tile_m);
	if ( k_tiles >= 32u && tile_m == 128u && (uint64_t)packed_rows >= (uint64_t)groups * (slots * 128u - 64u) )
		slots++;
	slots = k_tiles < 32u ? 1u : slots < 8u ? slots : 8u;
	const uint64_t blocks = (uint64_t)groups * slots * ((cells / 2u + 3u) / 4u);
	return D41Skl2Launch(id, (uint32_t)blocks, 256u, shared, stream, (const uint8_t *)weight, (const uint8_t *)upper, upper != 0 ? split : 0u,
		mx.codes, mx.scales, (uint32_t)mx.code_stride, (uint32_t)mx.scale_stride, output_bf16, mx.output_rows, mx.mapped_output,
		group_row_offset, route_source_token, groups, activation_packed, input_dimension, output_dimension) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t D41CellMxExperts(const void *weight, const uint8_t *codes, const uint8_t *code_scales, uint16_t *output_bf16,
	const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t activation_packed,
	uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{
	return D41CellMxExpertsSplit(weight, 0, 0u, D41CellMxPacked(codes, code_scales, input_dimension), output_bf16, group_row_offset,
		route_source_token, groups, packed_rows, activation_packed, input_dimension, output_dimension, stream);
}
