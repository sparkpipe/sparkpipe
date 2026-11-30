#pragma once
#define SPARKPIPE_K3_FAST_H 1

#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "inference/kernels/cell_mma.cuh"
#include "inference/kernels/gqa_shard.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_warp.cuh"
#include "inference/kernels/weight_prefetch.h"
#include "model-families/k3/source/config.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_k3_embedded.h"

#define K3_EXPANDED_PREFILL_ROWS 64u
#define K3_EXPANDED_PREFILL_HEADS 2u
#define K3_EXPANDED_PREFILL_TILE 16u
#define K3_EXPANDED_PREFILL_SHARED 96000u
#define K3_LATENT_EXPAND_KEYS 128u
#define K3_LATENT_EXPAND_SHARED 49152u
#define K3_ATTN_BLOCK_QUERIES 128u
#define K3_ATTN_BLOCK_SHARED 81920u
#define K3_ATTNRES_PERSISTENT_BLOCKS 96u

#ifdef __cplusplus
#define K3_STATIC_ASSERT static_assert
#else
#define K3_STATIC_ASSERT _Static_assert
#endif

static inline int32_t K3MoeCellsMmaFastLaunch(const void *w1_weight, const void *w2_weight,
	const uint16_t *latent_full_bf16, uint16_t *gate_up_bf16, uint16_t *intermediate_bf16, uint16_t *latent_bf16,
	const uint32_t *group_row_offset, const uint32_t *route_source_token, const uint32_t *route_packed_row,
	const float *route_weight, const uint32_t *active_experts, uint32_t rows, uint32_t packed_rows,
	uint32_t channels, SparkGpuStream stream)
{
	const uint32_t w1_k_tiles = K3_ROUTED_EXPERT_HIDDEN / LM_SKINNY_CELL_TILE_K;
	const uint32_t half_cells = channels / LM_SKINNY_CELL_NEURONS;
	const uint32_t w1_col_blocks = half_cells / 4u;
	const uint32_t max_active = packed_rows < K3_EXPERTS ? packed_rows : K3_EXPERTS;
	const uint32_t w1_group_bytes = w1_k_tiles * (half_cells * 2u) * LM_CELL_MMA_CELL_BYTES;
	const SparkGpuError w1_err = packed_rows <= 1024u
		? K3Skl2_k3_cell_mma_w1_situ_c2(max_active * w1_col_blocks, 1u, 1u, 0u, 1u, stream,
			w1_weight, latent_full_bf16, intermediate_bf16, group_row_offset, route_source_token,
			active_experts, w1_group_bytes, w1_k_tiles, half_cells, K3_ROUTED_EXPERT_HIDDEN, channels,
			(float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA)
		: K3Skl2_k3_cell_mma_w1_situ_c4(max_active * w1_col_blocks, 1u, 1u, 0u, 1u, stream,
			w1_weight, latent_full_bf16, intermediate_bf16, group_row_offset, route_source_token,
			active_experts, w1_group_bytes, w1_k_tiles, half_cells, K3_ROUTED_EXPERT_HIDDEN, channels,
			(float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA);
	if ( w1_err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const uint32_t w2_k_tiles = channels / LM_SKINNY_CELL_TILE_K;
	const uint32_t w2_total_cells = K3_ROUTED_EXPERT_HIDDEN / LM_SKINNY_CELL_NEURONS;
	const uint32_t w2_group_bytes = w2_k_tiles * w2_total_cells * LM_CELL_MMA_CELL_BYTES;
	const uint64_t full_out_bytes = (uint64_t)packed_rows * K3_ROUTED_EXPERT_HIDDEN * sizeof(uint16_t);
	uint32_t slice_cells = w2_total_cells;
	if ( full_out_bytes > 16u * 1024u * 1024u )
	{
		const uint64_t target_bytes = 10u * 1024u * 1024u;
		uint32_t raw_cells = (uint32_t)(target_bytes / ((uint64_t)packed_rows * LM_SKINNY_CELL_NEURONS * sizeof(uint16_t)));
		raw_cells = (raw_cells / LM_CELL_MMA_BLOCK_CELLS) * LM_CELL_MMA_BLOCK_CELLS;
		if ( raw_cells < LM_CELL_MMA_BLOCK_CELLS )
			raw_cells = LM_CELL_MMA_BLOCK_CELLS;
		if ( raw_cells > w2_total_cells )
			raw_cells = w2_total_cells;
		slice_cells = raw_cells;
	}
	if ( slice_cells == w2_total_cells )
	{
		const uint32_t w2_col_blocks = w2_total_cells / LM_CELL_MMA_BLOCK_CELLS;
		const SparkGpuError w2_err = packed_rows <= 2048u
			? K3Skl2_k3_cell_mma_w2_slice_c2(max_active * w2_col_blocks, 1u, 1u, 0u, 1u, stream,
				w2_weight, intermediate_bf16, gate_up_bf16, group_row_offset, active_experts,
				w2_group_bytes, w2_k_tiles, w2_total_cells, 0u, w2_total_cells, channels)
			: K3Skl2_k3_cell_mma_w2_slice_c4_stream(max_active * w2_col_blocks, 1u, 1u, 0u, 1u, stream,
				w2_weight, intermediate_bf16, gate_up_bf16, group_row_offset, active_experts,
				w2_group_bytes, w2_k_tiles, w2_total_cells, 0u, w2_total_cells, channels);
		if ( w2_err != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		const SparkGpuError err = K3Skl2_k3_moe_finalize_token224_224(rows, 1u, 1u, 0u, 1u, stream,
			gate_up_bf16, route_packed_row, route_weight, latent_bf16, rows, K3_ROUTED_EXPERT_HIDDEN);
		return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	for ( uint32_t cell_begin = 0u; cell_begin < w2_total_cells; cell_begin += slice_cells )
	{
		const uint32_t cur_cells = w2_total_cells - cell_begin < slice_cells ? w2_total_cells - cell_begin : slice_cells;
		const uint32_t cur_col_blocks = cur_cells / LM_CELL_MMA_BLOCK_CELLS;
		const uint32_t cur_cols = cur_cells * LM_SKINNY_CELL_NEURONS;
		if ( K3Skl2_k3_cell_mma_w2_slice_c4(max_active * cur_col_blocks, 1u, 1u, 0u, 1u, stream,
			w2_weight, intermediate_bf16, gate_up_bf16, group_row_offset, active_experts,
			w2_group_bytes, w2_k_tiles, w2_total_cells, cell_begin, cur_cells, channels) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( K3Skl2_k3_moe_finalize_warp_slice_128((rows + 3u) / 4u, 1u, 1u, 0u, 1u, stream,
			gate_up_bf16, route_packed_row, route_weight, latent_bf16, rows,
			cell_begin * LM_SKINNY_CELL_NEURONS, cur_cols, K3_ROUTED_EXPERT_HIDDEN) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t K3MoeCellsSkinnyFastLaunch(const void *w1_weight, const void *w2_weight,
	const uint16_t *latent_full_bf16, uint16_t *gate_up_bf16, uint16_t *intermediate_bf16, uint16_t *latent_bf16,
	const uint32_t *group_row_offset, const uint32_t *route_expert, const uint32_t *route_source_token,
	const uint32_t *route_packed_row, const float *route_weight, const uint32_t *active_experts,
	uint32_t rows, uint32_t packed_rows, uint32_t channels, SparkGpuStream stream)
{
	const uint32_t w1_k_tiles = K3_ROUTED_EXPERT_HIDDEN / LM_SKINNY_CELL_TILE_K;
	const uint32_t half_cells = channels / LM_SKINNY_CELL_NEURONS;
	const uint32_t max_active = packed_rows < K3_EXPERTS ? packed_rows : K3_EXPERTS;
	const uint32_t w1_group_bytes = w1_k_tiles * (half_cells * 2u) * LM_CELL_MMA_CELL_BYTES;
	const SparkGpuError w1_err = rows == 1u
		? K3Skl2_k3_cell_skinny_w1_situ_b1(max_active * half_cells, 1u, 1u, 0u, 1u, stream,
			w1_weight, latent_full_bf16, intermediate_bf16, group_row_offset, route_source_token,
			active_experts, w1_group_bytes, w1_k_tiles, half_cells, K3_ROUTED_EXPERT_HIDDEN, channels,
			(float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA)
		: K3Skl2_k3_cell_skinny_w1_situ_b4(max_active * half_cells, 1u, 1u, 0u, 1u, stream,
			w1_weight, latent_full_bf16, intermediate_bf16, group_row_offset, route_source_token,
			active_experts, w1_group_bytes, w1_k_tiles, half_cells, K3_ROUTED_EXPERT_HIDDEN, channels,
			(float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA);
	if ( w1_err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const uint32_t w2_k_tiles = channels / LM_SKINNY_CELL_TILE_K;
	const uint32_t w2_total_cells = K3_ROUTED_EXPERT_HIDDEN / LM_SKINNY_CELL_NEURONS;
	const uint32_t w2_group_bytes = w2_k_tiles * w2_total_cells * LM_CELL_MMA_CELL_BYTES;
	if ( rows == 1u )
	{
		const SparkGpuError err = K3Skl2_k3_cell_skinny_w2_finalize_row1(w2_total_cells, 1u, 1u, 0u, 1u, stream,
			w2_weight, intermediate_bf16, route_expert, route_packed_row, route_weight,
			latent_bf16, w2_group_bytes, w2_k_tiles, w2_total_cells, channels);
		return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	const uint32_t w2_col_blocks = w2_total_cells / 8u;
	if ( K3Skl2_k3_cell_skinny_w2_b4(max_active * w2_col_blocks, 1u, 1u, 0u, 1u, stream,
		w2_weight, intermediate_bf16, gate_up_bf16, group_row_offset, active_experts,
		w2_group_bytes, w2_k_tiles, w2_total_cells, channels, K3_ROUTED_EXPERT_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const SparkGpuError err = K3Skl2_k3_moe_finalize_token224_224(rows, 1u, 1u, 0u, 1u, stream,
		gate_up_bf16, route_packed_row, route_weight, latent_bf16, rows, K3_ROUTED_EXPERT_HIDDEN);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

typedef struct K3SplitKTarget
{
	const uint8_t *weight;
	uint16_t *out_bf16;
	float *out_f32;
	uint32_t n;
	uint32_t stride;
	uint32_t col_offset;
	uint32_t first_tile;
} K3SplitKTarget;

typedef struct K3SplitKArgs
{
	K3SplitKTarget t[2];
	uint32_t count;
	uint32_t total_tiles;
	uint32_t total_cols;
	uint32_t k_tiles;
	uint32_t split_k;
	uint32_t rows;
	uint32_t input_dim;
	const uint16_t *activation;
	float *scratch;
} K3SplitKArgs;

K3_STATIC_ASSERT(sizeof(K3SplitKTarget) == 40u && sizeof(K3SplitKArgs) == 128u &&
	offsetof(K3SplitKArgs, count) == 80u && offsetof(K3SplitKArgs, total_cols) == 88u &&
	offsetof(K3SplitKArgs, k_tiles) == 92u && offsetof(K3SplitKArgs, split_k) == 96u &&
	offsetof(K3SplitKArgs, rows) == 100u && offsetof(K3SplitKArgs, input_dim) == 104u &&
	offsetof(K3SplitKArgs, activation) == 112u && offsetof(K3SplitKArgs, scratch) == 120u,
	"K3SplitKArgs layout matches skl2 blob[128, 8]");

static inline int32_t K3SplitKMmaLaunch(const K3SplitKTarget *targets, uint32_t count, const uint16_t *activation,
	float *scratch, uint32_t rows, uint32_t input_dim, uint32_t split_k, uint16_t *situ_out, SparkGpuStream stream)
{
	K3SplitKArgs args;
	uint32_t tiles = 0u;
	SparkGpuError err;
	memset(&args, 0, sizeof(args));
	args.count = count;
	args.k_tiles = input_dim / 64u;
	args.split_k = split_k;
	args.rows = rows;
	args.input_dim = input_dim;
	args.activation = activation;
	args.scratch = scratch;
	for ( uint32_t p = 0u; p < count; ++p )
	{
		args.t[p] = targets[p];
		args.t[p].first_tile = tiles;
		tiles += (targets[p].n + 31u) / 32u;
		LmWeightPrefetchNote(stream, targets[p].weight, (uint64_t)targets[p].n * input_dim * sizeof(uint16_t));
	}
	args.total_tiles = tiles;
	args.total_cols = tiles * 32u;
	err = rows <= 32u
		? K3Skl2_k3_splitk_mma_32x32(tiles, split_k, 1u, 0u, 1u, stream, &args)
		: K3Skl2_k3_splitk_mma_64x32(tiles, split_k, 1u, 0u, 1u, stream, &args);
	if ( err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( situ_out != 0 )
	{
		const uint32_t ch = targets[0].n / 2u;
		err = K3Skl2_k3_splitk_reduce_situ_256(((ch / 2u) + 255u) / 256u, rows, 1u, 0u, 1u, stream,
			scratch, situ_out, rows, ch, split_k, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA);
	}
	else
		err = K3Skl2_k3_splitk_reduce_256(((args.total_cols / 2u) + 255u) / 256u, rows, 1u, 0u, 1u, stream, &args);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

typedef struct K3KdaProjMmaArgs
{
	const uint8_t *w_qkvb;
	const uint8_t *w_gate;
	const uint8_t *w_decay;
	const uint16_t *activation;
	uint16_t *q;
	uint16_t *k;
	uint16_t *v;
	uint16_t *beta;
	uint16_t *gate;
	uint16_t *latent;
	uint16_t *rq;
	uint16_t *rk;
	uint16_t *rv;
	uint32_t rows;
	uint32_t qkvb_n;
	uint32_t gate_n;
	uint32_t decay_n;
	uint32_t rank_qk;
	uint32_t rank_v;
	uint32_t rank_heads;
	uint32_t tiles_qkvb;
	uint32_t tiles_gate;
} K3KdaProjMmaArgs;

K3_STATIC_ASSERT(sizeof(K3KdaProjMmaArgs) == 144u &&
	offsetof(K3KdaProjMmaArgs, activation) == 24u && offsetof(K3KdaProjMmaArgs, q) == 32u &&
	offsetof(K3KdaProjMmaArgs, rq) == 80u && offsetof(K3KdaProjMmaArgs, rows) == 104u &&
	offsetof(K3KdaProjMmaArgs, tiles_qkvb) == 132u && offsetof(K3KdaProjMmaArgs, tiles_gate) == 136u,
	"K3KdaProjMmaArgs layout matches skl2 blob[144, 8]");

static inline int32_t K3WideMmaLaunch(const void *weight, const uint16_t *activation, uint16_t *output_bf16,
	uint32_t rows, uint32_t input_dim, uint32_t output_dim, SparkGpuStream stream)
{
	LmWeightPrefetchNote(stream, weight, (uint64_t)output_dim * input_dim * sizeof(uint16_t));
	const uint32_t tiles = (output_dim + 31u) / 32u;
	const SparkGpuError err = rows <= 32u
		? K3Skl2_k3_wide_mma_32x32(tiles, 1u, 1u, 0u, 1u, stream, weight, activation, output_bf16, rows, input_dim, output_dim)
		: K3Skl2_k3_wide_mma_64x32(tiles, 1u, 1u, 0u, 1u, stream, weight, activation, output_bf16, rows, input_dim, output_dim);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3IndexQMmaWideSkipLaunch(const void *weight, const uint16_t *activation, uint16_t *output,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *positions,
	uint32_t rows, SparkGpuStream stream)
{
	LmWeightPrefetchNote(stream, weight, (uint64_t)K3_INDEX_QUERY * K3_Q_LORA_RANK * sizeof(uint16_t));
	const uint32_t wide = rows >= 128u ? 1u : 0u;
	const uint32_t shared = wide != 0u ? (3u * (128u + 128u) * 128u) : (3u * (64u + 128u) * 128u);
	const uint32_t tiles = (wide != 0u ? ((rows + 127u) / 128u) : ((rows + 63u) / 64u)) * (K3_INDEX_QUERY / 128u);
	const SparkGpuError err = wide != 0u
		? K3Skl2_k3_index_q_mma_wide_skip_128x128(tiles, 1u, 1u, shared, 1u, stream, weight, activation, output,
			sequence_of_row, context_length, positions, rows, K3_Q_LORA_RANK, K3_INDEX_QUERY, K3_INDEX_TOPK)
		: K3Skl2_k3_index_q_mma_wide_skip_64x128(tiles, 1u, 1u, shared, 1u, stream, weight, activation, output,
			sequence_of_row, context_length, positions, rows, K3_Q_LORA_RANK, K3_INDEX_QUERY, K3_INDEX_TOPK);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3KdaProjPrefillMmaLaunch(const K3KdaProjMmaArgs *args, SparkGpuStream stream)
{
	const uint32_t shared = 3u * (128u + 128u) * 128u;
	LmWeightPrefetchNote(stream, args->w_qkvb, (uint64_t)args->qkvb_n * K3_HIDDEN * sizeof(uint16_t));
	LmWeightPrefetchNote(stream, args->w_gate, (uint64_t)args->gate_n * K3_HIDDEN * sizeof(uint16_t));
	if ( args->decay_n != 0u )
		LmWeightPrefetchNote(stream, args->w_decay, (uint64_t)args->decay_n * K3_HIDDEN * sizeof(uint16_t));
	const uint32_t total_n = args->tiles_qkvb + args->tiles_gate + (args->decay_n + 127u) / 128u;
	const uint32_t tiles = ((args->rows + 127u) / 128u) * total_n;
	const SparkGpuError err = K3Skl2_k3_kda_proj_prefill_mma_128x128(tiles, 1u, 1u, shared, 1u, stream, args, K3_HIDDEN);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3MoeDownRoutePrefillMmaLaunch(const void *w_down, const void *w_router, const uint16_t *activation,
	uint16_t *latent_bf16, float *router_f32, uint32_t rows, uint32_t down_n, uint32_t router_n, SparkGpuStream stream)
{
	const uint32_t shared = 3u * (64u + 64u) * 128u;
	LmWeightPrefetchNote(stream, w_down, (uint64_t)down_n * K3_HIDDEN * sizeof(uint16_t));
	LmWeightPrefetchNote(stream, w_router, (uint64_t)router_n * K3_HIDDEN * sizeof(uint16_t));
	const uint32_t total_n = (down_n + 63u) / 64u + (router_n + 63u) / 64u;
	const uint32_t tiles = ((rows + 63u) / 64u) * total_n;
	const SparkGpuError err = K3Skl2_k3_moe_down_route_prefill_mma_64x64(tiles, 1u, 1u, shared, 1u, stream,
		w_down, w_router, activation, latent_bf16, router_f32, rows, K3_HIDDEN, down_n, router_n);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3SharedW1SituPrefillMmaLaunch(const void *weight, const uint16_t *activation, uint16_t *output_bf16,
	uint32_t rows, uint32_t channels, SparkGpuStream stream)
{
	LmWeightPrefetchNote(stream, weight, (uint64_t)channels * 2u * K3_HIDDEN * sizeof(uint16_t));
	const uint32_t n_tiles = (channels + 63u) / 64u;
	const uint32_t wide = rows >= 1024u ? 1u : 0u;
	const uint32_t shared = wide != 0u ? (3u * (128u + 128u) * 128u) : (3u * (64u + 128u) * 128u);
	const uint32_t tiles = (wide != 0u ? ((rows + 127u) / 128u) : ((rows + 63u) / 64u)) * n_tiles;
	const SparkGpuError err = wide != 0u
		? K3Skl2_k3_shared_w1_situ_prefill_mma_128x128(tiles, 1u, 1u, shared, 1u, stream, weight, activation, output_bf16,
			rows, K3_HIDDEN, channels, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA)
		: K3Skl2_k3_shared_w1_situ_prefill_mma_64x128(tiles, 1u, 1u, shared, 1u, stream, weight, activation, output_bf16,
			rows, K3_HIDDEN, channels, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3RoutedUpAddPrefillMmaLaunch(const void *weight, const uint16_t *activation,
	const uint16_t *addend_bf16, uint16_t *output_bf16, uint32_t rows, uint32_t input_dim, uint32_t output_dim,
	SparkGpuStream stream)
{
	const uint32_t shared = 3u * (128u + 128u) * 64u;
	LmWeightPrefetchNote(stream, weight, (uint64_t)output_dim * input_dim * sizeof(uint16_t));
	const uint32_t tiles = ((rows + 127u) / 128u) * ((output_dim + 127u) / 128u);
	const SparkGpuError err = K3Skl2_k3_routed_up_add_prefill_mma_128x128(tiles, 1u, 1u, shared, 1u, stream,
		weight, activation, addend_bf16, output_bf16, rows, input_dim, output_dim);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline SparkGpuError K3LatentValueExpandLaunch(
	const uint8_t *keys, uint64_t key_source_stride, uint32_t sources, uint32_t keys_per_source,
	const uint16_t *weight_bf16, uint32_t heads, uint8_t *values, uint64_t value_source_stride, SparkGpuStream stream)
{
	if ( keys == 0 || weight_bf16 == 0 || values == 0 || sources == 0u || heads == 0u ||
		(key_source_stride % 16u) != 0u || (value_source_stride % 16u) != 0u ||
		(sources > 1u && (key_source_stride < (uint64_t)keys_per_source * 576u * 2u ||
			value_source_stride < (uint64_t)keys_per_source * heads * 128u * 2u)) )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( keys_per_source == 0u )
		return SPARK_GPU_SUCCESS;
	const uint32_t key_blocks = (keys_per_source + K3_LATENT_EXPAND_KEYS - 1u) / K3_LATENT_EXPAND_KEYS;
	if ( key_blocks > 65535u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return K3Skl2_k3_latent_value_expand_256(heads, key_blocks, sources, K3_LATENT_EXPAND_SHARED, 1u, stream,
		keys, key_source_stride, keys_per_source, weight_bf16, heads,
		values, value_source_stride, (uint64_t)heads * 128u, (uint64_t)128u);
}

static inline SparkGpuError K3LatentExpandPitchedLaunch(
	const uint8_t *keys, uint32_t key_count, const uint16_t *weight_bf16, uint32_t heads,
	uint8_t *output, uint64_t key_pitch, uint64_t head_pitch, SparkGpuStream stream)
{
	if ( keys == 0 || weight_bf16 == 0 || output == 0 || heads == 0u || (uintptr_t)output % 4u != 0u || head_pitch < 128u ||
		key_pitch < (uint64_t)(heads - 1u) * head_pitch + 128u || key_pitch % 2u != 0u || head_pitch % 2u != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( key_count == 0u )
		return SPARK_GPU_SUCCESS;
	const uint32_t key_blocks = (key_count + K3_LATENT_EXPAND_KEYS - 1u) / K3_LATENT_EXPAND_KEYS;
	if ( key_blocks > 65535u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return K3Skl2_k3_latent_value_expand_256(heads, key_blocks, 1u, K3_LATENT_EXPAND_SHARED, 1u, stream,
		keys, (uint64_t)0u, key_count, weight_bf16, heads, output, (uint64_t)0u, key_pitch, head_pitch);
}

static inline SparkGpuError K3LatentRopeBroadcastLaunch(
	const uint8_t *keys, uint32_t key_count, uint32_t heads, uint8_t *output,
	uint64_t key_pitch, uint64_t head_pitch, uint64_t rope_offset, SparkGpuStream stream)
{
	if ( keys == 0 || output == 0 || heads == 0u || (uintptr_t)output % 4u != 0u || rope_offset % 2u != 0u ||
		head_pitch % 2u != 0u || key_pitch % 2u != 0u || head_pitch < rope_offset + 64u ||
		key_pitch < (uint64_t)(heads - 1u) * head_pitch + rope_offset + 64u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( key_count == 0u )
		return SPARK_GPU_SUCCESS;
	return K3Skl2_k3_latent_rope_broadcast_256(key_count, 1u, 1u, 0u, 1u, stream,
		keys, key_count, heads, output, key_pitch, head_pitch, rope_offset);
}

static inline SparkGpuError K3ExpandedGatherPrefillSourcesLaunchC(
	uint32_t slot_bytes, uint32_t page_slots,
	LmKvShardGatherView cache, uint32_t sources, uint64_t key_source_stride,
	const uint8_t *values, uint64_t value_source_stride, const uint16_t *query_bf16, uint32_t heads_per_rank,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position,
	float qk_scale, float *partials, uint64_t partial_source_stride, uint32_t rows, SparkGpuStream stream)
{
	K3_STATIC_ASSERT(sizeof(LmKvShardGatherView) == 88u && alignof(LmKvShardGatherView) == 8u, "expanded gather view ABI");
	if ( slot_bytes != 1152u || page_slots != 64u ||
		rows == 0u || heads_per_rank == 0u || (heads_per_rank % K3_EXPANDED_PREFILL_HEADS) != 0u || values == 0 ||
		query_bf16 == 0 || partials == 0 || row_position == 0 || cache.keys == 0 || cache.key_offset == 0 ||
		cache.key_context == 0 || SparkKvShardValid(cache.shard, page_slots) == 0u ||
		(cache.key_begin % K3_EXPANDED_PREFILL_TILE) != 0u || sources == 0u || sources > 65535u ||
		(uint64_t)cache.shard.rank + sources > cache.shard.degree ||
		(sources > 1u && (key_source_stride == 0u || value_source_stride == 0u ||
			partial_source_stride < (uint64_t)rows * heads_per_rank * 130u)) ||
		(key_source_stride % 16u) != 0u || (value_source_stride % 16u) != 0u || (partial_source_stride % 2u) != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return K3Skl2_k3_expanded_gather_prefill_256(
		(rows + K3_EXPANDED_PREFILL_ROWS - 1u) / K3_EXPANDED_PREFILL_ROWS, heads_per_rank / K3_EXPANDED_PREFILL_HEADS, sources,
		K3_EXPANDED_PREFILL_SHARED, 1u, stream, &cache, values, query_bf16, heads_per_rank,
		sequence_of_row, context_length, row_position, qk_scale, partials, rows,
		key_source_stride, value_source_stride, partial_source_stride);
}

static inline SparkGpuError K3ExpandedGatherPrefillLaunchC(
	uint32_t slot_bytes, uint32_t page_slots,
	LmKvShardGatherView cache, const uint8_t *values, const uint16_t *query_bf16, uint32_t heads_per_rank,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position,
	float qk_scale, float *partials, uint32_t rows, SparkGpuStream stream)
{
	return K3ExpandedGatherPrefillSourcesLaunchC(slot_bytes, page_slots, cache, 1u, 0u, values, 0u, query_bf16, heads_per_rank,
		sequence_of_row, context_length, row_position, qk_scale, partials, 0u, rows, stream);
}

static inline SparkGpuError K3AttentionBlockPartialLaunch(
	const uint16_t *query_bf16, uint32_t heads, const uint32_t *row_position, uint32_t rows,
	const uint16_t *slots, uint64_t slot_pitch, uint32_t key_first, uint32_t key_count,
	float qk_scale, float *send, uint64_t send_stride, SparkGpuStream stream)
{
	if ( rows == 0u || heads == 0u || query_bf16 == 0 || row_position == 0 || slots == 0 || send == 0 || key_count == 0u ||
		slot_pitch < (uint64_t)heads * 320u || send_stride < (uint64_t)rows * LmGqaShardRecordFloats(heads, 128u, 1u) )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return K3Skl2_k3_attn_block_partial_192_128_256(
		(rows + K3_ATTN_BLOCK_QUERIES - 1u) / K3_ATTN_BLOCK_QUERIES, heads, 1u, K3_ATTN_BLOCK_SHARED, 1u, stream,
		query_bf16, heads, row_position, rows, slots, slot_pitch, key_first, key_count, qk_scale, send);
}
