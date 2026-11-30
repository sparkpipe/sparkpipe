#pragma once

#include "inference/kernels/attn_split.h"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/norm.cuh"
#include <math.h>
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

#define LM_LATENT_ATTN_SPLIT_MAX_PARTITIONS 16u
#define LM_LATENT_ATTN_SPLIT_CTAS_PER_SM 4u
#define LM_LATENT_ATTN_SPLIT_BLOCK_FLOATS(l) ((l) + 2u)
#define LM_LATENT_ATTN_SPLIT_GROUP 16u
#define LM_LATENT_ATTN_SPLIT_VALUES(width, threads) (((width) + (threads) - 1u) / (threads))
#define LM_LATENT_HEADS_WARPS 8u
#define LM_LATENT_HEADS_THREADS (LM_LATENT_HEADS_WARPS * 32u)
#define LM_LATENT_HEADS_UNROLL 2u

typedef enum LmRopePairing
{
	LM_ROPE_HALF_SPLIT = 0,
	LM_ROPE_INTERLEAVED = 1
} LmRopePairing;

typedef enum LmRopeRounding
{
	LM_ROPE_FP32 = 0,
	LM_ROPE_ROUNDED_TERMS = 1,
	LM_ROPE_BF16_TRIG = 2
} LmRopeRounding;

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmRopeLaunchC(
	LmRopePairing pairing, uint32_t use_table, LmRopeRounding rounding,
	uint16_t *rows_bf16, const uint32_t *positions, uint32_t rows, uint32_t row_stride,
	uint32_t rope_offset, uint32_t rope_dim, float theta, const float *inv_freq_table, SparkGpuStream stream)
{
	const uint32_t flags = (pairing == LM_ROPE_INTERLEAVED ? 1u : 0u) | (use_table != 0u ? 2u : 0u) | ((uint32_t)rounding << 2u);
	const float log2_theta = use_table != 0u ? 0.0f : log2f(theta);
	const float neg2_over_dim = rope_dim != 0u ? (-2.0f / (float)rope_dim) : 0.0f;
	return AttnSharedSkl2_sh_attn_rope_row_256(rows, 1u, 1u, 0u, 1u, stream,
		rows_bf16, positions, row_stride, rope_offset, rope_dim, log2_theta, neg2_over_dim, inv_freq_table, flags);
}

static inline SparkGpuError LmAttentionDecodeLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes,
	const uint16_t *query_bf16, LmKvView cache, const uint32_t *sequence_of_row, const uint32_t *context_length,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t heads, float qk_scale,
	uint16_t *output_bf16, uint32_t rows, const uint32_t *row_position, const uint32_t *fork_positions,
	const uint32_t *slot_offsets, SparkGpuStream stream)
{
	struct { LmKvView pages; uint32_t degree; uint32_t rank; uint32_t grain; } single = { cache, 1u, 0u, 1u };
	return AttnSharedSkl2_sh_attn_decode_256(rows, heads, 1u, 0u, 1u, stream,
		query_bf16, &single, sequence_of_row, context_length, selected_positions, selected_count, heads, qk_scale,
		output_bf16, row_position, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes);
}

#ifdef __cplusplus
template<uint32_t THREADS, LmRopePairing PAIRING = LM_ROPE_HALF_SPLIT, bool TABLE = false, LmRopeRounding ROUNDING = LM_ROPE_FP32>
static inline SparkGpuError LmRopeLaunch(
	uint16_t *rows_bf16, const uint32_t *positions, uint32_t rows, uint32_t row_stride,
	uint32_t rope_offset, uint32_t rope_dim, float theta, const float *inv_freq_table, SparkGpuStream stream)
{
	(void)THREADS;
	return LmRopeLaunchC(PAIRING, TABLE ? 1u : 0u, ROUNDING, rows_bf16, positions, rows, row_stride, rope_offset, rope_dim, theta, inv_freq_table, stream);
}

template<class Geometry, uint32_t THREADS, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmAttentionDecodeLaunch(
	const uint16_t *query_bf16, LmKvView cache, const uint32_t *sequence_of_row, const uint32_t *context_length,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t heads, float qk_scale,
	uint16_t *output_bf16, uint32_t rows, const uint32_t *row_position, const uint32_t *fork_positions,
	const uint32_t *slot_offsets, SparkGpuStream stream)
{
	static_assert(LATENT == 512u && ROPE == 64u, "shared decode attention serves 512+64 latent+rope");
	(void)THREADS;
	return LmAttentionDecodeLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes,
		query_bf16, cache, sequence_of_row, context_length, selected_positions, selected_count, heads, qk_scale,
		output_bf16, rows, row_position, fork_positions, slot_offsets, stream);
}
#endif
#endif
