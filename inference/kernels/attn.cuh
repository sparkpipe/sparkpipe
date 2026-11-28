#pragma once

#include "inference/kernels/attn_split.h"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/shard_reduce.cuh"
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

static __device__ __forceinline__ void LmRopePair(float *low, float *high, float angle, float scale = 1.0f)
{
	const float c = SparkMathRopeCos(angle,scale),s = SparkMathRopeSin(angle,scale);
	const float a = *low,b = *high;
	*low = SparkMathRopeLow(a,b,c,s);
	*high = SparkMathRopeHigh(a,b,c,s);
}

enum LmRopePairing
{
	LM_ROPE_HALF_SPLIT = 0,
	LM_ROPE_INTERLEAVED = 1
};

enum LmRopeRounding
{
	LM_ROPE_FP32 = 0,
	LM_ROPE_ROUNDED_TERMS = 1,
	LM_ROPE_BF16_TRIG = 2
};

template<LmRopeRounding ROUNDING>
static __device__ __forceinline__ void LmRopePairRounded(float *low, float *high, float angle, float scale = 1.0f)
{
	if constexpr ( ROUNDING == LM_ROPE_ROUNDED_TERMS )
	{
		const float c = SparkMathRopeCos(angle,scale),s = SparkMathRopeSin(angle,scale),a = *low,b = *high;
		*low = SparkMathRopeRoundedTerm(a,-b,c,s);
		*high = SparkMathRopeRoundedTerm(b,a,c,s);
	}
	else if constexpr ( ROUNDING == LM_ROPE_BF16_TRIG )
	{
		const float c = SparkMathRoundBf16(SparkMathRopeCos(angle,scale)),s = SparkMathRoundBf16(SparkMathRopeSin(angle,scale)),a = *low,b = *high;
		*low = SparkMathRopeLow(a,b,c,s);
		*high = SparkMathRopeHigh(a,b,c,s);
	}
	else
		LmRopePair(low,high,angle,scale);
}

template<LmRopePairing PAIRING, LmRopeRounding ROUNDING = LM_ROPE_FP32>
static __device__ __forceinline__ void LmRopeRotate(uint16_t *rows_bf16, uint64_t base, uint32_t index, uint32_t half, float angle, float scale = 1.0f)
{
	float low,high;
	if constexpr ( PAIRING == LM_ROPE_INTERLEAVED )
	{
		if ( (((uintptr_t)(rows_bf16 + base)) & 3u) == 0u )
		{
			uint32_t *pair_ptr = (uint32_t *)(rows_bf16 + base) + index;
			const uint32_t packed = *pair_ptr;
			low = __uint_as_float(packed << 16u);
			high = __uint_as_float(packed & 0xffff0000u);
			LmRopePairRounded<ROUNDING>(&low,&high,angle,scale);
			*pair_ptr = (uint32_t)LmFloatToBf16(low) | ((uint32_t)LmFloatToBf16(high) << 16u);
			return;
		}
	}
	uint32_t low_offset = (PAIRING == LM_ROPE_INTERLEAVED) ? (index * 2u) : index;
	uint32_t high_offset = (PAIRING == LM_ROPE_INTERLEAVED) ? ((index * 2u) + 1u) : (half + index);
	low = LmBf16ToFloat(rows_bf16[base + low_offset]);
	high = LmBf16ToFloat(rows_bf16[base + high_offset]);
	LmRopePairRounded<ROUNDING>(&low,&high,angle,scale);
	rows_bf16[base + low_offset] = LmFloatToBf16(low);
	rows_bf16[base + high_offset] = LmFloatToBf16(high);
}

#if defined(__CUDACC__) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

template<uint32_t THREADS, LmRopePairing PAIRING = LM_ROPE_HALF_SPLIT, bool TABLE = false, LmRopeRounding ROUNDING = LM_ROPE_FP32>
static inline SparkGpuError LmRopeLaunch(
	uint16_t *rows_bf16,
	const uint32_t *positions,
	uint32_t rows,
	uint32_t row_stride,
	uint32_t rope_offset,
	uint32_t rope_dim,
	float theta,
	const float *inv_freq_table,
	SparkGpuStream stream)
{
	const uint32_t flags = (PAIRING == LM_ROPE_INTERLEAVED ? 1u : 0u) | (TABLE ? 2u : 0u) | ((uint32_t)ROUNDING << 2u);
	const float log2_theta = TABLE ? 0.0f : log2f(theta);
	const float neg2_over_dim = rope_dim != 0u ? (-2.0f / (float)rope_dim) : 0.0f;
	(void)THREADS;
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_rope_row_256, dim3(rows, 1u, 1u), 256u, 0u, stream,
		rows_bf16, positions, row_stride, rope_offset, rope_dim, log2_theta, neg2_over_dim, inv_freq_table, flags);
}

template<class Geometry, uint32_t THREADS, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmAttentionDecodeLaunch(
	const uint16_t *query_bf16,
	LmKvView cache,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	uint32_t heads,
	float qk_scale,
	uint16_t *output_bf16,
	uint32_t rows,
	const uint32_t *row_position,
	const uint32_t *fork_positions,
	const uint32_t *slot_offsets,
	SparkGpuStream stream)
{
	static_assert(LATENT == 512u && ROPE == 64u, "shared decode attention serves 512+64 latent+rope");
	struct LmAttnSingleView
	{
		LmKvView pages;
		uint32_t degree;
		uint32_t rank;
		uint32_t grain;
	};
	const LmAttnSingleView single = { cache, 1u, 0u, 1u };
	(void)THREADS;
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_decode_256, dim3(rows, heads, 1u), 256u, 0u, stream,
		query_bf16, single, sequence_of_row, context_length, selected_positions, selected_count, heads, qk_scale,
		output_bf16, row_position, fork_positions, slot_offsets, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
}
#endif
