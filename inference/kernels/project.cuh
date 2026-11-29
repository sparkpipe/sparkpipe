#pragma once

#include "inference/kernels/dependent_launch.cuh"
#include "runtime/gemm.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/attn.cuh"
#include "inference/kernels/rows_tile.cuh"
#include <math.h>
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

struct LmQkvLayout
{
	uint32_t query_dimension;
	uint32_t key_dimension;
	uint32_t value_dimension;
	uint32_t rope_dimension;
	uint32_t head_dimension;
};

#define LM_PER_HEAD_SPLIT_OUTPUTS 16u

static inline SparkGpuError LmSplit2RowsLaunch(const uint16_t *fused_bf16, uint16_t *first_bf16, uint16_t *second_bf16, uint32_t rows, uint32_t first_width, uint32_t second_width, SparkGpuStream stream)
{
	if ( rows == 0u )
		return SPARK_GPU_SUCCESS;
	const uint32_t w2 = second_width != 0u ? second_width : first_width;
	return LmLinearSkl2Launch(LINEARSKL2_std_proj_split2_256, rows, 256u, stream,
		fused_bf16, first_bf16, second_bf16, rows, first_width, w2);
}

static inline SparkGpuError LmSplitQkvbLaunch(const uint16_t *qkvb_bf16, uint16_t *query_bf16, uint16_t *key_bf16, uint16_t *value_bf16, uint16_t *beta_bf16, uint32_t rows, uint32_t qk_dim, uint32_t v_dim, uint32_t heads, uint32_t fused_rows, SparkGpuStream stream)
{
	if ( rows == 0u )
		return SPARK_GPU_SUCCESS;
	return LmLinearSkl2Launch(LINEARSKL2_std_proj_split_qkvb_256, rows, 256u, stream,
		qkvb_bf16, query_bf16, key_bf16, value_bf16, beta_bf16,
		rows, qk_dim, v_dim, heads, fused_rows);
}

template<LmRopePairing PAIRING = LM_ROPE_HALF_SPLIT, LmRopeRounding ROUNDING = LM_ROPE_FP32>
static inline SparkGpuError LmRopePerHeadLaunch(uint16_t *rows_bf16, const uint32_t *positions, uint32_t heads, uint32_t head_dimension, uint32_t rope_dimension, float theta, const float *inv_freq_table, float attention_scale, uint32_t rope_offset, uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u || heads == 0u )
		return SPARK_GPU_SUCCESS;
	const uint32_t off = rope_offset == 0xffffffffu ? (head_dimension - rope_dimension) : rope_offset;
	const uint32_t id = PAIRING == LM_ROPE_INTERLEAVED
		? (ROUNDING == LM_ROPE_ROUNDED_TERMS ? LINEARSKL2_std_proj_rope_inter_rt_256 : LINEARSKL2_std_proj_rope_inter_fp32_256)
		: (ROUNDING == LM_ROPE_ROUNDED_TERMS ? LINEARSKL2_std_proj_rope_half_rt_256 : LINEARSKL2_std_proj_rope_half_fp32_256);
	return LmLinearSkl2Launch(id, dim3(rows, heads, 1u), 256u, stream,
		(const uint16_t *)rows_bf16, rows_bf16, positions, inv_freq_table,
		heads, head_dimension, off, head_dimension, off, rope_dimension,
		log2f(theta), 2.0f / (float)rope_dimension, attention_scale);
}

template<LmRopePairing PAIRING = LM_ROPE_HALF_SPLIT, bool TABLE = false, LmRopeRounding ROUNDING = LM_ROPE_FP32>
static inline SparkGpuError LmExtractRopePerHeadLaunch(
	const uint16_t *input_bf16, uint16_t *output_bf16, const uint32_t *positions,
	uint32_t heads, uint32_t input_head_dimension, uint32_t input_offset, uint32_t rope_dimension,
	float theta, const float *inv_freq_table, uint32_t output_head_stride, uint32_t output_offset,
	uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u || heads == 0u )
		return SPARK_GPU_SUCCESS;
	const uint32_t out_stride = output_head_stride != 0u ? output_head_stride : rope_dimension;
	const float *tbl = TABLE ? inv_freq_table : (const float *)0;
	const uint32_t id = PAIRING == LM_ROPE_INTERLEAVED
		? (ROUNDING == LM_ROPE_ROUNDED_TERMS ? LINEARSKL2_std_proj_rope_inter_rt_256 : LINEARSKL2_std_proj_rope_inter_fp32_256)
		: (ROUNDING == LM_ROPE_ROUNDED_TERMS ? LINEARSKL2_std_proj_rope_half_rt_256 : LINEARSKL2_std_proj_rope_half_fp32_256);
	return LmLinearSkl2Launch(id, dim3(rows, heads, 1u), 256u, stream,
		input_bf16, output_bf16, positions, tbl,
		heads, input_head_dimension, input_offset, out_stride, output_offset, rope_dimension,
		log2f(theta), 2.0f / (float)rope_dimension, 1.0f);
}

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u, uint32_t OUT_HEAD_STRIDE = OUT_DIM>
static inline SparkGpuError LmPerHeadProjectRowsLaunch(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	static_assert(INPUT_OFFSET + IN_DIM <= INPUT_HEAD_DIM, "per-head input slice exceeds its source head");
	if ( rows == 0u || heads == 0u )
		return SPARK_GPU_SUCCESS;
	return LmLinearSkl2Launch(LINEARSKL2_std_proj_head_gemv_128,
		dim3((OUT_DIM + 15u) / 16u, heads, (rows + 7u) / 8u), 128u, stream,
		input_bf16, weight_bf16, output_bf16, heads, rows, IN_DIM, OUT_DIM, INPUT_HEAD_DIM, INPUT_OFFSET, OUT_HEAD_STRIDE);
}

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u>
static inline SparkGpuError LmPerHeadProjectSplitLaunch(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	return LmPerHeadProjectRowsLaunch<THREADS, IN_DIM, OUT_DIM, INPUT_HEAD_DIM, INPUT_OFFSET, OUT_DIM>(
		input_bf16, weight_bf16, output_bf16, heads, rows, stream);
}
