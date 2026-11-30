#pragma once
#include "runtime/gemm.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/attn.cuh"
#include <math.h>
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

typedef struct LmQkvLayout
{
	uint32_t query_dimension;
	uint32_t key_dimension;
	uint32_t value_dimension;
	uint32_t rope_dimension;
	uint32_t head_dimension;
} LmQkvLayout;

#define LM_PER_HEAD_SPLIT_OUTPUTS 16u

static inline SparkGpuError LmSplit2RowsLaunch(const uint16_t *fused_bf16, uint16_t *first_bf16, uint16_t *second_bf16, uint32_t rows, uint32_t first_width, uint32_t second_width, SparkGpuStream stream)
{
	if ( rows == 0u )
		return SPARK_GPU_SUCCESS;
#if !defined(LM_HOST_CUDA_PRELUDE)
	const uint32_t w2 = second_width != 0u ? second_width : first_width;
	return LinearSkl2_std_proj_split2_256(rows, 1u, 1u, 0u, 1u, stream,
		fused_bf16, first_bf16, second_bf16, rows, first_width, w2);
#else
	(void)fused_bf16; (void)first_bf16; (void)second_bf16; (void)first_width; (void)second_width; (void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline SparkGpuError LmSplitQkvbLaunch(const uint16_t *qkvb_bf16, uint16_t *query_bf16, uint16_t *key_bf16, uint16_t *value_bf16, uint16_t *beta_bf16, uint32_t rows, uint32_t qk_dim, uint32_t v_dim, uint32_t heads, uint32_t fused_rows, SparkGpuStream stream)
{
	if ( rows == 0u )
		return SPARK_GPU_SUCCESS;
#if !defined(LM_HOST_CUDA_PRELUDE)
	return LinearSkl2_std_proj_split_qkvb_256(rows, 1u, 1u, 0u, 1u, stream,
		qkvb_bf16, query_bf16, key_bf16, value_bf16, beta_bf16,
		rows, qk_dim, v_dim, heads, fused_rows);
#else
	(void)qkvb_bf16; (void)query_bf16; (void)key_bf16; (void)value_bf16; (void)beta_bf16;
	(void)qk_dim; (void)v_dim; (void)heads; (void)fused_rows; (void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline SparkGpuError LmRopePerHeadDispatchC(
	LmRopePairing pairing, LmRopeRounding rounding,
	const uint16_t *in_bf16, uint16_t *out_bf16, const uint32_t *positions, const float *inv_freq_table,
	uint32_t heads, uint32_t in_hd, uint32_t in_off, uint32_t out_hd, uint32_t out_off, uint32_t rope_dim,
	float theta, float scale, uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u || heads == 0u )
		return SPARK_GPU_SUCCESS;
#if !defined(LM_HOST_CUDA_PRELUDE)
	const float l2t = log2f(theta), inv = 2.0f / (float)rope_dim;
	if ( pairing == LM_ROPE_INTERLEAVED )
		return rounding == LM_ROPE_ROUNDED_TERMS
			? LinearSkl2_std_proj_rope_inter_rt_256(rows, heads, 1u, 0u, 1u, stream, in_bf16, out_bf16, positions, inv_freq_table, heads, in_hd, in_off, out_hd, out_off, rope_dim, l2t, inv, scale)
			: LinearSkl2_std_proj_rope_inter_fp32_256(rows, heads, 1u, 0u, 1u, stream, in_bf16, out_bf16, positions, inv_freq_table, heads, in_hd, in_off, out_hd, out_off, rope_dim, l2t, inv, scale);
	return rounding == LM_ROPE_ROUNDED_TERMS
		? LinearSkl2_std_proj_rope_half_rt_256(rows, heads, 1u, 0u, 1u, stream, in_bf16, out_bf16, positions, inv_freq_table, heads, in_hd, in_off, out_hd, out_off, rope_dim, l2t, inv, scale)
		: LinearSkl2_std_proj_rope_half_fp32_256(rows, heads, 1u, 0u, 1u, stream, in_bf16, out_bf16, positions, inv_freq_table, heads, in_hd, in_off, out_hd, out_off, rope_dim, l2t, inv, scale);
#else
	(void)pairing; (void)rounding; (void)in_bf16; (void)out_bf16; (void)positions; (void)inv_freq_table;
	(void)in_hd; (void)in_off; (void)out_hd; (void)out_off; (void)rope_dim; (void)theta; (void)scale; (void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline SparkGpuError LmRopePerHeadLaunchC(LmRopePairing pairing, LmRopeRounding rounding, uint16_t *rows_bf16, const uint32_t *positions, uint32_t heads, uint32_t head_dimension, uint32_t rope_dimension, float theta, const float *inv_freq_table, float attention_scale, uint32_t rope_offset, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t off = rope_offset == 0xffffffffu ? (head_dimension - rope_dimension) : rope_offset;
	return LmRopePerHeadDispatchC(pairing, rounding, rows_bf16, rows_bf16, positions, inv_freq_table, heads, head_dimension, off, head_dimension, off, rope_dimension, theta, attention_scale, rows, stream);
}

static inline SparkGpuError LmExtractRopePerHeadLaunchC(
	LmRopePairing pairing, uint32_t use_table, LmRopeRounding rounding,
	const uint16_t *input_bf16, uint16_t *output_bf16, const uint32_t *positions,
	uint32_t heads, uint32_t input_head_dimension, uint32_t input_offset, uint32_t rope_dimension,
	float theta, const float *inv_freq_table, uint32_t output_head_stride, uint32_t output_offset,
	uint32_t rows, SparkGpuStream stream)
{
	const uint32_t out_stride = output_head_stride != 0u ? output_head_stride : rope_dimension;
	return LmRopePerHeadDispatchC(pairing, rounding, input_bf16, output_bf16, positions, use_table != 0u ? inv_freq_table : (const float *)0,
		heads, input_head_dimension, input_offset, out_stride, output_offset, rope_dimension, theta, 1.0f, rows, stream);
}

static inline SparkGpuError LmPerHeadProjectRowsLaunchC(uint32_t in_dim, uint32_t out_dim, uint32_t input_head_dim, uint32_t input_offset, uint32_t out_head_stride, const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u || heads == 0u )
		return SPARK_GPU_SUCCESS;
#if !defined(LM_HOST_CUDA_PRELUDE)
	return LinearSkl2_std_proj_head_gemv_128((out_dim + 15u) / 16u, heads, (rows + 7u) / 8u, 0u, 1u, stream,
		input_bf16, weight_bf16, output_bf16, heads, rows, in_dim, out_dim, input_head_dim, input_offset, out_head_stride);
#else
	(void)in_dim; (void)out_dim; (void)input_head_dim; (void)input_offset; (void)out_head_stride;
	(void)input_bf16; (void)weight_bf16; (void)output_bf16; (void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#ifdef __cplusplus
template<LmRopePairing PAIRING = LM_ROPE_HALF_SPLIT, LmRopeRounding ROUNDING = LM_ROPE_FP32>
static inline SparkGpuError LmRopePerHeadLaunch(uint16_t *rows_bf16, const uint32_t *positions, uint32_t heads, uint32_t head_dimension, uint32_t rope_dimension, float theta, const float *inv_freq_table, float attention_scale, uint32_t rope_offset, uint32_t rows, SparkGpuStream stream)
{
	return LmRopePerHeadLaunchC(PAIRING, ROUNDING, rows_bf16, positions, heads, head_dimension, rope_dimension, theta, inv_freq_table, attention_scale, rope_offset, rows, stream);
}

template<LmRopePairing PAIRING = LM_ROPE_HALF_SPLIT, bool TABLE = false, LmRopeRounding ROUNDING = LM_ROPE_FP32>
static inline SparkGpuError LmExtractRopePerHeadLaunch(
	const uint16_t *input_bf16, uint16_t *output_bf16, const uint32_t *positions,
	uint32_t heads, uint32_t input_head_dimension, uint32_t input_offset, uint32_t rope_dimension,
	float theta, const float *inv_freq_table, uint32_t output_head_stride, uint32_t output_offset,
	uint32_t rows, SparkGpuStream stream)
{
	return LmExtractRopePerHeadLaunchC(PAIRING, TABLE ? 1u : 0u, ROUNDING, input_bf16, output_bf16, positions,
		heads, input_head_dimension, input_offset, rope_dimension, theta, inv_freq_table, output_head_stride, output_offset, rows, stream);
}

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u, uint32_t OUT_HEAD_STRIDE = OUT_DIM>
static inline SparkGpuError LmPerHeadProjectRowsLaunch(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	static_assert(INPUT_OFFSET + IN_DIM <= INPUT_HEAD_DIM, "per-head input slice exceeds its source head");
	(void)THREADS;
	return LmPerHeadProjectRowsLaunchC(IN_DIM, OUT_DIM, INPUT_HEAD_DIM, INPUT_OFFSET, OUT_HEAD_STRIDE, input_bf16, weight_bf16, output_bf16, heads, rows, stream);
}

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u>
static inline SparkGpuError LmPerHeadProjectSplitLaunch(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	return LmPerHeadProjectRowsLaunchC(IN_DIM, OUT_DIM, INPUT_HEAD_DIM, INPUT_OFFSET, OUT_DIM, input_bf16, weight_bf16, output_bf16, heads, rows, stream);
}
#endif
