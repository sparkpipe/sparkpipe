#pragma once

#include <stdint.h>
#include "inference/kernels/norm_skl2.h"
#include "inference/kernels/formats/bf16.h"

#define LM_RMS_NORM_STAGED 32u
#define LM_MOE_FINALIZE_ADD_ELEMENTS 8u

#ifdef __cplusplus
#include <type_traits>

template<class Weight, bool ROUND_FIRST = false, bool Dependent = true>
static inline SparkGpuError LmFusedResidualRmsNorm(uint32_t rows, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *residual_bf16, const Weight *weight,
	uint16_t *residual_out_bf16, uint16_t *output_bf16, uint32_t dimension, uint32_t row_stride, float epsilon)
{
	const uint32_t id = std::is_same<Weight, float>::value
		? (ROUND_FIRST ? NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 : NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8)
		: (ROUND_FIRST ? NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8 : NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8);
	return LmNormSkl2Launch<Dependent>(id, dim3(rows, 1u, 1u), 256u, 0u, stream,
		input_bf16, residual_bf16, weight, residual_out_bf16, output_bf16, dimension, row_stride, epsilon);
}

template<bool Dependent = true>
static inline SparkGpuError LmBf16RmsNorm(uint32_t rows, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16,
	uint32_t dimension, uint32_t row_stride, float epsilon)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_bf16_rmsnorm_pdl_bf16x8, dim3(rows, 1u, 1u), 256u, 0u, stream,
		input_bf16, weight_bf16, output_bf16, dimension, row_stride, epsilon);
}

template<bool Dependent = true>
static inline SparkGpuError LmLayerNorm(uint32_t rows, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *weight_bf16, const uint16_t *bias_bf16,
	uint16_t *output_bf16, uint32_t dimension, uint32_t row_stride, float epsilon)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_layer_norm_bf16_pdl, dim3(rows, 1u, 1u), 256u, 0u, stream,
		input_bf16, weight_bf16, bias_bf16, output_bf16, dimension, row_stride, epsilon);
}

template<bool Dependent = true>
static inline SparkGpuError LmRmsNormSigmoidGate(uint32_t rows, uint32_t heads, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *gate_bf16, const float *weight_f32,
	uint16_t *output_bf16, uint32_t dimension, float epsilon)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_rms_norm_sigmoid_gate_f32_pdl, dim3(heads, rows, 1u), 256u, 0u, stream,
		input_bf16, gate_bf16, weight_f32, output_bf16, rows, heads, dimension, epsilon);
}

template<bool Dependent = true>
static inline SparkGpuError LmClampedUpGate(uint32_t rows, SparkGpuStream stream,
	const uint16_t *up_gate_bf16, uint16_t *output_bf16, uint32_t dimension, float limit)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_clamped_up_gate_pdl, dim3(rows, 1u, 1u), 256u, 0u, stream,
		up_gate_bf16, output_bf16, dimension, limit);
}

template<bool Dependent = true>
static inline SparkGpuError LmSituMul(uint32_t blocks, SparkGpuStream stream,
	const uint16_t *gate_up_bf16, uint16_t *output_bf16, uint32_t dimension, uint64_t output_pitch,
	float beta, float linear_beta, uint32_t row_groups)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_situ_mul_pdl, dim3(blocks, 1u, 1u), 256u, 0u, stream,
		gate_up_bf16, output_bf16, dimension, output_pitch, beta, linear_beta, row_groups);
}

template<bool Dependent = true>
static inline SparkGpuError LmOutputGate(uint32_t rows, SparkGpuStream stream,
	uint16_t *output_bf16, const uint16_t *gate_bf16, uint32_t dimension)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_output_gate_pdl_exact_bf16x8, dim3(rows, 1u, 1u), 256u, 0u, stream,
		output_bf16, gate_bf16, dimension);
}

template<bool Dependent = true>
static inline SparkGpuError LmSigmoidRows(uint32_t rows, SparkGpuStream stream,
	const uint16_t *logits_bf16, float *scores, uint32_t width)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_sigmoid_rows_pdl_bf16x8, dim3(rows, 1u, 1u), 256u, 0u, stream,
		logits_bf16, scores, width);
}

template<bool Dependent = true>
static inline SparkGpuError LmMoeFinalize(dim3 grid, SparkGpuStream stream,
	const uint16_t *packed_bf16, const uint32_t *packed_row_of_token_route, const float *route_weight,
	uint16_t *output_bf16, uint32_t tokens, uint32_t top_k, uint32_t dimension)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_moe_finalize_pdl, grid, 256u, 0u, stream,
		packed_bf16, packed_row_of_token_route, route_weight, output_bf16, tokens, top_k, dimension);
}

template<bool Dependent = true>
static inline SparkGpuError LmAddRows(dim3 grid, SparkGpuStream stream,
	const uint16_t *a_bf16, const uint16_t *b_bf16, uint16_t *out_bf16, uint32_t rows, uint32_t dimension)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_add_rows_pdl_bf16x8, grid, 256u, 0u, stream,
		a_bf16, b_bf16, out_bf16, rows, dimension);
}

template<bool Dependent = true>
static inline SparkGpuError LmCopyRows(dim3 grid, SparkGpuStream stream,
	const uint16_t *source_bf16, uint16_t *destination_bf16, uint32_t rows, uint32_t dimension)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_copy_rows_pdl_bf16x8, grid, 256u, 0u, stream,
		source_bf16, destination_bf16, rows, dimension);
}

template<bool Dependent = true>
static inline SparkGpuError LmRankMajorRows(dim3 grid, SparkGpuStream stream,
	const uint16_t *gathered_bf16, uint16_t *rows_bf16, uint32_t rows, uint32_t width, uint32_t ranks, uint32_t first_rank = 0u)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_rank_major_rows_pdl_bf16x8, grid, 256u, 0u, stream,
		gathered_bf16, rows_bf16, rows, width, ranks, first_rank);
}

template<bool Dependent = true>
static inline SparkGpuError LmSliceColumns(dim3 grid, SparkGpuStream stream,
	const uint16_t *source_bf16, uint16_t *target_bf16, uint32_t source_width, uint32_t offset, uint32_t width, uint32_t target_stride = 0u)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_slice_columns_pdl_bf16x8, grid, 256u, 0u, stream,
		source_bf16, target_bf16, source_width, offset, width, target_stride);
}

template<bool Dependent = true>
static inline SparkGpuError LmCopyRowsStrided(dim3 grid, SparkGpuStream stream,
	const uint16_t *source_bf16, uint16_t *destination_bf16, uint32_t rows, uint32_t dimension, uint64_t destination_stride)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_copy_rows_strided_pdl_bf16x8, grid, 256u, 0u, stream,
		source_bf16, destination_bf16, rows, dimension, destination_stride);
}

template<class T = uint16_t, bool Dependent = true>
static inline SparkGpuError LmScaleElements(uint32_t blocks, SparkGpuStream stream, T *values, uint64_t elements, float scale)
{
	const uint32_t id = std::is_same<T, float>::value ? NORMSKL2_lm_scale_elements_f32_pdl : NORMSKL2_lm_scale_elements_bf16_pdl;
	return LmNormSkl2Launch<Dependent>(id, dim3(blocks, 1u, 1u), 256u, 0u, stream, values, elements, scale);
}
#endif
