#pragma once

#include <cmath>
#include <stdint.h>
#include <vector>
#include "inference/kernels/dtype.cuh"
#include "inference/kernels/kernel_math.h"
#include "sparkpipe/spark_gpu.h"

enum NormSkl2Id
{
	NORMSKL2_rmsnorm_bf16_vec16 = 0,
	NORMSKL2_fused_residual_rmsnorm_bf16x8 = 1,
	NORMSKL2_rmsnorm_rope_fp8_bf16 = 2,
	NORMSKL2_lm_silu_mul_pdl_bf16x8 = 3,
	NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8 = 4,
	NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 = 5,
	NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8 = 6,
	NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8 = 7,
	NORMSKL2_bf16_rmsnorm_pdl_bf16x8 = 8,
	NORMSKL2_head_rmsnorm_f32_pdl_bf16 = 9,
	NORMSKL2_head_rmsnorm_bf16_pdl_bf16 = 10,
	NORMSKL2_lm_rms_norm_sigmoid_gate_f32_pdl = 11,
	NORMSKL2_add_elements_pdl_exact_bf16x8 = 12,
	NORMSKL2_lm_widen_bf16_to_f32_pdl = 13,
	NORMSKL2_lm_scale_elements_bf16_pdl = 14,
	NORMSKL2_lm_scale_elements_f32_pdl = 15,
	NORMSKL2_lm_output_gate_pdl_exact_bf16x8 = 16,
	NORMSKL2_lm_sigmoid_rows_pdl_bf16x8 = 17,
	NORMSKL2_lm_add_rows_pdl_bf16x8 = 18,
	NORMSKL2_lm_copy_rows_pdl_bf16x8 = 19,
	NORMSKL2_lm_add_rows_strided_pdl_bf16x8 = 20,
	NORMSKL2_lm_copy_rows_strided_pdl_bf16x8 = 21,
	NORMSKL2_lm_gather_rows_pdl_bf16x8 = 22,
	NORMSKL2_lm_scatter_rows_pdl_bf16x8 = 23,
	NORMSKL2_lm_slice_columns_pdl_bf16x8 = 24,
	NORMSKL2_lm_clamped_up_gate_pdl = 25,
	NORMSKL2_lm_situ_mul_pdl = 26,
	NORMSKL2_lm_head_sigmoid_gate_pdl = 27,
	NORMSKL2_head_candidate_256_1024_pdl_bf16 = 28,
	NORMSKL2_head_logits_rows_pdl_bf16 = 29,
	NORMSKL2_head_commit_argmax_pdl_f32 = 30,
	NORMSKL2_head_softmax_pdl_f32 = 31,
	NORMSKL2_draft_ds41_hc_post_256 = 32,
	NORMSKL2_hc_mix_dot_128 = 33,
	NORMSKL2_hc_mix_row_256 = 34,
	NORMSKL2_hc_sinkhorn_partial_4_256 = 35,
	NORMSKL2_hc_sinkhorn_row_4_32 = 36,
	NORMSKL2_hc_collapse_4_256 = 37,
	NORMSKL2_hc_post_bf16_4_256 = 38,
	NORMSKL2_lm_concat_rows_pdl_bf16x8 = 39,
	NORMSKL2_lm_rank_major_rows_pdl_bf16x8 = 40,
	NORMSKL2_lm_layer_norm_bf16_pdl = 41,
	NORMSKL2_lm_low_rank_gate_down_pdl = 42,
	NORMSKL2_lm_low_rank_gate_apply_pdl = 43,
	NORMSKL2_lm_moe_finalize_pdl = 44,
	NORMSKL2_lm_stream_mean_rows_pdl = 45,
	NORMSKL2_COUNT = 46
};
#define LM_HAS_NORMSKL2 1

template<bool Dependent = true, class Weight>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *residual_bf16, const Weight *weight,
	uint16_t *residual_out_bf16, uint16_t *output_bf16, uint32_t dimension, uint32_t row_stride, float epsilon)
{
	(void)block; (void)shared; (void)stream;
	const bool round_first = (id == NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 || id == NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8);
	std::vector<float> vals(dimension);
	for (uint32_t row = 0u; row < grid.x; ++row)
	{
		const uint64_t base = (uint64_t)row * row_stride;
		float sum_sq = 0.0f;
		for (uint32_t i = 0u; i < dimension; ++i)
		{
			float v = LmBf16ToFloat(input_bf16[base + i]);
			if ( residual_bf16 != 0 )
				v = LmBf16ToFloat(LmFloatToBf16(v + LmBf16ToFloat(residual_bf16[base + i])));
			if ( residual_out_bf16 != 0 )
				residual_out_bf16[base + i] = LmFloatToBf16(v);
			vals[i] = v;
			sum_sq += v * v;
		}
		const float scale = SparkMathRmsScale(sum_sq, (float)dimension, epsilon);
		for (uint32_t i = 0u; i < dimension; ++i)
		{
			const float w = LmScalarToFloat(weight[i]);
			const float out = round_first ? SparkMathNormGainRounded(vals[i] * scale, w) : (vals[i] * scale * w);
			output_bf16[base + i] = LmFloatToBf16(out);
		}
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16,
	uint32_t dimension, uint32_t row_stride, float epsilon)
{
	(void)id; (void)block; (void)shared; (void)stream;
	std::vector<float> vals(dimension);
	for (uint32_t row = 0u; row < grid.x; ++row)
	{
		const uint64_t base = (uint64_t)row * row_stride;
		float sum_sq = 0.0f;
		for (uint32_t i = 0u; i < dimension; ++i)
		{
			const float v = LmBf16ToFloat(input_bf16[base + i]);
			vals[i] = v;
			sum_sq += v * v;
		}
		const float scale = SparkMathRmsScale(sum_sq, (float)dimension, epsilon);
		for (uint32_t i = 0u; i < dimension; ++i)
			output_bf16[base + i] = LmFloatToBf16(SparkMathNormGainRounded(vals[i] * scale, LmBf16ToFloat(weight_bf16[i])));
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *weight_bf16, const uint16_t *bias_bf16, uint16_t *output_bf16,
	uint32_t dimension, uint32_t row_stride, float epsilon)
{
	(void)id; (void)block; (void)shared; (void)stream;
	std::vector<float> vals(dimension);
	for (uint32_t row = 0u; row < grid.x; ++row)
	{
		const uint64_t base = (uint64_t)row * row_stride;
		float sum = 0.0f, sum_sq = 0.0f;
		for (uint32_t i = 0u; i < dimension; ++i)
		{
			const float v = LmBf16ToFloat(input_bf16[base + i]);
			vals[i] = v;
			sum += v;
			sum_sq += v * v;
		}
		const float mean = sum / (float)dimension;
		const float inv = 1.0f / sqrtf(fmaxf(sum_sq / (float)dimension - mean * mean, 0.0f) + epsilon);
		for (uint32_t i = 0u; i < dimension; ++i)
			output_bf16[base + i] = LmFloatToBf16((vals[i] - mean) * inv * LmBf16ToFloat(weight_bf16[i]) + LmBf16ToFloat(bias_bf16[i]));
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *gate_up_bf16, uint16_t *output_bf16, uint32_t dimension, uint8_t gate_first)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.x; ++row)
	{
		const uint16_t *base = gate_up_bf16 + (uint64_t)row * 2u * dimension;
		const uint16_t *gp = gate_first != 0u ? base : (base + dimension);
		const uint16_t *up = gate_first != 0u ? (base + dimension) : base;
		for (uint32_t i = 0u; i < dimension; ++i)
			output_bf16[(uint64_t)row * dimension + i] = LmFloatToBf16(SparkMathSilu(LmBf16ToFloat(gp[i])) * LmBf16ToFloat(up[i]));
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true, class Weight>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *input_bf16, const Weight *weight, uint16_t *output_bf16,
	uint32_t rows, uint32_t heads, uint32_t head_dimension, float epsilon, float head_multiply)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	std::vector<float> vals(head_dimension);
	for (uint32_t row = 0u; row < rows; ++row)
		for (uint32_t head = 0u; head < heads; ++head)
		{
			const uint64_t base = ((uint64_t)row * heads + head) * head_dimension;
			float sum_sq = 0.0f;
			for (uint32_t i = 0u; i < head_dimension; ++i) { vals[i] = LmBf16ToFloat(input_bf16[base + i]); sum_sq += vals[i] * vals[i]; }
			const float scale = SparkMathRmsScale(sum_sq, (float)head_dimension, epsilon);
			for (uint32_t i = 0u; i < head_dimension; ++i)
			{
				float x = vals[i] * scale;
				if ( weight != 0 ) x *= LmScalarToFloat(weight[i]);
				output_bf16[base + i] = LmFloatToBf16(LmBf16ToFloat(LmFloatToBf16(x)) * head_multiply);
			}
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *gate_bf16, const float *weight_f32, uint16_t *output_bf16,
	uint32_t rows, uint32_t heads, uint32_t dimension, float epsilon)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	std::vector<float> vals(dimension);
	for (uint32_t row = 0u; row < rows; ++row)
		for (uint32_t head = 0u; head < heads; ++head)
		{
			const uint64_t base = ((uint64_t)row * heads + head) * dimension;
			float sum_sq = 0.0f;
			for (uint32_t i = 0u; i < dimension; ++i) { vals[i] = LmBf16ToFloat(input_bf16[base + i]); sum_sq += vals[i] * vals[i]; }
			const float scale = SparkMathRmsScale(sum_sq, (float)dimension, epsilon);
			for (uint32_t i = 0u; i < dimension; ++i)
				output_bf16[base + i] = LmFloatToBf16(vals[i] * scale * weight_f32[i] * SparkMathSigmoid(LmBf16ToFloat(gate_bf16[base + i])));
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *up_gate_bf16, uint16_t *output_bf16, uint32_t dimension, float limit)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.x; ++row)
	{
		const uint16_t *up = up_gate_bf16 + (uint64_t)row * 2u * dimension;
		const uint16_t *gp = up + dimension;
		for (uint32_t i = 0u; i < dimension; ++i)
		{
			const float g = fminf(LmBf16ToFloat(gp[i]), limit);
			const float u = fmaxf(-limit, fminf(LmBf16ToFloat(up[i]), limit));
			output_bf16[(uint64_t)row * dimension + i] = LmFloatToBf16(SparkMathSilu(g) * u);
		}
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *gate_up_bf16, uint16_t *output_bf16, uint32_t dimension, uint64_t output_pitch,
	float beta, float linear_beta, uint32_t row_groups)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t bx = 0u; bx < grid.x; ++bx)
	{
		const uint16_t *gp = gate_up_bf16 + (uint64_t)bx * 2u * dimension;
		const uint16_t *up = gp + dimension;
		uint16_t *dst = output_bf16 + (uint64_t)(bx / row_groups) * output_pitch + (uint64_t)(bx % row_groups) * dimension;
		for (uint32_t i = 0u; i < dimension; ++i)
			dst[i] = LmFloatToBf16(SparkMathSitu(LmBf16ToFloat(gp[i]), LmBf16ToFloat(up[i]), beta, linear_beta));
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint16_t *heads_bf16, const uint16_t *gate_bf16, uint32_t head_dimension, uint32_t heads, uint32_t gate_head_stride, uint32_t gate_offset)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.x; ++row)
		for (uint32_t h = 0u; h < heads; ++h)
		{
			const uint64_t pair = (uint64_t)row * heads + h;
			for (uint32_t i = 0u; i < head_dimension; ++i)
			{
				const float v = LmBf16ToFloat(heads_bf16[pair * head_dimension + i]);
				const float g = LmBf16ToFloat(gate_bf16[pair * gate_head_stride + gate_offset + i]);
				heads_bf16[pair * head_dimension + i] = LmFloatToBf16(v * SparkMathSigmoid(g));
			}
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *rows_bf16, const uint16_t *down_bf16, float *bottleneck, uint32_t dimension, uint32_t rank_dim)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.y; ++row)
		for (uint32_t rk = 0u; rk < rank_dim; ++rk)
		{
			float tot = 0.0f;
			for (uint32_t i = 0u; i < dimension; ++i)
				tot += LmBf16ToFloat(rows_bf16[(uint64_t)row * dimension + i]) * LmBf16ToFloat(down_bf16[(uint64_t)rk * dimension + i]);
			bottleneck[(uint64_t)row * rank_dim + rk] = LmBf16ToFloat(LmFloatToBf16(SparkMathSilu(LmBf16ToFloat(LmFloatToBf16(tot)))));
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint16_t *rows_bf16, const float *bottleneck, const uint16_t *up_bf16, uint32_t dimension, uint32_t rank_dim)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.y; ++row)
		for (uint32_t i = 0u; i < dimension; ++i)
		{
			float g = 0.0f;
			for (uint32_t rk = 0u; rk < rank_dim; ++rk)
				g += bottleneck[(uint64_t)row * rank_dim + rk] * LmBf16ToFloat(up_bf16[(uint64_t)i * rank_dim + rk]);
			const float v = LmBf16ToFloat(rows_bf16[(uint64_t)row * dimension + i]);
			rows_bf16[(uint64_t)row * dimension + i] = LmFloatToBf16(v * SparkMathSigmoid(LmBf16ToFloat(LmFloatToBf16(g))));
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint16_t *output_bf16, const uint16_t *gate_bf16, uint32_t dimension)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.x; ++row)
		for (uint32_t i = 0u; i < dimension; ++i)
		{
			const uint64_t at = (uint64_t)row * dimension + i;
			output_bf16[at] = LmFloatToBf16(LmBf16ToFloat(output_bf16[at]) * SparkMathSigmoid(LmBf16ToFloat(gate_bf16[at])));
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *logits_bf16, float *scores, uint32_t width)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.x; ++row)
		for (uint32_t i = 0u; i < width; ++i)
			scores[(uint64_t)row * width + i] = SparkMathSigmoid(LmBf16ToFloat(logits_bf16[(uint64_t)row * width + i]));
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *packed_bf16, const uint32_t *packed_row_map, const float *route_weight,
	uint16_t *output_bf16, uint32_t tokens, uint32_t top_k, uint32_t dimension)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t tok = 0u; tok < tokens; ++tok)
		for (uint32_t i = 0u; i < dimension; ++i)
		{
			float tot = 0.0f;
			for (uint32_t rt = 0u; rt < top_k; ++rt)
			{
				const uint32_t sl = tok * top_k + rt;
				tot += LmBf16ToFloat(packed_bf16[(uint64_t)packed_row_map[sl] * dimension + i]) * route_weight[sl];
			}
			output_bf16[(uint64_t)tok * dimension + i] = LmFloatToBf16(tot);
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *a_bf16, const uint16_t *b_bf16, uint16_t *out_bf16, uint32_t rows, uint32_t dimension)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint64_t i = 0u; i < (uint64_t)rows * dimension; ++i)
		out_bf16[i] = LmFloatToBf16(LmBf16ToFloat(a_bf16[i]) + LmBf16ToFloat(b_bf16[i]));
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *src_bf16, uint16_t *dst_bf16, uint32_t rows, uint32_t dimension)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint64_t i = 0u; i < (uint64_t)rows * dimension; ++i)
		dst_bf16[i] = src_bf16[i];
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *src_bf16, uint16_t *dst_bf16, uint32_t rows, uint32_t dimension, uint64_t dst_stride)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t r = 0u; r < rows; ++r)
		for (uint32_t i = 0u; i < dimension; ++i)
			dst_bf16[(uint64_t)r * dst_stride + i] = src_bf16[(uint64_t)r * dimension + i];
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *src_bf16, const uint16_t *add_bf16, uint16_t *dst_bf16, uint32_t rows, uint32_t dimension, uint64_t dst_stride)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t r = 0u; r < rows; ++r)
		for (uint32_t i = 0u; i < dimension; ++i)
			dst_bf16[(uint64_t)r * dst_stride + i] = LmFloatToBf16(LmBf16ToFloat(src_bf16[(uint64_t)r * dimension + i]) + LmBf16ToFloat(add_bf16[(uint64_t)r * dimension + i]));
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *src_bf16, uint16_t *dst_bf16, uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
	(void)block; (void)shared; (void)stream;
	if ( id == NORMSKL2_lm_rank_major_rows_pdl_bf16x8 )
	{
		const uint32_t rows = a, width = b, ranks = c, first_rank = d;
		for (uint32_t r = 0u; r < rows; ++r)
			for (uint32_t rk = 0u; rk < ranks; ++rk)
				for (uint32_t i = 0u; i < width; ++i)
					dst_bf16[((uint64_t)r * ranks + rk) * width + i] = src_bf16[(((uint64_t)(first_rank + rk) * rows) + r) * width + i];
	}
	else if ( id == NORMSKL2_lm_slice_columns_pdl_bf16x8 )
	{
		const uint32_t src_w = a, off = b, w = c, dst_s = d != 0u ? d : c;
		for (uint32_t r = 0u; r < grid.y; ++r)
			for (uint32_t i = 0u; i < w; ++i)
				dst_bf16[(uint64_t)r * dst_s + i] = src_bf16[(uint64_t)r * src_w + off + i];
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *streams_bf16, uint16_t *dst_bf16, uint32_t rows, uint32_t streams, uint32_t dimension, uint64_t dst_stride)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t r = 0u; r < rows; ++r)
		for (uint32_t i = 0u; i < dimension; ++i)
		{
			float tot = 0.0f;
			for (uint32_t s = 0u; s < streams; ++s)
				tot += LmBf16ToFloat(streams_bf16[((uint64_t)r * streams + s) * dimension + i]);
			dst_bf16[(uint64_t)r * dst_stride + i] = LmFloatToBf16(tot / (float)streams);
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *src_bf16, const uint32_t *row_map, uint16_t *dst_bf16, uint32_t rows, uint32_t dimension)
{
	(void)grid; (void)block; (void)shared; (void)stream;
	const bool scatter = (id == NORMSKL2_lm_scatter_rows_pdl_bf16x8);
	for (uint32_t r = 0u; r < rows; ++r)
	{
		const uint32_t mapped = row_map != 0 ? row_map[r] : r;
		const uint32_t sr = scatter ? r : mapped, dr = scatter ? mapped : r;
		for (uint32_t i = 0u; i < dimension; ++i)
			dst_bf16[(uint64_t)dr * dimension + i] = src_bf16[(uint64_t)sr * dimension + i];
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint16_t *dst_bf16, const uint16_t *add_bf16, uint64_t elements)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint64_t i = 0u; i < elements; ++i)
		dst_bf16[i] = LmFloatToBf16(LmBf16ToFloat(dst_bf16[i]) + LmBf16ToFloat(add_bf16[i]));
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint16_t *values, uint64_t elements, float scale)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint64_t i = 0u; i < elements; ++i)
		values[i] = LmFloatToBf16(LmBf16ToFloat(values[i]) * scale);
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	float *values, uint64_t elements, float scale)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint64_t i = 0u; i < elements; ++i)
		values[i] *= scale;
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *left_bf16, const uint16_t *right_bf16, uint16_t *output_bf16,
	uint32_t left_width, uint32_t right_width, uint32_t right_stride, uint32_t right_offset)
{
	(void)id; (void)block; (void)shared; (void)stream;
	const uint32_t rs = right_stride != 0u ? right_stride : right_width;
	const uint32_t total = left_width + right_width;
	for (uint32_t r = 0u; r < grid.y; ++r)
	{
		for (uint32_t i = 0u; i < left_width; ++i)
			output_bf16[(uint64_t)r * total + i] = left_bf16[(uint64_t)r * left_width + i];
		for (uint32_t i = 0u; i < right_width; ++i)
			output_bf16[(uint64_t)r * total + left_width + i] = right_bf16[(uint64_t)r * rs + right_offset + i];
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *source_bf16, float *target_f32, uint64_t elements)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint64_t i = 0u; i < elements; ++i)
		target_f32[i] = LmBf16ToFloat(source_bf16[i]);
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *streams, const float *fn, float *partial, uint32_t mixes, uint32_t flat)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream; (void)streams; (void)fn; (void)partial; (void)mixes; (void)flat;
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *streams, const float *partial, const float *base, const float *scale, float *post, uint16_t *mixed,
	uint32_t streams_cnt, uint32_t mixes, uint32_t width, float norm_eps, float hc_eps, float post_mag)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream; (void)streams; (void)partial; (void)base; (void)scale; (void)post; (void)mixed; (void)streams_cnt; (void)mixes; (void)width; (void)norm_eps; (void)hc_eps; (void)post_mag;
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *streams, const float *fn, float *partials, uint32_t width)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream; (void)streams; (void)fn; (void)partials; (void)width;
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const float *partials, const float *scale, const float *base, float *pre, float *post, float *comb,
	uint32_t width, float rms_eps, uint32_t iterations, float hc_eps)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream; (void)partials; (void)scale; (void)base; (void)pre; (void)post; (void)comb; (void)width; (void)rms_eps; (void)iterations; (void)hc_eps;
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *streams, const float *pre, uint16_t *output, uint32_t width)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream; (void)streams; (void)pre; (void)output; (void)width;
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *sublayer, const uint16_t *residual, const float *post, const float *comb, uint16_t *streams, uint32_t width)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream; (void)sublayer; (void)residual; (void)post; (void)comb; (void)streams; (void)width;
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *out_bf16, const uint16_t *snapshot_bf16, const float *post_f32, const float *comb_f32,
	uint16_t *streams_bf16, uint32_t rows, uint32_t width)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < rows; ++row)
	{
		float p[4], c[16];
		for (uint32_t s = 0u; s < 4u; ++s) p[s] = LmBf16ToFloat(LmFloatToBf16(post_f32[(uint64_t)row * 4u + s]));
		for (uint32_t i = 0u; i < 16u; ++i) c[i] = LmBf16ToFloat(LmFloatToBf16(comb_f32[(uint64_t)row * 16u + i]));
		for (uint32_t el = 0u; el < width; ++el)
		{
			const float x = LmBf16ToFloat(out_bf16[(uint64_t)row * width + el]);
			float sr[4];
			for (uint32_t s = 0u; s < 4u; ++s) sr[s] = LmBf16ToFloat(snapshot_bf16[((uint64_t)row * 4u + s) * width + el]);
			for (uint32_t st = 0u; st < 4u; ++st)
			{
				const float v = fmaf(c[12u + st], sr[3], fmaf(c[8u + st], sr[2], fmaf(c[4u + st], sr[1], c[st] * sr[0])));
				const float cb = LmBf16ToFloat(LmFloatToBf16(p[st] * x));
				streams_bf16[((uint64_t)row * 4u + st) * width + el] = LmFloatToBf16(cb + LmBf16ToFloat(LmFloatToBf16(v)));
			}
		}
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, const uint32_t *token_ids,
	float *candidate_score, uint32_t *candidate_token, uint32_t rows, uint32_t hidden, uint32_t vocabulary)
{
	(void)id; (void)block; (void)shared; (void)stream;
	const uint32_t tiles = grid.x;
	const uint32_t tile_size = (vocabulary + tiles - 1u) / tiles;
	const uint32_t step = tile_size <= 1024u ? 1024u : tile_size;
	for (uint32_t row = 0u; row < rows; ++row)
		for (uint32_t tile = 0u; tile < tiles; ++tile)
		{
			const uint32_t begin = tile * step;
			const uint32_t end = (begin + step) < vocabulary ? (begin + step) : vocabulary;
			float best = -INFINITY;
			uint32_t best_tok = 0u;
			for (uint32_t idx = begin; idx < end; ++idx)
			{
				const uint32_t tok = token_ids != 0 ? token_ids[idx] : idx;
				float total = 0.0f;
				for (uint32_t h = 0u; h < hidden; ++h)
					total += LmBf16ToFloat(normed_bf16[(uint64_t)row * hidden + h]) * LmBf16ToFloat(head_weight_bf16[(uint64_t)tok * hidden + h]);
				if ( total > best ) { best = total; best_tok = tok; }
			}
			candidate_score[(uint64_t)row * tiles + tile] = best;
			candidate_token[(uint64_t)row * tiles + tile] = best_tok;
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const float *candidate_score, const uint32_t *candidate_token, uint32_t tiles,
	uint32_t *token_out, float *score_out, uint32_t rows)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < rows; ++row)
	{
		float best = -INFINITY;
		uint32_t best_tok = 0xffffffffu;
		for (uint32_t t = 0u; t < tiles; ++t)
		{
			const float sc = candidate_score[(uint64_t)row * tiles + t];
			const uint32_t tk = candidate_token[(uint64_t)row * tiles + t];
			if ( sc > best || (sc == best && tk < best_tok) ) { best = sc; best_tok = tk; }
		}
		token_out[row] = best_tok;
		if ( score_out != 0 ) score_out[row] = best;
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, float *logits,
	uint32_t rows, uint32_t hidden, uint32_t vocabulary, uint32_t logit_stride)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < rows; ++row)
		for (uint32_t tok = 0u; tok < vocabulary; ++tok)
		{
			float total = 0.0f;
			for (uint32_t h = 0u; h < hidden; ++h)
				total += LmBf16ToFloat(normed_bf16[(uint64_t)row * hidden + h]) * LmBf16ToFloat(head_weight_bf16[(uint64_t)tok * hidden + h]);
			logits[(uint64_t)row * logit_stride + tok] = total;
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	float *logits, uint32_t rows, uint32_t vocabulary, float temperature)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	const float inv_t = 1.0f / temperature;
	for (uint32_t row = 0u; row < rows; ++row)
	{
		float *r = logits + (uint64_t)row * vocabulary;
		float mx = -INFINITY, sum = 0.0f;
		for (uint32_t i = 0u; i < vocabulary; ++i) mx = fmaxf(mx, r[i] * inv_t);
		for (uint32_t i = 0u; i < vocabulary; ++i) { r[i] = expf(r[i] * inv_t - mx); sum += r[i]; }
		for (uint32_t i = 0u; i < vocabulary; ++i) r[i] /= sum;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError LmNormSkl2HostLaunchArgs(uint32_t id, uint32_t gx, uint32_t gy, uint32_t bx, size_t sh, SparkGpuStream s, const SparkGpuArg *a, uint32_t n)
{
	(void)n;
	if ( id == NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 || id == NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8 )
		return LmNormSkl2Launch(id, dim3(gx, gy, 1u), bx, (uint32_t)sh, s, (const uint16_t *)a[0].v.p, (const uint16_t *)a[1].v.p, (const float *)a[2].v.p, (uint16_t *)a[3].v.p, (uint16_t *)a[4].v.p, a[5].v.u32, a[6].v.u32, a[7].v.f32);
	if ( id == NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8 || id == NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8 )
		return LmNormSkl2Launch(id, dim3(gx, gy, 1u), bx, (uint32_t)sh, s, (const uint16_t *)a[0].v.p, (const uint16_t *)a[1].v.p, (const uint16_t *)a[2].v.p, (uint16_t *)a[3].v.p, (uint16_t *)a[4].v.p, a[5].v.u32, a[6].v.u32, a[7].v.f32);
	if ( id == NORMSKL2_head_candidate_256_1024_pdl_bf16 )
		return LmNormSkl2Launch(id, dim3(gx, gy, 1u), bx, (uint32_t)sh, s, (const uint16_t *)a[0].v.p, (const uint16_t *)a[1].v.p, (const uint32_t *)a[2].v.p, (float *)a[3].v.p, (uint32_t *)a[4].v.p, a[5].v.u32, a[6].v.u32, a[7].v.u32);
	if ( id == NORMSKL2_head_commit_argmax_pdl_f32 )
		return LmNormSkl2Launch(id, dim3(gx, gy, 1u), bx, (uint32_t)sh, s, (const float *)a[0].v.p, (const uint32_t *)a[1].v.p, a[2].v.u32, (uint32_t *)a[3].v.p, (float *)a[4].v.p, a[5].v.u32);
	if ( id == NORMSKL2_head_logits_rows_pdl_bf16 )
		return LmNormSkl2Launch(id, dim3(gx, gy, 1u), bx, (uint32_t)sh, s, (const uint16_t *)a[0].v.p, (const uint16_t *)a[1].v.p, (float *)a[2].v.p, a[3].v.u32, a[4].v.u32, a[5].v.u32, a[6].v.u32);
	return SPARK_GPU_SUCCESS;
}

template<typename... A>
static inline SparkGpuError LmNormSkl2HostPack(uint32_t id, uint32_t gx, uint32_t gy, uint32_t bx, size_t sh, SparkGpuStream s, A... a)
{ const SparkGpuArg arr[sizeof...(A)] = { a... }; return LmNormSkl2HostLaunchArgs(id, gx, gy, bx, sh, s, arr, (uint32_t)sizeof...(A)); }

#define NORM_SKL2_LAUNCH(dep, id, gx, gy, bx, sh, s, ...) LmNormSkl2HostPack((id), (gx), (gy), (bx), (sh), (s), __VA_ARGS__)

static inline SparkGpuError NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, const void *a3, const void *a4, uint32_t a5, uint32_t a6, float a7)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (const uint16_t *)a2, (uint16_t *)a3, (uint16_t *)a4, a5, a6, a7); }
static inline SparkGpuError NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, const void *a3, const void *a4, uint32_t a5, uint32_t a6, float a7)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (const uint16_t *)a2, (uint16_t *)a3, (uint16_t *)a4, a5, a6, a7); }
static inline SparkGpuError NormSkl2_fused_residual_rmsnorm_f32_round_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, const void *a3, const void *a4, uint32_t a5, uint32_t a6, float a7)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (const float *)a2, (uint16_t *)a3, (uint16_t *)a4, a5, a6, a7); }
static inline SparkGpuError NormSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, const void *a3, const void *a4, uint32_t a5, uint32_t a6, float a7)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (const float *)a2, (uint16_t *)a3, (uint16_t *)a4, a5, a6, a7); }
static inline SparkGpuError NormSkl2_bf16_rmsnorm_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4, float a5)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_bf16_rmsnorm_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (uint16_t *)a2, a3, a4, a5); }
static inline SparkGpuError NormSkl2_lm_layer_norm_bf16_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, const void *a3, uint32_t a4, uint32_t a5, float a6)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_layer_norm_bf16_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (const uint16_t *)a2, (uint16_t *)a3, a4, a5, a6); }
static inline SparkGpuError NormSkl2_lm_silu_mul_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, uint8_t a3)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_silu_mul_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (uint16_t *)a1, a2, a3); }
static inline SparkGpuError NormSkl2_lm_situ_mul_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, uint64_t a3, float a4, float a5, uint32_t a6)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_situ_mul_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (uint16_t *)a1, a2, a3, a4, a5, a6); }
static inline SparkGpuError NormSkl2_lm_moe_finalize_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, const void *a3, uint32_t a4, uint32_t a5, uint32_t a6)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_moe_finalize_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint32_t *)a1, (const float *)a2, (uint16_t *)a3, a4, a5, a6); }
static inline SparkGpuError NormSkl2_lm_add_rows_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_add_rows_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (uint16_t *)a2, a3, a4); }
static inline SparkGpuError NormSkl2_lm_copy_rows_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, uint32_t a3)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_copy_rows_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (uint16_t *)a1, a2, a3); }
static inline SparkGpuError NormSkl2_lm_copy_rows_strided_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, uint32_t a3, uint64_t a4)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_copy_rows_strided_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (uint16_t *)a1, a2, a3, a4); }
static inline SparkGpuError NormSkl2_lm_add_rows_strided_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4, uint64_t a5)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_add_rows_strided_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (uint16_t *)a2, a3, a4, a5); }
static inline SparkGpuError NormSkl2_lm_slice_columns_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, uint32_t a3, uint32_t a4, uint32_t a5)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_slice_columns_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (uint16_t *)a1, a2, a3, a4, a5); }
static inline SparkGpuError NormSkl2_lm_rank_major_rows_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, uint32_t a3, uint32_t a4, uint32_t a5)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_rank_major_rows_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (uint16_t *)a1, a2, a3, a4, a5); }
static inline SparkGpuError NormSkl2_lm_concat_rows_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4, uint32_t a5, uint32_t a6)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_concat_rows_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (uint16_t *)a2, a3, a4, a5, a6); }
static inline SparkGpuError NormSkl2_lm_gather_rows_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_gather_rows_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint32_t *)a1, (uint16_t *)a2, a3, a4); }
static inline SparkGpuError NormSkl2_lm_scatter_rows_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_scatter_rows_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint32_t *)a1, (uint16_t *)a2, a3, a4); }
static inline SparkGpuError NormSkl2_add_elements_pdl_exact_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint64_t a2)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_add_elements_pdl_exact_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)a0, (const uint16_t *)a1, a2); }
static inline SparkGpuError NormSkl2_lm_output_gate_pdl_exact_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_output_gate_pdl_exact_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)a0, (const uint16_t *)a1, a2); }
static inline SparkGpuError NormSkl2_lm_head_sigmoid_gate_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, uint32_t a3, uint32_t a4, uint32_t a5)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_head_sigmoid_gate_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)a0, (const uint16_t *)a1, a2, a3, a4, a5); }
static inline SparkGpuError NormSkl2_lm_sigmoid_rows_pdl_bf16x8(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_sigmoid_rows_pdl_bf16x8, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (float *)a1, a2); }
static inline SparkGpuError NormSkl2_lm_scale_elements_bf16_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, uint64_t a1, float a2)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_scale_elements_bf16_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)a0, a1, a2); }
static inline SparkGpuError NormSkl2_lm_scale_elements_f32_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, uint64_t a1, float a2)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_scale_elements_f32_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (float *)a0, a1, a2); }
static inline SparkGpuError NormSkl2_head_candidate_256_1024_pdl_bf16(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, const void *a3, const void *a4, uint32_t a5, uint32_t a6, uint32_t a7)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_head_candidate_256_1024_pdl_bf16, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (const uint32_t *)a2, (float *)a3, (uint32_t *)a4, a5, a6, a7); }
static inline SparkGpuError NormSkl2_head_commit_argmax_pdl_f32(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, const void *a3, const void *a4, uint32_t a5)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_head_commit_argmax_pdl_f32, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const float *)a0, (const uint32_t *)a1, a2, (uint32_t *)a3, (float *)a4, a5); }
static inline SparkGpuError NormSkl2_head_logits_rows_pdl_bf16(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4, uint32_t a5, uint32_t a6)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_head_logits_rows_pdl_bf16, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (float *)a2, a3, a4, a5, a6); }
static inline SparkGpuError NormSkl2_head_softmax_pdl_f32(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, uint32_t a1, uint32_t a2, float a3)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_head_softmax_pdl_f32, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (float *)a0, a1, a2, a3); }
static inline SparkGpuError NormSkl2_head_rmsnorm_bf16_pdl_bf16(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4, uint32_t a5, float a6, float a7)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_head_rmsnorm_bf16_pdl_bf16, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (uint16_t *)a2, a3, a4, a5, a6, a7); }
static inline SparkGpuError NormSkl2_head_rmsnorm_f32_pdl_bf16(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4, uint32_t a5, float a6, float a7)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_head_rmsnorm_f32_pdl_bf16, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const float *)a1, (uint16_t *)a2, a3, a4, a5, a6, a7); }
static inline SparkGpuError NormSkl2_lm_rms_norm_sigmoid_gate_f32_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, const void *a3, uint32_t a4, uint32_t a5, uint32_t a6, float a7)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_rms_norm_sigmoid_gate_f32_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (const float *)a2, (uint16_t *)a3, a4, a5, a6, a7); }
static inline SparkGpuError NormSkl2_lm_widen_bf16_to_f32_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint64_t a2)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_widen_bf16_to_f32_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (float *)a1, a2); }
static inline SparkGpuError NormSkl2_lm_clamped_up_gate_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, float a3)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_clamped_up_gate_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (uint16_t *)a1, a2, a3); }
static inline SparkGpuError NormSkl2_lm_low_rank_gate_down_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_low_rank_gate_down_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (const uint16_t *)a1, (float *)a2, a3, a4); }
static inline SparkGpuError NormSkl2_lm_low_rank_gate_apply_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, const void *a2, uint32_t a3, uint32_t a4)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_low_rank_gate_apply_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)a0, (const float *)a1, (const uint16_t *)a2, a3, a4); }
static inline SparkGpuError NormSkl2_lm_stream_mean_rows_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *a0, const void *a1, uint32_t a2, uint32_t a3, uint32_t a4, uint64_t a5)
{ (void)dep; return LmNormSkl2Launch(NORMSKL2_lm_stream_mean_rows_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)a0, (uint16_t *)a1, a2, a3, a4, a5); }
