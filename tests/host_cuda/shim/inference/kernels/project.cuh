#pragma once

#include "inference/kernels/dependent_launch.cuh"
#include "runtime/gemm.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/attn.cuh"
#include "inference/kernels/rows_tile.cuh"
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

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u>
__global__ void LmPerHeadProjectKernel(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows)
{
	const uint32_t row = blockIdx.x, head = blockIdx.y;
	if ( row >= rows || head >= heads )
		return;
	const uint16_t *in_ptr = input_bf16 + (((uint64_t)row * heads + head) * INPUT_HEAD_DIM) + INPUT_OFFSET;
	const uint16_t *w_ptr = weight_bf16 + (uint64_t)head * OUT_DIM * IN_DIM;
	uint16_t *out_ptr = output_bf16 + ((uint64_t)row * heads + head) * OUT_DIM;
	for ( uint32_t o = threadIdx.x; o < OUT_DIM; o += THREADS )
	{
		float total = 0.0f;
		for ( uint32_t k = 0u; k < IN_DIM; k++ )
			total += LmBf16ToFloat(in_ptr[k]) * LmBf16ToFloat(w_ptr[(uint64_t)o * IN_DIM + k]);
		out_ptr[o] = LmFloatToBf16(total);
	}
}

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u, uint32_t OUT_HEAD_STRIDE = OUT_DIM>
static inline SparkGpuError LmPerHeadProjectRowsLaunch(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	(void)stream;
	for ( uint32_t row = 0u; row < rows; row++ )
		for ( uint32_t head = 0u; head < heads; head++ )
		{
			const uint16_t *in_ptr = input_bf16 + (((uint64_t)row * heads + head) * INPUT_HEAD_DIM) + INPUT_OFFSET;
			const uint16_t *w_ptr = weight_bf16 + (uint64_t)head * OUT_DIM * IN_DIM;
			uint16_t *out_ptr = output_bf16 + ((uint64_t)row * heads + head) * OUT_HEAD_STRIDE;
			for ( uint32_t o = 0u; o < OUT_DIM; o++ )
			{
				float total = 0.0f;
				for ( uint32_t k = 0u; k < IN_DIM; k++ )
					total += LmBf16ToFloat(in_ptr[k]) * LmBf16ToFloat(w_ptr[(uint64_t)o * IN_DIM + k]);
				out_ptr[o] = LmFloatToBf16(total);
			}
		}
	return(SPARK_GPU_SUCCESS);
}

static inline SparkGpuError LmPerHeadProjectRowsLaunchC(uint32_t in_dim, uint32_t out_dim, uint32_t in_head_dim, uint32_t in_offset, uint32_t out_head_stride,
	const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	(void)stream;
	for ( uint32_t row = 0u; row < rows; row++ )
		for ( uint32_t head = 0u; head < heads; head++ )
		{
			const uint16_t *in_ptr = input_bf16 + (((uint64_t)row * heads + head) * in_head_dim) + in_offset;
			const uint16_t *w_ptr = weight_bf16 + (uint64_t)head * out_dim * in_dim;
			uint16_t *out_ptr = output_bf16 + ((uint64_t)row * heads + head) * out_head_stride;
			for ( uint32_t o = 0u; o < out_dim; o++ )
			{
				float total = 0.0f;
				for ( uint32_t k = 0u; k < in_dim; k++ )
					total += LmBf16ToFloat(in_ptr[k]) * LmBf16ToFloat(w_ptr[(uint64_t)o * in_dim + k]);
				out_ptr[o] = LmFloatToBf16(total);
			}
		}
	return SPARK_GPU_SUCCESS;
}
