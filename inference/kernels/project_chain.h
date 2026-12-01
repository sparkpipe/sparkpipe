#pragma once
#include "inference/kernels/project.h"
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

#define LM_PROJECT_CHAIN_THREADS 256u
#define LM_PROJECT_CHAIN_OUTPUTS 8u
#define LM_PROJECT_CHAIN_ROWS 8u
#define LM_PROJECT_MMA_THREADS 128u
#define LM_PROJECT_MMA_ROWS 64u
#define LM_PROJECT_MMA_OUTPUTS 64u
#define LM_PROJECT_MMA_K 64u
#define LM_PROJECT_MMA_PITCH (LM_PROJECT_MMA_K + 8u)

static inline SparkGpuError LmPerHeadProjectChainLaunchC(
	uint32_t in_dim, uint32_t out_dim, uint32_t input_head_dim, uint32_t input_offset, uint32_t out_head_stride,
	const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream,
	uint32_t row_exact, uint32_t force_mma)
{
	if ( rows == 0u || heads == 0u )
		return SPARK_GPU_SUCCESS;
#if !defined(LM_HOST_CUDA_PRELUDE)
	if ( (rows > LM_PROJECT_CHAIN_ROWS || force_mma != 0u) && row_exact == 0u &&
		(in_dim % LM_PROJECT_MMA_K) == 0u && (out_dim % LM_PROJECT_MMA_OUTPUTS) == 0u &&
		(input_offset % 8u) == 0u && (input_head_dim % 8u) == 0u )
		return LinearSkl2_std_proj_head_mma_128(
			out_dim / LM_PROJECT_MMA_OUTPUTS, heads, (rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS,
			0u, 1u, stream,
			input_bf16, weight_bf16, output_bf16, heads, rows, in_dim, out_dim, input_head_dim, input_offset, out_head_stride);
#else
	(void)row_exact; (void)force_mma;
#endif
	return LmPerHeadProjectRowsLaunchC(in_dim, out_dim, input_head_dim, input_offset, out_head_stride, input_bf16, weight_bf16, output_bf16, heads, rows, stream);
}
