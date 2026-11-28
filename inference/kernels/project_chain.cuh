#pragma once

#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/mma.cuh"
#include "inference/kernels/project.cuh"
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

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u, uint32_t OUT_HEAD_STRIDE = OUT_DIM>
static inline SparkGpuError LmPerHeadProjectChainLaunch(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream,
	uint32_t row_exact = 0u, uint32_t force_mma = 0u)
{
	static_assert(INPUT_OFFSET + IN_DIM <= INPUT_HEAD_DIM, "per-head input slice exceeds its source head");
	if ( rows == 0u || heads == 0u )
		return SPARK_GPU_SUCCESS;
	if ( (rows > LM_PROJECT_CHAIN_ROWS || force_mma != 0u) && row_exact == 0u &&
		(IN_DIM % LM_PROJECT_MMA_K) == 0u && (OUT_DIM % LM_PROJECT_MMA_OUTPUTS) == 0u &&
		(INPUT_OFFSET % 8u) == 0u && (INPUT_HEAD_DIM % 8u) == 0u )
		return LmLinearSkl2Launch(LINEARSKL2_std_proj_head_mma_128,
			dim3(OUT_DIM / LM_PROJECT_MMA_OUTPUTS, heads, (rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS),
			LM_PROJECT_MMA_THREADS, stream,
			input_bf16, weight_bf16, output_bf16, heads, rows, IN_DIM, OUT_DIM, INPUT_HEAD_DIM, INPUT_OFFSET, OUT_HEAD_STRIDE);
	return LmPerHeadProjectRowsLaunch<THREADS, IN_DIM, OUT_DIM, INPUT_HEAD_DIM, INPUT_OFFSET, OUT_HEAD_STRIDE>(
		input_bf16, weight_bf16, output_bf16, heads, rows, stream);
}
