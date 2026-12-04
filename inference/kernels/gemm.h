#pragma once

#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp4.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/formats/nvfp4.h"
#include "inference/kernels/frame_error.h"
#include "inference/kernels/route.h"
#include "inference/kernels/scale.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include <stdint.h>

#define LM_PIPELINE_STAGES 2u

typedef struct LmFormatMeta { uint32_t stored_bits, scale_group, scale_encoding, skinny_elements, stream_supported, stream_elem_bytes, cell_scales, cell_bits; } LmFormatMeta;

static inline LmFormatMeta LmFormatInfo(LmWeightFormat fmt)
{
	static const LmFormatMeta kTable[6] = {
		{ 16u, 0u, LM_SCALE_ENCODING_NONE, 8u, 1u, 2u, 0u, 4u },
		{ 8u, 128u, LM_SCALE_ENCODING_F32, 16u, 1u, 1u, 0u, 4u },
		{ 8u, 32u, LM_SCALE_ENCODING_UE8M0, 16u, 1u, 1u, 1u, 8u },
		{ 4u, 16u, LM_SCALE_ENCODING_UE4M3_F32_GLOBAL, 32u, 0u, 0u, 2u, 4u },
		{ 4u, 32u, LM_SCALE_ENCODING_UE8M0, 32u, 0u, 0u, 1u, 4u },
		{ 16u, 0u, LM_SCALE_ENCODING_NONE, 8u, 1u, 2u, 0u, 4u }
	};
	return kTable[(uint32_t)fmt < 6u ? (uint32_t)fmt : 0u];
}

typedef struct LmGemmArguments
{
	LmScaleTensor scale_a;
	LmScaleTensor scale_b;
	uint32_t prefix_built;
	const uint32_t *group_row_offset;
	uint32_t *group_tile_prefix;
	const void *activation_bytes;
	const uint32_t *source_row_map;
	uint32_t source_row_count;
	void *output_bf16;
	void *output_f32;
	void *accumulate_bf16;
	uint32_t output_row_stride;
	uint32_t output_column_offset;
	uint32_t group_count;
	uint32_t input_dimension;
	uint32_t output_dimension;
	LmFrameError *frame_error;
}
LmGemmArguments;

#include "build/skl2_linear_embedded.h"

static inline uint32_t LmLinearSkl2DenseId(LmWeightFormat fmt)
{
	static const uint32_t ids[6] = {
		LINEARSKL2_std_linear_skinny_dense_bf16, LINEARSKL2_std_linear_skinny_dense_fp8,
		LINEARSKL2_std_linear_skinny_dense_mxfp8, LINEARSKL2_std_linear_skinny_dense_nvfp4,
		LINEARSKL2_std_linear_skinny_dense_mxfp4, LINEARSKL2_std_linear_skinny_dense_bf16
	};
	return ids[(uint32_t)fmt < 6u ? (uint32_t)fmt : 0u];
}

static inline uint32_t LmLinearSkl2GroupedId(LmWeightFormat fmt)
{
	static const uint32_t ids[6] = {
		LINEARSKL2_std_linear_skinny_grouped_bf16, LINEARSKL2_std_linear_skinny_grouped_fp8,
		LINEARSKL2_std_linear_skinny_grouped_mxfp8, LINEARSKL2_std_linear_skinny_grouped_nvfp4,
		LINEARSKL2_std_linear_skinny_grouped_mxfp4, LINEARSKL2_std_linear_skinny_grouped_bf16
	};
	return ids[(uint32_t)fmt < 6u ? (uint32_t)fmt : 0u];
}

static inline uint32_t LmLinearSkl2GemmId(LmWeightFormat fmt)
{
	static const uint32_t ids[6] = {
		LINEARSKL2_std_gemm_mma_bf16_128, LINEARSKL2_std_gemm_mma_fp8_128,
		LINEARSKL2_std_gemm_mma_mxfp8_128, LINEARSKL2_std_gemm_mma_nvfp4_128,
		LINEARSKL2_std_gemm_mma_mxfp4_128, LINEARSKL2_std_gemm_mma_bf16_128
	};
	return ids[(uint32_t)fmt < 6u ? (uint32_t)fmt : 0u];
}
SPARK_GPU_AI void LmLinearSkl2CheckDenseArgs(const SparkGpuArg *a, uint32_t n) { LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_bf16, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_fp8, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_mxfp8, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_nvfp4, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_mxfp4, a, n); }
SPARK_GPU_AI void LmLinearSkl2CheckGroupedArgs(const SparkGpuArg *a, uint32_t n) { LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_bf16, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_fp8, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_mxfp8, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_nvfp4, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_mxfp4, a, n); }
SPARK_GPU_AI void LmLinearSkl2CheckGemmArgs(const SparkGpuArg *a, uint32_t n) { LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_bf16_128, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_fp8_128, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_mxfp8_128, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_nvfp4_128, a, n); LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_mxfp4_128, a, n); }
