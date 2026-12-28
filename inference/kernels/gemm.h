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

typedef struct LmFormatMeta
{
	uint32_t stored_bits, scale_group, scale_encoding, skinny_elements;
	uint32_t stream_supported, stream_elem_bytes, cell_scales, cell_bits;
} LmFormatMeta;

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
} LmGemmArguments;

#include "build/skl2_linear_embedded.h"

static inline uint32_t LmLinRowBucket(uint32_t rows, uint32_t *tile)
{
	static const uint32_t kT[4] = { 1u, 4u, 8u, 16u };
	uint32_t ri = 3u;
	if (rows <= 1u) {
		ri = 0u;
	} else if (rows <= 4u) {
		ri = 1u;
	} else if (rows <= 8u) {
		ri = 2u;
	}
	if (tile != 0) {
		*tile = kT[ri];
	}
	return ri;
}

static inline uint32_t LmLinDenseId(LmWeightFormat fmt, uint32_t rows, uint32_t *tile)
{
	static const uint32_t kIds[4][6] = {
		{
			LINEARSKL2_std_linear_skinny_dense_bf16_r1, LINEARSKL2_std_linear_fp8_b1,
			LINEARSKL2_std_linear_skinny_dense_mxfp8_r1, LINEARSKL2_std_linear_nvfp_b1,
			LINEARSKL2_std_linear_skinny_dense_mxfp4_r1, LINEARSKL2_std_linear_skinny_dense_bf16_r1
		},
		{
			LINEARSKL2_std_linear_skinny_dense_bf16, LINEARSKL2_std_linear_skinny_dense_fp8,
			LINEARSKL2_std_linear_skinny_dense_mxfp8, LINEARSKL2_std_linear_skinny_dense_nvfp4,
			LINEARSKL2_std_linear_skinny_dense_mxfp4, LINEARSKL2_std_linear_skinny_dense_bf16
		},
		{
			LINEARSKL2_std_linear_skinny_dense_bf16_r8, LINEARSKL2_std_linear_skinny_dense_fp8_r8,
			LINEARSKL2_std_linear_skinny_dense_mxfp8_r8, LINEARSKL2_std_linear_skinny_dense_nvfp4_r8,
			LINEARSKL2_std_linear_skinny_dense_mxfp4_r8, LINEARSKL2_std_linear_skinny_dense_bf16_r8
		},
		{
			LINEARSKL2_std_linear_skinny_dense_bf16_r16, LINEARSKL2_std_linear_skinny_dense_fp8_r16,
			LINEARSKL2_std_linear_skinny_dense_mxfp8_r16, LINEARSKL2_std_linear_skinny_dense_nvfp4_r16,
			LINEARSKL2_std_linear_skinny_dense_mxfp4_r16, LINEARSKL2_std_linear_skinny_dense_bf16_r16
		}
	};
	const uint32_t idx = (uint32_t)fmt < 6u ? (uint32_t)fmt : 0u;
	const uint32_t ri = LmLinRowBucket(rows, tile);
	return kIds[ri][idx];
}

static inline uint32_t LmSwigluKid(LmWeightFormat fmt)
{
	if (fmt == LM_FMT_BF16 || fmt == LM_FMT_BF16_B32) {
		return LINEARSKL2_std_linear_swiglu_bf16;
	}
	return UINT32_MAX;
}

static inline uint32_t LmLinMultiId(LmWeightFormat fmt, uint32_t rows, uint32_t *tile)
{
	static const uint32_t kIds[2][4] = {
		{
			LINEARSKL2_std_linear_skinny_multi_bf16_r1, LINEARSKL2_std_linear_skinny_multi_bf16_r4,
			LINEARSKL2_std_linear_skinny_multi_bf16_r8, LINEARSKL2_std_linear_skinny_multi_bf16_r16
		},
		{
			LINEARSKL2_std_linear_skinny_multi_fp8_r1, LINEARSKL2_std_linear_skinny_multi_fp8_r4,
			LINEARSKL2_std_linear_skinny_multi_fp8_r8, LINEARSKL2_std_linear_skinny_multi_fp8_r16
		}
	};
	const uint32_t fi = fmt == LM_FMT_FP8 ? 1u : 0u;
	const uint32_t ri = LmLinRowBucket(rows, tile);
	return kIds[fi][ri];
}

static inline uint32_t LmLinGroupedId(LmWeightFormat fmt)
{
	static const uint32_t ids[6] = {
		LINEARSKL2_std_linear_skinny_grouped_bf16, LINEARSKL2_std_linear_skinny_grouped_fp8,
		LINEARSKL2_std_linear_skinny_grouped_mxfp8, LINEARSKL2_std_linear_skinny_grouped_nvfp4,
		LINEARSKL2_std_linear_skinny_grouped_mxfp4, LINEARSKL2_std_linear_skinny_grouped_bf16
	};
	return ids[(uint32_t)fmt < 6u ? (uint32_t)fmt : 0u];
}

static inline uint32_t LmLinGemmId(LmWeightFormat fmt)
{
	static const uint32_t ids[6] = {
		LINEARSKL2_std_gemm_mma_bf16_128, LINEARSKL2_std_gemm_mma_fp8_128,
		LINEARSKL2_std_gemm_mma_mxfp8_128, LINEARSKL2_std_gemm_mma_nvfp4_128,
		LINEARSKL2_std_gemm_mma_mxfp4_128, LINEARSKL2_std_gemm_mma_bf16_128
	};
	return ids[(uint32_t)fmt < 6u ? (uint32_t)fmt : 0u];
}

static inline uint32_t LmLinGemmQuadId(LmWeightFormat fmt, uint32_t *smem_bytes)
{
	if (fmt == LM_FMT_FP8) {
		*smem_bytes = 49152u;
		return LINEARSKL2_std_gemm_fp8_128x128;
	}
	if (fmt == LM_FMT_MXFP8) {
		*smem_bytes = 101376u;
		return LINEARSKL2_std_gemm_mxfp8_128x128;
	}
	if (fmt == LM_FMT_MXFP4) {
		*smem_bytes = 76800u;
		return LINEARSKL2_std_gemm_mxfp4_128x128;
	}
	if (fmt == LM_FMT_NVFP4) {
		*smem_bytes = 40960u;
		return LINEARSKL2_std_gemm_nvfp4_128x128;
	}
	*smem_bytes = 0u;
	return UINT32_MAX;
}

static inline uint32_t LmLinGemmBlkId(LmWeightFormat fmt)
{
	if (fmt == LM_FMT_BF16 || fmt == LM_FMT_BF16_B32) {
		return LINEARSKL2_std_gemm_b32_bf16_128;
	}
	if (fmt == LM_FMT_MXFP4) {
		return LINEARSKL2_std_gemm_b32_mxfp4_128;
	}
	if (fmt == LM_FMT_NVFP4) {
		return LINEARSKL2_std_gemm_b32_nvfp4_128;
	}
	return UINT32_MAX;
}

SPARK_GPU_AI void LmLinCheckDense(const SparkGpuArg *a, uint32_t n)
{
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_bf16, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_fp8, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_mxfp8, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_nvfp4, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_dense_mxfp4, a, n);
}

SPARK_GPU_AI void LmLinCheckMulti(const SparkGpuArg *a, uint32_t n)
{
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_multi_bf16_r1, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_multi_fp8_r1, a, n);
}

SPARK_GPU_AI void LmLinCheckGroup(const SparkGpuArg *a, uint32_t n)
{
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_bf16, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_fp8, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_mxfp8, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_nvfp4, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_linear_skinny_grouped_mxfp4, a, n);
}

SPARK_GPU_AI void LmLinCheckGemm(const SparkGpuArg *a, uint32_t n)
{
	LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_bf16_128, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_fp8_128, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_mxfp8_128, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_nvfp4_128, a, n);
	LinearSkl2CheckArgs(LINEARSKL2_std_gemm_mma_mxfp4_128, a, n);
}

#define LmLinearSkl2DenseId LmLinDenseId
#define LmLinearSkl2MultiId LmLinMultiId
#define LmLinearSkl2GroupedId LmLinGroupedId
#define LmLinearSkl2GemmId(fmt) ((uint32_t)LmLinGemmId((LmWeightFormat)(fmt)))
#define LmLinearSkl2GemmQ128Id LmLinGemmQuadId
#define LmLinearSkl2GemmB32Id LmLinGemmBlkId
#define LmLinearSkl2CheckDenseArgs LmLinCheckDense
#define LmLinearSkl2CheckMultiArgs LmLinCheckMulti
#define LmLinearSkl2CheckGroupedArgs LmLinCheckGroup
#define LmLinearSkl2CheckGemmArgs LmLinCheckGemm
