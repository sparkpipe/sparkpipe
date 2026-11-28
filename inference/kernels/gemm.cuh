#pragma once

#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/formats/bf16.cuh"
#include "inference/kernels/formats/fp8.cuh"
#include "inference/kernels/formats/mxfp4.cuh"
#include "inference/kernels/formats/mxfp8.cuh"
#include "inference/kernels/formats/nvfp4.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/scale.cuh"
#include "inference/kernels/tile.cuh"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include <stdint.h>

#if !defined(LM_HOST_CUDA_PRELUDE)
#include "build/skl2_linear_embedded.h"

struct LmLinearSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError LmLinearSkl2Launch(uint32_t id, dim3 grid, uint32_t block, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<LmLinearSkl2BundleTag, Dependent>(
		kLinearSkl2Cubin, (uint64_t)sizeof(kLinearSkl2Cubin),
		(const char *)kLinearSkl2Manifest, (uint64_t)sizeof(kLinearSkl2Manifest),
		kLinearSkl2Names, (uint32_t)LINEARSKL2_COUNT, id, grid, dim3(block, 1u, 1u), 0u, stream, args...);
}

template<class Format>
struct LmLinearSkl2Ids
{
	static constexpr uint32_t kDense = LINEARSKL2_std_linear_skinny_dense_bf16;
	static constexpr uint32_t kGrouped = LINEARSKL2_std_linear_skinny_grouped_bf16;
	static constexpr uint32_t kGemm = LINEARSKL2_std_gemm_mma_bf16_128;
};

template<>
struct LmLinearSkl2Ids<LmFp8>
{
	static constexpr uint32_t kDense = LINEARSKL2_std_linear_skinny_dense_fp8;
	static constexpr uint32_t kGrouped = LINEARSKL2_std_linear_skinny_grouped_fp8;
	static constexpr uint32_t kGemm = LINEARSKL2_std_gemm_mma_fp8_128;
};

template<>
struct LmLinearSkl2Ids<LmMxfp8>
{
	static constexpr uint32_t kDense = LINEARSKL2_std_linear_skinny_dense_mxfp8;
	static constexpr uint32_t kGrouped = LINEARSKL2_std_linear_skinny_grouped_mxfp8;
	static constexpr uint32_t kGemm = LINEARSKL2_std_gemm_mma_mxfp8_128;
};

template<>
struct LmLinearSkl2Ids<LmMxfp4>
{
	static constexpr uint32_t kDense = LINEARSKL2_std_linear_skinny_dense_mxfp4;
	static constexpr uint32_t kGrouped = LINEARSKL2_std_linear_skinny_grouped_mxfp4;
	static constexpr uint32_t kGemm = LINEARSKL2_std_gemm_mma_mxfp4_128;
};

template<>
struct LmLinearSkl2Ids<LmNvfp4>
{
	static constexpr uint32_t kDense = LINEARSKL2_std_linear_skinny_dense_nvfp4;
	static constexpr uint32_t kGrouped = LINEARSKL2_std_linear_skinny_grouped_nvfp4;
	static constexpr uint32_t kGemm = LINEARSKL2_std_gemm_mma_nvfp4_128;
};
#endif

template<class FormatA, class FormatB, uint32_t TILE_M, uint32_t TILE_N, uint32_t TILE_K, uint32_t STAGES, bool INTERLEAVED_B = false>
static __host__ __device__ constexpr uint32_t LmGemmSharedBytes(void)
{
	constexpr uint32_t b_bytes = INTERLEAVED_B
		? (17u * (TILE_N / 16u) * (TILE_K / 2u))
		: LmTileBytes(TILE_N,TILE_K,FormatB::kStoredBits);
	return((STAGES * LmTileBytes(TILE_M,TILE_K,FormatA::kStoredBits))
		+ (STAGES * b_bytes)
		+ (STAGES * 8u));
}

struct LmGemmArguments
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
};

template<class Format>
struct LmGemmIsBf16
{
	static constexpr bool kValue = false;
};

template<>
struct LmGemmIsBf16<LmBf16Format>
{
	static constexpr bool kValue = true;
};
