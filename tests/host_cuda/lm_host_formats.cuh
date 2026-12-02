#pragma once

#if defined(__cplusplus) && !defined(LM_LEGACY_FORMAT_STRUCTS_DEFINED)
#define LM_LEGACY_FORMAT_STRUCTS_DEFINED 1

#include <stdint.h>
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/int6.h"
#include "inference/kernels/formats/int7.h"
#include "inference/kernels/formats/int8.h"
#include "inference/kernels/formats/mxfp4.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/formats/nvfp4.h"

struct LmBf16Format
{
	static constexpr uint32_t kStoredBits = 16u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 64u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = 0u;
	static constexpr float kMax = 0.0f;
	static constexpr LmWeightFormat kFormat = LM_FMT_BF16;
};

struct LmFp8
{
	static constexpr uint32_t kStoredBits = 8u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = 128u;
	static constexpr float kMax = LM_E4M3_MAX;
	static constexpr LmWeightFormat kFormat = LM_FMT_FP8;
};

struct LmInt6
{
	typedef float Accumulator;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kStoredBits = 6u;
	static constexpr bool kTmaSwizzle = false;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr bool kScaleInMma = false;
	static constexpr uint32_t kScaleGroup = 32u;
	static constexpr float kMax = 31.0f;
};

struct LmInt7
{
	typedef float Accumulator;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kStoredBits = 7u;
	static constexpr bool kTmaSwizzle = false;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr bool kScaleInMma = false;
	static constexpr uint32_t kScaleGroup = 32u;
	static constexpr float kMax = 63.0f;
};

struct LmInt8
{
	static constexpr uint32_t kStoredBits = 8u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = 32u;
	static constexpr float kMax = 127.0f;
};

struct LmMxfp4
{
	static constexpr uint32_t kStoredBits = 4u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = LM_MXFP4_GROUP;
	static constexpr float kMax = LM_E2M1_MAX;
	static constexpr LmWeightFormat kFormat = LM_FMT_MXFP4;
};

struct LmMxfp8 : LmFp8
{
	static constexpr uint32_t kScaleGroup = LM_MXFP8_GROUP;
	static constexpr LmWeightFormat kFormat = LM_FMT_MXFP8;
};

struct LmNvfp4
{
	static constexpr uint32_t kStoredBits = 4u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = LM_MMA4_NVFP4_GROUP;
	static constexpr float kMax = LM_E2M1_MAX;
	static constexpr LmWeightFormat kFormat = LM_FMT_NVFP4;
};

#endif
