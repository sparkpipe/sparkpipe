#pragma once

#include "inference/kernels/formats/bf16.h"

#define LM_E4M3_MAX 448.0f

#ifdef __cplusplus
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
#endif
