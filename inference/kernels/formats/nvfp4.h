#pragma once

#include "inference/kernels/formats/bf16.h"

#define LM_E2M1_MAX 6.0f
#define LM_MMA4_NVFP4_GROUP 16u

#ifdef __cplusplus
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
