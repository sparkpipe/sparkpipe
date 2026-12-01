#pragma once

#include "inference/kernels/formats/nvfp4.h"

#define LM_MXFP4_GROUP 32u

#ifdef __cplusplus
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
#endif
