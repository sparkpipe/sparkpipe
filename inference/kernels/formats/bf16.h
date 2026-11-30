#pragma once

#include <stdint.h>

typedef enum LmWeightFormat
{
	LM_FMT_BF16 = 0u,
	LM_FMT_FP8 = 1u,
	LM_FMT_MXFP8 = 2u,
	LM_FMT_NVFP4 = 3u,
	LM_FMT_MXFP4 = 4u,
	LM_FMT_BF16_B32 = 5u
} LmWeightFormat;

#ifdef __cplusplus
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
#endif
