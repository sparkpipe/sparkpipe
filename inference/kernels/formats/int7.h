#pragma once

#include <stdint.h>

#define LM_INT7_VALUES_PER_GROUP 8u
#define LM_INT7_BYTES_PER_GROUP 7u

#ifdef __cplusplus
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
#endif
