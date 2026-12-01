#pragma once

#include "inference/kernels/formats/fp8.h"

#define LM_MXFP8_GROUP 32u

#ifdef __cplusplus
struct LmMxfp8 : LmFp8
{
	static constexpr uint32_t kScaleGroup = LM_MXFP8_GROUP;
	static constexpr LmWeightFormat kFormat = LM_FMT_MXFP8;
};
#endif
