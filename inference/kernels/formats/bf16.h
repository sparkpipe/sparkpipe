#pragma once

#include <stdint.h>

typedef enum LmWeightFormat
{
	LM_FMT_BF16 = 0u,
	LM_FMT_FP8 = 1u,
	LM_FMT_MXFP8 = 2u,
	LM_FMT_NVFP4 = 3u,
	LM_FMT_MXFP4 = 4u,
	LM_FMT_BF16_B32 = 5u,
	LM_FMT_F8C12 = 6u
} LmWeightFormat;
