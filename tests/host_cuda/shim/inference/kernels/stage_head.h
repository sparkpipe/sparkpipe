#pragma once

#include_next "inference/kernels/stage_head.h"

#ifdef __cplusplus
static inline int32_t LmStageHeadSlice(const LmStageHeadRows &head, uint32_t rows, SparkGpuStream stream)
{
	return LmStageHeadSlicePtr(&head, rows, stream);
}
#endif
