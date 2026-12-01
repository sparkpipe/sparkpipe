#pragma once

#if !defined(LM_HOST_CUDA_PRELUDE)
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "build/skl2_head_embedded.h"

#define HEAD_SKL2_LAUNCH(dep, id, gx, gy, bx, sh, s, ...) \
	SPARK_GPU_LAUNCH(kHeadSkl2Cubin, kHeadSkl2Cubin, (uint64_t)sizeof(kHeadSkl2Cubin), \
		(const char *)kHeadSkl2Manifest, (uint64_t)sizeof(kHeadSkl2Manifest), kHeadSkl2Names, \
		(uint32_t)HEADSKL2_COUNT, (id), (gx), (gy), 1u, (bx), 1u, 1u, (dep), (sh), (s), __VA_ARGS__)

#endif
