#pragma once

#if !defined(LM_HOST_CUDA_PRELUDE)
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "build/skl2_norm_embedded.h"

#define NORM_SKL2_LAUNCH(dep, id, gx, gy, bx, sh, s, ...) \
	SPARK_GPU_LAUNCH(kNormSkl2Cubin, kNormSkl2Cubin, (uint64_t)sizeof(kNormSkl2Cubin), \
		(const char *)kNormSkl2Manifest, (uint64_t)sizeof(kNormSkl2Manifest), kNormSkl2Names, \
		(uint32_t)NORMSKL2_COUNT, (id), (gx), (gy), 1u, (bx), 1u, 1u, (dep), (sh), (s), __VA_ARGS__)

#endif
