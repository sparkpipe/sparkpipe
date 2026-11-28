#pragma once

#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "build/skl2_norm_embedded.h"

struct NormSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<NormSkl2BundleTag, Dependent>(
		kNormSkl2Cubin, (uint64_t)sizeof(kNormSkl2Cubin),
		(const char *)kNormSkl2Manifest, (uint64_t)sizeof(kNormSkl2Manifest),
		kNormSkl2Names, (uint32_t)NORMSKL2_COUNT, id, grid, dim3(block, 1u, 1u), shared, stream, args...);
}
