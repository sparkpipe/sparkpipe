#pragma once

#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#ifdef SKL2_ALLREDUCE_EMBEDDED_HEADER
#include SKL2_ALLREDUCE_EMBEDDED_HEADER
#else
#include "build/skl2_allreduce_embedded.h"
#endif

#define ALLREDUCE_SKL2_LAUNCH(id, dep, gx, gy, gz, bx, s, ...) \
	SPARK_GPU_LAUNCH(kAllReduceSkl2Cubin, kAllReduceSkl2Cubin, (uint64_t)sizeof(kAllReduceSkl2Cubin), \
		(const char *)kAllReduceSkl2Manifest, (uint64_t)sizeof(kAllReduceSkl2Manifest), kAllReduceSkl2Names, \
		(uint32_t)ALLREDUCESKL2_COUNT, (id), (gx), (gy), (gz), (bx), 1u, 1u, (dep), 0u, (s), __VA_ARGS__)

#ifdef __cplusplus
struct AllReduceSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError SparkTpAllReduceSkl2Launch(uint32_t id, dim3 grid, uint32_t block, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<AllReduceSkl2BundleTag, Dependent>(
		kAllReduceSkl2Cubin, (uint64_t)sizeof(kAllReduceSkl2Cubin),
		(const char *)kAllReduceSkl2Manifest, (uint64_t)sizeof(kAllReduceSkl2Manifest),
		kAllReduceSkl2Names, (uint32_t)ALLREDUCESKL2_COUNT, id, grid, dim3(block, 1u, 1u), 0u, stream, args...);
}
#endif
