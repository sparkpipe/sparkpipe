#pragma once

#if defined(__CUDACC__) && !defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/dependent_launch.cuh"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "build/skl2_route_embedded.h"

struct RouteSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError RouteSkl2Launch(uint32_t id, dim3 grid, uint32_t block, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<RouteSkl2BundleTag, Dependent>(
		kRouteSkl2Cubin, (uint64_t)sizeof(kRouteSkl2Cubin),
		(const char *)kRouteSkl2Manifest, (uint64_t)sizeof(kRouteSkl2Manifest),
		kRouteSkl2Names, (uint32_t)ROUTESKL2_COUNT, id, grid, dim3(block, 1u, 1u), 0u, stream, args...);
}
#endif
