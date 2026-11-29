#pragma once

#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "build/skl2_attn_shared_embedded.h"

#define ATTN_SHARED_SKL2_LAUNCH(dep, id, gx, gy, bx, sh, s, ...) \
	SPARK_GPU_LAUNCH(kAttnSharedSkl2Cubin, kAttnSharedSkl2Cubin, (uint64_t)sizeof(kAttnSharedSkl2Cubin), \
		(const char *)kAttnSharedSkl2Manifest, (uint64_t)sizeof(kAttnSharedSkl2Manifest), kAttnSharedSkl2Names, \
		(uint32_t)ATTNSHAREDSKL2_COUNT, (id), (gx), (gy), 1u, (bx), 1u, 1u, (dep), (sh), (s), __VA_ARGS__)

#ifdef __cplusplus
struct AttnSharedSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError AttnSharedSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared_bytes, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<AttnSharedSkl2BundleTag, Dependent>(
		kAttnSharedSkl2Cubin, (uint64_t)sizeof(kAttnSharedSkl2Cubin),
		(const char *)kAttnSharedSkl2Manifest, (uint64_t)sizeof(kAttnSharedSkl2Manifest),
		kAttnSharedSkl2Names, (uint32_t)ATTNSHAREDSKL2_COUNT, id, grid, dim3(block, 1u, 1u), shared_bytes, stream, args...);
}
#endif
