#pragma once

#include <stdint.h>

#include "runtime/device/nvrm/spark_gpu_nvrm.h"

#if defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include <string.h>
#if !defined(__CUDACC__)
struct dim3 {
	uint32_t x;
	uint32_t y;
	uint32_t z;
	constexpr dim3(uint32_t vx = 1u, uint32_t vy = 1u, uint32_t vz = 1u) : x(vx), y(vy), z(vz) {}
};
struct alignas(8) uint2 {
	uint32_t x;
	uint32_t y;
};
struct alignas(8) float2 {
	float x;
	float y;
};
struct alignas(16) uint4 {
	uint32_t x;
	uint32_t y;
	uint32_t z;
	uint32_t w;
};
#endif

struct LmLaunchConfig {
	dim3 grid;
	dim3 block;
	size_t shared;
	SparkGpuStream stream;
};

template<typename... Parameters>
constexpr uint32_t LmParameterBytes(void)
{
	uint32_t offset = 0u;
	((offset = (offset + (uint32_t)alignof(Parameters) - 1u) / (uint32_t)alignof(Parameters) *
		(uint32_t)alignof(Parameters) + (uint32_t)sizeof(Parameters)), ...);
	return(offset);
}

template<typename Parameter>
struct LmParameterOf {
	using Type = Parameter;
};

template<bool Enable>
struct LmLaunchIf {};

template<>
struct LmLaunchIf<true> {
	using Type = int32_t;
};

template<typename Parameter>
static inline void LmLayoutParameter(SparkDeviceParameter *layout, uint32_t &offset, uint32_t &index)
{
	uint32_t align = (uint32_t)alignof(Parameter);
	uint32_t bytes = (uint32_t)sizeof(Parameter);
	offset = (offset + align - 1u) / align * align;
	layout[index].offset = offset;
	layout[index].bytes = bytes;
	layout[index].align = align;
	offset += bytes;
	index++;
}

template<typename Parameter>
static inline void LmPackValue(uint8_t *packed, const SparkDeviceParameter *layout,
	uint32_t &index, const Parameter &value)
{
	memcpy(packed + layout[index++].offset, &value, sizeof(Parameter));
}

template<typename... Parameters>
struct LmParameterTable {
	SparkDeviceParameter items[sizeof...(Parameters) + 1u];
	uint32_t bytes;
};

template<typename... Parameters>
static inline LmParameterTable<Parameters...> LmBuildParameterTable(void)
{
	LmParameterTable<Parameters...> table = {};
	uint32_t offset = 0u;
	uint32_t index = 0u;
	(LmLayoutParameter<Parameters>(table.items, offset, index), ...);
	table.bytes = offset;
	return(table);
}

#ifdef __CUDACC__
template<typename... Arguments>
struct LmLaunchArgPack {
	static constexpr size_t kCount = sizeof...(Arguments);
};

template<typename... Arguments>
LmLaunchArgPack<Arguments...> LmLaunchCountArgs(Arguments...);

template<bool Dependent, typename... Parameters>
static SparkGpuError LmLaunchDirect(void (*kernel)(Parameters...), const LmLaunchConfig &cfg,
	typename LmParameterOf<Parameters>::Type... arguments)
{
	static const LmParameterTable<Parameters...> table = LmBuildParameterTable<Parameters...>();
	alignas(16) uint8_t packed[LmParameterBytes<Parameters...>() + 1u];
	const uint32_t shape[6] = {
		cfg.grid.x, cfg.grid.y, cfg.grid.z, cfg.block.x, cfg.block.y, cfg.block.z
	};
	uint32_t index = 0u;
	uint32_t count = (uint32_t)sizeof...(Parameters);
	(LmPackValue<Parameters>(packed, table.items, index, arguments), ...);
	if (Dependent) {
		return SparkNvrmLaunchDependent((const void *)kernel, shape, shape + 3,
			cfg.shared, cfg.stream, packed, table.items, count, table.bytes);
	}
	return SparkNvrmLaunchPacked((const void *)kernel, shape, shape + 3,
		cfg.shared, cfg.stream, packed, table.items, count, table.bytes);
}

template<bool Dependent, size_t ArgCount, typename DirectCall, typename Fallback, typename... Parameters,
	typename LmLaunchIf<(ArgCount == sizeof...(Parameters))>::Type = 0>
static SparkGpuError LmLaunchDispatch(int32_t, DirectCall &&direct, Fallback &&,
	void (*kernel)(Parameters...), const LmLaunchConfig &)
{
	return(direct(kernel));
}

template<bool Dependent, size_t ArgCount, typename DirectCall, typename Fallback, typename... Parameters,
	typename LmLaunchIf<(ArgCount < sizeof...(Parameters))>::Type = 0>
static SparkGpuError LmLaunchDispatch(int64_t, DirectCall &&, Fallback &&fallback,
	void (*kernel)(Parameters...), const LmLaunchConfig &cfg)
{
	alignas(16) uint8_t packed[LmParameterBytes<Parameters...>() + 1u];
	SparkDeviceParameter layout[sizeof...(Parameters) + 1u];
	const uint32_t shape[6] = {
		cfg.grid.x, cfg.grid.y, cfg.grid.z, cfg.block.x, cfg.block.y, cfg.block.z
	};
	uint32_t offset = 0u;
	uint32_t index = 0u;
	uint32_t count = (uint32_t)sizeof...(Parameters);
	SparkNvrmArgumentCapture capture = {
		packed, layout, count, 0u, 0u, 0u, {0u, 0u, 0u}, {0u, 0u, 0u}, 0u, 0, SPARK_GPU_SUCCESS
	};
	SparkNvrmArgumentCapture *previous;
	(LmLayoutParameter<Parameters>(layout, offset, index), ...);
	capture.bytes = offset;
	previous = SparkNvrmCaptureSet(&capture);
	fallback(0);
	(void)SparkNvrmCaptureSet(previous);
	if (capture.captured == 0u) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	if (Dependent) {
		return SparkNvrmLaunchDependent((const void *)kernel, shape, shape + 3,
			cfg.shared, cfg.stream, packed, layout, count, offset);
	}
	return SparkNvrmLaunchPacked((const void *)kernel, shape, shape + 3,
		cfg.shared, cfg.stream, packed, layout, count, offset);
}

template<bool Dependent, typename Fallback>
static SparkGpuError LmLaunchByPointers(const LmLaunchConfig &cfg, Fallback &&fallback)
{
	SparkNvrmArgumentCapture capture = {
		0, 0, 0u, 0u, 0u, Dependent ? 1u : 0u,
		{cfg.grid.x, cfg.grid.y, cfg.grid.z}, {cfg.block.x, cfg.block.y, cfg.block.z},
		cfg.shared, cfg.stream, SPARK_GPU_ERROR_INVALID_VALUE
	};
	SparkNvrmArgumentCapture *previous = SparkNvrmCaptureSet(&capture);
	fallback(0);
	(void)SparkNvrmCaptureSet(previous);
	return capture.captured != 0u ? capture.error : SPARK_GPU_ERROR_INVALID_VALUE;
}

template<typename Direct, typename Fallback>
static auto LmLaunchSelect(int32_t, Direct &&direct, Fallback &&) -> decltype(direct(0))
{
	return direct(0);
}

template<typename Direct, typename Fallback>
static SparkGpuError LmLaunchSelect(int64_t, Direct &&, Fallback &&fallback)
{
	return fallback(0);
}

#define LM_LAUNCH_CALL(dependent, kernel, grid, block, shared, stream, ...) \
	([&](auto __lm_run) -> SparkGpuError { \
		const LmLaunchConfig __lm_cfg = { \
			dim3(grid), dim3(block), (size_t)(shared), (stream) \
		}; \
		auto __lm_direct = [&](auto __lm_k) { \
			return LmLaunchDirect<dependent>(__lm_k, __lm_cfg, ##__VA_ARGS__); \
		}; \
		auto __lm_fb = [&](auto) { \
			LM_UNPAREN kernel<<<dim3(1u), dim3(1u)>>>(__VA_ARGS__); \
		}; \
		return LmLaunchSelect(__lm_run, \
			[&](auto __lm_z) -> decltype(LmLaunchDispatch<dependent, \
				decltype(LmLaunchCountArgs(__VA_ARGS__))::kCount>( \
				__lm_z, __lm_direct, __lm_fb, LM_UNPAREN kernel, __lm_cfg)) { \
				return LmLaunchDispatch<dependent, \
					decltype(LmLaunchCountArgs(__VA_ARGS__))::kCount>( \
					__lm_z, __lm_direct, __lm_fb, LM_UNPAREN kernel, __lm_cfg); \
			}, \
			[&](auto) { \
				return LmLaunchByPointers<dependent>(__lm_cfg, __lm_fb); \
			}); \
	}(0))

#define LM_LAUNCH(kernel, grid, block, shared, stream, ...) \
	((void)LM_LAUNCH_CALL(false, kernel, grid, block, shared, stream, ##__VA_ARGS__))
#define LM_LAUNCH_DEPENDENT(kernel, grid, block, shared, stream, ...) \
	LM_LAUNCH_CALL(true, kernel, grid, block, shared, stream, ##__VA_ARGS__)

#define LM_CLUSTER_PARAMS \
	void (*kernel)(Parameters...), dim3 grid, dim3 block, size_t shared, \
	SparkGpuStream stream, uint32_t cluster, uint32_t dependent, \
	typename LmParameterOf<Parameters>::Type... arguments

template<typename... Parameters>
static SparkGpuError LmLaunchClusterKernel(LM_CLUSTER_PARAMS)
{
	static const LmParameterTable<Parameters...> table = LmBuildParameterTable<Parameters...>();
	alignas(16) uint8_t packed[LmParameterBytes<Parameters...>() + 1u];
	const uint32_t shape[6] = {grid.x, grid.y, grid.z, block.x, block.y, block.z};
	uint32_t index = 0u;
	(LmPackValue<Parameters>(packed, table.items, index, arguments), ...);
	return SparkNvrmLaunchCluster(
		(const void *)kernel, shape, shape + 3, cluster, dependent, shared, stream,
		packed, table.items, (uint32_t)sizeof...(Parameters), table.bytes);
}
#endif

#define LM_EMBEDDED_PARAMS \
	const uint8_t *cubin, uint64_t cubin_bytes, const char *manifest, \
	uint64_t manifest_bytes, const char *const *names, uint32_t count, \
	uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, \
	Args... args

template<typename BundleTag, bool Dependent = true, typename... Args>
static inline SparkGpuError LmLaunchEmbedded(LM_EMBEDDED_PARAMS)
{
	static const LmParameterTable<Args...> table = LmBuildParameterTable<Args...>();
	alignas(16) uint8_t packed[LmParameterBytes<Args...>() + 1u];
	const uint32_t shape[6] = {grid.x, grid.y, grid.z, block.x, block.y, block.z};
	uint32_t index = 0u;
	(LmPackValue<Args>(packed, table.items, index, args), ...);
	return SparkNvrmLaunchEmbedded(
		cubin, cubin, cubin_bytes, manifest, manifest_bytes, names, count, id,
		shape, shape + 3, Dependent ? 1u : 0u, shared, stream,
		packed, table.items, (uint32_t)sizeof...(Args), table.bytes);
}
#endif

static inline int32_t LmSharedMemOptIn(const void *kernel, uint32_t shared_bytes)
{
	return SparkNvrmSharedMemoryOptIn(kernel, shared_bytes) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_ATTRIBUTE;
}

#define LmKernelSharedMemoryOptIn LmSharedMemOptIn
