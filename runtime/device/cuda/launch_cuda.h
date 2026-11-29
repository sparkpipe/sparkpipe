#pragma once

#ifdef __CUDACC__
#include <cuda.h>
#include <mutex>
#include <utility>
#include <vector>
#include "sparkpipe/spark_gpu.h"
#include "runtime/device/embedded_manifest_args.h"

#define LM_LAUNCH(kernel, grid, block, shared, stream, ...) \
	LM_UNPAREN kernel<<<(grid), (block), (shared), (stream)>>>(__VA_ARGS__)

template<typename... Parameters, typename... Arguments>
static cudaError_t LmLaunchDependentKernel(void (*kernel)(Parameters...), dim3 grid, dim3 block, size_t shared, cudaStream_t stream, Arguments &&... arguments)
{
	cudaLaunchConfig_t config;
	cudaLaunchAttribute attribute;
	attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attribute.val.programmaticStreamSerializationAllowed = 1;
	config.gridDim = grid;
	config.blockDim = block;
	config.dynamicSmemBytes = shared;
	config.stream = stream;
	config.attrs = &attribute;
	config.numAttrs = 1u;
	return(cudaLaunchKernelEx(&config,kernel,std::forward<Arguments>(arguments)...));
}

#define LM_LAUNCH_DEPENDENT(kernel, grid, block, shared, stream, ...) \
	LmLaunchDependentKernel(LM_UNPAREN kernel, dim3(grid), dim3(block), (size_t)(shared), (stream), __VA_ARGS__)

template<typename... Parameters, typename... Arguments>
static cudaError_t LmLaunchClusterKernel(void (*kernel)(Parameters...), dim3 grid, dim3 block, size_t shared, cudaStream_t stream, uint32_t cluster, uint32_t dependent, Arguments &&... arguments)
{
	cudaLaunchConfig_t config;
	cudaLaunchAttribute attributes[2];
	attributes[0].id = cudaLaunchAttributeClusterDimension;
	attributes[0].val.clusterDim.x = cluster;
	attributes[0].val.clusterDim.y = 1u;
	attributes[0].val.clusterDim.z = 1u;
	attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attributes[1].val.programmaticStreamSerializationAllowed = 1;
	config.gridDim = grid;
	config.blockDim = block;
	config.dynamicSmemBytes = shared;
	config.stream = stream;
	config.attrs = attributes;
	config.numAttrs = dependent != 0u ? 2u : 1u;
	return(cudaLaunchKernelEx(&config,kernel,std::forward<Arguments>(arguments)...));
}

typedef struct LmKernelOptInEntry { const void *kernel; uint64_t device_mask; } LmKernelOptInEntry;

static int32_t LmKernelSharedMemoryOptIn(const void *kernel, uint32_t shared_bytes)
{
	static std::mutex grant_mutex;
	static LmKernelOptInEntry grants[LM_LAUNCH_MAX_OPTIN_KERNELS];
	static uint32_t grant_count = 0u;
	cudaError_t status;
	uint64_t device_bit;
	uint32_t index;
	int device_index;
	if ( kernel == 0 || cudaGetDevice(&device_index) != cudaSuccess || device_index < 0 || (uint32_t)device_index >= LM_LAUNCH_MAX_TRACKED_DEVICES )
		return LM_LAUNCH_ERR_ATTRIBUTE;
	device_bit = UINT64_C(1) << (uint32_t)device_index;
	std::lock_guard<std::mutex> lock(grant_mutex);
	for ( index = 0u; index < grant_count; index++ )
		if ( grants[index].kernel == kernel )
		{
			if ( (grants[index].device_mask & device_bit) != 0u ) return LM_LAUNCH_OK;
			break;
		}
	if ( index == grant_count )
	{
		if ( grant_count >= LM_LAUNCH_MAX_OPTIN_KERNELS ) return LM_LAUNCH_ERR_ATTRIBUTE;
		grants[grant_count].kernel = kernel;
		grants[grant_count++].device_mask = 0u;
	}
	status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared_bytes);
	if ( status == cudaSuccess ) grants[index].device_mask |= device_bit;
	return status == cudaSuccess ? LM_LAUNCH_OK : LM_LAUNCH_ERR_ATTRIBUTE;
}

static inline cudaError_t LmCudaResolveEmbedded(const void *key, const uint8_t *cubin, const char *manifest, uint64_t manifest_bytes,
	const char *const *names, uint32_t count, uint32_t id, size_t shared, CUfunction *out, SparkEmbeddedKernelLayout *layout_out)
{
	struct Slot { const void *key; CUcontext ctx; CUmodule mod; std::vector<CUfunction> fns; std::vector<uint32_t> max_dyn; std::vector<SparkEmbeddedKernelLayout> layouts; };
	static std::mutex lock;
	static std::vector<Slot> slots;
	CUcontext ctx = 0;
	if ( key == 0 || cubin == 0 || names == 0 || id >= count ) return cudaErrorInvalidValue;
	if ( (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == 0) && (cudaFree(0) != cudaSuccess || cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == 0) )
		return cudaErrorInvalidValue;
	std::lock_guard<std::mutex> guard(lock);
	Slot *slot = 0;
	for ( auto &s : slots ) if ( s.key == key && s.ctx == ctx ) { slot = &s; break; }
	if ( slot == 0 )
	{
		Slot ns = { key, ctx, 0, {}, {}, std::vector<SparkEmbeddedKernelLayout>(count) };
		if ( SparkEmbeddedManifestParse(manifest, manifest_bytes, names, count, ns.layouts.data()) == 0u ) return cudaErrorInvalidValue;
		CUstreamCaptureMode cm = CU_STREAM_CAPTURE_MODE_RELAXED;
		cuThreadExchangeStreamCaptureMode(&cm);
		CUresult mr = cuModuleLoadData(&ns.mod, cubin);
		if ( mr == CUDA_SUCCESS )
		{
			ns.fns.assign(count, 0); ns.max_dyn.assign(count, 49152u);
			for ( uint32_t i = 0u; i < count; ++i ) if ( (mr = cuModuleGetFunction(&ns.fns[i], ns.mod, names[i])) != CUDA_SUCCESS ) break;
		}
		cuThreadExchangeStreamCaptureMode(&cm);
		if ( mr != CUDA_SUCCESS ) return cudaErrorInvalidDeviceFunction;
		slots.push_back(std::move(ns));
		slot = &slots.back();
	}
	if ( shared > slot->max_dyn[id] )
	{
		CUstreamCaptureMode cm = CU_STREAM_CAPTURE_MODE_RELAXED;
		cuThreadExchangeStreamCaptureMode(&cm);
		CUresult ar = cuFuncSetAttribute(slot->fns[id], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)shared);
		cuThreadExchangeStreamCaptureMode(&cm);
		if ( ar != CUDA_SUCCESS ) return cudaErrorInvalidValue;
		slot->max_dyn[id] = (uint32_t)shared;
	}
	*out = slot->fns[id];
	*layout_out = slot->layouts[id];
	return cudaSuccess;
}

extern "C" __attribute__((weak)) SparkGpuError SparkGpuLaunchArgs(const void *bundle_key, const uint8_t *cubin, uint64_t cubin_bytes,
	const char *manifest, uint64_t manifest_bytes, const char *const *names, uint32_t kernel_count, uint32_t kernel_index,
	uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz, uint32_t dependent, size_t shared_bytes,
	SparkGpuStream stream, const SparkGpuArg *args, uint32_t arg_count)
{
	(void)cubin_bytes;
	CUfunction fn = 0;
	SparkEmbeddedKernelLayout layout;
	void *ptrs[SPARK_EMBEDDED_MAX_PARAMS];
	if ( arg_count > SPARK_EMBEDDED_MAX_PARAMS || (arg_count != 0u && args == 0) ) return cudaErrorInvalidValue;
	cudaError_t st = LmCudaResolveEmbedded(bundle_key, cubin, manifest, manifest_bytes, names, kernel_count, kernel_index, shared_bytes, &fn, &layout);
	if ( st != cudaSuccess ) return st;
	if ( SparkEmbeddedArgsValidate(&layout, names[kernel_index], args, arg_count) == 0u ) return cudaErrorInvalidValue;
	for ( uint32_t i = 0u; i < arg_count; ++i ) ptrs[i] = (void *)(args[i].ext != 0 ? args[i].ext : (const void *)&args[i].v);
	CUlaunchAttribute attr = {};
	attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
	attr.value.programmaticStreamSerializationAllowed = 1;
	CUlaunchConfig cfg = { gx, gy, gz, bx, by, bz, (unsigned int)shared_bytes, (CUstream)stream, dependent != 0u ? &attr : 0, dependent != 0u ? 1u : 0u };
	return cuLaunchKernelEx(&cfg, fn, ptrs, 0) == CUDA_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

extern "C" __attribute__((weak)) void *SparkGpuContextZeroBuffer(const void *key, size_t bytes)
{
	struct ZeroSlot { const void *key; CUcontext ctx; CUdeviceptr ptr; };
	static std::mutex lock;
	static std::vector<ZeroSlot> slots;
	CUcontext ctx = 0;
	if ( key == 0 || bytes == 0u ) return 0;
	if ( (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == 0) && (cudaFree(0) != cudaSuccess || cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == 0) )
		return 0;
	std::lock_guard<std::mutex> guard(lock);
	for ( const auto &s : slots ) if ( s.key == key && s.ctx == ctx ) return (void *)(uintptr_t)s.ptr;
	CUdeviceptr ptr = 0;
	if ( cuMemAlloc(&ptr, bytes) != CUDA_SUCCESS ) return 0;
	if ( cuMemsetD8(ptr, 0u, bytes) != CUDA_SUCCESS ) { (void)cuMemFree(ptr); return 0; }
	slots.push_back({ key, ctx, ptr });
	return (void *)(uintptr_t)ptr;
}

template<typename BundleTag, bool Dependent = true, typename... Args>
static inline cudaError_t LmLaunchEmbedded(const uint8_t *cubin, uint64_t cubin_bytes, const char *manifest, uint64_t manifest_bytes,
	const char *const *names, uint32_t count, uint32_t id, dim3 grid, dim3 block, size_t shared, cudaStream_t stream, Args... args)
{
	const SparkGpuArg packed[sizeof...(Args) + 1u] = { SparkGpuArgBuf(&args, (uint16_t)sizeof(args), (uint16_t)alignof(Args))... };
	return SparkGpuLaunchArgs(cubin, cubin, cubin_bytes, manifest, manifest_bytes, names, count, id,
		grid.x, grid.y, grid.z, block.x, block.y, block.z, Dependent ? 1u : 0u, shared, stream, packed, (uint32_t)sizeof...(Args));
}
#else
static int32_t LmKernelSharedMemoryOptIn(const void *kernel, uint32_t shared_bytes)
{
	(void)kernel;
	(void)shared_bytes;
	return(LM_LAUNCH_OK);
}
#endif
