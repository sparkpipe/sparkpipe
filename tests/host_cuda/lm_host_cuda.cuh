#pragma once
#define LM_HOST_CUDA_PRELUDE 1


#include <math.h>
#include "cuda_fp16.h"
#include <string.h>
#include <stdint.h>

#ifndef LM_HOST_CUDA_WMMA_STUB
#define LM_HOST_CUDA_WMMA_STUB
namespace nvcuda
{
namespace wmma
{
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum { mem_row_major = 0 };
template <typename Use, int M, int N, int K, typename Element,
	typename Layout = void>
struct fragment { unsigned storage[8]; };
template <typename Fragment, typename Value> static inline void fill_fragment(Fragment &, Value) {}
template <typename Fragment, typename Pointer, typename Stride> static inline void load_matrix_sync(Fragment &, Pointer, Stride) {}
template <typename Pointer, typename Fragment, typename Stride, typename Layout> static inline void store_matrix_sync(Pointer, Fragment &, Stride, Layout) {}
template <typename Accum, typename A, typename B, typename C> static inline void mma_sync(Accum &, A &, B &, C &) {}
}
}
#endif

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __grid_constant__

struct LmHostDim3
{
	unsigned x, y, z;
	LmHostDim3(unsigned a = 1u, unsigned b = 1u, unsigned c = 1u) : x(a), y(b), z(c) {}
};

typedef LmHostDim3 dim3;

extern LmHostDim3 blockIdx;
extern LmHostDim3 threadIdx;
extern LmHostDim3 blockDim;
extern LmHostDim3 gridDim;

#define __shared__
#define __align__(bytes) __attribute__((aligned(bytes)))
#define LM_HOST_SHARED_BYTES 65536u

#define LM_HOST_WARP_LANES 1u
#define __syncthreads() ((void)0)
#define __syncthreads_or(predicate) ((predicate) != 0)
#define __syncwarp(...) ((void)0)

#define __expf(x) expf(x)
#define __logf(x) logf(x)
#define __powf(x, y) powf((x), (y))
#define __cosf(x) cosf(x)
#define __sinf(x) sinf(x)
#define __tanf(x) tanf(x)
#define __fdividef(x, y) ((x) / (y))

static inline float LmHostRsqrtf(float value) { return 1.0f / sqrtf(value); }
#define rsqrtf(x) LmHostRsqrtf(x)

static inline float __uint_as_float(unsigned bits)
{
	float out; memcpy(&out, &bits, sizeof(out)); return out;
}
static inline float __int_as_float(int bits)
{
	float out; memcpy(&out, &bits, sizeof(out)); return out;
}
static inline unsigned __float_as_uint(float value)
{
	unsigned bits; memcpy(&bits, &value, sizeof(bits)); return bits;
}
static inline int __float2int_rn(float value) { return (int)nearbyintf(value); }
static inline int __ffs(int value) { return __builtin_ffs(value); }
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { unsigned x, y; };
static inline uint2 make_uint2(unsigned x, unsigned y) { uint2 value = {x, y}; return value; }
struct uint4 { unsigned x, y, z, w; };
static inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { uint4 v; v.x = x; v.y = y; v.z = z; v.w = w; return v; }
static inline float2 make_float2(float a, float b) { float2 v; v.x = a; v.y = b; return v; }
static inline __half __ushort_as_half(unsigned short bits) { __half h; h.raw = bits; return h; }
static inline unsigned short __half_as_ushort(__half h) { return h.raw; }
static inline float __shfl_down_sync(unsigned, float, unsigned, int = 32) { return 0.0f; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __shfl_sync(unsigned, float value, int, int = 32) { return value; }
static inline float __shfl_xor_sync(unsigned, float value, int, int = 32) { return value; }
static inline unsigned __shfl_up_sync(unsigned, unsigned value, unsigned, int = 32) { return value; }
static inline unsigned __ballot_sync(unsigned, int predicate) { return predicate != 0 ? 1u : 0u; }
static inline int __popc(unsigned value) { return __builtin_popcount(value); }
static inline int __clz(unsigned value) { return value == 0u ? 32 : __builtin_clz(value); }
static inline unsigned __match_any_sync(unsigned, unsigned) { return 1u; }
static inline unsigned __reduce_max_sync(unsigned, unsigned value) { return value; }
static inline unsigned __reduce_min_sync(unsigned, unsigned value) { return value; }
static inline unsigned __reduce_add_sync(unsigned, unsigned value) { return value; }
static inline void __threadfence_block(void) {}

static inline unsigned long long __cvta_generic_to_shared(const void *p) { return (unsigned long long)p; }
static inline unsigned long long __cvta_generic_to_global(const void *p) { return (unsigned long long)p; }

static inline unsigned atomicAdd(unsigned *address, unsigned value)
{
	return __atomic_fetch_add(address, value, __ATOMIC_SEQ_CST);
}

static inline unsigned atomicOr(unsigned *address, unsigned value)
{
	return __atomic_fetch_or(address, value, __ATOMIC_SEQ_CST);
}
static inline int atomicAdd(int *address, int value)
{
	return __atomic_fetch_add(address, value, __ATOMIC_SEQ_CST);
}
static inline float atomicAdd(float *address, float value)
{
	float old = *address; *address = old + value; return old;
}
static inline unsigned atomicMax(unsigned *address, unsigned value)
{
	unsigned old = *address; if (value > old) *address = value; return old;
}
static inline unsigned long long atomicAdd(unsigned long long *address, unsigned long long value)
{
	return __atomic_fetch_add(address, value, __ATOMIC_SEQ_CST);
}

template <typename T> static inline T __ldg(const T *pointer) { return *pointer; }
template <typename T> static inline T __ldcs(const T *pointer) { return *pointer; }
template <typename T> static inline T __ldcg(const T *pointer) { return *pointer; }
static inline __half2 __floats2half2_rn(float low, float high)
{
	__half2 out;
	out.x = __float2half(low);
	out.y = __float2half(high);
	return out;
}
static inline float2 __half22float2(__half2 value)
{
	float2 out;
	out.x = __half2float(value.x);
	out.y = __half2float(value.y);
	return out;
}

typedef int cudaStream_t;
typedef int cudaError_t;
#define cudaSuccess 0
#define cudaErrorInvalidValue 1
#define cudaErrorNotSupported 801
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
#define LM_HOST_MULTIPROCESSORS 4
static inline cudaError_t cudaGetDevice(int *device) { *device = 0; return cudaSuccess; }
static inline cudaError_t cudaDeviceGetAttribute(int *value, cudaDeviceAttr attribute, int) { *value = attribute == cudaDevAttrMultiProcessorCount ? LM_HOST_MULTIPROCESSORS : 0; return cudaSuccess; }
template <typename Kernel> static inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *blocks, Kernel, int, size_t) { *blocks = 1; return cudaSuccess; }
static inline cudaError_t cudaPeekAtLastError(void) { return cudaSuccess; }
static inline cudaError_t cudaGetLastError(void) { return cudaSuccess; }
static inline cudaError_t cudaMemsetAsync(void *, int, unsigned long long, dim3) { return cudaSuccess; }
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };
static inline cudaError_t cudaMemcpy(void *destination, const void *source, size_t bytes, cudaMemcpyKind) { memcpy(destination, source, bytes); return cudaSuccess; }
typedef void *cudaEvent_t;
static inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
static inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }

#define SPARKPIPE_SPARK_GPU_H 1
typedef cudaError_t SparkGpuError;
typedef cudaStream_t SparkGpuStream;
typedef cudaEvent_t SparkGpuEvent;
typedef cudaMemcpyKind SparkGpuCopyKind;
typedef cudaDeviceAttr SparkGpuDeviceAttribute;
#define SPARK_GPU_SUCCESS cudaSuccess
#define SPARK_GPU_ERROR_INVALID_VALUE cudaErrorInvalidValue
#define SPARK_GPU_ERROR_NOT_SUPPORTED cudaErrorNotSupported
#define SPARK_GPU_COPY_HOST_TO_DEVICE cudaMemcpyHostToDevice
#define SPARK_GPU_COPY_DEVICE_TO_HOST cudaMemcpyDeviceToHost
#define SPARK_GPU_COPY_DEVICE_TO_DEVICE cudaMemcpyDeviceToDevice
#define SPARK_GPU_COPY_DEFAULT cudaMemcpyDefault
#define SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT cudaDevAttrMultiProcessorCount
#define SPARK_GPU_FUNCTION_ATTRIBUTE_MAX_DYNAMIC_SHARED_BYTES 8
#define SPARK_GPU_FUNCTION_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT 9
static inline cudaError_t SparkGpuFuncSetAttribute(const void *, int, int) { return cudaSuccess; }
#define SparkGpuGetDevice cudaGetDevice
#define SparkGpuDeviceGetAttribute cudaDeviceGetAttribute
#define SparkGpuOccupancyMaxActiveBlocksPerMultiprocessor cudaOccupancyMaxActiveBlocksPerMultiprocessor
#define SparkGpuPeekAtLastError cudaPeekAtLastError
#define SparkGpuGetLastError cudaGetLastError
#define SparkGpuMemsetAsync cudaMemsetAsync
#define SparkGpuMemcpy cudaMemcpy
#define SparkGpuEventRecord cudaEventRecord
#define SparkGpuStreamWaitEvent cudaStreamWaitEvent
typedef struct SparkGpuArg { union { const void *p; uint64_t u64; uint32_t u32; float f32; uint8_t u8; } v; const void *ext; uint16_t bytes, align; } SparkGpuArg;
static inline SparkGpuArg SparkGpuArgP(const void *x) { SparkGpuArg a; a.v.p = x; a.ext = 0; a.bytes = (uint16_t)sizeof(void *); a.align = (uint16_t)sizeof(void *); return a; }
static inline SparkGpuArg SparkGpuArgU32(uint32_t x) { SparkGpuArg a; a.v.u64 = 0u; a.v.u32 = x; a.ext = 0; a.bytes = 4u; a.align = 4u; return a; }
static inline SparkGpuArg SparkGpuArgU64(uint64_t x) { SparkGpuArg a; a.v.u64 = x; a.ext = 0; a.bytes = 8u; a.align = 8u; return a; }
static inline SparkGpuArg SparkGpuArgF32(float x) { SparkGpuArg a; a.v.u64 = 0u; a.v.f32 = x; a.ext = 0; a.bytes = 4u; a.align = 4u; return a; }
static inline SparkGpuArg SparkGpuArgU8(uint8_t x) { SparkGpuArg a; a.v.u64 = 0u; a.v.u8 = x; a.ext = 0; a.bytes = 1u; a.align = 1u; return a; }
static inline SparkGpuArg SparkGpuArgBuf(const void *p, uint16_t bytes, uint16_t align) { SparkGpuArg a; a.v.u64 = 0u; a.ext = p; a.bytes = bytes; a.align = align; return a; }
#define SG_P(x) SparkGpuArgP((const void *)(x))
#define SG_U32(x) SparkGpuArgU32((uint32_t)(x))
#define SG_U64(x) SparkGpuArgU64((uint64_t)(x))
#define SG_F32(x) SparkGpuArgF32((float)(x))
#define SG_U8(x) SparkGpuArgU8((uint8_t)(x))
#define SG_V(x) SparkGpuArgBuf(&(x), (uint16_t)sizeof(x), 8u)
#define SG_V_ALIGN(x, al) SparkGpuArgBuf(&(x), (uint16_t)sizeof(x), (uint16_t)(al))

#define LM_UNPAREN(...) __VA_ARGS__
#define LM_LAUNCH(kernel, grid, block, shared, stream, ...)                   \
	do {                                                                      \
		dim3 lm_grid = (grid);                                                \
		(void)(block); (void)(shared); (void)(stream);                        \
		blockDim = dim3(1u, 1u, 1u);                                          \
		gridDim = lm_grid;                                                    \
		threadIdx = dim3(0u, 0u, 0u);                                         \
		for (unsigned lm_z = 0u; lm_z < lm_grid.z; ++lm_z)                    \
			for (unsigned lm_y = 0u; lm_y < lm_grid.y; ++lm_y)                \
				for (unsigned lm_x = 0u; lm_x < lm_grid.x; ++lm_x)            \
				{                                                             \
					blockIdx = dim3(lm_x, lm_y, lm_z);                        \
					LM_UNPAREN kernel(__VA_ARGS__);                           \
				}                                                             \
	} while (0)

#define LM_LAUNCH_DEPENDENT(kernel, grid, block, shared, stream, ...) LM_LAUNCH(kernel, grid, block, shared, stream, __VA_ARGS__)

#define LM_HOST_LAUNCH(grid, kernel_call)                                     \
	do {                                                                      \
		dim3 lm_grid = (grid);                                                \
		blockDim = dim3(1u, 1u, 1u);                                          \
		gridDim = lm_grid;                                                    \
		threadIdx = dim3(0u, 0u, 0u);                                         \
		for (unsigned lm_z = 0u; lm_z < lm_grid.z; ++lm_z)                    \
			for (unsigned lm_y = 0u; lm_y < lm_grid.y; ++lm_y)                \
				for (unsigned lm_x = 0u; lm_x < lm_grid.x; ++lm_x)            \
				{                                                             \
					blockIdx = dim3(lm_x, lm_y, lm_z);                        \
					kernel_call;                                              \
				}                                                             \
	} while (0)
