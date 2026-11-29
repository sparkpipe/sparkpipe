#ifndef SPARKPIPE_SPARK_GPU_H
#define SPARKPIPE_SPARK_GPU_H
#ifdef SPARKPIPE_DEVICE_NVRM
#include "runtime/device/nvrm/spark_gpu_nvrm.h"
#else
#include "runtime/device/cuda/spark_gpu_cuda.h"
#endif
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
#ifdef __cplusplus
extern "C" {
#endif
SparkGpuError SparkGpuLaunchArgs(const void *bundle_key, const uint8_t *cubin, uint64_t cubin_bytes,
	const char *manifest, uint64_t manifest_bytes, const char *const *names, uint32_t kernel_count,
	uint32_t kernel_index, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
	uint32_t dependent, size_t shared_bytes, SparkGpuStream stream, const SparkGpuArg *args, uint32_t arg_count);
void *SparkGpuContextZeroBuffer(const void *key, size_t bytes);
#ifdef __cplusplus
}
template<typename... A>
static inline SparkGpuError SparkGpuLaunchPack(const void *k, const uint8_t *c, uint64_t cb, const char *m, uint64_t mb, const char *const *ns,
	uint32_t kc, uint32_t ki, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz, uint32_t dep, size_t sh, SparkGpuStream s, A... a)
{ const SparkGpuArg arr[sizeof...(A)] = { a... }; return SparkGpuLaunchArgs(k, c, cb, m, mb, ns, kc, ki, gx, gy, gz, bx, by, bz, dep, sh, s, arr, (uint32_t)sizeof...(A)); }
#define SPARK_GPU_LAUNCH(k, c, cb, m, mb, ns, kc, ki, gx, gy, gz, bx, by, bz, dep, sh, s, ...) \
	SparkGpuLaunchPack((k), (c), (cb), (m), (mb), (ns), (kc), (ki), (gx), (gy), (gz), (bx), (by), (bz), (dep), (sh), (s), __VA_ARGS__)
#else
#define SPARK_GPU_LAUNCH(k, c, cb, m, mb, ns, kc, ki, gx, gy, gz, bx, by, bz, dep, sh, s, ...) \
	SparkGpuLaunchArgs((k), (c), (cb), (m), (mb), (ns), (kc), (ki), (gx), (gy), (gz), (bx), (by), (bz), (dep), (sh), (s), \
		(const SparkGpuArg[]){ __VA_ARGS__ }, (uint32_t)(sizeof((const SparkGpuArg[]){ __VA_ARGS__ }) / sizeof(SparkGpuArg)))
#endif
#endif