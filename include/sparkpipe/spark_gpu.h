#ifndef SPARKPIPE_SPARK_GPU_H
#define SPARKPIPE_SPARK_GPU_H
#include "runtime/device/nvrm/spark_gpu_nvrm.h"
#if defined(__GNUC__) || defined(__clang__)
#define SPARK_GPU_AI static inline __attribute__((always_inline, unused))
#else
#define SPARK_GPU_AI static inline
#endif
typedef struct SparkGpuArg { union { const void *p;
    uint64_t u64;
    uint32_t u32;
    float f32;
    uint8_t u8;
    } v;
    const void *ext;
    uint16_t bytes, align;
    } SparkGpuArg;
SPARK_GPU_AI SparkGpuArg SparkGpuArgPtr(const void *x) {
    SparkGpuArg a;
    a.v.p = x;
    a.ext = 0;
    a.bytes = (uint16_t)sizeof(void *);
    a.align = (uint16_t)sizeof(void *);
    return a;
}
SPARK_GPU_AI SparkGpuArg SparkGpuArgWord(uint32_t x) {
    SparkGpuArg a;
    a.v.u64 = 0u;
    a.v.u32 = x;
    a.ext = 0;
    a.bytes = 4u;
    a.align = 4u;
    return a;
}
SPARK_GPU_AI SparkGpuArg SparkGpuArgQuad(uint64_t x) {
    SparkGpuArg a;
    a.v.u64 = x;
    a.ext = 0;
    a.bytes = 8u;
    a.align = 8u;
    return a;
}
SPARK_GPU_AI SparkGpuArg SparkGpuArgFloat(float x) {
    SparkGpuArg a;
    a.v.u64 = 0u;
    a.v.f32 = x;
    a.ext = 0;
    a.bytes = 4u;
    a.align = 4u;
    return a;
}
SPARK_GPU_AI SparkGpuArg SparkGpuArgByte(uint8_t x) {
    SparkGpuArg a;
    a.v.u64 = 0u;
    a.v.u8 = x;
    a.ext = 0;
    a.bytes = 1u;
    a.align = 1u;
    return a;
}
SPARK_GPU_AI SparkGpuArg SparkGpuArgBuf(const void *p, uint16_t bytes, uint16_t align) {
    SparkGpuArg a;
    a.v.u64 = 0u;
    a.ext = p;
    a.bytes = bytes;
    a.align = align;
    return a;
}
#define SparkGpuArgP SparkGpuArgPtr
#define SparkGpuArgU32 SparkGpuArgWord
#define SparkGpuArgU64 SparkGpuArgQuad
#define SparkGpuArgF32 SparkGpuArgFloat
#define SparkGpuArgU8 SparkGpuArgByte
#define SG_P(x) SparkGpuArgPtr((const void *)(x))
#define SG_U32(x) SparkGpuArgU32((uint32_t)(x))
#define SG_U64(x) SparkGpuArgU64((uint64_t)(x))
#define SG_F32(x) SparkGpuArgF32((float)(x))
#define SG_U8(x) SparkGpuArgU8((uint8_t)(x))
#define SG_V(x) SparkGpuArgBuf(&(x), (uint16_t)sizeof(x), 8u)
#define SG_V_ALIGN(x, al) SparkGpuArgBuf(&(x), (uint16_t)sizeof(x), (uint16_t)(al))
#ifdef __cplusplus
extern "C" {
#endif
#if defined(__OPTIMIZE__) && ((defined(__has_attribute) && __has_attribute(error)) || (defined(__GNUC__) && \
    !defined(__clang__)))
#define SPARK_GPU_ABI_ACTIVE 1
__attribute__((error("SparkGpu launch argument count mismatch"))) void SparkGpuAbiCountFail(void);
    __attribute__((error("SparkGpu launch argument width or alignment mismatch"))) void SparkGpuAbiParamFail(void);
    __attribute__((error("SparkGpu launch invalid kernel id"))) void SparkGpuAbiIdFail(void);
#define SPARK_GPU_ABI_P(a, i, prev, eb, \
    eo) do { if (__builtin_constant_p((a)[i].bytes) && (a)[i].bytes != (eb)) SparkGpuAbiParamFail(); \
    if (__builtin_constant_p((a)[i].align)) { uint32_t al_ = (a)[i].align ? (a)[i].align : 1u; \
    if (((prev) + al_ - 1u) / al_ * al_ != (eo)) SparkGpuAbiParamFail(); \
    } } while (0)
#endif
SparkGpuError SparkGpuLaunchArgs(const void *bundle_key, const uint8_t *cubin, uint64_t cubin_bytes,
    const char *manifest, uint64_t manifest_bytes, const char *const *names, uint32_t kernel_count,
    uint32_t kernel_index, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
        uint32_t dependent,
    size_t shared_bytes, SparkGpuStream stream, const SparkGpuArg *args, uint32_t arg_count);
void *SparkGpuContextZeroBuffer(const void *key, size_t bytes);
#ifdef __cplusplus
}
#endif
#define SPARK_GPU_LAUNCH(k, c, cb, m, mb, ns, kc, ki, gx, gy, gz, bx, by, bz, dep, sh, s, ...) \
	SparkGpuLaunchArgs((k), (c), (cb), (m), (mb), (ns), (kc), (ki), (gx), (gy), (gz), (bx), (by), (bz), (dep), (sh), (s), \
		(const SparkGpuArg[]){ __VA_ARGS__ }, (uint32_t)(sizeof((const SparkGpuArg[]){ __VA_ARGS__ }) / sizeof(SparkGpuArg)))
#endif
