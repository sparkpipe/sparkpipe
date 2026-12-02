#ifndef SPARKPIPE_TESTS_HOST_C_LM_HOST_C_H
#define SPARKPIPE_TESTS_HOST_C_LM_HOST_C_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/kernel_math.h"
#include "inference/kernels/scale.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define LM_HOST_MULTIPROCESSORS 4u
#define LM_HOST_RECORDED_GEMMS_MAX 4096u

static inline float LmBf16ToFloat(uint16_t bits) { return SparkMathBf16ToFloat(bits); }
static inline uint16_t LmFloatToBf16(float value) { return SparkMathFloatToBf16(value); }

typedef struct LmRecordedGemm
{
	const void *activation;
	const void *weight;
	const void *output;
	LmScaleTensor activation_scale;
	LmScaleTensor weight_scale;
	uint32_t input_dimension;
	uint32_t output_dimension;
	uint32_t packed_rows;
	uint32_t activation_stored_bits;
	uint32_t weight_stored_bits;
	uint32_t tile_k;
	uint32_t grouped;
	uint32_t indirect;
	uint32_t interleaved;
	char kernel_name[64];
}
LmRecordedGemm;

typedef int (*LmHostLaunchHookFn)(
	const char *name, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t bx, uint32_t by, uint32_t bz, size_t shared_bytes,
	const SparkGpuArg *args, uint32_t arg_count, SparkGpuError *out_err);

extern LmRecordedGemm lm_recorded_gemms[LM_HOST_RECORDED_GEMMS_MAX];
extern uint32_t lm_recorded_gemm_count;

void LmHostGemmReset(void);
void LmHostGemmPush(LmRecordedGemm record);
void LmHostGemmSetRecordOnly(int enable);
int LmHostGemmIsRecordOnly(void);
void LmHostSetLaunchHook(LmHostLaunchHookFn hook);
uint64_t LmHostLaunchCount(void);
void LmHostResetLaunchCount(void);

typedef void (*LmHostThreadKernelFn)(
	uint32_t bx, uint32_t by, uint32_t bz,
	uint32_t tx, uint32_t ntx, void *ctx);

void LmHostThreadsRun(
	uint32_t gx, uint32_t gy, uint32_t gz, uint32_t threads,
	LmHostThreadKernelFn fn, void *ctx);

#endif
