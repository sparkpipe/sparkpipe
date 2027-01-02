#include <stdlib.h>

#include "runtime/device/nvrm/spark_gpu_nvrm.h"

static SparkGpuError MetalSt(SparkStatus st)
{
	if (!st)
		return SPARK_GPU_SUCCESS;
	if (st == SPARK_STATUS_INVALID_ARGUMENT)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return st == SPARK_STATUS_CAPACITY_EXCEEDED ? SPARK_GPU_ERROR_MEMORY_ALLOCATION : SPARK_GPU_ERROR_UNKNOWN;
}

const char *SparkGpuGetErrorString(SparkGpuError e)
{
	return !e ? "no error" : e == SPARK_GPU_ERROR_INVALID_VALUE ? "invalid argument"
		: e == SPARK_GPU_ERROR_MEMORY_ALLOCATION ? "out of memory" : "metal gpu error";
}

SparkGpuError SparkGpuDeviceGetStreamPriorityRange(int32_t *lo, int32_t *hi)
{
	if (lo)
		*lo = 0;
	if (hi)
		*hi = 0;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMalloc(void **p, size_t n)
{
	if (!p)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	*p = 0;
	return (!n || !posix_memalign(p, 4096u, n)) ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_MEMORY_ALLOCATION;
}

SparkGpuError SparkGpuHostAlloc(void **p, size_t n, uint32_t fl)
{
	(void)fl;
	return SparkGpuMalloc(p, n);
}

SparkGpuError SparkGpuHostGetDevicePointer(void **dp, void *hp, uint32_t fl)
{
	(void)fl;
	if (!dp)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	*dp = hp;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuFree(void *p)
{
	free(p);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuFreeHost(void *p)
{
	free(p);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamCreateWithFlags(SparkGpuStream *s, uint32_t fl)
{
	(void)fl;
	if (!s)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	SparkStatus st = SparkDeviceInitialize(0);
	if (st && st != SPARK_STATUS_DUPLICATE)
		return MetalSt(st);
	return MetalSt(SparkDeviceQueueCreate(s, "metal_residentd_stream"));
}

SparkGpuError SparkGpuStreamCreateWithPriority(SparkGpuStream *s, uint32_t fl, int32_t pr)
{
	(void)pr;
	return SparkGpuStreamCreateWithFlags(s, fl);
}

SparkGpuError SparkGpuStreamDestroy(SparkGpuStream s)
{
	return s ? MetalSt(SparkDeviceQueueDestroy(s)) : SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream s)
{
	return s ? MetalSt(SparkDeviceQueueWait(s, SPARK_DEVICE_WAIT_FOREVER)) : SPARK_GPU_SUCCESS;
}
