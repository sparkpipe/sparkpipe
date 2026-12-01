#ifndef SPARKPIPE_RUNTIME_DEVICE_NVRM_NVRM_BUNDLE_H
#define SPARKPIPE_RUNTIME_DEVICE_NVRM_NVRM_BUNDLE_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#include "nvrm_register.h"
#include "spark_gpu_nvrm.h"
#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_skl2_bundle.h"
#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SparkNvrmBundle
{
	SparkSkl2Bundle container;
	SparkDeviceLibrary *library;
	SparkDeviceKernel **kernels;
	uint32_t kernel_count;
} SparkNvrmBundle;

typedef struct SparkNvrmBundleSlot
{
	pthread_mutex_t lock;
	int lock_initialized;
	SparkNvrmBundle *active;
	uint64_t generation;
} SparkNvrmBundleSlot;

SparkStatus SparkNvrmRegisterImage(const SparkNvrmMemoryImage *image, const char *owner, SparkDeviceLibrary **out_library);
SparkStatus SparkNvrmBundleLoad(const char *path, SparkNvrmBundle *out);
SparkStatus SparkNvrmBundleLoadMemory(const uint8_t *data, size_t data_bytes, SparkNvrmBundle *out);
void SparkNvrmBundleUnload(SparkNvrmBundle *bundle);
SparkDeviceKernel *SparkNvrmBundleKernel(const SparkNvrmBundle *bundle, const char *name);

SparkStatus SparkNvrmBundleSlotInit(SparkNvrmBundleSlot *slot);
void SparkNvrmBundleSlotDestroy(SparkNvrmBundleSlot *slot);
SparkStatus SparkNvrmBundleSwap(SparkNvrmBundleSlot *slot, const char *new_path, SparkGpuStream stream);
uint64_t SparkNvrmBundleSlotGeneration(const SparkNvrmBundleSlot *slot);
SparkNvrmBundle *SparkNvrmBundleSlotActive(const SparkNvrmBundleSlot *slot);

#ifdef __cplusplus
}
#endif

#endif
