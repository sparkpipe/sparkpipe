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
	uint32_t refcount;
	uint64_t generation;
	struct SparkNvrmBundle *live_next;
} SparkNvrmBundle;

typedef struct SparkNvrmBundleSlot
{
	pthread_mutex_t lock;
	int32_t lock_initialized;
	SparkNvrmBundle *active;
	uint64_t generation;
} SparkNvrmBundleSlot;

SparkStatus SparkNvrmRegisterImage(const SparkNvrmMemoryImage *image, const char *owner,
	SparkDeviceLibrary **out_library);
SparkStatus SparkNvrmBundleLoad(const char *path, SparkNvrmBundle *out);
SparkStatus SparkNvrmBundleLoadMemory(const uint8_t *data, size_t data_bytes, SparkNvrmBundle *out);
void SparkNvrmBundleUnload(SparkNvrmBundle *bundle);
SparkNvrmBundle *SparkNvrmBundleAcquire(SparkNvrmBundle *bundle);
void SparkNvrmBundleRelease(SparkNvrmBundle *bundle);
SparkDeviceKernel *SparkNvrmBundleKernel(const SparkNvrmBundle *bundle, const char *name);

SparkStatus SparkNvrmBundleSlotInit(SparkNvrmBundleSlot *slot);
void SparkNvrmBundleSlotDestroy(SparkNvrmBundleSlot *slot);
SparkStatus SparkNvrmBundleSwap(SparkNvrmBundleSlot *slot, const char *new_path, SparkGpuStream stream);
uint64_t SparkNvrmBundleSlotGeneration(const SparkNvrmBundleSlot *slot);
SparkNvrmBundle *SparkNvrmBundleSlotActive(const SparkNvrmBundleSlot *slot);
SparkNvrmBundle *SparkNvrmBundleSlotAcquire(SparkNvrmBundleSlot *slot);

#define SPARK_NVRM_BUNDLE_OVERRIDE_ENV "SPARKPIPE_SKL2_BUNDLE_DIR"

SparkStatus SparkNvrmBundleOverrideDir(const char *dir);
const char *SparkNvrmOverrideGet(void);
size_t SparkNvrmOverrideCopy(char *out, size_t out_cap);
SparkStatus SparkNvrmBundleRegisterPrefix(const char *prefix, const char *arch, const char *const *names,
	uint32_t kernel_count, SparkNvrmBundleSlot **out_slot);
SparkNvrmBundleSlot *SparkNvrmBundleFindPrefix(const char *prefix);
#ifndef SPARK_NVRM_EMBEDDED_SPEC_DEFINED
#define SPARK_NVRM_EMBEDDED_SPEC_DEFINED
typedef struct SparkNvrmEmbeddedSpec
{
	const char *prefix;
	const char *arch;
	const char *const *names;
	uint32_t kernel_count;
	const void **key_io;
	const uint8_t **cubin_io;
	uint64_t *cubin_bytes_io;
	const char **manifest_io;
	uint64_t *manifest_bytes_io;
} SparkNvrmEmbeddedSpec;
#endif

SparkNvrmBundle *SparkNvrmAcquireEmbedded(const SparkNvrmEmbeddedSpec *spec);
SparkNvrmBundle *SparkNvrmAcquireKey(const void *key);
SparkNvrmBundle *SparkNvrmAcquireKernel(const char *kernel_name);
SparkStatus SparkNvrmBundleReloadAll(SparkGpuStream stream);
uint64_t SparkNvrmBundleGeneration(void);
SparkDeviceLibrary *SparkNvrmBundleAcquireLibrary(const char *kernel_name, SparkNvrmBundle **out_bundle);
void SparkNvrmBundleSetHooks(SparkStatus (*sync_all)(uint64_t), void (*on_reload)(void));
void SparkNvrmBundleRegistryReset(void);

#ifdef __cplusplus
}
#endif

#define SparkNvrmBundleOverrideDirCopy SparkNvrmOverrideCopy
#define SparkNvrmBundleOverrideDirGet SparkNvrmOverrideGet
#define SparkNvrmBundleAcquireByKey SparkNvrmAcquireKey
#define SparkNvrmBundleAcquireForKernel SparkNvrmAcquireKernel
#ifndef SparkNvrmBundleAcquireEmbedded
#define SparkNvrmBundleAcquireEmbedded(pfx, arch, nms, cnt, key, cub, cb, man, mb) \
	SparkNvrmAcquireEmbedded(&(const SparkNvrmEmbeddedSpec){ \
		(pfx), (arch), (nms), (cnt), (key), (cub), (cb), (man), (mb) })
#endif

#endif
