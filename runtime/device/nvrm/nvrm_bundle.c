#include "nvrm_bundle.h"

#include <stdlib.h>
#include <string.h>

static pthread_mutex_t nvrm_register_image_lock = PTHREAD_MUTEX_INITIALIZER;

SparkStatus SparkNvrmRegisterImage(const SparkNvrmMemoryImage *image, const char *owner, SparkDeviceLibrary **out_library)
{
	SparkStatus status;
	if ( image == NULL || image->cubin == NULL || image->cubin_bytes == 0u ||
		image->manifest == NULL || image->manifest_bytes == 0u || out_library == NULL )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	*out_library = NULL;
	pthread_mutex_lock(&nvrm_register_image_lock);
	SparkNvrmMemoryLibrarySet(image);
	status = SparkDeviceLibraryLoad(out_library, "memory:skl2bin", owner != NULL ? owner : "skl2bin");
	SparkNvrmMemoryLibrarySet(NULL);
	pthread_mutex_unlock(&nvrm_register_image_lock);
	return(status);
}

static SparkStatus NvrmBundleBind(SparkNvrmBundle *out)
{
	SparkNvrmMemoryImage img;
	SparkStatus status;
	uint32_t count = out->container.header.kernel_count;
	img.cubin = out->container.cubin;
	img.cubin_bytes = out->container.cubin_bytes;
	img.manifest = out->container.manifest;
	img.manifest_bytes = out->container.manifest_bytes;
	out->kernels = (SparkDeviceKernel **)calloc(count, sizeof(*out->kernels));
	if ( out->kernels == NULL )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	out->kernel_count = count;
	status = SparkNvrmRegisterImage(&img,
		out->container.header.primitive_name[0] != '\0' ? out->container.header.primitive_name : "skl2bin",
		&out->library);
	for (uint32_t i = 0u; status == SPARK_STATUS_OK && i < count; ++i)
		status = SparkDeviceKernelCreate(&out->kernels[i], out->library, out->container.kernel_names[i]);
	if ( status != SPARK_STATUS_OK )
		SparkNvrmBundleUnload(out);
	return(status);
}

SparkStatus SparkNvrmBundleLoad(const char *path, SparkNvrmBundle *out)
{
	SparkStatus status;
	if ( path == NULL || out == NULL )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	memset(out, 0, sizeof(*out));
	status = SparkSkl2BundleOpen(path, &out->container);
	if ( status != SPARK_STATUS_OK )
		return(status);
	return(NvrmBundleBind(out));
}

SparkStatus SparkNvrmBundleLoadMemory(const uint8_t *data, size_t data_bytes, SparkNvrmBundle *out)
{
	SparkStatus status;
	if ( data == NULL || data_bytes == 0u || out == NULL )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	memset(out, 0, sizeof(*out));
	status = SparkSkl2BundleOpenMemory(data, data_bytes, &out->container);
	if ( status != SPARK_STATUS_OK )
		return(status);
	return(NvrmBundleBind(out));
}

void SparkNvrmBundleUnload(SparkNvrmBundle *bundle)
{
	if ( bundle == NULL )
		return;
	if ( bundle->kernels != NULL )
	{
		for (uint32_t i = 0u; i < bundle->kernel_count; ++i)
		{
			if ( bundle->kernels[i] != NULL )
				(void)SparkDeviceKernelDestroy(bundle->kernels[i]);
		}
		free(bundle->kernels);
	}
	if ( bundle->library != NULL )
		(void)SparkDeviceLibraryUnload(bundle->library);
	SparkSkl2BundleClose(&bundle->container);
	memset(bundle, 0, sizeof(*bundle));
}

SparkDeviceKernel *SparkNvrmBundleKernel(const SparkNvrmBundle *bundle, const char *name)
{
	if ( bundle == NULL || name == NULL || bundle->kernels == NULL || bundle->container.kernel_names == NULL )
		return(NULL);
	for (uint32_t i = 0u; i < bundle->kernel_count; ++i)
	{
		if ( strcmp(bundle->container.kernel_names[i], name) == 0 )
			return(bundle->kernels[i]);
	}
	return(NULL);
}

SparkStatus SparkNvrmBundleSlotInit(SparkNvrmBundleSlot *slot)
{
	if ( slot == NULL )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	memset(slot, 0, sizeof(*slot));
	if ( pthread_mutex_init(&slot->lock, NULL) != 0 )
		return(SPARK_STATUS_INTERNAL_ERROR);
	slot->lock_initialized = 1;
	return(SPARK_STATUS_OK);
}

void SparkNvrmBundleSlotDestroy(SparkNvrmBundleSlot *slot)
{
	SparkNvrmBundle *prev;
	if ( slot == NULL )
		return;
	if ( slot->lock_initialized )
	{
		pthread_mutex_lock(&slot->lock);
		prev = __atomic_exchange_n(&slot->active, NULL, __ATOMIC_ACQ_REL);
		pthread_mutex_unlock(&slot->lock);
		if ( prev != NULL )
		{
			SparkNvrmBundleUnload(prev);
			free(prev);
		}
		pthread_mutex_destroy(&slot->lock);
	}
	memset(slot, 0, sizeof(*slot));
}

SparkStatus SparkNvrmBundleSwap(SparkNvrmBundleSlot *slot, const char *new_path, SparkGpuStream stream)
{
	SparkNvrmBundle *next;
	SparkNvrmBundle *prev;
	SparkStatus status;
	if ( slot == NULL || !slot->lock_initialized || new_path == NULL )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	next = (SparkNvrmBundle *)calloc(1u, sizeof(*next));
	if ( next == NULL )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = SparkNvrmBundleLoad(new_path, next);
	if ( status != SPARK_STATUS_OK )
	{
		free(next);
		return(status);
	}
	pthread_mutex_lock(&slot->lock);
	if ( stream != NULL )
	{
		if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
		{
			pthread_mutex_unlock(&slot->lock);
			SparkNvrmBundleUnload(next);
			free(next);
			return(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	prev = __atomic_exchange_n(&slot->active, next, __ATOMIC_ACQ_REL);
	(void)__atomic_add_fetch(&slot->generation, 1u, __ATOMIC_ACQ_REL);
	pthread_mutex_unlock(&slot->lock);
	if ( prev != NULL )
	{
		SparkNvrmBundleUnload(prev);
		free(prev);
	}
	return(SPARK_STATUS_OK);
}

uint64_t SparkNvrmBundleSlotGeneration(const SparkNvrmBundleSlot *slot)
{
	if ( slot == NULL )
		return(0u);
	return(__atomic_load_n(&slot->generation, __ATOMIC_ACQUIRE));
}

SparkNvrmBundle *SparkNvrmBundleSlotActive(const SparkNvrmBundleSlot *slot)
{
	if ( slot == NULL )
		return(NULL);
	return(__atomic_load_n(&slot->active, __ATOMIC_ACQUIRE));
}
