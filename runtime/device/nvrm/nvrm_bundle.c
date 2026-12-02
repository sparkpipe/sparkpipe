#include "nvrm_bundle.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

static SparkStatus NvrmBundleSwapChecked(SparkNvrmBundleSlot *slot, const char *new_path, const char *expected_arch,
	const char *const *required_names, uint32_t required_count, SparkGpuStream stream)
{
	SparkNvrmBundle *next;
	SparkNvrmBundle *prev;
	SparkStatus status;
	if ( slot == NULL || !slot->lock_initialized || new_path == NULL )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	next = (SparkNvrmBundle *)calloc(1u, sizeof(*next));
	if ( next == NULL )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = SparkSkl2BundleOpen(new_path, &next->container);
	if ( status == SPARK_STATUS_OK && (expected_arch != NULL || required_count > 0u) )
		status = SparkSkl2BundleVerifySymbols(&next->container, expected_arch, required_names, required_count);
	if ( status == SPARK_STATUS_OK )
		status = NvrmBundleBind(next);
	else
		SparkSkl2BundleClose(&next->container);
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

SparkStatus SparkNvrmBundleSwap(SparkNvrmBundleSlot *slot, const char *new_path, SparkGpuStream stream)
{
	return(NvrmBundleSwapChecked(slot, new_path, NULL, NULL, 0u, stream));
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

typedef struct BundleRegistryEntry
{
	char prefix[128];
	char arch[SPARK_SKL2_BUNDLE_ARCH_LEN];
	char **required_names;
	uint32_t required_count;
	SparkNvrmBundleSlot slot;
	struct BundleRegistryEntry *next;
} BundleRegistryEntry;

static pthread_mutex_t nvrm_bundle_reg_lock = PTHREAD_MUTEX_INITIALIZER;
static BundleRegistryEntry *nvrm_bundle_reg_head = NULL;
static char nvrm_bundle_override_dir[4096];
static int nvrm_bundle_override_dir_set = 0;
static uint64_t nvrm_bundle_reg_generation = 0u;

static const char *NvrmBundleDirLocked(void)
{
	if ( nvrm_bundle_override_dir_set )
		return(nvrm_bundle_override_dir[0] != '\0' ? nvrm_bundle_override_dir : NULL);
	const char *env = getenv(SPARK_NVRM_BUNDLE_OVERRIDE_ENV);
	return(env != NULL && env[0] != '\0' ? env : NULL);
}

static int NvrmBundleBuildPath(const char *dir, const char *prefix, char *out, size_t out_cap)
{
	if ( dir == NULL || dir[0] == '\0' || prefix == NULL || prefix[0] == '\0' )
		return(0);
	int n = snprintf(out, out_cap, "%s/%s.skl2bin", dir, prefix);
	return(n > 0 && (size_t)n < out_cap);
}

static void NvrmBundleFreeNames(char **names, uint32_t count)
{
	if ( names == NULL )
		return;
	for (uint32_t i = 0u; i < count; ++i)
		free(names[i]);
	free(names);
}

static SparkStatus NvrmBundleCopyNames(const char *const *src, uint32_t count, char ***out_names, uint32_t *out_count)
{
	*out_names = NULL;
	*out_count = 0u;
	if ( count == 0u )
		return(SPARK_STATUS_OK);
	if ( src == NULL )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	char **dst = (char **)calloc(count, sizeof(*dst));
	if ( dst == NULL )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (uint32_t i = 0u; i < count; ++i)
	{
		if ( src[i] == NULL )
		{
			NvrmBundleFreeNames(dst, i);
			return(SPARK_STATUS_INVALID_ARGUMENT);
		}
		dst[i] = strdup(src[i]);
		if ( dst[i] == NULL )
		{
			NvrmBundleFreeNames(dst, i);
			return(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
	}
	*out_names = dst;
	*out_count = count;
	return(SPARK_STATUS_OK);
}

static BundleRegistryEntry *NvrmBundleFindLocked(const char *prefix)
{
	for (BundleRegistryEntry *e = nvrm_bundle_reg_head; e != NULL; e = e->next)
	{
		if ( strcmp(e->prefix, prefix) == 0 )
			return(e);
	}
	return(NULL);
}

SparkStatus SparkNvrmBundleOverrideDir(const char *dir)
{
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	if ( dir == NULL || dir[0] == '\0' )
	{
		nvrm_bundle_override_dir[0] = '\0';
		nvrm_bundle_override_dir_set = 0;
		pthread_mutex_unlock(&nvrm_bundle_reg_lock);
		return(SPARK_STATUS_OK);
	}
	if ( strlen(dir) >= sizeof(nvrm_bundle_override_dir) )
	{
		pthread_mutex_unlock(&nvrm_bundle_reg_lock);
		return(SPARK_STATUS_INVALID_ARGUMENT);
	}
	snprintf(nvrm_bundle_override_dir, sizeof(nvrm_bundle_override_dir), "%s", dir);
	nvrm_bundle_override_dir_set = 1;
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return(SPARK_STATUS_OK);
}

const char *SparkNvrmBundleOverrideDirGet(void)
{
	const char *res;
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	res = NvrmBundleDirLocked();
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return(res);
}

SparkStatus SparkNvrmBundleRegisterPrefix(const char *prefix, const char *arch, const char *const *names, uint32_t kernel_count,
	SparkNvrmBundleSlot **out_slot)
{
	char path[4096];
	int try_load = 0;
	BundleRegistryEntry *entry;
	SparkStatus status = SPARK_STATUS_OK;
	if ( prefix == NULL || prefix[0] == '\0' || strlen(prefix) >= sizeof(entry->prefix) )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	entry = NvrmBundleFindLocked(prefix);
	if ( entry == NULL )
	{
		entry = (BundleRegistryEntry *)calloc(1u, sizeof(*entry));
		if ( entry == NULL )
		{
			pthread_mutex_unlock(&nvrm_bundle_reg_lock);
			return(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		snprintf(entry->prefix, sizeof(entry->prefix), "%s", prefix);
		if ( arch != NULL )
			snprintf(entry->arch, sizeof(entry->arch), "%s", arch);
		status = NvrmBundleCopyNames(names, kernel_count, &entry->required_names, &entry->required_count);
		if ( status == SPARK_STATUS_OK )
			status = SparkNvrmBundleSlotInit(&entry->slot);
		if ( status != SPARK_STATUS_OK )
		{
			NvrmBundleFreeNames(entry->required_names, entry->required_count);
			free(entry);
			pthread_mutex_unlock(&nvrm_bundle_reg_lock);
			return(status);
		}
		entry->next = nvrm_bundle_reg_head;
		nvrm_bundle_reg_head = entry;
	}
	else if ( entry->required_count == 0u && kernel_count > 0u )
	{
		status = NvrmBundleCopyNames(names, kernel_count, &entry->required_names, &entry->required_count);
		if ( status != SPARK_STATUS_OK )
		{
			pthread_mutex_unlock(&nvrm_bundle_reg_lock);
			return(status);
		}
		if ( entry->arch[0] == '\0' && arch != NULL )
			snprintf(entry->arch, sizeof(entry->arch), "%s", arch);
	}
	if ( out_slot != NULL )
		*out_slot = &entry->slot;
	if ( SparkNvrmBundleSlotActive(&entry->slot) == NULL )
	{
		const char *dir = NvrmBundleDirLocked();
		if ( dir != NULL && NvrmBundleBuildPath(dir, entry->prefix, path, sizeof(path)) && access(path, R_OK) == 0 )
			try_load = 1;
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	if ( try_load )
	{
		status = NvrmBundleSwapChecked(&entry->slot, path,
			entry->arch[0] != '\0' ? entry->arch : NULL,
			(const char *const *)entry->required_names, entry->required_count, NULL);
		if ( status == SPARK_STATUS_OK )
			(void)__atomic_add_fetch(&nvrm_bundle_reg_generation, 1u, __ATOMIC_ACQ_REL);
	}
	return(status);
}

SparkNvrmBundleSlot *SparkNvrmBundleFindPrefix(const char *prefix)
{
	BundleRegistryEntry *entry;
	if ( prefix == NULL || prefix[0] == '\0' )
		return(NULL);
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	entry = NvrmBundleFindLocked(prefix);
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return(entry != NULL ? &entry->slot : NULL);
}

int SparkNvrmBundleResolveEmbedded(const char *prefix, const char *arch, const char *const *names, uint32_t kernel_count,
	const void **key_io, const uint8_t **cubin_io, uint64_t *cubin_bytes_io, const char **manifest_io, uint64_t *manifest_bytes_io)
{
	SparkNvrmBundleSlot *slot = NULL;
	SparkNvrmBundle *active;
	if ( prefix == NULL || prefix[0] == '\0' )
		return(0);
	if ( !nvrm_bundle_override_dir_set && getenv(SPARK_NVRM_BUNDLE_OVERRIDE_ENV) == NULL &&
		__atomic_load_n(&nvrm_bundle_reg_generation, __ATOMIC_ACQUIRE) == 0u )
		return(0);
	if ( SparkNvrmBundleRegisterPrefix(prefix, arch, names, kernel_count, &slot) != SPARK_STATUS_OK || slot == NULL )
		return(0);
	active = SparkNvrmBundleSlotActive(slot);
	if ( active == NULL || active->container.cubin == NULL || active->container.manifest == NULL )
		return(0);
	if ( key_io != NULL ) *key_io = active->container.cubin;
	if ( cubin_io != NULL ) *cubin_io = active->container.cubin;
	if ( cubin_bytes_io != NULL ) *cubin_bytes_io = active->container.cubin_bytes;
	if ( manifest_io != NULL ) *manifest_io = active->container.manifest;
	if ( manifest_bytes_io != NULL ) *manifest_bytes_io = active->container.manifest_bytes;
	return(1);
}

SparkStatus SparkNvrmBundleReloadAll(SparkGpuStream stream)
{
	char dir_copy[4096];
	char path[4096];
	BundleRegistryEntry **entries = NULL;
	size_t count = 0u;
	SparkStatus first_err = SPARK_STATUS_OK;
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	const char *dir = NvrmBundleDirLocked();
	if ( dir == NULL || dir[0] == '\0' )
	{
		pthread_mutex_unlock(&nvrm_bundle_reg_lock);
		return(SPARK_STATUS_OK);
	}
	snprintf(dir_copy, sizeof(dir_copy), "%s", dir);
	for (BundleRegistryEntry *e = nvrm_bundle_reg_head; e != NULL; e = e->next)
		count++;
	if ( count > 0u )
	{
		entries = (BundleRegistryEntry **)calloc(count, sizeof(*entries));
		if ( entries == NULL )
		{
			pthread_mutex_unlock(&nvrm_bundle_reg_lock);
			return(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		size_t idx = 0u;
		for (BundleRegistryEntry *e = nvrm_bundle_reg_head; e != NULL; e = e->next)
			entries[idx++] = e;
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	for (size_t i = 0u; i < count; ++i)
	{
		BundleRegistryEntry *e = entries[i];
		if ( !NvrmBundleBuildPath(dir_copy, e->prefix, path, sizeof(path)) || access(path, R_OK) != 0 )
			continue;
		SparkStatus st = NvrmBundleSwapChecked(&e->slot, path,
			e->arch[0] != '\0' ? e->arch : NULL,
			(const char *const *)e->required_names, e->required_count, stream);
		if ( st == SPARK_STATUS_OK )
			(void)__atomic_add_fetch(&nvrm_bundle_reg_generation, 1u, __ATOMIC_ACQ_REL);
		else if ( first_err == SPARK_STATUS_OK )
			first_err = st;
	}
	free(entries);
	return(first_err);
}

uint64_t SparkNvrmBundleGeneration(void)
{
	return(__atomic_load_n(&nvrm_bundle_reg_generation, __ATOMIC_ACQUIRE));
}

SparkDeviceLibrary *SparkNvrmBundleLookupLibrary(const char *kernel_name)
{
	SparkDeviceLibrary *found = NULL;
	if ( kernel_name == NULL || kernel_name[0] == '\0' )
		return(NULL);
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	for (BundleRegistryEntry *e = nvrm_bundle_reg_head; e != NULL && found == NULL; e = e->next)
	{
		SparkNvrmBundle *act = SparkNvrmBundleSlotActive(&e->slot);
		if ( act != NULL && SparkNvrmBundleKernel(act, kernel_name) != NULL )
			found = act->library;
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return(found);
}

void SparkNvrmBundleRegistryReset(void)
{
	BundleRegistryEntry *cur;
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	cur = nvrm_bundle_reg_head;
	nvrm_bundle_reg_head = NULL;
	nvrm_bundle_override_dir[0] = '\0';
	nvrm_bundle_override_dir_set = 0;
	__atomic_store_n(&nvrm_bundle_reg_generation, 0u, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	while ( cur != NULL )
	{
		BundleRegistryEntry *next = cur->next;
		SparkNvrmBundleSlotDestroy(&cur->slot);
		NvrmBundleFreeNames(cur->required_names, cur->required_count);
		free(cur);
		cur = next;
	}
}
