#include "nvrm_bundle.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static pthread_mutex_t nvrm_register_image_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t nvrm_bundle_serial = 0u;
static SparkStatus (*nvrm_bundle_sync_all_fn)(uint64_t);
static void (*nvrm_bundle_on_reload_fn)(void);

void SparkNvrmBundleSetHooks(SparkStatus (*sync_all)(uint64_t), void (*on_reload)(void))
{
	__atomic_store_n(&nvrm_bundle_sync_all_fn, sync_all, __ATOMIC_RELEASE);
	__atomic_store_n(&nvrm_bundle_on_reload_fn, on_reload, __ATOMIC_RELEASE);
}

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
	SparkNvrmMemoryImage img = { out->container.cubin, out->container.cubin_bytes, out->container.manifest, out->container.manifest_bytes };
	SparkStatus status;
	uint32_t count = out->container.header.kernel_count;
	if ( (out->kernels = (SparkDeviceKernel **)calloc(count, sizeof(*out->kernels))) == NULL )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	out->kernel_count = count;
	out->refcount = 1u;
	out->generation = __atomic_add_fetch(&nvrm_bundle_serial, 1u, __ATOMIC_ACQ_REL);
	status = SparkNvrmRegisterImage(&img,
		out->container.header.primitive_name[0] != '\0' ? out->container.header.primitive_name : "skl2bin", &out->library);
	for (uint32_t i = 0u; status == SPARK_STATUS_OK && i < count; ++i)
		status = SparkDeviceKernelCreate(&out->kernels[i], out->library, out->container.kernel_names[i]);
	if ( status != SPARK_STATUS_OK ) SparkNvrmBundleUnload(out);
	return(status);
}

SparkStatus SparkNvrmBundleLoad(const char *path, SparkNvrmBundle *out)
{
	SparkStatus status;
	if ( path == NULL || out == NULL ) return(SPARK_STATUS_INVALID_ARGUMENT);
	memset(out, 0, sizeof(*out));
	status = SparkSkl2BundleOpen(path, &out->container);
	return(status == SPARK_STATUS_OK ? NvrmBundleBind(out) : status);
}

SparkStatus SparkNvrmBundleLoadMemory(const uint8_t *data, size_t data_bytes, SparkNvrmBundle *out)
{
	SparkStatus status;
	if ( data == NULL || data_bytes == 0u || out == NULL ) return(SPARK_STATUS_INVALID_ARGUMENT);
	memset(out, 0, sizeof(*out));
	status = SparkSkl2BundleOpenMemory(data, data_bytes, &out->container);
	return(status == SPARK_STATUS_OK ? NvrmBundleBind(out) : status);
}

void SparkNvrmBundleUnload(SparkNvrmBundle *bundle)
{
	SparkStatus (*sync_all)(uint64_t) = __atomic_load_n(&nvrm_bundle_sync_all_fn, __ATOMIC_ACQUIRE);
	uint32_t busy = 0u;
	if ( bundle == NULL ) return;
	if ( bundle->kernels != NULL ) {
		for (uint32_t i = 0u; i < bundle->kernel_count; ++i) {
			if ( bundle->kernels[i] == NULL ) continue;
			SparkStatus st = SparkDeviceKernelDestroy(bundle->kernels[i]);
			if ( st == SPARK_STATUS_BUSY && sync_all != NULL && sync_all(SPARK_DEVICE_WAIT_FOREVER) == SPARK_STATUS_OK )
				st = SparkDeviceKernelDestroy(bundle->kernels[i]);
			if ( st == SPARK_STATUS_OK ) bundle->kernels[i] = NULL;
			else { busy++; fprintf(stderr, "nvrm: bundle kernel destroy failed (status=%d)\n", (int)st); }
		}
		free(bundle->kernels);
	}
	if ( bundle->library != NULL && busy == 0u ) {
		SparkStatus st = SparkDeviceLibraryUnload(bundle->library);
		if ( st == SPARK_STATUS_BUSY && sync_all != NULL && sync_all(SPARK_DEVICE_WAIT_FOREVER) == SPARK_STATUS_OK )
			st = SparkDeviceLibraryUnload(bundle->library);
		if ( st != SPARK_STATUS_OK ) fprintf(stderr, "nvrm: bundle library unload failed (status=%d)\n", (int)st);
	}
	SparkSkl2BundleClose(&bundle->container);
	memset(bundle, 0, sizeof(*bundle));
}

static pthread_mutex_t nvrm_bundle_live_lock = PTHREAD_MUTEX_INITIALIZER;
static SparkNvrmBundle *nvrm_bundle_live_head = NULL;

SparkNvrmBundle *SparkNvrmBundleAcquire(SparkNvrmBundle *bundle)
{
	if ( bundle != NULL ) (void)__atomic_add_fetch(&bundle->refcount, 1u, __ATOMIC_ACQ_REL);
	return(bundle);
}

void SparkNvrmBundleRelease(SparkNvrmBundle *bundle)
{
	if ( bundle == NULL || __atomic_sub_fetch(&bundle->refcount, 1u, __ATOMIC_ACQ_REL) != 0u ) return;
	pthread_mutex_lock(&nvrm_bundle_live_lock);
	for (SparkNvrmBundle **pp = &nvrm_bundle_live_head; *pp != NULL; pp = &(*pp)->live_next)
		if ( *pp == bundle ) { __atomic_store_n(pp, bundle->live_next, __ATOMIC_RELEASE); break; }
	pthread_mutex_unlock(&nvrm_bundle_live_lock);
	SparkNvrmBundleUnload(bundle);
	free(bundle);
}

SparkDeviceKernel *SparkNvrmBundleKernel(const SparkNvrmBundle *bundle, const char *name)
{
	if ( bundle == NULL || name == NULL || bundle->kernels == NULL || bundle->container.kernel_names == NULL ) return(NULL);
	for (uint32_t i = 0u; i < bundle->kernel_count; ++i)
		if ( strcmp(bundle->container.kernel_names[i], name) == 0 ) return(bundle->kernels[i]);
	return(NULL);
}

SparkStatus SparkNvrmBundleSlotInit(SparkNvrmBundleSlot *slot)
{
	if ( slot == NULL ) return(SPARK_STATUS_INVALID_ARGUMENT);
	memset(slot, 0, sizeof(*slot));
	if ( pthread_mutex_init(&slot->lock, NULL) != 0 ) return(SPARK_STATUS_INTERNAL_ERROR);
	slot->lock_initialized = 1;
	return(SPARK_STATUS_OK);
}

void SparkNvrmBundleSlotDestroy(SparkNvrmBundleSlot *slot)
{
	if ( slot == NULL ) return;
	if ( slot->lock_initialized ) {
		pthread_mutex_lock(&slot->lock);
		SparkNvrmBundle *prev = __atomic_exchange_n(&slot->active, NULL, __ATOMIC_ACQ_REL);
		pthread_mutex_unlock(&slot->lock);
		SparkNvrmBundleRelease(prev);
		pthread_mutex_destroy(&slot->lock);
	}
	memset(slot, 0, sizeof(*slot));
}

static SparkStatus NvrmBundleSwapChecked(SparkNvrmBundleSlot *slot, const char *new_path, const char *expected_arch,
	const char *const *required_names, uint32_t required_count, SparkGpuStream stream)
{
	SparkNvrmBundle *next, *prev;
	SparkStatus status;
	SparkStatus (*sync_all)(uint64_t);
	void (*on_reload)(void);
	if ( slot == NULL || !slot->lock_initialized || new_path == NULL ) return(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (next = (SparkNvrmBundle *)calloc(1u, sizeof(*next))) == NULL ) return(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = SparkSkl2BundleOpen(new_path, &next->container);
	if ( status == SPARK_STATUS_OK && (expected_arch != NULL || required_count > 0u) )
		status = SparkSkl2BundleVerifySymbols(&next->container, expected_arch, required_names, required_count);
	if ( status == SPARK_STATUS_OK ) status = NvrmBundleBind(next);
	else SparkSkl2BundleClose(&next->container);
	if ( status != SPARK_STATUS_OK ) { free(next); return(status); }
	sync_all = __atomic_load_n(&nvrm_bundle_sync_all_fn, __ATOMIC_ACQUIRE);
	if ( (stream != NULL && SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS) ||
		(stream == NULL && sync_all != NULL && SparkNvrmBundleSlotActive(slot) != NULL &&
		sync_all(SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK) ) {
		SparkNvrmBundleRelease(next);
		return(SPARK_STATUS_INTERNAL_ERROR);
	}
	pthread_mutex_lock(&nvrm_bundle_live_lock);
	next->live_next = nvrm_bundle_live_head;
	__atomic_store_n(&nvrm_bundle_live_head, next, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&nvrm_bundle_live_lock);
	pthread_mutex_lock(&slot->lock);
	prev = __atomic_exchange_n(&slot->active, next, __ATOMIC_ACQ_REL);
	(void)__atomic_add_fetch(&slot->generation, 1u, __ATOMIC_ACQ_REL);
	pthread_mutex_unlock(&slot->lock);
	SparkNvrmBundleRelease(prev);
	on_reload = __atomic_load_n(&nvrm_bundle_on_reload_fn, __ATOMIC_ACQUIRE);
	if ( on_reload != NULL ) on_reload();
	return(SPARK_STATUS_OK);
}

SparkStatus SparkNvrmBundleSwap(SparkNvrmBundleSlot *slot, const char *new_path, SparkGpuStream stream)
{
	return(NvrmBundleSwapChecked(slot, new_path, NULL, NULL, 0u, stream));
}

uint64_t SparkNvrmBundleSlotGeneration(const SparkNvrmBundleSlot *slot)
{
	return(slot != NULL ? __atomic_load_n(&slot->generation, __ATOMIC_ACQUIRE) : 0u);
}

SparkNvrmBundle *SparkNvrmBundleSlotActive(const SparkNvrmBundleSlot *slot)
{
	return(slot != NULL ? __atomic_load_n(&slot->active, __ATOMIC_ACQUIRE) : NULL);
}

SparkNvrmBundle *SparkNvrmBundleSlotAcquire(SparkNvrmBundleSlot *slot)
{
	SparkNvrmBundle *active;
	if ( slot == NULL || !slot->lock_initialized ) return(NULL);
	pthread_mutex_lock(&slot->lock);
	active = SparkNvrmBundleAcquire(slot->active);
	pthread_mutex_unlock(&slot->lock);
	return(active);
}

typedef struct BundleRegistryEntry {
	char prefix[128], arch[SPARK_SKL2_BUNDLE_ARCH_LEN];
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
static _Thread_local char nvrm_bundle_tls_dir[4096];

static const char *NvrmBundleDirLocked(void)
{
	if ( __atomic_load_n(&nvrm_bundle_override_dir_set, __ATOMIC_ACQUIRE) != 0 )
		return(nvrm_bundle_override_dir[0] != '\0' ? nvrm_bundle_override_dir : NULL);
	const char *env = getenv(SPARK_NVRM_BUNDLE_OVERRIDE_ENV);
	return(env != NULL && env[0] != '\0' ? env : NULL);
}

static int NvrmBundleBuildPath(const char *dir, const char *prefix, char *out, size_t out_cap)
{
	if ( dir == NULL || dir[0] == '\0' || prefix == NULL || prefix[0] == '\0' ) return(0);
	int n = snprintf(out, out_cap, "%s/%s.skl2bin", dir, prefix);
	return(n > 0 && (size_t)n < out_cap);
}

static void NvrmBundleFreeNames(char **names, uint32_t count)
{
	if ( names == NULL ) return;
	for (uint32_t i = 0u; i < count; ++i) free(names[i]);
	free(names);
}

static SparkStatus NvrmBundleCopyNames(const char *const *src, uint32_t count, char ***out_names, uint32_t *out_count)
{
	*out_names = NULL; *out_count = 0u;
	if ( count == 0u ) return(SPARK_STATUS_OK);
	if ( src == NULL ) return(SPARK_STATUS_INVALID_ARGUMENT);
	char **dst = (char **)calloc(count, sizeof(*dst));
	if ( dst == NULL ) return(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (uint32_t i = 0u; i < count; ++i)
		if ( src[i] == NULL || (dst[i] = strdup(src[i])) == NULL ) {
			NvrmBundleFreeNames(dst, i);
			return(src[i] == NULL ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_CAPACITY_EXCEEDED);
		}
	*out_names = dst; *out_count = count;
	return(SPARK_STATUS_OK);
}

static BundleRegistryEntry *NvrmBundleFindLocked(const char *prefix)
{
	for (BundleRegistryEntry *e = nvrm_bundle_reg_head; e != NULL; e = e->next)
		if ( strcmp(e->prefix, prefix) == 0 ) return(e);
	return(NULL);
}

SparkStatus SparkNvrmBundleOverrideDir(const char *dir)
{
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	if ( dir == NULL || dir[0] == '\0' ) {
		nvrm_bundle_override_dir[0] = '\0';
		__atomic_store_n(&nvrm_bundle_override_dir_set, 0, __ATOMIC_RELEASE);
		pthread_mutex_unlock(&nvrm_bundle_reg_lock);
		return(SPARK_STATUS_OK);
	}
	if ( strlen(dir) >= sizeof(nvrm_bundle_override_dir) ) { pthread_mutex_unlock(&nvrm_bundle_reg_lock); return(SPARK_STATUS_INVALID_ARGUMENT); }
	snprintf(nvrm_bundle_override_dir, sizeof(nvrm_bundle_override_dir), "%s", dir);
	__atomic_store_n(&nvrm_bundle_override_dir_set, 1, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return(SPARK_STATUS_OK);
}

size_t SparkNvrmBundleOverrideDirCopy(char *out, size_t out_cap)
{
	size_t len = 0u;
	if ( out == NULL || out_cap == 0u ) return(0u);
	out[0] = '\0';
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	const char *dir = NvrmBundleDirLocked();
	if ( dir != NULL && dir[0] != '\0' ) {
		int n = snprintf(out, out_cap, "%s", dir);
		len = n > 0 && (size_t)n < out_cap ? (size_t)n : 0u;
		if ( len == 0u ) out[0] = '\0';
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return(len);
}

const char *SparkNvrmBundleOverrideDirGet(void)
{
	return(SparkNvrmBundleOverrideDirCopy(nvrm_bundle_tls_dir, sizeof(nvrm_bundle_tls_dir)) != 0u ? nvrm_bundle_tls_dir : NULL);
}

SparkStatus SparkNvrmBundleRegisterPrefix(const char *prefix, const char *arch, const char *const *names, uint32_t kernel_count,
	SparkNvrmBundleSlot **out_slot)
{
	char path[4096], arch_copy[SPARK_SKL2_BUNDLE_ARCH_LEN];
	char **req_copy = NULL;
	uint32_t req_count = 0u;
	int try_load = 0;
	BundleRegistryEntry *entry;
	SparkNvrmBundleSlot *slot = NULL;
	SparkStatus status = SPARK_STATUS_OK;
	if ( prefix == NULL || prefix[0] == '\0' || strlen(prefix) >= sizeof(entry->prefix) ) return(SPARK_STATUS_INVALID_ARGUMENT);
	arch_copy[0] = '\0';
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	if ( (entry = NvrmBundleFindLocked(prefix)) == NULL ) {
		if ( (entry = (BundleRegistryEntry *)calloc(1u, sizeof(*entry))) == NULL ) {
			pthread_mutex_unlock(&nvrm_bundle_reg_lock); return(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		snprintf(entry->prefix, sizeof(entry->prefix), "%s", prefix);
		if ( arch != NULL ) snprintf(entry->arch, sizeof(entry->arch), "%s", arch);
		status = NvrmBundleCopyNames(names, kernel_count, &entry->required_names, &entry->required_count);
		if ( status == SPARK_STATUS_OK ) status = SparkNvrmBundleSlotInit(&entry->slot);
		if ( status != SPARK_STATUS_OK ) {
			NvrmBundleFreeNames(entry->required_names, entry->required_count); free(entry);
			pthread_mutex_unlock(&nvrm_bundle_reg_lock); return(status);
		}
		entry->next = nvrm_bundle_reg_head; nvrm_bundle_reg_head = entry;
	} else if ( entry->required_count == 0u && kernel_count > 0u ) {
		status = NvrmBundleCopyNames(names, kernel_count, &entry->required_names, &entry->required_count);
		if ( status != SPARK_STATUS_OK ) { pthread_mutex_unlock(&nvrm_bundle_reg_lock); return(status); }
		if ( entry->arch[0] == '\0' && arch != NULL ) snprintf(entry->arch, sizeof(entry->arch), "%s", arch);
	}
	slot = &entry->slot;
	if ( out_slot != NULL ) *out_slot = slot;
	if ( SparkNvrmBundleSlotActive(slot) == NULL ) {
		const char *dir = NvrmBundleDirLocked();
		if ( dir != NULL && NvrmBundleBuildPath(dir, entry->prefix, path, sizeof(path)) && access(path, R_OK) == 0 ) {
			snprintf(arch_copy, sizeof(arch_copy), "%s", entry->arch);
			status = NvrmBundleCopyNames((const char *const *)entry->required_names, entry->required_count, &req_copy, &req_count);
			if ( status == SPARK_STATUS_OK ) try_load = 1;
		}
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	if ( try_load ) {
		status = NvrmBundleSwapChecked(slot, path, arch_copy[0] != '\0' ? arch_copy : NULL, (const char *const *)req_copy, req_count, NULL);
		if ( status == SPARK_STATUS_OK ) (void)__atomic_add_fetch(&nvrm_bundle_reg_generation, 1u, __ATOMIC_ACQ_REL);
	}
	NvrmBundleFreeNames(req_copy, req_count);
	return(status);
}

SparkNvrmBundleSlot *SparkNvrmBundleFindPrefix(const char *prefix)
{
	BundleRegistryEntry *entry;
	if ( prefix == NULL || prefix[0] == '\0' ) return(NULL);
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	entry = NvrmBundleFindLocked(prefix);
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return(entry != NULL ? &entry->slot : NULL);
}

SparkNvrmBundle *SparkNvrmBundleAcquireEmbedded(const char *prefix, const char *arch, const char *const *names, uint32_t kernel_count,
	const void **key_io, const uint8_t **cubin_io, uint64_t *cubin_bytes_io, const char **manifest_io, uint64_t *manifest_bytes_io)
{
	SparkNvrmBundleSlot *slot = NULL;
	SparkNvrmBundle *active;
	if ( prefix == NULL || prefix[0] == '\0' ) return(NULL);
	if ( __atomic_load_n(&nvrm_bundle_override_dir_set, __ATOMIC_ACQUIRE) == 0 && getenv(SPARK_NVRM_BUNDLE_OVERRIDE_ENV) == NULL &&
		__atomic_load_n(&nvrm_bundle_reg_generation, __ATOMIC_ACQUIRE) == 0u ) return(NULL);
	if ( SparkNvrmBundleRegisterPrefix(prefix, arch, names, kernel_count, &slot) != SPARK_STATUS_OK || slot == NULL ) return(NULL);
	active = SparkNvrmBundleSlotAcquire(slot);
	if ( active == NULL || active->container.cubin == NULL || active->container.manifest == NULL ) {
		SparkNvrmBundleRelease(active); return(NULL);
	}
	if ( key_io != NULL ) *key_io = active->container.cubin;
	if ( cubin_io != NULL ) *cubin_io = active->container.cubin;
	if ( cubin_bytes_io != NULL ) *cubin_bytes_io = active->container.cubin_bytes;
	if ( manifest_io != NULL ) *manifest_io = active->container.manifest;
	if ( manifest_bytes_io != NULL ) *manifest_bytes_io = active->container.manifest_bytes;
	return(active);
}

SparkNvrmBundle *SparkNvrmBundleAcquireByKey(const void *key)
{
	SparkNvrmBundle *found = NULL;
	if ( key == NULL || __atomic_load_n(&nvrm_bundle_live_head, __ATOMIC_ACQUIRE) == NULL ) return(NULL);
	pthread_mutex_lock(&nvrm_bundle_live_lock);
	for (SparkNvrmBundle *b = nvrm_bundle_live_head; b != NULL && found == NULL; b = b->live_next) {
		uint32_t rc = __atomic_load_n(&b->refcount, __ATOMIC_RELAXED);
		while ( b->container.cubin == key && rc != 0u )
			if ( __atomic_compare_exchange_n(&b->refcount, &rc, rc + 1u, 1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED) ) { found = b; break; }
	}
	pthread_mutex_unlock(&nvrm_bundle_live_lock);
	return(found);
}

SparkNvrmBundle *SparkNvrmBundleAcquireForKernel(const char *kernel_name)
{
	SparkNvrmBundle *found = NULL;
	if ( kernel_name == NULL || kernel_name[0] == '\0' || __atomic_load_n(&nvrm_bundle_reg_generation, __ATOMIC_ACQUIRE) == 0u ) return(NULL);
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	for (BundleRegistryEntry *e = nvrm_bundle_reg_head; e != NULL && found == NULL; e = e->next) {
		SparkNvrmBundle *act = SparkNvrmBundleSlotAcquire(&e->slot);
		if ( act != NULL && SparkNvrmBundleKernel(act, kernel_name) != NULL ) found = act;
		else SparkNvrmBundleRelease(act);
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return(found);
}

typedef struct BundleReloadItem {
	char prefix[128], arch[SPARK_SKL2_BUNDLE_ARCH_LEN];
	char **required_names;
	uint32_t required_count;
	SparkNvrmBundleSlot *slot;
} BundleReloadItem;

SparkStatus SparkNvrmBundleReloadAll(SparkGpuStream stream)
{
	char dir_copy[4096], path[4096];
	BundleReloadItem *items = NULL;
	size_t count = 0u, idx = 0u;
	SparkStatus first_err = SPARK_STATUS_OK;
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	const char *dir = NvrmBundleDirLocked();
	if ( dir == NULL || dir[0] == '\0' ) { pthread_mutex_unlock(&nvrm_bundle_reg_lock); return(SPARK_STATUS_OK); }
	snprintf(dir_copy, sizeof(dir_copy), "%s", dir);
	for (BundleRegistryEntry *e = nvrm_bundle_reg_head; e != NULL; e = e->next) count++;
	if ( count > 0u ) {
		if ( (items = (BundleReloadItem *)calloc(count, sizeof(*items))) == NULL ) {
			pthread_mutex_unlock(&nvrm_bundle_reg_lock); return(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		for (BundleRegistryEntry *e = nvrm_bundle_reg_head; e != NULL; e = e->next, idx++) {
			snprintf(items[idx].prefix, sizeof(items[idx].prefix), "%s", e->prefix);
			snprintf(items[idx].arch, sizeof(items[idx].arch), "%s", e->arch);
			items[idx].slot = &e->slot;
			if ( NvrmBundleCopyNames((const char *const *)e->required_names, e->required_count,
				&items[idx].required_names, &items[idx].required_count) != SPARK_STATUS_OK ) {
				for (size_t j = 0u; j < idx; ++j) NvrmBundleFreeNames(items[j].required_names, items[j].required_count);
				free(items); pthread_mutex_unlock(&nvrm_bundle_reg_lock); return(SPARK_STATUS_CAPACITY_EXCEEDED);
			}
		}
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	for (size_t i = 0u; i < count; ++i) {
		if ( NvrmBundleBuildPath(dir_copy, items[i].prefix, path, sizeof(path)) && access(path, R_OK) == 0 ) {
			SparkStatus st = NvrmBundleSwapChecked(items[i].slot, path, items[i].arch[0] != '\0' ? items[i].arch : NULL,
				(const char *const *)items[i].required_names, items[i].required_count, stream);
			if ( st == SPARK_STATUS_OK ) (void)__atomic_add_fetch(&nvrm_bundle_reg_generation, 1u, __ATOMIC_ACQ_REL);
			else if ( first_err == SPARK_STATUS_OK ) first_err = st;
		}
		NvrmBundleFreeNames(items[i].required_names, items[i].required_count);
	}
	free(items);
	return(first_err);
}

uint64_t SparkNvrmBundleGeneration(void) { return(__atomic_load_n(&nvrm_bundle_reg_generation, __ATOMIC_ACQUIRE)); }

SparkDeviceLibrary *SparkNvrmBundleAcquireLibrary(const char *kernel_name, SparkNvrmBundle **out_bundle)
{
	if ( out_bundle == NULL ) return(NULL);
	*out_bundle = SparkNvrmBundleAcquireForKernel(kernel_name);
	return(*out_bundle != NULL ? (*out_bundle)->library : NULL);
}

void SparkNvrmBundleRegistryReset(void)
{
	BundleRegistryEntry *cur;
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	cur = nvrm_bundle_reg_head; nvrm_bundle_reg_head = NULL;
	nvrm_bundle_override_dir[0] = '\0';
	__atomic_store_n(&nvrm_bundle_override_dir_set, 0, __ATOMIC_RELEASE);
	__atomic_store_n(&nvrm_bundle_reg_generation, 0u, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	while ( cur != NULL ) {
		BundleRegistryEntry *next = cur->next;
		SparkNvrmBundleSlotDestroy(&cur->slot);
		NvrmBundleFreeNames(cur->required_names, cur->required_count);
		free(cur); cur = next;
	}
}
