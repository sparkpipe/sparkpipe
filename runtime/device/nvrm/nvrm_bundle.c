#include "nvrm_bundle.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct BundleRegistryEntry {
	char prefix[128];
	char arch[SPARK_SKL2_BUNDLE_ARCH_LEN];
	char **required_names;
	uint32_t required_count;
	SparkNvrmBundleSlot slot;
	struct BundleRegistryEntry *next;
} BundleRegistryEntry;

typedef struct BundleReloadItem {
	char prefix[128];
	char arch[SPARK_SKL2_BUNDLE_ARCH_LEN];
	char **required_names;
	uint32_t required_count;
	SparkNvrmBundleSlot *slot;
} BundleReloadItem;

typedef struct BundleSwapSpec {
	const char *path;
	const char *expected_arch;
	const char *const *required_names;
	uint32_t required_count;
} BundleSwapSpec;

static pthread_mutex_t nvrm_register_image_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t nvrm_bundle_serial = 0u;
static SparkStatus (*nvrm_bundle_sync_all_fn)(uint64_t);
static void (*nvrm_bundle_on_reload_fn)(void);
static pthread_mutex_t nvrm_bundle_live_lock = PTHREAD_MUTEX_INITIALIZER;
static SparkNvrmBundle *nvrm_bundle_live_head = NULL;
static pthread_mutex_t nvrm_bundle_reg_lock = PTHREAD_MUTEX_INITIALIZER;
static BundleRegistryEntry *nvrm_bundle_reg_head = NULL;
static char nvrm_bundle_override_dir[4096];
static int32_t nvrm_bundle_override_dir_set = 0;
static uint64_t nvrm_bundle_reg_generation = 0u;
static uint32_t nvrm_bundle_reg_active = 0u;
static _Thread_local char nvrm_bundle_tls_dir[4096];

static SparkDeviceKernel **bundle_alloc_kernels(uint32_t count)
{
	return (SparkDeviceKernel **)calloc(count, sizeof(SparkDeviceKernel *));
}

static SparkNvrmBundle *bundle_alloc_node(void)
{
	return (SparkNvrmBundle *)calloc(1u, sizeof(SparkNvrmBundle));
}

static BundleRegistryEntry *bundle_alloc_entry(void)
{
	return (BundleRegistryEntry *)calloc(1u, sizeof(BundleRegistryEntry));
}

static BundleReloadItem *bundle_alloc_reload_items(size_t count)
{
	return (BundleReloadItem *)calloc(count, sizeof(BundleReloadItem));
}

static void bundle_free_ptr(void *ptr)
{
	free(ptr);
}

static void bundle_free_names(char **names, uint32_t count)
{
	uint32_t index;
	if (names == NULL) {
		return;
	}
	for (index = 0u; index < count; ++index) {
		free(names[index]);
	}
	free(names);
}

static SparkStatus bundle_alloc_names(
	const char *const *src,
	uint32_t count,
	char ***out_names,
	uint32_t *out_count)
{
	char **dst;
	uint32_t index;
	*out_names = NULL;
	*out_count = 0u;
	if (!count) {
		return SPARK_STATUS_OK;
	}
	if (src == NULL) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	dst = (char **)calloc(count, sizeof(*dst));
	if (dst == NULL) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	for (index = 0u; index < count; ++index) {
		if (src[index] == NULL) {
			bundle_free_names(dst, index);
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		dst[index] = strdup(src[index]);
		if (dst[index] == NULL) {
			bundle_free_names(dst, index);
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
	}
	*out_names = dst;
	*out_count = count;
	return SPARK_STATUS_OK;
}

void SparkNvrmBundleSetHooks(SparkStatus (*sync_all)(uint64_t), void (*on_reload)(void))
{
	__atomic_store_n(&nvrm_bundle_sync_all_fn, sync_all, __ATOMIC_RELEASE);
	__atomic_store_n(&nvrm_bundle_on_reload_fn, on_reload, __ATOMIC_RELEASE);
}

SparkStatus SparkNvrmRegisterImage(
	const SparkNvrmMemoryImage *image,
	const char *owner,
	SparkDeviceLibrary **out_library)
{
	SparkStatus status;
	if (image == NULL || out_library == NULL) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (image->cubin == NULL || !image->cubin_bytes ||
		image->manifest == NULL || !image->manifest_bytes) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	*out_library = NULL;
	pthread_mutex_lock(&nvrm_register_image_lock);
	SparkNvrmMemoryLibrarySet(image);
	status = SparkDeviceLibraryLoad(out_library, "memory:skl2bin", owner != NULL ? owner : "skl2bin");
	SparkNvrmMemoryLibrarySet(NULL);
	pthread_mutex_unlock(&nvrm_register_image_lock);
	return status;
}

static SparkStatus NvrmBundleBind(SparkNvrmBundle *out)
{
	SparkNvrmMemoryImage img = {
		out->container.cubin, out->container.cubin_bytes,
		out->container.manifest, out->container.manifest_bytes
	};
	SparkStatus status;
	uint32_t count = out->container.header.kernel_count;
	uint32_t index;
	const char *owner;
	out->kernels = bundle_alloc_kernels(count);
	if (out->kernels == NULL) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	out->kernel_count = count;
	out->refcount = 1u;
	out->generation = __atomic_add_fetch(&nvrm_bundle_serial, 1u, __ATOMIC_ACQ_REL);
	owner = out->container.header.primitive_name[0] != '\0'
		? out->container.header.primitive_name : "skl2bin";
	status = SparkNvrmRegisterImage(&img, owner, &out->library);
	for (index = 0u; status == SPARK_STATUS_OK && index < count; ++index) {
		status = SparkDeviceKernelCreate(&out->kernels[index], out->library, out->container.kernel_names[index]);
	}
	if (status != SPARK_STATUS_OK) {
		SparkNvrmBundleUnload(out);
	}
	return status;
}

SparkStatus SparkNvrmBundleLoad(const char *path, SparkNvrmBundle *out)
{
	SparkStatus status;
	if (path == NULL || out == NULL) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	memset(out, 0, sizeof(*out));
	status = SparkSkl2BundleOpen(path, &out->container);
	return status == SPARK_STATUS_OK ? NvrmBundleBind(out) : status;
}

SparkStatus SparkNvrmBundleLoadMemory(const uint8_t *data, size_t data_bytes, SparkNvrmBundle *out)
{
	SparkStatus status;
	if (data == NULL || !data_bytes || out == NULL) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	memset(out, 0, sizeof(*out));
	status = SparkSkl2BundleOpenMemory(data, data_bytes, &out->container);
	return status == SPARK_STATUS_OK ? NvrmBundleBind(out) : status;
}

static uint32_t NvrmBundleUnloadKernels(
	SparkNvrmBundle *bundle,
	SparkStatus (*sync_all)(uint64_t))
{
	uint32_t busy = 0u;
	uint32_t index;
	for (index = 0u; index < bundle->kernel_count; ++index) {
		SparkStatus st;
		if (bundle->kernels[index] == NULL) {
			continue;
		}
		st = SparkDeviceKernelDestroy(bundle->kernels[index]);
		if (st == SPARK_STATUS_BUSY && sync_all != NULL &&
			sync_all(SPARK_DEVICE_WAIT_FOREVER) == SPARK_STATUS_OK) {
			st = SparkDeviceKernelDestroy(bundle->kernels[index]);
		}
		if (st == SPARK_STATUS_OK) {
			bundle->kernels[index] = NULL;
		} else {
			busy++;
			fprintf(stderr, "nvrm: bundle kernel destroy failed (status=%" PRId32 ")\n", (int32_t)st);
		}
	}
	return busy;
}

void SparkNvrmBundleUnload(SparkNvrmBundle *bundle)
{
	SparkStatus (*sync_all)(uint64_t) = __atomic_load_n(&nvrm_bundle_sync_all_fn, __ATOMIC_ACQUIRE);
	uint32_t busy = 0u;
	if (bundle == NULL) {
		return;
	}
	if (bundle->kernels != NULL) {
		busy = NvrmBundleUnloadKernels(bundle, sync_all);
		if (!busy) {
			bundle_free_ptr(bundle->kernels);
			bundle->kernels = NULL;
		}
	}
	if (bundle->library != NULL && !busy) {
		SparkStatus st = SparkDeviceLibraryUnload(bundle->library);
		if (st == SPARK_STATUS_BUSY && sync_all != NULL &&
			sync_all(SPARK_DEVICE_WAIT_FOREVER) == SPARK_STATUS_OK) {
			st = SparkDeviceLibraryUnload(bundle->library);
		}
		if (st == SPARK_STATUS_OK) {
			bundle->library = NULL;
		} else {
			busy++;
			fprintf(stderr, "nvrm: bundle library unload failed (status=%" PRId32 ")\n", (int32_t)st);
		}
	}
	if (!busy) {
		SparkSkl2BundleClose(&bundle->container);
		memset(bundle, 0, sizeof(*bundle));
	}
}

SparkNvrmBundle *SparkNvrmBundleAcquire(SparkNvrmBundle *bundle)
{
	if (bundle != NULL) {
		(void)__atomic_add_fetch(&bundle->refcount, 1u, __ATOMIC_ACQ_REL);
	}
	return bundle;
}

void SparkNvrmBundleRelease(SparkNvrmBundle *bundle)
{
	SparkNvrmBundle **pp;
	if (bundle == NULL || __atomic_sub_fetch(&bundle->refcount, 1u, __ATOMIC_ACQ_REL) != 0u) {
		return;
	}
	pthread_mutex_lock(&nvrm_bundle_live_lock);
	for (pp = &nvrm_bundle_live_head; *pp != NULL; pp = &(*pp)->live_next) {
		if (*pp == bundle) {
			__atomic_store_n(pp, bundle->live_next, __ATOMIC_RELEASE);
			break;
		}
	}
	pthread_mutex_unlock(&nvrm_bundle_live_lock);
	SparkNvrmBundleUnload(bundle);
	if (bundle->kernels == NULL && bundle->library == NULL) {
		bundle_free_ptr(bundle);
	}
}

SparkDeviceKernel *SparkNvrmBundleKernel(const SparkNvrmBundle *bundle, const char *name)
{
	uint32_t index;
	if (bundle == NULL || name == NULL ||
		bundle->kernels == NULL || bundle->container.kernel_names == NULL) {
		return NULL;
	}
	for (index = 0u; index < bundle->kernel_count; ++index) {
		if (strcmp(bundle->container.kernel_names[index], name) == 0) {
			return bundle->kernels[index];
		}
	}
	return NULL;
}

SparkStatus SparkNvrmBundleSlotInit(SparkNvrmBundleSlot *slot)
{
	if (slot == NULL) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	memset(slot, 0, sizeof(*slot));
	if (pthread_mutex_init(&slot->lock, NULL) != 0) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	slot->lock_initialized = 1;
	return SPARK_STATUS_OK;
}

void SparkNvrmBundleSlotDestroy(SparkNvrmBundleSlot *slot)
{
	if (slot == NULL) {
		return;
	}
	if (slot->lock_initialized) {
		SparkNvrmBundle *prev;
		pthread_mutex_lock(&slot->lock);
		prev = __atomic_exchange_n(&slot->active, NULL, __ATOMIC_ACQ_REL);
		pthread_mutex_unlock(&slot->lock);
		SparkNvrmBundleRelease(prev);
		pthread_mutex_destroy(&slot->lock);
	}
	memset(slot, 0, sizeof(*slot));
}

static SparkStatus NvrmBundleSyncForSwap(const SparkNvrmBundleSlot *slot, SparkGpuStream stream)
{
	SparkStatus (*sync_all)(uint64_t) = __atomic_load_n(&nvrm_bundle_sync_all_fn, __ATOMIC_ACQUIRE);
	if (stream != NULL) {
		return SparkGpuStreamSynchronize(stream) == SPARK_GPU_SUCCESS
			? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	if (sync_all != NULL && SparkNvrmBundleSlotActive(slot) != NULL &&
		sync_all(SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus NvrmBundleSwapChecked(
	SparkNvrmBundleSlot *slot,
	const BundleSwapSpec *spec,
	SparkGpuStream stream)
{
	SparkNvrmBundle *next;
	SparkNvrmBundle *prev;
	SparkStatus status;
	void (*on_reload)(void);
	if (slot == NULL || !slot->lock_initialized || spec == NULL || spec->path == NULL) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	next = bundle_alloc_node();
	if (next == NULL) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	status = SparkSkl2BundleOpen(spec->path, &next->container);
	if (status == SPARK_STATUS_OK && (spec->expected_arch != NULL || spec->required_count > 0u)) {
		status = SparkSkl2BundleVerifySymbols(
			&next->container, spec->expected_arch, spec->required_names, spec->required_count);
	}
	if (status == SPARK_STATUS_OK) {
		status = NvrmBundleBind(next);
	} else {
		SparkSkl2BundleClose(&next->container);
	}
	if (status != SPARK_STATUS_OK) {
		bundle_free_ptr(next);
		return status;
	}
	if (NvrmBundleSyncForSwap(slot, stream) != SPARK_STATUS_OK) {
		SparkNvrmBundleRelease(next);
		return SPARK_STATUS_INTERNAL_ERROR;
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
	if (on_reload != NULL) {
		on_reload();
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmBundleSwap(SparkNvrmBundleSlot *slot, const char *new_path, SparkGpuStream stream)
{
	BundleSwapSpec spec = {new_path, NULL, NULL, 0u};
	return NvrmBundleSwapChecked(slot, &spec, stream);
}

uint64_t SparkNvrmBundleSlotGeneration(const SparkNvrmBundleSlot *slot)
{
	return slot != NULL ? __atomic_load_n(&slot->generation, __ATOMIC_ACQUIRE) : 0u;
}

SparkNvrmBundle *SparkNvrmBundleSlotActive(const SparkNvrmBundleSlot *slot)
{
	return slot != NULL ? __atomic_load_n(&slot->active, __ATOMIC_ACQUIRE) : NULL;
}

SparkNvrmBundle *SparkNvrmBundleSlotAcquire(SparkNvrmBundleSlot *slot)
{
	SparkNvrmBundle *active;
	if (slot == NULL || !slot->lock_initialized) {
		return NULL;
	}
	pthread_mutex_lock(&slot->lock);
	active = SparkNvrmBundleAcquire(slot->active);
	pthread_mutex_unlock(&slot->lock);
	return active;
}

static const char *NvrmBundleDirLocked(void)
{
	const char *env;
	if (__atomic_load_n(&nvrm_bundle_override_dir_set, __ATOMIC_ACQUIRE) != 0) {
		return nvrm_bundle_override_dir[0] != '\0' ? nvrm_bundle_override_dir : NULL;
	}
	env = getenv(SPARK_NVRM_BUNDLE_OVERRIDE_ENV);
	return (env != NULL && env[0] != '\0') ? env : NULL;
}

static int32_t NvrmBundleBuildPath(const char *dir, const char *prefix, char *out, size_t out_cap)
{
	int32_t written;
	if (dir == NULL || dir[0] == '\0' || prefix == NULL || prefix[0] == '\0') {
		return 0;
	}
	written = (int32_t)snprintf(out, out_cap, "%s/%s.skl2bin", dir, prefix);
	return (written > 0 && (size_t)written < out_cap) ? 1 : 0;
}

static BundleRegistryEntry *NvrmBundleFindLocked(const char *prefix)
{
	BundleRegistryEntry *entry;
	for (entry = nvrm_bundle_reg_head; entry != NULL; entry = entry->next) {
		if (strcmp(entry->prefix, prefix) == 0) {
			return entry;
		}
	}
	return NULL;
}

SparkStatus SparkNvrmBundleOverrideDir(const char *dir)
{
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	if (dir == NULL || dir[0] == '\0') {
		nvrm_bundle_override_dir[0] = '\0';
		__atomic_store_n(&nvrm_bundle_override_dir_set, 0, __ATOMIC_RELEASE);
		pthread_mutex_unlock(&nvrm_bundle_reg_lock);
		return SPARK_STATUS_OK;
	}
	if (strlen(dir) >= sizeof(nvrm_bundle_override_dir)) {
		pthread_mutex_unlock(&nvrm_bundle_reg_lock);
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	snprintf(nvrm_bundle_override_dir, sizeof(nvrm_bundle_override_dir), "%s", dir);
	__atomic_store_n(&nvrm_bundle_override_dir_set, 1, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return SPARK_STATUS_OK;
}

size_t SparkNvrmOverrideCopy(char *out, size_t out_cap)
{
	size_t len = 0u;
	const char *dir;
	if (out == NULL || !out_cap) {
		return 0u;
	}
	out[0] = '\0';
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	dir = NvrmBundleDirLocked();
	if (dir != NULL && dir[0] != '\0') {
		int32_t written = (int32_t)snprintf(out, out_cap, "%s", dir);
		len = (written > 0 && (size_t)written < out_cap) ? (size_t)written : 0u;
		if (!len) {
			out[0] = '\0';
		}
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return len;
}

const char *SparkNvrmOverrideGet(void)
{
	const size_t len = SparkNvrmOverrideCopy(nvrm_bundle_tls_dir, sizeof(nvrm_bundle_tls_dir));
	return len ? nvrm_bundle_tls_dir : NULL;
}

static SparkStatus NvrmBundleCreateEntryLocked(
	const char *prefix, const char *arch, const char *const *names,
	uint32_t kernel_count, BundleRegistryEntry **out_entry)
{
	BundleRegistryEntry *entry = bundle_alloc_entry();
	SparkStatus status;
	if (entry == NULL) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	snprintf(entry->prefix, sizeof(entry->prefix), "%s", prefix);
	if (arch != NULL) {
		snprintf(entry->arch, sizeof(entry->arch), "%s", arch);
	}
	status = bundle_alloc_names(names, kernel_count, &entry->required_names, &entry->required_count);
	if (status == SPARK_STATUS_OK) {
		status = SparkNvrmBundleSlotInit(&entry->slot);
	}
	if (status != SPARK_STATUS_OK) {
		bundle_free_names(entry->required_names, entry->required_count);
		bundle_free_ptr(entry);
		return status;
	}
	entry->next = nvrm_bundle_reg_head;
	nvrm_bundle_reg_head = entry;
	*out_entry = entry;
	return SPARK_STATUS_OK;
}

static SparkStatus NvrmBundleEnsureEntryLocked(
	const char *prefix,
	const char *arch,
	const char *const *names,
	uint32_t kernel_count,
	BundleRegistryEntry **out_entry)
{
	BundleRegistryEntry *entry = NvrmBundleFindLocked(prefix);
	SparkStatus status;
	if (entry == NULL) {
		return NvrmBundleCreateEntryLocked(prefix, arch, names, kernel_count, out_entry);
	}
	if (!entry->required_count && kernel_count > 0u) {
		status = bundle_alloc_names(names, kernel_count, &entry->required_names, &entry->required_count);
		if (status != SPARK_STATUS_OK) {
			return status;
		}
		if (entry->arch[0] == '\0' && arch != NULL) {
			snprintf(entry->arch, sizeof(entry->arch), "%s", arch);
		}
	}
	*out_entry = entry;
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmBundleRegisterPrefix(
	const char *prefix,
	const char *arch,
	const char *const *names,
	uint32_t kernel_count,
	SparkNvrmBundleSlot **out_slot)
{
	char path[4096];
	char arch_copy[SPARK_SKL2_BUNDLE_ARCH_LEN];
	char **req_copy = NULL;
	uint32_t req_count = 0u;
	int32_t try_load = 0;
	BundleRegistryEntry *entry = NULL;
	SparkNvrmBundleSlot *slot = NULL;
	SparkStatus status;
	if (prefix == NULL || prefix[0] == '\0' || strlen(prefix) >= sizeof(entry->prefix)) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	arch_copy[0] = '\0';
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	status = NvrmBundleEnsureEntryLocked(prefix, arch, names, kernel_count, &entry);
	if (status != SPARK_STATUS_OK) {
		pthread_mutex_unlock(&nvrm_bundle_reg_lock);
		return status;
	}
	slot = &entry->slot;
	if (out_slot != NULL) {
		*out_slot = slot;
	}
	const char *dir = SparkNvrmBundleSlotActive(slot) == NULL ? NvrmBundleDirLocked() : NULL;
	if (dir != NULL && NvrmBundleBuildPath(dir, entry->prefix, path, sizeof(path)) != 0 &&
		access(path, R_OK) == 0) {
		snprintf(arch_copy, sizeof(arch_copy), "%s", entry->arch);
		status = bundle_alloc_names(
			(const char *const *)entry->required_names, entry->required_count, &req_copy, &req_count);
		try_load = (status == SPARK_STATUS_OK);
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	if (try_load) {
		BundleSwapSpec spec = { path, arch_copy[0] ? arch_copy : NULL, (const char *const *)req_copy, req_count };
		status = NvrmBundleSwapChecked(slot, &spec, NULL);
		if (status == SPARK_STATUS_OK) {
			__atomic_store_n(&nvrm_bundle_reg_active, 1u, __ATOMIC_RELEASE);
			(void)__atomic_add_fetch(&nvrm_bundle_reg_generation, 1u, __ATOMIC_ACQ_REL);
		}
	}
	bundle_free_names(req_copy, req_count);
	return status;
}

SparkNvrmBundleSlot *SparkNvrmBundleFindPrefix(const char *prefix)
{
	BundleRegistryEntry *entry;
	if (prefix == NULL || prefix[0] == '\0') {
		return NULL;
	}
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	entry = NvrmBundleFindLocked(prefix);
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return entry != NULL ? &entry->slot : NULL;
}

static void NvrmFillEmbeddedOut(const SparkNvrmEmbeddedSpec *s, const SparkNvrmBundle *a)
{
	if (s->key_io != NULL) *s->key_io = a->container.cubin;
	if (s->cubin_io != NULL) *s->cubin_io = a->container.cubin;
	if (s->cubin_bytes_io != NULL) *s->cubin_bytes_io = a->container.cubin_bytes;
	if (s->manifest_io != NULL) *s->manifest_io = a->container.manifest;
	if (s->manifest_bytes_io != NULL) *s->manifest_bytes_io = a->container.manifest_bytes;
}

SparkNvrmBundle *SparkNvrmAcquireEmbedded(const SparkNvrmEmbeddedSpec *s)
{
	SparkNvrmBundleSlot *slot = NULL;
	SparkNvrmBundle *active;
	if (s == NULL || s->prefix == NULL || s->prefix[0] == '\0') {
		return NULL;
	}
	if (__atomic_load_n(&nvrm_bundle_override_dir_set, __ATOMIC_ACQUIRE) == 0 &&
		getenv(SPARK_NVRM_BUNDLE_OVERRIDE_ENV) == NULL &&
		__atomic_load_n(&nvrm_bundle_reg_active, __ATOMIC_ACQUIRE) == 0u) {
		return NULL;
	}
	if (SparkNvrmBundleRegisterPrefix(s->prefix, s->arch, s->names, s->kernel_count, &slot) != SPARK_STATUS_OK ||
		slot == NULL) {
		return NULL;
	}
	active = SparkNvrmBundleSlotAcquire(slot);
	if (active == NULL || active->container.cubin == NULL || active->container.manifest == NULL) {
		SparkNvrmBundleRelease(active);
		return NULL;
	}
	NvrmFillEmbeddedOut(s, active);
	return active;
}

SparkNvrmBundle *SparkNvrmAcquireKey(const void *key)
{
	SparkNvrmBundle *found = NULL;
	SparkNvrmBundle *node;
	if (key == NULL || __atomic_load_n(&nvrm_bundle_live_head, __ATOMIC_ACQUIRE) == NULL) {
		return NULL;
	}
	pthread_mutex_lock(&nvrm_bundle_live_lock);
	for (node = nvrm_bundle_live_head; node != NULL && found == NULL; node = node->live_next) {
		uint32_t rc = __atomic_load_n(&node->refcount, __ATOMIC_RELAXED);
		while (node->container.cubin == key && rc) {
			if (__atomic_compare_exchange_n(
					&node->refcount, &rc, rc + 1u, 1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
				found = node;
				break;
			}
		}
	}
	pthread_mutex_unlock(&nvrm_bundle_live_lock);
	return found;
}

SparkNvrmBundle *SparkNvrmAcquireKernel(const char *kernel_name)
{
	SparkNvrmBundle *found = NULL;
	BundleRegistryEntry *entry;
	if (kernel_name == NULL || kernel_name[0] == '\0' ||
		__atomic_load_n(&nvrm_bundle_reg_active, __ATOMIC_ACQUIRE) == 0u) {
		return NULL;
	}
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	for (entry = nvrm_bundle_reg_head; entry != NULL && found == NULL; entry = entry->next) {
		SparkNvrmBundle *act = SparkNvrmBundleSlotAcquire(&entry->slot);
		if (act != NULL && SparkNvrmBundleKernel(act, kernel_name) != NULL) {
			found = act;
		} else {
			SparkNvrmBundleRelease(act);
		}
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	return found;
}

static SparkStatus NvrmBundleSnapshotLocked(
	char *dir_copy,
	size_t dir_cap,
	BundleReloadItem **out_items,
	size_t *out_count)
{
	const char *dir = NvrmBundleDirLocked();
	BundleRegistryEntry *entry;
	BundleReloadItem *items = NULL;
	size_t count = 0u;
	size_t idx = 0u;
	*out_items = NULL;
	*out_count = 0u;
	if (dir == NULL || dir[0] == '\0') {
		return SPARK_STATUS_OK;
	}
	snprintf(dir_copy, dir_cap, "%s", dir);
	for (entry = nvrm_bundle_reg_head; entry != NULL; entry = entry->next) {
		count++;
	}
	if (!count) {
		return SPARK_STATUS_OK;
	}
	items = bundle_alloc_reload_items(count);
	if (items == NULL) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	for (entry = nvrm_bundle_reg_head; entry != NULL; entry = entry->next, idx++) {
		SparkStatus st;
		snprintf(items[idx].prefix, sizeof(items[idx].prefix), "%s", entry->prefix);
		snprintf(items[idx].arch, sizeof(items[idx].arch), "%s", entry->arch);
		items[idx].slot = &entry->slot;
		st = bundle_alloc_names(
			(const char *const *)entry->required_names, entry->required_count,
			&items[idx].required_names, &items[idx].required_count);
		if (st != SPARK_STATUS_OK) {
			size_t cleanup;
			for (cleanup = 0u; cleanup < idx; ++cleanup) {
				bundle_free_names(items[cleanup].required_names, items[cleanup].required_count);
			}
			bundle_free_ptr(items);
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
	}
	*out_items = items;
	*out_count = count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmBundleReloadAll(SparkGpuStream stream)
{
	char dir_copy[4096];
	char path[4096];
	BundleReloadItem *items = NULL;
	size_t count = 0u;
	size_t index;
	SparkStatus status;
	SparkStatus first_err = SPARK_STATUS_OK;
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	status = NvrmBundleSnapshotLocked(dir_copy, sizeof(dir_copy), &items, &count);
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	if (status != SPARK_STATUS_OK || !count) {
		return status;
	}
	for (index = 0u; index < count; ++index) {
		if (NvrmBundleBuildPath(dir_copy, items[index].prefix, path, sizeof(path)) != 0 &&
			access(path, R_OK) == 0) {
			BundleSwapSpec spec = {
				path, items[index].arch[0] != '\0' ? items[index].arch : NULL,
				(const char *const *)items[index].required_names, items[index].required_count
			};
			SparkStatus st = NvrmBundleSwapChecked(items[index].slot, &spec, stream);
			if (st == SPARK_STATUS_OK) {
				__atomic_store_n(&nvrm_bundle_reg_active, 1u, __ATOMIC_RELEASE);
				(void)__atomic_add_fetch(&nvrm_bundle_reg_generation, 1u, __ATOMIC_ACQ_REL);
			} else if (first_err == SPARK_STATUS_OK) {
				first_err = st;
			}
		}
		bundle_free_names(items[index].required_names, items[index].required_count);
	}
	bundle_free_ptr(items);
	return first_err;
}

uint64_t SparkNvrmBundleGeneration(void)
{
	return __atomic_load_n(&nvrm_bundle_reg_generation, __ATOMIC_ACQUIRE);
}

SparkDeviceLibrary *SparkNvrmBundleAcquireLibrary(const char *kernel_name, SparkNvrmBundle **out_bundle)
{
	if (out_bundle == NULL) {
		return NULL;
	}
	*out_bundle = SparkNvrmAcquireKernel(kernel_name);
	return *out_bundle != NULL ? (*out_bundle)->library : NULL;
}

void SparkNvrmBundleRegistryReset(void)
{
	BundleRegistryEntry *cur;
	int32_t had_ov;
	uint32_t had_act;
	pthread_mutex_lock(&nvrm_bundle_reg_lock);
	cur = nvrm_bundle_reg_head;
	nvrm_bundle_reg_head = NULL;
	nvrm_bundle_override_dir[0] = '\0';
	had_ov = __atomic_exchange_n(&nvrm_bundle_override_dir_set, 0, __ATOMIC_ACQ_REL);
	had_act = __atomic_exchange_n(&nvrm_bundle_reg_active, 0u, __ATOMIC_ACQ_REL);
	if (cur != NULL || had_ov != 0 || had_act != 0u) {
		(void)__atomic_add_fetch(&nvrm_bundle_reg_generation, 1u, __ATOMIC_ACQ_REL);
	}
	pthread_mutex_unlock(&nvrm_bundle_reg_lock);
	while (cur != NULL) {
		BundleRegistryEntry *next = cur->next;
		SparkNvrmBundleSlotDestroy(&cur->slot);
		bundle_free_names(cur->required_names, cur->required_count);
		bundle_free_ptr(cur);
		cur = next;
	}
}
