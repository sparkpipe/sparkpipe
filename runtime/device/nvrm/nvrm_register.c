#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__linux__)
#include <link.h>
#endif
#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_bundle.h"
#include "runtime/device/nvrm/nvrm_launch.h"
#include "runtime/device/nvrm/nvrm_manifest.h"
#include "runtime/device/nvrm/nvrm_names.h"
#include "runtime/device/nvrm/nvrm_register.h"
#include "runtime/device/nvrm/spark_gpu_nvrm.h"

#define REGISTER_PATH_BYTES 4096u
#define REGISTER_TABLE_START 1024u
#define REGISTER_GROW_START 16u
#define REGISTER_CUBIN_SUFFIX ".cubin"
#define REGISTER_MANIFEST_SUFFIX ".manifest"
#define REGISTER_OWNER "registered kernels"
#define REG_LONG_PATH "a kernel path is longer than 4096 bytes"
#define REGISTER_PROVIDER_ENV "SPARKPIPE_KERNEL_PROVIDER"
#define REGISTER_OVERLAY_DIR_ENV "SPARKPIPE_SKL_CUBIN_DIR"
#define REGISTER_OVERLAY_STATS_ENV "SPARKPIPE_SKL_OVERLAY_STATS"
typedef struct RegisterCubin {
	char *path;
	SparkDeviceLibrary *library;
} RegisterCubin;
typedef struct RegisterAbi {
	SparkNvrmParameter *parameters;
	uint32_t parameter_count, parameter_bytes, max_threads, clustered, cluster[3], cluster_limit;
} RegisterAbi;
typedef struct RegisterName {
	char name[SPARK_NVRM_SHORT_NAME_BYTES];
	uint32_t cubin, overlay_cubin, overlay_index, overlaid;
	const char *file;
	RegisterAbi abi;
	uint64_t direct_launches, program_launches;
} RegisterName;
typedef struct RegisterCatalog {
	RegisterCubin *cubins;
	uint32_t cubin_count, cubin_capacity;
	RegisterName *names;
	uint32_t name_count, name_capacity;
} RegisterCatalog;
typedef struct RegisterOverlay {
	uint32_t loaded, active, stats_enabled;
	RegisterCatalog catalog;
	SparkStatus status;
	char failure[SPARK_NVRM_REGISTER_FAILURE_BYTES];
} RegisterOverlay;
struct SparkNvrmModule {
	char *path;
	RegisterCatalog catalog;
	uint32_t binaries;
	SparkStatus status;
	char failure[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	SparkNvrmModule *next;
};
typedef struct RegisterEntry {
	const void *host;
	SparkNvrmModule *module;
	char name[SPARK_NVRM_SHORT_NAME_BYTES];
	uint32_t cubin, overlay_index, overlaid, variable;
	SparkDeviceKernel *kernel;
	SparkNvrmBundle *bundle;
	SparkStatus base_status, status;
	char failure[SPARK_NVRM_REGISTER_FAILURE_BYTES];
} RegisterEntry;
typedef struct RegisterBinary {
	SparkNvrmModule *module;
} RegisterBinary;
typedef struct RegisterParsedCubin {
	uint32_t state;
	SparkNvrmCubin cubin;
} RegisterParsedCubin;
static pthread_mutex_t reg_mu = PTHREAD_MUTEX_INITIALIZER;
static SparkNvrmModule *reg_mods;
static RegisterEntry **reg_tbl;
static uint32_t reg_cap, reg_cnt, reg_ov_atexit, reg_ov_rec;
static RegisterOverlay reg_ov;
static uint64_t reg_gen = 1u;
uint64_t SparkNvrmRegisteredGeneration(void) {
	return __atomic_load_n(&reg_gen, __ATOMIC_ACQUIRE) + SparkNvrmBundleGeneration();
}
static SparkStatus RegRefuse(SparkStatus code, const char *op, const char *owner, const char *text) {
	const SparkStatus st = SparkDeviceRecordError(code, op, owner, 0, text);
	SPARK_FAIL(st);
}
static SparkStatus RegErr(SparkStatus code, const char *text) {
	return RegRefuse(code, "kernel_register", REGISTER_OWNER, text);
}
static SparkStatus RegOom(void) {
	return RegErr(SPARK_STATUS_CAPACITY_EXCEEDED, "out of host memory for the kernel registry");
}
static SparkStatus RegNoHost(void) {
	return RegRefuse(SPARK_STATUS_NOT_FOUND, "kernel_launch", REGISTER_OWNER,
		"no module registered a kernel or variable at that host address");
}
static SparkStatus ModuleFail(SparkNvrmModule *mod, SparkStatus code, const char *text) {
	mod->status = code;
	snprintf(mod->failure, sizeof(mod->failure), "%s", text);
	fprintf(stderr, "nvrm: kernel module %s: %s\n", mod->path, text);
	return RegErr(code, text);
}
static SparkStatus RegOvFail(SparkStatus code, const char *text) {
	reg_ov.status = code;
	snprintf(reg_ov.failure, sizeof(reg_ov.failure), "%s", text);
	fprintf(stderr, "nvrm: skl-overlay: %s\n", text);
	return RegErr(code, text);
}
static SparkStatus RegFail(SparkNvrmModule *mod, SparkStatus code, const char *text) {
	return mod != 0 ? ModuleFail(mod, code, text) : RegOvFail(code, text);
}
static SparkStatus RegScanOom(SparkNvrmModule *m) {
	return RegFail(m, SPARK_STATUS_CAPACITY_EXCEEDED, "out of host memory for the kernel registry");
}
static SparkStatus RegGrow(void **tbl, uint32_t *cap, uint32_t cnt, size_t elem) {
	void *grown;
	uint32_t want;
	if (cnt < *cap) return SPARK_STATUS_OK;
	if (cnt == UINT32_MAX || *cap > UINT32_MAX / 2u) return RegOom();
	want = *cap != 0u ? *cap * 2u : REGISTER_GROW_START;
	if (elem != 0u && (size_t)want > SIZE_MAX / elem) return RegOom();
	grown = realloc(*tbl, (size_t)want * elem);
	if (grown == 0) return RegOom();
	*tbl = grown;
	*cap = want;
	return SPARK_STATUS_OK;
}
static uint32_t RegEnds(const char *text, const char *suffix) {
	const size_t len = strlen(text), tail = strlen(suffix);
	return (len > tail && strcmp(text + len - tail, suffix) == 0) ? 1u : 0u;
}
static int32_t RegNameCmp(const void *left, const void *right) {
	return strcmp(((const RegisterName *)left)->name, ((const RegisterName *)right)->name);
}
static int32_t RegNameFileCmp(const void *left, const void *right) {
	const int32_t name = RegNameCmp(left, right);
	return name != 0 ? name : strcmp(((const RegisterName *)left)->file, ((const RegisterName *)right)->file);
}
static const RegisterName *RegOvFind(const char *short_name) {
	RegisterName key;
	if (reg_ov.active == 0u || reg_ov.catalog.name_count == 0u) return 0;
	memcpy(key.name, short_name, sizeof(key.name));
	return (const RegisterName *)bsearch(&key, reg_ov.catalog.names,
		reg_ov.catalog.name_count, sizeof(*reg_ov.catalog.names), RegNameCmp);
}
static int32_t RegAbiCopy(const SparkNvrmManifestKernel *src, RegisterAbi *dst) {
	memset(dst, 0, sizeof(*dst));
	if (src->parameter_count != 0u) {
		const size_t cnt = (size_t)src->parameter_count, max_p = SIZE_MAX / sizeof(*dst->parameters);
		if (cnt > max_p) return 0;
		dst->parameters = (SparkNvrmParameter *)malloc(cnt * sizeof(*dst->parameters));
		if (dst->parameters == 0) return 0;
		memcpy(dst->parameters, src->parameters, cnt * sizeof(*dst->parameters));
	}
	dst->parameter_count = src->parameter_count;
	dst->parameter_bytes = SparkNvrmManifestParameterEnd(src);
	dst->max_threads = src->max_threads;
	dst->clustered = src->clustered;
	memcpy(dst->cluster, src->cluster, sizeof(dst->cluster));
	dst->cluster_limit = src->cluster_limit;
	return 1;
}
static int32_t RegClusterMismatch(const RegisterAbi *base, const RegisterAbi *ov) {
	if (base->clustered == 0u) return 0;
	if (ov->clustered == 0u || memcmp(base->cluster, ov->cluster, sizeof(base->cluster)) != 0) return 1;
	if (base->cluster_limit == 0u) return 0;
	return (ov->cluster_limit == 0u || ov->cluster_limit > base->cluster_limit) ? 1 : 0;
}
static int32_t RegAbiOk(const char *name, const RegisterAbi *base, const RegisterAbi *ov, char *text, size_t cap) {
	if (base->parameter_count != ov->parameter_count || base->parameter_bytes != ov->parameter_bytes) {
		snprintf(text, cap, "skl-overlay kernel %.48s ABI mismatch: overlay has %u params in %u bytes, base expects %u in %u",
			name, ov->parameter_count, ov->parameter_bytes, base->parameter_count, base->parameter_bytes);
		return 0;
	}
	for (uint32_t i = 0u; i < base->parameter_count; i++) {
		const SparkNvrmParameter *bp = &base->parameters[i], *op = &ov->parameters[i];
		if (bp->offset != op->offset || bp->bytes != op->bytes || bp->align != op->align) {
			snprintf(text, cap, "skl-overlay kernel %.48s param %u ABI mismatch: overlay %uB@%u(a%u), base %uB@%u(a%u)",
				name, i, op->bytes, op->offset, op->align, bp->bytes, bp->offset, bp->align);
			return 0;
		}
	}
	if (RegClusterMismatch(base, ov) != 0) {
		snprintf(text, cap, "skl-overlay kernel %.48s cluster ABI mismatch with base kernel", name);
		return 0;
	}
	return 1;
}
static SparkStatus RegCubinRead(const char *path, SparkNvrmCubin *cubin) {
	uint64_t bytes = 0u;
	uint8_t *blob = SparkNvrmReadFile(path, &bytes);
	memset(cubin, 0, sizeof(*cubin));
	if (blob == 0) return SPARK_STATUS_NOT_FOUND;
	SparkStatus st = SparkNvrmCubinParse(blob, bytes, REGISTER_OWNER, cubin);
	free(blob);
	return st;
}
static uint32_t RegReloc(const SparkNvrmCubin *cubin, uint64_t start, uint64_t bytes) {
	for (uint32_t i = 0u; i < cubin->relocation_count; i++) {
		const uint64_t off = cubin->relocations[i].image_offset;
		if (off >= start && off - start < bytes) return 1u;
	}
	return 0u;
}
static int32_t RegAttrDiffer(const SparkNvrmCubinKernel *a, const SparkNvrmCubinKernel *b) {
	if (a->registers != b->registers || a->stack_bytes != b->stack_bytes || a->frame_bytes != b->frame_bytes) return 1;
	if (a->shared_bytes != b->shared_bytes || a->parameter_offset != b->parameter_offset) return 1;
	if (a->parameter_bytes != b->parameter_bytes || a->barriers != b->barriers) return 1;
	if (a->clustered != b->clustered || a->cluster_limit != b->cluster_limit) return 1;
	return memcmp(a->cluster, b->cluster, sizeof(a->cluster)) != 0 ? 1 : 0;
}
static const char *RegBanksDiffer(const SparkNvrmCubin *first, const SparkNvrmCubinKernel *a,
	const SparkNvrmCubin *second, const SparkNvrmCubinKernel *b) {
	for (uint32_t bank = 1u; bank < SPARK_NVRM_CUBIN_BANKS; bank++) {
		const SparkNvrmCubinBank *mine = &a->bank[bank], *theirs = &b->bank[bank];
		if (mine->present == 0u || theirs->present == 0u) continue;
		if (mine->bytes != theirs->bytes) return "a constant bank both copies have differs";
		if (memcmp(first->image + mine->image_offset, second->image + theirs->image_offset, (size_t)mine->bytes) != 0)
			return "a constant bank both copies have differs";
		if (RegReloc(first, mine->image_offset, mine->bytes) || RegReloc(second, theirs->image_offset, theirs->bytes))
			return "a constant bank both copies have is relocated";
	}
	return 0;
}
static const char *RegDiff(const SparkNvrmCubin *first, const SparkNvrmCubinKernel *a,
	const SparkNvrmCubin *second, const SparkNvrmCubinKernel *b) {
	if (a == 0 || b == 0) return "one cubin does not hold it";
	if (a->code_bytes != b->code_bytes) return "the code differs";
	if (memcmp(first->image + a->code_offset, second->image + b->code_offset, (size_t)a->code_bytes))
		return "the code differs";
	if (RegAttrDiffer(a, b) != 0) return "the attributes differ";
	if (a->bank[0].present != b->bank[0].present || a->bank[0].bytes != b->bank[0].bytes)
		return "the parameter banks differ";
	if (RegReloc(first, a->code_offset, a->code_bytes) || RegReloc(second, b->code_offset, b->code_bytes))
		return "the code is relocated against its own cubin's data";
	return RegBanksDiffer(first, a, second, b);
}
static const char *RegBase(const char *path) {
	const char *slash = strrchr(path, '/');
	return slash != 0 ? slash + 1 : path;
}
static const SparkNvrmCubin *RegCubin(const RegisterCubin *cubins, RegisterParsedCubin *cache, uint32_t idx) {
	if (cache[idx].state == 0u) {
		const SparkStatus st = RegCubinRead(cubins[idx].path, &cache[idx].cubin);
		cache[idx].state = st == SPARK_STATUS_OK ? 1u : 2u;
	}
	return cache[idx].state == 1u ? &cache[idx].cubin : 0;
}
static void RegCubinsFree(RegisterParsedCubin *cache, uint32_t count) {
	if (cache == 0) return;
	for (uint32_t i = 0u; i < count; i++) {
		if (cache[i].state == 1u) SparkNvrmCubinRelease(&cache[i].cubin);
	}
	free(cache);
}
static const char *RegPairDiff(const RegisterCubin *cubins, RegisterParsedCubin *cache,
	uint32_t i1, uint32_t i2, const char *name) {
	const SparkNvrmCubin *first = RegCubin(cubins, cache, i1);
	const SparkNvrmCubin *second = RegCubin(cubins, cache, i2);
	if (first == 0 || second == 0) return "a cubin does not parse";
	return RegDiff(first, SparkNvrmCubinKernelNamed(first, name), second, SparkNvrmCubinKernelNamed(second, name));
}
static SparkStatus RegBindKernel(SparkNvrmModule *mod, RegisterCatalog *cat, const SparkNvrmManifestKernel *src) {
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	const RegisterName *ov = mod != 0 ? RegOvFind(src->name) : 0;
	RegisterAbi abi;
	RegisterName *slot;
	if (!RegAbiCopy(src, &abi)) return RegScanOom(mod);
	if (ov != 0 && RegAbiOk(src->name, &abi, &ov->abi, text, sizeof(text)) == 0) {
		free(abi.parameters);
		return ModuleFail(mod, SPARK_STATUS_TARGET_MISMATCH, text);
	}
	if (RegGrow((void **)&cat->names, &cat->name_capacity, cat->name_count, sizeof(*cat->names)) != SPARK_STATUS_OK) {
		free(abi.parameters);
		return RegScanOom(mod);
	}
	slot = &cat->names[cat->name_count++];
	memset(slot, 0, sizeof(*slot));
	memcpy(slot->name, src->name, sizeof(slot->name));
	slot->cubin = cat->cubin_count;
	slot->overlay_cubin = ov != 0 ? ov->cubin : 0u;
	slot->overlay_index = ov != 0 ? (uint32_t)(ov - reg_ov.catalog.names) : 0u;
	slot->overlaid = ov != 0 ? 1u : 0u;
	slot->file = cat->cubins[cat->cubin_count].path;
	slot->abi = abi;
	if (ov != 0 && reg_ov.stats_enabled != 0u)
		fprintf(stderr, "nvrm: skl-overlay: bound %.64s -> %s\n", slot->name, ov->file);
	return SPARK_STATUS_OK;
}
static SparkStatus RegAddCubin(SparkNvrmModule *mod, RegisterCatalog *cat, const char *dir, const char *file) {
	char path[REGISTER_PATH_BYTES], mpath[REGISTER_PATH_BYTES], text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	const size_t stem = strlen(file) - (sizeof(REGISTER_CUBIN_SUFFIX) - 1u);
	SparkNvrmManifest mf;
	uint64_t bytes = 0u;
	SparkStatus st;
	if (snprintf(path, sizeof(path), "%s/%s", dir, file) >= (int32_t)sizeof(path))
		return RegFail(mod, SPARK_STATUS_INVALID_ARGUMENT, REG_LONG_PATH);
	if (snprintf(mpath, sizeof(mpath), "%s/%.*s%s", dir, (int32_t)stem, file,
			REGISTER_MANIFEST_SUFFIX) >= (int32_t)sizeof(mpath))
		return RegFail(mod, SPARK_STATUS_INVALID_ARGUMENT, REG_LONG_PATH);
	char *contents = (char *)SparkNvrmReadFile(mpath, &bytes);
	if (contents == 0) {
		snprintf(text, sizeof(text), "the cubin %.80s has no manifest beside it", file);
		return RegFail(mod, SPARK_STATUS_NOT_FOUND, text);
	}
	st = SparkNvrmManifestParse(contents, bytes, REGISTER_OWNER, &mf);
	free(contents);
	if (st != SPARK_STATUS_OK) {
		snprintf(text, sizeof(text), "%.60s: %.90s", file, SparkDeviceLastError()->text);
		return RegFail(mod, SPARK_STATUS_PARSE_ERROR, text);
	}
	st = RegGrow((void **)&cat->cubins, &cat->cubin_capacity, cat->cubin_count, sizeof(*cat->cubins));
	if (st == SPARK_STATUS_OK) {
		cat->cubins[cat->cubin_count].path = strdup(path);
		if (cat->cubins[cat->cubin_count].path == 0) st = SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if (st != SPARK_STATUS_OK) {
		SparkNvrmManifestRelease(&mf);
		return RegScanOom(mod);
	}
	cat->cubins[cat->cubin_count].library = 0;
	for (uint32_t i = 0u; i < mf.kernel_count; i++) {
		st = RegBindKernel(mod, cat, &mf.kernels[i]);
		if (st != SPARK_STATUS_OK) {
			SparkNvrmManifestRelease(&mf);
			return st;
		}
	}
	cat->cubin_count++;
	SparkNvrmManifestRelease(&mf);
	return SPARK_STATUS_OK;
}
static SparkStatus RegCheckManifest(SparkNvrmModule *mod, const char *dir, const char *name) {
	char path[REGISTER_PATH_BYTES], text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	const size_t stem = strlen(name) - (sizeof(REGISTER_MANIFEST_SUFFIX) - 1u);
	if (snprintf(path, sizeof(path), "%s/%.*s%s", dir, (int32_t)stem, name,
			REGISTER_CUBIN_SUFFIX) >= (int32_t)sizeof(path)) return RegFail(mod, SPARK_STATUS_INVALID_ARGUMENT, REG_LONG_PATH);
	if (access(path, R_OK) != 0) {
		snprintf(text, sizeof(text), "the manifest %.80s has no cubin beside it", name);
		return RegFail(mod, SPARK_STATUS_NOT_FOUND, text);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus RegDedupNames(SparkNvrmModule *mod, RegisterCatalog *cat) {
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	RegisterParsedCubin *cache = 0;
	uint32_t kept = 0u;
	qsort(cat->names, cat->name_count, sizeof(*cat->names), RegNameFileCmp);
	for (uint32_t i = 0u; i < cat->name_count; i++) {
		if (kept == 0u || strcmp(cat->names[kept - 1u].name, cat->names[i].name) != 0) {
			cat->names[kept++] = cat->names[i];
			continue;
		}
		if (cache == 0) cache = (RegisterParsedCubin *)calloc(cat->cubin_count, sizeof(*cache));
		if (cache == 0) return RegScanOom(mod);
		const char *differ = RegPairDiff(cat->cubins, cache, cat->names[kept - 1u].cubin,
			cat->names[i].cubin, cat->names[kept - 1u].name);
		if (differ != 0) {
			const char *fmt = mod != 0 ? "kernel %.64s is in two cubins of the module, %.32s and %.32s, and %s"
				: "overlay kernel %.64s is in two cubins, %.32s and %.32s, and %s";
			snprintf(text, sizeof(text), fmt, cat->names[kept - 1u].name, RegBase(cat->cubins[cat->names[kept - 1u].cubin].path),
				RegBase(cat->cubins[cat->names[i].cubin].path), differ);
			RegCubinsFree(cache, cat->cubin_count);
			return RegFail(mod, SPARK_STATUS_DUPLICATE, text);
		}
		free(cat->names[i].abi.parameters);
	}
	RegCubinsFree(cache, cat->cubin_count);
	cat->name_count = kept;
	return SPARK_STATUS_OK;
}
static SparkStatus RegScanDir(SparkNvrmModule *mod, const char *dir) {
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	RegisterCatalog *cat = mod != 0 ? &mod->catalog : &reg_ov.catalog;
	SparkStatus st = SPARK_STATUS_OK;
	DIR *listing = opendir(dir);
	if (listing == 0) {
		const char *fmt = mod != 0 ? "has no kernel directory %.100s" : "overlay directory %.100s cannot be opened";
		snprintf(text, sizeof(text), fmt, dir);
		return RegFail(mod, SPARK_STATUS_NOT_FOUND, text);
	}
	struct dirent *entry = readdir(listing);
	while (st == SPARK_STATUS_OK && entry != 0) {
		if (RegEnds(entry->d_name, REGISTER_CUBIN_SUFFIX) != 0u) st = RegAddCubin(mod, cat, dir, entry->d_name);
		else if (RegEnds(entry->d_name, REGISTER_MANIFEST_SUFFIX) != 0u) st = RegCheckManifest(mod, dir, entry->d_name);
		entry = readdir(listing);
	}
	closedir(listing);
	if (st != SPARK_STATUS_OK) SPARK_FAIL(st);
	if (cat->cubin_count == 0u) {
		const char *fmt = mod != 0 ? "the kernel directory %.100s holds no cubin" : "overlay directory %.100s holds no cubin";
		snprintf(text, sizeof(text), fmt, dir);
		return RegFail(mod, SPARK_STATUS_NOT_FOUND, text);
	}
	st = RegDedupNames(mod, cat);
	if (st == SPARK_STATUS_OK && mod == 0) reg_ov.active = 1u;
	return st;
}
static SparkStatus RegOvClear(void) {
	RegisterCatalog *cat = &reg_ov.catalog;
	SparkStatus st = SPARK_STATUS_OK;
	__atomic_store_n(&reg_ov.stats_enabled, 0u, __ATOMIC_SEQ_CST);
	while (__atomic_load_n(&reg_ov_rec, __ATOMIC_ACQUIRE) != 0u) sched_yield();
	for (uint32_t i = 0u; i < cat->cubin_count; i++) {
		if (cat->cubins[i].library == 0) continue;
		const SparkStatus ust = SparkDeviceLibraryUnload(cat->cubins[i].library);
		if (ust == SPARK_STATUS_OK) cat->cubins[i].library = 0;
		else if (st == SPARK_STATUS_OK) st = ust;
	}
	if (st != SPARK_STATUS_OK) return st;
	for (uint32_t i = 0u; i < cat->name_count; i++) free(cat->names[i].abi.parameters);
	free(cat->names);
	for (uint32_t i = 0u; i < cat->cubin_count; i++) free(cat->cubins[i].path);
	free(cat->cubins);
	memset(&reg_ov, 0, sizeof(reg_ov));
	return SPARK_STATUS_OK;
}
static void RegOverlayStatsInit(const char *stats) {
	if (reg_ov.active == 0u || stats == 0 || stats[0] == '\0') return;
	if (strcmp(stats, "0") == 0) return;
	__atomic_store_n(&reg_ov.stats_enabled, 1u, __ATOMIC_RELEASE);
	if (reg_ov_atexit == 0u) {
		reg_ov_atexit = 1u;
		(void)atexit(SparkNvrmOverlayStatsDump);
	}
}
static SparkStatus RegOvEnsure(void) {
	SparkStatus st = SPARK_STATUS_OK;
	if (reg_ov.loaded != 0u) return reg_ov.status;
	reg_ov.loaded = 1u;
	reg_ov.status = SPARK_STATUS_OK;
	const char *provider = getenv(REGISTER_PROVIDER_ENV), *dir = getenv(REGISTER_OVERLAY_DIR_ENV);
	const char *stats = getenv(REGISTER_OVERLAY_STATS_ENV);
	if (provider != 0 && provider[0] != '\0') {
		if (strcmp(provider, "default") == 0) return SPARK_STATUS_OK;
		if (strcmp(provider, "skl-overlay") != 0) return RegOvFail(SPARK_STATUS_INVALID_ARGUMENT,
				"unknown SPARKPIPE_KERNEL_PROVIDER; expected default or skl-overlay");
		if (dir == 0 || dir[0] == '\0') return RegOvFail(SPARK_STATUS_INVALID_ARGUMENT,
				"SPARKPIPE_KERNEL_PROVIDER=skl-overlay requires SPARKPIPE_SKL_CUBIN_DIR");
		st = RegScanDir(0, dir);
	} else if (dir != 0 && dir[0] != '\0') st = RegScanDir(0, dir);
	if (st == SPARK_STATUS_OK) RegOverlayStatsInit(stats);
	return st;
}
static SparkStatus RegScan(SparkNvrmModule *mod) {
	char dir[REGISTER_PATH_BYTES];
	if (RegOvEnsure() != SPARK_STATUS_OK) return ModuleFail(mod, reg_ov.status, reg_ov.failure);
	if (snprintf(dir, sizeof(dir), "%s%s", mod->path, SPARK_NVRM_KERNEL_DIRECTORY_SUFFIX) >= (int32_t)sizeof(dir))
		return ModuleFail(mod, SPARK_STATUS_INVALID_ARGUMENT, "the module path is longer than 4096 bytes");
	return RegScanDir(mod, dir);
}
static SparkNvrmModule *RegModFind(const char *path) {
	for (SparkNvrmModule *m = reg_mods; m != 0; m = m->next) {
		if (strcmp(m->path, path) == 0) return m;
	}
	return 0;
}
SparkStatus SparkNvrmRegisterModule(const char *path, SparkNvrmModule **module) {
	if (path == 0 || path[0] == '\0' || module == 0)
		return RegErr(SPARK_STATUS_INVALID_ARGUMENT, "a kernel module needs its path");
	pthread_mutex_lock(&reg_mu);
	SparkNvrmModule *found = RegModFind(path);
	if (found == 0) {
		found = (SparkNvrmModule *)calloc(1u, sizeof(*found));
		if (found != 0) found->path = strdup(path);
		if (found == 0 || found->path == 0) {
			free(found);
			pthread_mutex_unlock(&reg_mu);
			return RegOom();
		}
		(void)RegScan(found);
		found->next = reg_mods;
		reg_mods = found;
	}
	*module = found;
	SparkStatus st = found->status;
	pthread_mutex_unlock(&reg_mu);
	return st != SPARK_STATUS_OK ? RegErr(st, found->failure) : SPARK_STATUS_OK;
}
SparkStatus SparkNvrmModuleStatus(const SparkNvrmModule *module, const char **failure) {
	*failure = module->failure;
	return module->status;
}
uint32_t SparkNvrmModuleKernelCount(const SparkNvrmModule *module) { return module->catalog.name_count; }
static uint32_t RegSlot(const void *host, uint32_t cap) {
	return (uint32_t)((((uintptr_t)host >> 4) * 0x9e3779b97f4a7c15ull) >> 32) & (cap - 1u);
}
static RegisterEntry *RegFind(const void *host) {
	if (reg_cap == 0u) return 0;
	for (uint32_t s = RegSlot(host, reg_cap); reg_tbl[s] != 0;
			s = (s + 1u) & (reg_cap - 1u)) {
		if (reg_tbl[s]->host == host) return reg_tbl[s];
	}
	return 0;
}
static void RegPlace(RegisterEntry **tbl, uint32_t cap, RegisterEntry *entry) {
	uint32_t s = RegSlot(entry->host, cap);
	while (tbl[s] != 0) s = (s + 1u) & (cap - 1u);
	tbl[s] = entry;
}
static SparkStatus RegInsert(RegisterEntry *entry) {
	if ((reg_cnt + 1u) * 2u > reg_cap) {
		const uint32_t cap = reg_cap != 0u ? reg_cap * 2u : REGISTER_TABLE_START;
		RegisterEntry **tbl = (RegisterEntry **)calloc(cap, sizeof(*tbl));
		if (tbl == 0) return RegOom();
		for (uint32_t s = 0u; s < reg_cap; s++) {
			if (reg_tbl[s] != 0) RegPlace(tbl, cap, reg_tbl[s]);
		}
		free(reg_tbl);
		reg_tbl = tbl;
		reg_cap = cap;
	}
	RegPlace(reg_tbl, reg_cap, entry);
	reg_cnt++;
	return SPARK_STATUS_OK;
}
static void RegEntFail(RegisterEntry *entry, SparkStatus code, const char *text) {
	entry->status = code;
	snprintf(entry->failure, sizeof(entry->failure), "%s", text);
	fprintf(stderr, "nvrm: %s\n", text);
}
static SparkStatus RegEntAdd(SparkNvrmModule *mod, const void *host, const char *name,
	uint32_t variable, RegisterEntry **added) {
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	if (mod == 0 || host == 0 || name == 0 || name[0] == '\0')
		return RegErr(SPARK_STATUS_INVALID_ARGUMENT, "a registration needs its module, host address and name");
	if (RegFind(host) != 0) {
		snprintf(text, sizeof(text), "the host address of %.64s is registered twice", name);
		return RegErr(SPARK_STATUS_DUPLICATE, text);
	}
	RegisterEntry *entry = (RegisterEntry *)calloc(1u, sizeof(*entry));
	if (entry == 0) return RegOom();
	SparkNvrmShortName(name, entry->name);
	entry->host = host;
	entry->module = mod;
	entry->variable = variable;
	if (RegInsert(entry) != SPARK_STATUS_OK) {
		free(entry);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	*added = entry;
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmRegisterFunction(SparkNvrmModule *module, const void *host, const char *name) {
	RegisterEntry *entry = 0;
	RegisterName key;
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	pthread_mutex_lock(&reg_mu);
	SparkStatus st = RegEntAdd(module, host, name, 0u, &entry);
	if (st == SPARK_STATUS_OK && module->status == SPARK_STATUS_OK) {
		SparkNvrmShortName(name, key.name);
		const RegisterName *found = (const RegisterName *)bsearch(&key, module->catalog.names, module->catalog.name_count,
			sizeof(*module->catalog.names), RegNameCmp);
		if (found != 0) {
			entry->overlaid = found->overlaid;
			entry->overlay_index = found->overlay_index;
			entry->cubin = found->overlaid != 0u ? found->overlay_cubin : found->cubin;
			entry->base_status = SPARK_STATUS_OK;
		} else {
			snprintf(text, sizeof(text), "kernel %.64s is registered but no cubin of %.60s lists it", name, module->path);
			entry->base_status = SPARK_STATUS_NOT_FOUND;
			RegEntFail(entry, SPARK_STATUS_NOT_FOUND, text);
			st = RegErr(SPARK_STATUS_NOT_FOUND, text);
		}
	}
	pthread_mutex_unlock(&reg_mu);
	if (st != SPARK_STATUS_OK) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmRegisterVariable(SparkNvrmModule *module, const void *host, const char *name,
	uint64_t bytes, uint32_t managed) {
	RegisterEntry *entry = 0;
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	(void)bytes;
	pthread_mutex_lock(&reg_mu);
	SparkStatus st = RegEntAdd(module, host, name, 1u, &entry);
	if (st == SPARK_STATUS_OK && managed != 0u) {
		snprintf(text, sizeof(text),
			"managed variable %.64s needs managed memory, which the hosted runtime does not provide", name);
		entry->base_status = SPARK_STATUS_UNSUPPORTED;
		RegEntFail(entry, SPARK_STATUS_UNSUPPORTED, text);
		st = ModuleFail(module, SPARK_STATUS_UNSUPPORTED, text);
	}
	pthread_mutex_unlock(&reg_mu);
	if (st != SPARK_STATUS_OK) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmRegisteredName(const void *host, const char **name) {
	pthread_mutex_lock(&reg_mu);
	const RegisterEntry *entry = RegFind(host);
	*name = entry != 0 ? entry->name : 0;
	pthread_mutex_unlock(&reg_mu);
	if (entry == 0) return RegNoHost();
	return SPARK_STATUS_OK;
}
static SparkStatus RegResolve(RegisterEntry *entry) {
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	SparkNvrmBundle *bundle;
	if (entry->variable != 0u) {
		snprintf(text, sizeof(text), "%.64s is a device variable, not a kernel", entry->name);
		return RegRefuse(SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", REGISTER_OWNER, text);
	}
	if (entry->module->status != SPARK_STATUS_OK) {
		snprintf(text, sizeof(text), "%.40s: %.110s", entry->name, entry->module->failure);
		return RegRefuse(entry->module->status, "kernel_launch", REGISTER_OWNER, text);
	}
	if (entry->status != SPARK_STATUS_OK) return RegRefuse(entry->status, "kernel_launch", REGISTER_OWNER, entry->failure);
	bundle = SparkNvrmBundleAcquireKernel(entry->name);
	if (bundle != 0) {
		if (SparkDeviceKernelCreate(&entry->kernel, bundle->library, entry->name) != SPARK_STATUS_OK) {
			SparkNvrmBundleRelease(bundle);
			SPARK_FAIL(SparkDeviceLastError()->status);
		}
		entry->bundle = bundle;
		return SPARK_STATUS_OK;
	}
	RegisterCubin *cubin = entry->overlaid != 0u ? &reg_ov.catalog.cubins[entry->cubin] :
			&entry->module->catalog.cubins[entry->cubin];
	if (cubin->library == 0 && SparkDeviceLibraryLoad(&cubin->library, cubin->path, REGISTER_OWNER) != SPARK_STATUS_OK)
		SPARK_FAIL(SparkDeviceLastError()->status);
	if (SparkDeviceKernelCreate(&entry->kernel, cubin->library, entry->name) != SPARK_STATUS_OK)
		SPARK_FAIL(SparkDeviceLastError()->status);
	if (entry->overlaid != 0u) NvrmKernelOverlayIndex(entry->kernel, (int32_t)entry->overlay_index);
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmRegisteredKernel(const void *host, SparkDeviceKernel **kernel) {
	SparkStatus st = SPARK_STATUS_OK;
	pthread_mutex_lock(&reg_mu);
	RegisterEntry *entry = RegFind(host);
	if (entry == 0) {
		st = RegRefuse(SPARK_STATUS_NOT_FOUND, "kernel_launch", REGISTER_OWNER,
			"a launch names a function that no module registered as a kernel");
	} else if (entry->kernel == 0) {
		st = RegResolve(entry);
	}
	*kernel = st == SPARK_STATUS_OK ? entry->kernel : 0;
	pthread_mutex_unlock(&reg_mu);
	if (st != SPARK_STATUS_OK) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmRegisteredResolve(const void *host, const char **name, SparkDeviceKernel **kernel) {
	RegisterEntry *entry;
	SparkStatus st = SPARK_STATUS_OK;
	pthread_mutex_lock(&reg_mu);
	entry = RegFind(host);
	if (entry == 0) {
		*name = 0;
		*kernel = 0;
		st = RegNoHost();
	} else {
		*name = entry->name;
		if (entry->kernel == 0) st = RegResolve(entry);
		*kernel = st == SPARK_STATUS_OK ? entry->kernel : 0;
	}
	pthread_mutex_unlock(&reg_mu);
	if (st != SPARK_STATUS_OK) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmRegisteredOverlay(const void *host, uint32_t *overlaid) {
	if (overlaid == 0) return RegErr(SPARK_STATUS_INVALID_ARGUMENT, "an overlay query needs an output");
	pthread_mutex_lock(&reg_mu);
	const RegisterEntry *entry = RegFind(host);
	*overlaid = entry != 0 ? entry->overlaid : 0u;
	pthread_mutex_unlock(&reg_mu);
	if (entry == 0) return RegNoHost();
	return SPARK_STATUS_OK;
}
static void RegRebindModules(void) {
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	for (SparkNvrmModule *m = reg_mods; m != 0; m = m->next) {
		if (m->status != SPARK_STATUS_OK) continue;
		for (uint32_t i = 0u; i < m->catalog.name_count; i++) {
			RegisterName *slot = &m->catalog.names[i];
			const RegisterName *ov = RegOvFind(slot->name);
			if (ov != 0 && RegAbiOk(slot->name, &slot->abi, &ov->abi, text, sizeof(text)) != 0) {
				slot->overlaid = 1u;
				slot->overlay_cubin = ov->cubin;
				slot->overlay_index = (uint32_t)(ov - reg_ov.catalog.names);
			} else {
				slot->overlaid = 0u;
				slot->overlay_cubin = 0u;
				slot->overlay_index = 0u;
			}
		}
	}
}
static void RegRebindEntry(RegisterEntry *e) {
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	RegisterName key;
	const RegisterName *found, *ov;
	if (e == 0 || e->variable != 0u || e->module->status != SPARK_STATUS_OK) return;
	if (e->base_status != SPARK_STATUS_OK) return;
	memcpy(key.name, e->name, sizeof(key.name));
	found = (const RegisterName *)bsearch(&key, e->module->catalog.names, e->module->catalog.name_count,
		sizeof(*e->module->catalog.names), RegNameCmp);
	if (found == 0) return;
	ov = RegOvFind(found->name);
	if (ov != 0 && RegAbiOk(found->name, &found->abi, &ov->abi, text, sizeof(text)) == 0) {
		e->overlaid = 0u;
		e->overlay_index = 0u;
		e->cubin = found->cubin;
		RegEntFail(e, SPARK_STATUS_TARGET_MISMATCH, text);
	} else {
		e->overlaid = found->overlaid;
		e->overlay_index = found->overlay_index;
		e->cubin = found->overlaid != 0u ? found->overlay_cubin : found->cubin;
		e->status = SPARK_STATUS_OK;
		e->failure[0] = '\0';
	}
}
static void RegRebind(void) {
	RegRebindModules();
	for (uint32_t s = 0u; s < reg_cap; s++) RegRebindEntry(reg_tbl[s]);
}
static SparkStatus RegClearKernels(void) {
	SparkStatus dst = SPARK_STATUS_OK;
	for (uint32_t s = 0u; s < reg_cap; s++) {
		RegisterEntry *e = reg_tbl[s];
		if (e == 0 || e->kernel == 0) continue;
		const SparkStatus kst = SparkDeviceKernelDestroy(e->kernel);
		if (kst == SPARK_STATUS_OK) {
			e->kernel = 0;
			SparkNvrmBundleRelease(e->bundle);
			e->bundle = 0;
		} else if (dst == SPARK_STATUS_OK) dst = kst;
	}
	return dst;
}
SparkStatus SparkNvrmOverlayReload(void) {
	SparkStatus st = SPARK_STATUS_OK, dst, bst = SPARK_STATUS_OK;
	if (SparkDeviceGetProperties() != 0) {
		st = SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER);
		if (st != SPARK_STATUS_OK) SPARK_FAIL(st);
	}
	pthread_mutex_lock(&reg_mu);
	(void)__atomic_add_fetch(&reg_gen, 1u, __ATOMIC_SEQ_CST);
	dst = RegClearKernels();
	if (dst == SPARK_STATUS_OK) dst = RegOvClear();
	if (dst == SPARK_STATUS_OK) {
		st = RegOvEnsure();
		RegRebind();
		(void)__atomic_add_fetch(&reg_gen, 1u, __ATOMIC_SEQ_CST);
	}
	pthread_mutex_unlock(&reg_mu);
	if (dst != SPARK_STATUS_OK) SPARK_FAIL(dst);
	if (SparkNvrmOverrideDirGet() != 0) bst = SparkNvrmBundleReloadAll(0);
	if (st != SPARK_STATUS_OK) SPARK_FAIL(st);
	if (bst != SPARK_STATUS_OK) SPARK_FAIL(bst);
	return SPARK_STATUS_OK;
}
uint32_t SparkNvrmOverlayStatsEnabled(void) { return __atomic_load_n(&reg_ov.stats_enabled, __ATOMIC_ACQUIRE); }
void SparkNvrmOverlayRecord(uint32_t overlay_index, uint64_t count, uint32_t in_program) {
	if (__atomic_load_n(&reg_ov.stats_enabled, __ATOMIC_ACQUIRE) == 0u || count == 0u) return;
	(void)__atomic_add_fetch(&reg_ov_rec, 1u, __ATOMIC_ACQ_REL);
	if (__atomic_load_n(&reg_ov.stats_enabled, __ATOMIC_ACQUIRE) != 0u && overlay_index < reg_ov.catalog.name_count) {
		uint64_t *ctr = in_program != 0u ? &reg_ov.catalog.names[overlay_index].program_launches
			: &reg_ov.catalog.names[overlay_index].direct_launches;
		(void)__atomic_add_fetch(ctr, count, __ATOMIC_RELAXED);
	}
	(void)__atomic_sub_fetch(&reg_ov_rec, 1u, __ATOMIC_RELEASE);
}
SparkStatus SparkNvrmOverlayStats(const char *name, uint64_t *direct_launches, uint64_t *program_launches) {
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES];
	if (name == 0 || name[0] == '\0')
		return RegErr(SPARK_STATUS_INVALID_ARGUMENT, "an overlay stats query needs a kernel name");
	SparkNvrmShortName(name, short_name);
	pthread_mutex_lock(&reg_mu);
	const RegisterName *found = RegOvFind(short_name);
	if (found != 0) {
		if (direct_launches != 0) *direct_launches = __atomic_load_n(&found->direct_launches, __ATOMIC_ACQUIRE);
		if (program_launches != 0) *program_launches = __atomic_load_n(&found->program_launches, __ATOMIC_ACQUIRE);
	}
	pthread_mutex_unlock(&reg_mu);
	if (found == 0) return RegErr(SPARK_STATUS_NOT_FOUND, "no overlaid kernel with that name");
	return SPARK_STATUS_OK;
}
void SparkNvrmOverlayStatsDump(void) {
	if (__atomic_load_n(&reg_ov.stats_enabled, __ATOMIC_ACQUIRE) == 0u) return;
	pthread_mutex_lock(&reg_mu);
	for (uint32_t i = 0u; i < reg_ov.catalog.name_count; i++) {
		const RegisterName *item = &reg_ov.catalog.names[i];
		const uint64_t direct = __atomic_load_n(&item->direct_launches, __ATOMIC_ACQUIRE);
		const uint64_t program = __atomic_load_n(&item->program_launches, __ATOMIC_ACQUIRE);
		fprintf(stderr, "nvrm: skl-overlay stats: kernel=%s direct=%llu program=%llu total=%llu\n",
			item->name, (uint64_t)direct, (uint64_t)program, (uint64_t)(direct + program));
	}
	fflush(stderr);
	pthread_mutex_unlock(&reg_mu);
}
SparkStatus SparkNvrmRegisteredVariable(const void *host) {
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	pthread_mutex_lock(&reg_mu);
	const RegisterEntry *entry = RegFind(host);
	if (entry != 0 && entry->variable != 0u) snprintf(text, sizeof(text),
			"host access to device variable %.64s is not supported by the hosted runtime", entry->name);
	pthread_mutex_unlock(&reg_mu);
	if (entry == 0 || entry->variable == 0u) return RegRefuse(SPARK_STATUS_NOT_FOUND, "symbol_access", REGISTER_OWNER,
			"no module registered a device variable at that host address");
	return RegRefuse(SPARK_STATUS_UNSUPPORTED, "symbol_access", REGISTER_OWNER, text);
}
static SparkStatus RegFreeCubins(RegisterCatalog *cat) {
	SparkStatus st = SPARK_STATUS_OK;
	for (uint32_t i = 0u; i < cat->cubin_count; i++) {
		if (cat->cubins[i].library == 0) continue;
		if (SparkDeviceLibraryUnload(cat->cubins[i].library) != SPARK_STATUS_OK) {
			if (st == SPARK_STATUS_OK) st = SparkDeviceLastError()->status;
		} else cat->cubins[i].library = 0;
	}
	return st;
}
static SparkStatus RegDestroyEntry(RegisterEntry *e) {
	if (SparkDeviceKernelDestroy(e->kernel) != SPARK_STATUS_OK) return SparkDeviceLastError()->status;
	e->kernel = 0;
	SparkNvrmBundleRelease(e->bundle);
	e->bundle = 0;
	return SPARK_STATUS_OK;
}
static SparkStatus RegFreeMod(SparkNvrmModule *mod) {
	SparkStatus st = SPARK_STATUS_OK;
	for (uint32_t s = 0u; s < reg_cap; s++) {
		RegisterEntry *e = reg_tbl[s];
		if (e == 0 || e->module != mod || e->kernel == 0) continue;
		const SparkStatus est = RegDestroyEntry(e);
		if (est != SPARK_STATUS_OK && st == SPARK_STATUS_OK) st = est;
	}
	SparkStatus lib_st = RegFreeCubins(&mod->catalog);
	if (st == SPARK_STATUS_OK) st = lib_st;
	if (st != SPARK_STATUS_OK) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmRegisteredRelease(void) {
	SparkStatus st = SPARK_STATUS_OK;
	pthread_mutex_lock(&reg_mu);
	(void)__atomic_add_fetch(&reg_gen, 1u, __ATOMIC_SEQ_CST);
	for (SparkNvrmModule *m = reg_mods; m != 0; m = m->next) {
		const SparkStatus released = RegFreeMod(m);
		if (st == SPARK_STATUS_OK) st = released;
	}
	SparkStatus ov_st = RegFreeCubins(&reg_ov.catalog);
	if (st == SPARK_STATUS_OK) st = ov_st;
	pthread_mutex_unlock(&reg_mu);
	if (st != SPARK_STATUS_OK) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}
static void RegForget(SparkNvrmModule *mod) {
	RegisterEntry **kept = reg_tbl;
	const uint32_t cap = reg_cap;
	reg_tbl = 0;
	reg_cap = 0u;
	reg_cnt = 0u;
	for (uint32_t s = 0u; s < cap; s++) {
		if (kept[s] == 0) continue;
		if (kept[s]->module == mod) {
			SparkNvrmBundleRelease(kept[s]->bundle);
			free(kept[s]);
		} else if (RegInsert(kept[s]) != SPARK_STATUS_OK) {
			fprintf(stderr, "nvrm: out of host memory keeping the kernel registry while a module unloads\n");
		}
	}
	free(kept);
	(void)__atomic_add_fetch(&reg_gen, 1u, __ATOMIC_RELEASE);
}
#if defined(__linux__)
typedef struct RegisterSearch {
	const void *address;
	char *path;
	size_t bytes;
	uint32_t found;
} RegisterSearch;
static void RegObjHit(const struct dl_phdr_info *info, RegisterSearch *search) {
	if (info->dlpi_name != 0 && info->dlpi_name[0] != '\0') {
		const int32_t n = snprintf(search->path, search->bytes, "%s", info->dlpi_name);
		search->found = n < (int32_t)search->bytes ? 1u : 0u;
		return;
	}
	const ssize_t len = readlink("/proc/self/exe", search->path, search->bytes - 1u);
	search->found = len > 0 ? 1u : 0u;
	search->path[len > 0 ? len : 0] = '\0';
}
static int32_t RegObject(struct dl_phdr_info *info, size_t size, void *context) {
	RegisterSearch *search = (RegisterSearch *)context;
	(void)size;
	for (uint32_t i = 0u; i < info->dlpi_phnum; i++) {
		const ElfW(Phdr) *h = &info->dlpi_phdr[i];
		const uintptr_t start = (uintptr_t)info->dlpi_addr + h->p_vaddr;
		if (h->p_type != PT_LOAD || (uintptr_t)search->address < start) continue;
		if ((uintptr_t)search->address >= start + h->p_memsz) continue;
		RegObjHit(info, search);
		return 1;
	}
	return 0;
}
static uint32_t RegModPath(const void *address, char *path, size_t bytes) {
	RegisterSearch search = {address, path, bytes, 0u};
	dl_iterate_phdr(RegObject, &search);
	return search.found;
}
#else
static uint32_t RegModPath(const void *address, char *path, size_t bytes) {
	Dl_info info;
	if (dladdr(address, &info) == 0 || info.dli_fname == 0 || info.dli_fname[0] == '\0') return 0u;
	return snprintf(path, bytes, "%s", info.dli_fname) < (int32_t)bytes ? 1u : 0u;
}
#endif
static void RegAbort(const char *what, const void *function) {
	pthread_mutex_lock(&reg_mu);
	const RegisterEntry *entry = function != 0 ? RegFind(function) : 0;
	fprintf(stderr, "FATAL nvrm: %s%s%.200s; the hosted runtime launches kernels only through LM_LAUNCH\n",
		what, entry != 0 ? " for " : "", entry != 0 ? entry->name : "");
	pthread_mutex_unlock(&reg_mu);
	abort();
}
static __attribute__((noinline)) void **RegBinFrom(const void *caller) {
	char path[REGISTER_PATH_BYTES];
	SparkNvrmModule *mod = 0;
	RegisterBinary *binary = (RegisterBinary *)calloc(1u, sizeof(*binary));
	if (binary == 0) RegAbort("out of host memory registering a kernel module", 0);
	if (RegModPath(caller, path, sizeof(path)) == 0u)
		snprintf(path, sizeof(path), "%s", "(no loaded object contains the registering code)");
	(void)SparkNvrmRegisterModule(path, &mod);
	if (mod != 0) {
		pthread_mutex_lock(&reg_mu);
		mod->binaries++;
		pthread_mutex_unlock(&reg_mu);
	}
	binary->module = mod;
	return (void **)binary;
}
void **__cudaRegisterFatBinary(void *fat_binary) {
	(void)fat_binary;
	return RegBinFrom(__builtin_return_address(0));
}
void __cudaRegisterFatBinaryEnd(void **handle) { (void)handle; }
void __cudaUnregisterFatBinary(void **handle) {
	RegisterBinary *binary = (RegisterBinary *)(void *)handle;
	if (binary == 0) return;
	SparkNvrmModule *mod = binary->module;
	free(binary);
	if (mod == 0) return;
	pthread_mutex_lock(&reg_mu);
	mod->binaries--;
	if (mod->binaries == 0u) {
		(void)RegFreeMod(mod);
		RegForget(mod);
	}
	pthread_mutex_unlock(&reg_mu);
}
void __cudaRegisterFunction(void **handle, const char *host, char *device, const char *name,
	int32_t thread_limit, void *thread, void *group, void *block, void *grid, int32_t *warp) {
	const RegisterBinary *binary = (const RegisterBinary *)(const void *)handle;
	(void)device;
	(void)(sizeof(thread_limit) + sizeof(thread) + sizeof(group) + sizeof(block) + sizeof(grid) + sizeof(warp));
	(void)SparkNvrmRegisterFunction(binary != 0 ? binary->module : 0, host, name);
}
void __cudaRegisterVar(void **handle, char *host, char *device, const char *name, int32_t external,
	size_t bytes, int32_t constant, int32_t global) {
	const RegisterBinary *binary = (const RegisterBinary *)(const void *)handle;
	(void)(sizeof(device) + sizeof(external) + sizeof(constant) + sizeof(global));
	(void)SparkNvrmRegisterVariable(binary != 0 ? binary->module : 0, host, name, bytes, 0u);
}
void __cudaRegisterManagedVar(void **handle, void **host, char *device, const char *name, int32_t external,
	size_t bytes, int32_t constant, int32_t global) {
	const RegisterBinary *binary = (const RegisterBinary *)(const void *)handle;
	(void)(sizeof(device) + sizeof(external) + sizeof(constant) + sizeof(global));
	(void)SparkNvrmRegisterVariable(binary != 0 ? binary->module : 0, host, name, bytes, 1u);
}
char __cudaInitModule(void **handle) {
	(void)handle;
	RegAbort("a managed-variable module initialisation reached the hosted runtime", 0);
	return 0;
}
static _Thread_local SparkNvrmArgumentCapture *reg_capture;
SparkNvrmArgumentCapture *SparkNvrmCaptureSet(SparkNvrmArgumentCapture *capture) {
	SparkNvrmArgumentCapture *previous = reg_capture;
	reg_capture = capture;
	return previous;
}
static int32_t RegCapArgs(const void *function, void **arguments) {
	SparkNvrmArgumentCapture *cap = reg_capture;
	if (cap == 0) return 0;
	if (cap->layout == 0) {
		cap->error = SparkNvrmLaunchPointers(function, cap->grid, cap->block, cap->dependent,
			cap->shared, cap->stream, arguments);
		cap->captured = 1u;
		return 1;
	}
	if (cap->count != 0u && arguments == 0) return 0;
	for (uint32_t i = 0u; i < cap->count; i++)
		memcpy(cap->packed + cap->layout[i].offset, arguments[i], cap->layout[i].bytes);
	cap->captured = 1u;
	return 1;
}
uint32_t __cudaPushCallConfiguration(SparkNvrmDim grid, SparkNvrmDim block, size_t shared, void *stream) {
	(void)(sizeof(grid) + sizeof(block) + sizeof(shared) + sizeof(stream));
	if (reg_capture != 0) return 0u;
	RegAbort("a <<<>>> launch configuration reached the hosted runtime", 0);
	return 1u;
}
int32_t __cudaPopCallConfiguration(SparkNvrmDim *grid, SparkNvrmDim *block, size_t *shared, void *stream) {
	if (reg_capture != 0) {
		const SparkNvrmDim one = {1u, 1u, 1u};
		if (grid != 0) *grid = one;
		if (block != 0) *block = one;
		if (shared != 0) *shared = 0u;
		if (stream != 0) *(void **)stream = 0;
		return 0;
	}
	RegAbort("a <<<>>> launch reached the hosted runtime", 0);
	return 1;
}
int32_t __cudaGetKernel(void **kernel, const void *function) {
	if (reg_capture != 0) {
		if (kernel != 0) *kernel = (void *)(uintptr_t)function;
		return 0;
	}
	RegAbort("a <<<>>> kernel lookup reached the hosted runtime", function);
	return 1;
}
int32_t __cudaLaunchKernel(void *kernel, SparkNvrmDim grid, SparkNvrmDim block, void **arguments,
	size_t shared, void *stream) {
	(void)(sizeof(grid) + sizeof(block) + sizeof(shared) + sizeof(stream));
	if (RegCapArgs(kernel, arguments)) return 0;
	RegAbort("a <<<>>> kernel launch reached the hosted runtime", kernel);
	return 1;
}
int32_t __cudaLaunchKernel_ptsz(void *kernel, SparkNvrmDim grid, SparkNvrmDim block, void **arguments,
	size_t shared, void *stream) {
	return __cudaLaunchKernel(kernel, grid, block, arguments, shared, stream);
}
int32_t cudaLaunchKernel(const void *function, SparkNvrmDim grid, SparkNvrmDim block, void **arguments,
	size_t shared, void *stream) {
	(void)(sizeof(grid) + sizeof(block) + sizeof(shared) + sizeof(stream));
	if (RegCapArgs(function, arguments)) return 0;
	RegAbort("a runtime-API kernel launch reached the hosted runtime", function);
	return 1;
}
