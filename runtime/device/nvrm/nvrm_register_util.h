#pragma once
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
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
#define REGISTER_PROVIDER_ENV "SPARKPIPE_KERNEL_PROVIDER"
#define REGISTER_OVERLAY_DIR_ENV "SPARKPIPE_SKL_CUBIN_DIR"
#define REGISTER_OVERLAY_STATS_ENV "SPARKPIPE_SKL_OVERLAY_STATS"

typedef struct RegChunk {
	struct RegChunk *prev;
	size_t bytes;
} RegChunk;

typedef struct RegArena {
	RegChunk *head;
	uint8_t *cur;
	size_t rem;
} RegArena;

typedef struct RegisterCubin {
	char *path;
	SparkDeviceLibrary *library;
} RegisterCubin;

typedef struct RegisterAbi {
	SparkNvrmParameter *parameters;
	uint32_t parameter_count;
	uint32_t parameter_bytes;
	uint32_t max_threads;
	uint32_t clustered;
	uint32_t cluster[3];
	uint32_t cluster_limit;
} RegisterAbi;

typedef struct RegisterName {
	char name[SPARK_NVRM_SHORT_NAME_BYTES];
	uint32_t cubin;
	uint32_t overlay_cubin;
	uint32_t overlay_index;
	uint32_t overlaid;
	const char *file;
	RegisterAbi abi;
	uint64_t direct_launches;
	uint64_t program_launches;
} RegisterName;

typedef struct RegisterCatalog {
	RegisterCubin *cubins;
	uint32_t cubin_count;
	uint32_t cubin_capacity;
	RegisterName *names;
	uint32_t name_count;
	uint32_t name_capacity;
} RegisterCatalog;

typedef struct RegisterOverlay {
	uint32_t loaded;
	uint32_t active;
	uint32_t stats_enabled;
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
	struct RegisterEntry *next_free;
	const void *host;
	SparkNvrmModule *module;
	char name[SPARK_NVRM_SHORT_NAME_BYTES];
	uint32_t cubin;
	uint32_t overlay_index;
	uint32_t overlaid;
	uint32_t variable;
	SparkDeviceKernel *kernel;
	SparkNvrmBundle *bundle;
	SparkStatus base_status;
	SparkStatus status;
	char failure[SPARK_NVRM_REGISTER_FAILURE_BYTES];
} RegisterEntry;

typedef struct RegisterBinary {
	SparkNvrmModule *module;
	struct RegisterBinary *next_free;
} RegisterBinary;

typedef struct RegisterParsedCubin {
	uint32_t state;
	SparkNvrmCubin cubin;
} RegisterParsedCubin;

static inline void *RegVmMap(size_t bytes)
{
	void *m = mmap(0,bytes,PROT_READ | PROT_WRITE,MAP_PRIVATE | MAP_ANONYMOUS,-1,0);
	return m == MAP_FAILED ? 0 : m;
}

static inline void RegVmUnmap(void *ptr, size_t bytes)
{
	if ( ptr && bytes ) munmap(ptr,bytes);
}

static inline void *RegArenaAlloc(RegArena *a, size_t bytes)
{
	size_t nb = (bytes + 15u) & ~(size_t)15u;
	if ( !nb ) nb = 16u;
	if ( nb > a->rem ) {
		size_t hdr = (sizeof(RegChunk) + 15u) & ~(size_t)15u;
		if ( nb > SIZE_MAX - hdr ) return 0;
		size_t csz = nb + hdr < 262144u ? 262144u : nb + hdr;
		RegChunk *c = (RegChunk *)RegVmMap(csz);
		if ( !c ) return 0;
		c->prev = a->head;
		c->bytes = csz;
		a->head = c;
		a->cur = (uint8_t *)c + hdr;
		a->rem = csz - hdr;
	}
	void *out = a->cur;
	a->cur += nb;
	a->rem -= nb;
	return out;
}

static inline char *RegArenaStr(RegArena *a, const char *s)
{
	size_t n = strlen(s) + 1u;
	char *d = (char *)RegArenaAlloc(a,n);
	if ( d ) memcpy(d,s,n);
	return d;
}

static inline void RegArenaClear(RegArena *a)
{
	RegChunk *c = a->head;
	while ( c ) {
		RegChunk *prev = c->prev;
		munmap(c,c->bytes);
		c = prev;
	}
	memset(a,0,sizeof(*a));
}

static inline uint32_t RegArenaGrow(RegArena *a, void *tbl, uint32_t *cap, uint32_t cnt, size_t el)
{
	if ( cnt < *cap ) return 1u;
	if ( cnt == UINT32_MAX || *cap > UINT32_MAX / 2u ) return 0u;
	uint32_t want = *cap ? *cap * 2u : REGISTER_GROW_START;
	if ( el && (size_t)want > SIZE_MAX / el ) return 0u;
	void *g = RegArenaAlloc(a,(size_t)want * el), *old = 0;
	if ( !g ) return 0u;
	memcpy(&old,tbl,sizeof(old));
	if ( old && *cap ) memcpy(g,old,(size_t)(*cap) * el);
	memcpy(tbl,&g,sizeof(g));
	*cap = want;
	return 1u;
}

static inline uint8_t *RegMapRead(const char *path, uint64_t *bytes, size_t *map_sz)
{
	struct stat st;
	int32_t fd = open(path,O_RDONLY);
	if ( fd < 0 ) return 0;
	if ( fstat(fd,&st) != 0 || st.st_size < 0 ) {
		close(fd);
		return 0;
	}
	size_t sz = (size_t)st.st_size;
	uint8_t *buf = (uint8_t *)RegVmMap(sz + 1u);
	if ( !buf ) {
		close(fd);
		return 0;
	}
	size_t done = 0u;
	while ( done < sz ) {
		ssize_t r = read(fd,buf + done,sz - done);
		if ( r > 0 ) done += (size_t)r;
		else if ( r == 0 || errno != EINTR ) break;
	}
	close(fd);
	if ( done != sz ) {
		RegVmUnmap(buf,sz + 1u);
		return 0;
	}
	buf[sz] = 0u;
	*bytes = (uint64_t)sz;
	*map_sz = sz + 1u;
	return buf;
}

static inline uint32_t RegisterEnds(const char *text, const char *suffix)
{
	size_t len = strlen(text), tail = strlen(suffix);
	return len > tail && strcmp(text + len - tail,suffix) == 0 ? 1u : 0u;
}

static inline int32_t RegNameCmp(const RegisterName *a, const RegisterName *b)
{
	int32_t c = (int32_t)strcmp(a->name,b->name);
	return c ? c : (int32_t)strcmp(a->file,b->file);
}

static inline void RegNameSort(RegisterName *a, uint32_t n)
{
	for ( uint32_t gap = n / 2u; gap > 0u; gap /= 2u )
		for ( uint32_t i = gap; i < n; i++ ) {
			RegisterName cur = a[i];
			uint32_t j = i;
			while ( j >= gap && RegNameCmp(&a[j - gap],&cur) > 0 ) {
				a[j] = a[j - gap];
				j -= gap;
			}
			a[j] = cur;
		}
}

static inline const RegisterName *RegNameFind(const RegisterName *a, uint32_t n, const char *name)
{
	uint32_t lo = 0u, hi = n;
	while ( lo < hi ) {
		uint32_t mid = lo + (hi - lo) / 2u;
		int32_t c = (int32_t)strcmp(name,a[mid].name);
		if ( !c ) return &a[mid];
		if ( c < 0 ) hi = mid;
		else lo = mid + 1u;
	}
	return 0;
}

static inline uint32_t RegAbiCopy(RegArena *a, const SparkNvrmManifestKernel *src, RegisterAbi *dst)
{
	memset(dst,0,sizeof(*dst));
	if ( src->parameter_count ) {
		size_t pc = src->parameter_count;
		if ( pc > SIZE_MAX / sizeof(*dst->parameters) ) return 0u;
		dst->parameters = (SparkNvrmParameter *)RegArenaAlloc(a,pc * sizeof(*dst->parameters));
		if ( !dst->parameters ) return 0u;
		memcpy(dst->parameters,src->parameters,pc * sizeof(*dst->parameters));
	}
	dst->parameter_count = src->parameter_count;
	dst->parameter_bytes = SparkNvrmManifestParameterEnd(src);
	dst->max_threads = src->max_threads;
	dst->clustered = src->clustered;
	memcpy(dst->cluster,src->cluster,sizeof(dst->cluster));
	dst->cluster_limit = src->cluster_limit;
	return 1u;
}

static inline uint32_t RegClusterAbiBad(const RegisterAbi *b, const RegisterAbi *ov)
{
	if ( !b->clustered ) return 0u;
	if ( !ov->clustered || memcmp(b->cluster,ov->cluster,sizeof(b->cluster)) != 0 ) return 1u;
	return b->cluster_limit && (!ov->cluster_limit || ov->cluster_limit > b->cluster_limit) ? 1u : 0u;
}

static inline uint32_t RegOverlayAbiOk(const char *nm, const RegisterAbi *b, const RegisterAbi *ov, char *tx, size_t
	cap)
{
	if ( b->parameter_count != ov->parameter_count || b->parameter_bytes != ov->parameter_bytes ) {
		snprintf(tx,cap,"skl-overlay kernel %.48s ABI mismatch: overlay has %u params in %u bytes, base expects %u in %u",
			nm,ov->parameter_count,ov->parameter_bytes,b->parameter_count,b->parameter_bytes);
		return 0u;
	}
	for ( uint32_t i = 0u; i < b->parameter_count; i++ ) {
		const SparkNvrmParameter *bp = &b->parameters[i], *op = &ov->parameters[i];
		if ( bp->offset != op->offset || bp->bytes != op->bytes || bp->align != op->align ) {
			snprintf(tx,cap,"skl-overlay kernel %.48s param %u ABI mismatch: overlay %uB@%u(a%u), base %uB@%u(a%u)",
				nm,i,op->bytes,op->offset,op->align,bp->bytes,bp->offset,bp->align);
			return 0u;
		}
	}
	if ( RegClusterAbiBad(b,ov) ) {
		snprintf(tx,cap,"skl-overlay kernel %.48s cluster ABI mismatch with base kernel",nm);
		return 0u;
	}
	return 1u;
}

static inline SparkStatus RegisterCubinRead(const char *path, SparkNvrmCubin *cubin)
{
	uint64_t bytes = 0u;
	size_t msz = 0u;
	uint8_t *blob = RegMapRead(path,&bytes,&msz);
	memset(cubin,0,sizeof(*cubin));
	if ( !blob ) return SPARK_STATUS_NOT_FOUND;
	SparkStatus st = SparkNvrmCubinParse(blob,bytes,REGISTER_OWNER,cubin);
	RegVmUnmap(blob,msz);
	return st;
}

static inline uint32_t RegisterRelocated(const SparkNvrmCubin *cubin, uint64_t start, uint64_t bytes)
{
	for ( uint32_t i = 0u; i < cubin->relocation_count; i++ )
		if ( cubin->relocations[i].image_offset >= start && cubin->relocations[i].image_offset - start < bytes ) return
			1u;
	return 0u;
}

static inline uint32_t RegAttrsDiffer(const SparkNvrmCubinKernel *a, const SparkNvrmCubinKernel *b)
{
	if ( a->registers != b->registers || a->stack_bytes != b->stack_bytes || a->frame_bytes != b->frame_bytes ) return
		1u;
	if ( a->shared_bytes != b->shared_bytes || a->parameter_offset != b->parameter_offset ) return 1u;
	if ( a->parameter_bytes != b->parameter_bytes || a->barriers != b->barriers || a->clustered != b->clustered )
		return 1u;
	return memcmp(a->cluster,b->cluster,sizeof(a->cluster)) != 0 || a->cluster_limit != b->cluster_limit ? 1u : 0u;
}

static inline const char *RegBanksDiffer(const SparkNvrmCubin *f1, const SparkNvrmCubinKernel *a,
	const SparkNvrmCubin *f2, const SparkNvrmCubinKernel *b)
{
	for ( uint32_t k = 1u; k < SPARK_NVRM_CUBIN_BANKS; k++ ) {
		const SparkNvrmCubinBank *m = &a->bank[k], *t = &b->bank[k];
		if ( !m->present || !t->present ) continue;
		if ( m->bytes != t->bytes || memcmp(f1->image + m->image_offset,f2->image + t->image_offset,m->bytes) != 0 )
			return "a constant bank both copies have differs";
		if ( RegisterRelocated(f1,m->image_offset,m->bytes) || RegisterRelocated(f2,t->image_offset,t->bytes) )
			return "a constant bank both copies have is relocated";
	}
	return 0;
}

static inline const char *RegCopiesDiffer(const SparkNvrmCubin *f1, const SparkNvrmCubinKernel *a,
	const SparkNvrmCubin *f2, const SparkNvrmCubinKernel *b)
{
	if ( !a || !b ) return "one cubin does not hold it";
	if ( a->code_bytes != b->code_bytes || memcmp(f1->image + a->code_offset,f2->image + b->code_offset,a->code_bytes)
		!= 0 )
		return "the code differs";
	if ( RegAttrsDiffer(a,b) ) return "the attributes differ";
	if ( a->bank[0].present != b->bank[0].present || a->bank[0].bytes != b->bank[0].bytes ) return
		"the parameter banks differ";
	if ( RegisterRelocated(f1,a->code_offset,a->code_bytes) || RegisterRelocated(f2,b->code_offset,b->code_bytes) )
		return "the code is relocated against its own cubin's data";
	return RegBanksDiffer(f1,a,f2,b);
}

static inline const char *RegisterBase(const char *path)
{
	const char *sl = strrchr(path,'/');
	return sl ? sl + 1 : path;
}

static inline const SparkNvrmCubin *RegisterCachedCubin(const RegisterCubin *cubins, RegisterParsedCubin *cache,
	uint32_t idx)
{
	if ( !cache[idx].state )
		cache[idx].state = RegisterCubinRead(cubins[idx].path,&cache[idx].cubin) == SPARK_STATUS_OK ? 1u : 2u;
	return cache[idx].state == 1u ? &cache[idx].cubin : 0;
}

static inline void RegCacheRelease(RegisterParsedCubin *cache, uint32_t count)
{
	if ( !cache ) return;
	for ( uint32_t i = 0u; i < count; i++ )
		if ( cache[i].state == 1u ) SparkNvrmCubinRelease(&cache[i].cubin);
	RegVmUnmap(cache,(size_t)count * sizeof(*cache));
}

static inline const char *RegSameCubinPair(const RegisterCatalog *cat, RegisterParsedCubin *cache,
	uint32_t i1, uint32_t i2, const char *name)
{
	const SparkNvrmCubin *f1 = RegisterCachedCubin(cat->cubins,cache,i1), *f2 = RegisterCachedCubin(cat->cubins,cache,
		i2);
	if ( !f1 || !f2 ) return "a cubin does not parse";
	return RegCopiesDiffer(f1,SparkNvrmCubinKernelNamed(f1,name),f2,SparkNvrmCubinKernelNamed(f2,name));
}
