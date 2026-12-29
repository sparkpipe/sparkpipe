#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_bundle.h"
#include "runtime/device/nvrm/nvrm_register.h"
#include "runtime/device/nvrm/nvrm_occupancy.h"
#include "sparkpipe/spark_gpu.h"

#define GPU_OWNER "hosted launches"

static _Thread_local SparkGpuError g_err = SPARK_GPU_SUCCESS;
static pthread_mutex_t gpu_mutex = PTHREAD_MUTEX_INITIALIZER;
static void *GpuPoolTakeLocked(void *fl, uint8_t *base, uint32_t *used, uint32_t cap, size_t sz)
{
	void *n = 0, *nx = 0;
	memcpy(&n,fl,sizeof(n));
	if ( n ) {
		memcpy(&nx,n,sizeof(nx));
		memcpy(fl,&nx,sizeof(nx));
	} else if ( *used < cap ) n = base + (size_t)(*used)++ * sz;
	if ( n ) memset(n,0,sz);
	return n;
}
static SparkDeviceQueue *g_defq;
static SparkDeviceBuffer g_stg;
static pthread_mutex_t g_stgm = PTHREAD_MUTEX_INITIALIZER;

static SparkGpuError GpuFromStatus(SparkStatus status)
{
	switch ( status ) {
	case SPARK_STATUS_OK: return SPARK_GPU_SUCCESS;
	case SPARK_STATUS_INVALID_ARGUMENT:
	case SPARK_STATUS_NOT_FOUND:
	case SPARK_STATUS_DUPLICATE:
	case SPARK_STATUS_PARSE_ERROR:
	case SPARK_STATUS_TARGET_MISMATCH: return SPARK_GPU_ERROR_INVALID_VALUE;
	case SPARK_STATUS_CAPACITY_EXCEEDED: return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	case SPARK_STATUS_UNSUPPORTED: return SPARK_GPU_ERROR_NOT_SUPPORTED;
	case SPARK_STATUS_BUSY:
	case SPARK_STATUS_PENDING: return SPARK_GPU_ERROR_NOT_READY;
	default: return SPARK_GPU_ERROR_UNKNOWN;
	}
}

static SparkGpuError GpuRecord(SparkStatus status)
{
	g_err = GpuFromStatus(status);
	return g_err;
}

#define GPU_FAIL(st) SPARK_FAIL(GpuRecord(st))
#define GPU_REFUSE_IN(op, st, tx) do { SparkDeviceRecordError((st),(op),GPU_OWNER,0,(tx)); GPU_FAIL(st); } while (0)
#define GPU_REFUSE(st, tx) GPU_REFUSE_IN("kernel_launch",st,tx)
#define GPU_ARG(op, tx) GPU_REFUSE_IN(op,SPARK_STATUS_INVALID_ARGUMENT,tx)
#define GPU_UNSUP(op, tx) GPU_REFUSE_IN(op,SPARK_STATUS_UNSUPPORTED,tx)
#define GPU_LOCK() pthread_mutex_lock(&gpu_mutex)
#define GPU_UNLOCK() pthread_mutex_unlock(&gpu_mutex)
#define GPU_BAD_DEV(op, d, tx) do { \
	SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,(op),GPU_OWNER,(d),(tx)); \
	g_err = SPARK_GPU_ERROR_INVALID_DEVICE; \
	SPARK_FAIL(SPARK_GPU_ERROR_INVALID_DEVICE); } while (0)
#define GPU_TRY(c) do { SparkStatus gs_ = (c); if ( gs_ != SPARK_STATUS_OK ) GPU_FAIL(gs_); } while (0)

static int32_t gpu_ordinal;

static SparkStatus GpuReady(void)
{
	SparkDeviceConfiguration cfg;
	SparkStatus status = SPARK_STATUS_OK;
	if ( SparkDeviceGetProperties() != 0 ) return SPARK_STATUS_OK;
	GPU_LOCK();
	if ( SparkDeviceGetProperties() == 0 ) {
		memset(&cfg,0,sizeof(cfg));
		cfg.ordinal = (uint32_t)gpu_ordinal;
		status = SparkDeviceInitialize(&cfg);
	}
	GPU_UNLOCK();
	return status;
}

SparkGpuError SparkGpuGetLastError(void)
{
	SparkGpuError error = g_err;
	g_err = SPARK_GPU_SUCCESS;
	return error;
}

SparkGpuError SparkGpuPeekAtLastError(void)
{
	return g_err;
}

const char *SparkGpuGetErrorString(SparkGpuError error)
{
	switch ( error ) {
	case SPARK_GPU_SUCCESS: return "no error";
	case SPARK_GPU_ERROR_INVALID_VALUE: return "invalid argument";
	case SPARK_GPU_ERROR_MEMORY_ALLOCATION: return "out of memory";
	case SPARK_GPU_ERROR_INVALID_DEVICE: return "invalid device";
	case SPARK_GPU_ERROR_NOT_READY: return "device not ready";
	case SPARK_GPU_ERROR_NOT_SUPPORTED: return "operation not supported";
	default: return "unknown error";
	}
}

SparkGpuError SparkNvrmGpuDefaultStream(SparkGpuStream *stream)
{
	SparkStatus status = GpuReady();
	if ( status != SPARK_STATUS_OK )
		GPU_FAIL(status);
	GPU_LOCK();
	if ( !g_defq )
		status = SparkDeviceQueueCreate(&g_defq,"default stream");
	*stream = g_defq;
	GPU_UNLOCK();
	if ( status != SPARK_STATUS_OK )
		GPU_FAIL(status);
	return SPARK_GPU_SUCCESS;
}

typedef struct GpuEmbeddedBundle {
	struct GpuEmbeddedBundle *next;
	const void *key;
	uint64_t generation;
	SparkDeviceLibrary *library;
	SparkDeviceKernel **kernels;
	const char *const *names;
	uint64_t *launches;
	uint32_t count;
} GpuEmbeddedBundle;

#define GPU_EMB_POOL_MAX 256u
#define GPU_EMB_KERN_MAX 32768u
static GpuEmbeddedBundle *g_emb, gpu_emb_pool[GPU_EMB_POOL_MAX], *gpu_emb_free;
static SparkDeviceKernel *gpu_emb_kerns[GPU_EMB_KERN_MAX];
static uint64_t gpu_emb_launches[GPU_EMB_KERN_MAX];
static uint32_t gpu_emb_pool_used, gpu_emb_kern_used;
static uint64_t g_emb_gen = 1u;
static uint32_t g_emb_exit;
static void GpuZeroBuffersRelease(void);

static void GpuEmbeddedStatsDump(void)
{
	GpuEmbeddedBundle *bundle;
	if ( SparkNvrmOverlayStatsEnabled() == 0u ) return;
	GPU_LOCK();
	for (bundle = g_emb; bundle; bundle = bundle->next)
		for (uint32_t i = 0u; i < bundle->count; i++) {
			uint64_t n = __atomic_load_n(&bundle->launches[i],__ATOMIC_ACQUIRE);
			if ( n )
				fprintf(stderr,"nvrm: skl2-native stats: kernel=%s launches=%" PRIu64 "\n",bundle->names[i],n);
		}
	fflush(stderr);
	GPU_UNLOCK();
}

static uint32_t GpuEmbDrop(GpuEmbeddedBundle *b, SparkStatus *st)
{
	uint32_t busy = 0u;
	for ( uint32_t i = 0u; i < b->count; i++ )
		if ( b->kernels[i] ) {
			SparkStatus s = SparkDeviceKernelDestroy(b->kernels[i]);
			if ( s == SPARK_STATUS_OK ) b->kernels[i] = 0;
			else {
				busy++;
				if ( *st == SPARK_STATUS_OK ) *st = s;
			}
		}
	if ( !busy && b->library ) {
		SparkStatus s = SparkDeviceLibraryUnload(b->library);
		if ( s == SPARK_STATUS_OK ) b->library = 0;
		else {
			busy++;
			if ( *st == SPARK_STATUS_OK ) *st = s;
		}
	}
	return busy;
}
static SparkStatus GpuEmbeddedRelease(void)
{
	SparkStatus st = SPARK_STATUS_OK;
	GpuEmbeddedBundle **lk = &g_emb;
	GPU_LOCK();
	__atomic_add_fetch(&g_emb_gen,1u,__ATOMIC_ACQ_REL);
	while ( *lk ) {
		GpuEmbeddedBundle *b = *lk;
		if ( !GpuEmbDrop(b,&st) ) {
			*lk = b->next;
			b->next = gpu_emb_free;
			gpu_emb_free = b;
		}
		else lk = &b->next;
	}
	if ( !g_emb ) {
		gpu_emb_pool_used = 0u;
		gpu_emb_kern_used = 0u;
		gpu_emb_free = 0;
	}
	GPU_UNLOCK();
	return st;
}

static SparkStatus GpuSyncAllForBundle(uint64_t timeout_ns) { return SparkDeviceGetProperties() != 0 ?
	SparkDeviceSynchronize(timeout_ns) : SPARK_STATUS_OK; }
static void GpuEmbeddedInvalidate(void) { (void)GpuEmbeddedRelease(); }
__attribute__((constructor)) static void GpuBundleHooksInit(void) { SparkNvrmBundleSetHooks(GpuSyncAllForBundle,
	GpuEmbeddedInvalidate); }

SparkGpuError SparkNvrmGpuRelease(void)
{
	SparkStatus status = SPARK_STATUS_OK;
	GpuZeroBuffersRelease();
	GPU_LOCK();
	if ( g_defq && (status = SparkDeviceQueueDestroy(g_defq)) == SPARK_STATUS_OK )
		g_defq = 0;
	GPU_UNLOCK();
	if ( status == SPARK_STATUS_OK )
		status = GpuEmbeddedRelease();
	if ( status == SPARK_STATUS_OK )
		status = SparkNvrmRegisteredRelease();
	pthread_mutex_lock(&g_stgm);
	if ( status == SPARK_STATUS_OK && g_stg.bytes )
		status = SparkDeviceFree(&g_stg);
	pthread_mutex_unlock(&g_stgm);
	if ( status != SPARK_STATUS_OK )
		GPU_FAIL(status);
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError GpuLayoutAgrees(const SparkDeviceKernel *kernel, const SparkDeviceParameter *layout, uint32_t
	count, uint32_t bytes,
	const char *name)
{
	const SparkDeviceKernelInfo *info = &kernel->info;
	char text[256];
	uint32_t index;
	if ( info->parameter_count != count || info->parameter_bytes != bytes ) {
		snprintf(text,sizeof(text),"%.48s: the host passes %u parameters in %u bytes, the kernel takes %u in %u",name,
			count,bytes,info->parameter_count,
			info->parameter_bytes);
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,text);
	}
	for (index = 0u; index < count; index++)
		if ( info->parameters[index].offset != layout[index].offset || info->parameters[index].bytes !=
			layout[index].bytes ) {
			snprintf(text,sizeof(text),"%.48s: parameter %u is %u bytes at %u on the host, %u bytes at %u in the "
				"kernel",name,index,layout[index].bytes,
				layout[index].offset,info->parameters[index].bytes,info->parameters[index].offset);
			GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,text);
		}
	return SPARK_GPU_SUCCESS;
}

#define GPU_LAUNCH_CACHE_SIZE 256u

typedef struct GpuLaunchCacheEntry {
	const void *function;
	SparkDeviceKernel *kernel;
	const char *name;
	uint64_t generation;
} GpuLaunchCacheEntry;

static _Thread_local GpuLaunchCacheEntry g_lcache[GPU_LAUNCH_CACHE_SIZE];

typedef struct {
	const uint32_t *g, *b;
	size_t sh;
	SparkGpuStream s;
	const void *p;
	const SparkDeviceParameter *ly;
	uint32_t cl, dep, n, nb;
} GpuCall;

static SparkGpuError GpuLaunchKernel(SparkDeviceKernel *k, const char *nm, const GpuCall *c)
{
	SparkGpuError e = GpuLayoutAgrees(k,c->ly,c->n,c->nb,nm);
	SparkGpuStream s = c->s;
	if ( e != SPARK_GPU_SUCCESS || (!s && (e = SparkNvrmGpuDefaultStream(&s)) != SPARK_GPU_SUCCESS) ) SPARK_FAIL(e);
	SparkDeviceLaunch l = {
		.groups = { c->g[0], c->g[1], c->g[2] }, .threads = { c->b[0], c->b[1], c->b[2] },
		.cluster = { c->cl, c->cl ? 1u : 0u, c->cl ? 1u : 0u }, .shared_bytes = (uint32_t)c->sh,
		.constants = c->nb ? c->p : 0, .constant_bytes = c->nb, .dependent = c->dep ? 1u : 0u
	};
	if ( SparkDeviceKernelLaunch(s,k,&l) != SPARK_STATUS_OK ) GPU_FAIL(SparkDeviceLastError()->status);
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError GpuLaunch(const void *fn, const GpuCall *c)
{
	SparkDeviceKernel *k = 0;
	const char *nm = 0;
	uint64_t gen = SparkNvrmRegisteredGeneration();
	GpuLaunchCacheEntry *ce = &g_lcache[(uint32_t)(((uint64_t)(uintptr_t)fn * UINT64_C(0x9e3779b97f4a7c15)) >> 56)];
	if ( !c->g || !c->b || (c->n && (!c->ly || !c->p)) || c->sh > UINT32_MAX )
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,
			"a hosted launch needs its grid, its block, its parameters and at most 4 GiB of shared memory");
	if ( ce->generation == gen && ce->function == fn && ce->kernel && SparkDeviceGetProperties() ) {
		k = ce->kernel;
		nm = ce->name;
	} else {
		if ( !SparkDeviceGetProperties() ) {
			GPU_TRY(SparkNvrmRegisteredName(fn,&nm));
			GPU_TRY(GpuReady());
		}
		if ( SparkNvrmRegisteredResolve(fn,&nm,&k) != SPARK_STATUS_OK ) GPU_FAIL(SparkDeviceLastError()->status);
		*ce = (GpuLaunchCacheEntry){ fn, k, nm, SparkNvrmRegisteredGeneration() };
	}
	return GpuLaunchKernel(k,nm,c);
}

SparkGpuError SparkNvrmLaunchPacked(const void *fn, const uint32_t g[3], const uint32_t b[3], size_t sh,
	SparkGpuStream s, const void *p, const SparkDeviceParameter *ly, uint32_t n, uint32_t nb)
{ return GpuLaunch(fn,&(const GpuCall){ g, b, sh, s, p, ly, 0u, 0u, n, nb }); }

SparkGpuError SparkNvrmLaunchDependent(const void *fn, const uint32_t g[3], const uint32_t b[3], size_t sh,
	SparkGpuStream s, const void *p, const SparkDeviceParameter *ly, uint32_t n, uint32_t nb)
{ return GpuLaunch(fn,&(const GpuCall){ g, b, sh, s, p, ly, 0u, 1u, n, nb }); }

SparkGpuError SparkNvrmLaunchPointers(const void *fn, const uint32_t g[3], const uint32_t b[3], uint32_t dep, size_t
	sh, SparkGpuStream s, void **args)
{
	SparkDeviceKernel *k = 0;
	SparkDeviceKernelInfo info;
	const char *nm = 0;
	static _Thread_local _Alignas(64) uint8_t pk[32768];
	GPU_TRY(SparkNvrmRegisteredName(fn,&nm));
	GPU_TRY(GpuReady());
	if ( SparkNvrmRegisteredKernel(fn,&k) != SPARK_STATUS_OK || SparkDeviceKernelGetInfo(k,&info) != SPARK_STATUS_OK )
		GPU_FAIL(SparkDeviceLastError()->status);
	if ( info.parameter_count && !args ) GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,
		"a hosted launch needs its arguments");
	if ( info.parameter_bytes > sizeof(pk) ) GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,
		"kernel arguments exceed constant bank capacity");
	if ( info.parameter_bytes ) memset(pk,0,info.parameter_bytes);
	for ( uint32_t i = 0u; i < info.parameter_count; i++ ) memcpy(pk + info.parameters[i].offset,args[i],
		info.parameters[i].bytes);
	return GpuLaunch(fn,&(const GpuCall){ g, b, sh, s, pk, info.parameters, 0u, dep, info.parameter_count,
		info.parameter_bytes });
}

SparkGpuError SparkNvrmLaunchCluster(const void *fn, const uint32_t g[3], const uint32_t b[3], uint32_t cl, uint32_t
	dep, size_t sh, SparkGpuStream s, const void *p, const SparkDeviceParameter *ly, uint32_t n, uint32_t nb)
{
	if ( !cl ) GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,"a cluster launch names a cluster of at least one block");
	return GpuLaunch(fn,&(const GpuCall){ g, b, sh, s, p, ly, cl, dep, n, nb });
}

typedef struct GpuEmbeddedCache {
	const void *key;
	GpuEmbeddedBundle *bundle;
	uint64_t generation;
} GpuEmbeddedCache;

static _Thread_local GpuEmbeddedCache g_emb_tls;

static SparkStatus GpuEmbeddedLoad(const void *key, uint64_t generation, const uint8_t *cubin, uint64_t cubin_bytes,
	const char *manifest,
	uint64_t manifest_bytes, const char *const *names, uint32_t count, GpuEmbeddedBundle **out)
{
	GpuEmbeddedBundle *bundle;
	SparkNvrmMemoryImage img = { cubin, cubin_bytes, manifest, manifest_bytes };
	SparkStatus status = GpuReady();
	if ( status != SPARK_STATUS_OK ) return status;
	GPU_LOCK();
	for (bundle = g_emb; bundle; bundle = bundle->next)
		if ( bundle->key == key && bundle->generation == generation ) {
			*out = bundle;
			GPU_UNLOCK();
			return SPARK_STATUS_OK;
		}
	bundle = count <= GPU_EMB_KERN_MAX - gpu_emb_kern_used ? (GpuEmbeddedBundle *)GpuPoolTakeLocked(
		&gpu_emb_free,(uint8_t *)gpu_emb_pool,&gpu_emb_pool_used,GPU_EMB_POOL_MAX,sizeof(*bundle)) : 0;
	if ( !bundle ) {
		GPU_UNLOCK();
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"library_load",GPU_OWNER,0,
			"out of host memory for embedded skl2 bundle");
	}
	bundle->kernels = &gpu_emb_kerns[gpu_emb_kern_used];
	bundle->launches = &gpu_emb_launches[gpu_emb_kern_used];
	memset(bundle->kernels,0,count * sizeof(*bundle->kernels));
	memset(bundle->launches,0,count * sizeof(*bundle->launches));
	gpu_emb_kern_used += count;
	bundle->key = key;
	bundle->generation = generation;
	bundle->names = names;
	bundle->count = count;
	SparkNvrmMemoryLibrarySet(&img);
	status = SparkDeviceLibraryLoad(&bundle->library,"memory:skl2","skl2 embedded");
	SparkNvrmMemoryLibrarySet(0);
	for (uint32_t i = 0u; status == SPARK_STATUS_OK && i < count; i++)
		status = SparkDeviceKernelCreate(&bundle->kernels[i],bundle->library,names[i]);
	if ( status != SPARK_STATUS_OK ) {
		SparkStatus ign = SPARK_STATUS_OK;
		GpuEmbDrop(bundle,&ign);
		gpu_emb_kern_used -= count;
		bundle->next = gpu_emb_free;
		gpu_emb_free = bundle;
		GPU_UNLOCK();
		return status;
	}
	if ( !g_emb_exit ) {
		atexit(GpuEmbeddedStatsDump);
		g_emb_exit = 1u;
	}
	bundle->next = g_emb;
	g_emb = bundle;
	*out = bundle;
	GPU_UNLOCK();
	return SPARK_STATUS_OK;
}

SparkGpuError SparkNvrmLaunchEmbedded(const void *bundle_key, const uint8_t *cubin, uint64_t cubin_bytes, const char
	*manifest,
	uint64_t manifest_bytes, const char *const *names, uint32_t kernel_count, uint32_t kernel_index,
	const uint32_t grid[3],
	const uint32_t block[3], uint32_t dependent, size_t shared_bytes, SparkGpuStream stream, const void *parameters,
	const SparkDeviceParameter *layout, uint32_t count, uint32_t bytes)
{
	uint64_t generation;
	GpuEmbeddedBundle *bundle = 0;
	SparkNvrmBundle *ovb;
	SparkGpuError error;
	GpuCall call = { grid, block, shared_bytes, stream, parameters, layout, 0u, dependent, count, bytes };
	if ( !bundle_key || !cubin || !manifest || !names || kernel_index >= kernel_count || !grid || !block ||
		(count && (!layout || !parameters)) || shared_bytes > UINT32_MAX )
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,
			"an embedded skl2 launch needs a valid bundle, kernel index, grid, block and parameters");
	if ( (ovb = SparkNvrmBundleAcquireByKey(bundle_key)) != 0 ) {
		SparkDeviceKernel *kernel = SparkNvrmBundleKernel(ovb,names[kernel_index]);
		if ( !kernel ) {
			SparkNvrmBundleRelease(ovb);
			GPU_REFUSE(SPARK_STATUS_NOT_FOUND,"the active skl2 bundle does not contain the requested kernel");
		}
		error = GpuLaunchKernel(kernel,names[kernel_index],&call);
		SparkNvrmBundleRelease(ovb);
		return error;
	}
	generation = __atomic_load_n(&g_emb_gen,__ATOMIC_ACQUIRE);
	if ( g_emb_tls.generation == generation && g_emb_tls.key == bundle_key && g_emb_tls.bundle &&
		SparkDeviceGetProperties() != 0 )
		bundle = g_emb_tls.bundle;
	else {
		GPU_TRY(GpuEmbeddedLoad(bundle_key,generation,cubin,cubin_bytes,manifest,manifest_bytes,names,kernel_count,
			&bundle));
		g_emb_tls.key = bundle_key;
		g_emb_tls.bundle = bundle;
		g_emb_tls.generation = generation;
	}
	if ( (error = GpuLaunchKernel(bundle->kernels[kernel_index],names[kernel_index],&call)) != SPARK_GPU_SUCCESS )
		return error;
	if ( SparkNvrmOverlayStatsEnabled() != 0u )
		__atomic_add_fetch(&bundle->launches[kernel_index],1u,__ATOMIC_RELAXED);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkNvrmSharedMemoryOptIn(const void *function, uint32_t shared_bytes)
{
	const SparkDeviceProperties *properties = SparkDeviceGetProperties();
	const char *name = 0;
	if ( !properties )
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,"shared memory is granted on an initialized device");
	if ( SparkNvrmRegisteredName(function,&name) != SPARK_STATUS_OK )
		GPU_FAIL(SparkDeviceLastError()->status);
	if ( shared_bytes > properties->max_shared_bytes )
		GPU_REFUSE(SPARK_STATUS_UNSUPPORTED,"the kernel asks for more group-shared memory than the device has");
	return SPARK_GPU_SUCCESS;
}

#define GPU_STAGING_BYTES (8ull << 20)
#define GPU_MEMINFO_PATH "/proc/meminfo"

typedef struct GpuAllocation {
	struct GpuAllocation *next;
	SparkDeviceBuffer buffer;
	void *host;
	uint32_t registered;
} GpuAllocation;

#define GPU_ALLOC_MAX 16384u
static GpuAllocation *g_allocs, gpu_alloc_pool[GPU_ALLOC_MAX], *gpu_alloc_free;
static uint32_t gpu_alloc_used;
static void *GpuPoolTake(void *fl, void *base, uint32_t *used, uint32_t cap, size_t sz)
{
	GPU_LOCK();
	void *n = GpuPoolTakeLocked(fl,(uint8_t *)base,used,cap,sz);
	GPU_UNLOCK();
	return n;
}
static void GpuPoolPut(void *fl, void *n)
{
	void *hd = 0;
	GPU_LOCK();
	memcpy(&hd,fl,sizeof(hd));
	memcpy(n,&hd,sizeof(hd));
	memcpy(fl,&n,sizeof(n));
	GPU_UNLOCK();
}
#define GpuNodeTake() ((GpuAllocation *)GpuPoolTake(&gpu_alloc_free,gpu_alloc_pool,&gpu_alloc_used, \
	GPU_ALLOC_MAX,sizeof(GpuAllocation)))
#define GpuNodePut(e) GpuPoolPut(&gpu_alloc_free,(e))

static SparkGpuError GpuStream(SparkGpuStream *stream)
{
	if ( *stream ) return SPARK_GPU_SUCCESS;
	return SparkNvrmGpuDefaultStream(stream);
}

static SparkGpuError GpuAllocReg(void **out, void *host, size_t bytes, SparkDeviceSpace sp, uint32_t acc, const char
	*op, const char *ow)
{
	GpuAllocation *e;
	SparkStatus st;
	GPU_TRY(GpuReady());
	if ( !(e = GpuNodeTake()) ) GPU_REFUSE_IN(op,SPARK_STATUS_CAPACITY_EXCEEDED,
		"out of host memory for the allocation table");
	st = host ? SparkDeviceRegister(&e->buffer,host,bytes,acc,ow) : SparkDeviceAllocate(&e->buffer,sp,bytes,ow);
	if ( st != SPARK_STATUS_OK ) {
		GpuNodePut(e);
		GPU_FAIL(st);
	}
	e->host = host;
	e->registered = host ? 1u : 0u;
	GPU_LOCK();
	 e->next = g_allocs;
	 g_allocs = e;
	 GPU_UNLOCK();
	if ( out ) *out = e->buffer.host ? e->buffer.host : (void *)(uintptr_t)e->buffer.device;
	return SPARK_GPU_SUCCESS;
}
static SparkGpuError GpuAllocate(void **p, size_t n, SparkDeviceSpace sp, const char *ow)
{
	if ( !p || !n ) GPU_ARG("allocate","an allocation needs an output and a size");
	return GpuAllocReg(p,0,n,sp,0u,"allocate",ow);
}

static GpuAllocation *GpuTake(const void *pointer, uint32_t registered)
{
	GpuAllocation **link;
	for (link = &g_allocs; *link; link = &(*link)->next) {
		GpuAllocation *entry = *link;
		const void *key = registered ? entry->host : (entry->buffer.host ? entry->buffer.host : (const void *)(
			uintptr_t)entry->buffer.device);
		if ( entry->registered == registered && key == pointer ) {
			*link = entry->next;
			return entry;
		}
	}
	return 0;
}

static SparkGpuError GpuRelease(const void *pointer, uint32_t registered, const char *operation)
{
	GpuAllocation *entry;
	SparkStatus status;
	if ( !pointer ) return SPARK_GPU_SUCCESS;
	GPU_TRY(SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER));
	GPU_LOCK();
	entry = GpuTake(pointer,registered);
	GPU_UNLOCK();
	if ( !entry )
		GPU_REFUSE_IN(operation,SPARK_STATUS_INVALID_ARGUMENT,
			"the pointer is not one this front allocated or registered");
	status = SparkDeviceFree(&entry->buffer);
	if ( status != SPARK_STATUS_OK ) {
		GPU_LOCK();
		entry->next = g_allocs;
		g_allocs = entry;
		GPU_UNLOCK();
		GPU_FAIL(status);
	}
	GpuNodePut(entry);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMalloc(void **pointer, size_t bytes)
{
	return GpuAllocate(pointer,bytes,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,"gpu malloc");
}

SparkGpuError SparkGpuMallocManaged(void **pointer, size_t bytes, uint32_t flags)
{
	if ( flags != SPARK_GPU_MEM_ATTACH_GLOBAL )
		GPU_UNSUP("allocate","managed memory is attached globally only");
	return GpuAllocate(pointer,bytes,SPARK_DEVICE_SPACE_SHARED_COHERENT,"gpu managed");
}

SparkGpuError SparkGpuMallocHost(void **pointer, size_t bytes)
{
	return GpuAllocate(pointer,bytes,SPARK_DEVICE_SPACE_HOST_PINNED,"gpu host");
}

SparkGpuError SparkGpuHostAlloc(void **pointer, size_t bytes, uint32_t flags)
{
	if ( (flags & ~(SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED)) != 0u )
		GPU_UNSUP("allocate","host allocations take only the portable and mapped flags");
	return GpuAllocate(pointer,bytes,SPARK_DEVICE_SPACE_HOST_PINNED,"gpu host");
}

SparkGpuError SparkGpuHostRegister(void *hp, size_t n, uint32_t fl)
{
	uint32_t ok = SPARK_GPU_HOST_REGISTER_PORTABLE | SPARK_GPU_HOST_REGISTER_MAPPED |
		SPARK_GPU_HOST_REGISTER_READ_ONLY;
	uint32_t ac = (fl & SPARK_GPU_HOST_REGISTER_READ_ONLY) ? SPARK_DEVICE_ACCESS_DEVICE_READ : (
		SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE);
	if ( !hp || !n || (fl & ~ok) ) GPU_ARG("register",
		"a registration needs host memory, a size and only the portable, mapped or read-only flags");
	return GpuAllocReg(0,hp,n,0,ac,"register","gpu register");
}

SparkGpuError SparkGpuHostUnregister(void *host_pointer)
{
	return GpuRelease(host_pointer,1u,"unregister");
}

SparkGpuError SparkGpuFree(void *pointer)
{
	return GpuRelease(pointer,0u,"free");
}

SparkGpuError SparkGpuFreeHost(void *pointer)
{
	return GpuRelease(pointer,0u,"free");
}

static uint32_t GpuRegisteredRange(const void *pointer, uint64_t bytes, SparkDeviceRange *range)
{
	GpuAllocation *entry;
	uint32_t found = 0u;
	GPU_LOCK();
	for (entry = g_allocs; entry && !found; entry = entry->next)
		if ( entry->registered && (const uint8_t *)pointer >= (const uint8_t *)entry->host ) {
			uint64_t offset = (uint64_t)((const uint8_t *)pointer - (const uint8_t *)entry->host);
			if ( offset < entry->buffer.bytes && bytes <= entry->buffer.bytes - offset ) {
				range->buffer = &entry->buffer;
				range->offset = offset;
				found = 1u;
			}
		}
	GPU_UNLOCK();
	return found;
}

static uint32_t GpuRange(const void *pointer, uint64_t bytes, SparkDeviceRange *range)
{
	if ( !pointer ) return 0u;
	if ( SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)pointer,bytes,range) == SPARK_STATUS_OK )
		return 1u;
	return GpuRegisteredRange(pointer,bytes,range);
}

SparkGpuError SparkGpuHostGetDevicePointer(void **device_pointer, void *host_pointer, uint32_t flags)
{
	SparkDeviceRange range;
	SparkDeviceAddress address = 0u;
	if ( !device_pointer || flags )
		GPU_ARG("host_address","a device pointer lookup needs an output and no flags");
	GPU_TRY(GpuReady());
	if ( GpuRange(host_pointer,1u,&range) == 0u )
		GPU_ARG("host_address","the host pointer is not in memory this front allocated or registered");
	GPU_TRY(SparkDeviceAddressOf(range,1u,&address));
	*device_pointer = (void *)(uintptr_t)address;
	return SPARK_GPU_SUCCESS;
}

static SparkDeviceRange GpuAt(SparkDeviceRange range, uint64_t offset)
{
	range.offset += offset;
	return range;
}

static SparkStatus GpuStaging(void)
{
	if ( g_stg.bytes ) return SPARK_STATUS_OK;
	return SparkDeviceAllocate(&g_stg,SPARK_DEVICE_SPACE_HOST_PINNED,GPU_STAGING_BYTES,"gpu staging");
}

static uint32_t GpuDeviceSide(const void *p, uint32_t kn, const SparkDeviceRange *r, SparkDeviceAddressKind kd,
	uint64_t b, SparkDeviceAddress *a)
{
	if ( kd == SPARK_DEVICE_ADDRESS_MAPPED ) {
		*a = (SparkDeviceAddress)(uintptr_t)p;
		return 1u;
	}
	return kn && SparkDeviceAddressOf(*r,b,a) == SPARK_STATUS_OK ? 1u : 0u;
}
static SparkStatus GpuStageChunk(SparkGpuStream s, void *dst, const SparkDeviceRange *to, SparkDeviceAddress ta,
	const void *src, const SparkDeviceRange *from, SparkDeviceAddress fa, SparkDeviceAddress bnc,
	uint64_t d, uint64_t n, uint32_t mapped, uint32_t h2d)
{
	SparkDeviceRange stg = { &g_stg, 0u };
	if ( h2d ) memcpy(g_stg.host,(const uint8_t *)src + d,n);
	SparkStatus st;
	if ( mapped ) st = SparkDeviceCopyAddresses(s,h2d ? ta + d : bnc,h2d ? bnc : fa + d,n);
	else st = SparkDeviceCopy(s,h2d ? GpuAt(*to,d) : stg,h2d ? stg : GpuAt(*from,d),n);
	if ( st == SPARK_STATUS_OK ) st = SparkDeviceQueueWait(s,SPARK_DEVICE_WAIT_FOREVER);
	if ( st == SPARK_STATUS_OK && !h2d ) memcpy((uint8_t *)dst + d,g_stg.host,n);
	return st;
}
static SparkStatus GpuStageCopy(SparkGpuStream s, void *dst, const SparkDeviceRange *to, SparkDeviceAddress ta,
	uint32_t td,
	const void *src, const SparkDeviceRange *from, SparkDeviceAddress fa, uint32_t fd, uint64_t bytes, uint32_t mapped)
{
	if ( mapped && td && fd ) return SparkDeviceCopyAddresses(s,ta,fa,bytes);
	pthread_mutex_lock(&g_stgm);
	SparkStatus st = GpuStaging();
	SparkDeviceRange stg = { &g_stg, 0u };
	SparkDeviceAddress bnc = 0u;
	if ( st == SPARK_STATUS_OK && mapped ) st = SparkDeviceAddressOf(stg,GPU_STAGING_BYTES,&bnc);
	uint32_t h2d = mapped ? td : (to != 0);
	for ( uint64_t d = 0u; st == SPARK_STATUS_OK && d < bytes; d += GPU_STAGING_BYTES )
		st = GpuStageChunk(s,dst,to,ta,src,from,fa,bnc,d,bytes - d < GPU_STAGING_BYTES ? bytes - d : GPU_STAGING_BYTES,
			mapped,h2d);
	pthread_mutex_unlock(&g_stgm);
	return st;
}

static SparkGpuError GpuCopy(void *destination, const void *source, size_t bytes, SparkGpuCopyKind kind,
	SparkGpuStream stream)
{
	SparkDeviceRange to,from;
	SparkDeviceAddressKind dkd,skd;
	SparkDeviceAddress taddr = 0u,faddr = 0u;
	uint32_t dk,sk;
	if ( kind < SPARK_GPU_COPY_HOST_TO_HOST || kind > SPARK_GPU_COPY_DEFAULT || (bytes && (!destination || !source)) )
		GPU_ARG("copy","a copy needs a known kind and both pointers");
	if ( !bytes ) return SPARK_GPU_SUCCESS;
	GPU_TRY(GpuReady());
	if ( GpuStream(&stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(g_err);
	dk = GpuRange(destination,bytes,&to);
	sk = GpuRange(source,bytes,&from);
	dkd = dk ? SPARK_DEVICE_ADDRESS_BUFFER : SparkDeviceAddressLookup((SparkDeviceAddress)(uintptr_t)destination,
		bytes);
	skd = sk ? SPARK_DEVICE_ADDRESS_BUFFER : SparkDeviceAddressLookup((SparkDeviceAddress)(uintptr_t)source,bytes);
	if ( dkd == SPARK_DEVICE_ADDRESS_UNKNOWN || skd == SPARK_DEVICE_ADDRESS_UNKNOWN )
		GPU_ARG("copy","an address in the device range lies in no buffer and no mapping");
	if ( dk && sk )
		GPU_TRY(SparkDeviceCopy(stream,to,from,bytes));
	else if ( stream->recording ) {
		stream->recording->broken = 1u;
		GPU_UNSUP("copy","stream capture copies only allocated or registered GPU-addressable memory");
	} else if ( dkd == SPARK_DEVICE_ADDRESS_MAPPED || skd == SPARK_DEVICE_ADDRESS_MAPPED ) {
		uint32_t to_device = GpuDeviceSide(destination,dk,&to,dkd,bytes,&taddr);
		uint32_t from_device = GpuDeviceSide(source,sk,&from,skd,bytes,&faddr);
		GPU_TRY(GpuStageCopy(stream,destination,0,taddr,to_device,source,0,faddr,from_device,bytes,1u));
	} else if ( dk || sk )
		GPU_TRY(GpuStageCopy(stream,destination,dk ? &to : 0,0u,0u,source,sk ? &from : 0,0u,0u,bytes,0u));
	else {
		GPU_TRY(SparkDeviceQueueWait(stream,SPARK_DEVICE_WAIT_FOREVER));
		memmove(destination,source,bytes);
	}
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemcpyAsync(void *destination, const void *source, size_t bytes, SparkGpuCopyKind kind,
	SparkGpuStream stream)
{
	return GpuCopy(destination,source,bytes,kind,stream);
}

static SparkGpuError GpuSyncDef(SparkGpuError e)
{
	SparkGpuStream s = 0;
	return (e == SPARK_GPU_SUCCESS && (e = SparkNvrmGpuDefaultStream(&s)) == SPARK_GPU_SUCCESS) ?
		SparkGpuStreamSynchronize(s) : e;
}
SparkGpuError SparkGpuMemcpy(void *dst, const void *src, size_t n, SparkGpuCopyKind k) { return GpuSyncDef(GpuCopy(
	dst,src,n,k,0)); }

SparkGpuError SparkGpuMemcpy2DAsync(void *destination, size_t dpitch, const void *source, size_t spitch, size_t
	width, size_t height,
	SparkGpuCopyKind kind, SparkGpuStream stream)
{
	size_t row;
	if ( width > dpitch || width > spitch )
		GPU_ARG("copy","a 2D copy's width exceeds a pitch");
	if ( width == dpitch && width == spitch )
		return GpuCopy(destination,source,width * height,kind,stream);
	for (row = 0u; row < height; row++) {
		SparkGpuError error = GpuCopy((uint8_t *)destination + row * dpitch,(const uint8_t *)source + row * spitch,width,
			kind,stream);
		if ( error != SPARK_GPU_SUCCESS ) SPARK_FAIL(error);
	}
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError GpuFill(void *destination, int32_t value, size_t bytes, SparkGpuStream stream)
{
	SparkDeviceRange to;
	if ( !bytes ) return SPARK_GPU_SUCCESS;
	GPU_TRY(GpuReady());
	if ( GpuStream(&stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(g_err);
	if ( GpuRange(destination,bytes,&to) == 0u ) {
		if ( stream->recording )
			stream->recording->broken = 1u;
		GPU_ARG("fill","a fill needs memory this front allocated or registered");
	}
	GPU_TRY(SparkDeviceFill(stream,to,(uint8_t)value,bytes));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemsetAsync(void *destination, int32_t value, size_t bytes, SparkGpuStream stream)
{
	return GpuFill(destination,value,bytes,stream);
}

SparkGpuError SparkGpuMemset(void *dst, int32_t v, size_t n) { return GpuSyncDef(GpuFill(dst,v,n,0)); }

SparkGpuError SparkGpuMemset2DAsync(void *destination, size_t pitch, int32_t value, size_t width, size_t height,
	SparkGpuStream stream)
{
	size_t row;
	if ( width > pitch )
		GPU_ARG("fill","a 2D fill's width exceeds its pitch");
	if ( width == pitch ) return GpuFill(destination,value,width * height,stream);
	for (row = 0u; row < height; row++) {
		SparkGpuError error = GpuFill((uint8_t *)destination + row * pitch,value,width,stream);
		if ( error != SPARK_GPU_SUCCESS ) SPARK_FAIL(error);
	}
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamCreateWithFlags(SparkGpuStream *stream, uint32_t flags)
{
	if ( !stream || flags != SPARK_GPU_STREAM_NON_BLOCKING )
		GPU_UNSUP("queue_create",
			"streams are non-blocking: the hosted runtime has no legacy default stream to synchronise a blocking stream "
				"with");
	GPU_TRY(GpuReady());
	GPU_TRY(SparkDeviceQueueCreate(stream,"gpu stream"));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamCreateWithPriority(SparkGpuStream *stream, uint32_t flags, int32_t priority)
{
	if ( priority )
		GPU_UNSUP("queue_create","the device has one stream priority, 0: the range is 0 to 0");
	return SparkGpuStreamCreateWithFlags(stream,flags);
}

SparkGpuError SparkGpuDeviceGetStreamPriorityRange(int32_t *lo_p, int32_t *hi_p)
{
	if ( lo_p )
		*lo_p = 0;
	if ( hi_p )
		*hi_p = 0;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamDestroy(SparkGpuStream stream)
{
	if ( !stream )
		GPU_ARG("queue_destroy","the default stream is not destroyed");
	GPU_TRY(SparkDeviceQueueWait(stream,SPARK_DEVICE_WAIT_FOREVER));
	GPU_TRY(SparkDeviceQueueDestroy(stream));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream stream)
{
	if ( GpuStream(&stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(g_err);
	GPU_TRY(SparkDeviceQueueWait(stream,SPARK_DEVICE_WAIT_FOREVER));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamQuery(SparkGpuStream stream)
{
	SparkStatus status;
	if ( GpuStream(&stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(g_err);
	status = SparkDeviceQueueQuery(stream);
	if ( status == SPARK_STATUS_PENDING ) return SPARK_GPU_ERROR_NOT_READY;
	if ( status != SPARK_STATUS_OK )
		GPU_FAIL(status);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamWaitEvent(SparkGpuStream stream, SparkGpuEvent event, uint32_t flags)
{
	if ( flags )
		GPU_ARG("queue_wait_event","a stream waits on an event with no flags");
	if ( GpuStream(&stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(g_err);
	GPU_TRY(SparkDeviceQueueWaitEvent(stream,event));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuEventCreateWithFlags(SparkGpuEvent *event, uint32_t flags)
{
	if ( !event || (flags & ~SPARK_GPU_EVENT_DISABLE_TIMING) != 0u )
		GPU_ARG("event_create","an event needs an output and only the disable-timing flag");
	GPU_TRY(GpuReady());
	GPU_TRY(SparkDeviceEventCreate(event));
	return SPARK_GPU_SUCCESS;
}

#include "runtime/device/nvrm/spark_gpu_nvrm_state.h"
SparkGpuError SparkGpuOccupancyMaxActiveBlocksPerMultiprocessor(int32_t *blocks, const void *function, int32_t
	block_threads, size_t shared_bytes)
{
	SparkNvrmOccupancyLimits limits;
	SparkDeviceKernel *kernel = 0;
	uint32_t registers = 0u,stack = 0u,shared = 0u;
	if ( !blocks || block_threads <= 0 || shared_bytes > UINT32_MAX )
		GPU_ARG("occupancy",
			"an occupancy query needs an output, a positive block size and at most 4 GiB of shared memory");
	GPU_TRY(GpuReady());
	GPU_TRY(SparkNvrmRegisteredKernel(function,&kernel));
	GPU_TRY(SparkNvrmKernelResources(kernel,&registers,&stack,&shared));
	if ( SparkNvrmOccupancyLimitsOf(&limits) == 0 )
		GPU_ARG("occupancy","the device reported no per-multiprocessor limits");
	*blocks = (uint64_t)shared + shared_bytes <= UINT32_MAX ? (int32_t)SparkNvrmOccupancy(&limits,(
		uint32_t)block_threads,registers,shared + (uint32_t)shared_bytes) : 0;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuLaunchArgs(const void *bundle_key, const uint8_t *cubin, uint64_t cubin_bytes,
	const char *manifest, uint64_t manifest_bytes, const char *const *names, uint32_t kernel_count,
	uint32_t kernel_index, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
	uint32_t dependent, size_t shared_bytes, SparkGpuStream stream, const SparkGpuArg *args, uint32_t arg_count)
{
	const uint32_t grid[3] = { gx, gy, gz }, block[3] = { bx, by, bz };
	SparkDeviceParameter layout[64];
	_Alignas(64) uint8_t packed[4096];
	uint32_t offset = 0u;
	if ( arg_count > 64u || (arg_count && !args) ) return SPARK_GPU_ERROR_INVALID_VALUE;
	for ( uint32_t i = 0u; i < arg_count; i++ ) {
		uint32_t al = args[i].align ? (uint32_t)args[i].align : 1u;
		if ( !args[i].ext && args[i].bytes > sizeof(args[i].v) ) return SPARK_GPU_ERROR_INVALID_VALUE;
		offset = (offset + al - 1u) / al * al;
		if ( offset + args[i].bytes > sizeof(packed) ) return SPARK_GPU_ERROR_INVALID_VALUE;
		layout[i].offset = offset;
		 layout[i].bytes = args[i].bytes;
		 layout[i].align = al;
		memcpy(packed + offset,args[i].ext ? args[i].ext : (const void *)&args[i].v,args[i].bytes);
		offset += args[i].bytes;
	}
	return SparkNvrmLaunchEmbedded(bundle_key,cubin,cubin_bytes,manifest,manifest_bytes,names,kernel_count,
		kernel_index,grid,block,dependent,shared_bytes,stream,packed,layout,arg_count,offset);
}

typedef struct { const void *key;
 uint64_t gen;
 size_t bytes;
 void *ptr;
 } GpuZeroBuf;
static GpuZeroBuf g_zbuf[16u];
static uint32_t g_zcnt;

static void GpuZeroBuffersRelease(void)
{
	void *ptrs[16u];
	uint32_t count = 0u;
	GPU_LOCK();
	for ( uint32_t i = 0u; i < g_zcnt; i++ )
		ptrs[count++] = g_zbuf[i].ptr;
	g_zcnt = 0u;
	GPU_UNLOCK();
	for ( uint32_t i = 0u; i < count; i++ )
		SparkGpuFree(ptrs[i]);
}

static void *GpuZeroFind(const void *key, uint64_t gen, size_t bytes)
{
	for ( uint32_t i = 0u; i < g_zcnt; i++ )
		if ( g_zbuf[i].key == key && g_zbuf[i].gen == gen && g_zbuf[i].bytes >= bytes ) return g_zbuf[i].ptr;
	return 0;
}
void *SparkGpuContextZeroBuffer(const void *key, size_t bytes)
{
	uint64_t gen = __atomic_load_n(&g_emb_gen,__ATOMIC_ACQUIRE);
	void *ptr = 0, *ex;
	if ( !key || !bytes || GpuReady() != SPARK_STATUS_OK ) return 0;
	GPU_LOCK();
	ex = GpuZeroFind(key,gen,bytes);
	GPU_UNLOCK();
	if ( ex || SparkGpuMalloc(&ptr,bytes) != SPARK_GPU_SUCCESS ) return ex;
	if ( SparkGpuMemset(ptr,0,bytes) != SPARK_GPU_SUCCESS ) {
		SparkGpuFree(ptr);
		return 0;
	}
	GPU_LOCK();
	ex = GpuZeroFind(key,gen,bytes);
	if ( !ex && g_zcnt < 16u ) {
		g_zbuf[g_zcnt++] = (GpuZeroBuf){ key, gen, bytes, ptr };
		ptr = 0;
		ex = g_zbuf[g_zcnt - 1u].ptr;
	}
	GPU_UNLOCK();
	if ( ptr ) SparkGpuFree(ptr);
	return ex;
}
