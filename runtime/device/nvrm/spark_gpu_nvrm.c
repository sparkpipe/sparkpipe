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
static SparkDeviceQueue *g_defq;
static SparkDeviceBuffer g_stg;
static pthread_mutex_t g_stgm = PTHREAD_MUTEX_INITIALIZER;
static int32_t gpu_ordinal;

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

static SparkGpuError GpuRecord(SparkStatus status) { g_err = GpuFromStatus(status);
	 return g_err; }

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
#define NVRM_GPU_FRONT_ABI(sym, sig, expr) SparkGpuError sym sig { return (expr); }

static SparkStatus GpuReady(void)
{
	SparkDeviceConfiguration cfg = {0};
	SparkStatus st = SPARK_STATUS_OK;
	if ( SparkDeviceGetProperties() ) return SPARK_STATUS_OK;
	GPU_LOCK();
	if ( !SparkDeviceGetProperties() ) {
		cfg.ordinal = (uint32_t)gpu_ordinal;
		st = SparkDeviceInitialize(&cfg);
	}
	GPU_UNLOCK();
	return st;
}

SparkGpuError SparkGpuGetLastError(void) { SparkGpuError e = g_err;
	 g_err = SPARK_GPU_SUCCESS;
	 return e; }
NVRM_GPU_FRONT_ABI(SparkGpuPeekAtLastError, (void), g_err)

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
	GPU_TRY(GpuReady());
	GPU_LOCK();
	SparkStatus st = g_defq ? SPARK_STATUS_OK : SparkDeviceQueueCreate(&g_defq,"default stream");
	*stream = g_defq;
	GPU_UNLOCK();
	GPU_TRY(st);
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
static uint32_t gpu_emb_pool_used, gpu_emb_kern_used, g_emb_exit;
static uint64_t g_emb_gen = 1u;
static void GpuZeroBuffersRelease(void);

static void GpuEmbeddedStatsDump(void)
{
	if ( !SparkNvrmOverlayStatsEnabled() ) return;
	GPU_LOCK();
	for ( GpuEmbeddedBundle *b = g_emb; b; b = b->next )
		for ( uint32_t i = 0u; i < b->count; i++ ) {
			uint64_t n = __atomic_load_n(&b->launches[i],__ATOMIC_ACQUIRE);
			if ( n ) fprintf(stderr,"nvrm: skl2-native stats: kernel=%s launches=%" PRIu64 "\n",b->names[i],n);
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
			if ( !s ) b->kernels[i] = 0;
			else { busy++;
				 if ( !*st ) *st = s; }
		}
	if ( !busy && b->library ) {
		SparkStatus s = SparkDeviceLibraryUnload(b->library);
		if ( !s ) b->library = 0;
		else { busy++;
			 if ( !*st ) *st = s; }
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
		if ( !GpuEmbDrop(b,&st) ) { *lk = b->next;
			 b->next = gpu_emb_free;
			 gpu_emb_free = b; }
		else lk = &b->next;
	}
	if ( !g_emb ) { gpu_emb_pool_used = 0u;
		 gpu_emb_kern_used = 0u;
		 gpu_emb_free = 0; }
	GPU_UNLOCK();
	return st;
}

static SparkStatus GpuSyncAllForBundle(uint64_t ns) { return SparkDeviceGetProperties() ?
	SparkDeviceSynchronize(ns) : SPARK_STATUS_OK; }
static void GpuEmbeddedInvalidate(void) { (void)GpuEmbeddedRelease(); }
__attribute__((constructor)) static void GpuBundleHooksInit(void) { SparkNvrmBundleSetHooks(GpuSyncAllForBundle,
	GpuEmbeddedInvalidate); }

SparkGpuError SparkNvrmGpuRelease(void)
{
	SparkStatus st = SPARK_STATUS_OK;
	GpuZeroBuffersRelease();
	GPU_LOCK();
	if ( g_defq ) {
		st = SparkDeviceQueueDestroy(g_defq);
		if ( !st ) g_defq = 0;
	}
	GPU_UNLOCK();
	if ( !st ) st = GpuEmbeddedRelease();
	if ( !st ) st = SparkNvrmRegisteredRelease();
	pthread_mutex_lock(&g_stgm);
	if ( !st && g_stg.bytes ) st = SparkDeviceFree(&g_stg);
	pthread_mutex_unlock(&g_stgm);
	GPU_TRY(st);
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError GpuLayoutAgrees(const SparkDeviceKernel *kernel, const SparkDeviceParameter *layout,
	uint32_t count, uint32_t bytes, const char *name)
{
	const SparkDeviceKernelInfo *info = &kernel->info;
	char text[256];
	if ( info->parameter_count != count || info->parameter_bytes != bytes ) {
		snprintf(text,sizeof(text),"%.48s: the host passes %u parameters in %u bytes, the kernel takes %u in %u",
			name,count,bytes,info->parameter_count,info->parameter_bytes);
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,text);
	}
	for ( uint32_t i = 0u; i < count; i++ ) {
		const SparkDeviceParameter *kp = info->parameters + i, *hp = layout + i;
		if ( kp->offset != hp->offset || kp->bytes != hp->bytes ) {
			snprintf(text,sizeof(text),"%.48s: parameter %u is %u bytes at %u on the host, %u bytes at %u in the kernel",
				name,i,hp->bytes,hp->offset,kp->bytes,kp->offset);
			GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,text);
		}
	}
	return SPARK_GPU_SUCCESS;
}

#define GPU_LAUNCH_CACHE_SIZE 256u
typedef struct { const void *function;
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

static uint32_t GpuCallBad(const GpuCall *c)
{
	if ( !c->g || !c->b || c->sh > UINT32_MAX ) return 1u;
	return c->n && (!c->ly || !c->p);
}

static SparkGpuError GpuLaunchKernel(SparkDeviceKernel *k, const char *nm, const GpuCall *c)
{
	SparkGpuError e = GpuLayoutAgrees(k,c->ly,c->n,c->nb,nm);
	SparkGpuStream s = c->s;
	if ( !e && !s ) e = SparkNvrmGpuDefaultStream(&s);
	if ( e ) SPARK_FAIL(e);
	SparkDeviceLaunch l = {
		.groups = { c->g[0], c->g[1], c->g[2] }, .threads = { c->b[0], c->b[1], c->b[2] },
		.cluster = { c->cl, !!c->cl, !!c->cl }, .shared_bytes = (uint32_t)c->sh,
		.constants = c->nb ? c->p : 0, .constant_bytes = c->nb, .dependent = !!c->dep
	};
	if ( SparkDeviceKernelLaunch(s,k,&l)  ) GPU_FAIL(SparkDeviceLastError()->status);
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError GpuLaunch(const void *fn, const GpuCall *c)
{
	SparkDeviceKernel *k = 0;
	const char *nm = 0;
	uint64_t gen = SparkNvrmRegisteredGeneration();
	GpuLaunchCacheEntry *ce = &g_lcache[(uint32_t)(((uint64_t)(uintptr_t)fn * UINT64_C(0x9e3779b97f4a7c15)) >> 56)];
	if ( GpuCallBad(c) )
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
		if ( SparkNvrmRegisteredResolve(fn,&nm,&k)  ) GPU_FAIL(SparkDeviceLastError()->status);
		*ce = (GpuLaunchCacheEntry){ fn, k, nm, SparkNvrmRegisteredGeneration() };
	}
	return GpuLaunchKernel(k,nm,c);
}

static SparkGpuError GpuLaunchClust(const void *fn, const GpuCall *c)
{
	if ( !c->cl ) GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,
		"a cluster launch names a cluster of at least one block");
	return GpuLaunch(fn,c);
}

static SparkGpuError GpuLaunchPtrs(const void *fn, GpuCall *c, void **args)
{
	SparkDeviceKernel *k = 0;
	SparkDeviceKernelInfo info;
	const char *nm = 0;
	static _Thread_local _Alignas(64) uint8_t pk[32768];
	GPU_TRY(SparkNvrmRegisteredName(fn,&nm));
	GPU_TRY(GpuReady());
	if ( SparkNvrmRegisteredKernel(fn,&k)  || SparkDeviceKernelGetInfo(k,&info)  )
		GPU_FAIL(SparkDeviceLastError()->status);
	if ( info.parameter_count && !args ) GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,
		"a hosted launch needs its arguments");
	if ( info.parameter_bytes > sizeof(pk) ) GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,
		"kernel arguments exceed constant bank capacity");
	if ( info.parameter_bytes ) memset(pk,0,info.parameter_bytes);
	for ( uint32_t i = 0u; i < info.parameter_count; i++ )
		memcpy(pk + info.parameters[i].offset,args[i],info.parameters[i].bytes);
	c->p = pk;
	c->ly = info.parameters;
	c->n = info.parameter_count;
	c->nb = info.parameter_bytes;
	return GpuLaunch(fn,c);
}

NVRM_GPU_FRONT_ABI(SparkNvrmLaunchPacked, (const void *fn, const uint32_t g[3], const uint32_t b[3], size_t sh,
	SparkGpuStream s, const void *p, const SparkDeviceParameter *ly, uint32_t n, uint32_t nb),
	GpuLaunch(fn,&(const GpuCall){ g, b, sh, s, p, ly, 0u, 0u, n, nb }))
NVRM_GPU_FRONT_ABI(SparkNvrmLaunchDependent, (const void *fn, const uint32_t g[3], const uint32_t b[3], size_t sh,
	SparkGpuStream s, const void *p, const SparkDeviceParameter *ly, uint32_t n, uint32_t nb),
	GpuLaunch(fn,&(const GpuCall){ g, b, sh, s, p, ly, 0u, 1u, n, nb }))
NVRM_GPU_FRONT_ABI(SparkNvrmLaunchPointers, (const void *fn, const uint32_t g[3], const uint32_t b[3], uint32_t dep,
	size_t sh, SparkGpuStream s, void **args),
	GpuLaunchPtrs(fn,&(GpuCall){ g, b, sh, s, 0, 0, 0u, dep, 0u, 0u },args))
NVRM_GPU_FRONT_ABI(SparkNvrmLaunchCluster, (const void *fn, const uint32_t g[3], const uint32_t b[3], uint32_t cl,
	uint32_t dep, size_t sh, SparkGpuStream s, const void *p, const SparkDeviceParameter *ly, uint32_t n,
		uint32_t nb),
	GpuLaunchClust(fn,&(const GpuCall){ g, b, sh, s, p, ly, cl, dep, n, nb }))

typedef struct { const void *key;
	 GpuEmbeddedBundle *bundle;
	 uint64_t generation;
	 	} GpuEmbeddedCache;
static _Thread_local GpuEmbeddedCache g_emb_tls;

typedef struct {
	const void *key;
	SparkNvrmMemoryImage img;
	const char *const *names;
	uint32_t count, kidx;
} GpuEmbSpec;

static SparkStatus GpuEmbeddedLoad(const GpuEmbSpec *sp, uint64_t gen, GpuEmbeddedBundle **out)
{
	GpuEmbeddedBundle *b;
	SparkStatus st = GpuReady();
	if ( st != SPARK_STATUS_OK ) return st;
	GPU_LOCK();
	for ( b = g_emb; b; b = b->next )
		if ( b->key == sp->key && b->generation == gen ) { *out = b;
			 GPU_UNLOCK();
			 return SPARK_STATUS_OK; }
	b = sp->count <= GPU_EMB_KERN_MAX - gpu_emb_kern_used ? (GpuEmbeddedBundle *)GpuPoolTakeLocked(
		&gpu_emb_free,(uint8_t *)gpu_emb_pool,&gpu_emb_pool_used,GPU_EMB_POOL_MAX,sizeof(*b)) : 0;
	if ( !b ) {
		GPU_UNLOCK();
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"library_load",GPU_OWNER,0,
			"out of host memory for embedded skl2 bundle");
	}
	b->kernels = &gpu_emb_kerns[gpu_emb_kern_used];
	b->launches = &gpu_emb_launches[gpu_emb_kern_used];
	memset(b->kernels,0,sp->count * sizeof(*b->kernels));
	memset(b->launches,0,sp->count * sizeof(*b->launches));
	gpu_emb_kern_used += sp->count;
	b->key = sp->key;
		 b->generation = gen;
		 b->names = sp->names;
		 b->count = sp->count;
	SparkNvrmMemoryLibrarySet(&sp->img);
	st = SparkDeviceLibraryLoad(&b->library,"memory:skl2","skl2 embedded");
	SparkNvrmMemoryLibrarySet(0);
	for ( uint32_t i = 0u; !st && i < sp->count; i++ )
		st = SparkDeviceKernelCreate(&b->kernels[i],b->library,sp->names[i]);
	if ( st ) {
		SparkStatus ign = SPARK_STATUS_OK;
		GpuEmbDrop(b,&ign);
		gpu_emb_kern_used -= sp->count;
		b->next = gpu_emb_free;
			 gpu_emb_free = b;
		GPU_UNLOCK();
		return st;
	}
	if ( !g_emb_exit ) { atexit(GpuEmbeddedStatsDump);
		 g_emb_exit = 1u; }
	b->next = g_emb;
		 g_emb = b;
		 *out = b;
	GPU_UNLOCK();
	return SPARK_STATUS_OK;
}

static uint32_t GpuEmbBad(const GpuEmbSpec *sp, const GpuCall *c)
{
	if ( !sp->key || !sp->img.cubin || !sp->img.manifest ) return 1u;
	if ( !sp->names || sp->kidx >= sp->count ) return 1u;
	return GpuCallBad(c);
}

static uint32_t GpuEmbCached(const void *key, uint64_t gen)
{
	if ( g_emb_tls.generation != gen || g_emb_tls.key != key ) return 0u;
	return g_emb_tls.bundle && SparkDeviceGetProperties();
}

static SparkGpuError GpuLaunchEmbed(const GpuEmbSpec *sp, const GpuCall *call)
{
	if ( GpuEmbBad(sp,call) )
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,
			"an embedded skl2 launch needs a valid bundle, kernel index, grid, block and parameters");
	SparkNvrmBundle *ovb = SparkNvrmBundleAcquireByKey(sp->key);
	if ( ovb ) {
		SparkDeviceKernel *k = SparkNvrmBundleKernel(ovb,sp->names[sp->kidx]);
		if ( !k ) {
			SparkNvrmBundleRelease(ovb);
			GPU_REFUSE(SPARK_STATUS_NOT_FOUND,"the active skl2 bundle does not contain the requested kernel");
		}
		SparkGpuError e = GpuLaunchKernel(k,sp->names[sp->kidx],call);
		SparkNvrmBundleRelease(ovb);
		return e;
	}
	uint64_t gen = __atomic_load_n(&g_emb_gen,__ATOMIC_ACQUIRE);
	GpuEmbeddedBundle *b = GpuEmbCached(sp->key,gen) ? g_emb_tls.bundle : 0;
	if ( !b ) {
		GPU_TRY(GpuEmbeddedLoad(sp,gen,&b));
		g_emb_tls = (GpuEmbeddedCache){ sp->key, b, gen };
	}
	SparkGpuError e = GpuLaunchKernel(b->kernels[sp->kidx],sp->names[sp->kidx],call);
	if ( !e && SparkNvrmOverlayStatsEnabled() )
		__atomic_add_fetch(&b->launches[sp->kidx],1u,__ATOMIC_RELAXED);
	return e;
}

NVRM_GPU_FRONT_ABI(SparkNvrmLaunchEmbedded, (const void *key, const uint8_t *cubin, uint64_t cb, const char *man,
	uint64_t mb, const char *const *names, uint32_t kcnt, uint32_t kidx, const uint32_t g[3], const uint32_t b[3],
	uint32_t dep, size_t sh, SparkGpuStream s, const void *p, const SparkDeviceParameter *ly, uint32_t n,
		uint32_t nb),
	GpuLaunchEmbed(&(const GpuEmbSpec){ key, { cubin, cb, man, mb }, names, kcnt, kidx },
		&(const GpuCall){ g, b, sh, s, p, ly, 0u, dep, n, nb }))

static SparkGpuError GpuSharedOptIn(const void *function, uint32_t shared_bytes)
{
	const SparkDeviceProperties *prop = SparkDeviceGetProperties();
	const char *name = 0;
	if ( !prop ) GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT,"shared memory is granted on an initialized device");
	if ( SparkNvrmRegisteredName(function,&name)  ) GPU_FAIL(SparkDeviceLastError()->status);
	if ( shared_bytes > prop->max_shared_bytes )
		GPU_REFUSE(SPARK_STATUS_UNSUPPORTED,"the kernel asks for more group-shared memory than the device has");
	return SPARK_GPU_SUCCESS;
}
NVRM_GPU_FRONT_ABI(SparkNvrmSharedMemoryOptIn, (const void *fn, uint32_t sh), GpuSharedOptIn(fn,sh))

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

static SparkGpuError GpuStream(SparkGpuStream *s) { return *s ? SPARK_GPU_SUCCESS : SparkNvrmGpuDefaultStream(s); }

typedef struct { void *host;
	 size_t bytes;
	 SparkDeviceSpace sp;
	 uint32_t acc;
	 const char *op, *ow;
	 	} GpuAllocSpec;

static SparkGpuError GpuAllocReg(void **out, const GpuAllocSpec *s)
{
	GPU_TRY(GpuReady());
	GpuAllocation *e = GpuNodeTake();
	if ( !e ) GPU_REFUSE_IN(s->op,SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the allocation table");
	SparkStatus st = s->host ? SparkDeviceRegister(&e->buffer,s->host,s->bytes,s->acc,s->ow)
		: SparkDeviceAllocate(&e->buffer,s->sp,s->bytes,s->ow);
	if ( st ) { GpuNodePut(e);
		 GPU_FAIL(st); }
	e->host = s->host;
	e->registered = !!s->host;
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
	return GpuAllocReg(p,&(const GpuAllocSpec){ 0, n, sp, 0u, "allocate", ow });
}

static GpuAllocation *GpuTake(const void *pointer, uint32_t registered)
{
	for ( GpuAllocation **link = &g_allocs; *link; link = &(*link)->next ) {
		GpuAllocation *e = *link;
		const void *key = registered ? e->host : (e->buffer.host ? e->buffer.host :
			(const void *)(uintptr_t)e->buffer.device);
		if ( e->registered == registered && key == pointer ) { *link = e->next;
			 return e; }
	}
	return 0;
}

static SparkGpuError GpuRelease(const void *pointer, uint32_t registered, const char *operation)
{
	if ( !pointer ) return SPARK_GPU_SUCCESS;
	GPU_TRY(SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER));
	GPU_LOCK();
		 GpuAllocation *entry = GpuTake(pointer,registered);
		 GPU_UNLOCK();
	if ( !entry ) GPU_REFUSE_IN(operation,SPARK_STATUS_INVALID_ARGUMENT,
		"the pointer is not one this front allocated or registered");
	SparkStatus st = SparkDeviceFree(&entry->buffer);
	if ( st ) {
		GPU_LOCK();
			 entry->next = g_allocs;
			 g_allocs = entry;
			 GPU_UNLOCK();
		GPU_FAIL(st);
	}
	GpuNodePut(entry);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMalloc(void **p, size_t n) { return GpuAllocate(p,n,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
	"gpu malloc"); }
SparkGpuError SparkGpuMallocManaged(void **p, size_t n, uint32_t fl)
{
	if ( fl != SPARK_GPU_MEM_ATTACH_GLOBAL ) GPU_UNSUP("allocate","managed memory is attached globally only");
	return GpuAllocate(p,n,SPARK_DEVICE_SPACE_SHARED_COHERENT,"gpu managed");
}
SparkGpuError SparkGpuMallocHost(void **p, size_t n) { return GpuAllocate(p,n,SPARK_DEVICE_SPACE_HOST_PINNED,
	"gpu host"); }
SparkGpuError SparkGpuHostAlloc(void **p, size_t n, uint32_t fl)
{
	if ( fl & ~(SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) )
		GPU_UNSUP("allocate","host allocations take only the portable and mapped flags");
	return GpuAllocate(p,n,SPARK_DEVICE_SPACE_HOST_PINNED,"gpu host");
}
SparkGpuError SparkGpuHostRegister(void *hp, size_t n, uint32_t fl)
{
	uint32_t ok = SPARK_GPU_HOST_REGISTER_PORTABLE | SPARK_GPU_HOST_REGISTER_MAPPED |
		SPARK_GPU_HOST_REGISTER_READ_ONLY;
	uint32_t ac = (fl & SPARK_GPU_HOST_REGISTER_READ_ONLY) ? SPARK_DEVICE_ACCESS_DEVICE_READ
		: (SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE);
	if ( !hp || !n || (fl & ~ok) )
		GPU_ARG("register","a registration needs host memory, a size and only the portable, mapped or read-only flags");
	return GpuAllocReg(0,&(const GpuAllocSpec){ hp, n, 0, ac, "register", "gpu register" });
}
SparkGpuError SparkGpuHostUnregister(void *hp) { return GpuRelease(hp,1u,"unregister"); }
SparkGpuError SparkGpuFree(void *p) { return GpuRelease(p,0u,"free"); }
SparkGpuError SparkGpuFreeHost(void *p) { return GpuRelease(p,0u,"free"); }

static uint32_t GpuRegisteredRange(const void *pointer, uint64_t bytes, SparkDeviceRange *range)
{
	uint32_t found = 0u;
	GPU_LOCK();
	for ( GpuAllocation *e = g_allocs; e && !found; e = e->next )
		if ( e->registered && (const uint8_t *)pointer >= (const uint8_t *)e->host ) {
			uint64_t off = (uint64_t)((const uint8_t *)pointer - (const uint8_t *)e->host);
			if ( off < e->buffer.bytes && bytes <= e->buffer.bytes - off ) {
				range->buffer = &e->buffer;
					 range->offset = off;
					 found = 1u;
			}
		}
	GPU_UNLOCK();
	return found;
}

static uint32_t GpuRange(const void *p, uint64_t b, SparkDeviceRange *r)
{
	if ( !p ) return 0u;
	return !SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)p,b,r) ? 1u : GpuRegisteredRange(p,b,r);
}

static SparkGpuError GpuHostDevPtr(void **dp, void *hp, uint32_t flags)
{
	SparkDeviceRange r;
	SparkDeviceAddress addr = 0u;
	if ( !dp || flags ) GPU_ARG("host_address","a device pointer lookup needs an output and no flags");
	GPU_TRY(GpuReady());
	if ( !GpuRange(hp,1u,&r) ) GPU_ARG("host_address",
		"the host pointer is not in memory this front allocated or registered");
	GPU_TRY(SparkDeviceAddressOf(r,1u,&addr));
	*dp = (void *)(uintptr_t)addr;
	return SPARK_GPU_SUCCESS;
}
NVRM_GPU_FRONT_ABI(SparkGpuHostGetDevicePointer, (void **dp, void *hp, uint32_t fl), GpuHostDevPtr(dp,hp,fl))

static SparkDeviceRange GpuAt(SparkDeviceRange r, uint64_t off) { r.offset += off;
	 return r; }
static SparkStatus GpuStaging(void)
{
	return g_stg.bytes ? SPARK_STATUS_OK : SparkDeviceAllocate(&g_stg,SPARK_DEVICE_SPACE_HOST_PINNED,
		GPU_STAGING_BYTES,"gpu staging");
}

typedef struct {
	void *ptr;
	SparkDeviceRange rng;
	SparkDeviceAddress addr;
	SparkDeviceAddressKind kind;
	uint32_t known, dev;
} GpuEnd;

typedef struct {
	SparkGpuStream s;
	GpuEnd dst, src;
	uint64_t bytes;
	SparkDeviceAddress bnc;
	uint32_t mapped, h2d;
} GpuXfer;

static void GpuEndInit(GpuEnd *e, const void *p, uint64_t bytes)
{
	e->ptr = (void *)p;
	e->addr = 0u;
	e->known = GpuRange(p,bytes,&e->rng);
	e->kind = e->known ? SPARK_DEVICE_ADDRESS_BUFFER : SparkDeviceAddressLookup((SparkDeviceAddress)(uintptr_t)p,
		bytes);
	if ( e->kind == SPARK_DEVICE_ADDRESS_MAPPED ) { e->addr = (SparkDeviceAddress)(uintptr_t)p;
		 e->dev = 1u; }
	else e->dev = e->known && !SparkDeviceAddressOf(e->rng,bytes,&e->addr) ;
}

static SparkStatus GpuStageChunk(const GpuXfer *x, uint64_t d, uint64_t n)
{
	SparkDeviceRange stg = { &g_stg, 0u };
	SparkStatus st;
	if ( x->h2d ) memcpy(g_stg.host,(const uint8_t *)x->src.ptr + d,n);
	if ( x->mapped ) {
		SparkDeviceAddress da = x->h2d ? x->dst.addr + d : x->bnc;
		SparkDeviceAddress sa = x->h2d ? x->bnc : x->src.addr + d;
		st = SparkDeviceCopyAddresses(x->s,da,sa,n);
	} else {
		SparkDeviceRange dr = x->h2d ? GpuAt(x->dst.rng,d) : stg;
		SparkDeviceRange sr = x->h2d ? stg : GpuAt(x->src.rng,d);
		st = SparkDeviceCopy(x->s,dr,sr,n);
	}
	if ( !st ) st = SparkDeviceQueueWait(x->s,SPARK_DEVICE_WAIT_FOREVER);
	if ( !st && !x->h2d ) memcpy((uint8_t *)x->dst.ptr + d,g_stg.host,n);
	return st;
}

static SparkStatus GpuStageCopy(GpuXfer *x)
{
	if ( x->mapped && x->dst.dev && x->src.dev ) return SparkDeviceCopyAddresses(x->s,x->dst.addr,x->src.addr,
		x->bytes);
	pthread_mutex_lock(&g_stgm);
	SparkStatus st = GpuStaging();
	SparkDeviceRange stg = { &g_stg, 0u };
	x->bnc = 0u;
	if ( !st && x->mapped ) st = SparkDeviceAddressOf(stg,GPU_STAGING_BYTES,&x->bnc);
	x->h2d = x->mapped ? x->dst.dev : x->dst.known;
	for ( uint64_t d = 0u; !st && d < x->bytes; d += GPU_STAGING_BYTES )
		st = GpuStageChunk(x,d,x->bytes - d < GPU_STAGING_BYTES ? x->bytes - d : GPU_STAGING_BYTES);
	pthread_mutex_unlock(&g_stgm);
	return st;
}

static SparkGpuError GpuCopyRun(GpuXfer *x)
{
	if ( x->dst.known && x->src.known ) {
		GPU_TRY(SparkDeviceCopy(x->s,x->dst.rng,x->src.rng,x->bytes));
		return SPARK_GPU_SUCCESS;
	}
	if ( x->s->recording ) {
		x->s->recording->broken = 1u;
		GPU_UNSUP("copy","stream capture copies only allocated or registered GPU-addressable memory");
	}
	x->mapped = (x->dst.kind == SPARK_DEVICE_ADDRESS_MAPPED || x->src.kind == SPARK_DEVICE_ADDRESS_MAPPED) ;
	if ( x->mapped || x->dst.known || x->src.known ) {
		GPU_TRY(GpuStageCopy(x));
		return SPARK_GPU_SUCCESS;
	}
	GPU_TRY(SparkDeviceQueueWait(x->s,SPARK_DEVICE_WAIT_FOREVER));
	memmove(x->dst.ptr,x->src.ptr,x->bytes);
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError GpuCopy(void *dst, const void *src, size_t bytes, SparkGpuCopyKind kind, SparkGpuStream stream)
{
	if ( kind < SPARK_GPU_COPY_HOST_TO_HOST || kind > SPARK_GPU_COPY_DEFAULT )
		GPU_ARG("copy","a copy needs a known kind and both pointers");
	if ( bytes && (!dst || !src) )
		GPU_ARG("copy","a copy needs a known kind and both pointers");
	if ( !bytes ) return SPARK_GPU_SUCCESS;
	GPU_TRY(GpuReady());
	if ( GpuStream(&stream)  ) SPARK_FAIL(g_err);
	GpuXfer x = { .s = stream, .bytes = bytes };
	GpuEndInit(&x.dst,dst,bytes);
	GpuEndInit(&x.src,src,bytes);
	if ( x.dst.kind == SPARK_DEVICE_ADDRESS_UNKNOWN || x.src.kind == SPARK_DEVICE_ADDRESS_UNKNOWN )
		GPU_ARG("copy","an address in the device range lies in no buffer and no mapping");
	return GpuCopyRun(&x);
}

SparkGpuError SparkGpuMemcpyAsync(void *dst, const void *src, size_t n, SparkGpuCopyKind k, SparkGpuStream s)
{ return GpuCopy(dst,src,n,k,s); }

static SparkGpuError GpuSyncDef(SparkGpuError e)
{
	SparkGpuStream s = 0;
	if ( e ) return e;
	e = SparkNvrmGpuDefaultStream(&s);
	return !e ? SparkGpuStreamSynchronize(s) : e;
}
SparkGpuError SparkGpuMemcpy(void *dst, const void *src, size_t n,
	SparkGpuCopyKind k) { return GpuSyncDef(GpuCopy(dst,src,n,k,0)); }

static uint32_t GpuSpan2DOverflow(size_t pitch, size_t w, size_t h, size_t *flat)
{
	size_t tail = 0u;
	if ( __builtin_mul_overflow(w,h,flat) ) return 1u;
	if ( h <= 1u || !w ) return 0u;
	return __builtin_mul_overflow(h - 1u,pitch,&tail) || __builtin_add_overflow(tail,w,&tail);
}

typedef struct { void *dst;
	 size_t dp;
	 const void *src;
	 size_t sp, w, h;
	 SparkGpuCopyKind k;
	 SparkGpuStream s;
	 	} GpuCopy2DSpec;

static SparkGpuError GpuCopy2D(const GpuCopy2DSpec *c)
{
	size_t w = c->w, h = c->h, dp = c->dp, sp = c->sp, flat = 0u;
	if ( w > dp || w > sp ) GPU_ARG("copy","a 2D copy's width exceeds a pitch");
	if ( GpuSpan2DOverflow(dp,w,h,&flat) || GpuSpan2DOverflow(sp,w,h,&flat) )
		GPU_ARG("copy","a 2D copy span overflows size_t");
	if ( !w || !h || (w == dp && w == sp) ) return GpuCopy(c->dst,c->src,flat,c->k,c->s);
	for ( size_t r = 0u; r < h; r++ ) {
		SparkGpuError e = GpuCopy((uint8_t *)c->dst + r * dp,(const uint8_t *)c->src + r * sp,w,c->k,c->s);
		if ( e ) SPARK_FAIL(e);
	}
	return SPARK_GPU_SUCCESS;
}
NVRM_GPU_FRONT_ABI(SparkGpuMemcpy2DAsync, (void *dst, size_t dp, const void *src, size_t sp, size_t w, size_t h,
	SparkGpuCopyKind k, SparkGpuStream s), GpuCopy2D(&(const GpuCopy2DSpec){ dst, dp, src, sp, w, h, k, s }))

static SparkGpuError GpuFill(void *destination, int32_t value, size_t bytes, SparkGpuStream stream)
{
	SparkDeviceRange to;
	if ( !bytes ) return SPARK_GPU_SUCCESS;
	GPU_TRY(GpuReady());
	if ( GpuStream(&stream)  ) SPARK_FAIL(g_err);
	if ( !GpuRange(destination,bytes,&to) ) {
		if ( stream->recording ) stream->recording->broken = 1u;
		GPU_ARG("fill","a fill needs memory this front allocated or registered");
	}
	GPU_TRY(SparkDeviceFill(stream,to,(uint8_t)value,bytes));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemsetAsync(void *dst, int32_t v, size_t n, SparkGpuStream s) { return GpuFill(dst,v,n,s); }
SparkGpuError SparkGpuMemset(void *dst, int32_t v, size_t n) { return GpuSyncDef(GpuFill(dst,v,n,0)); }

typedef struct { void *dst;
	 size_t pitch, w, h;
	 int32_t val;
	 SparkGpuStream s;
	 	} GpuFill2DSpec;

static SparkGpuError GpuFill2D(const GpuFill2DSpec *f)
{
	size_t w = f->w, h = f->h, p = f->pitch, flat = 0u;
	if ( w > p ) GPU_ARG("fill","a 2D fill's width exceeds its pitch");
	if ( GpuSpan2DOverflow(p,w,h,&flat) ) GPU_ARG("fill","a 2D fill span overflows size_t");
	if ( !w || !h || w == p ) return GpuFill(f->dst,f->val,flat,f->s);
	for ( size_t r = 0u; r < h; r++ ) {
		SparkGpuError e = GpuFill((uint8_t *)f->dst + r * p,f->val,w,f->s);
		if ( e ) SPARK_FAIL(e);
	}
	return SPARK_GPU_SUCCESS;
}
NVRM_GPU_FRONT_ABI(SparkGpuMemset2DAsync, (void *dst, size_t pitch, int32_t val, size_t w, size_t h,
	SparkGpuStream s),
	GpuFill2D(&(const GpuFill2DSpec){ dst, pitch, w, h, val, s }))

static SparkGpuError GpuStreamFlags(SparkGpuStream *stream, uint32_t flags)
{
	if ( !stream || flags != SPARK_GPU_STREAM_NON_BLOCKING )
		GPU_UNSUP("queue_create",
			"streams are non-blocking: the hosted runtime has no legacy default stream to synchronise a blocking stream with");
	GPU_TRY(GpuReady());
	GPU_TRY(SparkDeviceQueueCreate(stream,"gpu stream"));
	return SPARK_GPU_SUCCESS;
}
NVRM_GPU_FRONT_ABI(SparkGpuStreamCreateWithFlags, (SparkGpuStream *s, uint32_t fl), GpuStreamFlags(s,fl))

static SparkGpuError GpuStreamPrio(SparkGpuStream *stream, uint32_t flags, int32_t priority)
{
	if ( priority ) GPU_UNSUP("queue_create","the device has one stream priority, 0: the range is 0 to 0");
	return GpuStreamFlags(stream,flags);
}
NVRM_GPU_FRONT_ABI(SparkGpuStreamCreateWithPriority, (SparkGpuStream *s, uint32_t fl, int32_t pr), GpuStreamPrio(s,
	fl,pr))

static SparkGpuError GpuPrioRange(int32_t *lo, int32_t *hi)
{
	if ( lo ) *lo = 0;
	if ( hi ) *hi = 0;
	return SPARK_GPU_SUCCESS;
}
NVRM_GPU_FRONT_ABI(SparkGpuDeviceGetStreamPriorityRange, (int32_t *lo, int32_t *hi), GpuPrioRange(lo,hi))

SparkGpuError SparkGpuStreamDestroy(SparkGpuStream stream)
{
	if ( !stream ) GPU_ARG("queue_destroy","the default stream is not destroyed");
	GPU_TRY(SparkDeviceQueueWait(stream,SPARK_DEVICE_WAIT_FOREVER));
	GPU_TRY(SparkDeviceQueueDestroy(stream));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream stream)
{
	if ( GpuStream(&stream)  ) SPARK_FAIL(g_err);
	GPU_TRY(SparkDeviceQueueWait(stream,SPARK_DEVICE_WAIT_FOREVER));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamQuery(SparkGpuStream stream)
{
	if ( GpuStream(&stream)  ) SPARK_FAIL(g_err);
	SparkStatus st = SparkDeviceQueueQuery(stream);
	if ( st == SPARK_STATUS_PENDING ) return SPARK_GPU_ERROR_NOT_READY;
	GPU_TRY(st);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamWaitEvent(SparkGpuStream stream, SparkGpuEvent event, uint32_t flags)
{
	if ( flags ) GPU_ARG("queue_wait_event","a stream waits on an event with no flags");
	if ( GpuStream(&stream)  ) SPARK_FAIL(g_err);
	GPU_TRY(SparkDeviceQueueWaitEvent(stream,event));
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError GpuEventFlags(SparkGpuEvent *event, uint32_t flags)
{
	if ( !event || (flags & ~SPARK_GPU_EVENT_DISABLE_TIMING) )
		GPU_ARG("event_create","an event needs an output and only the disable-timing flag");
	GPU_TRY(GpuReady());
	GPU_TRY(SparkDeviceEventCreate(event));
	return SPARK_GPU_SUCCESS;
}
NVRM_GPU_FRONT_ABI(SparkGpuEventCreateWithFlags, (SparkGpuEvent *ev, uint32_t fl), GpuEventFlags(ev,fl))

#include "runtime/device/nvrm/spark_gpu_nvrm_state.h"

static SparkGpuError GpuOccBlocks(int32_t *blocks, const void *function, int32_t threads, size_t shared_bytes)
{
	SparkNvrmOccupancyLimits limits;
	SparkDeviceKernel *kernel = 0;
	uint32_t regs = 0u, stack = 0u, sh = 0u;
	if ( !blocks || threads <= 0 || shared_bytes > UINT32_MAX )
		GPU_ARG("occupancy",
			"an occupancy query needs an output, a positive block size and at most 4 GiB of shared memory");
	GPU_TRY(GpuReady());
	GPU_TRY(SparkNvrmRegisteredKernel(function,&kernel));
	GPU_TRY(SparkNvrmKernelResources(kernel,&regs,&stack,&sh));
	if ( !SparkNvrmOccupancyLimitsOf(&limits) ) GPU_ARG("occupancy",
		"the device reported no per-multiprocessor limits");
	*blocks = (uint64_t)sh + shared_bytes <= UINT32_MAX
		? (int32_t)SparkNvrmOccupancy(&limits,(uint32_t)threads,regs,sh + (uint32_t)shared_bytes) : 0;
	return SPARK_GPU_SUCCESS;
}
NVRM_GPU_FRONT_ABI(SparkGpuOccupancyMaxActiveBlocksPerMultiprocessor,
	(int32_t *b, const void *fn, int32_t th, size_t sh), GpuOccBlocks(b,fn,th,sh))

static SparkGpuError GpuLaunchArgList(const GpuEmbSpec *sp, GpuCall *call, const SparkGpuArg *args, uint32_t acnt)
{
	SparkDeviceParameter layout[64];
	_Alignas(64) uint8_t packed[4096];
	uint32_t off = 0u;
	if ( acnt > 64u || (acnt && !args) ) return SPARK_GPU_ERROR_INVALID_VALUE;
	for ( uint32_t i = 0u; i < acnt; i++ ) {
		const SparkGpuArg *a = args + i;
		uint32_t al = a->align ? a->align : 1u, nb = a->bytes;
		if ( !a->ext && nb > sizeof(a->v) ) return SPARK_GPU_ERROR_INVALID_VALUE;
		off = (off + al - 1u) / al * al;
		if ( off + nb > sizeof(packed) ) return SPARK_GPU_ERROR_INVALID_VALUE;
		layout[i] = (SparkDeviceParameter){ off, nb, al };
		memcpy(packed + off,a->ext ? a->ext : &a->v,nb);
		off += nb;
	}
	call->p = packed;
		 call->ly = layout;
		 call->n = acnt;
		 call->nb = off;
	return GpuLaunchEmbed(sp,call);
}
NVRM_GPU_FRONT_ABI(SparkGpuLaunchArgs, (const void *key, const uint8_t *cubin, uint64_t cb, const char *man,
	uint64_t mb, const char *const *names, uint32_t kcnt, uint32_t kidx, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t bx, uint32_t by, uint32_t bz, uint32_t dep, size_t sh, SparkGpuStream s, const SparkGpuArg *args,
		uint32_t acnt),
	GpuLaunchArgList(&(const GpuEmbSpec){ key, { cubin, cb, man, mb }, names, kcnt, kidx },
		&(GpuCall){ (const uint32_t[3]){ gx, gy, gz }, (const uint32_t[3]){ bx, by, bz }, sh, s, 0, 0, 0u, dep, 0u,
			0u },
		args,acnt))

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
	uint32_t cnt = 0u;
	GPU_LOCK();
	for ( uint32_t i = 0u; i < g_zcnt; i++ ) ptrs[cnt++] = g_zbuf[i].ptr;
	g_zcnt = 0u;
	GPU_UNLOCK();
	for ( uint32_t i = 0u; i < cnt; i++ ) SparkGpuFree(ptrs[i]);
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
	if ( !key || !bytes || GpuReady()  ) return 0;
	GPU_LOCK();
		 ex = GpuZeroFind(key,gen,bytes);
		 GPU_UNLOCK();
	if ( ex || SparkGpuMalloc(&ptr,bytes)  ) return ex;
	if ( SparkGpuMemset(ptr,0,bytes)  ) { SparkGpuFree(ptr);
		 return 0; }
	GPU_LOCK();
	ex = GpuZeroFind(key,gen,bytes);
	if ( !ex && g_zcnt < 16u ) { g_zbuf[g_zcnt++] = (GpuZeroBuf){ key, gen, bytes, ptr };
		 ptr = 0;
		 ex = g_zbuf[g_zcnt - 1u].ptr; }
	GPU_UNLOCK();
	if ( ptr ) SparkGpuFree(ptr);
	return ex;
}
