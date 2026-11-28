#pragma once

#if defined(__CUDACC__)
#include <cuda.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <mutex>
#include "sparkpipe/spark_weightd_mesh_hybrid.h"
#include "build/skl2_allreduce_policy.h"
#include "build/skl2_allreduce_embedded.h"

#define SPARK_TP_MESH_FAST_STREAM_REDUCE_MAX_ELEMENTS SKL2_ALLREDUCE_STREAM_REDUCE_MAX_ELEMENTS
#define SPARK_TP_MESH_FAST_RSAG_STREAM_SPAN_MAX SKL2_ALLREDUCE_RSAG_STREAM_SPAN_MAX
#define SPARK_TP_MESH_FAST_RSAG_FUSED_MAX_ELEMENTS SKL2_ALLREDUCE_RSAG_FUSED_MAX_ELEMENTS
#define SPARK_TP_MESH_FAST_GATHER_FUSED_MAX_LOCAL SKL2_ALLREDUCE_GATHER_FUSED_MAX_LOCAL
#define SPARK_TP_MESH_FAST_A2A_FUSED_MAX_ELEMENTS SKL2_ALLREDUCE_A2A_FUSED_MAX_ELEMENTS
#define SPARK_TP_MESH_FAST_MAX_U64_FUSED_MAX_ELEMENTS SKL2_ALLREDUCE_MAX_U64_FUSED_MAX_ELEMENTS
#define SPARK_TP_MESH_FAST_2D_MIN_ELEMENTS SKL2_ALLREDUCE_TWO_D_MIN_ELEMENTS
#define SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS 128u
#define SPARK_TP_MESH_FAST_FUSED_THREADS 512u
#define SPARK_TP_MESH_FAST_WIDE_GATHER_MIN_ELEMENTS SKL2_ALLREDUCE_WIDE_GATHER_MIN_ELEMENTS
#define SPARK_TP_MESH_FAST_WIDE_PUBLISH_BYTES SKL2_ALLREDUCE_WIDE_PUBLISH_BYTES
#define SPARK_TP_MESH_FAST_WIDE_STAGE_BYTES SKL2_ALLREDUCE_WIDE_STAGE_BYTES
#define SPARK_TP_MESH_FAST_2D_CAP_ELEMENTS (16u * ((((SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES - 8u) / sizeof(uint16_t)) / 4u) & ~UINT64_C(15)))

#define SPARK_TP_MESH_WIRE_CODEC_BF16 0u
#define SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32 1u
#define SPARK_TP_MESH_WIRE_CODEC_FP8_B32 2u
#define SPARK_TP_MESH_WIRE_CODEC_FP8_B16 3u
#define SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32_AG 4u
#define SPARK_TP_MESH_WIRE_CODEC_FP8_B32_AG 5u
#define SPARK_TP_MESH_WIRE_CODEC_FP8_B16_AG 6u
#define SPARK_TP_MESH_WIRE_MIN_ELEMENTS 524288u

static uint32_t SparkTpMeshWireCodecState = UINT32_MAX;
static thread_local uint32_t SparkTpMeshWireCodecAllowedTls = 1u;
static thread_local uint32_t SparkTpMeshTwoDAllowedTls = 1u;

static inline uint32_t SparkTpMeshParseWireCodecEnv(const char *val)
{
    if ( val == 0 || val[0] == '\0' || strcmp(val,"bf16") == 0 || strcmp(val,"0") == 0 )
        return SPARK_TP_MESH_WIRE_CODEC_BF16;
    if ( strcmp(val,"mxfp8") == 0 || strcmp(val,"mxfp8_b32") == 0 )
        return SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32;
    if ( strcmp(val,"fp8_b32") == 0 || strcmp(val,"mxfp8_bf16") == 0 )
        return SPARK_TP_MESH_WIRE_CODEC_FP8_B32;
    if ( strcmp(val,"fp8_b16") == 0 || strcmp(val,"fp8_f16") == 0 )
        return SPARK_TP_MESH_WIRE_CODEC_FP8_B16;
    if ( strcmp(val,"mxfp8_ag") == 0 || strcmp(val,"mxfp8_b32_ag") == 0 )
        return SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32_AG;
    if ( strcmp(val,"fp8_b32_ag") == 0 || strcmp(val,"mxfp8_bf16_ag") == 0 )
        return SPARK_TP_MESH_WIRE_CODEC_FP8_B32_AG;
    if ( strcmp(val,"fp8_b16_ag") == 0 || strcmp(val,"fp8_f16_ag") == 0 )
        return SPARK_TP_MESH_WIRE_CODEC_FP8_B16_AG;
    return SPARK_TP_MESH_WIRE_CODEC_BF16;
}

static inline uint32_t SparkTpMeshFastWireCodec(void)
{
    uint32_t cur = __atomic_load_n(&SparkTpMeshWireCodecState,__ATOMIC_ACQUIRE);
    if ( cur == UINT32_MAX )
    {
        cur = SparkTpMeshParseWireCodecEnv(getenv("SPARK_MESH_WIRE_CODEC"));
        __atomic_store_n(&SparkTpMeshWireCodecState,cur,__ATOMIC_RELEASE);
    }
    return cur;
}

static inline void SparkTpMeshFastSetWireCodec(uint32_t codec)
{
    __atomic_store_n(&SparkTpMeshWireCodecState,codec <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16_AG ? codec : SPARK_TP_MESH_WIRE_CODEC_BF16,__ATOMIC_RELEASE);
}

static inline uint32_t SparkTpMeshFastSetWireCodecAllowed(uint32_t allowed)
{ uint32_t prev = SparkTpMeshWireCodecAllowedTls; SparkTpMeshWireCodecAllowedTls = allowed != 0u ? 1u : 0u; return prev; }
static inline uint32_t SparkTpMeshFastWireCodecAllowed(void) { return SparkTpMeshWireCodecAllowedTls; }
static inline uint32_t SparkTpMeshFastSetTwoDAllowed(uint32_t allowed)
{ uint32_t prev = SparkTpMeshTwoDAllowedTls; SparkTpMeshTwoDAllowedTls = allowed != 0u ? 1u : 0u; return prev; }
static inline uint32_t SparkTpMeshFastTwoDAllowed(void) { return SparkTpMeshTwoDAllowedTls; }

struct SparkTpMeshHybridRegion { void *host,*device; };
struct SparkTpMeshHybridOverride { const void *gate_dev; SparkWeightdMeshHybridCtrl *ctrl_dev; uint8_t *shm_dev; uint32_t band; };
struct SparkTpMeshHybridHostState
{
    uint32_t disabled_init,disabled,host_page_tables,region_count,override_count,shm_registered;
    SparkTpMeshHybridRegion regions[4u];
    SparkTpMeshHybridOverride overrides[4u];
    uint64_t shm_generation,shm_failed_generation,shm_bytes;
    void *shm_host;
    uint8_t *shm_dev;
    char shm_path[SPARK_WEIGHTD_MESH_HYBRID_SHM_PATH_BYTES];
};

static SparkTpMeshHybridHostState SparkTpMeshFastHybridHost;

struct __align__(16) SparkTpMeshHybridGpuCache
{
    const SparkWeightdMeshHybridCtrl *ctrl;
    uint64_t last_hyb_seq;
    uint32_t gen,owner_band,owner_rank,degree,peer_count,all_peers_mask,min_max_inline,dbrec_in_shm,rem_sq,rem_wr;
    uint32_t pad[2u];
    uint32_t pi[SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS];
    uint32_t wrs[SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS];
    SparkWeightdMeshHybridPeer peers[SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS];
};

static_assert(sizeof(SparkTpMeshHybridGpuCache) == 1216u,"hybrid cache stride");
static_assert(offsetof(SparkTpMeshHybridGpuCache,last_hyb_seq) == 8u,"hybrid cache last_hyb_seq");
static_assert(offsetof(SparkTpMeshHybridGpuCache,pi) == 64u,"hybrid cache pi");
static_assert(offsetof(SparkTpMeshHybridGpuCache,wrs) == 128u,"hybrid cache wrs");
static_assert(offsetof(SparkTpMeshHybridGpuCache,peers) == 192u,"hybrid cache peers");
static_assert(SPARK_WEIGHTD_MESH_BANDS == 8u,"mesh bands");
static_assert(SPARK_WEIGHTD_MESH_SLOTS_PER_BAND == 64u,"slots per band");
static_assert(SPARK_WEIGHTD_MESH_SLOT_BYTES == 1048640u,"slot bytes");
static_assert(SPARK_WEIGHTD_MESH_DOORBELL_ALT_WORDS * sizeof(uint64_t) == 22016u,"db alt bytes");
static_assert(offsetof(SparkTpMeshRoundControl,round_seq_prior) == 312u,"round_seq_prior");
static_assert(offsetof(SparkWeightdMeshWaitRequest,capabilities) == 88u,"gate capabilities");
static_assert(offsetof(SparkWeightdMeshHybridCtrl,cpu_issued_seq) == 1792u,"hybrid cpu_issued_seq");
static_assert(offsetof(LmWeightPrefetchGroup,progress) == 104u,"prefetch progress");

struct AllReduceSkl2BundleTag {};

template<typename... Args>
static inline SparkGpuError SparkTpAllReduceSkl2Launch(uint32_t id,dim3 grid,uint32_t block,SparkGpuStream stream,Args... args)
{
    return LmLaunchEmbedded<AllReduceSkl2BundleTag>(
        kAllReduceSkl2Cubin,(uint64_t)sizeof(kAllReduceSkl2Cubin),
        (const char *)kAllReduceSkl2Manifest,(uint64_t)sizeof(kAllReduceSkl2Manifest),
        kAllReduceSkl2Names,(uint32_t)ALLREDUCESKL2_COUNT,id,grid,dim3(block,1u,1u),0u,stream,args...);
}

static inline void *SparkTpMeshHybridDevCachePtr(void)
{
    static std::mutex lock;
    static CUcontext cached_ctx = 0;
    static CUdeviceptr cached_ptr = 0;
    CUcontext ctx = 0;
    if ( (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == 0) &&
         (SparkGpuFree(0) != SPARK_GPU_SUCCESS || cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == 0) )
        return 0;
    std::lock_guard<std::mutex> guard(lock);
    if ( ctx != cached_ctx || cached_ptr == 0 )
    {
        CUdeviceptr ptr = 0;
        const size_t bytes = sizeof(SparkTpMeshHybridGpuCache) * (size_t)SPARK_WEIGHTD_MESH_BANDS;
        if ( cuMemAlloc(&ptr,bytes) != CUDA_SUCCESS ) return 0;
        if ( cuMemsetD8(ptr,0u,bytes) != CUDA_SUCCESS ) { (void)cuMemFree(ptr); return 0; }
        cached_ctx = ctx;
        cached_ptr = ptr;
    }
    return (void *)(uintptr_t)cached_ptr;
}

static inline uint32_t SparkTpMeshFastHybridDisabled(void)
{
    if ( __atomic_load_n(&SparkTpMeshFastHybridHost.disabled_init,__ATOMIC_ACQUIRE) == 0u )
    {
        const char *env = getenv("SPARK_MESH_HYBRID_DISABLE");
        uint32_t dis = env != 0 && env[0] != '\0' && strcmp(env,"0") != 0 ? 1u : 0u;
        __atomic_store_n(&SparkTpMeshFastHybridHost.disabled,dis,__ATOMIC_RELAXED);
        __atomic_store_n(&SparkTpMeshFastHybridHost.disabled_init,1u,__ATOMIC_RELEASE);
    }
    return __atomic_load_n(&SparkTpMeshFastHybridHost.disabled,__ATOMIC_ACQUIRE);
}

static inline void SparkTpMeshFastHybridRecordRegion(void *host,void *device)
{
    int dev = 0,pageable = 0,host_tables = 0;
    if ( SparkGpuGetDevice(&dev) == SPARK_GPU_SUCCESS &&
         SparkGpuDeviceGetAttribute(&pageable,SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,dev) == SPARK_GPU_SUCCESS &&
         SparkGpuDeviceGetAttribute(&host_tables,SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,dev) == SPARK_GPU_SUCCESS &&
         pageable == 1 && host_tables == 1 )
        SparkTpMeshFastHybridHost.host_page_tables = 1u;
    if ( host == 0 || device == 0 )
        return;
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.region_count; ++i )
        if ( SparkTpMeshFastHybridHost.regions[i].device == device )
        {
            SparkTpMeshFastHybridHost.regions[i].host = host;
            return;
        }
    uint32_t slot = SparkTpMeshFastHybridHost.region_count < 4u ? SparkTpMeshFastHybridHost.region_count++ : 3u;
    SparkTpMeshFastHybridHost.regions[slot].host = host;
    SparkTpMeshFastHybridHost.regions[slot].device = device;
}

static inline void SparkTpMeshFastHybridBindOverride(
    const void *gate_dev,SparkWeightdMeshHybridCtrl *ctrl_dev,uint8_t *shm_dev,uint32_t band)
{
    if ( gate_dev == 0 ) return;
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.override_count; ++i )
        if ( SparkTpMeshFastHybridHost.overrides[i].gate_dev == gate_dev )
        {
            SparkTpMeshFastHybridHost.overrides[i] = {gate_dev,ctrl_dev,shm_dev,band};
            return;
        }
    uint32_t slot = SparkTpMeshFastHybridHost.override_count < 4u ? SparkTpMeshFastHybridHost.override_count++ : 3u;
    SparkTpMeshFastHybridHost.overrides[slot] = {gate_dev,ctrl_dev,shm_dev,band};
}

static inline void SparkTpMeshFastHybridClearOverride(const void *gate_dev)
{
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.override_count; ++i )
        if ( SparkTpMeshFastHybridHost.overrides[i].gate_dev == gate_dev )
        { SparkTpMeshFastHybridHost.overrides[i].ctrl_dev = 0; SparkTpMeshFastHybridHost.overrides[i].shm_dev = 0; return; }
}

static inline uint8_t *SparkTpMeshFastHybridMapShm(SparkGpuStream stream,const SparkWeightdMeshHybridCtrl *ctrl_host)
{
    SparkTpMeshHybridHostState *st = &SparkTpMeshFastHybridHost;
    SparkGpuCaptureStatus cap_status = SPARK_GPU_CAPTURE_STATUS_NONE;
    uint64_t gen = __atomic_load_n(&ctrl_host->shm_generation,__ATOMIC_ACQUIRE);
    uint64_t bytes = ctrl_host->shm_bytes;
    char path[SPARK_WEIGHTD_MESH_HYBRID_SHM_PATH_BYTES];
    if ( gen == 0u || bytes == 0u || bytes > (uint64_t)SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES * 4u ) return 0;
    memcpy(path,ctrl_host->shm_path,sizeof(path));
    path[sizeof(path) - 1u] = '\0';
    if ( path[0] == '\0' ) return 0;
    if ( st->shm_dev != 0 && st->shm_generation == gen && strcmp(st->shm_path,path) == 0 ) return st->shm_dev;
    if ( st->shm_failed_generation == gen ) return 0;
    (void)SparkGpuStreamIsCapturing(stream,&cap_status);
    if ( cap_status != SPARK_GPU_CAPTURE_STATUS_NONE && st->host_page_tables == 0u ) return 0;
    if ( st->shm_host != 0 )
    {
        if ( st->shm_registered != 0u && cap_status == SPARK_GPU_CAPTURE_STATUS_NONE ) (void)SparkGpuHostUnregister(st->shm_host);
        (void)munmap(st->shm_host,(size_t)st->shm_bytes);
        st->shm_host = 0; st->shm_dev = 0; st->shm_bytes = 0u; st->shm_registered = 0u; st->shm_generation = 0u; st->shm_path[0] = '\0';
    }
    int fd = open(path,O_RDWR | O_CLOEXEC);
    if ( fd < 0 ) { st->shm_failed_generation = gen; return 0; }
    void *mapped = mmap(0,(size_t)bytes,PROT_READ | PROT_WRITE,MAP_SHARED,fd,0);
    (void)close(fd);
    if ( mapped == MAP_FAILED ) { st->shm_failed_generation = gen; return 0; }
    void *dev_ptr = 0;
    uint32_t registered = 0u;
    if ( cap_status == SPARK_GPU_CAPTURE_STATUS_NONE )
    {
        if ( SparkGpuHostRegister(mapped,(size_t)bytes,SPARK_GPU_HOST_REGISTER_PORTABLE | SPARK_GPU_HOST_REGISTER_MAPPED) == SPARK_GPU_SUCCESS )
        {
            registered = 1u;
            if ( SparkGpuHostGetDevicePointer(&dev_ptr,mapped,0u) != SPARK_GPU_SUCCESS ) { (void)SparkGpuGetLastError(); dev_ptr = 0; }
        }
        else (void)SparkGpuGetLastError();
    }
    if ( dev_ptr == 0 && st->host_page_tables != 0u )
    {
        volatile uint8_t *pages = (volatile uint8_t *)mapped;
        for ( uint64_t off = 0u; off < bytes; off += 4096u ) (void)pages[off];
        dev_ptr = mapped;
    }
    if ( dev_ptr == 0 )
    { if ( registered != 0u ) (void)SparkGpuHostUnregister(mapped); (void)munmap(mapped,(size_t)bytes); return 0; }
    st->shm_host = mapped; st->shm_dev = (uint8_t *)dev_ptr; st->shm_bytes = bytes;
    st->shm_registered = registered; st->shm_generation = gen;
    memcpy(st->shm_path,path,sizeof(st->shm_path));
    return st->shm_dev;
}

static inline void SparkTpMeshFastHybridResolve(
    SparkGpuStream stream,const void *entry,const void *gate,uint64_t slot_bytes,
    SparkWeightdMeshHybridCtrl **ctrl_out,uint8_t **shm_out,uint32_t *band_out)
{
    *ctrl_out = 0; *shm_out = 0; *band_out = 0u;
    if ( SparkTpMeshFastHybridDisabled() != 0u || slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES ) return;
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.override_count; ++i )
        if ( SparkTpMeshFastHybridHost.overrides[i].gate_dev == gate &&
             SparkTpMeshFastHybridHost.overrides[i].ctrl_dev != 0 && SparkTpMeshFastHybridHost.overrides[i].shm_dev != 0 )
        { *ctrl_out = SparkTpMeshFastHybridHost.overrides[i].ctrl_dev; *shm_out = SparkTpMeshFastHybridHost.overrides[i].shm_dev; *band_out = SparkTpMeshFastHybridHost.overrides[i].band; return; }
    const uintptr_t entry_addr = (uintptr_t)entry,gate_addr = (uintptr_t)gate;
    const uint64_t db_span = (uint64_t)SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
    const uint64_t wait_span = (uint64_t)SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES;
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.region_count; ++i )
    {
        const uintptr_t dev_base = (uintptr_t)SparkTpMeshFastHybridHost.regions[i].device;
        const uintptr_t db_base = dev_base + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET,wait_base = dev_base + SPARK_WEIGHTD_MESH_WAIT_OFFSET;
        if ( entry_addr < db_base || entry_addr >= db_base + db_span || gate_addr < wait_base || gate_addr >= wait_base + wait_span ) continue;
        const uint64_t cell_idx = (entry_addr - db_base) / SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
        const uint8_t *host_base = (const uint8_t *)SparkTpMeshFastHybridHost.regions[i].host;
        const SparkWeightdMeshWaitRequest *gate_host = (const SparkWeightdMeshWaitRequest *)(host_base + SPARK_WEIGHTD_MESH_WAIT_OFFSET + cell_idx * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
        if ( (__atomic_load_n(&gate_host->capabilities,__ATOMIC_ACQUIRE) & SPARK_WEIGHTD_MESH_CAPABILITY_HYBRID_SQ) == 0u ) return;
        const SparkWeightdMeshHybridCtrl *ctrl_host = (const SparkWeightdMeshHybridCtrl *)(host_base + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET);
        if ( ctrl_host->magic != SPARK_WEIGHTD_MESH_HYBRID_MAGIC || ctrl_host->version != SPARK_WEIGHTD_MESH_HYBRID_VERSION ) return;
        uint8_t *shm_dev = SparkTpMeshFastHybridMapShm(stream,ctrl_host);
        if ( shm_dev == 0 ) return;
        *ctrl_out = (SparkWeightdMeshHybridCtrl *)((uint8_t *)dev_base + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET);
        *shm_out = shm_dev; *band_out = (uint32_t)(cell_idx / SPARK_WEIGHTD_MESH_RANKS_PER_BAND);
        return;
    }
}

static inline uint32_t SparkTpMeshFastGatherStripes(uint64_t slice_elements,uint32_t degree)
{
    const uint32_t max_stripes = SparkTpMeshMultiprocessors() / degree;
    const uint32_t wanted = slice_elements > 65536u ? 4u : (slice_elements > 16384u ? 2u : 1u);
    if ( max_stripes < 1u ) return 1u;
    return wanted < max_stripes ? wanted : max_stripes;
}

static inline uint32_t SparkTpMeshFastCanStreamReduce(
    uint64_t elements,uint32_t degree,uint32_t wide256,uint32_t has_prefetch)
{
    (void)degree;
    const uint32_t vecs = (uint32_t)(elements / (wide256 != 0u ? 16u : 8u));
    const uint32_t compute_blocks = (vecs + SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS - 1u) /
        SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS;
    return compute_blocks + has_prefetch <= SparkTpMeshMultiprocessors() ? 1u : 0u;
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static inline uint64_t SparkTpMeshWireBytes(uint64_t elements)
{
    const uint64_t raw = elements + (elements / BLOCK) * (uint64_t)SCALE_BYTES;
    return (raw + 7u) & ~UINT64_C(7);
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static inline uint64_t SparkTpMeshWireHalfWidth(void)
{
    const uint64_t per256 = 256u + (256u / BLOCK) * (uint64_t)SCALE_BYTES;
    return (SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / per256) * 256u;
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static inline uint32_t SparkTpMxfp8StageId(void)
{
    if constexpr ( BLOCK == 32u && SCALE_BYTES == 1u ) return ALLREDUCESKL2_mesh_mxfp8_stage_b32_s1;
    else if constexpr ( BLOCK == 32u && SCALE_BYTES == 2u ) return ALLREDUCESKL2_mesh_mxfp8_stage_b32_s2;
    else return ALLREDUCESKL2_mesh_mxfp8_stage_b16_s2;
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static inline uint32_t SparkTpMxfp8CombineId(uint32_t phase1_quant)
{
    if constexpr ( BLOCK == 32u && SCALE_BYTES == 1u )
        return phase1_quant != 0u ? ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s1_q1 : ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s1_q0;
    else if constexpr ( BLOCK == 32u && SCALE_BYTES == 2u )
        return phase1_quant != 0u ? ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s2_q1 : ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s2_q0;
    else
        return phase1_quant != 0u ? ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b16_s2_q1 : ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b16_s2_q0;
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static inline uint32_t SparkTpMxfp8ExpandId(void)
{
    if constexpr ( BLOCK == 32u && SCALE_BYTES == 1u ) return ALLREDUCESKL2_mesh_mxfp8_gather_expand_b32_s1;
    else if constexpr ( BLOCK == 32u && SCALE_BYTES == 2u ) return ALLREDUCESKL2_mesh_mxfp8_gather_expand_b32_s2;
    else return ALLREDUCESKL2_mesh_mxfp8_gather_expand_b16_s2;
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static inline uint32_t SparkTpMxfp8ReduceOutId(void)
{
    if constexpr ( BLOCK == 32u && SCALE_BYTES == 1u ) return ALLREDUCESKL2_mesh_mxfp8_reduce_out_b32_s1;
    else if constexpr ( BLOCK == 32u && SCALE_BYTES == 2u ) return ALLREDUCESKL2_mesh_mxfp8_reduce_out_b32_s2;
    else return ALLREDUCESKL2_mesh_mxfp8_reduce_out_b16_s2;
}

static SparkGpuError SparkTpMeshFastPublish(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,
    volatile uint64_t *entry,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const void *source,uint64_t bytes,uint64_t route,
    SparkWeightdMeshWaitRequest *gate,uint64_t peer_mask,uint64_t timeout_ns,uint32_t copy_self)
{
    (void)peer_mask;
    SparkWeightdMeshHybridCtrl *hybrid_ctrl = 0;
    uint8_t *hybrid_shm = 0;
    uint32_t hybrid_band = 0u;
    void *hcache = SparkTpMeshHybridDevCachePtr();
    SparkTpMeshFastHybridResolve(stream,(const void *)entry,(const void *)gate,slot_bytes,&hybrid_ctrl,&hybrid_shm,&hybrid_band);
    if ( bytes <= SPARK_TP_MESH_FAST_WIDE_PUBLISH_BYTES )
        return SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_publish,dim3(1u,1u,1u),SPARK_TP_MESH_THREADS,stream,
            band,slot_bytes,slots_per_rank,(void *)entry,control,rank,degree,(const void *)source,bytes,route,
            gate,timeout_ns,copy_self,hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
    uint64_t blocks = (bytes + 8191u) / 8192u;
    const uint32_t cap = SparkTpMeshMultiprocessors() < 32u ? SparkTpMeshMultiprocessors() : 32u;
    blocks = blocks < 2u ? 2u : blocks < cap ? blocks : cap;
    return SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_publish_wide,dim3((uint32_t)blocks,1u,1u),SPARK_TP_MESH_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,control,rank,degree,(const void *)source,bytes,route,
        gate,timeout_ns,hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
}

static SparkGpuError SparkTpMeshFastLaunchPeerStage(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,
    volatile uint64_t *entry,SparkWeightdMeshWaitRequest *gate,
    SparkTpMeshRoundControl *control,uint16_t *staging,uint64_t staging_slot_elements,
    const uint16_t *local,volatile uint64_t *mbox,uint32_t degree,uint32_t rank,
    uint64_t total_count,uint64_t src_stride,uint64_t slice,
    uint64_t doorbell_bytes,uint64_t route,uint64_t timeout_ns,uint32_t mode,uint32_t copy_self,uint32_t allow_compact)
{
    SparkWeightdMeshHybridCtrl *hybrid_ctrl = 0;
    uint8_t *hybrid_shm = 0;
    uint32_t hybrid_band = 0u;
    void *hcache = SparkTpMeshHybridDevCachePtr();
    SparkTpMeshFastHybridResolve(stream,(const void *)entry,(const void *)gate,slot_bytes,&hybrid_ctrl,&hybrid_shm,&hybrid_band);
    const uint32_t sm_count = SparkTpMeshMultiprocessors();
    uint64_t stripes = (slice * sizeof(uint16_t) + 16383u) / 16384u;
    const uint32_t max_stripes = sm_count >= degree ? sm_count / degree : 1u;
    if ( stripes < 1u ) stripes = 1u;
    if ( stripes > (uint64_t)max_stripes ) stripes = (uint64_t)max_stripes;
    return SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_peer_stage_wide,dim3((uint32_t)stripes,degree,1u),SPARK_TP_MESH_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,gate,control,staging,staging_slot_elements,
        local,(void *)mbox,degree,rank,total_count,src_stride,slice,doorbell_bytes,route,timeout_ns,
        mode,copy_self,allow_compact,hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
}

static SparkGpuError SparkTpMeshFastLaunchWideStreamGather(SparkGpuStream stream,
    const uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,
    const SparkWeightdMeshWaitRequest *gate,
    SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint16_t *local,uint16_t *output,volatile uint64_t *mbox,uint64_t begin,uint64_t total_count,
    uint64_t slice_elements,uint32_t is_slice_gather,uint32_t skip_self,uint32_t last,uint64_t timeout_ns)
{
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
    const dim3 grid(SparkTpMeshFastGatherStripes(slice_elements,degree),degree,1u);
    return SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_wide_stream_gather,grid,SPARK_TP_MESH_THREADS,stream,
        band,slot_bytes,slots_per_rank,gate,control,rank,degree,timeout_ns,prefetch,resume,
        local,output,(void *)mbox,begin,total_count,slice_elements,is_slice_gather,skip_self,last);
}

static SparkGpuError SparkTpMeshFast2dRsagChunk(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,
    const uint8_t *local,void *output,volatile uint64_t *mbox,uint8_t *staging,
    uint64_t total_elements,uint64_t begin,uint64_t count,uint64_t timeout_ns)
{
    SparkWeightdMeshHybridCtrl *hybrid_ctrl = 0;
    uint8_t *hybrid_shm = 0;
    uint32_t hybrid_band = 0u;
    void *hcache = SparkTpMeshHybridDevCachePtr();
    SparkTpMeshFastHybridResolve(stream,(const void *)entry,(const void *)request,slot_bytes,&hybrid_ctrl,&hybrid_shm,&hybrid_band);
    const uint32_t row = rank >> 2u,col = rank & 3u;
    const uint32_t row_mask = (0xfu << (row << 2u)) & ~(1u << rank);
    const uint32_t col_mask = (0x1111u << col) & ~(1u << rank);
    const uint64_t sub_slice = ((count + 15u) / 16u + 7u) & ~UINT64_C(7);
    const uint64_t col_slice = 4u * sub_slice;
    const uint64_t staging_slot_elements = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    const uint64_t col_bytes = col_slice * sizeof(uint16_t);
    const uint64_t sub_bytes = sub_slice * sizeof(uint16_t);
    if ( staging == 0 || col_slice > staging_slot_elements || col_bytes > slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    const uint64_t col_first = (uint64_t)col * col_slice < count ? (uint64_t)col * col_slice : count;
    const uint64_t col_span = count - col_first < col_slice ? count - col_first : col_slice;
    const uint64_t sub_first = col_first + (uint64_t)row * sub_slice < count ? col_first + (uint64_t)row * sub_slice : count;
    const uint64_t sub_span = count - sub_first < sub_slice ? count - sub_first : sub_slice;
    const uint64_t sub_ag_gb = (sub_span * sizeof(uint16_t) + 7u) & ~UINT64_C(7),sub_ag_db = sub_ag_gb != 0u ? sub_ag_gb : 8u;
    const uint64_t col_ag_gb = (col_span * sizeof(uint16_t) + 7u) & ~UINT64_C(7),col_ag_db = col_ag_gb != 0u ? col_ag_gb : 8u;
    const uint32_t sm_count = SparkTpMeshMultiprocessors();
    SparkWeightdMeshRoute r_row_rs = {0},r_col_rs = {0},r_col_ag = {0},r_row_ag = {0};
    r_row_rs.fields.peer_mask = row_mask; r_row_rs.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; r_row_rs.fields.slice_bytes = col_bytes;
    r_col_rs.fields.peer_mask = col_mask; r_col_rs.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; r_col_rs.fields.slice_bytes = sub_bytes;
    r_col_ag.fields.peer_mask = col_mask; r_col_ag.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    r_row_ag.fields.peer_mask = row_mask; r_row_ag.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    uint32_t stage_stripes = (uint32_t)((col_bytes + 32767u) / 32768u);
    const uint32_t max_stage_stripes = sm_count / 3u;
    if ( stage_stripes < 1u ) stage_stripes = 1u;
    if ( stage_stripes > max_stage_stripes ) stage_stripes = max_stage_stripes > 0u ? max_stage_stripes : 1u;
    SparkGpuError status = SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_2d_stage,dim3(stage_stripes,3u,1u),SPARK_TP_MESH_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,request,control,(uint16_t *)staging,staging_slot_elements,
        (const uint16_t *)local + begin,(void *)mbox,rank,count,col_slice,col_bytes,r_row_rs.word,timeout_ns,
        hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    uint32_t r1_blocks = (uint32_t)((col_span / 16u + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS);
    const uint32_t r_cap = sm_count < 8u ? sm_count : 8u;
    if ( r1_blocks < 1u ) r1_blocks = 1u;
    if ( r1_blocks > r_cap ) r1_blocks = r_cap;
    status = SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_2d_reduce_publish,dim3(r1_blocks,1u,1u),SPARK_TP_MESH_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,request,control,(uint16_t *)staging,staging_slot_elements,
        (const uint16_t *)local + begin + col_first,(uint16_t *)output,(void *)mbox,rank,0u,begin + col_first,
        col_span,sub_slice,col_bytes,sub_bytes,r_col_rs.word,timeout_ns,hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    uint32_t r2_blocks = (uint32_t)((sub_span / 16u + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS);
    if ( r2_blocks < 1u ) r2_blocks = 1u;
    if ( r2_blocks > r_cap ) r2_blocks = r_cap;
    status = SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_2d_reduce_publish,dim3(r2_blocks,1u,1u),SPARK_TP_MESH_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,request,control,(uint16_t *)staging,staging_slot_elements,
        (const uint16_t *)output + begin + sub_first,(uint16_t *)output,(void *)mbox,rank,1u,begin + sub_first,
        sub_span,sub_slice,sub_bytes,sub_ag_db,r_col_ag.word,timeout_ns,hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    const uint32_t g1_stripes = SparkTpMeshFastGatherStripes(sub_slice,4u);
    status = SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_2d_gather,dim3(g1_stripes,4u,1u),SPARK_TP_MESH_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,request,control,(uint16_t *)output,(void *)mbox,
        rank,0u,begin,count,col_first,sub_slice,col_ag_db,r_row_ag.word,timeout_ns,(LmWeightPrefetchGroup *)0,0u,0u,
        hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
    const uint32_t g2_stripes = SparkTpMeshFastGatherStripes(col_slice,4u);
    return SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_2d_gather,dim3(g2_stripes,4u,1u),SPARK_TP_MESH_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,request,control,(uint16_t *)output,(void *)mbox,
        rank,1u,begin,count,UINT64_C(0),col_slice,UINT64_C(0),UINT64_C(0),timeout_ns,prefetch,resume,
        begin + count == total_elements ? 1u : 0u,hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
}

static SparkGpuError SparkTpMeshFastPeerRsagChunk(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint8_t *local,void *output,volatile uint64_t *mbox,uint8_t *staging,uint64_t local_elements,uint64_t begin,uint64_t count,
    uint64_t timeout_ns,uint32_t stage)
{
    SparkWeightdMeshRoute route = {0};
    const uint64_t slice = SparkTpMeshRsagSlice(count,degree);
    const uint64_t staging_slot_elements = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    const uint64_t first = (uint64_t)rank * slice < count ? (uint64_t)rank * slice : count;
    const uint64_t span = count - first < slice ? count - first : slice;
    uint64_t gather_bytes;
    SparkGpuError status = SPARK_GPU_SUCCESS;
    if ( staging == 0 || slice > staging_slot_elements ) return SPARK_GPU_ERROR_INVALID_VALUE;
    const uint16_t *own_local = (const uint16_t *)local + begin + first;
    const uint16_t *out_slice = (const uint16_t *)output + begin + first;
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
    const uint64_t in_bytes = slice * sizeof(uint16_t);
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    route.fields.slice_bytes = in_bytes;
    SparkWeightdMeshHybridCtrl *hybrid_ctrl = 0;
    uint8_t *hybrid_shm = 0;
    uint32_t hybrid_band = 0u;
    void *hcache = SparkTpMeshHybridDevCachePtr();
    SparkTpMeshFastHybridResolve(stream,(const void *)entry,(const void *)request,slot_bytes,&hybrid_ctrl,&hybrid_shm,&hybrid_band);
    if ( stage == SPARK_TP_MESH_STAGE_ALL && count <= SPARK_TP_MESH_FAST_RSAG_FUSED_MAX_ELEMENTS &&
         span != 0u && (span & 7u) == 0u &&
         (((uintptr_t)band | (uintptr_t)out_slice | (uintptr_t)own_local) & 15u) == 0u &&
         (slot_bytes & 15u) == 0u &&
         in_bytes + 8u <= SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES && in_bytes <= slot_bytes - 16u )
    {
        SparkWeightdMeshRoute ag_route = {0};
        ag_route.fields.peer_mask = route.fields.peer_mask;
        ag_route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
        gather_bytes = (span * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
        const uint64_t ag_db = gather_bytes != 0u ? gather_bytes : 8u;
        const SparkTpMeshArEpilogue ep = begin == 0u && count == local_elements ?
            SparkTpMeshArEpilogueTake(stream,count,slice) : SparkTpMeshArEpilogue{0u,0u,0,0,0};
        const uint32_t last_flag = begin + count == local_elements ? 1u : 0u;
        const uint32_t flags = (degree & 0xffu) | ((rank & 0xffu) << 8u) | ((hybrid_band & 0xffu) << 16u) |
            ((resume & 1u) << 24u) | ((last_flag & 1u) << 25u) | ((ep.kind & 3u) << 26u);
        return SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_rsag_fused,dim3(1u,1u,1u),SPARK_TP_MESH_FAST_FUSED_THREADS,stream,
            band,slot_bytes,slots_per_rank,(void *)entry,request,control,(uint16_t *)staging,staging_slot_elements,
            (const uint16_t *)local,(uint16_t *)output,flags,begin,count,slice,first,span,
            in_bytes,route.word,ag_db,ag_route.word,timeout_ns,prefetch,hybrid_ctrl,hybrid_shm,hcache,
            ep.width,ep.dst,ep.hc_post,ep.hc_comb);
    }
    const uint32_t wide256 = degree <= 4u && (span & 15u) == 0u &&
        (((uintptr_t)band | (uintptr_t)out_slice) & 31u) == 0u && (slot_bytes & 31u) == 0u &&
        (stage != SPARK_TP_MESH_STAGE_ALL || (((uintptr_t)own_local & 31u) == 0u)) ? 1u : 0u;
    const uint32_t prefetch_budget = stage != SPARK_TP_MESH_STAGE_ALL ? 1u : (prefetch != 0 ? 1u : 0u);
    const uint32_t stream_reduce_ok = span != 0u && span <= SPARK_TP_MESH_FAST_RSAG_STREAM_SPAN_MAX &&
        (span & 7u) == 0u &&
        (((uintptr_t)band | (uintptr_t)out_slice) & 15u) == 0u && (slot_bytes & 15u) == 0u &&
        (stage != SPARK_TP_MESH_STAGE_ALL || (((uintptr_t)own_local & 15u) == 0u)) &&
        SparkTpMeshFastCanStreamReduce(span,degree,wide256,prefetch_budget) != 0u ? 1u : 0u;
    if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
    {
        const uint32_t copy_self = stage == SPARK_TP_MESH_STAGE_ALL && stream_reduce_ok != 0u ? 0u : 1u;
        status = SparkTpMeshFastLaunchPeerStage(stream,band,slot_bytes,slots_per_rank,entry,request,control,
            (uint16_t *)staging,staging_slot_elements,(const uint16_t *)local + begin,mbox,degree,rank,
            count,UINT64_C(0),slice,in_bytes,route.word,timeout_ns,1u,copy_self,stream_reduce_ok);
        if ( status != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return status;
    }
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    route.fields.slice_bytes = 0u;
    gather_bytes = (span * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
    const uint64_t doorbell_bytes = gather_bytes != 0u ? gather_bytes : 8u;
    if ( stream_reduce_ok != 0u )
    {
        const uint16_t *local_arg = stage == SPARK_TP_MESH_STAGE_ALL ? own_local : 0;
        const uint32_t vecs = (uint32_t)(span / (wide256 != 0u ? 16u : 8u));
        const uint32_t compute_blocks = (vecs + SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS - 1u) /
            SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS;
        const uint32_t grid = compute_blocks + (prefetch != 0 ? 1u : 0u);
        const uint32_t kid = degree <= 4u ?
            (wide256 != 0u ? ALLREDUCESKL2_mesh_fast_rsag_stream_d4_w1 : ALLREDUCESKL2_mesh_fast_rsag_stream_d4_w0) :
            ALLREDUCESKL2_mesh_fast_rsag_stream_d16_w0;
        status = SparkTpAllReduceSkl2Launch(kid,dim3(grid,1u,1u),SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS,stream,
            band,slot_bytes,slots_per_rank,(void *)entry,request,control,rank,degree,timeout_ns,prefetch,resume,
            local_arg,(uint16_t *)output,begin + first,(void *)mbox,vecs,compute_blocks,in_bytes,doorbell_bytes,route.word,
            hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
    }
    else
    {
        status = SparkTpMeshHardwareArrival(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns);
        if ( status == SPARK_GPU_SUCCESS )
            status = SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_rsag_wide_reduce_publish,
                dim3(SparkTpMeshDirectBlocks(span != 0u ? span : 1u,1u),1u,1u),SPARK_TP_MESH_DIRECT_THREADS,stream,
                band,slot_bytes,slots_per_rank,(void *)entry,request,control,
                rank,degree,timeout_ns,(uint16_t *)output,begin,first,span,doorbell_bytes,route.word,
                hybrid_ctrl,hybrid_shm,hcache,hybrid_band);
    }
    if ( status != SPARK_GPU_SUCCESS ) return status;
    return SparkTpMeshFastLaunchWideStreamGather(stream,band,slot_bytes,slots_per_rank,request,control,rank,degree,
        0,(uint16_t *)output,mbox,begin,count,slice,1u,1u,begin + count == local_elements ? 1u : 0u,timeout_ns);
}

static SparkGpuError SparkTpMeshFastLaunchStreamReduce(SparkGpuStream stream,
    const uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,
    const SparkWeightdMeshWaitRequest *gate,
    SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint16_t *local,uint16_t *output,volatile uint64_t *mbox,uint64_t elements,uint64_t compact_bytes,uint64_t timeout_ns)
{
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
    const uint32_t wide256 = degree <= 4u && (elements & 15u) == 0u &&
        (((uintptr_t)band | (uintptr_t)output) & 31u) == 0u && (slot_bytes & 31u) == 0u &&
        (local == 0 || (((uintptr_t)local & 31u) == 0u)) ? 1u : 0u;
    const uint32_t vecs = (uint32_t)(elements / (wide256 != 0u ? 16u : 8u));
    const uint32_t compute_blocks = (vecs + SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS - 1u) /
        SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS;
    const uint32_t grid = compute_blocks + (prefetch != 0 ? 1u : 0u);
    const uint32_t kid = degree <= 4u ?
        (wide256 != 0u ? ALLREDUCESKL2_mesh_fast_stream_ar_d4_w1 : ALLREDUCESKL2_mesh_fast_stream_ar_d4_w0) :
        ALLREDUCESKL2_mesh_fast_stream_ar_d16_w0;
    return SparkTpAllReduceSkl2Launch(kid,dim3(grid,1u,1u),SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)0,gate,control,rank,degree,timeout_ns,prefetch,resume,
        local,output,UINT64_C(0),(void *)mbox,vecs,compute_blocks,compact_bytes,UINT64_C(0),UINT64_C(0),
        (void *)0,(void *)0,(void *)0,0u);
}

static SparkGpuError SparkTpMeshFastLaunchGatherFused(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *gate,SparkTpMeshRoundControl *control,uint16_t *staging,uint64_t staging_slot_elements,
    uint32_t rank,uint32_t degree,const uint16_t *local,uint16_t *output,uint64_t local_elements,
    uint64_t route,uint64_t timeout_ns,uint32_t fused_op)
{
    uint32_t resume = 0u,hb = 0u;
    SparkWeightdMeshHybridCtrl *hc = 0; uint8_t *hs = 0;
    void *hcache = SparkTpMeshHybridDevCachePtr();
    SparkTpMeshFastHybridResolve(stream,(const void *)entry,(const void *)gate,slot_bytes,&hc,&hs,&hb);
    const SparkTpMeshArEpilogue ep = fused_op == 0u && degree != 0u && (((uintptr_t)local | (uintptr_t)band | slot_bytes) & 15u) == 0u ?
        SparkTpMeshArEpilogueTake(stream,local_elements * degree,local_elements,degree) : SparkTpMeshArEpilogue{0u,0u,0,0,0};
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
    const uint32_t flags = (degree & 0xffu) | ((rank & 0xffu) << 8u) | ((hb & 0xffu) << 16u) |
        ((resume & 1u) << 24u) | ((fused_op & 7u) << 26u) | ((ep.kind & 7u) << 29u);
    return SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_gather_fused,dim3(1u,1u,1u),SPARK_TP_MESH_FAST_FUSED_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,gate,control,staging,staging_slot_elements,flags,
        local,output,local_elements,route,timeout_ns,prefetch,hc,hs,hcache,
        ep.width,ep.dst,ep.hc_post,ep.hc_comb);
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static SparkGpuError SparkTpMeshFastMxfp8PipelineRound(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint8_t *local,void *output,uint8_t *staging,uint64_t elements,uint32_t publish,uint32_t combine,uint64_t timeout_ns)
{
    const uint64_t width = SparkTpMeshWireHalfWidth<BLOCK,SCALE_BYTES>();
    const uint64_t chunks = (elements + width - 1u) / width;
    SparkWeightdMeshRoute route = {0};
    if ( slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || chunks < 3u ||
         (publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER && staging == 0) )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    if ( publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER )
        route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    const uint32_t stage_id = SparkTpMxfp8StageId<BLOCK,SCALE_BYTES>();
    const uint32_t reduce_id = SparkTpMxfp8ReduceOutId<BLOCK,SCALE_BYTES>();
    uint64_t last_doorbell = 0u,last_route = 0u;
    for ( uint64_t launch = 0u; launch < chunks + SPARK_WEIGHTD_MESH_PIPELINE_DEPTH; ++launch )
    {
        const uint64_t taken = SparkTpMeshPipelineTaken(launch,SPARK_WEIGHTD_MESH_PIPELINE_DEPTH);
        const uint32_t has_publish = launch < chunks ? 1u : 0u;
        const uint32_t has_combine = taken != SPARK_TP_MESH_PIPELINE_NONE ? 1u : 0u;
        if ( has_publish != 0u )
        {
            const uint64_t begin = launch * width;
            const uint64_t count = elements - begin < width ? elements - begin : width;
            const uint64_t wire_b = SparkTpMeshWireBytes<BLOCK,SCALE_BYTES>(count);
            const dim3 stage_grid = publish == SPARK_TP_MESH_PIECE_PUBLISH_GATHER ?
                dim3(SparkTpMeshDirectBlocks(count,1u),1u,1u) :
                dim3(SparkTpMeshPieceBlocks(count,degree),degree,1u);
            const uint32_t ship_mode = SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD |
                (launch != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u);
            route.fields.slice_bytes = publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER ? wire_b : 0u;
            last_doorbell = wire_b;
            last_route = route.word;
            LM_LAUNCH((SparkTpMeshHardwarePublishGateKernel),1u,1u,0u,stream,request,control,ship_mode,timeout_ns);
            if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) return SparkGpuPeekAtLastError();
            SparkGpuError status = SparkTpAllReduceSkl2Launch(stage_id,stage_grid,SPARK_TP_MESH_DIRECT_THREADS,stream,
                band,slot_bytes,slots_per_rank,(void *)entry,control,(void *)staging,
                (uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,(const uint16_t *)local + begin,rank,
                elements,count,elements,count,wire_b,route.word,
                publish == SPARK_TP_MESH_PIECE_PUBLISH_GATHER ? 3u : 4u,has_combine == 0u ? 1u : 0u);
            if ( status != SPARK_GPU_SUCCESS ) return status;
        }
        if ( has_combine != 0u )
        {
            const uint32_t arrive_lag = (uint32_t)((has_publish != 0u ? launch : chunks) - 1u - taken);
            const uint64_t c_begin = taken * width;
            const uint64_t c_count = elements - c_begin < width ? elements - c_begin : width;
            const uint32_t c_lag = (uint32_t)((has_publish != 0u ? launch : chunks - 1u) - taken);
            const uint32_t c_last = taken + 1u == chunks ? 1u : 0u;
            const dim3 combine_grid = combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER ?
                dim3(SparkTpMeshPieceBlocks(c_count,degree),degree,1u) :
                dim3(SparkTpMeshDirectBlocks(c_count,1u),1u,1u);
            LM_LAUNCH((SparkTpMeshHardwarePieceArriveRingKernel),1u,32u,0u,stream,band,slot_bytes,slots_per_rank,
                entry,control,rank,degree,timeout_ns,arrive_lag,has_publish,last_doorbell,last_route);
            if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) return SparkGpuPeekAtLastError();
            SparkGpuError status = SparkTpAllReduceSkl2Launch(reduce_id,combine_grid,SPARK_TP_MESH_DIRECT_THREADS,stream,
                band,slot_bytes,slots_per_rank,control,degree,(uint16_t *)output,elements,c_begin,c_count,
                c_lag,combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER ? 2u : 1u,c_last);
            if ( status != SPARK_GPU_SUCCESS ) return status;
        }
    }
    route.fields.slice_bytes = 0u;
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    LM_LAUNCH((SparkTpMeshHardwarePublishKernel),1,SPARK_TP_MESH_THREADS,0u,stream,band,slot_bytes,slots_per_rank,entry,control,rank,local,
        SPARK_TP_MESH_PIPELINE_MARKER_BYTES,0u,SPARK_TP_MESH_PIPELINE_MARKER_BYTES,route.word,1u,1u,request,
        SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | SPARK_TP_MESH_PUBLISH_HALF,route.fields.peer_mask,timeout_ns);
    if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) return SparkGpuPeekAtLastError();
    return SparkTpMeshHardwareArrivalView(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,SPARK_TP_MESH_VIEW_HALF);
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static SparkGpuError SparkTpMeshFastPeerRsagMxfp8Chunk(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint8_t *local,void *output,uint8_t *staging,uint64_t local_elements,uint64_t begin,uint64_t count,
    uint64_t timeout_ns,uint32_t phase1_quant)
{
    SparkWeightdMeshRoute route = {0};
    const uint64_t slice = ((count + degree - 1u) / degree + 31u) & ~UINT64_C(31);
    const uint64_t first = (uint64_t)rank * slice < count ? (uint64_t)rank * slice : count;
    const uint64_t span = count - first < slice ? count - first : slice;
    const uint64_t phase1_bytes = phase1_quant != 0u ? SparkTpMeshWireBytes<BLOCK,SCALE_BYTES>(slice) : (slice * sizeof(uint16_t));
    SparkGpuError status = SPARK_GPU_SUCCESS;
    if ( staging == 0 || phase1_bytes > SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES ||
         phase1_bytes > slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    route.fields.slice_bytes = phase1_bytes;
    LM_LAUNCH((SparkTpMeshHardwarePublishGateKernel),1u,1u,0u,stream,request,control,
        SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD,timeout_ns);
    status = SparkGpuPeekAtLastError();
    if ( status != SPARK_GPU_SUCCESS ) return status;
    if ( phase1_quant != 0u )
        status = SparkTpAllReduceSkl2Launch(SparkTpMxfp8StageId<BLOCK,SCALE_BYTES>(),
            dim3(SparkTpMeshPieceBlocks(slice,degree),degree,1u),SPARK_TP_MESH_DIRECT_THREADS,stream,
            band,slot_bytes,slots_per_rank,(void *)entry,control,(void *)staging,
            (uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,(const uint16_t *)local + begin,rank,
            count,slice,UINT64_C(0),slice,phase1_bytes,route.word,0u,0u);
    else
        status = LM_LAUNCH_DEPENDENT((SparkTpMeshRsagStageKernel),
            dim3(SparkTpMeshCopyBlocks(slice,degree),degree),SPARK_TP_MESH_THREADS,0u,stream,
            band,slot_bytes,slots_per_rank,entry,control,(uint16_t *)staging,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t),
            (const uint16_t *)local + begin,rank,count,slice,phase1_bytes,route.word);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    status = SparkTpMeshHardwareArrival(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    route.fields.slice_bytes = 0u;
    const uint64_t next_bytes = span != 0u ? SparkTpMeshWireBytes<BLOCK,SCALE_BYTES>(span) : 8u;
    const uint32_t blocks = SparkTpMeshDirectBlocks(span != 0u ? span : 1u,1u);
    status = SparkTpAllReduceSkl2Launch(SparkTpMxfp8CombineId<BLOCK,SCALE_BYTES>(phase1_quant),
        dim3(blocks,1u,1u),SPARK_TP_MESH_DIRECT_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,request,control,
        rank,degree,timeout_ns,(uint16_t *)output,begin + first,slice,span,next_bytes,route.word);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
    const dim3 grid(SparkTpMeshFastGatherStripes(slice,degree),degree,1u);
    return SparkTpAllReduceSkl2Launch(SparkTpMxfp8ExpandId<BLOCK,SCALE_BYTES>(),grid,SPARK_TP_MESH_DIRECT_THREADS,stream,
        band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,prefetch,resume,
        (uint16_t *)output,begin,count,slice,1u,1u,begin + count == local_elements ? 1u : 0u);
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static SparkGpuError SparkTpMeshFastGatherMxfp8Round(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint8_t *local,void *output,uint64_t elements,uint64_t timeout_ns)
{
    const uint64_t local_elements = elements / degree;
    const uint64_t single_cap = 2u * SparkTpMeshWireHalfWidth<BLOCK,SCALE_BYTES>();
    if ( local_elements > single_cap )
        return SparkTpMeshFastMxfp8PipelineRound<BLOCK,SCALE_BYTES>(stream,band,slot_bytes,slots_per_rank,entry,request,control,
            rank,degree,local,output,0,local_elements,SPARK_TP_MESH_PIECE_PUBLISH_GATHER,SPARK_TP_MESH_PIECE_COMBINE_GATHER,timeout_ns);
    const uint64_t wire_b = SparkTpMeshWireBytes<BLOCK,SCALE_BYTES>(local_elements);
    SparkWeightdMeshRoute route = {0};
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    LM_LAUNCH((SparkTpMeshHardwarePublishGateKernel),1u,1u,0u,stream,request,control,
        SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD,timeout_ns);
    SparkGpuError status = SparkGpuPeekAtLastError();
    if ( status != SPARK_GPU_SUCCESS ) return status;
    status = SparkTpAllReduceSkl2Launch(SparkTpMxfp8StageId<BLOCK,SCALE_BYTES>(),
        dim3(SparkTpMeshDirectBlocks(local_elements,1u),1u,1u),SPARK_TP_MESH_DIRECT_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,control,(void *)0,UINT64_C(0),
        (const uint16_t *)local,rank,local_elements,local_elements,UINT64_C(0),local_elements,wire_b,route.word,2u,0u);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
    const dim3 grid(SparkTpMeshFastGatherStripes(local_elements,degree),degree,1u);
    return SparkTpAllReduceSkl2Launch(SparkTpMxfp8ExpandId<BLOCK,SCALE_BYTES>(),grid,SPARK_TP_MESH_DIRECT_THREADS,stream,
        band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,prefetch,resume,
        (uint16_t *)output,UINT64_C(0),elements,local_elements,0u,0u,1u);
}

template<uint32_t BLOCK,uint32_t SCALE_BYTES>
static SparkGpuError SparkTpMeshFastScatterMxfp8Round(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint8_t *local,void *output,uint8_t *staging,uint64_t elements,uint64_t timeout_ns)
{
    const uint64_t segment = elements / degree;
    const uint64_t single_cap = 2u * SparkTpMeshWireHalfWidth<BLOCK,SCALE_BYTES>();
    if ( segment > single_cap )
        return SparkTpMeshFastMxfp8PipelineRound<BLOCK,SCALE_BYTES>(stream,band,slot_bytes,slots_per_rank,entry,request,control,
            rank,degree,local,output,staging,segment,SPARK_TP_MESH_PIECE_PUBLISH_SCATTER,SPARK_TP_MESH_PIECE_COMBINE_SUM,timeout_ns);
    const uint64_t wire_b = SparkTpMeshWireBytes<BLOCK,SCALE_BYTES>(segment);
    SparkWeightdMeshRoute route = {0};
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    route.fields.slice_bytes = wire_b;
    LM_LAUNCH((SparkTpMeshHardwarePublishGateKernel),1u,1u,0u,stream,request,control,
        SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD,timeout_ns);
    SparkGpuError status = SparkGpuPeekAtLastError();
    if ( status != SPARK_GPU_SUCCESS ) return status;
    status = SparkTpAllReduceSkl2Launch(SparkTpMxfp8StageId<BLOCK,SCALE_BYTES>(),
        dim3(SparkTpMeshPieceBlocks(segment,degree),degree,1u),SPARK_TP_MESH_DIRECT_THREADS,stream,
        band,slot_bytes,slots_per_rank,(void *)entry,control,(void *)staging,
        (uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,(const uint16_t *)local,rank,
        elements,segment,segment,segment,wire_b,route.word,1u,0u);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    status = SparkTpMeshHardwareArrival(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    return SparkTpAllReduceSkl2Launch(SparkTpMxfp8ReduceOutId<BLOCK,SCALE_BYTES>(),
        dim3(SparkTpMeshDirectBlocks(segment,1u),1u,1u),SPARK_TP_MESH_DIRECT_THREADS,stream,
        band,slot_bytes,slots_per_rank,control,degree,(uint16_t *)output,UINT64_C(0),UINT64_C(0),segment,0u,0u,1u);
}

static SparkGpuError SparkTpMeshFastDispatchMxfp8Rsag(SparkGpuStream stream,
    uint32_t codec,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint8_t *local,void *output,uint8_t *staging,uint64_t elements,uint64_t timeout_ns)
{
    const uint32_t p1q = codec <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16 ? 1u : 0u;
    const uint32_t kind = p1q != 0u ? codec : (codec - 3u);
    const uint64_t cap = SparkTpMeshDirectPeerCapacity(degree,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
    SparkGpuError status = SPARK_GPU_SUCCESS;
    for ( uint64_t begin = 0u; begin < elements && status == SPARK_GPU_SUCCESS; )
    {
        const uint64_t count = elements - begin < cap ? elements - begin : cap;
        if ( kind == SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32 )
            status = SparkTpMeshFastPeerRsagMxfp8Chunk<32u,1u>(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,elements,begin,count,timeout_ns,p1q);
        else if ( kind == SPARK_TP_MESH_WIRE_CODEC_FP8_B32 )
            status = SparkTpMeshFastPeerRsagMxfp8Chunk<32u,2u>(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,elements,begin,count,timeout_ns,p1q);
        else
            status = SparkTpMeshFastPeerRsagMxfp8Chunk<16u,2u>(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,elements,begin,count,timeout_ns,p1q);
        begin += count;
    }
    return status;
}

static SparkGpuError SparkTpMeshFastDispatchMxfp8Gather(SparkGpuStream stream,
    uint32_t codec,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint8_t *local,void *output,uint64_t elements,uint64_t timeout_ns)
{
    const uint32_t kind = codec <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16 ? codec : (codec - 3u);
    if ( kind == SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32 )
        return SparkTpMeshFastGatherMxfp8Round<32u,1u>(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,elements,timeout_ns);
    if ( kind == SPARK_TP_MESH_WIRE_CODEC_FP8_B32 )
        return SparkTpMeshFastGatherMxfp8Round<32u,2u>(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,elements,timeout_ns);
    return SparkTpMeshFastGatherMxfp8Round<16u,2u>(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,elements,timeout_ns);
}

static SparkGpuError SparkTpMeshFastDispatchMxfp8Scatter(SparkGpuStream stream,
    uint32_t codec,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,
    const uint8_t *local,void *output,uint8_t *staging,uint64_t elements,uint64_t timeout_ns)
{
    if ( codec == SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32 )
        return SparkTpMeshFastScatterMxfp8Round<32u,1u>(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,elements,timeout_ns);
    if ( codec == SPARK_TP_MESH_WIRE_CODEC_FP8_B32 )
        return SparkTpMeshFastScatterMxfp8Round<32u,2u>(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,elements,timeout_ns);
    return SparkTpMeshFastScatterMxfp8Round<16u,2u>(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,elements,timeout_ns);
}

extern "C" SparkGpuError SparkTpMeshHardwarePrepareFast(void *host,void **device_out)
{
    if ( SparkTpMeshHybridDevCachePtr() == 0 )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    SparkGpuError prep = SparkTpMeshHardwarePrepare(host,device_out);
    if ( prep == SPARK_GPU_SUCCESS && device_out != 0 )
        SparkTpMeshFastHybridRecordRegion(host,*device_out);
    return prep;
}

extern "C" SparkGpuError SparkTpLaunchMeshHardwareFast(SparkGpuStream stream,
    void *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile void *entry,
    void *gate,void *round_control,uint32_t rank,uint32_t degree,
    const void *local,void *output,void *scratch,uint64_t elements,
    uint32_t operation,uint32_t rounds,uint32_t logical_rows,uint32_t slice_routes,void *staging,uint64_t timeout_ns,uint32_t stage)
{
    if ( band == 0 || entry == 0 || gate == 0 || round_control == 0 || local == 0 ||
         output == 0 || scratch == 0 || elements == 0u || rounds == 0u || logical_rows == 0u ||
         degree < 2u || degree > 16u || rank >= degree || operation > SPARK_TP_MESH_OPERATION_REDUCE_SCATTER ||
         slot_bytes <= 16u || slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || timeout_ns == 0u ||
         (operation == 0u && (elements % degree != 0u || local == output)) ||
         (operation == SPARK_TP_MESH_OPERATION_ALL_TO_ALL && (local == output || slice_routes == 0u)) ||
         (operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER && (local == output || (slice_routes & SPARK_TP_MESH_ROUTES_PEER) == 0u ||
            elements % (4u * degree) != 0u || stage != SPARK_TP_MESH_STAGE_ALL)) ||
         ((slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging == 0) )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if ( stage > SPARK_TP_MESH_STAGE_COMPLETE )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if ( stage == SPARK_TP_MESH_STAGE_COMPLETE &&
         SparkTpMeshDirectStaged(slot_bytes,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,degree,elements,operation,rounds,logical_rows,slice_routes) == 0u )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if ( rounds != 1u || logical_rows != 1u )
        return SparkTpLaunchMeshHardware(stream,band,slot_bytes,slots_per_rank,entry,gate,round_control,
            rank,degree,local,output,scratch,elements,operation,rounds,logical_rows,slice_routes,staging,timeout_ns,stage);
    SparkTpMeshRoundControl *control = (SparkTpMeshRoundControl *)round_control;
    SparkWeightdMeshWaitRequest *request = (SparkWeightdMeshWaitRequest *)gate;
    volatile uint64_t *mbox = (volatile uint64_t *)scratch;
    const uint32_t sm_ok = SparkTpMeshMultiprocessors() >= degree ? 1u : 0u;
    const uint32_t wire_codec = stage == SPARK_TP_MESH_STAGE_ALL && SparkTpMeshFastWireCodecAllowed() != 0u ? SparkTpMeshFastWireCodec() : SPARK_TP_MESH_WIRE_CODEC_BF16;
    const uint32_t wire_aligned = wire_codec != SPARK_TP_MESH_WIRE_CODEC_BF16 && elements >= SPARK_TP_MESH_WIRE_MIN_ELEMENTS &&
        (((uintptr_t)local | (uintptr_t)output) & 31u) == 0u && (((uintptr_t)band & 15u) == 0u) && (slot_bytes & 15u) == 0u ? 1u : 0u;
    if ( stage == SPARK_TP_MESH_STAGE_ALL && operation == SPARK_TP_MESH_OPERATION_ALL_GATHER &&
         (slice_routes & SPARK_TP_MESH_ROUTES_PAIR) != 0u && (slice_routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) == 0u )
    {
        const uint64_t local_elements = elements / degree;
        if ( local_elements <= SparkTpMeshDirectCapacity(slot_bytes,0u) )
        {
            const uint32_t pair_only = (slice_routes & SPARK_TP_MESH_ROUTES_PAIR_ONLY) != 0u && (degree & 1u) == 0u ? 1u : 0u;
            SparkWeightdMeshRoute route = {0};
            uint32_t resume = 0u;
            LmWeightPrefetchGroup *prefetch;
            SparkGpuError status;
            route.fields.peer_mask = pair_only != 0u ? (1u << (rank ^ 1u)) : (((1u << degree) - 1u) & ~(1u << rank));
            route.fields.pair = pair_only != 0u ? 0u : 1u;
            if ( pair_only != 0u && local_elements * sizeof(uint16_t) <= 65536u )
                return SparkTpMeshFastLaunchGatherFused(stream,(uint8_t *)band,slot_bytes,slots_per_rank,
                    (volatile uint64_t *)entry,request,control,0,UINT64_C(0),rank,degree,(const uint16_t *)local,(uint16_t *)output,
                    local_elements,route.word,timeout_ns,1u);
            prefetch = LmWeightPrefetchSlot(stream,&resume);
            status = SparkTpMeshFastPublish(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,control,rank,degree,
                local,local_elements * sizeof(uint16_t),route.word,request,route.fields.peer_mask,timeout_ns,0u);
            if ( status != SPARK_GPU_SUCCESS ) return status;
            return SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_mesh_fast_pair_gather,dim3(1u,1u,1u),SPARK_TP_MESH_THREADS,stream,
                (const uint8_t *)band,slot_bytes,slots_per_rank,request,control,rank,degree,timeout_ns,prefetch,resume,
                (const uint16_t *)local,(uint16_t *)output,local_elements,pair_only);
        }
    }
    if ( stage == SPARK_TP_MESH_STAGE_ALL && operation == 2u &&
         elements <= SPARK_TP_MESH_FAST_MAX_U64_FUSED_MAX_ELEMENTS &&
         elements * sizeof(uint64_t) <= slot_bytes - 16u )
    {
        SparkWeightdMeshRoute route = {0};
        route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
        return SparkTpMeshFastLaunchGatherFused(stream,(uint8_t *)band,slot_bytes,slots_per_rank,
            (volatile uint64_t *)entry,request,control,0,UINT64_C(0),rank,degree,(const uint16_t *)local,(uint16_t *)output,
            elements,route.word,timeout_ns,3u);
    }
    if ( stage == SPARK_TP_MESH_STAGE_ALL && operation == SPARK_TP_MESH_OPERATION_ALL_TO_ALL &&
         (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging != 0 && sm_ok != 0u )
    {
        const uint64_t slice = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
        if ( elements <= slice &&
             slice * sizeof(uint16_t) <= slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES &&
             SparkTpMeshAllToAllPipelined(elements,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u )
        {
            SparkWeightdMeshRoute route = {0};
            SparkGpuError status;
            const uint64_t slice_bytes = (elements * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
            route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
            route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
            route.fields.slice_bytes = slice_bytes;
            if ( elements <= SPARK_TP_MESH_FAST_A2A_FUSED_MAX_ELEMENTS )
                return SparkTpMeshFastLaunchGatherFused(stream,(uint8_t *)band,slot_bytes,slots_per_rank,
                    (volatile uint64_t *)entry,request,control,(uint16_t *)staging,slice,rank,degree,
                    (const uint16_t *)local,(uint16_t *)output,elements,route.word,timeout_ns,2u);
            status = SparkTpMeshFastLaunchPeerStage(stream,(uint8_t *)band,slot_bytes,slots_per_rank,
                (volatile uint64_t *)entry,request,control,(uint16_t *)staging,slice,
                (const uint16_t *)local,mbox,degree,rank,elements * degree,elements,elements,
                slice_bytes,route.word,timeout_ns,0u,0u,1u);
            if ( status != SPARK_GPU_SUCCESS ) return status;
            return SparkTpMeshFastLaunchWideStreamGather(stream,(const uint8_t *)band,slot_bytes,slots_per_rank,request,control,
                rank,degree,(const uint16_t *)local + (uint64_t)rank * elements,(uint16_t *)output,mbox,
                UINT64_C(0),elements * degree,elements,0u,0u,1u,timeout_ns);
        }
    }
    if ( operation == 1u && degree == 16u && stage == SPARK_TP_MESH_STAGE_ALL &&
         (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging != 0 && sm_ok != 0u &&
         elements >= 1024u && elements < SPARK_TP_MESH_RSAG_MIN_ELEMENTS_WIDE && (elements & 127u) == 0u &&
         SparkTpMeshDirectPhasesPerChunk(elements,degree,1u,slice_routes) == 1u )
    {
        SparkWeightdMeshHybridCtrl *hyb_ctrl = 0;
        uint8_t *hyb_shm = 0;
        uint32_t hyb_band = 0u;
        SparkTpMeshFastHybridResolve(stream,(const void *)entry,gate,slot_bytes,&hyb_ctrl,&hyb_shm,&hyb_band);
        if ( hyb_ctrl != 0 && hyb_shm != 0 )
            return SparkTpMeshFastPeerRsagChunk(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,
                request,control,rank,degree,(const uint8_t *)local,output,mbox,(uint8_t *)staging,elements,UINT64_C(0),elements,timeout_ns,stage);
    }
    if ( operation == 1u &&
         SparkTpMeshDirectPhasesPerChunk(elements,degree,1u,slice_routes) == 1u &&
         elements <= SPARK_TP_MESH_FAST_STREAM_REDUCE_MAX_ELEMENTS &&
         (elements & 7u) == 0u &&
         elements <= SparkTpMeshDirectCapacity(slot_bytes,1u) &&
         (((uintptr_t)band | (uintptr_t)output | (uintptr_t)local) & 15u) == 0u &&
         (slot_bytes & 15u) == 0u )
    {
        uint32_t resume_probe = 0u;
        const uint32_t has_prefetch = stage != SPARK_TP_MESH_STAGE_ALL ? 1u : (LmWeightPrefetchSlot(stream,&resume_probe) != 0 ? 1u : 0u);
        const uint32_t wide256 = degree <= 4u && (elements & 15u) == 0u &&
            (((uintptr_t)band | (uintptr_t)output) & 31u) == 0u && (slot_bytes & 31u) == 0u &&
            (stage != SPARK_TP_MESH_STAGE_ALL || (((uintptr_t)local & 31u) == 0u)) ? 1u : 0u;
        if ( SparkTpMeshFastCanStreamReduce(elements,degree,wide256,has_prefetch) != 0u )
        {
            if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
            {
                SparkWeightdMeshRoute route = {0};
                SparkGpuError status;
                route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
                status = SparkTpMeshFastPublish(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,control,rank,degree,
                    local,elements * sizeof(uint16_t),route.word,request,route.fields.peer_mask,timeout_ns,
                    stage == SPARK_TP_MESH_STAGE_ALL ? 0u : 1u);
                if ( status != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return status;
            }
            return SparkTpMeshFastLaunchStreamReduce(stream,(const uint8_t *)band,slot_bytes,slots_per_rank,request,control,
                rank,degree,stage == SPARK_TP_MESH_STAGE_ALL ? (const uint16_t *)local : 0,(uint16_t *)output,mbox,elements,elements * sizeof(uint16_t),timeout_ns);
        }
    }
    if ( operation == 1u &&
         SparkTpMeshDirectPhasesPerChunk(elements,degree,1u,slice_routes) == 2u &&
         (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging != 0 )
    {
        if ( wire_aligned != 0u && (elements & 31u) == 0u && (((uintptr_t)staging & 15u) == 0u) )
            return SparkTpMeshFastDispatchMxfp8Rsag(stream,wire_codec,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,
                request,control,rank,degree,(const uint8_t *)local,output,(uint8_t *)staging,elements,timeout_ns);
        if ( sm_ok != 0u )
        {
            if ( SparkTpMeshFastTwoDAllowed() != 0u && degree == 16u && stage == SPARK_TP_MESH_STAGE_ALL &&
                 elements >= SPARK_TP_MESH_FAST_2D_MIN_ELEMENTS &&
                 (((uintptr_t)local | (uintptr_t)output | (uintptr_t)band | (uintptr_t)staging) & 15u) == 0u &&
                 (slot_bytes & 15u) == 0u )
            {
                const uint64_t cap2d = SPARK_TP_MESH_FAST_2D_CAP_ELEMENTS;
                SparkGpuError status = SPARK_GPU_SUCCESS;
                for ( uint64_t begin = 0u; begin < elements && status == SPARK_GPU_SUCCESS; )
                {
                    const uint64_t count = elements - begin < cap2d ? elements - begin : cap2d;
                    status = SparkTpMeshFast2dRsagChunk(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,
                        request,control,rank,(const uint8_t *)local,output,mbox,(uint8_t *)staging,elements,begin,count,timeout_ns);
                    begin += count;
                }
                return status;
            }
            const uint64_t capacity = SparkTpMeshDirectPeerCapacity(degree,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
            if ( stage != SPARK_TP_MESH_STAGE_ALL )
            {
                if ( elements <= capacity )
                    return SparkTpMeshFastPeerRsagChunk(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,
                        request,control,rank,degree,(const uint8_t *)local,output,mbox,(uint8_t *)staging,elements,UINT64_C(0),elements,timeout_ns,stage);
            }
            else
            {
                SparkGpuError status = SPARK_GPU_SUCCESS;
                for ( uint64_t begin = 0u; begin < elements && status == SPARK_GPU_SUCCESS; )
                {
                    const uint64_t count = elements - begin < capacity ? elements - begin : capacity;
                    status = SparkTpMeshFastPeerRsagChunk(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,
                        request,control,rank,degree,(const uint8_t *)local,output,mbox,(uint8_t *)staging,elements,begin,count,timeout_ns,stage);
                    begin += count;
                }
                return status;
            }
        }
    }
    if ( operation == SPARK_TP_MESH_OPERATION_ALL_GATHER &&
         (slice_routes & (SPARK_TP_MESH_ROUTES_PAIR | SPARK_TP_MESH_ROUTES_PAIR_FIRST)) == 0u )
    {
        const uint64_t local_elements = elements / degree;
        if ( wire_aligned != 0u && (local_elements & 31u) == 0u &&
             slot_bytes == SPARK_WEIGHTD_MESH_SLOT_BYTES )
            return SparkTpMeshFastDispatchMxfp8Gather(stream,wire_codec,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,
                request,control,rank,degree,(const uint8_t *)local,output,elements,timeout_ns);
        if ( sm_ok != 0u &&
             SparkTpMeshDirectPipelined(elements,degree,0u,slot_bytes) == 0u &&
             local_elements <= SparkTpMeshDirectCapacity(slot_bytes,0u) )
        {
            if ( stage == SPARK_TP_MESH_STAGE_ALL && local_elements <= SPARK_TP_MESH_FAST_GATHER_FUSED_MAX_LOCAL )
            {
                SparkWeightdMeshRoute route = {0};
                route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
                return SparkTpMeshFastLaunchGatherFused(stream,(uint8_t *)band,slot_bytes,slots_per_rank,
                    (volatile uint64_t *)entry,request,control,0,UINT64_C(0),rank,degree,(const uint16_t *)local,(uint16_t *)output,
                    local_elements,route.word,timeout_ns,0u);
            }
            if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
            {
                SparkWeightdMeshRoute route = {0};
                SparkGpuError status;
                route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
                status = SparkTpMeshFastPublish(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,control,rank,degree,
                    local,local_elements * sizeof(uint16_t),route.word,request,route.fields.peer_mask,timeout_ns,
                    stage == SPARK_TP_MESH_STAGE_ALL ? 0u : 1u);
                if ( status != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return status;
            }
            return SparkTpMeshFastLaunchWideStreamGather(stream,(const uint8_t *)band,slot_bytes,slots_per_rank,request,control,
                rank,degree,stage == SPARK_TP_MESH_STAGE_ALL ? (const uint16_t *)local : 0,(uint16_t *)output,mbox,
                UINT64_C(0),elements,local_elements,0u,0u,1u,timeout_ns);
        }
    }
    if ( operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER &&
         (slice_routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) == 0u &&
         (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging != 0 )
    {
        const uint64_t segment = elements / degree;
        if ( wire_aligned != 0u && wire_codec <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16 &&
             (((uintptr_t)staging & 15u) == 0u) && slot_bytes == SPARK_WEIGHTD_MESH_SLOT_BYTES &&
             (segment & 31u) == 0u )
            return SparkTpMeshFastDispatchMxfp8Scatter(stream,wire_codec,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,
                request,control,rank,degree,(const uint8_t *)local,output,(uint8_t *)staging,elements,timeout_ns);
        const uint64_t staging_slot_elements = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
        const uint16_t *own_local = (const uint16_t *)local + (uint64_t)rank * segment;
        if ( segment <= SPARK_TP_MESH_FAST_STREAM_REDUCE_MAX_ELEMENTS &&
             (segment & 7u) == 0u &&
             segment <= staging_slot_elements &&
             segment * sizeof(uint16_t) <= slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES &&
             SparkTpMeshScatterPipelined(elements,degree,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u &&
             (((uintptr_t)band | (uintptr_t)output | (uintptr_t)own_local) & 15u) == 0u &&
             (slot_bytes & 15u) == 0u )
        {
            uint32_t resume_probe = 0u;
            const uint32_t has_prefetch = LmWeightPrefetchSlot(stream,&resume_probe) != 0 ? 1u : 0u;
            const uint32_t wide256 = degree <= 4u && (segment & 15u) == 0u &&
                (((uintptr_t)band | (uintptr_t)output | (uintptr_t)own_local) & 31u) == 0u &&
                (slot_bytes & 31u) == 0u ? 1u : 0u;
            if ( SparkTpMeshFastCanStreamReduce(segment,degree,wide256,has_prefetch) != 0u )
            {
                SparkWeightdMeshRoute route = {0};
                SparkGpuError status;
                const uint64_t slice_bytes = (segment * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
                const uint64_t compact_bytes = slice_bytes + 8u <= SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES ? slice_bytes : 0u;
                route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
                route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
                route.fields.slice_bytes = slice_bytes;
                status = SparkTpMeshFastLaunchPeerStage(stream,(uint8_t *)band,slot_bytes,slots_per_rank,
                    (volatile uint64_t *)entry,request,control,(uint16_t *)staging,staging_slot_elements,
                    (const uint16_t *)local,mbox,degree,rank,elements,segment,segment,
                    slice_bytes,route.word,timeout_ns,2u,0u,1u);
                if ( status != SPARK_GPU_SUCCESS ) return status;
                return SparkTpMeshFastLaunchStreamReduce(stream,(const uint8_t *)band,slot_bytes,slots_per_rank,request,control,
                    rank,degree,own_local,(uint16_t *)output,mbox,segment,compact_bytes,timeout_ns);
            }
        }
    }
    return SparkTpLaunchMeshHardware(stream,band,slot_bytes,slots_per_rank,entry,gate,round_control,
        rank,degree,local,output,scratch,elements,operation,rounds,logical_rows,slice_routes,staging,timeout_ns,stage);
}

static const SparkTpMeshLaunchers SparkTpMeshFastLaunchers =
{
    SPARK_TP_MESH_LAUNCHERS_ABI_VERSION,
    (uint32_t)sizeof(SparkTpMeshLaunchers),
    reinterpret_cast<SparkTpMeshCopyDownFunction>(SparkTpLaunchMeshCopyDown),
    reinterpret_cast<SparkTpMeshPublishFunction>(SparkTpLaunchMeshPublish),
    reinterpret_cast<SparkTpMeshTreeFunction>(SparkTpLaunchMeshTree),
    reinterpret_cast<SparkTpMeshHardwarePrepareFunction>(SparkTpMeshHardwarePrepareFast),
    reinterpret_cast<SparkTpMeshHardwareFunction>(SparkTpLaunchMeshHardwareFast),
    reinterpret_cast<SparkTpMeshSeqPadFunction>(SparkTpLaunchMeshSeqPad),
    reinterpret_cast<SparkTpMeshGuardFunction>(SparkTpLaunchMeshGuard),
    reinterpret_cast<SparkTpMeshWaitFunction>(SparkTpLaunchMeshWait),
    reinterpret_cast<SparkTpMeshRoundLoopFunction>(SparkTpLaunchMeshRoundLoop)
};

static inline int SparkTpMeshFastDisabled(void)
{
    const char *val = getenv("SPARK_MESH_FAST_DISABLE");
    return val != 0 && val[0] != '\0' && strcmp(val,"0") != 0 ? 1 : 0;
}

static inline void SparkTpMeshFastLaunchersInstall(void)
{
    if ( SparkTpMeshFastDisabled() != 0 )
        return;
    if ( SparkTpDeviceCollectiveRegisterLaunchers != 0 )
        SparkTpDeviceCollectiveRegisterLaunchers(&SparkTpMeshFastLaunchers);
}

__attribute__((constructor)) static void SparkTpMeshFastLaunchersInit(void)
{
    SparkTpMeshFastLaunchersInstall();
}

#endif
