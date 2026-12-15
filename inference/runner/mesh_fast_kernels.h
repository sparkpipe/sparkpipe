#pragma once

#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "sparkpipe/spark_weightd_mesh_hybrid.h"
#ifdef SKL2_ALLREDUCE_POLICY_HEADER
#include SKL2_ALLREDUCE_POLICY_HEADER
#else
#include "build/skl2_allreduce_policy.h"
#endif
#include "inference/runner/allreduce_skl2.h"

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
#define SPARK_TP_MESH_WIRE_MIN_ELEMENTS 512u

static uint32_t SparkTpMeshWireCodecState = UINT32_MAX;
static __thread uint32_t SparkTpMeshWireCodecAllowedTls = 0u;
static __thread uint32_t SparkTpMeshTwoDAllowedTls = 1u;

static inline uint32_t SparkTpMeshParseWireCodecEnv(const char *v)
{
    if ( v == 0 || v[0] == '\0' ) return SPARK_TP_MESH_WIRE_CODEC_FP8_B16;
    if ( strcmp(v,"bf16") == 0 || strcmp(v,"0") == 0 ) return SPARK_TP_MESH_WIRE_CODEC_BF16;
    if ( strcmp(v,"mxfp8") == 0 || strcmp(v,"mxfp8_b32") == 0 ) return SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32;
    if ( strcmp(v,"fp8_b32") == 0 || strcmp(v,"mxfp8_bf16") == 0 ) return SPARK_TP_MESH_WIRE_CODEC_FP8_B32;
    if ( strcmp(v,"fp8_b16") == 0 || strcmp(v,"fp8_f16") == 0 ) return SPARK_TP_MESH_WIRE_CODEC_FP8_B16;
    if ( strcmp(v,"mxfp8_ag") == 0 || strcmp(v,"mxfp8_b32_ag") == 0 ) return SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32_AG;
    if ( strcmp(v,"fp8_b32_ag") == 0 || strcmp(v,"mxfp8_bf16_ag") == 0 ) return SPARK_TP_MESH_WIRE_CODEC_FP8_B32_AG;
    if ( strcmp(v,"fp8_b16_ag") == 0 || strcmp(v,"fp8_f16_ag") == 0 ) return SPARK_TP_MESH_WIRE_CODEC_FP8_B16_AG;
    return SPARK_TP_MESH_WIRE_CODEC_BF16;
}

static inline uint32_t SparkTpMeshFastWireCodec(void)
{
    uint32_t c = __atomic_load_n(&SparkTpMeshWireCodecState,__ATOMIC_ACQUIRE);
    if ( c == UINT32_MAX ) { c = SparkTpMeshParseWireCodecEnv(getenv("SPARK_MESH_WIRE_CODEC")); __atomic_store_n(&SparkTpMeshWireCodecState,c,__ATOMIC_RELEASE); }
    return c;
}

static inline void SparkTpMeshFastSetWireCodec(uint32_t c) { __atomic_store_n(&SparkTpMeshWireCodecState,c <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16_AG ? c : SPARK_TP_MESH_WIRE_CODEC_BF16,__ATOMIC_RELEASE); }
static inline uint32_t SparkTpMeshFastSetWireCodecAllowed(uint32_t a) { uint32_t p = SparkTpMeshWireCodecAllowedTls; SparkTpMeshWireCodecAllowedTls = a & 3u; return p; }
static inline uint32_t SparkTpMeshFastWireCodecAllowed(void) { return SparkTpMeshWireCodecAllowedTls; }
static inline uint32_t SparkTpMeshFastSetTwoDAllowed(uint32_t a) { uint32_t p = SparkTpMeshTwoDAllowedTls; SparkTpMeshTwoDAllowedTls = a != 0u ? 1u : 0u; return p; }
static inline uint32_t SparkTpMeshFastTwoDAllowed(void) { return SparkTpMeshTwoDAllowedTls; }

typedef struct SparkTpMeshHybridRegion { void *host,*device; } SparkTpMeshHybridRegion;
typedef struct SparkTpMeshHybridOverride { const void *gate_dev; SparkWeightdMeshHybridCtrl *ctrl_dev; uint8_t *shm_dev; uint32_t band; } SparkTpMeshHybridOverride;
typedef struct SparkTpMeshHybridHostState
{
    uint32_t disabled_init,disabled,host_page_tables,region_count,override_count,shm_registered;
    SparkTpMeshHybridRegion regions[4u];
    SparkTpMeshHybridOverride overrides[4u];
    uint64_t shm_generation,shm_failed_generation,shm_bytes;
    void *shm_host;
    uint8_t *shm_dev;
    char shm_path[SPARK_WEIGHTD_MESH_HYBRID_SHM_PATH_BYTES];
} SparkTpMeshHybridHostState;

static SparkTpMeshHybridHostState SparkTpMeshFastHybridHost;

typedef struct __attribute__((aligned(16))) SparkTpMeshHybridGpuCache
{
    const SparkWeightdMeshHybridCtrl *ctrl;
    uint64_t last_hyb_seq;
    uint32_t gen,owner_band,owner_rank,degree,peer_count,all_peers_mask,min_max_inline,dbrec_in_shm,rem_sq,rem_wr,pad[2u];
    uint32_t pi[SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS],wrs[SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS];
    SparkWeightdMeshHybridPeer peers[SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS];
} SparkTpMeshHybridGpuCache;

typedef char SparkTpMeshFastLayoutCheck[
    (sizeof(SparkTpMeshHybridGpuCache) == 1216u && offsetof(SparkTpMeshHybridGpuCache,last_hyb_seq) == 8u &&
     offsetof(SparkTpMeshHybridGpuCache,pi) == 64u && offsetof(SparkTpMeshHybridGpuCache,wrs) == 128u &&
     offsetof(SparkTpMeshHybridGpuCache,peers) == 192u && SPARK_WEIGHTD_MESH_BANDS == 8u &&
     SPARK_WEIGHTD_MESH_SLOTS_PER_BAND == 64u && SPARK_WEIGHTD_MESH_SLOT_BYTES == 1048640u &&
     SPARK_WEIGHTD_MESH_DOORBELL_ALT_WORDS * sizeof(uint64_t) == 22016u &&
     offsetof(SparkTpMeshRoundControl,round_seq_prior) == 312u && offsetof(SparkWeightdMeshWaitRequest,capabilities) == 88u &&
     offsetof(SparkWeightdMeshHybridCtrl,cpu_issued_seq) == 1792u && offsetof(LmWeightPrefetchGroup,progress) == 104u) ? 1 : -1];

static inline void *SparkTpMeshHybridDevCachePtr(void) { static const uint8_t k = 0u; return SparkGpuContextZeroBuffer(&k,sizeof(SparkTpMeshHybridGpuCache) * (size_t)SPARK_WEIGHTD_MESH_BANDS); }
static inline SparkTpMeshArEpilogue SparkTpMeshArEpilogueZero(void) { SparkTpMeshArEpilogue z = {0u,0u,0,0,0}; return z; }

static inline uint32_t SparkTpMeshFastHybridDisabled(void)
{
    if ( __atomic_load_n(&SparkTpMeshFastHybridHost.disabled_init,__ATOMIC_ACQUIRE) == 0u )
    {
        const char *e = getenv("SPARK_MESH_HYBRID_DISABLE");
        __atomic_store_n(&SparkTpMeshFastHybridHost.disabled,e != 0 && e[0] != '\0' && strcmp(e,"0") != 0 ? 1u : 0u,__ATOMIC_RELAXED);
        __atomic_store_n(&SparkTpMeshFastHybridHost.disabled_init,1u,__ATOMIC_RELEASE);
    }
    return __atomic_load_n(&SparkTpMeshFastHybridHost.disabled,__ATOMIC_ACQUIRE);
}

static inline void SparkTpMeshFastHybridRecordRegion(void *host,void *dev_ptr)
{
    int dev = 0,pg = 0,ht = 0;
    if ( SparkGpuGetDevice(&dev) == SPARK_GPU_SUCCESS && SparkGpuDeviceGetAttribute(&pg,SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,dev) == SPARK_GPU_SUCCESS &&
         SparkGpuDeviceGetAttribute(&ht,SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,dev) == SPARK_GPU_SUCCESS && pg == 1 && ht == 1 )
        SparkTpMeshFastHybridHost.host_page_tables = 1u;
    if ( host == 0 || dev_ptr == 0 ) return;
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.region_count; ++i )
        if ( SparkTpMeshFastHybridHost.regions[i].device == dev_ptr ) { SparkTpMeshFastHybridHost.regions[i].host = host; return; }
    uint32_t sl = SparkTpMeshFastHybridHost.region_count < 4u ? SparkTpMeshFastHybridHost.region_count++ : 3u;
    SparkTpMeshFastHybridHost.regions[sl].host = host; SparkTpMeshFastHybridHost.regions[sl].device = dev_ptr;
}

static inline void SparkTpMeshFastHybridBindOverride(const void *g,SparkWeightdMeshHybridCtrl *c,uint8_t *s,uint32_t b)
{
    if ( g == 0 ) return;
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.override_count; ++i )
        if ( SparkTpMeshFastHybridHost.overrides[i].gate_dev == g ) { SparkTpMeshFastHybridHost.overrides[i].ctrl_dev = c; SparkTpMeshFastHybridHost.overrides[i].shm_dev = s; SparkTpMeshFastHybridHost.overrides[i].band = b; return; }
    uint32_t sl = SparkTpMeshFastHybridHost.override_count < 4u ? SparkTpMeshFastHybridHost.override_count++ : 3u;
    SparkTpMeshFastHybridHost.overrides[sl].gate_dev = g; SparkTpMeshFastHybridHost.overrides[sl].ctrl_dev = c; SparkTpMeshFastHybridHost.overrides[sl].shm_dev = s; SparkTpMeshFastHybridHost.overrides[sl].band = b;
}

static inline void SparkTpMeshFastHybridClearOverride(const void *g)
{ for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.override_count; ++i ) if ( SparkTpMeshFastHybridHost.overrides[i].gate_dev == g ) { SparkTpMeshFastHybridHost.overrides[i].ctrl_dev = 0; SparkTpMeshFastHybridHost.overrides[i].shm_dev = 0; return; } }

static inline uint8_t *SparkTpMeshFastHybridMapShm(SparkGpuStream stream,const SparkWeightdMeshHybridCtrl *ch)
{
    SparkTpMeshHybridHostState *st = &SparkTpMeshFastHybridHost;
    SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
    uint64_t gen = __atomic_load_n(&ch->shm_generation,__ATOMIC_ACQUIRE),bytes = ch->shm_bytes;
    char path[SPARK_WEIGHTD_MESH_HYBRID_SHM_PATH_BYTES];
    if ( gen == 0u || bytes == 0u || bytes > (uint64_t)SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES * 4u ) return 0;
    memcpy(path,ch->shm_path,sizeof(path)); path[sizeof(path) - 1u] = '\0';
    if ( path[0] == '\0' ) return 0;
    if ( st->shm_dev != 0 && st->shm_generation == gen && strcmp(st->shm_path,path) == 0 ) return st->shm_dev;
    if ( st->shm_failed_generation == gen ) return 0;
    (void)SparkGpuStreamIsCapturing(stream,&cap);
    if ( cap != SPARK_GPU_CAPTURE_STATUS_NONE && st->host_page_tables == 0u ) return 0;
    if ( st->shm_host != 0 )
    {
        if ( st->shm_registered != 0u && cap == SPARK_GPU_CAPTURE_STATUS_NONE ) (void)SparkGpuHostUnregister(st->shm_host);
        (void)munmap(st->shm_host,(size_t)st->shm_bytes);
        st->shm_host = 0; st->shm_dev = 0; st->shm_bytes = 0u; st->shm_registered = 0u; st->shm_generation = 0u; st->shm_path[0] = '\0';
    }
    int fd = open(path,O_RDWR | O_CLOEXEC); if ( fd < 0 ) { st->shm_failed_generation = gen; return 0; }
    void *mapped = mmap(0,(size_t)bytes,PROT_READ | PROT_WRITE,MAP_SHARED,fd,0); (void)close(fd);
    if ( mapped == MAP_FAILED ) { st->shm_failed_generation = gen; return 0; }
    void *dp = 0; uint32_t reg = 0u;
    if ( cap == SPARK_GPU_CAPTURE_STATUS_NONE )
    {
        if ( SparkGpuHostRegister(mapped,(size_t)bytes,SPARK_GPU_HOST_REGISTER_PORTABLE | SPARK_GPU_HOST_REGISTER_MAPPED) == SPARK_GPU_SUCCESS )
            { reg = 1u; if ( SparkGpuHostGetDevicePointer(&dp,mapped,0u) != SPARK_GPU_SUCCESS ) { (void)SparkGpuGetLastError(); dp = 0; } }
        else (void)SparkGpuGetLastError();
    }
    if ( dp == 0 && st->host_page_tables != 0u ) { volatile uint8_t *pgs = (volatile uint8_t *)mapped; for ( uint64_t o = 0u; o < bytes; o += 4096u ) (void)pgs[o]; dp = mapped; }
    if ( dp == 0 ) { if ( reg != 0u ) (void)SparkGpuHostUnregister(mapped); (void)munmap(mapped,(size_t)bytes); return 0; }
    st->shm_host = mapped; st->shm_dev = (uint8_t *)dp; st->shm_bytes = bytes; st->shm_registered = reg; st->shm_generation = gen; memcpy(st->shm_path,path,sizeof(st->shm_path));
    return st->shm_dev;
}

static inline void SparkTpMeshFastHybridPreMap(SparkGpuStream stream)
{
    if ( SparkTpMeshFastHybridDisabled() != 0u ) return;
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.region_count; ++i )
    {
        const uint8_t *hb = (const uint8_t *)SparkTpMeshFastHybridHost.regions[i].host;
        if ( hb == 0 ) continue;
        const SparkWeightdMeshHybridCtrl *ch = (const SparkWeightdMeshHybridCtrl *)(hb + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET);
        if ( ch->magic == SPARK_WEIGHTD_MESH_HYBRID_MAGIC && ch->version == SPARK_WEIGHTD_MESH_HYBRID_VERSION )
            (void)SparkTpMeshFastHybridMapShm(stream,ch);
    }
}

typedef struct SparkTpFastHyb { SparkWeightdMeshHybridCtrl *ctrl; uint8_t *shm; void *cache; uint32_t band; } SparkTpFastHyb;

static inline SparkTpFastHyb SparkTpFastHybGet(SparkGpuStream stream,const void *entry,const void *gate,uint64_t slot_bytes)
{
    SparkTpFastHyb h = {0,0,SparkTpMeshHybridDevCachePtr(),0u};
    if ( SparkTpMeshFastHybridDisabled() != 0u || slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES ) return h;
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.override_count; ++i )
        if ( SparkTpMeshFastHybridHost.overrides[i].gate_dev == gate && SparkTpMeshFastHybridHost.overrides[i].ctrl_dev != 0 && SparkTpMeshFastHybridHost.overrides[i].shm_dev != 0 )
            { h.ctrl = SparkTpMeshFastHybridHost.overrides[i].ctrl_dev; h.shm = SparkTpMeshFastHybridHost.overrides[i].shm_dev; h.band = SparkTpMeshFastHybridHost.overrides[i].band; return h; }
    const uintptr_t ea = (uintptr_t)entry,ga = (uintptr_t)gate;
    const uint64_t ds = (uint64_t)SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
    const uint64_t ws = (uint64_t)SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES;
    for ( uint32_t i = 0u; i < SparkTpMeshFastHybridHost.region_count; ++i )
    {
        const uintptr_t db0 = (uintptr_t)SparkTpMeshFastHybridHost.regions[i].device,db = db0 + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET,wb = db0 + SPARK_WEIGHTD_MESH_WAIT_OFFSET;
        if ( ea < db || ea >= db + ds || ga < wb || ga >= wb + ws ) continue;
        const uint64_t idx = (ea - db) / SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
        const uint8_t *hb = (const uint8_t *)SparkTpMeshFastHybridHost.regions[i].host;
        const SparkWeightdMeshWaitRequest *gh = (const SparkWeightdMeshWaitRequest *)(hb + SPARK_WEIGHTD_MESH_WAIT_OFFSET + idx * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
        if ( (__atomic_load_n(&gh->capabilities,__ATOMIC_ACQUIRE) & SPARK_WEIGHTD_MESH_CAPABILITY_HYBRID_SQ) == 0u ) return h;
        const SparkWeightdMeshHybridCtrl *ch = (const SparkWeightdMeshHybridCtrl *)(hb + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET);
        if ( ch->magic != SPARK_WEIGHTD_MESH_HYBRID_MAGIC || ch->version != SPARK_WEIGHTD_MESH_HYBRID_VERSION ) return h;
        uint8_t *sd = SparkTpMeshFastHybridMapShm(stream,ch); if ( sd == 0 ) return h;
        h.ctrl = (SparkWeightdMeshHybridCtrl *)((uint8_t *)db0 + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET);
        h.shm = sd; h.band = (uint32_t)(idx / SPARK_WEIGHTD_MESH_RANKS_PER_BAND);
        return h;
    }
    return h;
}

static inline uint32_t SparkTpMeshFastGatherStripes(uint64_t sl,uint32_t deg)
{ uint32_t m = SparkTpMeshMultiprocessors() / deg,w = sl > 65536u ? 4u : sl > 16384u ? 2u : 1u; return m < 1u ? 1u : w < m ? w : m; }

static inline uint32_t SparkTpMeshFastCanStreamReduce(uint64_t e,uint32_t deg,uint32_t w256,uint32_t pf)
{ (void)deg; uint32_t v = (uint32_t)(e / (w256 != 0u ? 16u : 8u)); return (v + SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS - 1u) / SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS + pf <= SparkTpMeshMultiprocessors() ? 1u : 0u; }

static inline uint64_t SparkTpMeshWireBytes(uint32_t blk,uint32_t sb,uint64_t e) { return (e + (e / blk) * (uint64_t)sb + 7u) & ~UINT64_C(7); }
static inline uint64_t SparkTpMeshWireHalfWidth(uint32_t blk,uint32_t sb) { return (SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / (256u + (256u / blk) * (uint64_t)sb)) * 256u; }
static inline uint32_t SparkTpMxfp8KindIdx(uint32_t blk,uint32_t sb) { return blk == 32u ? (sb == 1u ? 0u : 1u) : 2u; }
static inline uint32_t SparkTpMxfp8StageId(uint32_t b,uint32_t s) { const uint32_t t[3] = {ALLREDUCESKL2_mesh_mxfp8_stage_b32_s1,ALLREDUCESKL2_mesh_mxfp8_stage_b32_s2,ALLREDUCESKL2_mesh_mxfp8_stage_b16_s2}; return t[SparkTpMxfp8KindIdx(b,s)]; }
static inline uint32_t SparkTpMxfp8CombineId(uint32_t b,uint32_t s,uint32_t q) { const uint32_t t[3][2] = {{ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s1_q0,ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s1_q1},{ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s2_q0,ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s2_q1},{ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b16_s2_q0,ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b16_s2_q1}}; return t[SparkTpMxfp8KindIdx(b,s)][q != 0u ? 1u : 0u]; }
static inline uint32_t SparkTpMxfp8ExpandId(uint32_t b,uint32_t s) { const uint32_t t[3] = {ALLREDUCESKL2_mesh_mxfp8_gather_expand_b32_s1,ALLREDUCESKL2_mesh_mxfp8_gather_expand_b32_s2,ALLREDUCESKL2_mesh_mxfp8_gather_expand_b16_s2}; return t[SparkTpMxfp8KindIdx(b,s)]; }
static inline uint32_t SparkTpMxfp8ReduceOutId(uint32_t b,uint32_t s) { const uint32_t t[3] = {ALLREDUCESKL2_mesh_mxfp8_reduce_out_b32_s1,ALLREDUCESKL2_mesh_mxfp8_reduce_out_b32_s2,ALLREDUCESKL2_mesh_mxfp8_reduce_out_b16_s2}; return t[SparkTpMxfp8KindIdx(b,s)]; }
static inline void SparkTpMeshFastCodecParams(uint32_t k,uint32_t *b,uint32_t *s) { *b = k <= SPARK_TP_MESH_WIRE_CODEC_FP8_B32 ? 32u : 16u; *s = k == SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32 ? 1u : 2u; }

typedef struct SparkTpFastCtx { SparkTpHwCtx hw; volatile uint64_t *mbox; } SparkTpFastCtx;

static inline SparkGpuError SparkTpFastPublish(const SparkTpFastCtx *c,const void *src,uint64_t bytes,uint64_t route,uint32_t copy_self)
{
    SparkTpFastHyb h = SparkTpFastHybGet(c->hw.stream,(const void *)c->hw.entry,(const void *)c->hw.req,c->hw.slot_bytes);
    if ( bytes <= SPARK_TP_MESH_FAST_WIDE_PUBLISH_BYTES )
        return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_publish,1,1u,1u,1u,SPARK_TP_MESH_THREADS,c->hw.stream,
            SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.ctrl),SG_U32(c->hw.rank),SG_U32(c->hw.degree),SG_P(src),SG_U64(bytes),SG_U64(route),SG_P(c->hw.req),SG_U64(c->hw.timeout_ns),SG_U32(copy_self),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
    uint64_t b = (bytes + 8191u) / 8192u; uint32_t cap = SparkTpMeshMultiprocessors() < 32u ? SparkTpMeshMultiprocessors() : 32u;
    b = b < 2u ? 2u : SparkTpMin64(b,cap);
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_publish_wide,1,(uint32_t)b,1u,1u,SPARK_TP_MESH_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.ctrl),SG_U32(c->hw.rank),SG_U32(c->hw.degree),SG_P(src),SG_U64(bytes),SG_U64(route),SG_P(c->hw.req),SG_U64(c->hw.timeout_ns),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
}

static inline SparkGpuError SparkTpFastPeerStage(const SparkTpFastCtx *c,uint64_t s_elems,const uint16_t *loc,uint64_t tot,uint64_t stride,uint64_t slice,uint64_t db,uint64_t route,uint32_t mode,uint32_t cself,uint32_t comp)
{
    SparkTpFastHyb h = SparkTpFastHybGet(c->hw.stream,(const void *)c->hw.entry,(const void *)c->hw.req,c->hw.slot_bytes);
    uint32_t sm = SparkTpMeshMultiprocessors(),ms = sm >= c->hw.degree ? sm / c->hw.degree : 1u;
    uint64_t st = (slice * sizeof(uint16_t) + 16383u) / 16384u; st = st < 1u ? 1u : SparkTpMin64(st,ms);
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_peer_stage_wide,1,(uint32_t)st,c->hw.degree,1u,SPARK_TP_MESH_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_P((uint16_t *)c->hw.staging),SG_U64(s_elems),SG_P(loc),SG_P((void *)c->mbox),SG_U32(c->hw.degree),SG_U32(c->hw.rank),SG_U64(tot),SG_U64(stride),SG_U64(slice),SG_U64(db),SG_U64(route),SG_U64(c->hw.timeout_ns),SG_U32(mode),SG_U32(cself),SG_U32(comp),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
}

static inline SparkGpuError SparkTpFastWideGather(const SparkTpFastCtx *c,const uint16_t *loc,uint16_t *out,uint64_t beg,uint64_t tot,uint64_t sl,uint32_t is_sg,uint32_t skip,uint32_t last)
{
    uint32_t res = 0u; LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream,&res);
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_wide_stream_gather,1,SparkTpMeshFastGatherStripes(sl,c->hw.degree),c->hw.degree,1u,SPARK_TP_MESH_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_U32(c->hw.rank),SG_U32(c->hw.degree),SG_U64(c->hw.timeout_ns),SG_P(pf),SG_U32(res),SG_P(loc),SG_P(out),SG_P((void *)c->mbox),SG_U64(beg),SG_U64(tot),SG_U64(sl),SG_U32(is_sg),SG_U32(skip),SG_U32(last));
}

static inline SparkGpuError SparkTpFast2dRsagChunk(const SparkTpFastCtx *c,const uint8_t *loc,void *out,uint64_t tot,uint64_t beg,uint64_t cnt)
{
    SparkTpFastHyb h = SparkTpFastHybGet(c->hw.stream,(const void *)c->hw.entry,(const void *)c->hw.req,c->hw.slot_bytes);
    const uint32_t row = c->hw.rank >> 2u,col = c->hw.rank & 3u,rm = (0xfu << (row << 2u)) & ~(1u << c->hw.rank),cm = (0x1111u << col) & ~(1u << c->hw.rank);
    const uint64_t sub = ((cnt + 15u) / 16u + 7u) & ~UINT64_C(7),cs = 4u * sub,se = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t),cb = cs * sizeof(uint16_t),sb = sub * sizeof(uint16_t);
    if ( c->hw.staging == 0 || cs > se || cb > c->hw.slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES ) return SPARK_GPU_ERROR_INVALID_VALUE;
    const uint64_t cf = SparkTpMin64((uint64_t)col * cs,cnt),csp = SparkTpMin64(cnt - cf,cs),sf = SparkTpMin64(cf + (uint64_t)row * sub,cnt),ssp = SparkTpMin64(cnt - sf,sub);
    const uint64_t sg = (ssp * sizeof(uint16_t) + 7u) & ~UINT64_C(7),sdb = sg != 0u ? sg : 8u,cg = (csp * sizeof(uint16_t) + 7u) & ~UINT64_C(7),cdb = cg != 0u ? cg : 8u;
    const uint32_t sm = SparkTpMeshMultiprocessors(),rcap = sm < 8u ? sm : 8u,mst = sm / 3u > 0u ? sm / 3u : 1u;
    SparkWeightdMeshRoute rr = {0},rc = {0},ca = {0},ra = {0};
    rr.fields.peer_mask = rm; rr.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; rr.fields.slice_bytes = cb;
    rc.fields.peer_mask = cm; rc.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; rc.fields.slice_bytes = sb;
    ca.fields.peer_mask = cm; ca.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL; ra.fields.peer_mask = rm; ra.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    uint32_t stg = (uint32_t)SparkTpMin64((cb + 32767u) / 32768u < 1u ? 1u : (cb + 32767u) / 32768u,mst);
    SparkGpuError st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_2d_stage,1,stg,3u,1u,SPARK_TP_MESH_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_P((uint16_t *)c->hw.staging),SG_U64(se),SG_P((const uint16_t *)loc + beg),SG_P((void *)c->mbox),SG_U32(c->hw.rank),SG_U64(cnt),SG_U64(cs),SG_U64(cb),SG_U64(rr.word),SG_U64(c->hw.timeout_ns),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
    if ( st != SPARK_GPU_SUCCESS ) return st;
    uint32_t r1 = (uint32_t)SparkTpMin64((csp / 16u + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS < 1u ? 1u : (csp / 16u + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS,rcap);
    uint32_t r2 = (uint32_t)SparkTpMin64((ssp / 16u + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS < 1u ? 1u : (ssp / 16u + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS,rcap);
    st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_2d_reduce_publish,1,r1,1u,1u,SPARK_TP_MESH_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_P((uint16_t *)c->hw.staging),SG_U64(se),SG_P((const uint16_t *)loc + beg + cf),SG_P((uint16_t *)out),SG_P((void *)c->mbox),SG_U32(c->hw.rank),SG_U32(0u),SG_U64(beg + cf),SG_U64(csp),SG_U64(sub),SG_U64(cb),SG_U64(sb),SG_U64(rc.word),SG_U64(c->hw.timeout_ns),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
    if ( st == SPARK_GPU_SUCCESS )
        st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_2d_reduce_publish,1,r2,1u,1u,SPARK_TP_MESH_THREADS,c->hw.stream,
            SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_P((uint16_t *)c->hw.staging),SG_U64(se),SG_P((const uint16_t *)out + beg + sf),SG_P((uint16_t *)out),SG_P((void *)c->mbox),SG_U32(c->hw.rank),SG_U32(1u),SG_U64(beg + sf),SG_U64(ssp),SG_U64(sub),SG_U64(sb),SG_U64(sdb),SG_U64(ca.word),SG_U64(c->hw.timeout_ns),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
    if ( st == SPARK_GPU_SUCCESS )
        st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_2d_gather,1,SparkTpMeshFastGatherStripes(sub,4u),4u,1u,SPARK_TP_MESH_THREADS,c->hw.stream,
            SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_P((uint16_t *)out),SG_P((void *)c->mbox),SG_U32(c->hw.rank),SG_U32(0u),SG_U64(beg),SG_U64(cnt),SG_U64(cf),SG_U64(sub),SG_U64(cdb),SG_U64(ra.word),SG_U64(c->hw.timeout_ns),SG_P(0),SG_U32(0u),SG_U32(0u),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
    if ( st != SPARK_GPU_SUCCESS ) return st;
    uint32_t res = 0u; LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream,&res);
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_2d_gather,1,SparkTpMeshFastGatherStripes(cs,4u),4u,1u,SPARK_TP_MESH_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_P((uint16_t *)out),SG_P((void *)c->mbox),SG_U32(c->hw.rank),SG_U32(1u),SG_U64(beg),SG_U64(cnt),SG_U64(0ull),SG_U64(cs),SG_U64(0ull),SG_U64(0ull),SG_U64(c->hw.timeout_ns),SG_P(pf),SG_U32(res),SG_U32(beg + cnt == tot ? 1u : 0u),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
}

static inline SparkGpuError SparkTpFastPeerRsagChunk(const SparkTpFastCtx *c,const uint8_t *loc,void *out,uint64_t loc_e,uint64_t beg,uint64_t cnt,uint32_t stage)
{
    SparkWeightdMeshRoute r = {0};
    const uint64_t sl = SparkTpMeshRsagSlice(cnt,c->hw.degree),se = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    const uint64_t first = SparkTpMin64((uint64_t)c->hw.rank * sl,cnt),span = SparkTpMin64(cnt - first,sl),in_b = sl * sizeof(uint16_t);
    if ( c->hw.staging == 0 || sl > se ) return SPARK_GPU_ERROR_INVALID_VALUE;
    const uint16_t *ol = (const uint16_t *)loc + beg + first,*os = (const uint16_t *)out + beg + first;
    uint32_t res = 0u; LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream,&res);
    r.fields.peer_mask = SparkTpPeerMask(c->hw.degree,c->hw.rank); r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; r.fields.slice_bytes = in_b;
    SparkTpFastHyb h = SparkTpFastHybGet(c->hw.stream,(const void *)c->hw.entry,(const void *)c->hw.req,c->hw.slot_bytes);
    if ( stage == SPARK_TP_MESH_STAGE_ALL && cnt <= SPARK_TP_MESH_FAST_RSAG_FUSED_MAX_ELEMENTS && span != 0u && (span & 7u) == 0u &&
         (((uintptr_t)c->hw.band | (uintptr_t)os | (uintptr_t)ol) & 15u) == 0u && (c->hw.slot_bytes & 15u) == 0u &&
         in_b + 8u <= SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES && in_b <= c->hw.slot_bytes - 16u )
    {
        SparkWeightdMeshRoute ar = {0}; ar.fields.peer_mask = r.fields.peer_mask; ar.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
        uint64_t gb = (span * sizeof(uint16_t) + 7u) & ~UINT64_C(7),adb = gb != 0u ? gb : 8u;
        const SparkTpMeshArEpilogue ep = beg == 0u && cnt == loc_e ? SparkTpMeshArEpilogueTake(c->hw.stream,cnt,sl,0u) : SparkTpMeshArEpilogueZero();
        const uint32_t fl = (c->hw.degree & 0xffu) | ((c->hw.rank & 0xffu) << 8u) | ((h.band & 0xffu) << 16u) | ((res & 1u) << 24u) | (((beg + cnt == loc_e ? 1u : 0u) & 1u) << 25u) | ((ep.kind & 3u) << 26u);
        return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_rsag_fused,1,1u,1u,1u,SPARK_TP_MESH_FAST_FUSED_THREADS,c->hw.stream,
            SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_P((uint16_t *)c->hw.staging),SG_U64(se),SG_P((const uint16_t *)loc),SG_P((uint16_t *)out),SG_U32(fl),SG_U64(beg),SG_U64(cnt),SG_U64(sl),SG_U64(first),SG_U64(span),SG_U64(in_b),SG_U64(r.word),SG_U64(adb),SG_U64(ar.word),SG_U64(c->hw.timeout_ns),SG_P(pf),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(ep.width),SG_P(ep.dst),SG_P(ep.hc_post),SG_P(ep.hc_comb));
    }
    const uint32_t w256 = c->hw.degree <= 4u && (span & 15u) == 0u && (((uintptr_t)c->hw.band | (uintptr_t)os) & 31u) == 0u && (c->hw.slot_bytes & 31u) == 0u && (stage != SPARK_TP_MESH_STAGE_ALL || (((uintptr_t)ol & 31u) == 0u)) ? 1u : 0u;
    const uint32_t srok = span != 0u && span <= SPARK_TP_MESH_FAST_RSAG_STREAM_SPAN_MAX && (span & 7u) == 0u && (((uintptr_t)c->hw.band | (uintptr_t)os) & 15u) == 0u && (c->hw.slot_bytes & 15u) == 0u && (stage != SPARK_TP_MESH_STAGE_ALL || (((uintptr_t)ol & 15u) == 0u)) && SparkTpMeshFastCanStreamReduce(span,c->hw.degree,w256,stage != SPARK_TP_MESH_STAGE_ALL ? 1u : (pf != 0 ? 1u : 0u)) != 0u ? 1u : 0u;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
    {
        st = SparkTpFastPeerStage(c,se,(const uint16_t *)loc + beg,cnt,UINT64_C(0),sl,in_b,r.word,1u,stage == SPARK_TP_MESH_STAGE_ALL && srok != 0u ? 0u : 1u,srok);
        if ( st != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return st;
    }
    r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL; r.fields.slice_bytes = 0u;
    uint64_t gb = (span * sizeof(uint16_t) + 7u) & ~UINT64_C(7),db = gb != 0u ? gb : 8u;
    if ( srok != 0u )
    {
        const uint32_t vecs = (uint32_t)(span / (w256 != 0u ? 16u : 8u)),cb = (vecs + SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS - 1u) / SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS;
        const uint32_t kid = c->hw.degree <= 4u ? (w256 != 0u ? ALLREDUCESKL2_mesh_fast_rsag_stream_d4_w1 : ALLREDUCESKL2_mesh_fast_rsag_stream_d4_w0) : ALLREDUCESKL2_mesh_fast_rsag_stream_d16_w0;
        st = ALLREDUCE_SKL2_LAUNCH(kid,1,cb + (pf != 0 ? 1u : 0u),1u,1u,SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS,c->hw.stream,
            SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_U32(c->hw.rank),SG_U32(c->hw.degree),SG_U64(c->hw.timeout_ns),SG_P(pf),SG_U32(res),SG_P(stage == SPARK_TP_MESH_STAGE_ALL ? ol : 0),SG_P((uint16_t *)out),SG_U64(beg + first),SG_P((void *)c->mbox),SG_U32(vecs),SG_U32(cb),SG_U64(in_b),SG_U64(db),SG_U64(r.word),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
    }
    else
    {
        st = SparkTpMeshHardwareArrival(c->hw.stream,c->hw.band,c->hw.slot_bytes,c->hw.slots_per_rank,c->hw.ctrl,c->hw.rank,c->hw.degree,c->hw.timeout_ns);
        if ( st == SPARK_GPU_SUCCESS )
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_rsag_wide_reduce_publish,1,SparkTpMeshDirectBlocks(span != 0u ? span : 1u,1u),1u,1u,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
                SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_U32(c->hw.rank),SG_U32(c->hw.degree),SG_U64(c->hw.timeout_ns),SG_P((uint16_t *)out),SG_U64(beg),SG_U64(first),SG_U64(span),SG_U64(db),SG_U64(r.word),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(h.band));
    }
    return st != SPARK_GPU_SUCCESS ? st : SparkTpFastWideGather(c,0,(uint16_t *)out,beg,cnt,sl,1u,1u,beg + cnt == loc_e ? 1u : 0u);
}

static inline SparkGpuError SparkTpFastStreamReduce(const SparkTpFastCtx *c,const uint16_t *loc,uint16_t *out,uint64_t elems,uint64_t comp_b)
{
    uint32_t res = 0u; LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream,&res);
    const uint32_t w256 = c->hw.degree <= 4u && (elems & 15u) == 0u && (((uintptr_t)c->hw.band | (uintptr_t)out) & 31u) == 0u && (c->hw.slot_bytes & 31u) == 0u && (loc == 0 || (((uintptr_t)loc & 31u) == 0u)) ? 1u : 0u;
    const uint32_t vecs = (uint32_t)(elems / (w256 != 0u ? 16u : 8u)),cb = (vecs + SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS - 1u) / SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS;
    const uint32_t kid = c->hw.degree <= 4u ? (w256 != 0u ? ALLREDUCESKL2_mesh_fast_stream_ar_d4_w1 : ALLREDUCESKL2_mesh_fast_stream_ar_d4_w0) : ALLREDUCESKL2_mesh_fast_stream_ar_d16_w0;
    return ALLREDUCE_SKL2_LAUNCH(kid,1,cb + (pf != 0 ? 1u : 0u),1u,1u,SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P(0),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_U32(c->hw.rank),SG_U32(c->hw.degree),SG_U64(c->hw.timeout_ns),SG_P(pf),SG_U32(res),SG_P(loc),SG_P(out),SG_U64(0ull),SG_P((void *)c->mbox),SG_U32(vecs),SG_U32(cb),SG_U64(comp_b),SG_U64(0ull),SG_U64(0ull),SG_P(0),SG_P(0),SG_P(0),SG_U32(0u));
}

static inline SparkGpuError SparkTpFastGatherFused(const SparkTpFastCtx *c,uint16_t *stg,uint64_t se,const uint16_t *loc,uint16_t *out,uint64_t loc_e,uint64_t route,uint32_t fop)
{
    uint32_t res = 0u; SparkTpFastHyb h = SparkTpFastHybGet(c->hw.stream,(const void *)c->hw.entry,(const void *)c->hw.req,c->hw.slot_bytes);
    const SparkTpMeshArEpilogue ep = fop == 0u && c->hw.degree != 0u && (((uintptr_t)loc | (uintptr_t)c->hw.band | c->hw.slot_bytes) & 15u) == 0u ? SparkTpMeshArEpilogueTake(c->hw.stream,loc_e * c->hw.degree,loc_e,c->hw.degree) : SparkTpMeshArEpilogueZero();
    LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream,&res);
    const uint32_t fl = (c->hw.degree & 0xffu) | ((c->hw.rank & 0xffu) << 8u) | ((h.band & 0xffu) << 16u) | ((res & 1u) << 24u) | ((fop & 7u) << 26u) | ((ep.kind & 7u) << 29u);
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_gather_fused,1,1u,1u,1u,SPARK_TP_MESH_FAST_FUSED_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_P(stg),SG_U64(se),SG_U32(fl),SG_P(loc),SG_P(out),SG_U64(loc_e),SG_U64(route),SG_U64(c->hw.timeout_ns),SG_P(pf),SG_P(h.ctrl),SG_P(h.shm),SG_P(h.cache),SG_U32(ep.width),SG_P(ep.dst),SG_P(ep.hc_post),SG_P(ep.hc_comb));
}

static inline SparkGpuError SparkTpFastMxfp8Pipe(const SparkTpFastCtx *c,uint32_t blk,uint32_t sb,const uint8_t *loc,void *out,uint64_t elems,uint32_t pub,uint32_t comb)
{
    const uint64_t w = SparkTpMeshWireHalfWidth(blk,sb),chunks = (elems + w - 1u) / w;
    SparkWeightdMeshRoute r = {0}; uint64_t ldb = 0u,lr = 0u;
    if ( c->hw.slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || c->hw.slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || chunks < 3u || (pub == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER && c->hw.staging == 0) ) return SPARK_GPU_ERROR_INVALID_VALUE;
    r.fields.peer_mask = SparkTpPeerMask(c->hw.degree,c->hw.rank); if ( pub == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER ) r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    const uint32_t sid = SparkTpMxfp8StageId(blk,sb),rid = SparkTpMxfp8ReduceOutId(blk,sb);
    for ( uint64_t launch = 0u; launch < chunks + SPARK_WEIGHTD_MESH_PIPELINE_DEPTH; ++launch )
    {
        const uint64_t taken = SparkTpMeshPipelineTaken(launch,SPARK_WEIGHTD_MESH_PIPELINE_DEPTH);
        const uint32_t hp = launch < chunks ? 1u : 0u,hc = taken != SPARK_TP_MESH_PIPELINE_NONE ? 1u : 0u;
        if ( hp != 0u )
        {
            const uint64_t beg = launch * w,cnt = SparkTpMin64(elems - beg,w),wb = SparkTpMeshWireBytes(blk,sb,cnt);
            const SparkTpGrid sg = pub == SPARK_TP_MESH_PIECE_PUBLISH_GATHER ? SparkTpGrid3(SparkTpMeshDirectBlocks(cnt,1u),1u,1u) : SparkTpGrid3(SparkTpMeshPieceBlocks(cnt,c->hw.degree),c->hw.degree,1u);
            r.fields.slice_bytes = pub == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER ? wb : 0u; ldb = wb; lr = r.word;
            SparkGpuError st = SparkTpMeshLaunchPublishGate(c->hw.stream,c->hw.req,c->hw.ctrl,SPARK_TP_MESH_SHIP_GUARD | (launch != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u),c->hw.timeout_ns);
            if ( st == SPARK_GPU_SUCCESS )
                st = ALLREDUCE_SKL2_LAUNCH(sid,1,sg.x,sg.y,sg.z,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
                    SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.ctrl),SG_P((void *)c->hw.staging),SG_U64((uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES),SG_P((const uint16_t *)loc + beg),SG_U32(c->hw.rank),SG_U64(elems),SG_U64(cnt),SG_U64(elems),SG_U64(cnt),SG_U64(wb),SG_U64(r.word),SG_U32(pub == SPARK_TP_MESH_PIECE_PUBLISH_GATHER ? 3u : 4u),SG_U32(hc == 0u ? 1u : 0u));
            if ( st != SPARK_GPU_SUCCESS ) return st;
        }
        if ( hc != 0u )
        {
            const uint32_t alag = (uint32_t)((hp != 0u ? launch : chunks) - 1u - taken),clag = (uint32_t)((hp != 0u ? launch : chunks - 1u) - taken);
            const uint64_t cb = taken * w,cc = SparkTpMin64(elems - cb,w);
            const SparkTpGrid cg = comb == SPARK_TP_MESH_PIECE_COMBINE_GATHER ? SparkTpGrid3(SparkTpMeshPieceBlocks(cc,c->hw.degree),c->hw.degree,1u) : SparkTpGrid3(SparkTpMeshDirectBlocks(cc,1u),1u,1u);
            SparkGpuError st = SparkTpMeshLaunchPieceArriveRing(c->hw.stream,c->hw.band,c->hw.slot_bytes,c->hw.slots_per_rank,c->hw.entry,c->hw.ctrl,c->hw.rank,c->hw.degree,c->hw.timeout_ns,alag,hp,ldb,lr);
            if ( st == SPARK_GPU_SUCCESS )
                st = ALLREDUCE_SKL2_LAUNCH(rid,1,cg.x,cg.y,cg.z,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
                    SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P(c->hw.ctrl),SG_U32(c->hw.degree),SG_P((uint16_t *)out),SG_U64(elems),SG_U64(cb),SG_U64(cc),SG_U32(clag),SG_U32(comb == SPARK_TP_MESH_PIECE_COMBINE_GATHER ? 2u : 1u),SG_U32(taken + 1u == chunks ? 1u : 0u));
            if ( st != SPARK_GPU_SUCCESS ) return st;
        }
    }
    r.fields.slice_bytes = 0u; r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    SparkGpuError st = SparkTpMeshLaunchPublishSingle(c->hw.stream,c->hw.band,c->hw.slot_bytes,c->hw.slots_per_rank,c->hw.entry,c->hw.ctrl,c->hw.rank,loc,SPARK_TP_MESH_PIPELINE_MARKER_BYTES,0u,SPARK_TP_MESH_PIPELINE_MARKER_BYTES,r.word,1u,1u,c->hw.req,SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_HALF,r.fields.peer_mask,c->hw.timeout_ns);
    return st != SPARK_GPU_SUCCESS ? st : SparkTpMeshHardwareArrivalView(c->hw.stream,c->hw.band,c->hw.slot_bytes,c->hw.slots_per_rank,c->hw.ctrl,c->hw.rank,c->hw.degree,c->hw.timeout_ns,SPARK_TP_MESH_VIEW_HALF);
}

static inline SparkGpuError SparkTpFastMxfp8Rsag(const SparkTpFastCtx *c,uint32_t codec,const uint8_t *loc,void *out,uint64_t elems)
{
    const uint32_t p1q = codec <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16 ? 1u : 0u,kind = p1q != 0u ? codec : (codec - 3u);
    const uint64_t cap = SparkTpMeshDirectPeerCapacity(c->hw.degree,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
    uint32_t blk = 16u,sb = 2u; SparkTpMeshFastCodecParams(kind,&blk,&sb);
    for ( uint64_t beg = 0u,cnt = 0u; beg < elems; beg += cnt )
    {
        cnt = SparkTpMin64(elems - beg,cap);
        const uint64_t sl = ((cnt + c->hw.degree - 1u) / c->hw.degree + 31u) & ~UINT64_C(31);
        const uint64_t first = SparkTpMin64((uint64_t)c->hw.rank * sl,cnt),span = SparkTpMin64(cnt - first,sl);
        const uint64_t p1b = p1q != 0u ? SparkTpMeshWireBytes(blk,sb,sl) : (sl * sizeof(uint16_t));
        if ( c->hw.staging == 0 || p1b > SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES || p1b > c->hw.slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES ) return SPARK_GPU_ERROR_INVALID_VALUE;
        SparkWeightdMeshRoute r = {0}; r.fields.peer_mask = SparkTpPeerMask(c->hw.degree,c->hw.rank); r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; r.fields.slice_bytes = p1b;
        SparkGpuError st = SparkTpMeshLaunchPublishGate(c->hw.stream,c->hw.req,c->hw.ctrl,SPARK_TP_MESH_SHIP_GUARD,c->hw.timeout_ns);
        if ( st != SPARK_GPU_SUCCESS ) return st;
        st = p1q != 0u ? ALLREDUCE_SKL2_LAUNCH(SparkTpMxfp8StageId(blk,sb),1,SparkTpMeshPieceBlocks(sl,c->hw.degree),c->hw.degree,1u,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
                SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.ctrl),SG_P((void *)c->hw.staging),SG_U64((uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES),SG_P((const uint16_t *)loc + beg),SG_U32(c->hw.rank),SG_U64(cnt),SG_U64(sl),SG_U64(0ull),SG_U64(sl),SG_U64(p1b),SG_U64(r.word),SG_U32(0u),SG_U32(0u))
            : SparkTpMeshLaunchRsagStage(c->hw.stream,SparkTpGrid3(SparkTpMeshCopyBlocks(sl,c->hw.degree),c->hw.degree,1u),c->hw.band,c->hw.slot_bytes,c->hw.slots_per_rank,c->hw.entry,c->hw.ctrl,(uint16_t *)c->hw.staging,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t),(const uint16_t *)loc + beg,c->hw.rank,cnt,sl,p1b,r.word);
        if ( st == SPARK_GPU_SUCCESS ) st = SparkTpMeshHardwareArrival(c->hw.stream,c->hw.band,c->hw.slot_bytes,c->hw.slots_per_rank,c->hw.ctrl,c->hw.rank,c->hw.degree,c->hw.timeout_ns);
        if ( st != SPARK_GPU_SUCCESS ) return st;
        r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL; r.fields.slice_bytes = 0u;
        st = ALLREDUCE_SKL2_LAUNCH(SparkTpMxfp8CombineId(blk,sb,p1q),1,SparkTpMeshDirectBlocks(span != 0u ? span : 1u,1u),1u,1u,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
            SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.req),SG_P(c->hw.ctrl),SG_U32(c->hw.rank),SG_U32(c->hw.degree),SG_U64(c->hw.timeout_ns),SG_P((uint16_t *)out),SG_U64(beg + first),SG_U64(sl),SG_U64(span),SG_U64(span != 0u ? SparkTpMeshWireBytes(blk,sb,span) : 8u),SG_U64(r.word));
        if ( st != SPARK_GPU_SUCCESS ) return st;
        uint32_t res = 0u; LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream,&res);
        st = ALLREDUCE_SKL2_LAUNCH(SparkTpMxfp8ExpandId(blk,sb),1,SparkTpMeshFastGatherStripes(sl,c->hw.degree),c->hw.degree,1u,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
            SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P(c->hw.ctrl),SG_U32(c->hw.rank),SG_U32(c->hw.degree),SG_U64(c->hw.timeout_ns),SG_P(pf),SG_U32(res),SG_P((uint16_t *)out),SG_U64(beg),SG_U64(cnt),SG_U64(sl),SG_U32(1u),SG_U32(1u),SG_U32(beg + cnt == elems ? 1u : 0u));
        if ( st != SPARK_GPU_SUCCESS ) return st;
    }
    return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError SparkTpFastMxfp8GatherOrScatter(const SparkTpFastCtx *c,uint32_t codec,const uint8_t *loc,void *out,uint64_t elems,uint32_t scatter)
{
    uint32_t blk = 16u,sb = 2u; SparkTpMeshFastCodecParams(scatter ? codec : (codec <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16 ? codec : codec - 3u),&blk,&sb);
    const uint64_t seg = elems / c->hw.degree,scap = 2u * SparkTpMeshWireHalfWidth(blk,sb);
    if ( seg > scap ) return SparkTpFastMxfp8Pipe(c,blk,sb,loc,out,seg,scatter ? SPARK_TP_MESH_PIECE_PUBLISH_SCATTER : SPARK_TP_MESH_PIECE_PUBLISH_GATHER,scatter ? SPARK_TP_MESH_PIECE_COMBINE_SUM : SPARK_TP_MESH_PIECE_COMBINE_GATHER);
    const uint64_t wb = SparkTpMeshWireBytes(blk,sb,seg);
    SparkWeightdMeshRoute r = {0}; r.fields.peer_mask = SparkTpPeerMask(c->hw.degree,c->hw.rank);
    if ( scatter ) { r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; r.fields.slice_bytes = wb; }
    SparkGpuError st = SparkTpMeshLaunchPublishGate(c->hw.stream,c->hw.req,c->hw.ctrl,SPARK_TP_MESH_SHIP_GUARD,c->hw.timeout_ns);
    if ( st != SPARK_GPU_SUCCESS ) return st;
    if ( !scatter )
    {
        st = ALLREDUCE_SKL2_LAUNCH(SparkTpMxfp8StageId(blk,sb),1,SparkTpMeshDirectBlocks(seg,1u),1u,1u,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
            SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.ctrl),SG_P(0),SG_U64(0ull),SG_P((const uint16_t *)loc),SG_U32(c->hw.rank),SG_U64(seg),SG_U64(seg),SG_U64(0ull),SG_U64(seg),SG_U64(wb),SG_U64(r.word),SG_U32(2u),SG_U32(0u));
        if ( st != SPARK_GPU_SUCCESS ) return st;
        uint32_t res = 0u; LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream,&res);
        return ALLREDUCE_SKL2_LAUNCH(SparkTpMxfp8ExpandId(blk,sb),1,SparkTpMeshFastGatherStripes(seg,c->hw.degree),c->hw.degree,1u,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
            SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P(c->hw.ctrl),SG_U32(c->hw.rank),SG_U32(c->hw.degree),SG_U64(c->hw.timeout_ns),SG_P(pf),SG_U32(res),SG_P((uint16_t *)out),SG_U64(0ull),SG_U64(elems),SG_U64(seg),SG_U32(0u),SG_U32(0u),SG_U32(1u));
    }
    st = ALLREDUCE_SKL2_LAUNCH(SparkTpMxfp8StageId(blk,sb),1,SparkTpMeshPieceBlocks(seg,c->hw.degree),c->hw.degree,1u,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P((void *)c->hw.entry),SG_P(c->hw.ctrl),SG_P((void *)c->hw.staging),SG_U64((uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES),SG_P((const uint16_t *)loc),SG_U32(c->hw.rank),SG_U64(elems),SG_U64(seg),SG_U64(seg),SG_U64(seg),SG_U64(wb),SG_U64(r.word),SG_U32(1u),SG_U32(0u));
    if ( st == SPARK_GPU_SUCCESS ) st = SparkTpMeshHardwareArrival(c->hw.stream,c->hw.band,c->hw.slot_bytes,c->hw.slots_per_rank,c->hw.ctrl,c->hw.rank,c->hw.degree,c->hw.timeout_ns);
    return st != SPARK_GPU_SUCCESS ? st : ALLREDUCE_SKL2_LAUNCH(SparkTpMxfp8ReduceOutId(blk,sb),1,SparkTpMeshDirectBlocks(seg,1u),1u,1u,SPARK_TP_MESH_DIRECT_THREADS,c->hw.stream,
        SG_P(c->hw.band),SG_U64(c->hw.slot_bytes),SG_U64(c->hw.slots_per_rank),SG_P(c->hw.ctrl),SG_U32(c->hw.degree),SG_P((uint16_t *)out),SG_U64(0ull),SG_U64(0ull),SG_U64(seg),SG_U32(0u),SG_U32(0u),SG_U32(1u));
}

#ifdef __cplusplus
extern "C" {
#endif

SparkGpuError SparkTpMeshHardwarePrepareFast(void *host,void **device_out)
{
    if ( SparkTpMeshHybridDevCachePtr() == 0 ) return SPARK_GPU_ERROR_INVALID_VALUE;
    SparkGpuError p = SparkTpMeshHardwarePrepare(host,device_out);
    if ( p == SPARK_GPU_SUCCESS && device_out != 0 ) { SparkTpMeshFastHybridRecordRegion(host,*device_out); SparkTpMeshFastHybridPreMap(0); }
    return p;
}

SparkGpuError SparkTpLaunchMeshHardwareFast(SparkGpuStream stream,void *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile void *entry,void *gate,void *round_control,uint32_t rank,uint32_t degree,const void *local,void *output,void *scratch,uint64_t elements,uint32_t operation,uint32_t rounds,uint32_t logical_rows,uint32_t slice_routes,void *staging,uint64_t timeout_ns,uint32_t stage)
{
    if ( band == 0 || entry == 0 || gate == 0 || round_control == 0 || local == 0 || output == 0 || scratch == 0 || elements == 0u || rounds == 0u || logical_rows == 0u ||
         degree < 2u || degree > 16u || rank >= degree || operation > SPARK_TP_MESH_OPERATION_REDUCE_SCATTER || slot_bytes <= 16u || slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || timeout_ns == 0u ||
         stage > SPARK_TP_MESH_STAGE_COMPLETE || (operation == 0u && (elements % degree != 0u || local == output)) ||
         (operation == SPARK_TP_MESH_OPERATION_ALL_TO_ALL && (local == output || slice_routes == 0u)) ||
         (operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER && (local == output || (slice_routes & SPARK_TP_MESH_ROUTES_PEER) == 0u || elements % (4u * degree) != 0u || stage != SPARK_TP_MESH_STAGE_ALL)) ||
         ((slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging == 0) ||
         (stage == SPARK_TP_MESH_STAGE_COMPLETE && SparkTpMeshDirectStaged(slot_bytes,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,degree,elements,operation,rounds,logical_rows,slice_routes) == 0u) )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if ( rounds != 1u || logical_rows != 1u )
        return SparkTpLaunchMeshHardware(stream,band,slot_bytes,slots_per_rank,entry,gate,round_control,rank,degree,local,output,scratch,elements,operation,rounds,logical_rows,slice_routes,staging,timeout_ns,stage);
    SparkTpFastCtx c = { {stream,(uint8_t *)band,(uint8_t *)staging,slot_bytes,slots_per_rank,timeout_ns,(volatile uint64_t *)entry,(SparkWeightdMeshWaitRequest *)gate,(SparkTpMeshRoundControl *)round_control,rank,degree},(volatile uint64_t *)scratch };
    const uint32_t sm_ok = SparkTpMeshMultiprocessors() >= degree ? 1u : 0u, wb = stage == SPARK_TP_MESH_STAGE_ALL ? SparkTpMeshFastWireCodecAllowed() : 0u;
    const uint32_t wc = wb != 0u ? SparkTpMeshFastWireCodec() : SPARK_TP_MESH_WIRE_CODEC_BF16;
    const uint32_t wa = wc != SPARK_TP_MESH_WIRE_CODEC_BF16 && elements >= SPARK_TP_MESH_WIRE_MIN_ELEMENTS && (((uintptr_t)local | (uintptr_t)output) & 31u) == 0u && (((uintptr_t)band & 15u) == 0u) && (slot_bytes & 15u) == 0u ? 1u : 0u;
    const uint32_t wa_ag = wa != 0u && ((wb & 2u) != 0u || wc >= SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32_AG) ? 1u : 0u;
    SparkWeightdMeshRoute rt = {0}; rt.fields.peer_mask = SparkTpPeerMask(degree,rank);
    if ( stage == SPARK_TP_MESH_STAGE_ALL && operation == SPARK_TP_MESH_OPERATION_ALL_GATHER && (slice_routes & SPARK_TP_MESH_ROUTES_PAIR) != 0u && (slice_routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) == 0u )
    {
        const uint64_t le = elements / degree;
        if ( le <= SparkTpMeshDirectCapacity(slot_bytes,0u) )
        {
            const uint32_t po = (slice_routes & SPARK_TP_MESH_ROUTES_PAIR_ONLY) != 0u && (degree & 1u) == 0u ? 1u : 0u;
            rt.fields.peer_mask = po != 0u ? (1u << (rank ^ 1u)) : rt.fields.peer_mask; rt.fields.pair = po != 0u ? 0u : 1u;
            if ( po != 0u && le * sizeof(uint16_t) <= 65536u ) return SparkTpFastGatherFused(&c,0,0ull,(const uint16_t *)local,(uint16_t *)output,le,rt.word,1u);
            uint32_t res = 0u; LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(stream,&res);
            SparkGpuError st = SparkTpFastPublish(&c,local,le * sizeof(uint16_t),rt.word,0u);
            return st != SPARK_GPU_SUCCESS ? st : ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_mesh_fast_pair_gather,1,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
                SG_P((const uint8_t *)band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(c.hw.req),SG_P(c.hw.ctrl),SG_U32(rank),SG_U32(degree),SG_U64(timeout_ns),SG_P(pf),SG_U32(res),SG_P((const uint16_t *)local),SG_P((uint16_t *)output),SG_U64(le),SG_U32(po));
        }
    }
    if ( stage == SPARK_TP_MESH_STAGE_ALL && operation == 2u && elements <= SPARK_TP_MESH_FAST_MAX_U64_FUSED_MAX_ELEMENTS && elements * sizeof(uint64_t) <= slot_bytes - 16u )
        return SparkTpFastGatherFused(&c,0,0ull,(const uint16_t *)local,(uint16_t *)output,elements,rt.word,3u);
    if ( stage == SPARK_TP_MESH_STAGE_ALL && operation == SPARK_TP_MESH_OPERATION_ALL_TO_ALL && (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging != 0 && sm_ok != 0u )
    {
        const uint64_t sl = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
        if ( elements <= (SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES - 8u) / sizeof(uint16_t) && sl * sizeof(uint16_t) <= slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES && SparkTpMeshAllToAllPipelined(elements,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u )
        {
            const uint64_t sb = (elements * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
            rt.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; rt.fields.slice_bytes = sb;
            if ( elements <= SPARK_TP_MESH_FAST_A2A_FUSED_MAX_ELEMENTS ) return SparkTpFastGatherFused(&c,(uint16_t *)staging,sl,(const uint16_t *)local,(uint16_t *)output,elements,rt.word,2u);
            SparkGpuError st = SparkTpFastPeerStage(&c,sl,(const uint16_t *)local,elements * degree,elements,elements,sb,rt.word,0u,0u,1u);
            return st != SPARK_GPU_SUCCESS ? st : SparkTpFastWideGather(&c,(const uint16_t *)local + (uint64_t)rank * elements,(uint16_t *)output,0ull,elements * degree,elements,0u,0u,1u);
        }
    }
    if ( operation == 1u && wa != 0u && (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging != 0 && (elements & 31u) == 0u && (((uintptr_t)staging & 15u) == 0u) )
        return SparkTpFastMxfp8Rsag(&c,wc,(const uint8_t *)local,output,elements);
    if ( operation == 1u && degree == 16u && stage == SPARK_TP_MESH_STAGE_ALL && (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging != 0 && sm_ok != 0u &&
         elements >= 1024u && elements < SPARK_TP_MESH_RSAG_MIN_ELEMENTS_WIDE && (elements & 127u) == 0u && SparkTpMeshDirectPhasesPerChunk(elements,degree,1u,slice_routes) == 1u )
    {
        SparkTpFastHyb h = SparkTpFastHybGet(stream,(const void *)entry,gate,slot_bytes);
        if ( h.ctrl != 0 && h.shm != 0 ) return SparkTpFastPeerRsagChunk(&c,(const uint8_t *)local,output,elements,0ull,elements,stage);
    }
    if ( operation == 1u && SparkTpMeshDirectPhasesPerChunk(elements,degree,1u,slice_routes) == 1u && elements <= SPARK_TP_MESH_FAST_STREAM_REDUCE_MAX_ELEMENTS &&
         (elements & 7u) == 0u && elements <= SparkTpMeshDirectCapacity(slot_bytes,1u) && (((uintptr_t)band | (uintptr_t)output | (uintptr_t)local) & 15u) == 0u && (slot_bytes & 15u) == 0u )
    {
        uint32_t rp = 0u,pf = stage != SPARK_TP_MESH_STAGE_ALL ? 1u : (LmWeightPrefetchSlot(stream,&rp) != 0 ? 1u : 0u);
        uint32_t w256 = degree <= 4u && (elements & 15u) == 0u && (((uintptr_t)band | (uintptr_t)output) & 31u) == 0u && (slot_bytes & 31u) == 0u && (stage != SPARK_TP_MESH_STAGE_ALL || (((uintptr_t)local & 31u) == 0u)) ? 1u : 0u;
        if ( SparkTpMeshFastCanStreamReduce(elements,degree,w256,pf) != 0u )
        {
            if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
            {
                SparkGpuError st = SparkTpFastPublish(&c,local,elements * sizeof(uint16_t),rt.word,stage == SPARK_TP_MESH_STAGE_ALL ? 0u : 1u);
                if ( st != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return st;
            }
            return SparkTpFastStreamReduce(&c,stage == SPARK_TP_MESH_STAGE_ALL ? (const uint16_t *)local : 0,(uint16_t *)output,elements,elements * sizeof(uint16_t));
        }
    }
    if ( operation == 1u && SparkTpMeshDirectPhasesPerChunk(elements,degree,1u,slice_routes) == 2u && (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging != 0 )
    {
        if ( wa != 0u && (elements & 31u) == 0u && (((uintptr_t)staging & 15u) == 0u) ) return SparkTpFastMxfp8Rsag(&c,wc,(const uint8_t *)local,output,elements);
        if ( sm_ok != 0u )
        {
            if ( SparkTpMeshFastTwoDAllowed() != 0u && degree == 16u && stage == SPARK_TP_MESH_STAGE_ALL && elements >= SPARK_TP_MESH_FAST_2D_MIN_ELEMENTS && elements <= SPARK_TP_MESH_FAST_2D_CAP_ELEMENTS && (((uintptr_t)local | (uintptr_t)output | (uintptr_t)band | (uintptr_t)staging) & 15u) == 0u && (slot_bytes & 15u) == 0u )
                return SparkTpFast2dRsagChunk(&c,(const uint8_t *)local,output,elements,0ull,elements);
            const uint64_t cap = SparkTpMeshDirectPeerCapacity(degree,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
            if ( stage != SPARK_TP_MESH_STAGE_ALL ) { if ( elements <= cap ) return SparkTpFastPeerRsagChunk(&c,(const uint8_t *)local,output,elements,0ull,elements,stage); }
            else
            {
                SparkGpuError st = SPARK_GPU_SUCCESS;
                for ( uint64_t beg = 0u,cnt = 0u; beg < elements && st == SPARK_GPU_SUCCESS; beg += cnt ) { cnt = SparkTpMin64(elements - beg,cap); st = SparkTpFastPeerRsagChunk(&c,(const uint8_t *)local,output,elements,beg,cnt,stage); }
                return st;
            }
        }
    }
    if ( operation == SPARK_TP_MESH_OPERATION_ALL_GATHER && (slice_routes & SPARK_TP_MESH_ROUTES_PAIR) == 0u )
    {
        const uint64_t le = elements / degree;
        if ( wa_ag != 0u && elements >= 524288u && (le & 31u) == 0u && slot_bytes == SPARK_WEIGHTD_MESH_SLOT_BYTES ) return SparkTpFastMxfp8GatherOrScatter(&c,wc,(const uint8_t *)local,output,elements,0u);
        if ( (slice_routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) == 0u && sm_ok != 0u && SparkTpMeshDirectPipelined(elements,degree,0u,slot_bytes) == 0u && le <= SparkTpMeshDirectCapacity(slot_bytes,0u) )
        {
            if ( stage == SPARK_TP_MESH_STAGE_ALL && le <= SPARK_TP_MESH_FAST_GATHER_FUSED_MAX_LOCAL ) return SparkTpFastGatherFused(&c,0,0ull,(const uint16_t *)local,(uint16_t *)output,le,rt.word,0u);
            if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
            {
                SparkGpuError st = SparkTpFastPublish(&c,local,le * sizeof(uint16_t),rt.word,stage == SPARK_TP_MESH_STAGE_ALL ? 0u : 1u);
                if ( st != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return st;
            }
            return SparkTpFastWideGather(&c,stage == SPARK_TP_MESH_STAGE_ALL ? (const uint16_t *)local : 0,(uint16_t *)output,0ull,elements,le,0u,0u,1u);
        }
    }
    if ( operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER && (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging != 0 )
    {
        const uint64_t seg = elements / degree,se = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
        if ( wa != 0u && elements >= 524288u && wc <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16 && (((uintptr_t)staging & 15u) == 0u) && slot_bytes == SPARK_WEIGHTD_MESH_SLOT_BYTES && (seg & 31u) == 0u )
            return SparkTpFastMxfp8GatherOrScatter(&c,wc,(const uint8_t *)local,output,elements,1u);
        const uint16_t *ol = (const uint16_t *)local + (uint64_t)rank * seg;
        if ( (slice_routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) == 0u && seg <= SPARK_TP_MESH_FAST_STREAM_REDUCE_MAX_ELEMENTS && (seg & 7u) == 0u && seg <= se && seg * sizeof(uint16_t) <= slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES &&
             SparkTpMeshScatterPipelined(elements,degree,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u && (((uintptr_t)band | (uintptr_t)output | (uintptr_t)ol) & 15u) == 0u && (slot_bytes & 15u) == 0u )
        {
            uint32_t rp = 0u,pf = LmWeightPrefetchSlot(stream,&rp) != 0 ? 1u : 0u;
            uint32_t w256 = degree <= 4u && (seg & 15u) == 0u && (((uintptr_t)band | (uintptr_t)output | (uintptr_t)ol) & 31u) == 0u && (slot_bytes & 31u) == 0u ? 1u : 0u;
            if ( SparkTpMeshFastCanStreamReduce(seg,degree,w256,pf) != 0u )
            {
                const uint64_t sb = (seg * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
                rt.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; rt.fields.slice_bytes = sb;
                SparkGpuError st = SparkTpFastPeerStage(&c,se,(const uint16_t *)local,elements,seg,seg,sb,rt.word,2u,0u,1u);
                return st != SPARK_GPU_SUCCESS ? st : SparkTpFastStreamReduce(&c,ol,(uint16_t *)output,seg,sb + 8u <= SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES ? sb : 0u);
            }
        }
    }
    return SparkTpLaunchMeshHardware(stream,band,slot_bytes,slots_per_rank,entry,gate,round_control,rank,degree,local,output,scratch,elements,operation,rounds,logical_rows,slice_routes,staging,timeout_ns,stage);
}

#ifdef __cplusplus
}
#endif

static const SparkTpMeshLaunchers SparkTpMeshFastLaunchers = {
    SPARK_TP_MESH_LAUNCHERS_ABI_VERSION, (uint32_t)sizeof(SparkTpMeshLaunchers),
    (SparkTpMeshCopyDownFunction)SparkTpLaunchMeshCopyDown, (SparkTpMeshPublishFunction)SparkTpLaunchMeshPublish,
    (SparkTpMeshTreeFunction)SparkTpLaunchMeshTree, (SparkTpMeshHardwarePrepareFunction)SparkTpMeshHardwarePrepareFast,
    (SparkTpMeshHardwareFunction)SparkTpLaunchMeshHardwareFast, (SparkTpMeshSeqPadFunction)SparkTpLaunchMeshSeqPad,
    (SparkTpMeshGuardFunction)SparkTpLaunchMeshGuard, (SparkTpMeshWaitFunction)SparkTpLaunchMeshWait,
    (SparkTpMeshRoundLoopFunction)SparkTpLaunchMeshRoundLoop
};

static inline int SparkTpMeshFastDisabled(void) { const char *v = getenv("SPARK_MESH_FAST_DISABLE"); return v != 0 && v[0] != '\0' && strcmp(v,"0") != 0 ? 1 : 0; }
static inline void SparkTpMeshFastLaunchersInstall(void) { if ( SparkTpMeshFastDisabled() == 0 && SparkTpDeviceCollectiveRegisterLaunchers != 0 ) SparkTpDeviceCollectiveRegisterLaunchers(&SparkTpMeshFastLaunchers); }
__attribute__((constructor)) static void SparkTpMeshFastLaunchersInit(void) { SparkTpMeshFastLaunchersInstall(); }
