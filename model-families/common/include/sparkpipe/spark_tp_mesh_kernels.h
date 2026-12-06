#pragma once
#include <stdatomic.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_tp_mesh_round_control.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "inference/kernels/weight_prefetch.h"
#include "inference/runner/allreduce_skl2.h"

#define SPARK_TP_MESH_KERNELS_MARKER "SPARK-TP-MESH-KERNELS-V18-SKL2"
#define SPARK_TP_MESH_ERROR_PARITY_MISMATCH 0xFFFFFFFFFF000000ull
#define SPARK_TP_MESH_ERROR_CANCELLED 0xFFFFFFFFFE000000ull
__attribute__((used)) static const char SparkTpMeshKernelsBuildMarkerHost[] = SPARK_TP_MESH_KERNELS_MARKER;

#define SPARK_TP_MESH_THREADS 256u
#define SPARK_TP_MESH_COPY_BLOCKS 192u
#define SPARK_TP_MESH_DIRECT_THREADS 128u
#define SPARK_TP_MESH_PIECE_RESIDENCY 4u
#define SPARK_TP_MESH_DEPENDENT_ELEMENTS 65536u
#define SPARK_TP_MESH_SMALL_MESSAGE_ELEMENTS 131072u
#define SPARK_TP_MESH_EARLY_ELEMENTS 16384u
#define SPARK_TP_MESH_FUSED_GATHER_ELEMENTS 131072u
#define SPARK_TP_MESH_FUSED_STAGE_ELEMENTS 131072u
#define SPARK_TP_MESH_EARLY_BLOCKS 4u
#define SPARK_TP_MESH_PREFETCH_THREADS 32u
#define SPARK_TP_MESH_WIDE_PUBLISH_BYTES 65536u
#define SPARK_TP_MESH_WIDE_PUBLISH_UNIT (SPARK_TP_MESH_THREADS * 16u * 4u)
#define SPARK_TP_MESH_PUBLISH_GUARD 1u
#define SPARK_TP_MESH_PUBLISH_REQUEST 2u
#define SPARK_TP_MESH_PUBLISH_SHIP 4u
#define SPARK_TP_MESH_PUBLISH_ARRIVAL 8u
#define SPARK_TP_MESH_PUBLISH_HALF 16u
#define SPARK_TP_MESH_PUBLISH_SHIP_PRIOR 32u
#define SPARK_TP_MESH_VIEW_HALF 1u
#define SPARK_TP_MESH_VIEW_LAG 2u
#define SPARK_TP_MESH_PIECE_PUBLISH_GATHER 1u
#define SPARK_TP_MESH_PIECE_PUBLISH_SCATTER 2u
#define SPARK_TP_MESH_PIECE_COMBINE_GATHER 1u
#define SPARK_TP_MESH_PIECE_COMBINE_SUM 2u
#define SPARK_TP_MESH_SHIP_GUARD (SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD)

typedef char SparkTpMeshRoundControlLayoutCheck[sizeof(SparkTpMeshRoundControl) == SPARK_TP_MESH_ROUND_CONTROL_BYTES ? 1 : -1];
typedef struct SparkTpGrid { uint32_t x,y,z; } SparkTpGrid;
typedef struct SparkTpRankSources { const void *pointer[16u]; } SparkTpRankSources;

static inline SparkTpGrid SparkTpGrid3(uint32_t x,uint32_t y,uint32_t z) { SparkTpGrid g = {x,y,z}; return g; }
static inline uint64_t SparkTpMin64(uint64_t a,uint64_t b) { return a < b ? a : b; }
static inline uint32_t SparkTpPeerMask(uint32_t degree,uint32_t rank) { return ((1u << degree) - 1u) & ~(1u << rank); }

static inline uint32_t SparkTpMeshMultiprocessors(void)
{
    static _Atomic int mps = 0;
    int cached = atomic_load_explicit(&mps,memory_order_relaxed),dev = 0,cnt = 0;
    if ( cached == 0 && SparkGpuGetDevice(&dev) == SPARK_GPU_SUCCESS &&
         SparkGpuDeviceGetAttribute(&cnt,SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT,dev) == SPARK_GPU_SUCCESS && cnt > 0 )
    {
        atomic_store_explicit(&mps,cnt,memory_order_relaxed);
        cached = cnt;
    }
    return cached > 0 ? (uint32_t)cached : 1u;
}

static inline uint32_t SparkTpMeshDirectBlocks(uint64_t elems,uint32_t peers)
{
    uint64_t need = (elems / 8u + SPARK_TP_MESH_DIRECT_THREADS - 1u) / SPARK_TP_MESH_DIRECT_THREADS;
    uint64_t lim = SPARK_TP_MESH_PIECE_RESIDENCY * SparkTpMeshMultiprocessors() / (peers != 0u ? peers : 1u);
    lim = lim != 0u ? lim : 1u;
    return (uint32_t)(need == 0u ? 1u : SparkTpMin64(need,lim));
}

static inline uint32_t SparkTpMeshPieceBlocks(uint64_t elems,uint32_t peers) { return SparkTpMeshDirectBlocks(elems,peers); }

static inline uint32_t SparkTpMeshCopyBlocks(uint64_t elems,uint32_t peers)
{
    uint64_t need = (elems + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS;
    uint64_t lim = SPARK_TP_MESH_COPY_BLOCKS / (peers != 0u ? peers : 1u);
    lim = lim != 0u ? lim : 1u;
    return (uint32_t)(need == 0u ? 1u : SparkTpMin64(need,lim));
}

static inline uint32_t SparkTpMeshCombineFused(uint32_t op,uint64_t count,uint64_t span,uint32_t degree)
{
    if ( op == SPARK_TP_MESH_OPERATION_ALL_GATHER || op == SPARK_TP_MESH_OPERATION_SLICE_GATHER )
        return (op == SPARK_TP_MESH_OPERATION_ALL_GATHER ? count * degree : count) <= SPARK_TP_MESH_FUSED_GATHER_ELEMENTS ? 1u : 0u;
    return span <= SPARK_TP_MESH_EARLY_ELEMENTS ? 1u : 0u;
}

static inline SparkTpGrid SparkTpMeshFusedGrid(uint32_t op,uint64_t span,uint32_t degree)
{
    if ( op == SPARK_TP_MESH_OPERATION_ALL_GATHER || op == SPARK_TP_MESH_OPERATION_SLICE_GATHER )
    {
        uint32_t lim = span > 32768u ? 8u : SPARK_TP_MESH_EARLY_BLOCKS;
        return SparkTpGrid3(1u,degree < lim ? degree : lim,1u);
    }
    uint64_t need = (span / 8u + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS;
    return SparkTpGrid3((uint32_t)(need == 0u ? 1u : SparkTpMin64(need,SPARK_TP_MESH_EARLY_BLOCKS)),1u,1u);
}

#ifdef __cplusplus
extern "C" {
#endif

SparkGpuError SparkTpLaunchMeshTree(SparkGpuStream stream,void *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile void *entry,const volatile void *shipped,const volatile void *cancel,void *round_control,uint32_t rank,uint32_t degree,const void *local,void *output,void *scratch,uint64_t elements,uint32_t operation,uint32_t rounds,uint64_t timeout_ns)
{
    uint32_t levels = SparkTpMeshTreeLevels(degree),width = operation == 2u ? 8u : operation == 1u ? 4u : 2u;
    uint64_t cap = (slot_bytes - 16u) / width,per_rank = degree != 0u ? elements / degree : elements;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_tree,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P((void *)shipped),SG_P((void *)cancel),SG_P(round_control),SG_U32(rank),SG_U32(degree),SG_P(local),SG_P(output),SG_P(scratch),SG_U64(elements),SG_U64(per_rank),SG_U64(cap),SG_U32(levels),SG_U32(operation),SG_U32(rounds),SG_U64(timeout_ns));
}

SparkGpuError SparkTpLaunchMeshRoundLoop(SparkGpuStream stream,volatile void *band_base,uint64_t slot_bytes,uint64_t slots_per_rank,volatile void *entry,void *shipped_cell,volatile void *cancel_cell,void *round_control,uint32_t rank,uint32_t degree,const void *local_device,void *full_device,uint64_t bytes)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_round_loop,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
        SG_P((void *)band_base),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(shipped_cell),SG_P((void *)cancel_cell),SG_P(round_control),SG_U32(rank),SG_U32(degree),SG_P(local_device),SG_P(full_device),SG_U64(bytes));
}

static inline uint32_t SparkTpGrid256(uint32_t n) { const uint64_t b = ((uint64_t)n + 255u) >> 8u; return b == 0u ? 1u : (b > 65535u ? 65535u : (uint32_t)b); }

SparkGpuError SparkTpLaunchSumRanksF32(SparkGpuStream stream,void *destination,const void *const *sources,uint32_t source_count,uint32_t element_count)
{
    SparkTpRankSources by_value = {{0}};
    if ( destination == 0 || (((uintptr_t)destination & 1u) != 0u) || sources == 0 || source_count == 0u || source_count > 16u || element_count == 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
    for ( uint32_t i = 0u; i < source_count; i++ ) { if ( sources[i] == 0 || (((uintptr_t)sources[i] & 1u) != 0u) ) return SPARK_GPU_ERROR_INVALID_VALUE; by_value.pointer[i] = sources[i]; }
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_sum_ranks_f32,0,SparkTpGrid256(element_count >> 1u),1u,1u,256u,stream,
        SG_P(destination),SG_V(by_value),SG_U32(source_count),SG_U32(element_count));
}

SparkGpuError SparkTpLaunchGatherRanks(SparkGpuStream stream,void *destination,const void *const *sources,uint32_t source_count,uint32_t elements_per_rank)
{
    SparkTpRankSources by_value = {{0}};
    if ( destination == 0 || sources == 0 || source_count == 0u || source_count > 16u || elements_per_rank == 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
    for ( uint32_t i = 0u; i < source_count; i++ ) { if ( sources[i] == 0 ) return SPARK_GPU_ERROR_INVALID_VALUE; by_value.pointer[i] = sources[i]; }
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_runner_gather_stripes_bf16,0,SparkTpGrid256(elements_per_rank),source_count,1u,256u,stream,
        SG_V(by_value),SG_P(destination),SG_U32(source_count),SG_U32(elements_per_rank));
}

SparkGpuError SparkTpLaunchAccumAdd(SparkGpuStream stream,void *destination_bf16,const void *source_bf16,uint32_t row_count,uint32_t width)
{
    if ( destination_bf16 == 0 || source_bf16 == 0 || row_count == 0u || width == 0u || (width & 1u) != 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
    uint64_t total = (uint64_t)row_count * width;
    if ( total > UINT32_MAX ) return SPARK_GPU_ERROR_INVALID_VALUE;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_combine_pair_bf16,0,SparkTpGrid256((uint32_t)total),1u,1u,256u,stream,
        SG_P(source_bf16),SG_P(destination_bf16),SG_U32((uint32_t)total));
}

SparkGpuError SparkTpLaunchAccumU64Max(SparkGpuStream stream,uint64_t *destination,const uint64_t *source,uint32_t element_count)
{
    if ( destination == 0 || source == 0 || element_count == 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_combine_u64_max,0,SparkTpGrid256(element_count),1u,1u,256u,stream,
        SG_P(source),SG_P(destination),SG_U32(element_count));
}

SparkGpuError SparkTpLaunchMeshGuard(SparkGpuStream stream,volatile void *error_word,void *output)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_ctl_op,0,1u,1u,1u,32u,stream,
        SG_U32(2u),SG_P(output),SG_P(0),SG_P(0),SG_P(0),SG_U64(0ull),SG_U64(0ull),SG_U64(0ull),SG_P(0),SG_P((void *)error_word),SG_U32(0u));
}

SparkGpuError SparkTpLaunchMeshCopyDown(SparkGpuStream stream,void *destination,const void *source,uint64_t bytes,const volatile void *shipped,void *round_control,const volatile void *cancel,uint64_t timeout_ns)
{
    uint64_t quads = bytes / 8u + 1u;
    if ( destination == 0 || source == 0 || bytes == 0u || shipped == 0 || round_control == 0 || cancel == 0 || timeout_ns == 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_copy_down,0,(uint32_t)((quads + 255u) / 256u),1u,1u,256u,stream,
        SG_P(destination),SG_P(source),SG_U64(bytes),SG_P((void *)shipped),SG_P(round_control),SG_P((void *)cancel),SG_U64(timeout_ns));
}

SparkGpuError SparkTpLaunchMeshPublish(SparkGpuStream stream,volatile void *entry,void *seq_cell,const void *epoch_cell,void *round_seq,uint64_t bytes,uint64_t slot_index,uint64_t slots_per_rank,volatile void *slot_tail,void *error_word,uint32_t peer_mask)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_ctl_op,0,1u,1u,1u,32u,stream,
        SG_U32(0u),SG_P((void *)entry),SG_P(seq_cell),SG_P(epoch_cell),SG_P(round_seq),SG_U64(bytes),SG_U64(slot_index),SG_U64(slots_per_rank),SG_P((void *)slot_tail),SG_P(error_word),SG_U32(peer_mask));
}

SparkGpuError SparkTpLaunchMeshSeqPad(SparkGpuStream stream,void *seq_cell)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_ctl_op,0,1u,1u,1u,32u,stream,
        SG_U32(1u),SG_P(0),SG_P(seq_cell),SG_P(0),SG_P(0),SG_U64(0ull),SG_U64(0ull),SG_U64(0ull),SG_P(0),SG_P(0),SG_U32(0u));
}

SparkGpuError SparkTpLaunchMeshWait(SparkGpuStream stream,volatile void *band_base,uint64_t slot_bytes,const void *round_seq,uint64_t slots_per_rank,uint32_t rank,uint32_t degree,void *error_word,unsigned long long deadline_ns,void *diag_word,volatile void *cancel_cell,const void *cancel_expected,void *arrival_ring)
{
    uint64_t spin_cap = deadline_ns / 200ull;
    if ( spin_cap < 1000000ull ) spin_cap = 1000000ull;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_wait,0,1u,1u,1u,32u,stream,
        SG_P((void *)band_base),SG_U64(slot_bytes),SG_P(round_seq),SG_U64(slots_per_rank),SG_U32(rank),SG_U32(degree),SG_P(error_word),SG_U64((uint64_t)deadline_ns),SG_U64(spin_cap),SG_P(diag_word),SG_P((void *)cancel_cell),SG_P(cancel_expected),SG_P(arrival_ring));
}

SparkGpuError SparkTpMeshHardwarePrepare(void *host,void **device_out)
{
    if ( host == 0 || device_out == 0 ) return SPARK_GPU_ERROR_INVALID_VALUE;
    *device_out = 0;
    SparkGpuError st = SparkGpuHostGetDevicePointer(device_out,host,0u);
    if ( st == SPARK_GPU_SUCCESS ) return st;
    int dev = 0,pageable = 0,host_tables = 0;
    if ( SparkGpuGetDevice(&dev) != SPARK_GPU_SUCCESS ||
         SparkGpuDeviceGetAttribute(&pageable,SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,dev) != SPARK_GPU_SUCCESS ||
         SparkGpuDeviceGetAttribute(&host_tables,SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,dev) != SPARK_GPU_SUCCESS ||
         pageable != 1 || host_tables != 1 )
    {
        fprintf(stderr,"MESH-DEVICE-ALIAS-FAIL ptr=%p cuda=%d (%s) pageable_access=%d host_page_tables=%d\n",host,(int)st,SparkGpuGetErrorString(st),pageable,host_tables);
        return st;
    }
    (void)SparkGpuGetLastError();
    fprintf(stderr,"MESH-DEVICE-ALIAS-IDENTITY ptr=%p cuda=%d (%s) coherent-host-path pageable_access=1 host_page_tables=1\n",host,(int)st,SparkGpuGetErrorString(st));
    *device_out = host;
    return SPARK_GPU_SUCCESS;
}

#ifdef __cplusplus
}
#endif

static inline SparkGpuError SparkTpMeshLaunchPublishGate(SparkGpuStream stream,SparkWeightdMeshWaitRequest *gate,SparkTpMeshRoundControl *control,uint32_t mode,uint64_t timeout_ns)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_gate_op,1,1u,1u,1u,32u,stream,
        SG_U32(2u),SG_P(gate),SG_P(control),SG_U64(0ull),SG_U64(0ull),SG_U64(0ull),SG_U32(mode),SG_U64(timeout_ns));
}

static inline SparkGpuError SparkTpMeshLaunchPublishSingle(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkTpMeshRoundControl *control,uint32_t rank,const void *source,uint64_t bytes,uint64_t offset,uint64_t doorbell_bytes,uint64_t route,uint32_t phase_offset,uint32_t advance,SparkWeightdMeshWaitRequest *gate,uint32_t mode,uint64_t peer_mask,uint64_t timeout_ns)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_publish,1,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control),SG_U32(rank),SG_P(source),SG_U64(bytes),SG_U64(offset),SG_U64(doorbell_bytes),SG_U64(route),SG_U32(phase_offset),SG_U32(advance),SG_P(gate),SG_U32(mode),SG_U64(peer_mask),SG_U64(timeout_ns));
}

static inline SparkGpuError SparkTpMeshLaunchRsagStage(SparkGpuStream stream,SparkTpGrid g,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkTpMeshRoundControl *control,uint16_t *staging,uint64_t staging_slot_elements,const uint16_t *local,uint32_t rank,uint64_t count,uint64_t slice,uint64_t doorbell_bytes,uint64_t route)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_rsag_stage,1,g.x,g.y,g.z,SPARK_TP_MESH_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control),SG_P(staging),SG_U64(staging_slot_elements),SG_P(local),SG_U32(rank),SG_U64(count),SG_U64(slice),SG_U64(0ull),SG_U64(doorbell_bytes),SG_U64(route));
}

static inline SparkGpuError SparkTpMeshLaunchPieceArriveRing(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,uint64_t timeout_ns,uint32_t arrive_lag,uint32_t ring_publish,uint64_t doorbell_bytes,uint64_t route)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_piece_arrive_ring,1,1u,1u,1u,32u,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control),SG_U32(rank),SG_U32(degree),SG_U64(timeout_ns),SG_U32(arrive_lag),SG_U32(ring_publish),SG_U64(doorbell_bytes),SG_U64(route));
}

static inline SparkGpuError SparkTpMeshHardwareArrivalView(SparkGpuStream stream,const uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,uint64_t timeout_ns,uint32_t view)
{
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_arrival,1,1u,1u,1u,64u,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(rank),SG_U32(degree),SG_U64(timeout_ns),SG_P(prefetch),SG_U32(resume),SG_U32(view));
}

static inline SparkGpuError SparkTpMeshHardwareArrival(SparkGpuStream stream,const uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,uint64_t timeout_ns)
{ return SparkTpMeshHardwareArrivalView(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,0u); }

static inline SparkGpuError SparkTpMeshHardwareWait(SparkGpuStream stream,SparkWeightdMeshWaitRequest *gate,SparkTpMeshRoundControl *control,uint64_t kind,uint64_t peer_mask,uint64_t phase_offset,uint64_t timeout_ns)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_gate_op,1,1u,1u,1u,32u,stream,
        SG_U32(1u),SG_P(gate),SG_P(control),SG_U64(kind),SG_U64(peer_mask),SG_U64(phase_offset),SG_U32(0u),SG_U64(timeout_ns));
}

typedef struct SparkTpHwCtx
{
    SparkGpuStream stream;
    uint8_t *band,*staging;
    uint64_t slot_bytes,slots_per_rank,timeout_ns;
    volatile uint64_t *entry;
    SparkWeightdMeshWaitRequest *req;
    SparkTpMeshRoundControl *ctrl;
    uint32_t rank,degree;
} SparkTpHwCtx;

static inline SparkGpuError SparkTpHwPublish(const SparkTpHwCtx *c,const void *src,uint64_t bytes,uint64_t off,uint64_t db,uint64_t route,uint32_t mode,uint64_t pmask)
{
    if ( bytes < SPARK_TP_MESH_WIDE_PUBLISH_BYTES )
        return SparkTpMeshLaunchPublishSingle(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->entry,c->ctrl,c->rank,src,bytes,off,db,route,1u,1u,c->req,mode,pmask,c->timeout_ns);
    if ( (mode & SPARK_TP_MESH_SHIP_GUARD) != 0u )
    {
        SparkGpuError st = SparkTpMeshLaunchPublishGate(c->stream,c->req,c->ctrl,mode,c->timeout_ns);
        if ( st != SPARK_GPU_SUCCESS ) return st;
    }
    uint64_t blocks = SparkTpMin64((bytes + SPARK_TP_MESH_WIDE_PUBLISH_UNIT - 1u) / SPARK_TP_MESH_WIDE_PUBLISH_UNIT,SPARK_TP_MESH_COPY_BLOCKS);
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_publish_wide,1,(uint32_t)blocks,1u,1u,SPARK_TP_MESH_THREADS,c->stream,
        SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P((void *)c->entry),SG_P(c->ctrl),SG_U32(c->rank),SG_P(src),SG_U64(bytes),SG_U64(off),SG_U64(db),SG_U64(route),SG_U32(1u),SG_U32(1u),SG_P(c->req),SG_U32(mode & (SPARK_TP_MESH_PUBLISH_REQUEST | SPARK_TP_MESH_PUBLISH_ARRIVAL | SPARK_TP_MESH_PUBLISH_HALF)),SG_U64(pmask),SG_U64(c->timeout_ns));
}

static inline SparkGpuError SparkTpHwDirect128(const SparkTpHwCtx *c,int pdl,SparkTpGrid g,void *out,uint64_t loc_e,uint64_t begin,uint64_t count,uint32_t op,uint64_t first,uint64_t span,uint32_t last,uint64_t pfirst,uint32_t skip)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_direct_128,pdl,g.x,g.y,g.z,SPARK_TP_MESH_DIRECT_THREADS,c->stream,
        SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_U32(c->degree),SG_P(out),SG_U64(loc_e),SG_U64(begin),SG_U64(count),SG_U32(op),SG_U64(first),SG_U64(span),SG_U32(last),SG_U64(pfirst),SG_U32(skip),SG_U32(c->rank));
}

static inline SparkGpuError SparkTpHwCompleteCombine(const SparkTpHwCtx *c,void *out,uint64_t loc_e,uint64_t begin,uint64_t count,uint32_t op,uint64_t first,uint64_t span,uint32_t last,uint64_t pfirst,uint32_t skip,uint32_t pub_next,uint64_t noff,uint64_t ndb,uint64_t nroute,uint64_t npmask)
{
    if ( SparkTpMeshCombineFused(op,count,span,c->degree) != 0u )
    {
        uint32_t resume = 0u;
        LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(c->stream,&resume);
        SparkTpGrid fg = SparkTpMeshFusedGrid(op,span,c->degree);
        return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_fused_direct,1,fg.x,fg.y,fg.z,SPARK_TP_MESH_THREADS,c->stream,
            SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_U32(c->rank),SG_U32(c->degree),SG_U64(c->timeout_ns),SG_P(prefetch),SG_U32(resume),SG_P(out),SG_U64(loc_e),SG_U64(begin),SG_U64(count),SG_U32(op),SG_U64(first),SG_U64(span),SG_U32(last),SG_U64(pfirst),SG_U32(skip),SG_P(pub_next != 0u ? (void *)c->entry : 0),SG_P(pub_next != 0u ? c->req : 0),SG_U64(noff),SG_U64(ndb),SG_U64(nroute));
    }
    SparkGpuError st = SparkTpMeshHardwareArrival(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->ctrl,c->rank,c->degree,c->timeout_ns);
    if ( st == SPARK_GPU_SUCCESS )
    {
        const uint32_t ag = op == SPARK_TP_MESH_OPERATION_ALL_GATHER,sg = op == SPARK_TP_MESH_OPERATION_SLICE_GATHER;
        if ( (ag ? count * c->degree : count) <= SPARK_TP_MESH_SMALL_MESSAGE_ELEMENTS )
        {
            SparkTpGrid g = ag ? SparkTpGrid3(SparkTpMeshCopyBlocks(count,c->degree),c->degree,1u) : sg ? SparkTpGrid3(SparkTpMeshCopyBlocks(loc_e,c->degree),c->degree,1u) : SparkTpGrid3(SparkTpMeshCopyBlocks(span,1u),1u,1u);
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_direct_256,1,g.x,g.y,g.z,SPARK_TP_MESH_THREADS,c->stream,
                SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_U32(c->degree),SG_P(out),SG_U64(loc_e),SG_U64(begin),SG_U64(count),SG_U32(op),SG_U64(first),SG_U64(span),SG_U32(last),SG_U64(pfirst),SG_U32(skip),SG_U32(c->rank));
        }
        else
        {
            uint64_t work = ag ? count * c->degree : sg ? loc_e * c->degree : span;
            SparkTpGrid g = ag ? SparkTpGrid3(SparkTpMeshDirectBlocks(count,c->degree),c->degree,1u) : sg ? SparkTpGrid3(SparkTpMeshDirectBlocks(loc_e,c->degree),c->degree,1u) : SparkTpGrid3(SparkTpMeshDirectBlocks(span,1u),1u,1u);
            st = SparkTpHwDirect128(c,work <= SPARK_TP_MESH_DEPENDENT_ELEMENTS ? 1 : 0,g,out,loc_e,begin,count,op,first,span,last,pfirst,skip);
        }
    }
    if ( st == SPARK_GPU_SUCCESS && pub_next != 0u )
        st = SparkTpHwPublish(c,(const uint8_t *)out + (begin + first) * sizeof(uint16_t),span * sizeof(uint16_t),noff,ndb,nroute,SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL,npmask);
    return st;
}

static inline SparkGpuError SparkTpHwDirectChunk(const SparkTpHwCtx *c,const uint8_t *local,void *out,uint64_t loc_e,uint64_t begin,uint64_t count,uint32_t op,uint32_t stage)
{
    SparkWeightdMeshRoute r = {0};
    uint32_t w = op == 2u ? 8u : 2u;
    uint64_t span = op == 0u ? count * c->degree : count;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    r.fields.peer_mask = SparkTpPeerMask(c->degree,c->rank);
    if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
        st = SparkTpHwPublish(c,local + begin * w,count * w,0u,count * w,r.word,SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL,r.fields.peer_mask);
    if ( st != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return st;
    return SparkTpHwCompleteCombine(c,out,loc_e,begin,count,op,0u,span,begin + count == loc_e ? 1u : 0u,UINT64_MAX,UINT32_MAX,0u,0u,0u,0u,0u);
}

static inline SparkGpuError SparkTpHwRsagChunk(const SparkTpHwCtx *c,const uint8_t *local,void *out,uint64_t loc_e,uint64_t begin,uint64_t count,uint32_t peer,uint32_t stage)
{
    SparkWeightdMeshRoute r = {0};
    uint64_t slice = SparkTpMeshRsagSlice(count,c->degree),s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    uint64_t first = SparkTpMin64((uint64_t)c->rank * slice,count),span = SparkTpMin64(count - first,slice);
    SparkGpuError st = SPARK_GPU_SUCCESS;
    if ( peer != 0u && (c->staging == 0 || slice > s_elems) ) return SPARK_GPU_ERROR_INVALID_VALUE;
    r.fields.peer_mask = SparkTpPeerMask(c->degree,c->rank);
    r.fields.slice_bytes = slice * sizeof(uint16_t);
    r.fields.mode = peer != 0u ? SPARK_WEIGHTD_MESH_ROUTE_PEER : SPARK_WEIGHTD_MESH_ROUTE_SCATTER;
    if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
    {
        if ( peer == 0u )
            st = SparkTpHwPublish(c,local + begin * sizeof(uint16_t),count * sizeof(uint16_t),0u,count * sizeof(uint16_t),r.word,SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL,r.fields.peer_mask);
        else if ( count <= SPARK_TP_MESH_FUSED_STAGE_ELEMENTS )
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_rsag_stage_publish,1,1u,1u,1u,512u,c->stream,
                SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P((void *)c->entry),SG_P(c->req),SG_P(c->ctrl),SG_P((uint16_t *)c->staging),SG_U64(s_elems),SG_P((const uint16_t *)local + begin),SG_U32(c->rank),SG_U32(c->degree),SG_U64(count),SG_U64(slice),SG_U64(r.fields.slice_bytes),SG_U64(r.word),SG_U64(c->timeout_ns));
        else
        {
            st = SparkTpMeshHardwareWait(c->stream,c->req,c->ctrl,SPARK_WEIGHTD_MESH_WAIT_SHIPPED,0u,0u,c->timeout_ns);
            if ( st == SPARK_GPU_SUCCESS )
                st = SparkTpMeshLaunchRsagStage(c->stream,SparkTpGrid3(SparkTpMeshCopyBlocks(slice,c->degree),c->degree,1u),c->band,c->slot_bytes,c->slots_per_rank,c->entry,c->ctrl,(uint16_t *)c->staging,s_elems,(const uint16_t *)local + begin,c->rank,count,slice,r.fields.slice_bytes,r.word);
        }
        if ( st != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return st;
    }
    if ( peer != 0u ) { r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL; r.fields.slice_bytes = 0u; }
    else r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_GATHER;
    uint64_t gbytes = (span * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
    st = SparkTpHwCompleteCombine(c,out,loc_e,begin,count,1u,first,span,0u,peer != 0u ? first : UINT64_MAX,UINT32_MAX,1u,
        peer != 0u ? 0u : first * sizeof(uint16_t),peer != 0u ? (gbytes != 0u ? gbytes : 8u) : count * sizeof(uint16_t),r.word,r.fields.peer_mask);
    if ( st != SPARK_GPU_SUCCESS ) return st;
    return SparkTpHwCompleteCombine(c,out,slice,begin,count,SPARK_TP_MESH_OPERATION_SLICE_GATHER,0u,count,begin + count == loc_e ? 1u : 0u,peer != 0u ? 0u : UINT64_MAX,c->rank,0u,0u,0u,0u,0u);
}

static inline SparkGpuError SparkTpHwPipelineRound(const SparkTpHwCtx *c,const uint8_t *local,void *out,uint64_t elems,uint32_t publish,uint32_t combine)
{
    const uint64_t width = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / sizeof(uint16_t),chunks = SparkTpMeshPipelineChunks(elems,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    SparkWeightdMeshRoute r = {0};
    uint64_t last_db = 0u,last_r = 0u;
    if ( c->slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || c->slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || chunks < 3u || (publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER && c->staging == 0) )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    r.fields.peer_mask = SparkTpPeerMask(c->degree,c->rank);
    if ( publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER ) r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    for ( uint64_t launch = 0u; launch < chunks + SPARK_WEIGHTD_MESH_PIPELINE_DEPTH; launch++ )
    {
        const uint64_t taken = SparkTpMeshPipelineTaken(launch,SPARK_WEIGHTD_MESH_PIPELINE_DEPTH);
        const uint32_t hp = launch < chunks ? 1u : 0u,hc = taken != SPARK_TP_MESH_PIPELINE_NONE ? 1u : 0u;
        if ( hp != 0u )
        {
            const uint64_t begin = launch * width,count = SparkTpMin64(elems - begin,width);
            const SparkTpGrid sg = publish == SPARK_TP_MESH_PIECE_PUBLISH_GATHER ? SparkTpGrid3(SparkTpMeshDirectBlocks(count,1u),1u,1u) : SparkTpGrid3(SparkTpMeshPieceBlocks(count,c->degree),c->degree,1u);
            r.fields.slice_bytes = publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER ? (count * sizeof(uint16_t) + 7u) & ~UINT64_C(7) : 0u;
            last_r = r.word; last_db = publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER ? r.fields.slice_bytes : count * sizeof(uint16_t);
            SparkGpuError st = SparkTpMeshLaunchPublishGate(c->stream,c->req,c->ctrl,SPARK_TP_MESH_SHIP_GUARD | (launch != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u),c->timeout_ns);
            if ( st != SPARK_GPU_SUCCESS ) return st;
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_piece_stage,1,sg.x,sg.y,sg.z,SPARK_TP_MESH_DIRECT_THREADS,c->stream,
                SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P((void *)c->entry),SG_P(c->ctrl),SG_P((uint16_t *)c->staging),SG_P((const uint16_t *)local + begin),SG_U64(elems),SG_U64(count),SG_U64(last_r),SG_U64(last_db),SG_U32(c->rank),SG_U32(publish),SG_U32(hc == 0u ? 1u : 0u));
            if ( st != SPARK_GPU_SUCCESS ) return st;
        }
        if ( hc != 0u )
        {
            const uint32_t alag = (uint32_t)((hp != 0u ? launch : chunks) - 1u - taken),clag = (uint32_t)((hp != 0u ? launch : chunks - 1u) - taken),clast = taken + 1u == chunks ? 1u : 0u;
            const uint64_t cb = taken * width,cc = SparkTpMin64(elems - cb,width);
            if ( hp == 0u && combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER )
            {
                SparkGpuError st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_piece_stream_gather,0,SparkTpMeshCopyBlocks(cc,c->degree),c->degree,1u,SPARK_TP_MESH_THREADS,c->stream,
                    SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_P((uint16_t *)out),SG_U64(elems),SG_U64(cb),SG_U64(cc),SG_U64(c->timeout_ns),SG_U32(c->rank),SG_U32(c->degree),SG_U32(clag),SG_U32(clast));
                if ( st != SPARK_GPU_SUCCESS ) return st;
            }
            else
            {
                const SparkTpGrid cg = combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER ? SparkTpGrid3(SparkTpMeshPieceBlocks(cc,c->degree),c->degree,1u) : SparkTpGrid3(SparkTpMeshDirectBlocks(cc,1u),1u,1u);
                SparkGpuError st = SparkTpMeshLaunchPieceArriveRing(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->entry,c->ctrl,c->rank,c->degree,c->timeout_ns,alag,hp,last_db,last_r);
                if ( st == SPARK_GPU_SUCCESS )
                    st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_piece_combine,1,cg.x,cg.y,cg.z,SPARK_TP_MESH_DIRECT_THREADS,c->stream,
                        SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_P((uint16_t *)out),SG_U64(elems),SG_U64(cb),SG_U64(cc),SG_U32(c->degree),SG_U32(combine),SG_U32(clag),SG_U32(clast));
                if ( st != SPARK_GPU_SUCCESS ) return st;
            }
        }
    }
    r.fields.slice_bytes = 0u; r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    SparkGpuError st = SparkTpMeshLaunchPublishSingle(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->entry,c->ctrl,c->rank,local,SPARK_TP_MESH_PIPELINE_MARKER_BYTES,0u,SPARK_TP_MESH_PIPELINE_MARKER_BYTES,r.word,1u,1u,c->req,SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_HALF,r.fields.peer_mask,c->timeout_ns);
    return st != SPARK_GPU_SUCCESS ? st : SparkTpMeshHardwareArrivalView(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->ctrl,c->rank,c->degree,c->timeout_ns,SPARK_TP_MESH_VIEW_HALF);
}

static inline SparkGpuError SparkTpHwPfPublish(const SparkTpHwCtx *c,const uint8_t *local,uint64_t total,uint64_t round,uint64_t chunks,uint32_t gather,uint32_t view)
{
    const uint64_t width = gather ? SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / sizeof(uint16_t) : SparkTpMeshPairFirstScatterWidth(SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    const uint64_t s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    uint64_t pbytes,gbytes;
    SparkWeightdMeshRoute r = {0};
    r.fields.peer_mask = SparkTpPeerMask(c->degree,c->rank); r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; r.fields.pair_first = 1u;
    SparkGpuError st = SparkTpMeshLaunchPublishGate(c->stream,c->req,c->ctrl,SPARK_TP_MESH_SHIP_GUARD | (round != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u),c->timeout_ns);
    if ( st != SPARK_GPU_SUCCESS ) return st;
    if ( !gather )
    {
        const uint64_t pair = round < chunks ? SparkTpMin64(total - round * width,width) : 0u;
        const uint64_t grp = round >= 2u ? SparkTpMin64(total - (round - 2u) * width,width) : 0u;
        if ( pair != 0u )
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_stage,0,SparkTpMeshCopyBlocks(pair,c->degree / 2u),c->degree / 2u,1u,SPARK_TP_MESH_THREADS,c->stream,
                SG_P(c->ctrl),SG_P((uint16_t *)c->staging),SG_U64(s_elems),SG_P((const uint16_t *)local + round * width),SG_U32(c->rank),SG_U64(total),SG_U64(pair));
        gbytes = grp * sizeof(float); pbytes = pair * sizeof(uint16_t);
    }
    else
    {
        const uint64_t grp = round < chunks ? SparkTpMin64(total - round * width,width) : round >= chunks + 2u ? 4u : 0u;
        const uint64_t pair = round >= 2u && round < chunks + 2u ? SparkTpMin64(total - (round - 2u) * width,width) : 0u;
        st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_gather_stage,0,SparkTpMeshCopyBlocks(width,c->degree),c->degree,1u,SPARK_TP_MESH_THREADS,c->stream,
            SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_P((uint16_t *)c->staging),SG_U64(s_elems),SG_P((const uint16_t *)local + (round < chunks ? round * width : 0u)),SG_P((const uint16_t *)local + (pair != 0u ? (round - 2u) * width : 0u)),SG_U32(c->rank),SG_U64(grp),SG_U64(pair),SG_U32(view));
        gbytes = grp * sizeof(uint16_t); pbytes = pair * sizeof(uint16_t);
    }
    if ( st != SPARK_GPU_SUCCESS ) return st;
    return SparkTpMeshLaunchPublishSingle(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->entry,c->ctrl,c->rank,local,0u,0u,SPARK_WEIGHTD_MESH_PAIR_FIRST_BYTES(gbytes,pbytes),r.word,1u,1u,c->req,SPARK_TP_MESH_PUBLISH_HALF | SPARK_TP_MESH_PUBLISH_ARRIVAL,r.fields.peer_mask,c->timeout_ns);
}

static inline SparkGpuError SparkTpHwPfRound(const SparkTpHwCtx *c,const uint8_t *local,void *out,uint64_t total,uint32_t gather)
{
    const uint64_t width = gather ? SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / sizeof(uint16_t) : SparkTpMeshPairFirstScatterWidth(SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    const uint64_t chunks = gather ? SparkTpMeshPipelineChunks(total,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) : SparkTpMeshPairFirstScatterChunks(total,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    const uint64_t rounds = chunks + (gather ? SPARK_TP_MESH_PAIR_FIRST_GATHER_EXTRA_ROUNDS : 2u);
    uint64_t published = 0u;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    if ( c->slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || c->slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || chunks < 3u || c->staging == 0 || c->degree < 4u || (c->degree & 1u) != 0u || (gather && total % 4u != 0u) )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    for ( published = 0u; published < SPARK_TP_MESH_PIPELINE_LEAD && st == SPARK_GPU_SUCCESS; published++ )
        st = SparkTpHwPfPublish(c,local,total,published,chunks,gather,0u);
    for ( uint64_t round = 0u; round < rounds && st == SPARK_GPU_SUCCESS; round++ )
    {
        uint64_t lag = published - 1u - round;
        uint32_t view = SPARK_TP_MESH_VIEW_HALF | (lag != 0u ? SPARK_TP_MESH_VIEW_LAG : 0u);
        if ( lag > 1u ) return SPARK_GPU_ERROR_INVALID_VALUE;
        st = SparkTpMeshHardwareArrivalView(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->ctrl,c->rank,c->degree,c->timeout_ns,view);
        if ( st == SPARK_GPU_SUCCESS && SparkTpMeshPipelineEarly(round,rounds) != SPARK_TP_MESH_PIPELINE_NONE )
        {
            st = SparkTpHwPfPublish(c,local,total,SparkTpMeshPipelineEarly(round,rounds),chunks,gather,view);
            published++; lag = published - 1u - round;
            view = SPARK_TP_MESH_VIEW_HALF | (lag != 0u ? SPARK_TP_MESH_VIEW_LAG : 0u);
        }
        if ( st == SPARK_GPU_SUCCESS && !gather )
        {
            if ( round < chunks )
            {
                const uint64_t cnt = SparkTpMin64(total - round * width,width);
                st = SparkTpMeshLaunchPublishGate(c->stream,c->req,c->ctrl,SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_SHIP_PRIOR,c->timeout_ns);
                if ( st == SPARK_GPU_SUCCESS )
                    st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_pair,0,SparkTpMeshCopyBlocks(cnt,c->degree / 2u),c->degree / 2u,1u,SPARK_TP_MESH_THREADS,c->stream,
                        SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_P((uint16_t *)c->staging),SG_U64(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t)),SG_P((const uint16_t *)local + round * width),SG_U32(c->rank),SG_U64(total),SG_U64(cnt),SG_U32(view));
            }
            if ( st == SPARK_GPU_SUCCESS && round >= 2u )
            {
                const uint64_t beg = (round - 2u) * width,cnt = SparkTpMin64(total - beg,width);
                st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_group,1,SparkTpMeshDirectBlocks(cnt,1u),1u,1u,SPARK_TP_MESH_DIRECT_THREADS,c->stream,
                    SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_U32(c->degree),SG_P((uint16_t *)out + beg),SG_U64(cnt),SG_U32(round + 1u == rounds ? 1u : 0u),SG_U32(c->rank),SG_U32(view));
            }
        }
        else if ( st == SPARK_GPU_SUCCESS )
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_gather,1,SparkTpMeshDirectBlocks(width,c->degree),c->degree,1u,SPARK_TP_MESH_DIRECT_THREADS,c->stream,
                SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_P((uint16_t *)out),SG_P((const uint16_t *)local),SG_U64(total),SG_U64(round),SG_U64(chunks),SG_U32(round + 1u == rounds ? 1u : 0u),SG_U32(c->rank),SG_U32(view));
        if ( st == SPARK_GPU_SUCCESS && SparkTpMeshPipelineLate(round,rounds) != SPARK_TP_MESH_PIPELINE_NONE )
            { st = SparkTpHwPfPublish(c,local,total,SparkTpMeshPipelineLate(round,rounds),chunks,gather,view); published++; }
    }
    return st != SPARK_GPU_SUCCESS ? st : published == rounds ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_INVALID_VALUE;
}

static inline SparkGpuError SparkTpHwScatterRound(const SparkTpHwCtx *c,const uint8_t *local,void *out,uint64_t elems,uint32_t sroutes)
{
    const uint64_t seg = elems / c->degree,cap = SparkTpMeshScatterCapacity(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES),s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    if ( (sroutes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u )
        return SparkTpMeshScatterPairFirst(elems,c->degree,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u ? SparkTpHwPfRound(c,local,out,seg,0u) : SPARK_GPU_ERROR_INVALID_VALUE;
    if ( SparkTpMeshScatterPipelined(elems,c->degree,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u )
        return SparkTpHwPipelineRound(c,local,out,seg,SPARK_TP_MESH_PIECE_PUBLISH_SCATTER,SPARK_TP_MESH_PIECE_COMBINE_SUM);
    SparkGpuError st = SPARK_GPU_SUCCESS;
    for ( uint64_t beg = 0u,cnt = 0u; beg < seg && st == SPARK_GPU_SUCCESS; beg += cnt )
    {
        cnt = SparkTpMin64(seg - beg,cap);
        if ( c->staging == 0 || cnt == 0u || cnt > s_elems || (cnt % 4u) != 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
        SparkWeightdMeshRoute r = {0};
        r.fields.peer_mask = SparkTpPeerMask(c->degree,c->rank); r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER; r.fields.slice_bytes = cnt * sizeof(uint16_t);
        st = SparkTpMeshLaunchPublishGate(c->stream,c->req,c->ctrl,SPARK_TP_MESH_SHIP_GUARD,c->timeout_ns);
        if ( st == SPARK_GPU_SUCCESS )
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_scatter_stage,1,SparkTpMeshCopyBlocks(cnt,c->degree),c->degree,1u,SPARK_TP_MESH_THREADS,c->stream,
                SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P((void *)c->entry),SG_P(c->ctrl),SG_P((uint16_t *)c->staging),SG_U64(s_elems),SG_P((const uint16_t *)local + beg),SG_U32(c->rank),SG_U64(seg),SG_U64(cnt),SG_U64(0ull),SG_U64(r.fields.slice_bytes),SG_U64(r.word));
        if ( st != SPARK_GPU_SUCCESS ) return st;
        if ( SparkTpMeshCombineFused(1u,cnt,cnt,c->degree) != 0u )
            st = SparkTpHwCompleteCombine(c,out,seg,beg,cnt,1u,0u,cnt,beg + cnt == seg ? 1u : 0u,0u,UINT32_MAX,0u,0u,0u,0u,0u);
        else
        {
            st = SparkTpMeshHardwareArrival(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->ctrl,c->rank,c->degree,c->timeout_ns);
            if ( st == SPARK_GPU_SUCCESS )
                st = SparkTpHwDirect128(c,1,SparkTpGrid3(SparkTpMeshDirectBlocks(cnt,1u),1u,1u),out,seg,beg,cnt,1u,0u,cnt,beg + cnt == seg ? 1u : 0u,0u,UINT32_MAX);
        }
    }
    return st;
}

static inline SparkGpuError SparkTpHwDirectRound(const SparkTpHwCtx *c,const uint8_t *local,void *out,uint64_t elems,uint32_t op,uint32_t sroutes)
{
    uint64_t loc_e = SparkTpMeshDirectLocalElements(elems,c->degree,op);
    SparkGpuError st = SPARK_GPU_SUCCESS;
    if ( op == SPARK_TP_MESH_OPERATION_ALL_GATHER && (sroutes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u )
        return SparkTpMeshGatherPairFirst(elems,c->degree,c->slot_bytes,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u ? SparkTpHwPfRound(c,local,out,loc_e,1u) : SPARK_GPU_ERROR_INVALID_VALUE;
    if ( op == SPARK_TP_MESH_OPERATION_ALL_GATHER && (sroutes & SPARK_TP_MESH_ROUTES_PAIR) != 0u )
    {
        uint64_t cap = SparkTpMeshDirectCapacity(c->slot_bytes,op);
        SparkWeightdMeshRoute r = {0};
        r.fields.peer_mask = SparkTpPeerMask(c->degree,c->rank); r.fields.pair = 1u;
        for ( uint64_t beg = 0u,cnt = 0u; beg < loc_e && st == SPARK_GPU_SUCCESS; beg += cnt )
        {
            cnt = SparkTpMin64(loc_e - beg,cap);
            st = SparkTpHwPublish(c,local + beg * sizeof(uint16_t),cnt * sizeof(uint16_t),0u,cnt * sizeof(uint16_t),r.word,SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL,r.fields.peer_mask);
            if ( st == SPARK_GPU_SUCCESS ) st = SparkTpMeshHardwareArrival(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->ctrl,c->rank,c->degree,c->timeout_ns);
            if ( st == SPARK_GPU_SUCCESS )
                st = SparkTpHwDirect128(c,1,SparkTpGrid3(SparkTpMeshDirectBlocks(cnt,2u),2u,1u),out,loc_e,beg,cnt,SPARK_TP_MESH_OPERATION_PAIR_GATHER,0u,cnt,beg + cnt == loc_e ? 1u : 0u,UINT64_MAX,UINT32_MAX);
        }
        return st;
    }
    if ( SparkTpMeshDirectPipelined(elems,c->degree,op,c->slot_bytes) != 0u )
        return SparkTpHwPipelineRound(c,local,out,loc_e,SPARK_TP_MESH_PIECE_PUBLISH_GATHER,SPARK_TP_MESH_PIECE_COMBINE_GATHER);
    uint32_t rsag = SparkTpMeshDirectPhasesPerChunk(elems,c->degree,op,sroutes) == 2u ? 1u : 0u;
    uint32_t peer = rsag != 0u && (sroutes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u;
    uint64_t cap = peer != 0u ? SparkTpMeshDirectPeerCapacity(c->degree,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) : SparkTpMeshDirectCapacity(c->slot_bytes,op);
    for ( uint64_t beg = 0u,cnt = 0u; beg < loc_e && st == SPARK_GPU_SUCCESS; beg += cnt )
    {
        cnt = SparkTpMin64(loc_e - beg,cap);
        st = rsag != 0u ? SparkTpHwRsagChunk(c,local,out,loc_e,beg,cnt,peer,SPARK_TP_MESH_STAGE_ALL) : SparkTpHwDirectChunk(c,local,out,loc_e,beg,cnt,op,SPARK_TP_MESH_STAGE_ALL);
    }
    return st;
}

static inline SparkGpuError SparkTpHwAllToAllRound(const SparkTpHwCtx *c,const uint8_t *local,void *out,void *scratch,uint64_t per_peer,uint32_t peer)
{
    SparkWeightdMeshRoute r = {0};
    SparkGpuError st = SPARK_GPU_SUCCESS;
    r.fields.peer_mask = SparkTpPeerMask(c->degree,c->rank);
    if ( peer != 0u )
    {
        uint64_t slice = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
        if ( c->staging == 0 || slice * sizeof(uint16_t) > c->slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES ) return SPARK_GPU_ERROR_INVALID_VALUE;
        if ( SparkTpMeshAllToAllPipelined(per_peer,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u )
            return SparkTpHwPipelineRound(c,local,out,per_peer,SPARK_TP_MESH_PIECE_PUBLISH_SCATTER,SPARK_TP_MESH_PIECE_COMBINE_GATHER);
        r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
        for ( uint64_t beg = 0u,cnt = 0u; beg < per_peer && st == SPARK_GPU_SUCCESS; beg += cnt )
        {
            cnt = SparkTpMin64(per_peer - beg,slice);
            r.fields.slice_bytes = (cnt * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
            st = SparkTpMeshHardwareWait(c->stream,c->req,c->ctrl,SPARK_WEIGHTD_MESH_WAIT_SHIPPED,0u,0u,c->timeout_ns);
            if ( st == SPARK_GPU_SUCCESS )
                st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_a2a_stage,1,SparkTpMeshCopyBlocks(cnt,c->degree),c->degree,1u,SPARK_TP_MESH_THREADS,c->stream,
                    SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P((void *)c->entry),SG_P(c->ctrl),SG_P((uint16_t *)c->staging),SG_U64(slice),SG_P((const uint16_t *)local),SG_U32(c->rank),SG_U64(per_peer),SG_U64(beg),SG_U64(cnt),SG_U64(0ull),SG_U64(0ull));
            if ( st == SPARK_GPU_SUCCESS )
                st = SparkTpMeshLaunchPublishSingle(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->entry,c->ctrl,c->rank,local,0u,0u,r.fields.slice_bytes,r.word,1u,1u,c->req,SPARK_TP_MESH_PUBLISH_ARRIVAL,r.fields.peer_mask,c->timeout_ns);
            if ( st == SPARK_GPU_SUCCESS ) st = SparkTpMeshHardwareArrival(c->stream,c->band,c->slot_bytes,c->slots_per_rank,c->ctrl,c->rank,c->degree,c->timeout_ns);
            if ( st == SPARK_GPU_SUCCESS )
                st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_alltoall,0,SparkTpMeshCopyBlocks(cnt,c->degree),c->degree,1u,SPARK_TP_MESH_THREADS,c->stream,
                    SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_U32(c->rank),SG_P((uint16_t *)out),SG_U64(per_peer),SG_U64(beg),SG_U64(cnt),SG_U64(0ull),SG_U32(beg + cnt == per_peer ? 1u : 0u));
        }
        return st;
    }
    uint64_t slice = SparkTpMeshAllToAllSliceElements(c->slot_bytes,c->degree);
    if ( slice == 0u || slice * sizeof(uint16_t) >= (1u << 24u) ) return SPARK_GPU_ERROR_INVALID_VALUE;
    r.fields.slice_bytes = slice * sizeof(uint16_t); r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_SCATTER;
    for ( uint64_t beg = 0u,cnt = 0u; beg < per_peer && st == SPARK_GPU_SUCCESS; beg += cnt )
    {
        cnt = SparkTpMin64(per_peer - beg,slice);
        uint64_t span = (uint64_t)c->degree * slice;
        st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_a2a_pack,0,(uint32_t)((slice + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS),c->degree,1u,SPARK_TP_MESH_THREADS,c->stream,
            SG_P((uint16_t *)scratch),SG_P((const uint16_t *)local),SG_U64(per_peer),SG_U64(beg),SG_U64(cnt),SG_U64(slice));
        if ( st == SPARK_GPU_SUCCESS )
            st = SparkTpHwPublish(c,scratch,span * sizeof(uint16_t),0u,span * sizeof(uint16_t),r.word,SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_REQUEST,r.fields.peer_mask);
        if ( st == SPARK_GPU_SUCCESS )
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_gate_op,1,1u,1u,1u,32u,c->stream,SG_U32(0u),SG_P(c->req),SG_P(c->ctrl),SG_U64(0ull),SG_U64(0ull),SG_U64(0ull),SG_U32(0u),SG_U64(0ull));
        if ( st == SPARK_GPU_SUCCESS )
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_alltoall,0,SparkTpMeshCopyBlocks(cnt,c->degree),c->degree,1u,SPARK_TP_MESH_THREADS,c->stream,
                SG_P(c->band),SG_U64(c->slot_bytes),SG_U64(c->slots_per_rank),SG_P(c->ctrl),SG_U32(c->rank),SG_P((uint16_t *)out),SG_U64(per_peer),SG_U64(beg),SG_U64(cnt),SG_U64(slice),SG_U32(beg + cnt == per_peer ? 1u : 0u));
    }
    return st;
}

#ifdef __cplusplus
extern "C" {
#endif

SparkGpuError SparkTpLaunchMeshHardware(SparkGpuStream stream,void *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile void *entry,void *gate,void *round_control,uint32_t rank,uint32_t degree,const void *local,void *output,void *scratch,uint64_t elements,uint32_t operation,uint32_t rounds,uint32_t logical_rows,uint32_t slice_routes,void *staging,uint64_t timeout_ns,uint32_t stage)
{
    if ( band == 0 || entry == 0 || gate == 0 || round_control == 0 || local == 0 || output == 0 || scratch == 0 || elements == 0u || rounds == 0u || logical_rows == 0u ||
         degree < 2u || degree > 16u || rank >= degree || operation > SPARK_TP_MESH_OPERATION_REDUCE_SCATTER || slot_bytes <= 16u || slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || timeout_ns == 0u ||
         (operation == 0u && (elements % degree != 0u || local == output)) || (operation == SPARK_TP_MESH_OPERATION_ALL_TO_ALL && (local == output || slice_routes == 0u)) ||
         (operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER && (local == output || (slice_routes & SPARK_TP_MESH_ROUTES_PEER) == 0u || elements % (4u * degree) != 0u || stage != SPARK_TP_MESH_STAGE_ALL)) ||
         ((slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u && staging == 0) )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    SparkTpHwCtx c = { stream,(uint8_t *)band,(uint8_t *)staging,slot_bytes,slots_per_rank,timeout_ns,(volatile uint64_t *)entry,(SparkWeightdMeshWaitRequest *)gate,(SparkTpMeshRoundControl *)round_control,rank,degree };
    if ( stage != SPARK_TP_MESH_STAGE_ALL )
    {
        if ( stage > SPARK_TP_MESH_STAGE_COMPLETE || SparkTpMeshDirectStaged(slot_bytes,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,degree,elements,operation,rounds,logical_rows,slice_routes) == 0u )
            return SPARK_GPU_ERROR_INVALID_VALUE;
        uint64_t loc_e = SparkTpMeshDirectLocalElements(elements,degree,operation);
        uint32_t rsag = SparkTpMeshDirectPhasesPerChunk(elements,degree,operation,slice_routes) == 2u ? 1u : 0u;
        return rsag != 0u ? SparkTpHwRsagChunk(&c,(const uint8_t *)local,output,loc_e,0u,loc_e,(slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u,stage)
            : SparkTpHwDirectChunk(&c,(const uint8_t *)local,output,loc_e,0u,loc_e,operation,stage);
    }
    if ( operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER || operation == SPARK_TP_MESH_OPERATION_ALL_TO_ALL )
    {
        for ( uint32_t r = 0u; r < rounds; r++ )
        {
            SparkGpuError st = operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER ? SparkTpHwScatterRound(&c,(const uint8_t *)local,output,elements,slice_routes)
                : SparkTpHwAllToAllRound(&c,(const uint8_t *)local,output,scratch,elements,(slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u);
            if ( st != SPARK_GPU_SUCCESS ) return st;
        }
        return SPARK_GPU_SUCCESS;
    }
    uint32_t levels = SparkTpMeshTreeLevels(degree),width = operation == 2u ? 8u : operation == 1u ? 4u : 2u;
    uint64_t cap = (slot_bytes - 16u) / width,per_rank = elements / degree;
    if ( cap == 0u || SparkTpMeshDirectCapacity(slot_bytes,operation) == 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
    for ( uint32_t round = 0u; round < rounds; round++ )
    {
        SparkGpuError st;
        if ( logical_rows == 1u ) { if ( (st = SparkTpHwDirectRound(&c,(const uint8_t *)local,output,elements,operation,slice_routes)) != SPARK_GPU_SUCCESS ) return st; continue; }
        for ( uint64_t beg = 0u; beg < elements; beg += cap )
        {
            uint64_t cnt = SparkTpMin64(elements - beg,cap);
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_tree_phase,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
                SG_U32(0u),SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(c.ctrl),SG_P(scratch),SG_P(local),SG_U64(per_rank),SG_U64(beg),SG_U64(cnt),SG_U32(operation),SG_U32(rank),SG_U32(2u * levels),SG_U32(0u));
            if ( st != SPARK_GPU_SUCCESS ) return st;
            for ( uint32_t phase = 0u; phase < 2u * levels; phase++ )
            {
                uint32_t rt = SparkTpMeshTreeRoute(rank,degree,phase),send = rt >> 16u,recv = rt & 0xffffu;
                if ( send != 0u )
                {
                    st = SparkTpMeshHardwareWait(stream,c.req,c.ctrl,SPARK_WEIGHTD_MESH_WAIT_SHIPPED,0u,0u,timeout_ns);
                    if ( st == SPARK_GPU_SUCCESS )
                        st = SparkTpMeshLaunchPublishSingle(stream,c.band,slot_bytes,slots_per_rank,c.entry,c.ctrl,rank,scratch,cnt * width,0u,cnt * width,1ull << (send - 1u),phase + 1u,0u,0,0u,0u,0u);
                }
                else if ( recv != 0u )
                {
                    st = SparkTpMeshHardwareWait(stream,c.req,c.ctrl,SPARK_WEIGHTD_MESH_WAIT_PEERS,1ull << (recv - 1u),phase + 1u,timeout_ns);
                    if ( st == SPARK_GPU_SUCCESS )
                        st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_tree_phase,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
                            SG_U32(1u),SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(c.ctrl),SG_P(scratch),SG_P(0),SG_U64(0ull),SG_U64(0ull),SG_U64(cnt),SG_U32(operation),SG_U32(recv - 1u),SG_U32(phase),SG_U32(levels));
                }
                if ( st != SPARK_GPU_SUCCESS ) return st;
            }
            st = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_tree_phase,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
                SG_U32(2u),SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(c.ctrl),SG_P(scratch),SG_P(output),SG_U64(0ull),SG_U64(beg),SG_U64(cnt),SG_U32(operation),SG_U32(2u * levels),SG_U32(beg + cnt == elements ? 1u : 0u),SG_U32(0u));
            if ( st != SPARK_GPU_SUCCESS ) return st;
        }
    }
    return SPARK_GPU_SUCCESS;
}

void SparkTpDeviceCollectiveRegisterLaunchers(const SparkTpMeshLaunchers *launchers) __attribute__((weak));

#ifdef __cplusplus
}
#endif

static const SparkTpMeshLaunchers SparkTpMeshKernelLaunchers = {
    SPARK_TP_MESH_LAUNCHERS_ABI_VERSION, (uint32_t)sizeof(SparkTpMeshLaunchers),
    (SparkTpMeshCopyDownFunction)SparkTpLaunchMeshCopyDown, (SparkTpMeshPublishFunction)SparkTpLaunchMeshPublish,
    (SparkTpMeshTreeFunction)SparkTpLaunchMeshTree, (SparkTpMeshHardwarePrepareFunction)SparkTpMeshHardwarePrepare,
    (SparkTpMeshHardwareFunction)SparkTpLaunchMeshHardware, (SparkTpMeshSeqPadFunction)SparkTpLaunchMeshSeqPad,
    (SparkTpMeshGuardFunction)SparkTpLaunchMeshGuard, (SparkTpMeshWaitFunction)SparkTpLaunchMeshWait,
    (SparkTpMeshRoundLoopFunction)SparkTpLaunchMeshRoundLoop
};

__attribute__((constructor)) static void SparkTpMeshKernelLaunchersInstall(void)
{ if ( SparkTpDeviceCollectiveRegisterLaunchers != 0 ) SparkTpDeviceCollectiveRegisterLaunchers(&SparkTpMeshKernelLaunchers); }
