#pragma once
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
__attribute__((used)) static const char SparkTpMeshKernelsBuildMarkerHost[] =
    SPARK_TP_MESH_KERNELS_MARKER;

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

typedef char SparkTpMeshRoundControlLayoutCheck[
    sizeof(SparkTpMeshRoundControl) == SPARK_TP_MESH_ROUND_CONTROL_BYTES ? 1 : -1];

typedef struct SparkTpGrid { uint32_t x,y,z; } SparkTpGrid;

static inline SparkTpGrid SparkTpGrid3(uint32_t x,uint32_t y,uint32_t z)
{
    SparkTpGrid g;
    g.x = x; g.y = y; g.z = z;
    return g;
}

static inline uint32_t SparkTpMeshMultiprocessors(void)
{
    static int multiprocessors = 0;
    int device = 0,count = 0;
    if ( multiprocessors == 0 && SparkGpuGetDevice(&device) == SPARK_GPU_SUCCESS &&
         SparkGpuDeviceGetAttribute(&count,SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT,device) == SPARK_GPU_SUCCESS && count > 0 )
        multiprocessors = count;
    return multiprocessors > 0 ? (uint32_t)multiprocessors : 1u;
}

static inline uint32_t SparkTpMeshDirectBlocks(uint64_t elements,uint32_t peers)
{
    uint64_t needed = (elements / 8u + SPARK_TP_MESH_DIRECT_THREADS - 1u) / SPARK_TP_MESH_DIRECT_THREADS;
    uint64_t limit = SPARK_TP_MESH_PIECE_RESIDENCY * SparkTpMeshMultiprocessors() / (peers != 0u ? peers : 1u);
    limit = limit != 0u ? limit : 1u;
    return (uint32_t)(needed == 0u ? 1u : needed < limit ? needed : limit);
}

static inline uint32_t SparkTpMeshPieceBlocks(uint64_t elements,uint32_t peers) { return SparkTpMeshDirectBlocks(elements,peers); }

static inline uint32_t SparkTpMeshCopyBlocks(uint64_t elements,uint32_t peers)
{
    uint64_t needed = (elements + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS;
    uint64_t limit = SPARK_TP_MESH_COPY_BLOCKS / (peers != 0u ? peers : 1u);
    limit = limit != 0u ? limit : 1u;
    return (uint32_t)(needed == 0u ? 1u : needed < limit ? needed : limit);
}

static inline uint32_t SparkTpMeshCombineFused(uint32_t operation,uint64_t count,uint64_t span,uint32_t degree)
{
    if ( operation == SPARK_TP_MESH_OPERATION_ALL_GATHER || operation == SPARK_TP_MESH_OPERATION_SLICE_GATHER )
        return (operation == SPARK_TP_MESH_OPERATION_ALL_GATHER ? count * degree : count) <= SPARK_TP_MESH_FUSED_GATHER_ELEMENTS ? 1u : 0u;
    return span <= SPARK_TP_MESH_EARLY_ELEMENTS ? 1u : 0u;
}

static inline SparkTpGrid SparkTpMeshFusedGrid(uint32_t operation,uint64_t span,uint32_t degree)
{
    if ( operation == SPARK_TP_MESH_OPERATION_ALL_GATHER || operation == SPARK_TP_MESH_OPERATION_SLICE_GATHER )
    {
        uint32_t limit = span > 32768u ? 8u : SPARK_TP_MESH_EARLY_BLOCKS;
        return SparkTpGrid3(1u,degree < limit ? degree : limit,1u);
    }
    uint64_t needed = (span / 8u + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS;
    return SparkTpGrid3((uint32_t)(needed == 0u ? 1u : needed < SPARK_TP_MESH_EARLY_BLOCKS ? needed : SPARK_TP_MESH_EARLY_BLOCKS),1u,1u);
}

typedef struct SparkTpRankSources
{
    const void *pointer[16u];
} SparkTpRankSources;

#ifdef __cplusplus
extern "C" {
#endif

SparkGpuError SparkTpLaunchMeshTree(SparkGpuStream stream,
    void *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile void *entry,
    const volatile void *shipped,const volatile void *cancel,void *round_control,
    uint32_t rank,uint32_t degree,const void *local,void *output,void *scratch,
    uint64_t elements,uint32_t operation,uint32_t rounds,uint64_t timeout_ns)
{
    uint32_t levels = SparkTpMeshTreeLevels(degree);
    uint32_t width = operation == 2u ? 8u : operation == 1u ? 4u : 2u;
    uint64_t capacity = (slot_bytes - 16u) / width;
    uint64_t per_rank = degree != 0u ? elements / degree : elements;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_tree,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P((void *)shipped),SG_P((void *)cancel), SG_P(round_control),SG_U32(rank),SG_U32(degree),SG_P(local),SG_P(output),SG_P(scratch), SG_U64(elements),SG_U64(per_rank),SG_U64(capacity),SG_U32(levels),SG_U32(operation),SG_U32(rounds),SG_U64(timeout_ns));
}

SparkGpuError SparkTpLaunchMeshRoundLoop(SparkGpuStream stream,
    volatile void *band_base,uint64_t slot_bytes,uint64_t slots_per_rank,
    volatile void *entry,void *shipped_cell,volatile void *cancel_cell,
    void *round_control,uint32_t rank,uint32_t degree,
    const void *local_device,void *full_device,uint64_t bytes)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_round_loop,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
        SG_P((void *)band_base),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(shipped_cell),SG_P((void *)cancel_cell), SG_P(round_control),SG_U32(rank),SG_U32(degree),SG_P(local_device),SG_P(full_device),SG_U64(bytes));
}

SparkGpuError SparkTpLaunchSumRanksF32(SparkGpuStream stream,
    void *destination,const void *const *sources,uint32_t source_count,
    uint32_t element_count)
{
    SparkTpRankSources by_value = {{0}};
    if ( destination == 0 || sources == 0 || source_count == 0u ||
         source_count > 16u || element_count == 0u )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    for ( uint32_t index = 0u; index < source_count; index++ )
        by_value.pointer[index] = sources[index];
    uint32_t pairs = (element_count + 1u) / 2u;
    uint32_t rows = (pairs + 255u) / 256u;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_sum_ranks_f32,0,rows < 1u ? 1u : rows,1u,1u,256u,stream,
        SG_P(destination),SG_V(by_value),SG_U32(source_count),SG_U32(pairs));
}

SparkGpuError SparkTpLaunchGatherRanks(SparkGpuStream stream,
    void *destination,const void *const *sources,uint32_t source_count,
    uint32_t elements_per_rank)
{
    SparkTpRankSources by_value = {{0}};
    if ( destination == 0 || sources == 0 || source_count == 0u ||
         source_count > 16u || elements_per_rank == 0u )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    for ( uint32_t index = 0u; index < source_count; index++ )
    {
        if ( sources[index] == 0 )
            return SPARK_GPU_ERROR_INVALID_VALUE;
        by_value.pointer[index] = sources[index];
    }
    uint32_t bx = (elements_per_rank + 255u) / 256u;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_runner_gather_stripes_bf16,0,bx,source_count,1u,256u,stream,
        SG_V(by_value),SG_P(destination),SG_U32(source_count),SG_U32(elements_per_rank));
}

SparkGpuError SparkTpLaunchAccumAdd(SparkGpuStream stream,void *destination_bf16,const void *source_bf16,uint32_t row_count,uint32_t width)
{
    if ( destination_bf16 == 0 || source_bf16 == 0 || row_count == 0u || width == 0u || (width & 1u) != 0u )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    uint64_t total = (uint64_t)row_count * width;
    if ( total > UINT32_MAX )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    uint32_t elems = (uint32_t)total;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_combine_pair_bf16,0,(elems + 255u) / 256u,1u,1u,256u,stream,
        SG_P(source_bf16),SG_P(destination_bf16),SG_U32(elems));
}

SparkGpuError SparkTpLaunchAccumU64Max(SparkGpuStream stream,uint64_t *destination,const uint64_t *source,uint32_t element_count)
{
    if ( destination == 0 || source == 0 || element_count == 0u )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_combine_u64_max,0,(element_count + 255u) / 256u,1u,1u,256u,stream,
        SG_P(source),SG_P(destination),SG_U32(element_count));
}

SparkGpuError SparkTpLaunchMeshGuard(SparkGpuStream stream,volatile void *error_word,void *output)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_ctl_op,0,1u,1u,1u,32u,stream,
        SG_U32(2u),SG_P(output),SG_P(0),SG_P(0),SG_P(0),SG_U64(0ull),SG_U64(0ull),SG_U64(0ull),SG_P(0),SG_P((void *)error_word),SG_U32(0u));
}

SparkGpuError SparkTpLaunchMeshCopyDown(
    SparkGpuStream stream,void *destination,const void *source,
    uint64_t bytes,const volatile void *shipped,void *round_control,
    const volatile void *cancel,uint64_t timeout_ns)
{
    uint64_t quads = bytes / 8u + 1u;
    if ( destination == 0 || source == 0 || bytes == 0u || shipped == 0 ||
         round_control == 0 || cancel == 0 || timeout_ns == 0u )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_copy_down,0,(uint32_t)((quads + 255u) / 256u),1u,1u,256u,stream,
        SG_P(destination),SG_P(source),SG_U64(bytes),SG_P((void *)shipped),SG_P(round_control),SG_P((void *)cancel),SG_U64(timeout_ns));
}

SparkGpuError SparkTpLaunchMeshPublish(SparkGpuStream stream,
    volatile void *entry,void *seq_cell,const void *epoch_cell,
    void *round_seq,uint64_t bytes,
    uint64_t slot_index,uint64_t slots_per_rank,volatile void *slot_tail,
    void *error_word,uint32_t peer_mask)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_ctl_op,0,1u,1u,1u,32u,stream,
        SG_U32(0u),SG_P((void *)entry),SG_P(seq_cell),SG_P(epoch_cell),SG_P(round_seq), SG_U64(bytes),SG_U64(slot_index),SG_U64(slots_per_rank),SG_P((void *)slot_tail),SG_P(error_word),SG_U32(peer_mask));
}

SparkGpuError SparkTpLaunchMeshSeqPad(SparkGpuStream stream,void *seq_cell)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_ctl_op,0,1u,1u,1u,32u,stream,
        SG_U32(1u),SG_P(0),SG_P(seq_cell),SG_P(0),SG_P(0),SG_U64(0ull),SG_U64(0ull),SG_U64(0ull),SG_P(0),SG_P(0),SG_U32(0u));
}

SparkGpuError SparkTpLaunchMeshWait(SparkGpuStream stream,
    volatile void *band_base,uint64_t slot_bytes,const void *round_seq,
    uint64_t slots_per_rank,uint32_t rank,uint32_t degree,
    void *error_word,unsigned long long deadline_ns,void *diag_word,
    volatile void *cancel_cell,const void *cancel_expected,
    void *arrival_ring)
{
    uint64_t spin_cap = deadline_ns / 200ull;
    if ( spin_cap < 1000000ull )
        spin_cap = 1000000ull;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_mesh_wait,0,1u,1u,1u,32u,stream,
        SG_P((void *)band_base),SG_U64(slot_bytes),SG_P(round_seq),SG_U64(slots_per_rank),SG_U32(rank),SG_U32(degree), SG_P(error_word),SG_U64((uint64_t)deadline_ns),SG_U64(spin_cap),SG_P(diag_word),SG_P((void *)cancel_cell),SG_P(cancel_expected),SG_P(arrival_ring));
}

#ifdef __cplusplus
}
#endif

static inline SparkGpuError SparkTpMeshLaunchPublishGate(SparkGpuStream stream,
    SparkWeightdMeshWaitRequest *gate,SparkTpMeshRoundControl *control,uint32_t mode,uint64_t timeout_ns)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_gate_op,0,1u,1u,1u,32u,stream,
        SG_U32(2u),SG_P(gate),SG_P(control),SG_U64(0ull),SG_U64(0ull),SG_U64(0ull),SG_U32(mode),SG_U64(timeout_ns));
}

static inline SparkGpuError SparkTpMeshLaunchPublishSingle(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkTpMeshRoundControl *control,uint32_t rank,const void *source,uint64_t bytes,
    uint64_t offset,uint64_t doorbell_bytes,uint64_t route,uint32_t phase_offset,uint32_t advance,
    SparkWeightdMeshWaitRequest *gate,uint32_t mode,uint64_t peer_mask,uint64_t timeout_ns)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_publish,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control),SG_U32(rank), SG_P(source),SG_U64(bytes),SG_U64(offset),SG_U64(doorbell_bytes),SG_U64(route),SG_U32(phase_offset), SG_U32(advance),SG_P(gate),SG_U32(mode),SG_U64(peer_mask),SG_U64(timeout_ns));
}

static inline SparkGpuError SparkTpMeshLaunchRsagStage(SparkGpuStream stream,SparkTpGrid grid,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkTpMeshRoundControl *control,uint16_t *staging,uint64_t staging_slot_elements,
    const uint16_t *local,uint32_t rank,uint64_t count,uint64_t slice,uint64_t doorbell_bytes,uint64_t route)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_rsag_stage,1,grid.x,grid.y,grid.z,SPARK_TP_MESH_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control),SG_P(staging), SG_U64(staging_slot_elements),SG_P(local),SG_U32(rank),SG_U64(count),SG_U64(slice),SG_U64(0ull), SG_U64(doorbell_bytes),SG_U64(route));
}

static inline SparkGpuError SparkTpMeshLaunchPieceArriveRing(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,
    SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,uint64_t timeout_ns,
    uint32_t arrive_lag,uint32_t ring_publish,uint64_t doorbell_bytes,uint64_t route)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_piece_arrive_ring,0,1u,1u,1u,32u,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control), SG_U32(rank),SG_U32(degree),SG_U64(timeout_ns),SG_U32(arrive_lag),SG_U32(ring_publish), SG_U64(doorbell_bytes),SG_U64(route));
}

static inline SparkGpuError SparkTpMeshHardwarePublish(SparkGpuStream stream,
    uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,
    volatile uint64_t *entry,SparkTpMeshRoundControl *control,uint32_t rank,
    const void *source,uint64_t bytes,uint64_t offset,uint64_t doorbell_bytes,uint64_t route,
    SparkWeightdMeshWaitRequest *gate,uint32_t mode,uint64_t peer_mask,uint64_t timeout_ns)
{
    if ( bytes < SPARK_TP_MESH_WIDE_PUBLISH_BYTES )
        return SparkTpMeshLaunchPublishSingle(stream,band,slot_bytes,slots_per_rank,entry,control,rank,source,bytes,offset,
            doorbell_bytes,route,1u,1u,gate,mode,peer_mask,timeout_ns);
    if ( (mode & (SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD)) != 0u )
    {
        SparkGpuError status = SparkTpMeshLaunchPublishGate(stream,gate,control,mode,timeout_ns);
        if ( status != SPARK_GPU_SUCCESS )
            return status;
    }
    uint64_t blocks = (bytes + SPARK_TP_MESH_WIDE_PUBLISH_UNIT - 1u) / SPARK_TP_MESH_WIDE_PUBLISH_UNIT;
    blocks = blocks < SPARK_TP_MESH_COPY_BLOCKS ? blocks : SPARK_TP_MESH_COPY_BLOCKS;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_publish_wide,0,(uint32_t)blocks,1u,1u,SPARK_TP_MESH_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control),SG_U32(rank), SG_P(source),SG_U64(bytes),SG_U64(offset),SG_U64(doorbell_bytes),SG_U64(route),SG_U32(1u),SG_U32(1u), SG_P(gate),SG_U32(mode & (SPARK_TP_MESH_PUBLISH_REQUEST | SPARK_TP_MESH_PUBLISH_ARRIVAL | SPARK_TP_MESH_PUBLISH_HALF)), SG_U64(peer_mask),SG_U64(timeout_ns));
}

#ifdef __cplusplus
extern "C"
#endif
SparkGpuError SparkTpMeshHardwarePrepare(void *host,void **device_out)
{
    if ( host == 0 || device_out == 0 ) return SPARK_GPU_ERROR_INVALID_VALUE;
    *device_out = 0;
    SparkGpuError status = SparkGpuHostGetDevicePointer(device_out,host,0u);
    if ( status == SPARK_GPU_SUCCESS )
        return status;
    {
        int device = 0,pageable = 0,host_tables = 0;
        if ( SparkGpuGetDevice(&device) != SPARK_GPU_SUCCESS ||
             SparkGpuDeviceGetAttribute(&pageable,SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,device) != SPARK_GPU_SUCCESS ||
             SparkGpuDeviceGetAttribute(&host_tables,SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,device) != SPARK_GPU_SUCCESS ||
             pageable != 1 || host_tables != 1 )
        {
            fprintf(stderr,"MESH-DEVICE-ALIAS-FAIL ptr=%p cuda=%d (%s) pageable_access=%d host_page_tables=%d\n",
                host,(int)status,SparkGpuGetErrorString(status),pageable,host_tables);
            return status;
        }
    }
    (void)SparkGpuGetLastError();
    fprintf(stderr,"MESH-DEVICE-ALIAS-IDENTITY ptr=%p cuda=%d (%s) coherent-host-path pageable_access=1 host_page_tables=1\n",
        host,(int)status,SparkGpuGetErrorString(status));
    *device_out = host;
    return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError SparkTpMeshHardwarePeerGuard(SparkGpuStream stream,SparkWeightdMeshWaitRequest *gate,SparkTpMeshRoundControl *control)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_gate_op,0,1u,1u,1u,32u,stream,
        SG_U32(0u),SG_P(gate),SG_P(control),SG_U64(0ull),SG_U64(0ull),SG_U64(0ull),SG_U32(0u),SG_U64(0ull));
}

static inline SparkGpuError SparkTpMeshHardwareArrivalView(SparkGpuStream stream,const uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,uint64_t timeout_ns,uint32_t view)
{
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_arrival,0,1u,1u,1u,64u,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(rank),SG_U32(degree), SG_U64(timeout_ns),SG_P(prefetch),SG_U32(resume),SG_U32(view));
}

static inline SparkGpuError SparkTpMeshHardwareArrival(SparkGpuStream stream,const uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,uint64_t timeout_ns)
{
    return SparkTpMeshHardwareArrivalView(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,0u);
}

static inline SparkGpuError SparkTpMeshHardwareWait(SparkGpuStream stream,
    SparkWeightdMeshWaitRequest *gate,SparkTpMeshRoundControl *control,
    uint64_t kind,uint64_t peer_mask,uint64_t phase_offset,uint64_t timeout_ns)
{
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_gate_op,0,1u,1u,1u,32u,stream,
        SG_U32(1u),SG_P(gate),SG_P(control),SG_U64(kind),SG_U64(peer_mask),SG_U64(phase_offset),SG_U32(0u),SG_U64(timeout_ns));
}

static inline SparkGpuError SparkTpMeshHardwareExchange(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,const uint8_t *source,uint64_t bytes,uint64_t offset,uint64_t doorbell_bytes,SparkWeightdMeshRoute route,uint64_t timeout_ns)
{
    SparkGpuError status = SparkTpMeshHardwarePublish(stream,band,slot_bytes,slots_per_rank,entry,control,rank,source,bytes,offset,doorbell_bytes,route.word,
        request,SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | SPARK_TP_MESH_PUBLISH_REQUEST,route.fields.peer_mask,timeout_ns);
    return status == SPARK_GPU_SUCCESS ? SparkTpMeshHardwarePeerGuard(stream,request,control) : status;
}

static inline SparkGpuError SparkTpMeshHardwareCombinePacked(SparkGpuStream stream,const uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,void *output,uint64_t local_elements,uint64_t begin,uint64_t count,uint32_t operation,uint64_t first,uint64_t span,uint32_t last,uint64_t packed_first,uint32_t skip_peer)
{
    SparkTpGrid grid;
    if ( (operation == SPARK_TP_MESH_OPERATION_ALL_GATHER ? count * degree : count) <= SPARK_TP_MESH_SMALL_MESSAGE_ELEMENTS )
    {
        grid = operation == SPARK_TP_MESH_OPERATION_ALL_GATHER ? SparkTpGrid3(SparkTpMeshCopyBlocks(count,degree),degree,1u) :
            operation == SPARK_TP_MESH_OPERATION_SLICE_GATHER ? SparkTpGrid3(SparkTpMeshCopyBlocks(local_elements,degree),degree,1u) :
            SparkTpGrid3(SparkTpMeshCopyBlocks(span,1u),1u,1u);
        return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_direct_256,1,grid.x,grid.y,grid.z,SPARK_TP_MESH_THREADS,stream,
            SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(degree),SG_P(output), SG_U64(local_elements),SG_U64(begin),SG_U64(count),SG_U32(operation),SG_U64(first),SG_U64(span), SG_U32(last),SG_U64(packed_first),SG_U32(skip_peer),SG_U32(rank));
    }
    uint64_t work = operation == SPARK_TP_MESH_OPERATION_ALL_GATHER ? count * degree :
        operation == SPARK_TP_MESH_OPERATION_SLICE_GATHER ? local_elements * degree : span;
    grid = operation == SPARK_TP_MESH_OPERATION_ALL_GATHER ? SparkTpGrid3(SparkTpMeshDirectBlocks(count,degree),degree,1u) :
        operation == SPARK_TP_MESH_OPERATION_SLICE_GATHER ? SparkTpGrid3(SparkTpMeshDirectBlocks(local_elements,degree),degree,1u) :
        SparkTpGrid3(SparkTpMeshDirectBlocks(span,1u),1u,1u);
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_direct_128,work <= SPARK_TP_MESH_DEPENDENT_ELEMENTS ? 1 : 0,grid.x,grid.y,grid.z,SPARK_TP_MESH_DIRECT_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(degree),SG_P(output), SG_U64(local_elements),SG_U64(begin),SG_U64(count),SG_U32(operation),SG_U64(first),SG_U64(span), SG_U32(last),SG_U64(packed_first),SG_U32(skip_peer),SG_U32(rank));
}

static inline SparkGpuError SparkTpMeshHardwareCompleteCombine(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,
    SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,uint64_t timeout_ns,void *output,
    uint64_t local_elements,uint64_t begin,uint64_t count,uint32_t operation,uint64_t first,uint64_t span,
    uint32_t last,uint64_t packed_first,uint32_t skip_peer,
    volatile uint64_t *next_entry,SparkWeightdMeshWaitRequest *next_gate,
    uint64_t next_offset,uint64_t next_doorbell_bytes,uint64_t next_route,uint64_t next_peer_mask)
{
    SparkGpuError status;
    if ( SparkTpMeshCombineFused(operation,count,span,degree) != 0u )
    {
        uint32_t resume = 0u;
        LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(stream,&resume);
        SparkTpGrid fg = SparkTpMeshFusedGrid(operation,span,degree);
        return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_fused_direct,1,fg.x,fg.y,fg.z,SPARK_TP_MESH_THREADS,stream,
            SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(rank),SG_U32(degree), SG_U64(timeout_ns),SG_P(prefetch),SG_U32(resume),SG_P(output),SG_U64(local_elements),SG_U64(begin), SG_U64(count),SG_U32(operation),SG_U64(first),SG_U64(span),SG_U32(last),SG_U64(packed_first),SG_U32(skip_peer), SG_P((void *)next_entry),SG_P(next_gate),SG_U64(next_offset),SG_U64(next_doorbell_bytes),SG_U64(next_route));
    }
    status = SparkTpMeshHardwareArrival(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns);
    if ( status == SPARK_GPU_SUCCESS )
        status = SparkTpMeshHardwareCombinePacked(stream,band,slot_bytes,slots_per_rank,control,rank,degree,output,local_elements,begin,count,operation,first,span,last,packed_first,skip_peer);
    if ( status == SPARK_GPU_SUCCESS && next_entry != 0 )
        status = SparkTpMeshHardwarePublish(stream,band,slot_bytes,slots_per_rank,next_entry,control,rank,(const uint8_t *)output + (begin + first) * sizeof(uint16_t),
            span * sizeof(uint16_t),next_offset,next_doorbell_bytes,next_route,next_gate,
            SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL,next_peer_mask,timeout_ns);
    return status;
}

static inline SparkGpuError SparkTpMeshHardwareDirectChunk(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint64_t local_elements,uint64_t begin,uint64_t count,uint32_t operation,uint64_t timeout_ns,uint32_t stage)
{
    SparkWeightdMeshRoute route = {0};
    uint32_t width = operation == 2u ? 8u : 2u;
    uint64_t span = operation == 0u ? count * degree : count;
    SparkGpuError status = SPARK_GPU_SUCCESS;
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
        status = SparkTpMeshHardwarePublish(stream,band,slot_bytes,slots_per_rank,entry,control,rank,local + begin * width,count * width,0u,count * width,route.word,
            request,SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL,route.fields.peer_mask,timeout_ns);
    if ( status != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return status;
    return SparkTpMeshHardwareCompleteCombine(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,output,
        local_elements,begin,count,operation,0u,span,begin + count == local_elements ? 1u : 0u,UINT64_MAX,UINT32_MAX,0,0,0u,0u,0u,0u);
}

static inline SparkGpuError SparkTpMeshHardwarePairChunk(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint64_t local_elements,uint64_t begin,uint64_t count,uint64_t timeout_ns)
{
    SparkWeightdMeshRoute route = {0};
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.pair = 1u;
    SparkGpuError status = SparkTpMeshHardwarePublish(stream,band,slot_bytes,slots_per_rank,entry,control,rank,local + begin * sizeof(uint16_t),count * sizeof(uint16_t),0u,
        count * sizeof(uint16_t),route.word,request,SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL,route.fields.peer_mask,timeout_ns);
    if ( status == SPARK_GPU_SUCCESS )
        status = SparkTpMeshHardwareArrival(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_direct_128,0,SparkTpMeshDirectBlocks(count,2u),2u,1u,SPARK_TP_MESH_DIRECT_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(degree),SG_P(output), SG_U64(local_elements),SG_U64(begin),SG_U64(count),SG_U32((uint32_t)SPARK_TP_MESH_OPERATION_PAIR_GATHER), SG_U64(0ull),SG_U64(count),SG_U32(begin + count == local_elements ? 1u : 0u),SG_U64(UINT64_MAX),SG_U32(UINT32_MAX),SG_U32(rank));
}

static inline SparkGpuError SparkTpMeshHardwareRsagChunk(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint64_t local_elements,uint64_t begin,uint64_t count,uint64_t timeout_ns,uint32_t stage)
{
    SparkWeightdMeshRoute route = {0};
    uint64_t slice = SparkTpMeshRsagSlice(count,degree);
    uint64_t first = (uint64_t)rank * slice < count ? (uint64_t)rank * slice : count;
    uint64_t span = count - first < slice ? count - first : slice;
    SparkGpuError status = SPARK_GPU_SUCCESS;
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.slice_bytes = slice * sizeof(uint16_t);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_SCATTER;
    if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
        status = SparkTpMeshHardwarePublish(stream,band,slot_bytes,slots_per_rank,entry,control,rank,local + begin * sizeof(uint16_t),count * sizeof(uint16_t),0u,count * sizeof(uint16_t),route.word,
            request,SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL,route.fields.peer_mask,timeout_ns);
    if ( status != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return status;
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_GATHER;
    status = SparkTpMeshHardwareCompleteCombine(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,output,local_elements,begin,count,1u,first,span,0u,UINT64_MAX,UINT32_MAX,
        entry,request,first * sizeof(uint16_t),count * sizeof(uint16_t),route.word,route.fields.peer_mask);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    return SparkTpMeshHardwareCompleteCombine(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,output,slice,begin,count,SPARK_TP_MESH_OPERATION_SLICE_GATHER,0u,count,begin + count == local_elements ? 1u : 0u,UINT64_MAX,rank,0,0,0u,0u,0u,0u);
}

static inline SparkGpuError SparkTpMeshHardwarePeerRsagChunk(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint8_t *staging,uint64_t local_elements,uint64_t begin,uint64_t count,uint64_t timeout_ns,uint32_t stage)
{
    SparkWeightdMeshRoute route = {0};
    uint64_t slice = SparkTpMeshRsagSlice(count,degree),staging_slot_elements = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    SparkGpuError status = SPARK_GPU_SUCCESS;
    if ( staging == 0 || slice > staging_slot_elements ) return SPARK_GPU_ERROR_INVALID_VALUE;
    uint64_t first = (uint64_t)rank * slice < count ? (uint64_t)rank * slice : count;
    uint64_t span = count - first < slice ? count - first : slice;
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    route.fields.slice_bytes = slice * sizeof(uint16_t);
    if ( stage != SPARK_TP_MESH_STAGE_COMPLETE )
    {
        if ( count <= SPARK_TP_MESH_FUSED_STAGE_ELEMENTS )
            status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_rsag_stage_publish,0,1u,1u,1u,512u,stream,
                SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(request),SG_P(control), SG_P((uint16_t *)staging),SG_U64(staging_slot_elements),SG_P((const uint16_t *)local + begin), SG_U32(rank),SG_U32(degree),SG_U64(count),SG_U64(slice),SG_U64(route.fields.slice_bytes), SG_U64(route.word),SG_U64(timeout_ns));
        else
        {
            status = SparkTpMeshHardwareWait(stream,request,control,SPARK_WEIGHTD_MESH_WAIT_SHIPPED,0u,0u,timeout_ns);
            if ( status == SPARK_GPU_SUCCESS )
                status = SparkTpMeshLaunchRsagStage(stream,SparkTpGrid3(SparkTpMeshCopyBlocks(slice,degree),degree,1u),
                    band,slot_bytes,slots_per_rank,entry,control,(uint16_t *)staging,staging_slot_elements,
                    (const uint16_t *)local + begin,rank,count,slice,route.fields.slice_bytes,route.word);
        }
        if ( status != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH ) return status;
    }
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    route.fields.slice_bytes = 0u;
    uint64_t gather_bytes = (span * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
    status = SparkTpMeshHardwareCompleteCombine(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,output,local_elements,begin,count,1u,first,span,0u,first,UINT32_MAX,
        entry,request,0u,gather_bytes != 0u ? gather_bytes : 8u,route.word,route.fields.peer_mask);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    return SparkTpMeshHardwareCompleteCombine(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,output,slice,begin,count,SPARK_TP_MESH_OPERATION_SLICE_GATHER,0u,count,begin + count == local_elements ? 1u : 0u,0u,rank,0,0,0u,0u,0u,0u);
}

static inline SparkGpuError SparkTpMeshHardwarePeerScatterChunk(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint8_t *staging,uint64_t segment,uint64_t begin,uint64_t count,uint64_t timeout_ns)
{
    SparkWeightdMeshRoute route = {0};
    const uint64_t staging_slot_elements = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    const uint64_t slice_bytes = count * sizeof(uint16_t);
    if ( staging == 0 || count == 0u || count > staging_slot_elements || (count % 4u) != 0u )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    route.fields.slice_bytes = slice_bytes;
    SparkGpuError status = SparkTpMeshLaunchPublishGate(stream,request,control,SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD,timeout_ns);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_scatter_stage,1,SparkTpMeshCopyBlocks(count,degree),degree,1u,SPARK_TP_MESH_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control),SG_P((uint16_t *)staging), SG_U64(staging_slot_elements),SG_P((const uint16_t *)local + begin),SG_U32(rank),SG_U64(segment), SG_U64(count),SG_U64(0ull),SG_U64(slice_bytes),SG_U64(route.word));
    if ( status != SPARK_GPU_SUCCESS ) return status;
    if ( SparkTpMeshCombineFused(1u,count,count,degree) != 0u )
        return SparkTpMeshHardwareCompleteCombine(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,output,segment,begin,count,1u,0u,count,begin + count == segment ? 1u : 0u,0u,UINT32_MAX,0,0,0u,0u,0u,0u);
    status = SparkTpMeshHardwareArrival(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_direct_128,1,SparkTpMeshDirectBlocks(count,1u),1u,1u,SPARK_TP_MESH_DIRECT_THREADS,stream,
        SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(degree),SG_P(output), SG_U64(segment),SG_U64(begin),SG_U64(count),SG_U32(1u),SG_U64(0ull),SG_U64(count), SG_U32(begin + count == segment ? 1u : 0u),SG_U64(0ull),SG_U32(UINT32_MAX),SG_U32(rank));
}

static inline SparkGpuError SparkTpMeshHardwarePipelineRound(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint8_t *staging,uint64_t elements,uint32_t publish,uint32_t combine,uint64_t timeout_ns)
{
    const uint64_t width = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / sizeof(uint16_t);
    const uint64_t chunks = SparkTpMeshPipelineChunks(elements,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    SparkWeightdMeshRoute route = {0};
    uint64_t last_doorbell = 0u,last_route = 0u;
    if ( slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || chunks < 3u ||
         (publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER && staging == 0) )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    if ( publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER )
        route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    for ( uint64_t launch = 0u; launch < chunks + SPARK_WEIGHTD_MESH_PIPELINE_DEPTH; launch++ )
    {
        const uint64_t taken = SparkTpMeshPipelineTaken(launch,SPARK_WEIGHTD_MESH_PIPELINE_DEPTH);
        const uint32_t has_publish = launch < chunks ? 1u : 0u;
        const uint32_t has_combine = taken != SPARK_TP_MESH_PIPELINE_NONE ? 1u : 0u;
        if ( has_publish != 0u )
        {
            const uint64_t begin = launch * width,count = elements - begin < width ? elements - begin : width;
            const SparkTpGrid stage_grid = publish == SPARK_TP_MESH_PIECE_PUBLISH_GATHER ?
                SparkTpGrid3(SparkTpMeshDirectBlocks(count,1u),1u,1u) :
                SparkTpGrid3(SparkTpMeshPieceBlocks(count,degree),degree,1u);
            const uint32_t ship_mode = SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD |
                (launch != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u);
            route.fields.slice_bytes = publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER ? (count * sizeof(uint16_t) + 7u) & ~UINT64_C(7) : 0u;
            last_route = route.word;
            last_doorbell = publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER ? route.fields.slice_bytes : count * sizeof(uint16_t);
            SparkGpuError status = SparkTpMeshLaunchPublishGate(stream,request,control,ship_mode,timeout_ns);
            if ( status != SPARK_GPU_SUCCESS ) return status;
            status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_piece_stage,1,stage_grid.x,stage_grid.y,stage_grid.z,SPARK_TP_MESH_DIRECT_THREADS,stream,
                SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control), SG_P((uint16_t *)staging),SG_P((const uint16_t *)local + begin),SG_U64(elements),SG_U64(count), SG_U64(last_route),SG_U64(last_doorbell),SG_U32(rank),SG_U32(publish),SG_U32(has_combine == 0u ? 1u : 0u));
            if ( status != SPARK_GPU_SUCCESS ) return status;
        }
        if ( has_combine != 0u )
        {
            const uint32_t arrive_lag = (uint32_t)((has_publish != 0u ? launch : chunks) - 1u - taken);
            const uint64_t c_begin = taken * width,c_count = elements - c_begin < width ? elements - c_begin : width;
            const uint32_t c_lag = (uint32_t)((has_publish != 0u ? launch : chunks - 1u) - taken);
            const uint32_t c_last = taken + 1u == chunks ? 1u : 0u;
            if ( has_publish == 0u && combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER )
            {
                SparkGpuError status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_piece_stream_gather,0,
                    SparkTpMeshCopyBlocks(c_count,degree),degree,1u,SPARK_TP_MESH_THREADS,stream, SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_P((uint16_t *)output), SG_U64(elements),SG_U64(c_begin),SG_U64(c_count),SG_U64(timeout_ns), SG_U32(rank),SG_U32(degree),SG_U32(c_lag),SG_U32(c_last));
                if ( status != SPARK_GPU_SUCCESS ) return status;
            }
            else
            {
                const SparkTpGrid combine_grid = combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER ?
                    SparkTpGrid3(SparkTpMeshPieceBlocks(c_count,degree),degree,1u) :
                    SparkTpGrid3(SparkTpMeshDirectBlocks(c_count,1u),1u,1u);
                SparkGpuError status = SparkTpMeshLaunchPieceArriveRing(stream,band,slot_bytes,slots_per_rank,
                    entry,control,rank,degree,timeout_ns,arrive_lag,has_publish,last_doorbell,last_route);
                if ( status != SPARK_GPU_SUCCESS ) return status;
                status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_piece_combine,1,combine_grid.x,combine_grid.y,combine_grid.z,SPARK_TP_MESH_DIRECT_THREADS,stream,
                    SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_P((uint16_t *)output), SG_U64(elements),SG_U64(c_begin),SG_U64(c_count),SG_U32(degree),SG_U32(combine),SG_U32(c_lag),SG_U32(c_last));
                if ( status != SPARK_GPU_SUCCESS ) return status;
            }
        }
    }
    route.fields.slice_bytes = 0u;
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    SparkGpuError status = SparkTpMeshLaunchPublishSingle(stream,band,slot_bytes,slots_per_rank,entry,control,rank,local,
        SPARK_TP_MESH_PIPELINE_MARKER_BYTES,0u,SPARK_TP_MESH_PIPELINE_MARKER_BYTES,route.word,1u,1u,request,
        SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | SPARK_TP_MESH_PUBLISH_HALF,route.fields.peer_mask,timeout_ns);
    if ( status != SPARK_GPU_SUCCESS ) return status;
    return SparkTpMeshHardwareArrivalView(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,SPARK_TP_MESH_VIEW_HALF);
}

static inline SparkGpuError SparkTpMeshHardwarePairFirstPublish(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,uint8_t *staging,uint64_t segment,uint64_t round,uint64_t chunks,uint64_t timeout_ns)
{
    const uint64_t width = SparkTpMeshPairFirstScatterWidth(SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    const uint64_t pair = round < chunks ? (segment - round * width < width ? segment - round * width : width) : 0u;
    const uint64_t group = round >= 2u ? (segment - (round - 2u) * width < width ? segment - (round - 2u) * width : width) : 0u;
    SparkWeightdMeshRoute route = {0};
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    route.fields.pair_first = 1u;
    SparkGpuError status = SparkTpMeshLaunchPublishGate(stream,request,control,
        SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | (round != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u),timeout_ns);
    if ( status == SPARK_GPU_SUCCESS && pair != 0u )
        status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_stage,0,SparkTpMeshCopyBlocks(pair,degree / 2u),degree / 2u,1u,SPARK_TP_MESH_THREADS,stream,
            SG_P(control),SG_P((uint16_t *)staging),SG_U64(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t)), SG_P((const uint16_t *)local + round * width),SG_U32(rank),SG_U64(segment),SG_U64(pair));
    if ( status != SPARK_GPU_SUCCESS ) return status;
    return SparkTpMeshLaunchPublishSingle(stream,band,slot_bytes,slots_per_rank,entry,control,rank,local,0u,0u,
        SPARK_WEIGHTD_MESH_PAIR_FIRST_BYTES(group * sizeof(float),pair * sizeof(uint16_t)),route.word,1u,1u,
        request,SPARK_TP_MESH_PUBLISH_HALF | SPARK_TP_MESH_PUBLISH_ARRIVAL,route.fields.peer_mask,timeout_ns);
}

static inline SparkGpuError SparkTpMeshHardwarePairFirstScatterRound(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint8_t *staging,uint64_t segment,uint64_t timeout_ns)
{
    const uint64_t width = SparkTpMeshPairFirstScatterWidth(SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    const uint64_t chunks = SparkTpMeshPairFirstScatterChunks(segment,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES),rounds = chunks + 2u;
    uint64_t published = 0u;
    SparkGpuError status = SPARK_GPU_SUCCESS;
    if ( slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || chunks < 3u || staging == 0 ||
         degree < 4u || (degree & 1u) != 0u )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    for ( published = 0u; published < SPARK_TP_MESH_PIPELINE_LEAD && status == SPARK_GPU_SUCCESS; published++ )
        status = SparkTpMeshHardwarePairFirstPublish(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,staging,segment,published,chunks,timeout_ns);
    for ( uint64_t round = 0u; round < rounds && status == SPARK_GPU_SUCCESS; round++ )
    {
        uint64_t lag = published - 1u - round;
        uint32_t view = SPARK_TP_MESH_VIEW_HALF | (lag != 0u ? SPARK_TP_MESH_VIEW_LAG : 0u);
        if ( lag > 1u ) return SPARK_GPU_ERROR_INVALID_VALUE;
        status = SparkTpMeshHardwareArrivalView(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,view);
        if ( status == SPARK_GPU_SUCCESS && SparkTpMeshPipelineEarly(round,rounds) != SPARK_TP_MESH_PIPELINE_NONE )
        {
            status = SparkTpMeshHardwarePairFirstPublish(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,staging,segment,
                SparkTpMeshPipelineEarly(round,rounds),chunks,timeout_ns);
            published++;
            lag = published - 1u - round;
            view = SPARK_TP_MESH_VIEW_HALF | (lag != 0u ? SPARK_TP_MESH_VIEW_LAG : 0u);
        }
        if ( status == SPARK_GPU_SUCCESS && round < chunks )
        {
            const uint64_t count = segment - round * width < width ? segment - round * width : width;
            status = SparkTpMeshLaunchPublishGate(stream,request,control,SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | SPARK_TP_MESH_PUBLISH_SHIP_PRIOR,timeout_ns);
            if ( status == SPARK_GPU_SUCCESS )
                status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_pair,0,SparkTpMeshCopyBlocks(count,degree / 2u),degree / 2u,1u,SPARK_TP_MESH_THREADS,stream,
                    SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_P((uint16_t *)staging), SG_U64(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t)),SG_P((const uint16_t *)local + round * width), SG_U32(rank),SG_U64(segment),SG_U64(count),SG_U32(view));
        }
        if ( status == SPARK_GPU_SUCCESS && round >= 2u )
        {
            const uint64_t begin = (round - 2u) * width,count = segment - begin < width ? segment - begin : width;
            status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_group,0,SparkTpMeshDirectBlocks(count,1u),1u,1u,SPARK_TP_MESH_DIRECT_THREADS,stream,
                SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(degree), SG_P((uint16_t *)output + begin),SG_U64(count),SG_U32(round + 1u == rounds ? 1u : 0u),SG_U32(rank),SG_U32(view));
        }
        if ( status == SPARK_GPU_SUCCESS && SparkTpMeshPipelineLate(round,rounds) != SPARK_TP_MESH_PIPELINE_NONE )
        {
            status = SparkTpMeshHardwarePairFirstPublish(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,staging,segment,
                SparkTpMeshPipelineLate(round,rounds),chunks,timeout_ns);
            published++;
        }
    }
    return status != SPARK_GPU_SUCCESS ? status : published == rounds ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_INVALID_VALUE;
}

static inline SparkGpuError SparkTpMeshHardwarePairFirstGatherPublish(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,uint8_t *staging,uint64_t local_elements,uint64_t round,uint64_t chunks,uint32_t view,uint64_t timeout_ns)
{
    const uint64_t width = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / sizeof(uint16_t);
    const uint64_t group = round < chunks ? (local_elements - round * width < width ? local_elements - round * width : width) : round >= chunks + 2u ? 4u : 0u;
    const uint64_t pair = round >= 2u && round < chunks + 2u ? (local_elements - (round - 2u) * width < width ? local_elements - (round - 2u) * width : width) : 0u;
    SparkWeightdMeshRoute route = {0};
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    route.fields.pair_first = 1u;
    SparkGpuError status = SparkTpMeshLaunchPublishGate(stream,request,control,
        SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD | (round != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u),timeout_ns);
    if ( status == SPARK_GPU_SUCCESS )
        status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_gather_stage,0,SparkTpMeshCopyBlocks(width,degree),degree,1u,SPARK_TP_MESH_THREADS,stream,
            SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_P((uint16_t *)staging), SG_U64(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t)), SG_P((const uint16_t *)local + (round < chunks ? round * width : 0u)), SG_P((const uint16_t *)local + (pair != 0u ? (round - 2u) * width : 0u)), SG_U32(rank),SG_U64(group),SG_U64(pair),SG_U32(view));
    if ( status != SPARK_GPU_SUCCESS ) return status;
    return SparkTpMeshLaunchPublishSingle(stream,band,slot_bytes,slots_per_rank,entry,control,rank,local,0u,0u,
        SPARK_WEIGHTD_MESH_PAIR_FIRST_BYTES(group * sizeof(uint16_t),pair * sizeof(uint16_t)),route.word,1u,1u,
        request,SPARK_TP_MESH_PUBLISH_HALF | SPARK_TP_MESH_PUBLISH_ARRIVAL,route.fields.peer_mask,timeout_ns);
}

static inline SparkGpuError SparkTpMeshHardwarePairFirstGatherRound(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint8_t *staging,uint64_t local_elements,uint64_t timeout_ns)
{
    const uint64_t width = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / sizeof(uint16_t);
    const uint64_t chunks = SparkTpMeshPipelineChunks(local_elements,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES),rounds = chunks + SPARK_TP_MESH_PAIR_FIRST_GATHER_EXTRA_ROUNDS;
    uint64_t published = 0u;
    SparkGpuError status = SPARK_GPU_SUCCESS;
    if ( slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || chunks < 3u || staging == 0 ||
         degree < 4u || (degree & 1u) != 0u || local_elements % 4u != 0u )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    for ( published = 0u; published < SPARK_TP_MESH_PIPELINE_LEAD && status == SPARK_GPU_SUCCESS; published++ )
        status = SparkTpMeshHardwarePairFirstGatherPublish(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,staging,local_elements,published,chunks,0u,timeout_ns);
    for ( uint64_t round = 0u; round < rounds && status == SPARK_GPU_SUCCESS; round++ )
    {
        uint64_t lag = published - 1u - round;
        uint32_t view = SPARK_TP_MESH_VIEW_HALF | (lag != 0u ? SPARK_TP_MESH_VIEW_LAG : 0u);
        if ( lag > 1u ) return SPARK_GPU_ERROR_INVALID_VALUE;
        status = SparkTpMeshHardwareArrivalView(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns,view);
        if ( status == SPARK_GPU_SUCCESS && SparkTpMeshPipelineEarly(round,rounds) != SPARK_TP_MESH_PIPELINE_NONE )
        {
            status = SparkTpMeshHardwarePairFirstGatherPublish(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,staging,local_elements,
                SparkTpMeshPipelineEarly(round,rounds),chunks,view,timeout_ns);
            published++;
            lag = published - 1u - round;
            view = SPARK_TP_MESH_VIEW_HALF | (lag != 0u ? SPARK_TP_MESH_VIEW_LAG : 0u);
        }
        if ( status == SPARK_GPU_SUCCESS )
            status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_pf_gather,0,SparkTpMeshDirectBlocks(width,degree),degree,1u,SPARK_TP_MESH_DIRECT_THREADS,stream,
                SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_P((uint16_t *)output), SG_P((const uint16_t *)local),SG_U64(local_elements),SG_U64(round),SG_U64(chunks), SG_U32(round + 1u == rounds ? 1u : 0u),SG_U32(rank),SG_U32(view));
        if ( status == SPARK_GPU_SUCCESS && SparkTpMeshPipelineLate(round,rounds) != SPARK_TP_MESH_PIPELINE_NONE )
        {
            status = SparkTpMeshHardwarePairFirstGatherPublish(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,staging,local_elements,
                SparkTpMeshPipelineLate(round,rounds),chunks,view,timeout_ns);
            published++;
        }
    }
    return status != SPARK_GPU_SUCCESS ? status : published == rounds ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_INVALID_VALUE;
}

static inline SparkGpuError SparkTpMeshHardwareScatterRound(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint8_t *staging,uint64_t elements,uint32_t slice_routes,uint64_t timeout_ns)
{
    const uint64_t segment = elements / degree,capacity = SparkTpMeshScatterCapacity(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
    SparkGpuError status = SPARK_GPU_SUCCESS;
    if ( (slice_routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u )
        return SparkTpMeshScatterPairFirst(elements,degree,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u ?
            SparkTpMeshHardwarePairFirstScatterRound(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,segment,timeout_ns) :
            SPARK_GPU_ERROR_INVALID_VALUE;
    if ( SparkTpMeshScatterPipelined(elements,degree,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u )
        return SparkTpMeshHardwarePipelineRound(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,segment,
            SPARK_TP_MESH_PIECE_PUBLISH_SCATTER,SPARK_TP_MESH_PIECE_COMBINE_SUM,timeout_ns);
    for ( uint64_t begin = 0u,count = 0u; begin < segment && status == SPARK_GPU_SUCCESS; begin += count )
    {
        count = segment - begin < capacity ? segment - begin : capacity;
        status = SparkTpMeshHardwarePeerScatterChunk(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,segment,begin,count,timeout_ns);
    }
    return status;
}

static inline SparkGpuError SparkTpMeshHardwareDirectRound(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint64_t elements,uint32_t operation,uint32_t slice_routes,uint8_t *staging,uint64_t timeout_ns)
{
    uint64_t local_elements = SparkTpMeshDirectLocalElements(elements,degree,operation);
    SparkGpuError status = SPARK_GPU_SUCCESS;
    if ( operation == SPARK_TP_MESH_OPERATION_ALL_GATHER && (slice_routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u )
        return SparkTpMeshGatherPairFirst(elements,degree,slot_bytes,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u ?
            SparkTpMeshHardwarePairFirstGatherRound(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,local_elements,timeout_ns) :
            SPARK_GPU_ERROR_INVALID_VALUE;
    if ( operation == SPARK_TP_MESH_OPERATION_ALL_GATHER && (slice_routes & SPARK_TP_MESH_ROUTES_PAIR) != 0u )
    {
        uint64_t capacity = SparkTpMeshDirectCapacity(slot_bytes,operation);
        for ( uint64_t begin = 0u,count = 0u; begin < local_elements && status == SPARK_GPU_SUCCESS; begin += count )
        {
            count = local_elements - begin < capacity ? local_elements - begin : capacity;
            status = SparkTpMeshHardwarePairChunk(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,local_elements,begin,count,timeout_ns);
        }
        return status;
    }
    if ( SparkTpMeshDirectPipelined(elements,degree,operation,slot_bytes) != 0u )
        return SparkTpMeshHardwarePipelineRound(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,local_elements,
            SPARK_TP_MESH_PIECE_PUBLISH_GATHER,SPARK_TP_MESH_PIECE_COMBINE_GATHER,timeout_ns);
    uint32_t rsag = SparkTpMeshDirectPhasesPerChunk(elements,degree,operation,slice_routes) == 2u ? 1u : 0u;
    uint32_t peer = rsag != 0u && (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u;
    uint64_t capacity = peer != 0u ? SparkTpMeshDirectPeerCapacity(degree,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) : SparkTpMeshDirectCapacity(slot_bytes,operation);
    for ( uint64_t begin = 0u,count = 0u; begin < local_elements && status == SPARK_GPU_SUCCESS; begin += count )
    {
        count = local_elements - begin < capacity ? local_elements - begin : capacity;
        if ( peer != 0u )
            status = SparkTpMeshHardwarePeerRsagChunk(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,local_elements,begin,count,timeout_ns,SPARK_TP_MESH_STAGE_ALL);
        else
            status = rsag != 0u ? SparkTpMeshHardwareRsagChunk(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,local_elements,begin,count,timeout_ns,SPARK_TP_MESH_STAGE_ALL) : SparkTpMeshHardwareDirectChunk(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,local_elements,begin,count,operation,timeout_ns,SPARK_TP_MESH_STAGE_ALL);
    }
    return status;
}

static inline SparkGpuError SparkTpMeshHardwarePeerAllToAllRound(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,uint8_t *staging,uint64_t per_peer_elements,uint64_t timeout_ns)
{
    SparkWeightdMeshRoute route = {0};
    uint64_t slice = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    SparkGpuError status = SPARK_GPU_SUCCESS;
    if ( staging == 0 || slice * sizeof(uint16_t) > slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    if ( SparkTpMeshAllToAllPipelined(per_peer_elements,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u )
        return SparkTpMeshHardwarePipelineRound(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,degree,local,output,staging,per_peer_elements,
            SPARK_TP_MESH_PIECE_PUBLISH_SCATTER,SPARK_TP_MESH_PIECE_COMBINE_GATHER,timeout_ns);
    for ( uint64_t begin = 0u,count = 0u; begin < per_peer_elements && status == SPARK_GPU_SUCCESS; begin += count )
    {
        count = per_peer_elements - begin < slice ? per_peer_elements - begin : slice;
        route.fields.slice_bytes = ((count * sizeof(uint16_t) + 7u) & ~UINT64_C(7));
        status = SparkTpMeshHardwareWait(stream,request,control,SPARK_WEIGHTD_MESH_WAIT_SHIPPED,0u,0u,timeout_ns);
        if ( status != SPARK_GPU_SUCCESS ) return status;
        status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_a2a_stage,0,SparkTpMeshCopyBlocks(count,degree),degree,1u,SPARK_TP_MESH_THREADS,stream,
            SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P((void *)entry),SG_P(control),SG_P((uint16_t *)staging), SG_U64(slice),SG_P((const uint16_t *)local),SG_U32(rank),SG_U64(per_peer_elements),SG_U64(begin),SG_U64(count),SG_U64(0ull),SG_U64(0ull));
        if ( status != SPARK_GPU_SUCCESS ) return status;
        status = SparkTpMeshLaunchPublishSingle(stream,band,slot_bytes,slots_per_rank,entry,control,rank,local,0u,0u,route.fields.slice_bytes,route.word,1u,1u,
            request,SPARK_TP_MESH_PUBLISH_ARRIVAL,route.fields.peer_mask,timeout_ns);
        if ( status == SPARK_GPU_SUCCESS )
            status = SparkTpMeshHardwareArrival(stream,band,slot_bytes,slots_per_rank,control,rank,degree,timeout_ns);
        if ( status != SPARK_GPU_SUCCESS ) return status;
        status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_alltoall,0,SparkTpMeshCopyBlocks(count,degree),degree,1u,SPARK_TP_MESH_THREADS,stream,
            SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(rank),SG_P((uint16_t *)output), SG_U64(per_peer_elements),SG_U64(begin),SG_U64(count),SG_U64(0ull),SG_U32(begin + count == per_peer_elements ? 1u : 0u));
    }
    return status;
}

static inline SparkGpuError SparkTpMeshHardwareAllToAllRound(SparkGpuStream stream,uint8_t *band,uint64_t slot_bytes,uint64_t slots_per_rank,volatile uint64_t *entry,SparkWeightdMeshWaitRequest *request,SparkTpMeshRoundControl *control,uint32_t rank,uint32_t degree,const uint8_t *local,void *output,void *scratch,uint64_t per_peer_elements,uint64_t timeout_ns)
{
    SparkWeightdMeshRoute route = {0};
    uint64_t slice = SparkTpMeshAllToAllSliceElements(slot_bytes,degree);
    SparkGpuError status = SPARK_GPU_SUCCESS;
    if ( slice == 0u || slice * sizeof(uint16_t) >= (1u << 24u) )
        return SPARK_GPU_ERROR_INVALID_VALUE;
    route.fields.peer_mask = ((1u << degree) - 1u) & ~(1u << rank);
    route.fields.slice_bytes = slice * sizeof(uint16_t);
    route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_SCATTER;
    for ( uint64_t begin = 0u,count = 0u; begin < per_peer_elements && status == SPARK_GPU_SUCCESS; begin += count )
    {
        count = per_peer_elements - begin < slice ? per_peer_elements - begin : slice;
        uint64_t span = (uint64_t)degree * slice;
        uint32_t bx = (uint32_t)((slice + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS);
        status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_a2a_pack,0,bx,degree,1u,SPARK_TP_MESH_THREADS,stream,
            SG_P((uint16_t *)scratch),SG_P((const uint16_t *)local),SG_U64(per_peer_elements),SG_U64(begin),SG_U64(count),SG_U64(slice));
        if ( status == SPARK_GPU_SUCCESS )
            status = SparkTpMeshHardwareExchange(stream,band,slot_bytes,slots_per_rank,entry,request,control,rank,(const uint8_t *)scratch,span * sizeof(uint16_t),0u,span * sizeof(uint16_t),route,timeout_ns);
        if ( status != SPARK_GPU_SUCCESS ) return status;
        status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_alltoall,0,SparkTpMeshCopyBlocks(count,degree),degree,1u,SPARK_TP_MESH_THREADS,stream,
            SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_U32(rank),SG_P((uint16_t *)output), SG_U64(per_peer_elements),SG_U64(begin),SG_U64(count),SG_U64(slice),SG_U32(begin + count == per_peer_elements ? 1u : 0u));
    }
    return status;
}

#ifdef __cplusplus
extern "C" {
#endif

SparkGpuError SparkTpLaunchMeshHardware(SparkGpuStream stream,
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
    if ( stage != SPARK_TP_MESH_STAGE_ALL )
    {
        if ( stage > SPARK_TP_MESH_STAGE_COMPLETE || SparkTpMeshDirectStaged(slot_bytes,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,degree,elements,operation,rounds,logical_rows,slice_routes) == 0u )
            return SPARK_GPU_ERROR_INVALID_VALUE;
        uint64_t local_elements = SparkTpMeshDirectLocalElements(elements,degree,operation);
        uint32_t rsag = SparkTpMeshDirectPhasesPerChunk(elements,degree,operation,slice_routes) == 2u ? 1u : 0u;
        if ( rsag != 0u && (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u )
            return SparkTpMeshHardwarePeerRsagChunk(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,(SparkWeightdMeshWaitRequest *)gate,
                (SparkTpMeshRoundControl *)round_control,rank,degree,(const uint8_t *)local,output,(uint8_t *)staging,local_elements,0u,local_elements,timeout_ns,stage);
        if ( rsag != 0u )
            return SparkTpMeshHardwareRsagChunk(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,(SparkWeightdMeshWaitRequest *)gate,
                (SparkTpMeshRoundControl *)round_control,rank,degree,(const uint8_t *)local,output,local_elements,0u,local_elements,timeout_ns,stage);
        return SparkTpMeshHardwareDirectChunk(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,(SparkWeightdMeshWaitRequest *)gate,
            (SparkTpMeshRoundControl *)round_control,rank,degree,(const uint8_t *)local,output,local_elements,0u,local_elements,operation,timeout_ns,stage);
    }
    if ( operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER )
    {
        for ( uint32_t round = 0u; round < rounds; round++ )
        {
            SparkGpuError status = SparkTpMeshHardwareScatterRound(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,(SparkWeightdMeshWaitRequest *)gate,
                (SparkTpMeshRoundControl *)round_control,rank,degree,(const uint8_t *)local,output,(uint8_t *)staging,elements,slice_routes,timeout_ns);
            if ( status != SPARK_GPU_SUCCESS ) return status;
        }
        return SPARK_GPU_SUCCESS;
    }
    if ( operation == SPARK_TP_MESH_OPERATION_ALL_TO_ALL )
    {
        for ( uint32_t round = 0u; round < rounds; round++ )
        {
            SparkGpuError status = (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u ?
                SparkTpMeshHardwarePeerAllToAllRound(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,(SparkWeightdMeshWaitRequest *)gate,(SparkTpMeshRoundControl *)round_control,rank,degree,(const uint8_t *)local,output,(uint8_t *)staging,elements,timeout_ns) :
                SparkTpMeshHardwareAllToAllRound(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,(SparkWeightdMeshWaitRequest *)gate,(SparkTpMeshRoundControl *)round_control,rank,degree,(const uint8_t *)local,output,scratch,elements,timeout_ns);
            if ( status != SPARK_GPU_SUCCESS ) return status;
        }
        return SPARK_GPU_SUCCESS;
    }
    SparkTpMeshRoundControl *control = (SparkTpMeshRoundControl *)round_control;
    SparkWeightdMeshWaitRequest *request = (SparkWeightdMeshWaitRequest *)gate;
    uint32_t levels = SparkTpMeshTreeLevels(degree);
    uint32_t width = operation == 2u ? 8u : operation == 1u ? 4u : 2u;
    uint64_t capacity = (slot_bytes - 16u) / width;
    uint64_t per_rank = elements / degree;
    if ( capacity == 0u || SparkTpMeshDirectCapacity(slot_bytes,operation) == 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
    for ( uint32_t round = 0u; round < rounds; round++ )
    {
        SparkGpuError status;
        if ( logical_rows == 1u )
        {
            status = SparkTpMeshHardwareDirectRound(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,request,control,rank,degree,(const uint8_t *)local,output,elements,operation,slice_routes,(uint8_t *)staging,timeout_ns);
            if ( status != SPARK_GPU_SUCCESS ) return status;
            continue;
        }
        for ( uint64_t begin = 0u; begin < elements; begin += capacity )
        {
            uint64_t count = elements - begin < capacity ? elements - begin : capacity;
            status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_tree_phase,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
                SG_U32(0u),SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_P(scratch),SG_P(local), SG_U64(per_rank),SG_U64(begin),SG_U64(count),SG_U32(operation),SG_U32(rank),SG_U32(2u * levels),SG_U32(0u));
            if ( status != SPARK_GPU_SUCCESS ) return status;
            for ( uint32_t phase = 0u; phase < 2u * levels; phase++ )
            {
                uint32_t route = SparkTpMeshTreeRoute(rank,degree,phase);
                uint32_t send = route >> 16u,receive = route & 0xffffu;
                if ( send != 0u )
                {
                    status = SparkTpMeshHardwareWait(stream,request,control,SPARK_WEIGHTD_MESH_WAIT_SHIPPED,0u,0u,timeout_ns);
                    if ( status == SPARK_GPU_SUCCESS )
                        status = SparkTpMeshLaunchPublishSingle(stream,(uint8_t *)band,slot_bytes,slots_per_rank,(volatile uint64_t *)entry,control,
                            rank,scratch,count * width,0u,count * width,1ull << (send - 1u),phase + 1u,0u,0,0u,0u,0u);
                }
                else if ( receive != 0u )
                {
                    status = SparkTpMeshHardwareWait(stream,request,control,SPARK_WEIGHTD_MESH_WAIT_PEERS,1ull << (receive - 1u),phase + 1u,timeout_ns);
                    if ( status == SPARK_GPU_SUCCESS )
                        status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_tree_phase,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
                            SG_U32(1u),SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_P(scratch),SG_P(0), SG_U64(0ull),SG_U64(0ull),SG_U64(count),SG_U32(operation),SG_U32(receive - 1u),SG_U32(phase),SG_U32(levels));
                }
                if ( status != SPARK_GPU_SUCCESS ) return status;
            }
            status = ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_hw_tree_phase,0,1u,1u,1u,SPARK_TP_MESH_THREADS,stream,
                SG_U32(2u),SG_P(band),SG_U64(slot_bytes),SG_U64(slots_per_rank),SG_P(control),SG_P(scratch),SG_P(output), SG_U64(0ull),SG_U64(begin),SG_U64(count),SG_U32(operation),SG_U32(2u * levels),SG_U32(begin + count == elements ? 1u : 0u),SG_U32(0u));
            if ( status != SPARK_GPU_SUCCESS ) return status;
        }
    }
    return SPARK_GPU_SUCCESS;
}

void SparkTpDeviceCollectiveRegisterLaunchers(const SparkTpMeshLaunchers *launchers) __attribute__((weak));

#ifdef __cplusplus
}
#endif

static const SparkTpMeshLaunchers SparkTpMeshKernelLaunchers =
{
    SPARK_TP_MESH_LAUNCHERS_ABI_VERSION,
    (uint32_t)sizeof(SparkTpMeshLaunchers),
    (SparkTpMeshCopyDownFunction)SparkTpLaunchMeshCopyDown,
    (SparkTpMeshPublishFunction)SparkTpLaunchMeshPublish,
    (SparkTpMeshTreeFunction)SparkTpLaunchMeshTree,
    (SparkTpMeshHardwarePrepareFunction)SparkTpMeshHardwarePrepare,
    (SparkTpMeshHardwareFunction)SparkTpLaunchMeshHardware,
    (SparkTpMeshSeqPadFunction)SparkTpLaunchMeshSeqPad,
    (SparkTpMeshGuardFunction)SparkTpLaunchMeshGuard,
    (SparkTpMeshWaitFunction)SparkTpLaunchMeshWait,
    (SparkTpMeshRoundLoopFunction)SparkTpLaunchMeshRoundLoop
};

__attribute__((constructor)) static void SparkTpMeshKernelLaunchersInstall(void)
{
    if ( SparkTpDeviceCollectiveRegisterLaunchers != 0 )
        SparkTpDeviceCollectiveRegisterLaunchers(&SparkTpMeshKernelLaunchers);
}
