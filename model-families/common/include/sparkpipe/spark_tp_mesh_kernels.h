#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "sparkpipe/spark_tp_mesh_hw_routes.h"

#define SPARK_TP_MESH_KERNELS_MARKER "SPARK-TP-MESH-KERNELS-V18-SKL2"
#define SPARK_TP_MESH_ERROR_PARITY_MISMATCH 0xFFFFFFFFFF000000ull
#define SPARK_TP_MESH_ERROR_CANCELLED 0xFFFFFFFFFE000000ull
__attribute__((used)) static const char SparkTpMeshKernelsBuildMarkerHost[] = SPARK_TP_MESH_KERNELS_MARKER;

typedef char SparkTpMeshRoundControlLayoutCheck[
    sizeof(SparkTpMeshRoundControl) == SPARK_TP_MESH_ROUND_CONTROL_BYTES ? 1 : -1];

#ifdef __cplusplus
extern "C" {
#endif

SparkGpuError SparkTpLaunchMeshTree(
    SparkGpuStream stream,
    void *band,
    uint64_t slot_bytes,
    uint64_t slots_per_rank,
    volatile void *entry,
    const volatile void *shipped,
    const volatile void *cancel,
    void *round_control,
    uint32_t rank,
    uint32_t degree,
    const void *local,
    void *output,
    void *scratch,
    uint64_t elements,
    uint32_t operation,
    uint32_t rounds,
    uint64_t timeout_ns)
{
    uint32_t levels = SparkTpMeshTreeLevels(degree);
    uint32_t width = operation == 2u ? 8u : operation == 1u ? 4u : 2u;
    uint64_t cap = (slot_bytes - 16u) / width;
    uint64_t per_rank = degree != 0u ? elements / degree : elements;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_mesh_tree, 0, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, stream,
        SG_P(band), SG_U64(slot_bytes), SG_U64(slots_per_rank), SG_P((void *)entry),
        SG_P((void *)shipped), SG_P((void *)cancel), SG_P(round_control), SG_U32(rank),
        SG_U32(degree), SG_P(local), SG_P(output), SG_P(scratch), SG_U64(elements),
        SG_U64(per_rank), SG_U64(cap), SG_U32(levels), SG_U32(operation),
        SG_U32(rounds), SG_U64(timeout_ns));
}

SparkGpuError SparkTpLaunchMeshRoundLoop(
    SparkGpuStream stream,
    volatile void *band_base,
    uint64_t slot_bytes,
    uint64_t slots_per_rank,
    volatile void *entry,
    void *shipped_cell,
    volatile void *cancel_cell,
    void *round_control,
    uint32_t rank,
    uint32_t degree,
    const void *local_device,
    void *full_device,
    uint64_t bytes)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_mesh_round_loop, 0, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, stream,
        SG_P((void *)band_base), SG_U64(slot_bytes), SG_U64(slots_per_rank), SG_P((void *)entry),
        SG_P(shipped_cell), SG_P((void *)cancel_cell), SG_P(round_control), SG_U32(rank),
        SG_U32(degree), SG_P(local_device), SG_P(full_device), SG_U64(bytes));
}

static inline uint32_t SparkTpGrid256(uint32_t n)
{
    const uint64_t b = ((uint64_t)n + 255u) >> 8u;
    return b == 0u ? 1u : (b > 65535u ? 65535u : (uint32_t)b);
}

SparkGpuError SparkTpLaunchSumRanksF32(
    SparkGpuStream stream,
    void *destination,
    const void *const *sources,
    uint32_t source_count,
    uint32_t element_count)
{
    SparkTpRankSources by_value = {{0}};
    if (destination == 0 || (((uintptr_t)destination & 1u) != 0u) || sources == 0)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if (source_count == 0u || source_count > 16u || element_count == 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    for (uint32_t i = 0u; i < source_count; i++) {
        if (sources[i] == 0 || (((uintptr_t)sources[i] & 1u) != 0u))
            return SPARK_GPU_ERROR_INVALID_VALUE;
        by_value.pointer[i] = sources[i];
    }
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_sum_ranks_f32, 0, SparkTpGrid256(element_count >> 1u), 1u, 1u, 256u, stream,
        SG_P(destination), SG_V(by_value), SG_U32(source_count), SG_U32(element_count));
}

SparkGpuError SparkTpLaunchGatherRanks(
    SparkGpuStream stream,
    void *destination,
    const void *const *sources,
    uint32_t source_count,
    uint32_t elements_per_rank)
{
    SparkTpRankSources by_value = {{0}};
    if (destination == 0 || sources == 0 || elements_per_rank == 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if (source_count == 0u || source_count > 16u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    for (uint32_t i = 0u; i < source_count; i++) {
        if (sources[i] == 0)
            return SPARK_GPU_ERROR_INVALID_VALUE;
        by_value.pointer[i] = sources[i];
    }
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_runner_gather_stripes_bf16, 0, SparkTpGrid256(elements_per_rank),
        source_count, 1u, 256u, stream, SG_V(by_value), SG_P(destination),
        SG_U32(source_count), SG_U32(elements_per_rank));
}

SparkGpuError SparkTpLaunchAccumAdd(
    SparkGpuStream stream,
    void *destination_bf16,
    const void *source_bf16,
    uint32_t row_count,
    uint32_t width)
{
    if (destination_bf16 == 0 || source_bf16 == 0 || row_count == 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if (width == 0u || (width & 1u) != 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    uint64_t total = (uint64_t)row_count * width;
    if (total > UINT32_MAX)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_stage_combine_pair_bf16, 0, SparkTpGrid256((uint32_t)total), 1u, 1u, 256u, stream,
        SG_P(source_bf16), SG_P(destination_bf16), SG_U32((uint32_t)total));
}

SparkGpuError SparkTpLaunchAccumU64Max(
    SparkGpuStream stream,
    uint64_t *destination,
    const uint64_t *source,
    uint32_t element_count)
{
    if (destination == 0 || source == 0 || element_count == 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_stage_combine_u64_max, 0, SparkTpGrid256(element_count), 1u, 1u, 256u, stream,
        SG_P(source), SG_P(destination), SG_U32(element_count));
}

SparkGpuError SparkTpLaunchMeshGuard(SparkGpuStream stream, volatile void *error_word, void *output)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_mesh_ctl_op, 0, 1u, 1u, 1u, 32u, stream,
        SG_U32(2u), SG_P(output), SG_P(0), SG_P(0), SG_P(0), SG_U64(0ull),
        SG_U64(0ull), SG_U64(0ull), SG_P(0), SG_P((void *)error_word), SG_U32(0u));
}

SparkGpuError SparkTpLaunchMeshCopyDown(
    SparkGpuStream stream,
    void *destination,
    const void *source,
    uint64_t bytes,
    const volatile void *shipped,
    void *round_control,
    const volatile void *cancel,
    uint64_t timeout_ns)
{
    uint64_t quads = bytes / 8u + 1u;
    if (destination == 0 || source == 0 || bytes == 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if (shipped == 0 || round_control == 0 || cancel == 0 || timeout_ns == 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_mesh_copy_down, 0, (uint32_t)((quads + 255u) / 256u), 1u, 1u, 256u, stream,
        SG_P(destination), SG_P(source), SG_U64(bytes), SG_P((void *)shipped),
        SG_P(round_control), SG_P((void *)cancel), SG_U64(timeout_ns));
}

SparkGpuError SparkTpLaunchMeshPublish(
    SparkGpuStream stream,
    volatile void *entry,
    void *seq_cell,
    const void *epoch_cell,
    void *round_seq,
    uint64_t bytes,
    uint64_t slot_index,
    uint64_t slots_per_rank,
    volatile void *slot_tail,
    void *error_word,
    uint32_t peer_mask)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_mesh_ctl_op, 0, 1u, 1u, 1u, 32u, stream,
        SG_U32(0u), SG_P((void *)entry), SG_P(seq_cell), SG_P(epoch_cell), SG_P(round_seq),
        SG_U64(bytes), SG_U64(slot_index), SG_U64(slots_per_rank), SG_P((void *)slot_tail),
        SG_P(error_word), SG_U32(peer_mask));
}

SparkGpuError SparkTpLaunchMeshSeqPad(SparkGpuStream stream, void *seq_cell)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_mesh_ctl_op, 0, 1u, 1u, 1u, 32u, stream,
        SG_U32(1u), SG_P(0), SG_P(seq_cell), SG_P(0), SG_P(0), SG_U64(0ull),
        SG_U64(0ull), SG_U64(0ull), SG_P(0), SG_P(0), SG_U32(0u));
}

SparkGpuError SparkTpLaunchMeshWait(
    SparkGpuStream stream,
    volatile void *band_base,
    uint64_t slot_bytes,
    const void *round_seq,
    uint64_t slots_per_rank,
    uint32_t rank,
    uint32_t degree,
    void *error_word,
    uint64_t deadline_ns,
    void *diag_word,
    volatile void *cancel_cell,
    const void *cancel_expected,
    void *arrival_ring)
{
    uint64_t spin_cap = deadline_ns / 200ull;
    if (spin_cap < 1000000ull)
        spin_cap = 1000000ull;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_mesh_wait, 0, 1u, 1u, 1u, 32u, stream,
        SG_P((void *)band_base), SG_U64(slot_bytes), SG_P(round_seq), SG_U64(slots_per_rank),
        SG_U32(rank), SG_U32(degree), SG_P(error_word), SG_U64(deadline_ns), SG_U64(spin_cap),
        SG_P(diag_word), SG_P((void *)cancel_cell), SG_P(cancel_expected), SG_P(arrival_ring));
}

SparkGpuError SparkTpMeshHardwarePrepare(void *host, void **device_out)
{
    if (host == 0 || device_out == 0)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    *device_out = 0;
    SparkGpuError st = SparkGpuHostGetDevicePointer(device_out, host, 0u);
    if (st == SPARK_GPU_SUCCESS)
        return st;
    int32_t dev = 0;
    int32_t pageable = 0;
    int32_t host_tables = 0;
    SparkGpuDeviceAttribute attr_page = SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS;
    SparkGpuDeviceAttribute attr_tbl = SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES;
    uint32_t ok = SparkGpuGetDevice(&dev) == SPARK_GPU_SUCCESS &&
        SparkGpuDeviceGetAttribute(&pageable, attr_page, dev) == SPARK_GPU_SUCCESS &&
        SparkGpuDeviceGetAttribute(&host_tables, attr_tbl, dev) == SPARK_GPU_SUCCESS;
    if (ok == 0u || pageable != 1 || host_tables != 1) {
        fprintf(
            stderr, "MESH-DEVICE-ALIAS-FAIL ptr=%p cuda=%d (%s) pageable_access=%d host_page_tables=%d\n",
            host, (int32_t)st, SparkGpuGetErrorString(st), pageable, host_tables);
        return st;
    }
    (void)SparkGpuGetLastError();
    fprintf(
        stderr,
        "MESH-DEVICE-ALIAS-IDENTITY ptr=%p cuda=%d (%s) coherent-host-path pageable_access=1 host_page_tables=1\n",
        host, (int32_t)st, SparkGpuGetErrorString(st));
    *device_out = host;
    return SPARK_GPU_SUCCESS;
}

static uint32_t SparkTpHwOpValid(
    const SparkTpHwCtx *c,
    const void *local,
    const void *output,
    uint64_t elements,
    uint32_t operation,
    uint32_t slice_routes,
    uint32_t stage)
{
    if (operation == 0u && (elements % c->degree != 0u || local == output))
        return 0u;
    if (operation == SPARK_TP_MESH_OPERATION_ALL_TO_ALL && (local == output || slice_routes == 0u))
        return 0u;
    if (operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER) {
        if (local == output || (slice_routes & SPARK_TP_MESH_ROUTES_PEER) == 0u)
            return 0u;
        if (elements % (4u * c->degree) != 0u || stage != SPARK_TP_MESH_STAGE_ALL)
            return 0u;
    }
    return ((slice_routes & SPARK_TP_MESH_ROUTES_PEER) == 0u || c->staging != 0) ? 1u : 0u;
}

static uint32_t SparkTpHwCtxValid(
    const SparkTpHwCtx *c,
    const void *local,
    const void *output,
    const void *scratch,
    uint64_t elements,
    uint32_t operation,
    uint32_t rounds,
    uint32_t logical_rows)
{
    if (c->band == 0 || c->entry == 0 || c->req == 0 || c->ctrl == 0)
        return 0u;
    if (local == 0 || output == 0 || scratch == 0)
        return 0u;
    if (elements == 0u || rounds == 0u || logical_rows == 0u || c->timeout_ns == 0u)
        return 0u;
    if (c->degree < 2u || c->degree > 16u || c->rank >= c->degree)
        return 0u;
    if (operation > SPARK_TP_MESH_OPERATION_REDUCE_SCATTER || c->slot_bytes <= 16u)
        return 0u;
    return c->slots_per_rank == SPARK_WEIGHTD_MESH_SLOTS_PER_RANK ? 1u : 0u;
}

static SparkGpuError SparkTpHwStagedCall(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *output,
    uint64_t elements,
    uint32_t operation,
    uint32_t rounds,
    uint32_t logical_rows,
    uint32_t slice_routes,
    uint32_t stage)
{
    uint64_t ssb = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES;
    if (stage > SPARK_TP_MESH_STAGE_COMPLETE ||
        SparkTpMeshDirectStaged(&(SparkTpMeshStageSpec){c->slot_bytes, ssb, c->degree,
            elements, operation, rounds, logical_rows, slice_routes}) == 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    uint64_t loc_e = TpMeshDirectElems(elements, c->degree, operation);
    uint32_t rsag = TpMeshChunkPhases(elements, c->degree, operation, slice_routes) == 2u ? 1u : 0u;
    uint32_t peer = (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u;
    return rsag != 0u
        ? SparkTpHwRsagChunk(c, (SparkTpChunkSpan){local, output, loc_e, 0u, loc_e}, peer, stage)
        : SparkTpHwDirectChunk(c, (SparkTpChunkSpan){local, output, loc_e, 0u, loc_e}, operation, stage);
}

SparkGpuError SparkTpLaunchMeshHardware(
    SparkGpuStream stream,
    void *band,
    uint64_t slot_bytes,
    uint64_t slots_per_rank,
    volatile void *entry,
    void *gate,
    void *round_control,
    uint32_t rank,
    uint32_t degree,
    const void *local,
    void *output,
    void *scratch,
    uint64_t elements,
    uint32_t operation,
    uint32_t rounds,
    uint32_t logical_rows,
    uint32_t slice_routes,
    void *staging,
    uint64_t timeout_ns,
    uint32_t stage)
{
    SparkTpHwCtx c = {
        stream, (uint8_t *)band, (uint8_t *)staging, slot_bytes, slots_per_rank, timeout_ns,
        (volatile uint64_t *)entry, (SparkWeightdMeshWaitRequest *)gate,
        (SparkTpMeshRoundControl *)round_control, rank, degree
    };
    if (SparkTpHwCtxValid(&c, local, output, scratch, elements, operation, rounds, logical_rows) == 0u ||
        SparkTpHwOpValid(&c, local, output, elements, operation, slice_routes, stage) == 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if (stage != SPARK_TP_MESH_STAGE_ALL) {
        return SparkTpHwStagedCall(
            &c, (const uint8_t *)local, output, elements, operation, rounds, logical_rows, slice_routes, stage);
    }
    if (operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER || operation == SPARK_TP_MESH_OPERATION_ALL_TO_ALL) {
        uint32_t peer = (slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u;
        for (uint32_t r = 0u; r < rounds; r++) {
            SparkGpuError st = operation == SPARK_TP_MESH_OPERATION_REDUCE_SCATTER
                ? SparkTpHwScatterRound(&c, (const uint8_t *)local, output, elements, slice_routes)
                : SparkTpHwAllRound(
                    &c, (SparkTpChunkSpan){(const uint8_t *)local, output, elements, 0u, elements}, scratch, peer);
            if (st != SPARK_GPU_SUCCESS)
                return st;
        }
        return SPARK_GPU_SUCCESS;
    }
    uint32_t width = operation == 2u ? 8u : operation == 1u ? 4u : 2u;
    uint64_t cap = (slot_bytes - 16u) / width;
    if (cap == 0u || SparkTpMeshDirectCapacity(slot_bytes, operation) == 0u)
        return SPARK_GPU_ERROR_INVALID_VALUE;
    SparkTpTreeSpec t = {
        local, output, scratch, elements, elements / degree, cap, operation, SparkTpMeshTreeLevels(degree), width
    };
    for (uint32_t round = 0u; round < rounds; round++) {
        SparkGpuError st = logical_rows == 1u
            ? SparkTpHwDirectRound(
                &c, (SparkTpChunkSpan){(const uint8_t *)local, output, elements, 0u, elements}, operation, slice_routes)
            : SparkTpHwTreeRound(&c, &t);
        if (st != SPARK_GPU_SUCCESS)
            return st;
    }
    return SPARK_GPU_SUCCESS;
}

void TpCollectiveRegisterLaunchers(const SparkTpMeshLaunchers *launchers) __attribute__((weak));

#ifdef __cplusplus
}
#endif

static const SparkTpMeshLaunchers SparkTpMeshKernelLaunchers = {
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

__attribute__((constructor)) static void SparkTpMeshInstallKernels(void)
{
    if (TpCollectiveRegisterLaunchers != 0)
        TpCollectiveRegisterLaunchers(&SparkTpMeshKernelLaunchers);
}
