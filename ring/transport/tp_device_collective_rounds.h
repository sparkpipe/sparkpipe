#ifndef SPARK_TP_DEVICE_COLLECTIVE_ROUNDS_H
#define SPARK_TP_DEVICE_COLLECTIVE_ROUNDS_H

#include "tp_device_collective_setup.h"

typedef struct TpRoundPlan {
    uint64_t elements;
    uint64_t phases;
    uint32_t rounds;
    uint32_t routes;
    uint8_t op;
    uint8_t stage;
} TpRoundPlan;

static inline uint32_t tp_scatter_ready(const SparkTpDeviceCollectiveImplementation *imp)
{
    if (imp->hardware_wait == 0u || imp->mesh_device == 0)
        return 0u;
    return (imp->slice_routes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u;
}

static inline uint32_t tp_pair_sum_fits(const SparkTpDeviceCollectiveImplementation *imp, uint64_t elements)
{
    if (tp_scatter_ready(imp) == 0u || imp->pair_share == 0)
        return 0u;
    if (elements / imp->tp_degree > imp->pair_share_elements)
        return 0u;
    return SparkTpMeshAllReducePairFirst(
        elements, imp->tp_degree, imp->slot_bytes, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u ? 1u : 0u;
}

static inline void tp_hw_direct_chunks(
    const SparkTpDeviceCollectiveImplementation *imp,
    const TpRoundPlan *p,
    uint64_t *chunks_out,
    uint64_t *phases_out)
{
    uint64_t chunks = SparkTpMeshDirectChunks(p->elements, imp->tp_degree, p->op, imp->slot_bytes);
    uint64_t phases = SparkTpMeshDirectPhasesPerChunk(p->elements, imp->tp_degree, p->op, p->routes);
    if (SparkTpMeshDirectPipelined(p->elements, imp->tp_degree, p->op, imp->slot_bytes) != 0u &&
        (p->routes & SPARK_TP_MESH_ROUTES_PAIR) == 0u) {
        uint64_t local_el = SparkTpMeshDirectLocalElements(p->elements, imp->tp_degree, p->op);
        uint64_t extra = (p->routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u
            ? SPARK_TP_MESH_PAIR_FIRST_GATHER_EXTRA_ROUNDS
            : 1u;
        chunks = SparkTpMeshPipelineChunks(local_el, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) + extra;
    }
    if (phases == 2u && (p->routes & SPARK_TP_MESH_ROUTES_PEER) != 0u) {
        uint64_t local_el = SparkTpMeshDirectLocalElements(p->elements, imp->tp_degree, p->op);
        uint64_t cap = SparkTpMeshDirectPeerCapacity(imp->tp_degree, SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
        chunks = (local_el - 1u) / cap + 1u;
    }
    *chunks_out = chunks;
    *phases_out = phases;
}

static inline uint64_t tp_scatter_chunks(
    const SparkTpDeviceCollectiveImplementation *imp,
    const TpRoundPlan *p)
{
    if ((p->routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u)
        return SparkTpMeshPairFirstScatterChunks(
            p->elements / imp->tp_degree, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) + 2u;
    if (imp->hardware_wait != 0u &&
        SparkTpMeshScatterPipelined(p->elements, imp->tp_degree, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u)
        return SparkTpMeshPipelineChunks(
            p->elements / imp->tp_degree, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) + 1u;
    return SparkTpMeshScatterChunks(p->elements, imp->tp_degree, SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
}

static inline uint64_t tp_alltoall_chunks(
    const SparkTpDeviceCollectiveImplementation *imp,
    const TpRoundPlan *p)
{
    if ((p->routes & SPARK_TP_MESH_ROUTES_PEER) == 0u)
        return SparkTpMeshAllToAllChunks(p->elements, imp->tp_degree, imp->slot_bytes);
    if (SparkTpMeshAllToAllPipelined(p->elements, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u)
        return SparkTpMeshPipelineChunks(p->elements, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) + 1u;
    return SparkTpMeshAllToAllPeerChunks(p->elements, SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
}

static inline SparkStatus tp_calc_phases(
    const SparkTpDeviceCollectiveImplementation *imp,
    TpRoundPlan *p)
{
    uint32_t width = 2u;
    uint64_t chunks;
    uint64_t phases;

    if (p->elements == 0u || p->rounds == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (p->op == 2u)
        width = 8u;
    else if (p->op == 1u)
        width = 4u;
    chunks = (p->elements - 1u) / ((imp->slot_bytes - 16u) / width) + 1u;
    phases = 2u * SparkTpMeshTreeLevels(imp->tp_degree);
    if (imp->hardware_wait != 0u)
        tp_hw_direct_chunks(imp, p, &chunks, &phases);
    if (p->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16) {
        if (p->elements < imp->tp_degree)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        chunks = tp_scatter_chunks(imp, p);
        phases = 1u;
    }
    if (p->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL) {
        chunks = tp_alltoall_chunks(imp, p);
        phases = 1u;
        if (chunks == 0u)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (phases > UINT32_MAX)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    if (phases != 0u && chunks > UINT32_MAX / phases)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    if (phases * chunks > UINT32_MAX / (uint64_t)p->rounds)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    p->phases = phases * chunks * (uint64_t)p->rounds;
    return SPARK_STATUS_OK;
}

static const char *const g_tp_path_names[] = {
    "none", "host-round", "tree", "direct", "rsag-slice", "rsag-peer",
    "all-to-all-scatter", "all-to-all-peer", "reduce-scatter-peer",
    "direct-pipelined", "pair-gather", "reduce-scatter-pipelined",
    "pair-first-reduce-scatter", "pair-first-all-gather"
};

static inline void tp_log_path(
    SparkTpDeviceCollectiveImplementation *imp,
    uint32_t op,
    uint32_t path,
    uint64_t phases,
    uint64_t elements)
{
    if (op > SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 || path >= 32u)
        return;
    if ((imp->path_logged[op] & (uint32_t)(UINT64_C(1) << path)) != 0u)
        return;
    imp->path_logged[op] |= (uint32_t)(UINT64_C(1) << path);
    fprintf(stderr,
        "MESH-PATH rank=%u band=%u degree=%u operation=%u path=%s phases=%" PRIu64 " elements=%" PRIu64 " capture=%u\n",
        imp->tp_rank, tp_band_idx(imp), imp->tp_degree, op,
        g_tp_path_names[path], phases, elements, imp->capture_armed);
}

static inline uint32_t tp_device_path(
    const SparkTpDeviceCollectiveImplementation *imp,
    const TpRoundPlan *p)
{
    uint32_t peer = (p->routes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u;
    if (imp->hardware_wait == 0u)
        return 2u;
    if (p->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16) {
        if ((p->routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u)
            return 12u;
        return SparkTpMeshScatterPipelined(
            p->elements, imp->tp_degree, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u ? 11u : 8u;
    }
    if (p->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL)
        return 6u + peer;
    if (SparkTpMeshDirectPhasesPerChunk(p->elements, imp->tp_degree, p->op, p->routes) == 2u)
        return 4u + peer;
    if (p->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER && (p->routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u)
        return 13u;
    if (p->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER && (p->routes & SPARK_TP_MESH_ROUTES_PAIR) != 0u)
        return 10u;
    if (SparkTpMeshDirectPipelined(p->elements, imp->tp_degree, p->op, imp->slot_bytes) != 0u)
        return 9u;
    return 3u;
}

static inline SparkStatus tp_prepare_device_rounds(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    const TpRoundPlan *p)
{
    tp_log_path(imp, p->op, tp_device_path(imp, p), p->phases, p->elements);
    if (imp->f32_scratch_bytes < imp->slot_bytes) {
        if (imp->capture_armed != 0u || tp_ensure_f32_scratch(imp, imp->slot_bytes) != SPARK_STATUS_OK)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    uint32_t need_reset = imp->capture_armed == 0u || imp->hardware_wait == 0u;
    uint32_t not_pending_def = tp_deferred(imp, sub) == 0u || imp->deferred_rounds == 0u;
    if (need_reset != 0u && not_pending_def != 0u) {
        if (SparkGpuMemsetAsync(
                (uint8_t *)imp->round_control + SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUNDS_DONE * sizeof(uint64_t),
                0, sizeof(uint64_t), sub->cuda_stream) != 0)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline void tp_apply_pair_gather(SparkTpDeviceCollectiveImplementation *imp, TpRoundPlan *p)
{
    if (p->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER && imp->pair_gather != 0u) {
        p->routes |= SPARK_TP_MESH_ROUTES_PAIR;
        if (imp->pair_only_streak == 0u && imp->tp_degree >= 2u && (imp->tp_degree & 1u) == 0u)
            p->routes |= SPARK_TP_MESH_ROUTES_PAIR_ONLY;
        if (p->stage != SPARK_TP_MESH_STAGE_PUBLISH)
            imp->pair_only_streak = (p->routes & SPARK_TP_MESH_ROUTES_PAIR_ONLY) != 0u ? 1u : 0u;
    } else if (p->stage != SPARK_TP_MESH_STAGE_PUBLISH) {
        imp->pair_only_streak = 0u;
    }
}

static inline SparkStatus tp_apply_gather_plan(
    const SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    TpRoundPlan *p)
{
    if (p->elements > UINT64_MAX / imp->tp_degree || sub->local_device == sub->full_device)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    p->elements *= imp->tp_degree;
    if ((p->routes & SPARK_TP_MESH_ROUTES_PAIR) == 0u && imp->pair_link != 0u && tp_scatter_ready(imp) != 0u &&
        SparkTpMeshGatherPairFirst(
            p->elements, imp->tp_degree, imp->slot_bytes, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u) {
        p->routes |= SPARK_TP_MESH_ROUTES_PAIR_FIRST;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_apply_scatter_plan(
    const SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    TpRoundPlan *p)
{
    if (p->elements % (4u * (uint64_t)imp->tp_degree) != 0u || sub->local_device == sub->full_device)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (imp->pair_first != 0u && imp->pair_link != 0u &&
        SparkTpMeshScatterPairFirst(p->elements, imp->tp_degree, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u) {
        p->routes |= SPARK_TP_MESH_ROUTES_PAIR_FIRST;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_resolve_plan_routes(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    TpRoundPlan *p)
{
    SparkStatus st = SPARK_STATUS_OK;
    p->routes = imp->slice_routes;
    tp_apply_pair_gather(imp, p);
    if (p->op != 2u)
        p->elements *= tp_row_elems(imp, sub);
    if (p->op == 0u)
        st = tp_apply_gather_plan(imp, sub, p);
    else if (p->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16)
        st = tp_apply_scatter_plan(imp, sub, p);
    if (st != SPARK_STATUS_OK)
        return st;
    if (imp->hardware_wait != 0u && imp->mesh_device == 0)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_launch_device_plan(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    const TpRoundPlan *p)
{
    uint32_t band = tp_band_idx(imp);
    int32_t rc;
    if (imp->hardware_wait != 0u) {
        void *stg = (p->routes & SPARK_TP_MESH_ROUTES_PEER) != 0u
            ? imp->staging_device + (uint64_t)band * SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES
            : 0;
        rc = SparkTpMeshLaunchersRegistered->hardware(
            sub->cuda_stream, imp->mesh_device + imp->band_base, imp->slot_bytes,
            SPARK_WEIGHTD_MESH_SLOTS_PER_RANK,
            imp->mesh_device + SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band, imp->tp_rank),
            imp->mesh_device + SPARK_WEIGHTD_MESH_WAIT_ENTRY(band, imp->tp_rank),
            imp->round_control, imp->tp_rank, imp->tp_degree,
            sub->local_device, sub->full_device, imp->f32_scratch,
            p->elements, p->op, p->rounds, 1u, p->routes, stg, imp->round_timeout_ns, p->stage);
    } else {
        rc = SparkTpMeshLaunchersRegistered->tree(
            sub->cuda_stream, imp->mesh_buffer + imp->band_base, imp->slot_bytes,
            SPARK_WEIGHTD_MESH_SLOTS_PER_RANK,
            imp->mesh_buffer + SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band, imp->tp_rank),
            imp->mesh_buffer + SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, imp->tp_rank),
            imp->mesh_buffer + tp_cancel_cell_off(band),
            imp->round_control, imp->tp_rank, imp->tp_degree,
            sub->local_device, sub->full_device, imp->f32_scratch,
            p->elements, p->op, p->rounds, imp->round_timeout_ns);
    }
    if (rc != 0) {
        fprintf(stderr, "MESH-LAUNCH-FAIL rank=%u wait=%s cuda=%" PRId32 " (%s)\n",
            imp->tp_rank, imp->hardware_wait != 0u ? "hardware" : "spin", rc, SparkGpuGetErrorString(rc));
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_verify_device_rounds(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op,
    uint32_t rounds)
{
    SparkStatus st = tp_read_control(imp, sub->cuda_stream);
    if (st != SPARK_STATUS_OK)
        return st;
    if (imp->round_control_host.error_word != 0u || imp->round_control_host.rounds_done != rounds) {
        fprintf(stderr,
            "MESH-DEVICE-ROUND-FAILED rank=%u band=%u op=%u rows=%u "
            "seq=%" PRIu64 " err=%" PRIu64 " done=%" PRIu64 " exp=%u\n",
            imp->tp_rank, tp_band_idx(imp), op, sub->logical_sequence_count,
            imp->round_control_host.seq, imp->round_control_host.error_word,
            imp->round_control_host.rounds_done, rounds);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_run_device_rounds(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op,
    uint32_t rounds,
    uint32_t stage)
{
    TpRoundPlan p = {sub->active_sequence_count, UINT64_C(0), rounds, 0u, (uint8_t)op, (uint8_t)stage};
    SparkStatus st;

    imp->stats_cached = 0u;
    imp->settle_queued = 0u;
    st = tp_resolve_plan_routes(imp, sub, &p);
    if (st == SPARK_STATUS_OK)
        st = tp_calc_phases(imp, &p);
    if (st == SPARK_STATUS_OK && stage != SPARK_TP_MESH_STAGE_COMPLETE)
        st = tp_prepare_device_rounds(imp, sub, &p);
    if (st == SPARK_STATUS_OK)
        st = tp_launch_device_plan(imp, sub, &p);
    if (st != SPARK_STATUS_OK || stage == SPARK_TP_MESH_STAGE_PUBLISH)
        return st;
    if (imp->capture_armed != 0u) {
        if (p.phases > UINT32_MAX || imp->capture_rounds > UINT32_MAX - (uint32_t)p.phases)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        imp->capture_rounds += (uint32_t)p.phases;
        return SPARK_STATUS_OK;
    }
    if (tp_deferred(imp, sub) != 0u) {
        if (imp->deferred_rounds > UINT64_MAX - (uint64_t)rounds)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        imp->deferred_rounds += rounds;
        return SPARK_STATUS_OK;
    }
    return tp_verify_device_rounds(imp, sub, op, rounds);
}

static inline uint64_t tp_round_bytes(
    const SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op)
{
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64)
        return (uint64_t)sub->active_sequence_count * 8u;
    return (uint64_t)sub->active_sequence_count * tp_row_elems(imp, sub) * 2u;
}

static inline uint32_t tp_host_round(
    const SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op)
{
    if (imp->hardware_wait != 0u || sub->logical_sequence_count != 1u)
        return 0u;
    return tp_round_bytes(imp, sub, op) + 16u <= imp->slot_bytes ? 1u : 0u;
}

static inline uint32_t tp_host_combine_missing(const SparkTpDeviceCollectiveImplementation *imp, uint32_t op)
{
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16)
        return imp->combine_bf16 == 0 ? 1u : 0u;
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64)
        return imp->combine_u64_max == 0 ? 1u : 0u;
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER)
        return imp->combine_gather_bf16 == 0 ? 1u : 0u;
    return 0u;
}

static inline SparkStatus tp_round_admit(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op)
{
    SparkStatus status;
    if (imp->mesh_buffer == 0)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    if (tp_host_round(imp, sub, op) != 0u && tp_host_combine_missing(imp, op) != 0u)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    status = tp_use_stream(imp, sub->cuda_stream);
    if (status != SPARK_STATUS_OK)
        return status;
    if (imp->chain_key != UINT64_C(0)) {
        if (imp->round_index + UINT64_C(1) >= (UINT64_C(1) << SPARK_TP_DEVICE_COLLECTIVE_CHAIN_ROUND_BITS))
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        return tp_ensure_cells(imp);
    }
    if (imp->round_rebased == 0u) {
        status = tp_rebase(imp, 1u);
        if (status != SPARK_STATUS_OK)
            return status;
    }
    if (imp->round_seq + UINT64_C(1) >= imp->round_wave_limit)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    imp->round_seq++;
    return tp_ensure_cells(imp);
}

static inline void tp_report_wait_timeout(const SparkTpDeviceCollectiveImplementation *imp, uint64_t slot_index)
{
    uint64_t kerr = UINT64_C(0);
    uint64_t kdiag = UINT64_C(0);
    (void)SparkGpuMemcpy(&kerr, imp->error_word, sizeof(kerr), SPARK_GPU_COPY_DEVICE_TO_HOST);
    (void)SparkGpuMemcpy(&kdiag, imp->diag_word, sizeof(kdiag), SPARK_GPU_COPY_DEVICE_TO_HOST);
    fprintf(stderr,
        "MESH-WAIT-KERNEL-TIMEOUT rank=%u slot=%" PRIu64 " err=%" PRIu64 " diag=%" PRIx64 "\n",
        imp->tp_rank, slot_index, kerr, kdiag);
}

static inline SparkStatus tp_round_captured(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint64_t bytes,
    uint64_t parity)
{
    uint32_t band = tp_band_idx(imp);
    uint64_t slot_idx = (uint64_t)imp->tp_rank * SPARK_WEIGHTD_MESH_SLOTS_PER_RANK + parity;
    uint8_t *slot = tp_peer_slot(imp, imp->tp_rank, parity);
    uint8_t *shipped = imp->mesh_buffer + SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, imp->tp_rank);
    uint8_t *doorbell = imp->mesh_buffer + SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band, imp->tp_rank);
    volatile uint64_t *cancel = tp_cancel_cell(imp, band);
    uint32_t peer_mask = (uint32_t)((UINT64_C(1) << imp->tp_degree) - UINT64_C(1)) &
        ~(uint32_t)(UINT64_C(1) << imp->tp_rank);

    if (SparkTpMeshLaunchersRegistered->copy_down(
            sub->cuda_stream, slot, sub->local_device, bytes, shipped, imp->round_control,
            cancel, imp->round_timeout_ns) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (SparkTpMeshLaunchersRegistered->publish(
            sub->cuda_stream, doorbell, imp->seq_cell, imp->epoch_cell, imp->round_seq_device,
            bytes, slot_idx, (uint64_t)SPARK_WEIGHTD_MESH_SLOTS_PER_RANK,
            slot + imp->slot_bytes - 8u, imp->error_word, peer_mask) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (SparkTpMeshLaunchersRegistered->wait(
            sub->cuda_stream, imp->mesh_buffer + imp->band_base, imp->slot_bytes,
            imp->round_seq_device, SPARK_WEIGHTD_MESH_SLOTS_PER_RANK, imp->tp_rank, imp->tp_degree,
            imp->error_word, tp_spin_budget_ns(imp), imp->diag_word, cancel,
            imp->cancel_expected, imp->arrival_ring) != 0) {
        tp_report_wait_timeout(imp, slot_idx);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    imp->capture_rounds++;
    return SPARK_STATUS_OK;
}

static inline uint64_t tp_heartbeat(uint64_t *hb)
{
    uint64_t now_ns = SparkMonotonicNs();
    if (now_ns - *hb < UINT64_C(5000000000))
        return UINT64_C(0);
    *hb = now_ns;
    return now_ns;
}

static inline SparkStatus tp_wait_ship_ack(
    SparkTpDeviceCollectiveImplementation *imp,
    uint32_t band,
    uint64_t slot_idx,
    uint64_t deadline)
{
    volatile uint64_t *shipped_cell = (volatile uint64_t *)(
        imp->mesh_buffer + SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, imp->tp_rank));
    volatile uint64_t *cancel_cell = tp_cancel_cell(imp, band);
    uint64_t hb = SparkMonotonicNs();

    if (imp->publish_ack_prev == 0u)
        return SPARK_STATUS_OK;
    while (*shipped_cell != imp->publish_ack_prev) {
        uint64_t now_ns = tp_heartbeat(&hb);
        if (now_ns != UINT64_C(0)) {
            fprintf(stderr,
                "ROUND-HEARTBEAT rank=%u phase=ship-ack want=%" PRIu64 " got=%" PRIu64 " slot=%" PRIu64 "\n",
                imp->tp_rank, imp->publish_ack_prev, (uint64_t)*shipped_cell, slot_idx);
        }
        uint64_t cur_cancel = tp_cancel_read(cancel_cell);
        if (cur_cancel != imp->cancel_seen) {
            imp->cancel_seen = cur_cancel;
            imp->cancel_expected_seeded = 0u;
            return SPARK_STATUS_BUSY;
        }
        if (SparkWeightdClientAlive(imp->client) == 0u)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        if (SparkMonotonicNs() >= deadline)
            return SPARK_STATUS_BUSY;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_round_readback(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint64_t bytes,
    uint64_t slot_idx)
{
    int32_t failed = SparkGpuMemcpyAsync(
        (void *)imp->published_host_cell, imp->round_control,
        SPARK_TP_MESH_ROUND_CONTROL_BYTES, SPARK_GPU_COPY_DEVICE_TO_HOST, sub->cuda_stream) != 0;
    if (failed == 0)
        failed = SparkGpuStreamSynchronize(sub->cuda_stream) != 0;
    if (failed != 0) {
        fprintf(stderr, "MESH-READBACK-FAIL rank=%u bytes=%" PRIu64 " slot=%" PRIu64 " cuda=%s\n",
            imp->tp_rank, bytes, slot_idx, SparkGpuGetErrorString(SparkGpuGetLastError()));
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    tp_report_records(imp, imp->published_host_cell);
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_round_publish(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint64_t bytes,
    uint64_t parity,
    uint64_t *published_out)
{
    uint32_t band = tp_band_idx(imp);
    uint64_t slot_idx = (uint64_t)imp->tp_rank * SPARK_WEIGHTD_MESH_SLOTS_PER_RANK + parity;
    uint8_t *slot = tp_peer_slot(imp, imp->tp_rank, parity);
    uint8_t *shipped = imp->mesh_buffer + SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, imp->tp_rank);
    volatile uint64_t *entry = (volatile uint64_t *)(
        imp->mesh_buffer + SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band, imp->tp_rank));
    uint32_t peer_mask = (uint32_t)((UINT64_C(1) << imp->tp_degree) - UINT64_C(1)) &
        ~(uint32_t)(UINT64_C(1) << imp->tp_rank);
    SparkStatus st;

    if (SparkTpMeshLaunchersRegistered->copy_down(
            sub->cuda_stream, slot, sub->local_device, bytes, shipped, imp->round_control,
            imp->mesh_buffer + tp_cancel_cell_off(band), imp->round_timeout_ns) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (SparkTpMeshLaunchersRegistered->publish(
            sub->cuda_stream, (volatile void *)entry, imp->seq_cell, imp->epoch_cell,
            imp->round_seq_device, bytes, slot_idx, (uint64_t)SPARK_WEIGHTD_MESH_SLOTS_PER_RANK,
            slot + imp->slot_bytes - 8u, imp->error_word, peer_mask) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    st = tp_round_readback(imp, sub, bytes, slot_idx);
    if (st != SPARK_STATUS_OK)
        return st;
    if (imp->published_host_cell[SPARK_TP_MESH_ROUND_CONTROL_WORD_ERROR] != 0u)
        return SPARK_STATUS_BUSY;
    *published_out = imp->published_host_cell[SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUND_SEQ];
    imp->publish_ack_prev = *published_out;
    imp->cell_mirror = *published_out & UINT64_C(0xffffffff);
    return SPARK_STATUS_OK;
}

static inline uint32_t tp_scan_peers(
    const SparkTpDeviceCollectiveImplementation *imp,
    uint64_t parity,
    uint64_t published,
    uint32_t *peer_passed)
{
    uint32_t passed = 0u;
    for (uint32_t step = 1u; step < imp->tp_degree; step++) {
        uint32_t peer_rank = SparkWeightdMeshSchedulePeer(imp->tp_rank, imp->tp_degree, step);
        uint32_t peer = peer_rank < imp->tp_rank ? peer_rank : peer_rank - 1u;
        volatile uint64_t *end_word = (volatile uint64_t *)(
            tp_peer_slot(imp, peer_rank, parity) + imp->slot_bytes - 8u);
        uint64_t val = *end_word;
        if (peer_passed[peer] == 0u && (val >> UINT64_C(32)) == (published >> UINT64_C(32)) && val >= published) {
            peer_passed[peer] = 1u;
            passed++;
        }
    }
    return passed;
}

static inline SparkStatus tp_wait_peers(
    SparkTpDeviceCollectiveImplementation *imp,
    uint64_t parity,
    uint64_t published,
    uint64_t deadline)
{
    uint32_t band = tp_band_idx(imp);
    volatile uint64_t *cancel_cell = tp_cancel_cell(imp, band);
    uint32_t remaining = imp->tp_degree - 1u;
    uint32_t peer_passed[SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE] = {0u};
    uint64_t hb = SparkMonotonicNs();

    while (remaining != 0u) {
        (void)tp_heartbeat(&hb);
        uint64_t cur_cancel = tp_cancel_read(cancel_cell);
        if (cur_cancel != imp->cancel_seen) {
            imp->cancel_seen = cur_cancel;
            imp->cancel_expected_seeded = 0u;
            return SPARK_STATUS_BUSY;
        }
        if (SparkWeightdClientAlive(imp->client) == 0u)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        if (SparkMonotonicNs() >= deadline)
            return SPARK_STATUS_BUSY;
        remaining -= tp_scan_peers(imp, parity, published, peer_passed);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_round_spin(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint64_t bytes,
    uint64_t parity)
{
    uint64_t deadline = SparkMonotonicNs() + tp_spin_budget_ns(imp);
    uint64_t slot_idx = (uint64_t)imp->tp_rank * SPARK_WEIGHTD_MESH_SLOTS_PER_RANK + parity;
    uint64_t published = UINT64_C(0);
    SparkStatus st;

    if (bytes == UINT64_C(0) || slot_idx >= (uint64_t)SPARK_WEIGHTD_MESH_SLOTS_PER_BAND)
        return SPARK_STATUS_BUSY;
    st = tp_wait_ship_ack(imp, tp_band_idx(imp), slot_idx, deadline);
    if (st == SPARK_STATUS_OK)
        st = tp_round_publish(imp, sub, bytes, parity, &published);
    if (st == SPARK_STATUS_OK)
        st = tp_wait_peers(imp, parity, published, deadline);
    return st;
}

static inline SparkStatus tp_combine_serial(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op,
    uint64_t bytes,
    uint64_t parity)
{
    if (SparkGpuMemsetAsync(sub->full_device, 0, (size_t)bytes, sub->cuda_stream) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    for (uint32_t peer = 0u; peer < imp->tp_degree; peer++) {
        uint8_t *src = tp_peer_slot(imp, peer, parity);
        SparkStatus st;
        if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64)
            st = imp->combine_u64_max(
                imp->combine_context, (uint64_t *)sub->full_device, (const uint64_t *)src,
                sub->active_sequence_count, sub->cuda_stream);
        else
            st = imp->combine_bf16(
                imp->combine_context, sub->full_device, src,
                sub->active_sequence_count, tp_row_elems(imp, sub), sub->cuda_stream);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_round_combine(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op,
    uint64_t bytes,
    uint64_t parity)
{
    const void *srcs[SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE];
    for (uint32_t peer = 0u; peer < imp->tp_degree; peer++)
        srcs[peer] = tp_peer_slot(imp, peer, parity);
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER)
        return imp->combine_gather_bf16(
            imp->combine_context, sub->full_device, srcs, imp->tp_degree,
            sub->active_sequence_count, tp_row_elems(imp, sub), sub->cuda_stream);
    if (op != SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64 && imp->combine_fused_bf16 != 0)
        return imp->combine_fused_bf16(
            imp->combine_context, sub->full_device, srcs, imp->tp_degree,
            sub->active_sequence_count, tp_row_elems(imp, sub), sub->cuda_stream);
    return tp_combine_serial(imp, sub, op, bytes, parity);
}

static inline SparkStatus tp_run_round(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op)
{
    uint64_t bytes = tp_round_bytes(imp, sub, op);
    SparkStatus st = tp_round_admit(imp, sub, op);
    if (st != SPARK_STATUS_OK)
        return st;
    if (tp_host_round(imp, sub, op) == 0u) {
        st = tp_run_device_rounds(imp, sub, op, 1u, SPARK_TP_MESH_STAGE_ALL);
        if (st == SPARK_STATUS_OK && imp->chain_key != UINT64_C(0))
            imp->round_index++;
        return st;
    }
    tp_log_path(imp, op, 1u, 1u, bytes / 2u);
    uint64_t cur_cell = imp->capture_armed != 0u ? imp->cell_mirror + imp->capture_rounds : imp->cell_mirror;
    uint64_t parity = cur_cell & (uint64_t)(SPARK_WEIGHTD_MESH_SLOTS_PER_RANK - 1u);
    st = imp->capture_armed != 0u
        ? tp_round_captured(imp, sub, bytes, parity)
        : tp_round_spin(imp, sub, bytes, parity);
    if (st == SPARK_STATUS_OK)
        st = tp_round_combine(imp, sub, op, bytes, parity);
    if (st != SPARK_STATUS_OK)
        return st;
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64 && imp->error_word != 0) {
        if (SparkTpMeshLaunchersRegistered->guard(sub->cuda_stream, imp->error_word, sub->full_device) != 0)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (imp->chain_key != UINT64_C(0))
        imp->round_index++;
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_validate_submission(
    const SparkTpDeviceCollective *collective,
    const SparkTpDeviceCollectiveSubmission *sub)
{
    SparkTpDeviceCollectiveImplementation *imp;
    if (collective == 0 || collective->implementation == 0 || sub == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (atomic_load_explicit(&imp->completion_stop, memory_order_acquire) != 0u)
        return SPARK_STATUS_BUSY;
    if (sub->abi_version != SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION || sub->descriptor_bytes != sizeof(*sub))
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if (sub->local_device == 0 || sub->full_device == 0 || sub->cuda_stream == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (sub->active_sequence_count == 0u || sub->logical_sequence_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (sub->active_sequence_count > collective->max_active_sequence_count ||
        sub->row_elements > collective->local_hidden_dimension)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ((sub->flags & ~SPARK_TP_DEVICE_COLLECTIVE_SUBMISSION_KNOWN_FLAGS) != 0u || sub->ordinal == UINT64_MAX)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_run_pair_allreduce(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub)
{
    SparkTpDeviceCollectiveSubmission scatter = *sub;
    SparkTpDeviceCollectiveSubmission gather = *sub;
    SparkStatus status;
    scatter.full_device = imp->pair_share;
    gather.local_device = imp->pair_share;
    gather.active_sequence_count = 1u;
    gather.row_elements = (uint32_t)((uint64_t)sub->active_sequence_count * tp_row_elems(imp, sub) / imp->tp_degree);
    imp->pair_first = 1u;
    status = tp_run_round(imp, &scatter, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16);
    imp->pair_first = 0u;
    if (status != SPARK_STATUS_OK)
        return status;
    return tp_run_round(imp, &gather, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER);
}

static inline SparkStatus tp_normalize_submit_op(
    const SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t *op_io,
    uint32_t *pair_out,
    uint32_t *first_out)
{
    uint32_t op = *op_io;
    *pair_out = 0u;
    *first_out = 0u;
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_REDUCE_SCATTER_SUM_BF16) {
        op = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16;
        *first_out = imp->hardware_wait != 0u && imp->mesh_device != 0 ? 1u : 0u;
    } else if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER) {
        if ((imp->tp_degree & 1u) != 0u)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        op = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER;
        *pair_out = imp->hardware_wait != 0u && imp->mesh_device != 0 ? 1u : 0u;
    }
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL) {
        if (sub->local_device == sub->full_device)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        if (imp->slice_routes == 0u)
            SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 && tp_scatter_ready(imp) == 0u)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    *op_io = op;
    return SPARK_STATUS_OK;
}

#define TP_SUBMIT_FLAG_PAIR 1u
#define TP_SUBMIT_FLAG_FIRST 2u
#define TP_SUBMIT_FLAG_PAIR_SUM 4u

static inline SparkStatus tp_prepare_submit_op(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t *op_io,
    uint32_t *flags_out)
{
    uint32_t pair = 0u;
    uint32_t first = 0u;
    uint32_t flags = 0u;
    SparkStatus st;
    if (*op_io > SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (imp->mesh_buffer == 0)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    if (imp->split_state != 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (*op_io == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16) {
        flags |= TP_SUBMIT_FLAG_PAIR_SUM;
        *op_io = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16;
        if (tp_pair_sum_fits(imp, (uint64_t)sub->active_sequence_count * tp_row_elems(imp, sub)) == 0u)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    st = tp_normalize_submit_op(imp, sub, op_io, &pair, &first);
    if (pair != 0u)
        flags |= TP_SUBMIT_FLAG_PAIR;
    if (first != 0u)
        flags |= TP_SUBMIT_FLAG_FIRST;
    *flags_out = flags;
    return st;
}

static inline SparkStatus tp_submit_internal(
    SparkTpDeviceCollective *collective,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op)
{
    SparkTpDeviceCollectiveImplementation *imp;
    SparkStatus st = tp_validate_submission(collective, sub);
    uint32_t flags = 0u;
    uint32_t reserved = 0u;

    if (st != SPARK_STATUS_OK)
        return st;
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    st = tp_prepare_submit_op(imp, sub, &op, &flags);
    if (st != SPARK_STATUS_OK)
        return st;
    if (imp->capture_armed == 0u && sub->completion_function == 0 && tp_deferred(imp, sub) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkTpDeviceCollectiveSubmission round = *sub;
    if (imp->capture_armed == 0u && round.completion_function != 0) {
        if (tp_comp_reserve(imp) == 0u)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        reserved = 1u;
    }
    uint64_t started_ns = SparkMonotonicNs();
    imp->pair_gather = (flags & TP_SUBMIT_FLAG_PAIR) != 0u ? 1u : 0u;
    imp->pair_first = (flags & TP_SUBMIT_FLAG_FIRST) != 0u ? 1u : 0u;
    st = (flags & TP_SUBMIT_FLAG_PAIR_SUM) != 0u ? tp_run_pair_allreduce(imp, &round) : tp_run_round(imp, &round, op);
    imp->pair_gather = 0u;
    imp->pair_first = 0u;
    imp->round_ns_total += SparkMonotonicNs() - started_ns;
    imp->round_count++;
    if (reserved != 0u) {
        if (st == SPARK_STATUS_OK)
            tp_comp_publish(imp, &round, SPARK_STATUS_OK);
        else
            tp_comp_unreserve(imp);
    }
    return st;
}

static inline SparkStatus tp_arm_round_loop(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t round_count)
{
    static const uint64_t zero_pair[2] = {UINT64_C(0), UINT64_C(0)};
    uint64_t parity = imp->cell_mirror & (uint64_t)(SPARK_WEIGHTD_MESH_SLOTS_PER_RANK - 1u);
    memset(&imp->round_control_host, 0, sizeof(imp->round_control_host));
    imp->round_control_host.slot_cursor = parity;
    imp->round_control_host.rounds_total = round_count;
    imp->round_control_host.rounds_done = 0u;
    imp->round_control_host.round_seq = imp->publish_ack_prev;
    imp->round_control_host.cancel_expected = imp->cancel_seen;
    imp->round_control_host.deadline_ns = tp_spin_budget_ns(imp);
    if (SparkGpuMemcpyAsync(
            imp->round_control, &imp->round_control_host,
            6u * sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE, sub->cuda_stream) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (SparkGpuMemcpyAsync(
            (uint8_t *)imp->round_control + SPARK_TP_MESH_ROUND_CONTROL_WORD_ERROR * sizeof(uint64_t),
            zero_pair, sizeof(zero_pair), SPARK_GPU_COPY_HOST_TO_DEVICE, sub->cuda_stream) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_run_host_round_loop(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t round_count,
    uint64_t bytes)
{
    uint32_t band = tp_band_idx(imp);
    SparkStatus st = tp_ensure_cells(imp);
    if (st == SPARK_STATUS_OK)
        st = tp_arm_round_loop(imp, sub, round_count);
    if (st != SPARK_STATUS_OK)
        return st;
    uint64_t started_ns = SparkMonotonicNs();
    int32_t rc = SparkTpMeshLaunchersRegistered->round_loop(
        sub->cuda_stream, imp->mesh_buffer + imp->band_base, imp->slot_bytes,
        SPARK_WEIGHTD_MESH_SLOTS_PER_RANK,
        (volatile void *)(imp->mesh_buffer + SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band, imp->tp_rank)),
        (void *)(imp->mesh_buffer + SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, imp->tp_rank)),
        (volatile void *)(imp->mesh_buffer + tp_cancel_cell_off(band)),
        imp->round_control, imp->tp_rank, imp->tp_degree,
        sub->local_device, sub->full_device, bytes);
    if (rc != 0 || SparkGpuStreamSynchronize(sub->cuda_stream) != 0 ||
        SparkGpuMemcpy(
            &imp->round_control_host, imp->round_control,
            sizeof(imp->round_control_host), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    tp_report_records(imp, (volatile uint64_t *)(void *)&imp->round_control_host);
    imp->round_ns_total += SparkMonotonicNs() - started_ns;
    uint64_t done = imp->round_control_host.rounds_done;
    if (done > (uint64_t)round_count)
        done = (uint64_t)round_count;
    imp->round_index += done;
    imp->round_count += done;
    imp->publish_ack_prev = imp->round_control_host.round_seq;
    imp->round_seq = imp->round_control_host.seq;
    imp->cell_mirror = imp->round_control_host.seq;
    if (imp->round_control_host.rounds_done >= round_count && imp->round_control_host.error_word == UINT64_C(0))
        return SPARK_STATUS_OK;
    uint64_t cur_cancel = tp_cancel_read(tp_cancel_cell(imp, band));
    if (cur_cancel != imp->cancel_seen) {
        imp->cancel_seen = cur_cancel;
        imp->cancel_expected_seeded = 0u;
    }
    return SPARK_STATUS_BUSY;
}

static inline SparkStatus tp_enqueue_rounds_body(
    SparkTpDeviceCollective *collective,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t round_count)
{
    SparkTpDeviceCollectiveImplementation *imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    SparkStatus st;
    if (round_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (imp->mesh_buffer == 0 || imp->split_state != 0u || imp->capture_armed != 0u)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    if (sub->completion_function == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    uint32_t is_host = tp_host_round(imp, sub, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16);
    if (is_host != 0u && imp->combine_bf16 == 0)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    st = tp_use_stream(imp, sub->cuda_stream);
    if (st != SPARK_STATUS_OK)
        return st;
    if (imp->chain_key == UINT64_C(0))
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    if (imp->round_index + (uint64_t)round_count >= (UINT64_C(1) << SPARK_TP_DEVICE_COLLECTIVE_CHAIN_ROUND_BITS))
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    if (is_host == 0u) {
        st = tp_ensure_cells(imp);
        if (st != SPARK_STATUS_OK)
            return st;
        imp->round_control_host.rounds_done = 0u;
        uint64_t started_ns = SparkMonotonicNs();
        st = tp_run_device_rounds(
            imp, sub, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
            round_count, SPARK_TP_MESH_STAGE_ALL);
        imp->round_ns_total += SparkMonotonicNs() - started_ns;
        uint64_t done = imp->round_control_host.rounds_done;
        if (done > (uint64_t)round_count)
            done = (uint64_t)round_count;
        imp->round_index += done;
        imp->round_count += done;
        return st;
    }
    uint64_t bytes = (uint64_t)sub->active_sequence_count * tp_row_elems(imp, sub) * 2u;
    if ((bytes & UINT64_C(3)) != UINT64_C(0))
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    tp_log_path(imp, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, 1u, round_count, bytes / 2u);
    return tp_run_host_round_loop(imp, sub, round_count, bytes);
}

#endif
