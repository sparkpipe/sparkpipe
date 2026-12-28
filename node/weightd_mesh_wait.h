#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_WAIT_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_WAIT_H

#include "weightd_mesh_sq.h"

static uint32_t wm_has_pending(void)
{
    if (weightd_mesh.send_pending_total != 0u)
        return 1u;
    return weightd_mesh.hybrid_deferred_count != 0u ? 1u : 0u;
}

static uint32_t wm_hybrid_trig_pending(void)
{
    SparkWeightdMeshHybridCtrl *ctrl;
    uint32_t hidx;
    uint64_t issued;
    if (weightd_mesh.hybrid_active == 0u)
        return 0u;
    ctrl = wm_hybrid_ctrl_ptr();
    if (ctrl == 0 || weightd_mesh.hybrid_owner_band >= SPARK_WEIGHTD_MESH_BANDS)
        return 0u;
    if (ctrl->owner_rank >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return 0u;
    hidx = weightd_mesh.hybrid_owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + ctrl->owner_rank;
    issued = weightd_mesh.issued[hidx];
    if (__atomic_load_n(&ctrl->trigger[0].seq, __ATOMIC_ACQUIRE) > issued)
        return 1u;
    return __atomic_load_n(&ctrl->trigger[1].seq, __ATOMIC_ACQUIRE) > issued ? 1u : 0u;
}

static uint32_t wm_has_doorbell_work(void)
{
    uint32_t index;
    uint32_t alternate;
    if (weightd_mesh.hybrid_deferred_count != 0u || wm_hybrid_trig_pending() != 0u)
        return 1u;
    for (index = 0u; index < SPARK_WEIGHTD_MESH_CELLS; index++) {
        for (alternate = 0u; alternate < 2u; alternate++) {
            const volatile uint64_t *entry = wm_doorbell_at(index, alternate);
            if (entry[0] > weightd_mesh.issued[index] && entry[1] != 0u)
                return 1u;
        }
    }
    return 0u;
}

static uint32_t wm_has_wait_work(void)
{
    uint32_t index;
    if (weightd_mesh.recv_buffer == 0)
        return 0u;
    for (index = 0u; index < SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS; index++) {
        const SparkWeightdMeshWaitRequest *req =
            (const SparkWeightdMeshWaitRequest *)((const uint8_t *)weightd_mesh.recv_buffer +
            SPARK_WEIGHTD_MESH_WAIT_OFFSET +
            (uint64_t)index * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
        if (__atomic_load_n(&req->request_id, __ATOMIC_ACQUIRE) > weightd_mesh.wait_terminal[index])
            return 1u;
    }
    return 0u;
}

static void wm_gate_closed(
    uint32_t index, uint32_t band, const SparkWeightdMeshWaitRequest *req,
    uint64_t now_ns, uint32_t first)
{
    const SparkWeightdMeshTopology *topology = &weightd_mesh.lane_topology[band / 2u];
    SparkWeightdMeshTiming *timing = &weightd_mesh.timing;
    uint64_t started = weightd_mesh.wait_started[index];
    uint64_t waited = now_ns >= started ? now_ns - started : 0u;
    uint32_t start = (uint32_t)req->tag == 1u ? 1u : 0u;
    uint32_t closer = first != 0u
        ? topology->physical_ranks[topology->local_rank] : weightd_mesh.last_peer[index];
    SparkLatencyAdd(&timing->gate, started, now_ns);
    if (start != 0u)
        SparkLatencyAdd(&timing->start, started, now_ns);
    if (first != 0u) {
        timing->self++;
        timing->start_self += start;
    } else {
        timing->last[closer]++;
        timing->start_last[closer] += start;
        if (weightd_mesh.previous_arrival_ns[index] != 0u) {
            timing->excess_ns[closer] +=
                weightd_mesh.arrival_ns[index] - weightd_mesh.previous_arrival_ns[index];
        }
    }
    if (waited > timing->worst_ns) {
        timing->worst_ns = waited;
        timing->worst_tag = req->tag;
        timing->worst_closer = closer;
    }
}

static void wm_record_peer_arrival(
    uint32_t index, uint32_t peer, uint32_t physical, uint64_t start, uint64_t now_ns)
{
    if ((weightd_mesh.arrived[index] & (UINT64_C(1) << peer)) != 0u)
        return;
    weightd_mesh.arrived[index] |= UINT64_C(1) << peer;
    weightd_mesh.last_peer[index] = physical;
    weightd_mesh.previous_arrival_ns[index] = weightd_mesh.arrival_ns[index];
    weightd_mesh.arrival_ns[index] = now_ns;
    SparkLatencyAdd(&weightd_mesh.timing.lag[physical], start, now_ns);
}

static uint32_t wm_peers_arrived(
    uint32_t index, const SparkWeightdMeshWaitRequest *req,
    uint64_t now_ns, uint32_t first, uint64_t *diag)
{
    uint32_t band = index / SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    const SparkWeightdMeshTopology *topology = &weightd_mesh.lane_topology[band / 2u];
    uint64_t ring = (req->tag - 1u) & (SPARK_WEIGHTD_MESH_SLOTS_PER_RANK - 1u);
    uint32_t rec = SPARK_WEIGHTD_MESH_RECORD_OF(index, req->tag);
    uint64_t start = weightd_mesh.publish_seq[rec] == req->tag
        ? weightd_mesh.publish_ns[rec] : weightd_mesh.wait_started[index];
    uint32_t peer;
    uint32_t complete = 1u;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_RANKS_PER_BAND; peer++) {
        uint64_t slot;
        uint64_t tail;
        if ((req->peer_mask & (UINT64_C(1) << peer)) == 0u)
            continue;
        slot = (uint64_t)band * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND +
            (uint64_t)peer * SPARK_WEIGHTD_MESH_SLOTS_PER_RANK + ring;
        tail = __atomic_load_n((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer +
            (slot + 1u) * SPARK_WEIGHTD_MESH_SLOT_BYTES - 8u), __ATOMIC_ACQUIRE);
        if (tail != req->tag) {
            if (complete != 0u)
                *diag = tail;
            complete = 0u;
            continue;
        }
        wm_record_peer_arrival(index, peer, topology->physical_ranks[peer], start, now_ns);
    }
    if (complete != 0u)
        wm_gate_closed(index, band, req, now_ns, first);
    return complete;
}

static uint32_t wm_wait_req_valid(
    const SparkWeightdMeshWaitRequest *req, uint32_t band, uint32_t rank, uint64_t now_ns)
{
    const SparkWeightdMeshTopology *topology = &weightd_mesh.lane_topology[band / 2u];
    uint32_t logical_mask = (1u << topology->rank_count) - 1u;
    if (req->version != SPARK_WEIGHTD_MESH_WAIT_VERSION || req->timeout_ns == 0u || now_ns == 0u)
        return 0u;
    if (topology->rank_count == 0u || rank != topology->local_rank)
        return 0u;
    if (weightd_mesh.lane_activity[band / 2u] == 0u || weightd_mesh.mesh_ready == 0u)
        return 0u;
    if (req->tag != 0u && (uint32_t)req->tag == 0u)
        return 0u;
    if (req->kind == SPARK_WEIGHTD_MESH_WAIT_SHIPPED)
        return req->peer_mask == 0u ? 1u : 0u;
    if (req->kind != SPARK_WEIGHTD_MESH_WAIT_PEERS)
        return 0u;
    if (req->tag == 0u || req->peer_mask == 0u)
        return 0u;
    if ((req->peer_mask & ~(uint64_t)logical_mask) != 0u)
        return 0u;
    return (req->peer_mask & (UINT64_C(1) << rank)) == 0u ? 1u : 0u;
}

static uint32_t wm_wait_check_shipped(
    uint32_t index, const SparkWeightdMeshWaitRequest *req,
    uint64_t now_ns, uint64_t *error, uint64_t *diag)
{
    uint32_t band = index / SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t rank = index % SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t complete;
    const SparkWeightdMeshTransfer *failure;
    *diag = __atomic_load_n((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, rank)), __ATOMIC_ACQUIRE);
    complete = (req->tag == 0u || *diag == req->tag) ? 1u : 0u;
    failure = complete == 0u ? wm_cell_failure(index) : 0;
    if (failure != 0) {
        *error = failure->failed == SPARK_WEIGHTD_MESH_TRANSFER_PEER_RESET
            ? (SPARK_WEIGHTD_MESH_WAIT_ERROR_PEER_RESET | failure->reset_peer)
            : UINT64_MAX;
    }
    if (complete != 0u)
        SparkLatencyAdd(&weightd_mesh.timing.credit, weightd_mesh.wait_started[index], now_ns);
    return complete;
}

typedef struct WmWaitEval {
    uint64_t now_ns;
    uint64_t error;
    uint64_t diag;
    uint32_t index;
    uint8_t first;
} WmWaitEval;

static uint32_t wm_wait_eval_req(const SparkWeightdMeshWaitRequest *req, WmWaitEval *ev)
{
    uint32_t band = ev->index / SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t rank = ev->index % SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint64_t cancel = __atomic_load_n((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_DOORBELL_OFFSET +
        (uint64_t)(SPARK_WEIGHTD_MESH_DOORBELL_CELL_CANCEL + 2u * band) *
        SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES), __ATOMIC_ACQUIRE);
    if (req->upstream_error != 0u) {
        ev->error = req->upstream_error;
        return 0u;
    }
    if (wm_wait_req_valid(req, band, rank, ev->now_ns) == 0u) {
        ev->error = UINT64_MAX;
        return 0u;
    }
    if (cancel != req->cancel_expected) {
        ev->error = SPARK_WEIGHTD_MESH_WAIT_ERROR_CANCELLED | req->tag;
        ev->diag = cancel;
        return 0u;
    }
    if (ev->error != 0u)
        return 0u;
    if (req->kind == SPARK_WEIGHTD_MESH_WAIT_SHIPPED)
        return wm_wait_check_shipped(ev->index, req, ev->now_ns, &ev->error, &ev->diag);
    return wm_peers_arrived(ev->index, req, ev->now_ns, (uint32_t)ev->first, &ev->diag);
}

static void wm_wait_poll_one(uint32_t index, uint64_t now_ns, uint32_t *outstanding)
{
    SparkWeightdMeshWaitRequest *req =
        (SparkWeightdMeshWaitRequest *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_WAIT_OFFSET + (uint64_t)index * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
    uint64_t id = __atomic_load_n(&req->request_id, __ATOMIC_ACQUIRE);
    uint32_t complete;
    WmWaitEval ev = {now_ns, 0u, 0u, index, 0u};
    if (id == 0u || id <= weightd_mesh.wait_terminal[index])
        return;
    (*outstanding)++;
    ev.first = weightd_mesh.wait_seen[index] != id ? 1u : 0u;
    if (ev.first != 0u) {
        if (weightd_mesh.wait_seen[index] > weightd_mesh.wait_terminal[index])
            ev.error = UINT64_MAX;
        weightd_mesh.wait_seen[index] = id;
        weightd_mesh.wait_started[index] = now_ns;
        weightd_mesh.arrived[index] = 0u;
        weightd_mesh.arrival_ns[index] = 0u;
        weightd_mesh.previous_arrival_ns[index] = 0u;
    }
    complete = wm_wait_eval_req(req, &ev);
    if (complete == 0u && ev.error == 0u &&
        now_ns - weightd_mesh.wait_started[index] >= req->timeout_ns)
        ev.error = req->tag != 0u ? req->tag : UINT64_MAX;
    if (complete != 0u || ev.error != 0u) {
        weightd_mesh.wait_terminal[index] = id;
        __atomic_store_n(&req->error, ev.error, __ATOMIC_RELAXED);
        __atomic_store_n(&req->diag, ev.diag, __ATOMIC_RELAXED);
        __atomic_store_n(&req->ready, 1u, __ATOMIC_RELEASE);
    }
}

static uint32_t wm_wait_poll_range(uint64_t now_ns, uint32_t first, uint32_t end)
{
    uint32_t index;
    uint32_t outstanding = 0u;
    if (weightd_mesh.recv_buffer == 0)
        return 0u;
    for (index = first; index < end; index++)
        wm_wait_poll_one(index, now_ns, &outstanding);
    return outstanding;
}

static uint32_t wm_wait_poll(uint64_t now_ns)
{
    return wm_wait_poll_range(now_ns, 0u, SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS);
}

static void wm_dormant_wait(void)
{
    struct timespec wake;
    if (SparkMonotonicNs() - weightd_mesh.work_ns < SPARK_WEIGHTD_MESH_DORMANT_AFTER_NS)
        return;
    if (clock_gettime(CLOCK_REALTIME, &wake) != 0)
        return;
    wake.tv_nsec += SPARK_WEIGHTD_MESH_DORMANT_POLL_NS;
    if (wake.tv_nsec >= INT64_C(1000000000)) {
        wake.tv_sec++;
        wake.tv_nsec -= INT64_C(1000000000);
    }
    (void)pthread_cond_timedwait(
        &SparkWeightdMeshActivityCondition, &SparkWeightdMeshWireLock, &wake);
}

static uint32_t wm_should_sleep_idle(void)
{
    uint32_t has_wait = wm_has_wait_work();
    if (weightd_mesh.mesh_ready == 0u && has_wait == 0u)
        return 1u;
    if (weightd_mesh.activity_owners != 0u || has_wait != 0u)
        return 0u;
    return (wm_has_pending() == 0u && wm_has_doorbell_work() == 0u) ? 1u : 0u;
}

static void wm_wait_for_activity(void)
{
    wm_wire_acquire();
    while (__atomic_load_n(&SparkWeightdMeshDoorbellStop, __ATOMIC_ACQUIRE) == 0u &&
        wm_should_sleep_idle() != 0u)
        pthread_cond_wait(&SparkWeightdMeshActivityCondition, &SparkWeightdMeshWireLock);
    if (__atomic_load_n(&SparkWeightdMeshDoorbellStop, __ATOMIC_ACQUIRE) == 0u)
        wm_dormant_wait();
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
}

#endif
