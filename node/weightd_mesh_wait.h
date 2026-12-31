#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_WAIT_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_WAIT_H
#include "sparkpipe/spark_dry.h"
#include "weightd_mesh_sq.h"

#define wm_has_pending() (weightd_mesh.send_pending_total || weightd_mesh.hybrid_deferred_count)

static uint32_t wm_hybrid_trig_pending(void)
{
    const SparkWeightdMeshHybridCtrl *c = wm_hybrid_ctrl_ptr();
    uint32_t hidx;
    if (!weightd_mesh.hybrid_active || !wm_hybrid_owner_cell(&hidx))
        return 0u;
    uint64_t is = weightd_mesh.issued[hidx];
    return SP_AL(&c->trigger[0].seq) > is || SP_AL(&c->trigger[1].seq) > is;
}

static uint32_t wm_has_doorbell_work(void)
{
    if (weightd_mesh.hybrid_deferred_count || wm_hybrid_trig_pending())
        return 1u;
    SP_FOR(idx, SPARK_WEIGHTD_MESH_CELLS) {
        SP_FOR(alt, 2u) {
            const volatile uint64_t *e = wm_doorbell_at(idx, alt);
            if (SP_AL(&e[0]) > weightd_mesh.issued[idx] && SP_RLX(&e[1]))
                return 1u;
        }
    }
    return 0u;
}

static uint32_t wm_has_wait_work(void)
{
    if (!weightd_mesh.recv_buffer)
        return 0u;
    const uint8_t *base = (const uint8_t *)weightd_mesh.recv_buffer + SPARK_WEIGHTD_MESH_WAIT_OFFSET;
    SP_FOR(i, SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS) {
        const SparkWeightdMeshWaitRequest *r =
            (const SparkWeightdMeshWaitRequest *)(base + (uint64_t)i * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
        if (SP_AL(&r->request_id) > weightd_mesh.wait_terminal[i])
            return 1u;
    }
    return 0u;
}

static void wm_gate_closed(uint32_t idx, uint32_t band, uint64_t tag, uint64_t now_ns, uint32_t first)
{
    const SparkWeightdMeshTopology *top = &weightd_mesh.lane_topology[band / 2u];
    SparkWeightdMeshTiming *tm = &weightd_mesh.timing;
    uint64_t st = weightd_mesh.wait_started[idx], w = now_ns >= st ? now_ns - st : 0u;
    uint32_t is1 = (uint32_t)tag == 1u;
    uint32_t cl = first ? top->physical_ranks[top->local_rank] : weightd_mesh.last_peer[idx];
    SparkLatencyAdd(&tm->gate, st, now_ns);
    if (is1)
        SparkLatencyAdd(&tm->start, st, now_ns);
    if (first) {
        tm->self++;
        tm->start_self += is1;
    } else {
        tm->last[cl]++;
        tm->start_last[cl] += is1;
        if (weightd_mesh.previous_arrival_ns[idx])
            tm->excess_ns[cl] += weightd_mesh.arrival_ns[idx] - weightd_mesh.previous_arrival_ns[idx];
    }
    if (w > tm->worst_ns) {
        tm->worst_ns = w;
        tm->worst_tag = tag;
        tm->worst_closer = cl;
    }
}

static uint32_t wm_peers_arrived(
    uint32_t idx, const SparkWeightdMeshWaitRequest *req, uint64_t now_ns, uint32_t first, uint64_t *diag)
{
    uint32_t band = idx / SPARK_WEIGHTD_MESH_RANKS_PER_BAND, rec = SPARK_WEIGHTD_MESH_RECORD_OF(idx, req->tag), ok = 1u;
    const SparkWeightdMeshTopology *top = &weightd_mesh.lane_topology[band / 2u];
    uint64_t ring = (req->tag - 1u) & (SPARK_WEIGHTD_MESH_SLOTS_PER_RANK - 1u);
    uint64_t st = weightd_mesh.publish_seq[rec] == req->tag ? weightd_mesh.publish_ns[rec]
        : weightd_mesh.wait_started[idx];
    SP_FOR(p, SPARK_WEIGHTD_MESH_RANKS_PER_BAND) {
        if (!(req->peer_mask & (1ULL << p)))
            continue;
        uint64_t slot = (uint64_t)band * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND +
            (uint64_t)p * SPARK_WEIGHTD_MESH_SLOTS_PER_RANK + ring;
        uint64_t tail = SP_AL((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer +
            (slot + 1u) * SPARK_WEIGHTD_MESH_SLOT_BYTES - 8u));
        if (tail != req->tag) {
            if (ok)
                *diag = tail;
            ok = 0u;
        } else if (!(weightd_mesh.arrived[idx] & (1ULL << p))) {
            uint32_t ph = top->physical_ranks[p];
            weightd_mesh.arrived[idx] |= 1ULL << p;
            weightd_mesh.last_peer[idx] = ph;
            weightd_mesh.previous_arrival_ns[idx] = weightd_mesh.arrival_ns[idx];
            weightd_mesh.arrival_ns[idx] = now_ns;
            SparkLatencyAdd(&weightd_mesh.timing.lag[ph], st, now_ns);
        }
    }
    if (ok)
        wm_gate_closed(idx, band, req->tag, now_ns, first);
    return ok;
}

static uint32_t wm_wait_req_valid(
    const SparkWeightdMeshWaitRequest *r, uint32_t band, uint32_t rank, uint64_t now_ns)
{
    const SparkWeightdMeshTopology *top = &weightd_mesh.lane_topology[band / 2u];
    if (r->version != SPARK_WEIGHTD_MESH_WAIT_VERSION || !r->timeout_ns || !now_ns || !top->rank_count)
        return 0u;
    if (rank != top->local_rank || !weightd_mesh.lane_activity[band / 2u] || !SP_AL(&weightd_mesh.mesh_ready))
        return 0u;
    if (r->tag && !(uint32_t)r->tag)
        return 0u;
    if (r->kind == SPARK_WEIGHTD_MESH_WAIT_SHIPPED)
        return r->peer_mask == 0u;
    if (r->kind != SPARK_WEIGHTD_MESH_WAIT_PEERS || !r->tag || !r->peer_mask)
        return 0u;
    return !(r->peer_mask & (~(uint64_t)((1u << top->rank_count) - 1u) | (1ULL << rank)));
}

typedef struct WmWaitEval {
    uint64_t now_ns, error, diag;
    uint32_t index, first;
} WmWaitEval;

static uint32_t wm_wait_eval_req(const SparkWeightdMeshWaitRequest *r, WmWaitEval *ev)
{
    uint32_t band = ev->index / SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t rank = ev->index % SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint64_t cancel = SP_AL((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_DOORBELL_OFFSET +
        (uint64_t)(SPARK_WEIGHTD_MESH_DOORBELL_CELL_CANCEL + 2u * band) *
        SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES));
    if (r->upstream_error || !wm_wait_req_valid(r, band, rank, ev->now_ns)) {
        ev->error = r->upstream_error ? r->upstream_error : UINT64_MAX;
        return 0u;
    }
    if (cancel != r->cancel_expected) {
        ev->error = SPARK_WEIGHTD_MESH_WAIT_ERROR_CANCELLED | r->tag;
        ev->diag = cancel;
        return 0u;
    }
    if (ev->error)
        return 0u;
    if (r->kind != SPARK_WEIGHTD_MESH_WAIT_SHIPPED)
        return wm_peers_arrived(ev->index, r, ev->now_ns, ev->first, &ev->diag);
    ev->diag = SP_AL((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, rank)));
    uint32_t ok = !r->tag || ev->diag == r->tag;
    const SparkWeightdMeshTransfer *f = ok ? 0 : wm_cell_failure(ev->index);
    if (f)
        ev->error = f->failed == SPARK_WEIGHTD_MESH_TRANSFER_PEER_RESET
            ? (SPARK_WEIGHTD_MESH_WAIT_ERROR_PEER_RESET | f->reset_peer) : UINT64_MAX;
    if (ok)
        SparkLatencyAdd(&weightd_mesh.timing.credit, weightd_mesh.wait_started[ev->index], ev->now_ns);
    return ok;
}

static void wm_wait_poll_one(uint32_t idx, uint64_t now_ns, uint32_t *out)
{
    SparkWeightdMeshWaitRequest *r = (SparkWeightdMeshWaitRequest *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_WAIT_OFFSET + (uint64_t)idx * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
    uint64_t id = SP_AL(&r->request_id);
    if (!id || id <= weightd_mesh.wait_terminal[idx])
        return;
    (*out)++;
    WmWaitEval ev = {now_ns, 0u, 0u, idx, weightd_mesh.wait_seen[idx] != id};
    if (ev.first) {
        if (weightd_mesh.wait_seen[idx] > weightd_mesh.wait_terminal[idx])
            ev.error = UINT64_MAX;
        weightd_mesh.wait_seen[idx] = id;
        weightd_mesh.wait_started[idx] = now_ns;
        weightd_mesh.arrived[idx] = weightd_mesh.arrival_ns[idx] = weightd_mesh.previous_arrival_ns[idx] = 0u;
    }
    uint32_t ok = wm_wait_eval_req(r, &ev);
    if (!ok && !ev.error && now_ns - weightd_mesh.wait_started[idx] >= r->timeout_ns)
        ev.error = r->tag ? r->tag : UINT64_MAX;
    if (ok || ev.error) {
        weightd_mesh.wait_terminal[idx] = id;
        SP_SRX(&r->error, ev.error);
        SP_SRX(&r->diag, ev.diag);
        SP_AS(&r->ready, 1u);
    }
}

static uint32_t wm_wait_poll_range(uint64_t now_ns, uint32_t first, uint32_t end)
{
    uint32_t out = 0u;
    if (weightd_mesh.recv_buffer)
        for (uint32_t i = first; i < end; i++)
            wm_wait_poll_one(i, now_ns, &out);
    return out;
}

#define wm_wait_poll(n) wm_wait_poll_range((n), 0u, SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS)

static void wm_dormant_wait(void)
{
    struct timespec w;
    if (WM_NOW - weightd_mesh.work_ns < SPARK_WEIGHTD_MESH_DORMANT_AFTER_NS || clock_gettime(CLOCK_MONOTONIC, &w))
        return;
    w.tv_nsec += SPARK_WEIGHTD_MESH_DORMANT_POLL_NS;
    if (w.tv_nsec >= INT64_C(1000000000)) {
        w.tv_sec++;
        w.tv_nsec -= INT64_C(1000000000);
    }
    pthread_cond_timedwait(&SparkWeightdMeshActivityCondition, &SparkWeightdMeshWireLock, &w);
}

static uint32_t wm_should_sleep_idle(void)
{
    uint32_t hw = wm_has_wait_work();
    if (!SP_AL(&weightd_mesh.mesh_ready) && !hw)
        return 1u;
    if (weightd_mesh.activity_owners || hw)
        return 0u;
    return !wm_has_pending() && !wm_has_doorbell_work();
}

static void wm_wait_for_activity(void)
{
    wm_cond_ready();
    WM_WLK;
    while (!SP_AL(&SparkWeightdMeshDoorbellStop) && wm_should_sleep_idle())
        pthread_cond_wait(&SparkWeightdMeshActivityCondition, &SparkWeightdMeshWireLock);
    if (!SP_AL(&SparkWeightdMeshDoorbellStop))
        wm_dormant_wait();
    WM_WUL;
}
#endif
