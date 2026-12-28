#include "weightd_mesh_post.h"

static uint32_t wm_topology_ranks_valid(const SparkWeightdMeshTopology *topology)
{
    uint32_t rank;
    uint32_t mask = 0u;
    for (rank = 0u; rank < topology->rank_count; rank++) {
        uint32_t physical = topology->physical_ranks[rank];
        if (physical >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND || (mask & (1u << physical)) != 0u)
            return 0u;
        if ((weightd_mesh.rank_mask & (1u << physical)) == 0u)
            return 0u;
        mask |= 1u << physical;
    }
    return topology->physical_ranks[topology->local_rank] == weightd_mesh.local_rank ? 1u : 0u;
}
static uint32_t wm_topology_changed(uint32_t lane, const SparkWeightdMeshTopology *topology)
{
    const SparkWeightdMeshTopology *cur = &weightd_mesh.lane_topology[lane];
    if (cur->rank_count == 0u)
        return 0u;
    if (cur->rank_count != topology->rank_count || cur->local_rank != topology->local_rank)
        return 1u;
    return memcmp(cur->physical_ranks, topology->physical_ranks,
        (size_t)topology->rank_count * sizeof(uint32_t)) != 0 ? 1u : 0u;
}

SparkStatus SparkWeightdMeshLaneConfigure(
    uint32_t lane, const SparkWeightdMeshTopology *topology)
{
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t reason;
    uint32_t where = 0u;
    uint32_t changed;
    if (lane >= SPARK_WEIGHTD_MESH_MAX_LANES || topology == 0 ||
        topology->rank_count > SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (topology->rank_count == 0u)
        return SPARK_STATUS_OK;
    if (topology->local_rank >= topology->rank_count)
        return SPARK_STATUS_INVALID_ARGUMENT;
    wm_wire_acquire();
    if (wm_topology_ranks_valid(topology) == 0u) {
        pthread_mutex_unlock(&SparkWeightdMeshWireLock);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    changed = wm_topology_changed(lane, topology);
    reason = wm_lane_check_locked(lane, &where);
    if (reason != 0u) {
        wm_lane_busy_locked(lane, reason, where);
        status = changed != 0u ? SPARK_STATUS_UNSUPPORTED : SPARK_STATUS_BUSY;
        pthread_mutex_unlock(&SparkWeightdMeshWireLock);
        return status;
    }
    if (changed != 0u) {
        fprintf(stderr, "WD-LANE-TOPOLOGY rank=%u lane=%u ranks=%u->%u local=%u->%u\n",
            weightd_mesh.local_rank, lane, weightd_mesh.lane_topology[lane].rank_count,
            topology->rank_count, weightd_mesh.lane_topology[lane].local_rank,
            topology->local_rank);
    }
    weightd_mesh.lane_busy_logged[lane] = 0u;
    wm_hybrid_revoke_locked();
    wm_lane_reset_locked(lane);
    weightd_mesh.lane_topology[lane] = *topology;
    weightd_mesh.configured_lane_mask |= 1u << lane;
    wm_lane_plan_build(lane);
    wm_hybrid_refresh_locked(2u * lane);
    wm_advertise_lane(lane);
    wm_changed();
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMeshSetActivity(uint32_t lane, uint32_t active)
{
    SparkStatus status = SPARK_STATUS_OK;
    wm_wire_acquire();
    if (active > 1u || lane >= SPARK_WEIGHTD_MESH_MAX_LANES ||
        weightd_mesh.lane_topology[lane].rank_count == 0u) {
        status = SPARK_STATUS_INVALID_ARGUMENT;
    } else if (active != 0u && weightd_mesh.mesh_ready == 0u) {
        status = SPARK_STATUS_BUSY;
    } else if (active != 0u && weightd_mesh.activity_owners == UINT32_MAX) {
        status = SPARK_STATUS_CAPACITY_EXCEEDED;
    } else if (active == 0u && weightd_mesh.lane_activity[lane] == 0u) {
        status = SPARK_STATUS_INVALID_ARGUMENT;
    } else {
        if (active != 0u) {
            weightd_mesh.activity_owners++;
            weightd_mesh.lane_activity[lane]++;
        } else {
            weightd_mesh.activity_owners--;
            weightd_mesh.lane_activity[lane]--;
        }
        wm_hybrid_refresh_locked(active != 0u ? 2u * lane : weightd_mesh.hybrid_owner_band);
        wm_wake();
    }
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    return status;
}
uint32_t SparkWeightdMeshReady(void)
{
    return __atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE);
}
static void wm_status_fill_lanes(SparkWeightdIpcMeshStatusResult *result)
{
    uint32_t lane;
    for (lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++) {
        const SparkWeightdMeshTopology *topology = &weightd_mesh.lane_topology[lane];
        SparkWeightdMeshLaneStatus *st = &result->lanes[lane];
        uint32_t rank;
        uint32_t idx;
        uint32_t end = 2u * (lane + 1u) * SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
        uint32_t where = 0u;
        st->rank_count = topology->rank_count;
        st->local_rank = topology->local_rank;
        for (rank = 0u; rank < topology->rank_count; rank++) {
            st->packed_ranks |=
                (uint64_t)(topology->physical_ranks[rank] & 0xfu) << (4u * rank);
            st->physical_mask |= 1u << topology->physical_ranks[rank];
        }
        st->flags = topology->rank_count != 0u ? SPARK_WEIGHTD_MESH_LANE_CONFIGURED : 0u;
        st->activity = weightd_mesh.lane_activity[lane];
        for (idx = 2u * lane * SPARK_WEIGHTD_MESH_RANKS_PER_BAND; idx < end; idx++) {
            st->failed_cells += wm_cell_failed(idx);
            st->pending_cells += wm_cell_pending(idx);
        }
        st->busy_reason = wm_lane_check_locked(lane, &where);
        st->busy_index = where;
        st->configure_status = st->busy_reason != 0u ? SPARK_STATUS_BUSY : SPARK_STATUS_OK;
    }
}
static void wm_status_fill_counters(SparkWeightdIpcMeshStatusResult *result)
{
    result->counters[0] = weightd_mesh.stat_trywire;
    result->counters[1] = weightd_mesh.stat_record_failures;
    result->counters[2] = weightd_mesh.stat_record_invalid;
    result->counters[3] = weightd_mesh.stat_wire_failures;
    result->counters[4] = weightd_mesh.stat_rewires;
    result->counters[5] = weightd_mesh.stat_unready;
    result->counters[6] = weightd_mesh.stat_repairs;
    result->counters[7] = __atomic_load_n(&weightd_mesh.send_ok, __ATOMIC_RELAXED);
    result->counters[8] = __atomic_load_n(&weightd_mesh.send_err, __ATOMIC_RELAXED);
    result->counters[9] = weightd_mesh.stat_peer_resets;
    result->counters[10] = weightd_mesh.stat_peer_reset_bits;
    result->counters[11] = weightd_mesh.stat_lane_resets;
}
static void wm_status_fill_locked_peers(SparkWeightdIpcMeshStatusResult *result)
{
    uint32_t peer;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        uint32_t rank = peer < weightd_mesh.local_rank ? peer : peer + 1u;
        if ((weightd_mesh.rank_mask & (1u << rank)) == 0u)
            continue;
        result->peers[rank].wired_boot_ns = weightd_mesh.wired_boot_ns[peer];
        result->peers[rank].send_pending = weightd_mesh.send_pending[peer];
        result->peers[rank].rpc_pending = weightd_mesh.rpc_pending[peer];
        result->peers[rank].last_ok_mono_ns = weightd_mesh.peer_last_ok_ns[peer];
        result->peers[rank].last_err_mono_ns = weightd_mesh.peer_last_err_ns[peer];
        result->peers[rank].cq_err_since_ok = weightd_mesh.peer_cq_err_since_ok[peer];
    }
}

SparkStatus SparkWeightdMeshStatusFill(SparkWeightdIpcMeshStatusResult *result)
{
    uint32_t peer;
    if (result == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    result->pair_rank = UINT32_MAX;
    if (__atomic_load_n(&weightd_mesh.mesh_active, __ATOMIC_ACQUIRE) == 0u) {
        result->mesh_state = SPARK_WEIGHTD_MESH_STATE_DISABLED;
        return SPARK_STATUS_OK;
    }
    result->local_rank = weightd_mesh.local_rank;
    result->rank_mask = weightd_mesh.rank_mask;
    result->boot_ns = weightd_mesh.boot_ns;
    if (weightd_mesh.pair_protection_domain != 0 && weightd_mesh.second_rail == 0u)
        result->pair_rank = weightd_mesh.local_rank ^ 1u;
    result->now_mono_ns = SparkMonotonicNs();
    result->peers[weightd_mesh.local_rank].state = SPARK_WEIGHTD_MESH_PEER_SELF;
    result->wired_mask = 1u << weightd_mesh.local_rank;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        uint32_t rank = peer < weightd_mesh.local_rank ? peer : peer + 1u;
        if ((weightd_mesh.rank_mask & (1u << rank)) == 0u)
            continue;
        result->peers[rank].state = weightd_mesh.peer_state[peer];
        result->peers[rank].record_status = weightd_mesh.peer_record_status[peer];
        result->peers[rank].qp_flags = weightd_mesh.peer_qp_flags[peer];
        result->peers[rank].record_boot_ns = weightd_mesh.peer_record_boot_ns[peer];
        result->peers[rank].since_mono_ns = weightd_mesh.peer_since_ns[peer];
        if (weightd_mesh.peer_state[peer] == SPARK_WEIGHTD_MESH_PEER_WIRED)
            result->wired_mask |= 1u << rank;
    }
    wm_wire_acquire();
    result->mesh_state = __atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE) != 0u
        ? SPARK_WEIGHTD_MESH_STATE_READY : SPARK_WEIGHTD_MESH_STATE_WIRING;
    result->ready_since_mono_ns = weightd_mesh.ready_since_ns;
    result->mesh_generation = __atomic_load_n(&weightd_mesh.mesh_generation, __ATOMIC_RELAXED);
    wm_status_fill_counters(result);
    wm_status_fill_locked_peers(result);
    wm_status_fill_lanes(result);
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    return SPARK_STATUS_OK;
}

void SparkWeightdMeshStop(void)
{
    uint32_t removed;
    if (__atomic_load_n(&weightd_mesh.mesh_active, __ATOMIC_ACQUIRE) == 0u)
        return;
    __atomic_store_n(&SparkWeightdMeshDoorbellStop, 1u, __ATOMIC_RELEASE);
    wm_wire_acquire();
    pthread_cond_broadcast(&SparkWeightdMeshActivityCondition);
    while (__atomic_load_n(&SparkWeightdMeshDoorbellRunning, __ATOMIC_ACQUIRE) != 0u &&
        SparkWeightdMeshPollingThread == 0u)
        pthread_cond_wait(&SparkWeightdMeshActivityCondition, &SparkWeightdMeshWireLock);
    wm_hybrid_revoke_locked();
    wm_cleanup_resources();
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    removed = wm_ready_marker_remove(1u);
    fprintf(stderr, "WD-MESH-STOP rank=%u ready_marker_removed=%u\n",
        weightd_mesh.local_rank, removed);
}
static void wm_check_local_artifacts(void)
{
    char artifact_path[256];
    SparkWeightdMeshRecord own_record;
    SparkWeightdMeshRecord existing;
    int32_t artifact_fd = -1;
    uint32_t stale = 1u;
    __atomic_store_n(&weightd_mesh.artifact_check_ns, wm_realtime_ns(), __ATOMIC_RELAXED);
    if (wm_ready_marker_current() == 0u)
        wm_ready_marker_write();
    if (wm_format_record_path(artifact_path, sizeof(artifact_path), weightd_mesh.local_rank)) {
        do {
            artifact_fd = open(artifact_path, O_RDONLY);
        } while (artifact_fd < 0 && errno == EINTR);
    }
    if (artifact_fd >= 0) {
        memset(&existing, 0, sizeof(existing));
        if (wm_read_all(artifact_fd, &existing, sizeof(existing)) == 0 &&
            existing.magic == SPARK_WEIGHTD_MESH_MAGIC &&
            existing.boot_ns == weightd_mesh.boot_ns) {
            if (existing.wire_generation == weightd_mesh.wire_generation &&
                existing.recv_addr == (uint64_t)(uintptr_t)weightd_mesh.recv_buffer)
                stale = 0u;
        }
        (void)close(artifact_fd);
    }
    if (stale != 0u) {
        wm_fill_record(&own_record);
        (void)wm_write_record(&own_record);
    }
}

void SparkWeightdMeshPoll(void)
{
    uint64_t now_rt;
    uint64_t prev_rec;
    uint64_t prev_art;
    uint64_t cur_ok;
    uint64_t prev_log;
    if (__atomic_load_n(&weightd_mesh.mesh_active, __ATOMIC_ACQUIRE) == 0u)
        return;
    now_rt = wm_realtime_ns();
    prev_rec = __atomic_load_n(&weightd_mesh.record_check_ns, __ATOMIC_RELAXED);
    if (__atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE) == 0u) {
        wm_try_wire();
    } else if (now_rt - prev_rec >= UINT64_C(1000000000) &&
        __atomic_compare_exchange_n(&weightd_mesh.record_check_ns, &prev_rec,
            now_rt, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        wm_try_wire();
    }
    if (__atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE) == 0u)
        return;
    now_rt = wm_realtime_ns();
    prev_art = __atomic_load_n(&weightd_mesh.artifact_check_ns, __ATOMIC_RELAXED);
    if (now_rt - prev_art >= UINT64_C(1000000000) &&
        __atomic_compare_exchange_n(&weightd_mesh.artifact_check_ns, &prev_art,
            now_rt, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        wm_check_local_artifacts();
    if (__atomic_load_n(&SparkWeightdMeshDoorbellRunning, __ATOMIC_ACQUIRE) == 0u ||
        __atomic_load_n(&weightd_mesh.activity_owners, __ATOMIC_RELAXED) == 0u)
        wm_drain_cq();
    wm_repair_and_report();
    cur_ok = __atomic_load_n(&weightd_mesh.send_ok, __ATOMIC_RELAXED);
    prev_log = __atomic_load_n(&weightd_mesh.send_logged, __ATOMIC_RELAXED);
    if (cur_ok - prev_log >= UINT64_C(2048) &&
        __atomic_compare_exchange_n(&weightd_mesh.send_logged, &prev_log,
            cur_ok, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        fprintf(stderr, "WD-MESH-CQ ok=%" PRIu64 " err=%" PRIu64 "\n",
            cur_ok, __atomic_load_n(&weightd_mesh.send_err, __ATOMIC_RELAXED));
    }
}

uint64_t SparkWeightdMeshBufferAddress(void)
{
    return (uint64_t)(uintptr_t)weightd_mesh.recv_buffer;
}

int32_t SparkWeightdMeshBufferFd(void)
{
    return __atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE) != 0u
        ? (int32_t)fcntl(weightd_mesh.memfd, F_DUPFD_CLOEXEC, 0) : -1;
}

int32_t SparkWeightdMeshStagingFd(void)
{
    return (__atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE) != 0u && weightd_mesh.staging_mr != 0)
        ? (int32_t)fcntl(weightd_mesh.staging_memfd, F_DUPFD_CLOEXEC, 0) : -1;
}

static uint32_t wm_doorbell_read_once(uint32_t index, uint64_t snapshot[2][4])
{
    uint32_t alternate;
    uint32_t word;
    uint32_t agree = 1u;
    for (alternate = 0u; alternate < 2u; alternate++) {
        volatile uint64_t *cell = wm_doorbell_at(index, alternate);
        snapshot[alternate][0] = __atomic_load_n(&cell[0], __ATOMIC_ACQUIRE);
        for (word = 1u; word < 4u; word++)
            snapshot[alternate][word] = cell[word];
    }
    wm_load_barrier();
    for (alternate = 0u; alternate < 2u; alternate++) {
        volatile uint64_t *cell = wm_doorbell_at(index, alternate);
        agree &= snapshot[alternate][0] == __atomic_load_n(&cell[0], __ATOMIC_ACQUIRE) ? 1u : 0u;
        for (word = 1u; word < 4u; word++)
            agree &= snapshot[alternate][word] == cell[word] ? 1u : 0u;
    }
    return agree;
}

static uint32_t wm_doorbell_stable(uint32_t index, uint64_t snapshot[2][4])
{
    uint32_t tries;
    for (tries = 0u; tries < 64u; tries++) {
        if (wm_doorbell_read_once(index, snapshot) != 0u)
            return 1u;
    }
    return 0u;
}

static uint32_t wm_doorbell_stuck(
    uint32_t index, const char *phase, const WmSlotReq *req)
{
    weightd_mesh.doorbell_stuck[index]++;
    if (req->seq != weightd_mesh.doorbell_seen_seq[index]) {
        weightd_mesh.doorbell_seen_seq[index] = req->seq;
        weightd_mesh.doorbell_seen_ns[index] = req->now_ns;
        return 0u;
    }
    if (req->now_ns - weightd_mesh.doorbell_seen_ns[index] < SPARK_WEIGHTD_MESH_STUCK_LOG_NS ||
        req->now_ns - weightd_mesh.doorbell_logged_ns[index] < SPARK_WEIGHTD_MESH_STUCK_LOG_NS)
        return 0u;
    weightd_mesh.doorbell_logged_ns[index] = req->now_ns;
    fprintf(stderr,
        "WD-STUCK idx=%" PRIu64 " phase=%s seq=%" PRIu64 " posted=%" PRIu64
        " issued=%" PRIu64 " bytes=%" PRIu64 " slot=%" PRIu64
        " for_ms=%" PRIu64 " sweeps=%u\n",
        (uint64_t)index, phase, req->seq, weightd_mesh.doorbell_posted[index],
        weightd_mesh.issued[index], req->bytes, req->slot,
        (req->now_ns - weightd_mesh.doorbell_seen_ns[index]) / 1000000u,
        weightd_mesh.doorbell_stuck[index]);
    return 1u;
}

static void wm_transfer_stuck(uint32_t index, uint64_t seq)
{
    const SparkWeightdMeshTransfer *t =
        &weightd_mesh.transfers[SPARK_WEIGHTD_MESH_RECORD_OF(index, seq)];
    uint32_t peer;
    fprintf(stderr,
        "WD-TRANSFER-STUCK idx=%u seq=%" PRIu64 " record_seq=%" PRIu64
        " pending=%" PRIx64 " chained=%x failed=%u\n",
        index, seq, t->seq, t->pending, t->chained, t->failed);
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        const SparkWeightdMeshSendQueue *q = &weightd_mesh.send_queues[peer];
        if ((t->pending & (UINT64_C(0xf) << (peer * 4u))) == 0u)
            continue;
        fprintf(stderr,
            "WD-TRANSFER-PEER idx=%u peer=%u rank=%u qpn=%u produced=%u "
            "retired=%u completed=%u send_pending=%u chained_writes=%u\n",
            index, peer, peer < weightd_mesh.local_rank ? peer : peer + 1u,
            q->qpn, q->produced & 0xffffu, q->retired & 0xffffu,
            q->completed, weightd_mesh.send_pending[peer], t->chained_writes[peer]);
    }
}

static uint32_t wm_post_doorbell_cand(uint32_t index, const uint64_t cell[4], uint64_t now_ns)
{
    uint32_t band = index / SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t rank = index % SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t record = SPARK_WEIGHTD_MESH_RECORD_OF(index, cell[0]);
    SparkWeightdMeshRoute route;
    WmSlotReq req = {cell[0], cell[2], cell[1], now_ns, band, rank};
    route.word = cell[3];
    if (cell[2] >= SPARK_WEIGHTD_MESH_SLOTS_PER_BAND ||
        SparkWeightdMeshRouteFits(route, cell[1]) == 0u) {
        (void)wm_doorbell_stuck(index, "invalid", &req);
        return 0u;
    }
    if (route.fields.mode == SPARK_WEIGHTD_MESH_ROUTE_PEER &&
        weightd_mesh.lane_plan[band / 2u].valid != 0u) {
        uint64_t hoff = cell[1] + 8u <= SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES
            ? SPARK_WEIGHTD_MESH_STAGING_HALF_OFFSET(cell[2]) : 0u;
        __builtin_prefetch((const uint8_t *)weightd_mesh.staging_buffer +
            (uint64_t)band * SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES +
            weightd_mesh.lane_plan[band / 2u].peers[0].staging_peer_off + hoff, 0, 0);
    } else {
        uint64_t toff = route.fields.compact_tail != 0u
            ? cell[1] : SPARK_WEIGHTD_MESH_TAIL_OFFSET(route.fields.half);
        __builtin_prefetch((const uint8_t *)weightd_mesh.recv_buffer +
            ((uint64_t)band * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND + cell[2]) *
            SPARK_WEIGHTD_MESH_SLOT_BYTES + toff, 0, 0);
    }
    if (weightd_mesh.publish_seq[record] != cell[0]) {
        weightd_mesh.publish_seq[record] = cell[0];
        weightd_mesh.publish_ns[record] = now_ns;
    }
    return wm_post_slot(&req, route) == SPARK_STATUS_OK ? 1u : 0u;
}

static void wm_log_pending_stuck(uint32_t index, const WmSlotReq *req)
{
    if (wm_doorbell_stuck(index, "pending", req) != 0u)
        wm_transfer_stuck(index, req->seq);
}

static uint32_t wm_collect_doorbell_cands(
    uint64_t snapshot[2][4], uint64_t posted, uint64_t issued,
    uint32_t order[2], uint64_t *newest_out)
{
    uint32_t count = 0u;
    uint32_t alt;
    uint64_t newest = 0u;
    for (alt = 0u; alt < 2u; alt++) {
        if (snapshot[alt][0] <= posted || snapshot[alt][1] == 0u)
            continue;
        if (snapshot[alt][0] > newest)
            newest = snapshot[alt][0];
        if (snapshot[alt][0] > issued)
            order[count++] = alt;
    }
    if (count == 2u && snapshot[order[0]][0] > snapshot[order[1]][0]) {
        alt = order[0];
        order[0] = order[1];
        order[1] = alt;
    }
    *newest_out = newest;
    return count;
}

static uint32_t wm_doorbell_cell(uint32_t band, uint32_t rank, uint64_t now_ns)
{
    uint32_t index = band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + rank;
    uint64_t snapshot[2][4];
    uint64_t posted = weightd_mesh.doorbell_posted[index];
    uint64_t issued = weightd_mesh.issued[index];
    uint64_t s0 = __atomic_load_n(&wm_doorbell_at(index, 0u)[0], __ATOMIC_ACQUIRE);
    uint64_t s1 = __atomic_load_n(&wm_doorbell_at(index, 1u)[0], __ATOMIC_ACQUIRE);
    uint64_t newest = 0u;
    uint32_t order[2] = {0u, 0u};
    uint32_t count;
    uint32_t alt;
    uint32_t posted_any = 0u;
    if (s0 <= posted && s1 <= posted) {
        weightd_mesh.doorbell_stuck[index] = 0u;
        return 0u;
    }
    if (s0 <= issued && s1 <= issued) {
        WmSlotReq sreq = {s0 > s1 ? s0 : s1, 0u, 0u, now_ns, band, rank};
        wm_log_pending_stuck(index, &sreq);
        return 0u;
    }
    if (wm_doorbell_stable(index, snapshot) == 0u) {
        WmSlotReq ureq = {0u, 0u, 0u, now_ns, band, rank};
        (void)wm_doorbell_stuck(index, "unstable", &ureq);
        return weightd_mesh.doorbell_stuck[index] < SPARK_WEIGHTD_MESH_STUCK_LIVE_SWEEPS ? 1u : 0u;
    }
    count = wm_collect_doorbell_cands(snapshot, posted, issued, order, &newest);
    if (newest == 0u)
        return 0u;
    {
        WmSlotReq preq = {newest, 0u, 0u, now_ns, band, rank};
        wm_log_pending_stuck(index, &preq);
    }
    for (alt = 0u; alt < count; alt++) {
        if (wm_post_doorbell_cand(index, snapshot[order[alt]], now_ns) == 0u)
            break;
        posted_any = 1u;
    }
    return posted_any;
}

static uint32_t wm_doorbell_full_scan(uint64_t now_ns)
{
    uint32_t band;
    uint32_t rank;
    uint32_t work = 0u;
    weightd_mesh.full_scan_ns = now_ns;
    for (band = 0u; band < SPARK_WEIGHTD_MESH_BANDS; band++) {
        for (rank = 0u; rank < SPARK_WEIGHTD_MESH_RANKS_PER_BAND; rank++)
            work += wm_doorbell_cell(band, rank, now_ns);
    }
    return work + wm_wait_poll(now_ns);
}

static uint32_t wm_doorbell_sweep(uint64_t now_ns)
{
    uint32_t mask = weightd_mesh.configured_lane_mask;
    uint32_t work = 0u;
    uint64_t scan_interval = weightd_mesh.activity_owners != 0u
        ? SPARK_WEIGHTD_MESH_ACTIVE_FULL_SCAN_NS : SPARK_WEIGHTD_MESH_FULL_SCAN_NS;
    if (weightd_mesh.activity_owners == 0u && now_ns - weightd_mesh.full_scan_ns >= scan_interval)
        return wm_doorbell_full_scan(now_ns);
    while (mask != 0u) {
        uint32_t lane = (uint32_t)__builtin_ctz(mask);
        uint32_t rank = weightd_mesh.lane_topology[lane].local_rank;
        uint32_t band;
        mask &= mask - 1u;
        if (weightd_mesh.lane_topology[lane].rank_count == 0u)
            continue;
        for (band = 2u * lane; band < 2u * lane + 2u; band++) {
            uint32_t cell = band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + rank;
            uint32_t posted;
            work += wm_wait_poll_range(now_ns, cell, cell + 1u);
            posted = wm_doorbell_cell(band, rank, now_ns);
            work += posted;
            if (posted != 0u)
                work += wm_wait_poll_range(now_ns, cell, cell + 1u);
        }
    }
    if (work == 0u && now_ns - weightd_mesh.full_scan_ns >= scan_interval)
        return wm_doorbell_full_scan(now_ns);
    return work;
}

static uint32_t wm_poll_hybrid_owner_wait(uint64_t now_ns)
{
    SparkWeightdMeshHybridCtrl *ctrl = wm_hybrid_ctrl_ptr();
    uint32_t cell;
    if (ctrl == 0 || weightd_mesh.hybrid_owner_band >= SPARK_WEIGHTD_MESH_BANDS ||
        ctrl->owner_rank >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return 0u;
    cell = weightd_mesh.hybrid_owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + ctrl->owner_rank;
    return wm_wait_poll_range(now_ns, cell, cell + 1u);
}

static uint32_t wm_doorbell_poll_locked(uint64_t now_ns, uint32_t *repair_out)
{
    uint32_t work = 0u;
    uint32_t active = (weightd_mesh.mesh_ready != 0u &&
        (weightd_mesh.quiesce_until_ns == 0u ||
         wm_realtime_ns() >= weightd_mesh.quiesce_until_ns)) ? 1u : 0u;
    if (active != 0u && weightd_mesh.hybrid_deferred_count != 0u)
        work = wm_hybrid_drain_deferred(now_ns);
    if (active != 0u && work == 0u && weightd_mesh.hybrid_active != 0u)
        work = wm_hybrid_poll_locked(now_ns);
    *repair_out = wm_drain_cq_locked(now_ns);
    if (active == 0u)
        work += wm_wait_poll(now_ns);
    else if (work != 0u)
        work += wm_poll_hybrid_owner_wait(now_ns);
    else
        work = wm_doorbell_sweep(now_ns);
    if (work != 0u || wm_has_pending() != 0u)
        weightd_mesh.work_ns = now_ns;
    return work;
}

static void wm_doorbell_poll(void)
{
    uint32_t repair_needed = 0u;
    wm_wire_acquire();
    (void)wm_doorbell_poll_locked(SparkMonotonicNs(), &repair_needed);
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    if (repair_needed != 0u)
        __atomic_store_n(&weightd_mesh.repair_pending, 1u, __ATOMIC_RELEASE);
}

static void wm_pin_fast_cores(int32_t doorbell_cpu)
{
    int64_t configured = (int64_t)sysconf(_SC_NPROCESSORS_CONF);
    uint32_t cpus = (configured > 0 && configured < CPU_SETSIZE) ? (uint32_t)configured : 0u;
    uint32_t cpu;
    uint32_t highest = 0u;
    uint32_t lowest = UINT32_MAX;
    uint32_t count = 0u;
    cpu_set_t set;
    if (doorbell_cpu >= 0) {
        CPU_ZERO(&set);
        CPU_SET((uint32_t)doorbell_cpu, &set);
        fprintf(stderr, "WD-MESH-PIN doorbell thread cpu=%" PRId32 " capacity=%u rc=%d\n",
            doorbell_cpu, node_cpu_capacity((uint32_t)doorbell_cpu),
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set));
        return;
    }
    for (cpu = 0u; cpu < cpus; cpu++) {
        uint32_t cap = node_cpu_capacity(cpu);
        if (cap > highest)
            highest = cap;
        if (cap < lowest)
            lowest = cap;
    }
    if (highest == 0u || highest == lowest)
        return;
    CPU_ZERO(&set);
    for (cpu = 0u; cpu < cpus; cpu++) {
        if (node_cpu_capacity(cpu) == highest) {
            CPU_SET(cpu, &set);
            count++;
        }
    }
    fprintf(stderr,
        "WD-MESH-PIN doorbell thread cpus=%u capacity=%u min_capacity=%u rc=%d\n",
        count, highest, lowest, pthread_setaffinity_np(pthread_self(), sizeof(set), &set));
}

static uint32_t wm_hybrid_fast_ready(SparkWeightdMeshHybridCtrl **ctrl_out)
{
    SparkWeightdMeshHybridCtrl *hctrl;
    if (weightd_mesh.hybrid_active == 0u || weightd_mesh.mesh_ready == 0u)
        return 0u;
    if (weightd_mesh.hybrid_deferred_count != 0u || weightd_mesh.quiesce_until_ns != 0u)
        return 0u;
    if (weightd_mesh.hybrid_owner_band >= SPARK_WEIGHTD_MESH_BANDS)
        return 0u;
    hctrl = wm_hybrid_ctrl_ptr();
    if (hctrl == 0 || hctrl->owner_rank >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return 0u;
    *ctrl_out = hctrl;
    return 1u;
}

static uint32_t wm_hybrid_fast_spin(uint64_t *now_ns, uint32_t *repair_out)
{
    SparkWeightdMeshHybridCtrl *hctrl = 0;
    uint32_t spin;
    uint64_t issued;
    if (wm_hybrid_fast_ready(&hctrl) == 0u)
        return 0u;
    issued = weightd_mesh.issued[
        weightd_mesh.hybrid_owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + hctrl->owner_rank];
    for (spin = 0u; spin < 64u; spin++) {
        if (__atomic_load_n(&SparkWeightdMeshDoorbellStop, __ATOMIC_ACQUIRE) != 0u ||
            __atomic_load_n(&SparkWeightdMeshWireWaiters, __ATOMIC_ACQUIRE) != 0u)
            break;
        if (__atomic_load_n(&hctrl->trigger[0].seq, __ATOMIC_ACQUIRE) > issued ||
            __atomic_load_n(&hctrl->trigger[1].seq, __ATOMIC_ACQUIRE) > issued) {
            uint32_t work = wm_hybrid_poll_locked(*now_ns);
            if (work != 0u) {
                *repair_out |= wm_drain_cq_locked(*now_ns);
                *now_ns = SparkMonotonicNs();
                weightd_mesh.work_ns = *now_ns;
            }
            return work;
        }
    }
    return 0u;
}

static void wm_doorbell_active_burst(uint32_t *repair_needed)
{
    uint64_t now_ns = SparkMonotonicNs();
    uint32_t empty = 0u;
    while (__atomic_load_n(&SparkWeightdMeshDoorbellStop, __ATOMIC_ACQUIRE) == 0u &&
        __atomic_load_n(&SparkWeightdMeshWireWaiters, __ATOMIC_ACQUIRE) == 0u) {
        uint32_t repair = 0u;
        uint32_t work;
        if (wm_hybrid_fast_spin(&now_ns, repair_needed) != 0u) {
            empty = 0u;
            continue;
        }
        work = wm_doorbell_poll_locked(now_ns, &repair);
        *repair_needed |= repair;
        if (work != 0u) {
            now_ns = SparkMonotonicNs();
            weightd_mesh.work_ns = now_ns;
            empty = 0u;
            continue;
        }
        if (weightd_mesh.mesh_ready == 0u || weightd_mesh.activity_owners == 0u)
            break;
        empty++;
        if ((empty & 63u) == 0u) {
            now_ns = SparkMonotonicNs();
            if (now_ns - weightd_mesh.work_ns >= SPARK_WEIGHTD_MESH_DORMANT_AFTER_NS)
                break;
        }
        wm_cpu_relax();
    }
}

void SparkWeightdMeshDoorbellLoop(int32_t doorbell_cpu)
{
    SparkWeightdMeshPollingThread = 1u;
    wm_wire_acquire();
    if (__atomic_load_n(&SparkWeightdMeshDoorbellStop, __ATOMIC_ACQUIRE) != 0u) {
        pthread_mutex_unlock(&SparkWeightdMeshWireLock);
        return;
    }
    __atomic_store_n(&SparkWeightdMeshDoorbellRunning, 1u, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    wm_pin_fast_cores(doorbell_cpu);
    while (__atomic_load_n(&SparkWeightdMeshDoorbellStop, __ATOMIC_ACQUIRE) == 0u) {
        uint32_t repair_needed = 0u;
        wm_wait_for_activity();
        if (__atomic_load_n(&SparkWeightdMeshDoorbellStop, __ATOMIC_ACQUIRE) != 0u)
            break;
        if (__atomic_load_n(&SparkWeightdMeshWireWaiters, __ATOMIC_ACQUIRE) != 0u) {
            wm_doorbell_poll();
            wm_cpu_relax();
            continue;
        }
        wm_wire_acquire();
        wm_doorbell_active_burst(&repair_needed);
        pthread_mutex_unlock(&SparkWeightdMeshWireLock);
        if (repair_needed != 0u)
            __atomic_store_n(&weightd_mesh.repair_pending, 1u, __ATOMIC_RELEASE);
        wm_cpu_relax();
    }
    wm_wire_acquire();
    __atomic_store_n(&SparkWeightdMeshDoorbellRunning, 0u, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&SparkWeightdMeshActivityCondition);
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
}

uint32_t SparkWeightdMeshBufferLkey(void)
{
    return weightd_mesh.recv_mr != 0 ? weightd_mesh.recv_mr->lkey : 0u;
}

static uint32_t wm_rank_count(void)
{
    return SPARK_WEIGHTD_MESH_PEERS + 1u;
}

static int32_t wm_peer_index_from_rank(uint32_t peer_rank)
{
    if (peer_rank >= wm_rank_count() || peer_rank == weightd_mesh.local_rank)
        return -1;
    if ((weightd_mesh.rank_mask & (1u << peer_rank)) == 0u)
        return -1;
    return (int32_t)(peer_rank > weightd_mesh.local_rank ? peer_rank - 1u : peer_rank);
}

static uint32_t wm_offset_in_range(uint64_t offset, uint64_t bytes)
{
    if (offset > SPARK_WEIGHTD_MESH_REGION_BYTES)
        return 0u;
    return bytes <= SPARK_WEIGHTD_MESH_REGION_BYTES - offset ? 1u : 0u;
}

static uint32_t wm_bcast_peers_have_room(const WmBcastSpec *spec, uint32_t chain_seq)
{
    uint32_t degree = wm_rank_count();
    uint32_t needed = chain_seq != 0u ? 2u : 1u;
    uint32_t rank;
    for (rank = 0u; rank < degree; rank++) {
        int32_t peer = wm_peer_index_from_rank(rank);
        const SparkWeightdMeshSendQueue *q;
        uint32_t needed_bbs;
        if (peer < 0 || (spec->peer_rank_mask & (1u << rank)) == 0u)
            continue;
        q = &weightd_mesh.send_queues[peer];
        needed_bbs = wm_sq_wqe_bbs(q, spec->length, 0u) +
            (chain_seq != 0u ? wm_sq_wqe_bbs(q, 0u, 1u) : 0u);
        if (needed_bbs < 16u)
            needed_bbs = 16u;
        if (weightd_mesh.wired_boot_ns[peer] == 0u ||
            weightd_mesh.send_pending[peer] > SPARK_WEIGHTD_MESH_SEND_CAPACITY - needed)
            return 0u;
        if (wm_sq_ensure_room((uint32_t)peer, needed_bbs) != SPARK_STATUS_OK)
            return 0u;
    }
    return 1u;
}

static uint32_t wm_bcast_post_one(const WmBcastSpec *spec, uint32_t peer, uint32_t chain_seq)
{
    SparkWeightdMeshSendQueue *q = &weightd_mesh.send_queues[peer];
    uint32_t needed_bbs = wm_sq_wqe_bbs(q, spec->length, 0u) +
        (chain_seq != 0u ? wm_sq_wqe_bbs(q, 0u, 1u) : 0u);
    uint64_t wr_id = ((uint64_t)weightd_mesh.wire_epoch[peer] << SPARK_WEIGHTD_MESH_RPC_EPOCH_SHIFT)
        | (uint64_t)peer;
    uint32_t saved_prod;
    uint64_t saved_ring;
    uint32_t count_wrs = chain_seq != 0u ? 2u : 1u;
    WmSqOp op = {
        wr_id, (uint64_t)(uintptr_t)weightd_mesh.recv_buffer + spec->source_offset,
        spec->remote_offset, peer, chain_seq != 0u ? 0u : 1u,
        wm_peer_mr(peer, weightd_mesh.recv_mr, weightd_mesh.pair_recv_mr)->lkey, spec->length
    };
    SparkStatus status;
    if (q->buffer == 0 ||
        (wm_sq_free(q) < needed_bbs && wm_sq_ensure_room(peer, needed_bbs) != SPARK_STATUS_OK))
        return 0u;
    saved_prod = q->produced;
    saved_ring = q->ring_word;
    status = wm_sq_write(&op, 0);
    if (status == SPARK_STATUS_OK && chain_seq != 0u) {
        WmSqOp sop = {
            wr_id | SPARK_WEIGHTD_MESH_RPC_CHAINED, 0u, spec->seq_remote_offset,
            peer, 1u, 0u, 0u
        };
        status = wm_sq_write(&sop, &spec->seq_value);
    }
    if (status != SPARK_STATUS_OK) {
        q->produced = saved_prod;
        q->ring_word = saved_ring;
        return 0u;
    }
    weightd_mesh.send_pending[peer] += count_wrs;
    q->wr_issued += count_wrs;
    weightd_mesh.send_pending_total += count_wrs;
    weightd_mesh.rpc_pending[peer] += count_wrs;
    return 1u;
}

static uint32_t wm_bcast_ready_valid(uint32_t peer_rank_mask)
{
    if (__atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE) == 0u ||
        weightd_mesh.recv_buffer == 0 || weightd_mesh.recv_mr == 0)
        return 0u;
    if (peer_rank_mask == 0u || (peer_rank_mask & ~weightd_mesh.rank_mask) != 0u)
        return 0u;
    return (peer_rank_mask & (1u << weightd_mesh.local_rank)) == 0u ? 1u : 0u;
}

static uint32_t wm_broadcast_rpc(const WmBcastSpec *spec)
{
    uint32_t degree = wm_rank_count();
    uint32_t step;
    uint32_t posted = 0u;
    uint32_t had_hybrid;
    uint32_t chain_seq;
    uint8_t order[SPARK_WEIGHTD_MESH_PEERS];
    if (wm_offset_in_range(spec->source_offset, (uint64_t)spec->length) == 0u ||
        wm_offset_in_range(spec->remote_offset, (uint64_t)spec->length) == 0u)
        return 0u;
    if (spec->seq_remote_offset != UINT64_C(0) &&
        wm_offset_in_range(spec->seq_remote_offset, sizeof(uint64_t)) == 0u)
        return 0u;
    wm_wire_acquire();
    if (wm_bcast_ready_valid(spec->peer_rank_mask) == 0u) {
        pthread_mutex_unlock(&SparkWeightdMeshWireLock);
        return 0u;
    }
    had_hybrid = weightd_mesh.hybrid_active;
    if (had_hybrid != 0u)
        wm_hybrid_revoke_locked();
    chain_seq = (spec->seq_remote_offset != UINT64_C(0) && weightd_mesh.seq_mr != 0) ? 1u : 0u;
    if (wm_bcast_peers_have_room(spec, chain_seq) == 0u) {
        if (had_hybrid != 0u)
            wm_hybrid_refresh_locked(weightd_mesh.hybrid_owner_band);
        pthread_mutex_unlock(&SparkWeightdMeshWireLock);
        return 0u;
    }
    for (step = 1u; step < degree; step++) {
        uint32_t rank = SparkWeightdMeshSchedulePeer(weightd_mesh.local_rank, degree, step);
        int32_t peer = wm_peer_index_from_rank(rank);
        if ((spec->peer_rank_mask & (1u << rank)) != 0u && peer >= 0 &&
            wm_bcast_post_one(spec, (uint32_t)peer, chain_seq) != 0u)
            order[posted++] = (uint8_t)peer;
    }
    wm_sq_ring_order(order, posted);
    if (had_hybrid != 0u)
        wm_hybrid_refresh_locked(weightd_mesh.hybrid_owner_band);
    wm_wake();
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    return posted;
}

static int32_t wm_translate_pair_lkey(uint32_t peer, uint32_t *lkey)
{
    if (wm_is_pair_peer(peer) == 0u)
        return 1;
    if (weightd_mesh.pair_recv_mr != 0 && *lkey == weightd_mesh.recv_mr->lkey) {
        *lkey = weightd_mesh.pair_recv_mr->lkey;
        return 1;
    }
    if (weightd_mesh.staging_mr != 0 && weightd_mesh.pair_staging_mr != 0 &&
        *lkey == weightd_mesh.staging_mr->lkey) {
        *lkey = weightd_mesh.pair_staging_mr->lkey;
        return 1;
    }
    return 0;
}

SparkStatus SparkWeightdMeshPostWrite(
    uint32_t peer_rank, uint64_t local_addr, uint32_t lkey, uint32_t length, uint64_t remote_offset)
{
    int32_t peer = wm_peer_index_from_rank(peer_rank);
    uint32_t had_hybrid;
    SparkStatus status;
    WmSqOp op;
    if (__atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE) == 0u ||
        wm_offset_in_range(remote_offset, (uint64_t)length) == 0u || peer < 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    wm_wire_acquire();
    if (__atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE) == 0u ||
        weightd_mesh.recv_buffer == 0 ||
        weightd_mesh.recv_mr == 0 || !wm_translate_pair_lkey((uint32_t)peer, &lkey)) {
        pthread_mutex_unlock(&SparkWeightdMeshWireLock);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    had_hybrid = weightd_mesh.hybrid_active;
    if (had_hybrid != 0u)
        wm_hybrid_revoke_locked();
    if (weightd_mesh.wired_boot_ns[peer] == 0u ||
        weightd_mesh.send_pending[peer] >= SPARK_WEIGHTD_MESH_SEND_CAPACITY) {
        status = SPARK_STATUS_BUSY;
    } else {
        op = (WmSqOp){
            ((uint64_t)weightd_mesh.wire_epoch[peer] << SPARK_WEIGHTD_MESH_RPC_EPOCH_SHIFT) |
                (uint64_t)(uint32_t)peer,
            local_addr, remote_offset, (uint32_t)peer, 1u, lkey, length
        };
        status = wm_sq_write(&op, 0);
        if (status == SPARK_STATUS_OK) {
            wm_sq_ring(1u << (uint32_t)peer);
            weightd_mesh.send_pending[peer]++;
            weightd_mesh.send_queues[peer].wr_issued++;
            weightd_mesh.send_pending_total++;
            wm_wake();
            weightd_mesh.rpc_pending[peer]++;
        }
    }
    if (had_hybrid != 0u)
        wm_hybrid_refresh_locked(weightd_mesh.hybrid_owner_band);
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    return status;
}

#define WM_DEFINE_PUBLIC_ABI \
void SparkWeightdMeshUseSecondRail(void) { wm_use_second_rail(); } \
SparkStatus SparkWeightdMeshInit(uint32_t rank, const char *interface_name, uint32_t sgid_index, \
    const char *mesh_dir, uint32_t rank_mask, const char *pair_interface_name, \
    uint32_t pair_sgid_index, uint32_t traffic_class) \
{ \
    WmInitPrimary p = {interface_name, mesh_dir, rank, sgid_index, rank_mask, traffic_class}; \
    WmInitPair pair = {pair_interface_name, pair_sgid_index}; \
    return wm_init_mesh(&p, &pair); \
} \
uint32_t SparkWeightdMeshBroadcast(uint32_t peer_rank_mask, uint64_t source_offset, \
    uint32_t length, uint64_t remote_offset, uint64_t seq_value, uint64_t seq_remote_offset) \
{ \
    WmBcastSpec s = { \
        source_offset, remote_offset, seq_value, seq_remote_offset, peer_rank_mask, length \
    }; \
    return wm_broadcast_rpc(&s); \
}

WM_DEFINE_PUBLIC_ABI

#define SparkWeightdMeshShmSlabAlloc wm_shm_slab_alloc
#define SparkWeightdMeshShmSlabFree wm_shm_slab_free
#define SparkWeightdMeshShmSlabInit wm_shm_slab_init
#define SparkWeightdMeshShmSlabRelease wm_shm_slab_release
#define SparkWeightdMeshDoorbellPoll wm_doorbell_poll
#define SparkWeightdMeshDoorbellAt wm_doorbell_at
#define SparkWeightdMeshTryWire wm_try_wire
#define SparkWeightdMeshDrainCq wm_drain_cq
#define SparkWeightdMeshHybridCtrlPtr wm_hybrid_ctrl_ptr
#define SparkWeightdMeshWriteRecord wm_write_record
#define SparkWeightdMeshReadPeerRecord wm_read_peer_record
#define SparkWeightdMeshFillRecord wm_fill_record
#define SparkWeightdMeshCellFailed wm_cell_failed
#define SparkWeightdMeshDoorbellCell wm_doorbell_cell
#define SparkWeightdMeshDoorbellShippable wm_doorbell_shippable
#define SparkWeightdMeshDoorbellStable wm_doorbell_stable
#define SparkWeightdMeshHasDoorbellWork wm_has_doorbell_work
#define SparkWeightdMeshHasPending wm_has_pending
#define SparkWeightdMeshHasWaitWork wm_has_wait_work
#define SparkWeightdMeshHybridRefreshLocked wm_hybrid_refresh_locked
#define SparkWeightdMeshHybridRevokeLocked wm_hybrid_revoke_locked
#define SparkWeightdMeshLaneResetLocked wm_lane_reset_locked
#define SparkWeightdMeshPeerIndexFromRank wm_peer_index_from_rank
#define SparkWeightdMeshRebuildFastMaps wm_rebuild_fast_maps
#define SparkWeightdMeshRepairAndReport wm_repair_and_report
#define SparkWeightdMeshShmOffset wm_shm_offset
#define SparkWeightdMeshSqRing wm_sq_ring
#define SparkWeightdMeshTimingReport wm_timing_report
#define SparkWeightdMeshWaitForActivity wm_wait_for_activity
#define SparkWeightdMeshWaitRequestsPoll wm_wait_poll
#define SparkWeightdMeshPostPeer(rec_, bnd_, pr_, sb_, off_, len_, rt_, log_, tg_) \
    wm_post_peer_span(&(const WmPeerSpan){ (sb_), (off_), (len_), (rec_), (bnd_), (pr_), \
        (log_)[(pr_) < weightd_mesh.local_rank ? (pr_) : (pr_) + 1u] }, (rt_), (tg_))
#define SparkWeightdMeshPostSlot(bnd_, rnk_, sq_, sl_, by_, rt_, nw_) \
    wm_post_slot(&(const WmSlotReq){ (sq_), (sl_), (by_), (nw_), (bnd_), (rnk_) }, (rt_))
#define SparkWeightdMeshSqWrite(pr_, id_, sg_, la_, lk_, ln_, ro_, iw_) \
    wm_sq_write(&(const WmSqOp){ (id_), (la_), (ro_), (pr_), (sg_), (lk_), (ln_) }, (iw_))
