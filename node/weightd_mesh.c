#include "weightd_mesh_post.h"
#include "sparkpipe/spark_dry.h"

static uint32_t wm_topology_ranks_valid(const SparkWeightdMeshTopology *top)
{
    uint32_t m = 0u;
    SP_FOR(r, top->rank_count) {
        uint32_t ph = top->physical_ranks[r];
        if (ph >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND || (m & (1u << ph)) || !(weightd_mesh.rank_mask & (1u << ph)))
            return 0u;
        m |= 1u << ph;
    }
    return top->physical_ranks[top->local_rank] == weightd_mesh.local_rank;
}

SparkStatus SparkWeightdMeshLaneConfigure(uint32_t lane, const SparkWeightdMeshTopology *top)
{
    if (lane >= SPARK_WEIGHTD_MESH_MAX_LANES || !top || top->rank_count > SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (!top->rank_count)
        return SPARK_STATUS_OK;
    if (top->local_rank >= top->rank_count)
        return SPARK_STATUS_INVALID_ARGUMENT;
    WM_WLK;
    if (!wm_topology_ranks_valid(top)) {
        WM_WUL;
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    const SparkWeightdMeshTopology *cur = &weightd_mesh.lane_topology[lane];
    uint32_t chg = cur->rank_count && (cur->rank_count != top->rank_count || cur->local_rank != top->local_rank ||
        memcmp(cur->physical_ranks, top->physical_ranks, (size_t)top->rank_count * sizeof cur->physical_ranks[0]));
    uint32_t where = 0u, why = wm_lane_check_locked(lane, &where);
    if (why) {
        wm_lane_busy_locked(lane, why, where);
        WM_WUL;
        return chg ? SPARK_STATUS_UNSUPPORTED : SPARK_STATUS_BUSY;
    }
    if (chg)
        SP_ERR("WD-LANE-TOPOLOGY rank=%u lane=%u ranks=%u->%u local=%u->%u\n",
            weightd_mesh.local_rank, lane, cur->rank_count, top->rank_count, cur->local_rank, top->local_rank);
    weightd_mesh.lane_busy_logged[lane] = 0u;
    wm_hybrid_revoke_locked();
    wm_lane_reset_locked(lane);
    weightd_mesh.lane_topology[lane] = *top;
    weightd_mesh.configured_lane_mask |= 1u << lane;
    wm_lane_plan_build(lane);
    wm_hybrid_refresh_locked(2u * lane);
    wm_advertise_lane(lane);
    WM_CHG;
    WM_WUL;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMeshSetActivity(uint32_t lane, uint32_t active)
{
    SparkStatus st = SPARK_STATUS_OK;
    WM_WLK;
    if (active > 1u || lane >= SPARK_WEIGHTD_MESH_MAX_LANES || !weightd_mesh.lane_topology[lane].rank_count)
        st = SPARK_STATUS_INVALID_ARGUMENT;
    else if (!active && !weightd_mesh.lane_activity[lane])
        st = SPARK_STATUS_INVALID_ARGUMENT;
    else if (active && !SP_AL(&weightd_mesh.mesh_ready))
        st = SPARK_STATUS_BUSY;
    else if (active && weightd_mesh.activity_owners == UINT32_MAX)
        st = SPARK_STATUS_CAPACITY_EXCEEDED;
    else {
        int32_t d = active ? 1 : -1;
        SP_SRX(&weightd_mesh.activity_owners, (uint32_t)((int32_t)weightd_mesh.activity_owners + d));
        weightd_mesh.lane_activity[lane] = (uint32_t)((int32_t)weightd_mesh.lane_activity[lane] + d);
        wm_hybrid_refresh_locked(active ? 2u * lane : weightd_mesh.hybrid_owner_band);
        wm_wake();
    }
    WM_WUL;
    return st;
}

uint32_t SparkWeightdMeshReady(void)
{
    return SP_AL(&weightd_mesh.mesh_ready);
}

static void wm_status_fill_lanes(SparkWeightdIpcMeshStatusResult *res)
{
    SP_FOR(lane, SPARK_WEIGHTD_MESH_MAX_LANES) {
        const SparkWeightdMeshTopology *top = &weightd_mesh.lane_topology[lane];
        SparkWeightdMeshLaneStatus *st = &res->lanes[lane];
        uint32_t end = 2u * (lane + 1u) * SPARK_WEIGHTD_MESH_RANKS_PER_BAND, where = 0u;
        st->rank_count = top->rank_count;
        st->local_rank = top->local_rank;
        SP_FOR(r, top->rank_count) {
            st->packed_ranks |= (uint64_t)(top->physical_ranks[r] & 0xfu) << (4u * r);
            st->physical_mask |= 1u << top->physical_ranks[r];
        }
        st->flags = top->rank_count ? SPARK_WEIGHTD_MESH_LANE_CONFIGURED : 0u;
        st->activity = weightd_mesh.lane_activity[lane];
        for (uint32_t i = 2u * lane * SPARK_WEIGHTD_MESH_RANKS_PER_BAND; i < end; i++) {
            st->failed_cells += wm_cell_failed(i);
            st->pending_cells += wm_cell_pending(i);
        }
        st->busy_reason = wm_lane_check_locked(lane, &where);
        st->busy_index = where;
        st->configure_status = st->busy_reason ? SPARK_STATUS_BUSY : SPARK_STATUS_OK;
    }
}

static void wm_status_fill_peers(SparkWeightdIpcMeshStatusResult *r)
{
    uint32_t lr = weightd_mesh.local_rank;
    r->peers[lr].state = SPARK_WEIGHTD_MESH_PEER_SELF;
    r->wired_mask = 1u << lr;
    SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS) {
        uint32_t rnk = wm_peer_rank(p);
        if (!(weightd_mesh.rank_mask & (1u << rnk)))
            continue;
        uint32_t st = SP_AL(&weightd_mesh.peer_state[p]);
        r->peers[rnk] = (SparkWeightdMeshPeerStatus){
            .state = st, .record_status = SP_AL(&weightd_mesh.peer_record_status[p]),
            .qp_flags = weightd_mesh.peer_qp_flags[p], .record_boot_ns = SP_AL(&weightd_mesh.peer_record_boot_ns[p]),
            .since_mono_ns = SP_AL(&weightd_mesh.peer_since_ns[p]), .wired_boot_ns = weightd_mesh.wired_boot_ns[p],
            .send_pending = weightd_mesh.send_pending[p], .rpc_pending = weightd_mesh.rpc_pending[p],
            .last_ok_mono_ns = weightd_mesh.peer_last_ok_ns[p], .last_err_mono_ns = weightd_mesh.peer_last_err_ns[p],
            .cq_err_since_ok = weightd_mesh.peer_cq_err_since_ok[p]};
        if (st == SPARK_WEIGHTD_MESH_PEER_WIRED)
            r->wired_mask |= 1u << rnk;
    }
}

SparkStatus SparkWeightdMeshStatusFill(SparkWeightdIpcMeshStatusResult *r)
{
    if (!r)
        return SPARK_STATUS_INVALID_ARGUMENT;
    r->pair_rank = UINT32_MAX;
    WM_WLK;
    if (!SP_AL(&weightd_mesh.mesh_active)) {
        WM_WUL;
        r->mesh_state = SPARK_WEIGHTD_MESH_STATE_DISABLED;
        return SPARK_STATUS_OK;
    }
    r->local_rank = weightd_mesh.local_rank;
    r->rank_mask = weightd_mesh.rank_mask;
    r->boot_ns = weightd_mesh.boot_ns;
    if (weightd_mesh.pair_protection_domain && !weightd_mesh.second_rail)
        r->pair_rank = r->local_rank ^ 1u;
    r->now_mono_ns = WM_NOW;
    wm_status_fill_peers(r);
    r->mesh_state = SP_AL(&weightd_mesh.mesh_ready) ? SPARK_WEIGHTD_MESH_STATE_READY : SPARK_WEIGHTD_MESH_STATE_WIRING;
    r->ready_since_mono_ns = weightd_mesh.ready_since_ns;
    r->mesh_generation = SP_RLX(&weightd_mesh.mesh_generation);
    uint64_t cnt[12] = {weightd_mesh.stat_trywire, weightd_mesh.stat_record_failures, weightd_mesh.stat_record_invalid,
        weightd_mesh.stat_wire_failures, weightd_mesh.stat_rewires, weightd_mesh.stat_unready,
        SP_RLX(&weightd_mesh.stat_repairs), SP_RLX(&weightd_mesh.send_ok), SP_RLX(&weightd_mesh.send_err),
        weightd_mesh.stat_peer_resets, weightd_mesh.stat_peer_reset_bits, weightd_mesh.stat_lane_resets};
    memcpy(r->counters, cnt, sizeof cnt);
    wm_status_fill_lanes(r);
    WM_WUL;
    return SPARK_STATUS_OK;
}

void SparkWeightdMeshStop(void)
{
    if (!SP_AL(&weightd_mesh.mesh_active))
        return;
    wm_cond_ready();
    SP_AS(&SparkWeightdMeshDoorbellStop, 1u);
    WM_WLK;
    pthread_cond_broadcast(&SparkWeightdMeshActivityCondition);
    while (SP_AL(&SparkWeightdMeshDoorbellRunning) && !SparkWeightdMeshPollingThread)
        pthread_cond_wait(&SparkWeightdMeshActivityCondition, &SparkWeightdMeshWireLock);
    uint32_t lr = weightd_mesh.local_rank;
    wm_hybrid_revoke_locked();
    wm_cleanup_resources();
    WM_WUL;
    SP_ERR("WD-MESH-STOP rank=%u ready_marker_removed=%u\n", lr, wm_ready_marker_remove(1u));
}

static void wm_check_local_artifacts(void)
{
    SparkWeightdMeshRecord own, ex = {0};
    SP_SRX(&weightd_mesh.artifact_check_ns, WM_NOW);
    WM_WLK;
    if (!SP_AL(&weightd_mesh.mesh_ready)) {
        WM_WUL;
        return;
    }
    if (!wm_ready_marker_current())
        wm_ready_marker_write();
    wm_fill_record(&own);
    WM_WUL;
    char path[256];
    int32_t fd = (wm_format_record_path(path, sizeof path, own.rank) && !wm_ensure_mesh_dir())
        ? wm_open_reg_read(path) : -1;
    uint32_t ok = 0u;
    if (fd >= 0) {
        if (!wm_read_all(fd, &ex, sizeof ex) && ex.magic == SPARK_WEIGHTD_MESH_MAGIC && ex.boot_ns == own.boot_ns)
            ok = wm_record_hmac_ok(&ex) && ex.wire_generation == own.wire_generation && ex.recv_addr == own.recv_addr;
        close(fd);
    }
    if (!ok)
        (void)wm_write_record(&own);
}

void SparkWeightdMeshPoll(void)
{
    if (!SP_AL(&weightd_mesh.mesh_active))
        return;
    uint64_t now = WM_NOW, pr = SP_RLX(&weightd_mesh.record_check_ns);
    if (!SP_AL(&weightd_mesh.mesh_ready) || (now - pr >= 1000000000ULL &&
        __atomic_compare_exchange_n(&weightd_mesh.record_check_ns, &pr, now, false, __ATOMIC_RELAXED,
            __ATOMIC_RELAXED)))
        wm_try_wire();
    if (!SP_AL(&weightd_mesh.mesh_ready))
        return;
    now = WM_NOW;
    uint64_t pa = SP_RLX(&weightd_mesh.artifact_check_ns);
    if (now - pa >= 1000000000ULL &&
        __atomic_compare_exchange_n(&weightd_mesh.artifact_check_ns, &pa, now, false, __ATOMIC_RELAXED,
            __ATOMIC_RELAXED))
        wm_check_local_artifacts();
    if (!SP_AL(&SparkWeightdMeshDoorbellRunning) || !SP_RLX(&weightd_mesh.activity_owners))
        wm_drain_cq();
    wm_repair_and_report();
    uint64_t co = SP_RLX(&weightd_mesh.send_ok), pl = SP_RLX(&weightd_mesh.send_logged);
    if (co - pl >= 2048ULL &&
        __atomic_compare_exchange_n(&weightd_mesh.send_logged, &pl, co, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        SP_ERR("WD-MESH-CQ ok=%" PRIu64 " err=%" PRIu64 "\n", co, SP_RLX(&weightd_mesh.send_err));
}

uint64_t SparkWeightdMeshBufferAddress(void)
{
    WM_WLK;
    uint64_t a = (uint64_t)(uintptr_t)weightd_mesh.recv_buffer;
    WM_WUL;
    return a;
}

int32_t SparkWeightdMeshBufferFd(void)
{
    int32_t fd = -1;
    WM_WLK;
    if (SP_AL(&weightd_mesh.mesh_ready) && weightd_mesh.memfd >= 0)
        fd = (int32_t)fcntl(weightd_mesh.memfd, F_DUPFD_CLOEXEC, 0);
    WM_WUL;
    return fd;
}

int32_t SparkWeightdMeshStagingFd(void)
{
    int32_t fd = -1;
    WM_WLK;
    if (SP_AL(&weightd_mesh.mesh_ready) && weightd_mesh.staging_mr && weightd_mesh.staging_memfd >= 0)
        fd = (int32_t)fcntl(weightd_mesh.staging_memfd, F_DUPFD_CLOEXEC, 0);
    WM_WUL;
    return fd;
}

uint32_t SparkWeightdMeshBufferLkey(void)
{
    WM_WLK;
    uint32_t lk = weightd_mesh.recv_mr ? weightd_mesh.recv_mr->lkey : 0u;
    WM_WUL;
    return lk;
}

static uint32_t wm_doorbell_read_once(uint32_t idx, uint64_t snap[2][4])
{
    uint32_t ok = 1u;
    SP_FOR(a, 2u) {
        volatile uint64_t *c = wm_doorbell_at(idx, a);
        snap[a][0] = SP_AL(&c[0]);
        for (uint32_t w = 1u; w < 4u; w++)
            snap[a][w] = SP_RLX(&c[w]);
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    wm_load_barrier();
    SP_FOR(a, 2u) {
        volatile uint64_t *c = wm_doorbell_at(idx, a);
        SP_FOR(w, 4u)
            ok &= snap[a][w] == SP_RLX(&c[w]);
    }
    return ok;
}

static uint32_t wm_doorbell_stable(uint32_t idx, uint64_t snap[2][4])
{
    SP_FOR(t, 64u)
        if (wm_doorbell_read_once(idx, snap))
            return 1u;
    return 0u;
}

static uint32_t wm_doorbell_stuck(uint32_t idx, const char *phase, const WmSlotReq *req)
{
    weightd_mesh.doorbell_stuck[idx]++;
    if (req->seq != weightd_mesh.doorbell_seen_seq[idx]) {
        weightd_mesh.doorbell_seen_seq[idx] = req->seq;
        weightd_mesh.doorbell_seen_ns[idx] = req->now_ns;
        return 0u;
    }
    if (req->now_ns - weightd_mesh.doorbell_seen_ns[idx] < SPARK_WEIGHTD_MESH_STUCK_LOG_NS ||
        req->now_ns - weightd_mesh.doorbell_logged_ns[idx] < SPARK_WEIGHTD_MESH_STUCK_LOG_NS)
        return 0u;
    weightd_mesh.doorbell_logged_ns[idx] = req->now_ns;
    SP_ERR("WD-STUCK idx=%" PRIu64 " phase=%s seq=%" PRIu64 " posted=%" PRIu64
        " issued=%" PRIu64 " bytes=%" PRIu64 " slot=%" PRIu64 " for_ms=%" PRIu64 " sweeps=%u\n",
        (uint64_t)idx, phase, req->seq, weightd_mesh.doorbell_posted[idx], weightd_mesh.issued[idx],
        req->bytes, req->slot, (req->now_ns - weightd_mesh.doorbell_seen_ns[idx]) / 1000000u,
        weightd_mesh.doorbell_stuck[idx]);
    return 1u;
}

static uint32_t wm_post_doorbell_cand(uint32_t idx, const uint64_t cell[4], uint64_t now_ns)
{
    uint32_t b = idx / SPARK_WEIGHTD_MESH_RANKS_PER_BAND, r = idx % SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t rec = SPARK_WEIGHTD_MESH_RECORD_OF(idx, cell[0]);
    SparkWeightdMeshRoute rt = {.word = cell[3]};
    WmSlotReq req = {cell[0], cell[2], cell[1], now_ns, b, r};
    if (cell[2] >= SPARK_WEIGHTD_MESH_SLOTS_PER_BAND || !SparkWeightdMeshRouteFits(rt, cell[1])) {
        wm_doorbell_stuck(idx, "invalid", &req);
        return 0u;
    }
    if (rt.fields.mode == SPARK_WEIGHTD_MESH_ROUTE_PEER && WM_LP(b / 2u)->valid) {
        uint64_t hoff = cell[1] + 8u <= SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES
            ? SPARK_WEIGHTD_MESH_STAGING_HALF_OFFSET(cell[2]) : 0u;
        __builtin_prefetch((const uint8_t *)weightd_mesh.staging_buffer +
            (uint64_t)b * SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES + WM_LP(b / 2u)->peers[0].staging_peer_off + hoff, 0,
                0);
    } else {
        __builtin_prefetch((const uint8_t *)weightd_mesh.recv_buffer +
            ((uint64_t)b * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND + cell[2]) * SPARK_WEIGHTD_MESH_SLOT_BYTES +
            (rt.fields.compact_tail ? cell[1] : SPARK_WEIGHTD_MESH_TAIL_OFFSET(rt.fields.half)), 0, 0);
    }
    if (weightd_mesh.publish_seq[rec] != cell[0]) {
        weightd_mesh.publish_seq[rec] = cell[0];
        weightd_mesh.publish_ns[rec] = now_ns;
    }
    return wm_post_slot(&req, rt) == SPARK_STATUS_OK;
}

static void wm_log_pending_stuck(uint32_t idx, uint64_t seq, uint64_t now_ns)
{
    WmSlotReq req = {seq, 0u, 0u, now_ns, idx / SPARK_WEIGHTD_MESH_RANKS_PER_BAND,
        idx % SPARK_WEIGHTD_MESH_RANKS_PER_BAND};
    if (!wm_doorbell_stuck(idx, "pending", &req))
        return;
    const SparkWeightdMeshTransfer *t = WM_TR(SPARK_WEIGHTD_MESH_RECORD_OF(idx, seq));
    SP_ERR("WD-TRANSFER-STUCK idx=%u seq=%" PRIu64 " record_seq=%" PRIu64
        " pending=%" PRIx64 " chained=%x failed=%u\n", idx, seq, t->seq, t->pending, t->chained, t->failed);
    SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS) {
        const SparkWeightdMeshSendQueue *q = WM_SQ(p);
        if (t->pending & (UINT64_C(0xf) << (p * 4u)))
            SP_ERR("WD-TRANSFER-PEER idx=%u peer=%u rank=%u qpn=%u produced=%u "
                "retired=%u completed=%u send_pending=%u chained_writes=%u\n",
                idx, p, wm_peer_rank(p), q->qpn, q->produced & 0xffffu, q->retired & 0xffffu,
                q->completed, weightd_mesh.send_pending[p], t->chained_writes[p]);
    }
}

static uint32_t wm_collect_doorbell_cands(
    uint64_t snap[2][4], uint64_t posted, uint64_t is, uint32_t ord[2], uint64_t *newest)
{
    uint32_t n = 0u;
    uint64_t nw = 0u;
    SP_FOR(a, 2u) {
        if (snap[a][0] <= posted || !snap[a][1])
            continue;
        if (snap[a][0] > nw)
            nw = snap[a][0];
        if (snap[a][0] > is)
            ord[n++] = a;
    }
    if (n == 2u && snap[ord[0]][0] > snap[ord[1]][0]) {
        uint32_t t = ord[0];
        ord[0] = ord[1];
        ord[1] = t;
    }
    *newest = nw;
    return n;
}

static uint32_t wm_doorbell_cell(uint32_t b, uint32_t r, uint64_t now_ns)
{
    uint32_t idx = b * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + r, ord[2] = {0u, 0u}, any = 0u;
    uint64_t snap[2][4], posted = weightd_mesh.doorbell_posted[idx], is = weightd_mesh.issued[idx];
    uint64_t s0 = SP_AL(&wm_doorbell_at(idx, 0u)[0]), s1 = SP_AL(&wm_doorbell_at(idx, 1u)[0]), nw = 0u;
    if (s0 <= posted && s1 <= posted) {
        weightd_mesh.doorbell_stuck[idx] = 0u;
        return 0u;
    }
    if (s0 <= is && s1 <= is) {
        wm_log_pending_stuck(idx, s0 > s1 ? s0 : s1, now_ns);
        return 0u;
    }
    if (!wm_doorbell_stable(idx, snap)) {
        WmSlotReq ur = {0u, 0u, 0u, now_ns, b, r};
        wm_doorbell_stuck(idx, "unstable", &ur);
        return weightd_mesh.doorbell_stuck[idx] < SPARK_WEIGHTD_MESH_STUCK_LIVE_SWEEPS;
    }
    uint32_t n = wm_collect_doorbell_cands(snap, posted, is, ord, &nw);
    if (!nw)
        return 0u;
    wm_log_pending_stuck(idx, nw, now_ns);
    SP_FOR(a, n) {
        if (!wm_post_doorbell_cand(idx, snap[ord[a]], now_ns))
            break;
        any = 1u;
    }
    return any;
}

static uint32_t wm_doorbell_full_scan(uint64_t now_ns)
{
    uint32_t work = 0u;
    weightd_mesh.full_scan_ns = now_ns;
    SP_FOR(b, SPARK_WEIGHTD_MESH_BANDS)
        SP_FOR(r, SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
            work += wm_doorbell_cell(b, r, now_ns);
    return work + wm_wait_poll(now_ns);
}

static uint32_t wm_doorbell_sweep(uint64_t now_ns)
{
    uint32_t ao = SP_RLX(&weightd_mesh.activity_owners), work = 0u;
    uint64_t iv = ao ? SPARK_WEIGHTD_MESH_ACTIVE_FULL_SCAN_NS : SPARK_WEIGHTD_MESH_FULL_SCAN_NS;
    if (!ao && now_ns - weightd_mesh.full_scan_ns >= iv)
        return wm_doorbell_full_scan(now_ns);
    for (uint32_t m = weightd_mesh.configured_lane_mask; m; m &= m - 1u) {
        uint32_t l = (uint32_t)__builtin_ctz(m), r = weightd_mesh.lane_topology[l].local_rank;
        if (!weightd_mesh.lane_topology[l].rank_count)
            continue;
        for (uint32_t b = 2u * l; b < 2u * l + 2u; b++) {
            uint32_t c = b * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + r;
            work += wm_wait_poll_range(now_ns, c, c + 1u);
            uint32_t p = wm_doorbell_cell(b, r, now_ns);
            work += p + (p ? wm_wait_poll_range(now_ns, c, c + 1u) : 0u);
        }
    }
    return (!work && now_ns - weightd_mesh.full_scan_ns >= iv) ? wm_doorbell_full_scan(now_ns) : work;
}

static uint32_t wm_doorbell_poll_locked(uint64_t now_ns, uint32_t *rep_out)
{
    uint32_t work = 0u, cell;
    uint32_t act = SP_AL(&weightd_mesh.mesh_ready) &&
        (!weightd_mesh.quiesce_until_ns || now_ns >= weightd_mesh.quiesce_until_ns);
    if (act && weightd_mesh.hybrid_deferred_count)
        work = wm_hybrid_drain_deferred(now_ns);
    if (act && !work && weightd_mesh.hybrid_active)
        work = wm_hybrid_poll_locked(now_ns);
    *rep_out = wm_drain_cq_locked(now_ns);
    if (!act)
        work += wm_wait_poll(now_ns);
    else if (work)
        work += wm_hybrid_owner_cell(&cell) ? wm_wait_poll_range(now_ns, cell, cell + 1u) : 0u;
    else
        work = wm_doorbell_sweep(now_ns);
    if (work || wm_has_pending())
        weightd_mesh.work_ns = now_ns;
    return work;
}

static void wm_doorbell_poll(void)
{
    uint32_t rep = 0u;
    WM_WLK;
    wm_doorbell_poll_locked(WM_NOW, &rep);
    WM_WUL;
    if (rep)
        SP_AS(&weightd_mesh.repair_pending, 1u);
}

static void wm_pin_fast_cores(int32_t db_cpu)
{
    cpu_set_t set;
    if (db_cpu >= 0) {
        CPU_ZERO(&set);
        CPU_SET((uint32_t)db_cpu, &set);
        SP_ERR("WD-MESH-PIN doorbell thread cpu=%d capacity=%u rc=%d\n", db_cpu,
            node_cpu_capacity((uint32_t)db_cpu), pthread_setaffinity_np(pthread_self(), sizeof set, &set));
        return;
    }
    int64_t cfg = (int64_t)sysconf(_SC_NPROCESSORS_CONF);
    uint32_t cpus = (cfg > 0 && cfg < CPU_SETSIZE) ? (uint32_t)cfg : 0u, hi = 0u, lo = UINT32_MAX, n = 0u;
    SP_FOR(c, cpus) {
        uint32_t cap = node_cpu_capacity(c);
        hi = cap > hi ? cap : hi;
        lo = cap < lo ? cap : lo;
    }
    if (!hi || hi == lo)
        return;
    CPU_ZERO(&set);
    SP_FOR(c, cpus)
        if (node_cpu_capacity(c) == hi) {
            CPU_SET(c, &set);
            n++;
        }
    SP_ERR("WD-MESH-PIN doorbell thread cpus=%u capacity=%u min_capacity=%u rc=%d\n",
        n, hi, lo, pthread_setaffinity_np(pthread_self(), sizeof set, &set));
}

static uint32_t wm_hybrid_fast_spin(uint64_t *now_ns, uint32_t *rep_out)
{
    uint32_t cell = 0u;
    if (!weightd_mesh.hybrid_active || !SP_AL(&weightd_mesh.mesh_ready) || weightd_mesh.hybrid_deferred_count)
        return 0u;
    SparkWeightdMeshHybridCtrl *hc = wm_hybrid_ctrl_ptr();
    if (weightd_mesh.quiesce_until_ns || !wm_hybrid_owner_cell(&cell) || !hc)
        return 0u;
    uint64_t is = weightd_mesh.issued[cell];
    SP_FOR(s, 64u) {
        if (SP_AL(&SparkWeightdMeshDoorbellStop) || SP_AL(&SparkWeightdMeshWireWaiters))
            break;
        if (SP_AL(&hc->trigger[0].seq) > is || SP_AL(&hc->trigger[1].seq) > is) {
            uint32_t w = wm_hybrid_poll_locked(*now_ns);
            if (w) {
                *rep_out |= wm_drain_cq_locked(*now_ns);
                weightd_mesh.work_ns = *now_ns = WM_NOW;
            }
            return w;
        }
    }
    return 0u;
}

static void wm_doorbell_active_burst(uint32_t *rep_need)
{
    uint64_t now = WM_NOW;
    uint32_t empty = 0u;
    while (!SP_AL(&SparkWeightdMeshDoorbellStop) && !SP_AL(&SparkWeightdMeshWireWaiters)) {
        uint32_t rep = 0u;
        if (wm_hybrid_fast_spin(&now, rep_need)) {
            empty = 0u;
            continue;
        }
        uint32_t w = wm_doorbell_poll_locked(now, &rep);
        *rep_need |= rep;
        if (w) {
            weightd_mesh.work_ns = now = WM_NOW;
            empty = 0u;
            continue;
        }
        if (!SP_AL(&weightd_mesh.mesh_ready) || !SP_RLX(&weightd_mesh.activity_owners))
            break;
        if (!(++empty & 63u)) {
            now = WM_NOW;
            if (now - weightd_mesh.work_ns >= SPARK_WEIGHTD_MESH_DORMANT_AFTER_NS)
                break;
        }
        wm_cpu_relax();
    }
}

void SparkWeightdMeshDoorbellLoop(int32_t doorbell_cpu)
{
    SparkWeightdMeshPollingThread = 1u;
    wm_cond_ready();
    WM_WLK;
    if (SP_AL(&SparkWeightdMeshDoorbellStop)) {
        WM_WUL;
        return;
    }
    SP_AS(&SparkWeightdMeshDoorbellRunning, 1u);
    WM_WUL;
    wm_pin_fast_cores(doorbell_cpu);
    while (!SP_AL(&SparkWeightdMeshDoorbellStop)) {
        uint32_t rep = 0u;
        wm_wait_for_activity();
        if (SP_AL(&SparkWeightdMeshDoorbellStop))
            break;
        if (SP_AL(&SparkWeightdMeshWireWaiters)) {
            wm_doorbell_poll();
        } else {
            WM_WLK;
            wm_doorbell_active_burst(&rep);
            WM_WUL;
            if (rep)
                SP_AS(&weightd_mesh.repair_pending, 1u);
        }
        wm_cpu_relax();
    }
    WM_WLK;
    SP_AS(&SparkWeightdMeshDoorbellRunning, 0u);
    pthread_cond_broadcast(&SparkWeightdMeshActivityCondition);
    WM_WUL;
}

static int32_t wm_peer_index_from_rank(uint32_t pr)
{
    if (pr >= SPARK_WEIGHTD_MESH_PEERS + 1u || pr == weightd_mesh.local_rank || !(weightd_mesh.rank_mask & (1u << pr)))
        return -1;
    return (int32_t)(pr - (pr > weightd_mesh.local_rank));
}

static uint32_t wm_in_region(uint64_t off, uint64_t bytes)
{
    return off <= SPARK_WEIGHTD_MESH_REGION_BYTES && bytes <= SPARK_WEIGHTD_MESH_REGION_BYTES - off;
}

static uint32_t wm_bcast_peers_have_room(const WmBcastSpec *s, uint32_t cs)
{
    uint32_t deg = SPARK_WEIGHTD_MESH_PEERS + 1u, need = cs ? 2u : 1u, bbs[SPARK_WEIGHTD_MESH_PEERS];
    SP_FOR(r, deg) {
        int32_t p = wm_peer_index_from_rank(r);
        if (p >= 0 && (s->peer_rank_mask & (1u << r))) {
            bbs[p] = wm_sq_wqe_bbs(WM_SQ(p), s->length, 0u) + (cs ? wm_sq_wqe_bbs(WM_SQ(p), 0u, 1u) : 0u);
            if (!wm_peer_cap_ready((uint32_t)p, need, bbs[p]))
                return 0u;
        }
    }
    SP_FOR(r, deg) {
        int32_t p = wm_peer_index_from_rank(r);
        if (p >= 0 && (s->peer_rank_mask & (1u << r)) &&
            (weightd_mesh.send_pending[p] > SPARK_WEIGHTD_MESH_SEND_CAPACITY - need || wm_sq_free(WM_SQ(p)) < bbs[p]))
            return 0u;
    }
    return 1u;
}

static uint32_t wm_bcast_post_one(const WmBcastSpec *s, uint32_t p, uint32_t cs)
{
    SparkWeightdMeshSendQueue *q = WM_SQ(p);
    uint32_t nb = wm_sq_wqe_bbs(q, s->length, 0u) + (cs ? wm_sq_wqe_bbs(q, 0u, 1u) : 0u), nw = cs ? 2u : 1u;
    if (!q->buffer || (wm_sq_free(q) < nb && wm_sq_ensure_room(p, nb)))
        return 0u;
    uint64_t wid = ((uint64_t)weightd_mesh.wire_epoch[p] << SPARK_WEIGHTD_MESH_RPC_EPOCH_SHIFT) | p, sr = q->ring_word;
    uint32_t sp = q->produced, lk = wm_peer_mr(p, weightd_mesh.recv_mr, weightd_mesh.pair_recv_mr)->lkey;
    WmSqOp op = {wid, (uint64_t)(uintptr_t)weightd_mesh.recv_buffer + s->source_offset,
        s->remote_offset, p, !cs, lk, s->length};
    SparkStatus st = wm_sq_write(&op, 0);
    if (!st && cs) {
        WmSqOp sop = {wid | SPARK_WEIGHTD_MESH_RPC_CHAINED, 0u, s->seq_remote_offset, p, 1u, 0u, 0u};
        st = wm_sq_write(&sop, &s->seq_value);
    }
    if (st) {
        q->produced = sp;
        q->ring_word = sr;
        return 0u;
    }
    weightd_mesh.send_pending[p] += nw;
    q->wr_issued += nw;
    weightd_mesh.send_pending_total += nw;
    weightd_mesh.rpc_pending[p] += nw;
    return 1u;
}

static uint32_t wm_bcast_send_all(const WmBcastSpec *s, uint32_t cs)
{
    uint32_t posted = 0u, deg = SPARK_WEIGHTD_MESH_PEERS + 1u;
    uint8_t ord[SPARK_WEIGHTD_MESH_PEERS];
    for (uint32_t st = 1u; st < deg; st++) {
        uint32_t r = SparkWeightdMeshSchedulePeer(weightd_mesh.local_rank, deg, st);
        int32_t p = wm_peer_index_from_rank(r);
        if ((s->peer_rank_mask & (1u << r)) && p >= 0 && wm_bcast_post_one(s, (uint32_t)p, cs))
            ord[posted++] = (uint8_t)p;
    }
    wm_sq_ring_order(ord, posted);
    wm_wake();
    return posted;
}

static uint32_t wm_broadcast_rpc(const WmBcastSpec *s)
{
    if (!wm_in_region(s->source_offset, s->length) || !wm_in_region(s->remote_offset, s->length))
        return 0u;
    if (s->seq_remote_offset && !wm_in_region(s->seq_remote_offset, 8u))
        return 0u;
    WM_WLK;
    uint32_t pm = s->peer_rank_mask, posted = 0u;
    if (SP_AL(&weightd_mesh.mesh_ready) && weightd_mesh.recv_mr && pm &&
        !(pm & (~weightd_mesh.rank_mask | (1u << weightd_mesh.local_rank)))) {
        uint32_t had = weightd_mesh.hybrid_active, cs = s->seq_remote_offset && weightd_mesh.seq_mr;
        if (had)
            wm_hybrid_revoke_locked();
        if (SP_AL(&weightd_mesh.mesh_ready) && wm_bcast_peers_have_room(s, cs))
            posted = wm_bcast_send_all(s, cs);
        if (had)
            wm_hybrid_refresh_locked(weightd_mesh.hybrid_owner_band);
    }
    WM_WUL;
    return posted;
}

static int32_t wm_translate_pair_lkey(uint32_t p, uint32_t *lk)
{
    if (!wm_is_pair_peer(p))
        return 1;
    if (weightd_mesh.pair_recv_mr && *lk == weightd_mesh.recv_mr->lkey) {
        *lk = weightd_mesh.pair_recv_mr->lkey;
        return 1;
    }
    if (weightd_mesh.staging_mr && weightd_mesh.pair_staging_mr && *lk == weightd_mesh.staging_mr->lkey) {
        *lk = weightd_mesh.pair_staging_mr->lkey;
        return 1;
    }
    return 0;
}

SparkStatus SparkWeightdMeshPostWrite(
    uint32_t peer_rank, uint64_t local_addr, uint32_t lkey, uint32_t length, uint64_t remote_offset)
{
    int32_t p = wm_peer_index_from_rank(peer_rank);
    if (!SP_AL(&weightd_mesh.mesh_ready) || !wm_in_region(remote_offset, length) || p < 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    WM_WLK;
    if (!SP_AL(&weightd_mesh.mesh_ready) || !weightd_mesh.recv_buffer ||
        !weightd_mesh.recv_mr || !wm_translate_pair_lkey((uint32_t)p, &lkey)) {
        WM_WUL;
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    uint32_t had = weightd_mesh.hybrid_active;
    if (had)
        wm_hybrid_revoke_locked();
    SparkStatus st = SPARK_STATUS_BUSY;
    if (SP_AL(&weightd_mesh.mesh_ready) &&
        wm_peer_cap_ready((uint32_t)p, 1u, wm_sq_wqe_bbs(WM_SQ(p), length, 0u))) {
        uint64_t wid = ((uint64_t)weightd_mesh.wire_epoch[p] << SPARK_WEIGHTD_MESH_RPC_EPOCH_SHIFT) | (uint32_t)p;
        WmSqOp op = {wid, local_addr, remote_offset, (uint32_t)p, 1u, lkey, length};
        st = wm_sq_write(&op, 0);
        if (!st) {
            wm_sq_ring(1u << (uint32_t)p);
            weightd_mesh.send_pending[p]++;
            WM_SQ(p)->wr_issued++;
            weightd_mesh.send_pending_total++;
            wm_wake();
            weightd_mesh.rpc_pending[p]++;
        }
    }
    if (had)
        wm_hybrid_refresh_locked(weightd_mesh.hybrid_owner_band);
    WM_WUL;
    return st;
}

#define WM_SECOND_RAIL_SYM SparkWeightdMeshUseSecondRail
#define WM_INIT_PARAMS uint32_t r, const char *i, uint32_t g, const char *d, \
    uint32_t m, const char *pi, uint32_t pg, uint32_t tc
#define WM_BCAST_PARAMS uint32_t pm, uint64_t so, uint32_t ln, uint64_t ro, uint64_t sv, uint64_t sr
void WM_SECOND_RAIL_SYM(void) { wm_use_second_rail(); }
SparkStatus SparkWeightdMeshInit(WM_INIT_PARAMS)
{
    return wm_init_mesh(&(const WmInitSpec){i, d, pi, r, g, m, pg, tc});
}
uint32_t SparkWeightdMeshBroadcast(WM_BCAST_PARAMS)
{
    return wm_broadcast_rpc(&(const WmBcastSpec){so, ro, sv, sr, pm, ln});
}
#define SparkWeightdMeshFormatRecordPath wm_format_record_path
#define SparkWeightdMeshWriteAll wm_write_all
#define SparkWeightdMeshReadAll wm_read_all
