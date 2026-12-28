#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_WIRE_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_WIRE_H

#include "weightd_mesh_wait.h"

static uint32_t wm_qp_in_rts(struct ibv_qp *qp)
{
    struct ibv_qp_attr attr;
    struct ibv_qp_init_attr init;
    if (qp == 0)
        return 1u;
    memset(&attr, 0, sizeof(attr));
    memset(&init, 0, sizeof(init));
    return (ibv_query_qp(qp, &attr, IBV_QP_STATE, &init) == 0 &&
        attr.qp_state == IBV_QPS_RTS) ? 1u : 0u;
}

static uint32_t wm_record_slot(const SparkWeightdMeshRecord *record, uint32_t port)
{
    return port != wm_home_port(record->ports) ? 1u : 0u;
}

static const char *wm_record_check_reason(
    uint32_t peer, const SparkWeightdMeshRecord *record,
    uint32_t local, uint32_t remote, uint32_t *port)
{
    uint32_t peer_rank = peer < weightd_mesh.local_rank ? peer : peer + 1u;
    uint32_t mine = weightd_mesh.local_rank < peer_rank
        ? weightd_mesh.local_rank : weightd_mesh.local_rank - 1u;
    uint32_t rslot;
    uint32_t sqpn;
    uint32_t rqpn;
    const uint8_t *gid;
    if (record->ports == 0u || (record->ports & ~3u) != 0u)
        return "peer record names no usable port";
    if ((local & remote) == 0u)
        return "no port in common";
    *port = wm_peer_port(peer, local & remote);
    rslot = wm_record_slot(record, *port);
    gid = rslot != 0u ? record->pair_gid : record->gid;
    sqpn = rslot != 0u ? record->pair_send_qpn[mine] : record->send_qpn[mine];
    rqpn = rslot != 0u ? record->pair_recv_qpn[mine] : record->recv_qpn[mine];
    if (rslot != 0u && record->pair_rkey == 0u)
        return "peer record has no key on the second link";
    if (sqpn == 0u || rqpn == 0u)
        return "peer record has no queue pair for this link";
    if (wm_gid_address(gid) == 0u)
        return "gid is not an IPv4 RoCE address";
    return 0;
}

static uint32_t wm_record_usable(
    uint32_t peer, const SparkWeightdMeshRecord *record, uint32_t *port)
{
    uint32_t peer_rank = peer < weightd_mesh.local_rank ? peer : peer + 1u;
    uint32_t link = wm_link_ports(peer_rank, record->switched_pair);
    uint32_t local = weightd_mesh.ports & link;
    uint32_t remote = record->ports & link;
    const char *reason;
    *port = 0u;
    reason = wm_record_check_reason(peer, record, local, remote, port);
    if (reason == 0) {
        weightd_mesh.invalid_boot_ns[peer] = UINT64_C(0);
        return 1u;
    }
    weightd_mesh.stat_record_invalid++;
    if (weightd_mesh.invalid_boot_ns[peer] != record->boot_ns) {
        uint32_t rslot = (local & remote) != 0u ? wm_record_slot(record, *port) : 0u;
        const uint8_t *gid = rslot != 0u ? record->pair_gid : record->gid;
        char text[40];
        char local_text[160];
        char remote_text[160];
        weightd_mesh.invalid_boot_ns[peer] = record->boot_ns;
        wm_gid_text(gid, text, sizeof(text));
        wm_ports_text(local, local_text, sizeof(local_text));
        wm_ports_text(remote, remote_text, sizeof(remote_text));
        fprintf(stderr,
            "WD-MESH-RECORD-INVALID rank=%u peer=%u link=%s gid=%s boot=%" PRIu64
            " ports=%s/%s: %s; waiting for a new record\n",
            weightd_mesh.local_rank, peer, *port != 0u ? "pair" : "switch",
            text, record->boot_ns, local_text, remote_text, reason);
    }
    return 0u;
}

static SparkStatus wm_peer_slot_locked(uint32_t peer, uint32_t slot, const char **stage)
{
    struct ibv_qp *send = weightd_mesh.slot_send_qps[slot][peer];
    struct ibv_qp *recv = weightd_mesh.slot_recv_qps[slot][peer];
    struct ibv_qp_attr attributes;
    if (send == 0 || recv == 0) {
        *stage = "SLOT";
        errno = ENODEV;
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (weightd_mesh.send_qps[peer] == send && weightd_mesh.recv_qps[peer] == recv)
        return SPARK_STATUS_OK;
    memset(&attributes, 0, sizeof(attributes));
    attributes.qp_state = IBV_QPS_RESET;
    if (weightd_mesh.send_qps[peer] != 0)
        (void)ibv_modify_qp(weightd_mesh.send_qps[peer], &attributes, IBV_QP_STATE);
    if (weightd_mesh.recv_qps[peer] != 0)
        (void)ibv_modify_qp(weightd_mesh.recv_qps[peer], &attributes, IBV_QP_STATE);
    weightd_mesh.send_qps[peer] = send;
    weightd_mesh.recv_qps[peer] = recv;
    if (slot != 0u)
        weightd_mesh.pair_slot_peers |= 1u << peer;
    else
        weightd_mesh.pair_slot_peers &= ~(1u << peer);
    *stage = "SQ";
    return wm_send_queue_init(peer, send, slot, weightd_mesh.slot_send_inline[slot][peer]);
}

static void wm_layout_locked(uint32_t peer, uint32_t port, uint32_t local, uint32_t remote)
{
    uint32_t peer_rank = peer < weightd_mesh.local_rank ? peer : peer + 1u;
    uint32_t layout = SPARK_WEIGHTD_MESH_LAYOUT_ONE_PORT;
    uint32_t packed;
    uint32_t missing;
    char local_text[160];
    char remote_text[160];
    if (local != remote)
        layout = SPARK_WEIGHTD_MESH_LAYOUT_DEGRADED;
    else if (local == 3u)
        layout = SPARK_WEIGHTD_MESH_LAYOUT_TWO_PORTS;
    packed = layout | (port << 2u) | (local << 4u) | (remote << 6u);
    weightd_mesh.peer_link_flags[peer] = (port != 0u ? SPARK_WEIGHTD_MESH_PEER_QP_PAIR_LINK : 0u) |
        (layout == SPARK_WEIGHTD_MESH_LAYOUT_DEGRADED ? SPARK_WEIGHTD_MESH_PEER_QP_DEGRADED : 0u);
    if (weightd_mesh.peer_layout[peer] == packed)
        return;
    weightd_mesh.peer_layout[peer] = packed;
    wm_ports_text(local, local_text, sizeof(local_text));
    wm_ports_text(remote, remote_text, sizeof(remote_text));
    if (layout != SPARK_WEIGHTD_MESH_LAYOUT_DEGRADED) {
        fprintf(stderr,
            "WD-MESH-LAYOUT rank=%u peer=%u peer_rank=%u port=%s layout=%s ports=%s/%s\n",
            weightd_mesh.local_rank, peer, peer_rank, wm_port_name(port),
            layout == SPARK_WEIGHTD_MESH_LAYOUT_TWO_PORTS ? "two-ports" : "one-port",
            local_text, remote_text);
        return;
    }
    missing = (local & ~remote) != 0u ? (local & ~remote) : (remote & ~local);
    fprintf(stderr,
        "WD-MESH-LAYOUT rank=%u peer=%u peer_rank=%u port=%s layout=degraded "
        "ports=%s/%s: %s %u has no %s port up, so the link shares %s\n",
        weightd_mesh.local_rank, peer, peer_rank, wm_port_name(port), local_text, remote_text,
        (local & ~remote) != 0u ? "rank" : "this node, rank",
        (local & ~remote) != 0u ? peer_rank : weightd_mesh.local_rank,
        wm_port_name((missing & 1u) != 0u ? 0u : 1u), wm_port_name(port));
}

static void wm_wire_scan_rts(SparkWeightdMeshWirePlan *plan, uint32_t peer)
{
    uint32_t send_rts = wm_qp_in_rts(weightd_mesh.send_qps[peer]);
    uint32_t recv_rts = wm_qp_in_rts(weightd_mesh.recv_qps[peer]);
    weightd_mesh.peer_qp_flags[peer] =
        send_rts * SPARK_WEIGHTD_MESH_PEER_QP_SEND_RTS |
        recv_rts * SPARK_WEIGHTD_MESH_PEER_QP_RECV_RTS |
        weightd_mesh.peer_link_flags[peer];
    plan->force_wire[peer] = SparkWeightdMeshRewireNeeded(
        plan->records[peer].boot_ns, weightd_mesh.wired_boot_ns[peer], send_rts, recv_rts);
    plan->repair[peer] = plan->force_wire[peer];
    if (plan->records[peer].wire_generation != weightd_mesh.peer_generation_seen[peer]) {
        plan->force_wire[peer] = 1u;
        fprintf(stderr,
            "WD-QP-RESYNC rank=%u peer=%u generation=%" PRIu64
            " — the peer repaired its queue pairs; re-transitioning ours so both restart at PSN 0\n",
            weightd_mesh.local_rank, peer, plan->records[peer].wire_generation);
    }
    if (plan->force_wire[peer] == 0u) {
        if (weightd_mesh.resync_generation[peer] != 0u) {
            plan->wired = 0u;
            plan->changed = 1u;
            return;
        }
        wm_peer_set(peer, SPARK_WEIGHTD_MESH_PEER_WIRED, SPARK_STATUS_OK);
        return;
    }
    plan->changed = 1u;
    if (plan->repair[peer] != 0u) {
        fprintf(stderr,
            "WD-QP-REPAIR rank=%u peer=%u — qp left RTS after errors; "
            "re-transitioning on the same record and asking the peer to resynchronize\n",
            weightd_mesh.local_rank, peer);
    }
}

static void wm_wire_scan_peer(SparkWeightdMeshWirePlan *plan, uint32_t peer)
{
    uint32_t peer_rank = peer < weightd_mesh.local_rank ? peer : peer + 1u;
    uint32_t mine = weightd_mesh.local_rank < peer_rank
        ? weightd_mesh.local_rank : weightd_mesh.local_rank - 1u;
    SparkStatus status;
    plan->force_wire[peer] = 0u;
    plan->repair[peer] = 0u;
    if ((weightd_mesh.rank_mask & (1u << peer_rank)) == 0u)
        return;
    status = wm_read_peer_record(peer_rank, &plan->records[peer]);
    if (status != SPARK_STATUS_OK) {
        uint32_t st = status == SPARK_STATUS_BUSY
            ? SPARK_WEIGHTD_MESH_PEER_NO_RECORD : SPARK_WEIGHTD_MESH_PEER_RECORD_REJECTED;
        plan->wired = 0u;
        plan->changed = 1u;
        weightd_mesh.stat_record_failures++;
        wm_peer_set(peer, st, (uint32_t)status);
        return;
    }
    weightd_mesh.peer_record_boot_ns[peer] = plan->records[peer].boot_ns;
    if (wm_record_usable(peer, &plan->records[peer], &plan->port[peer]) == 0u) {
        plan->wired = 0u;
        plan->changed = 1u;
        wm_peer_set(peer, SPARK_WEIGHTD_MESH_PEER_RECORD_INVALID, SPARK_STATUS_OK);
        return;
    }
    if (plan->records[peer].boot_ns != weightd_mesh.wired_boot_ns[peer]) {
        plan->changed = 1u;
        plan->force_wire[peer] = 1u;
        return;
    }
    if (weightd_mesh.resync_generation[peer] != 0u &&
        plan->records[peer].seen_generation[mine] >= weightd_mesh.resync_generation[peer]) {
        fprintf(stderr,
            "WD-QP-RESYNC-DONE rank=%u peer=%u generation=%" PRIu64
            " — the peer re-transitioned its queue pairs; both sides restart at PSN 0\n",
            weightd_mesh.local_rank, peer, weightd_mesh.resync_generation[peer]);
        weightd_mesh.resync_generation[peer] = 0u;
        plan->changed = 1u;
    }
    wm_wire_scan_rts(plan, peer);
}

static void wm_log_wire_fail(
    uint32_t peer, uint32_t port, const char *qp_name, const char *stage,
    const SparkWeightdMeshQpInfo *target)
{
    int32_t err = (int32_t)errno;
    uint64_t boot_ns = weightd_mesh.peer_record_boot_ns[peer];
    char text[40];
    weightd_mesh.stat_wire_failures++;
    if (weightd_mesh.failed_boot_ns[peer] != boot_ns) {
        weightd_mesh.failed_boot_ns[peer] = boot_ns;
        wm_gid_text(target->gid, text, sizeof(text));
        fprintf(stderr,
            "WD-WIRE-FAIL rank=%u peer=%u link=%s qp=%s transition=%s errno=%" PRId32
            " target_qpn=%u gid=%s boot=%" PRIu64 "; repeats are counted in WD-MESH-STATS\n",
            weightd_mesh.local_rank, peer, port != 0u ? "pair" : "switch",
            qp_name, stage, err, target->remote_qpn, text, boot_ns);
    }
    weightd_mesh.peer_qp_flags[peer] &=
        ~(SPARK_WEIGHTD_MESH_PEER_QP_SEND_RTS | SPARK_WEIGHTD_MESH_PEER_QP_RECV_RTS);
    wm_peer_set(peer, SPARK_WEIGHTD_MESH_PEER_WIRE_FAILED, SPARK_STATUS_DRIVER_LOAD_ERROR);
}

static void wm_commit_wired_peer(
    uint32_t peer, uint32_t port, uint32_t r_recv, uint32_t rkey,
    const SparkWeightdMeshRecord *rec)
{
    uint32_t peer_rank = peer < weightd_mesh.local_rank ? peer : peer + 1u;
    uint32_t link = wm_link_ports(peer_rank, rec->switched_pair);
    if (weightd_mesh.peer_state[peer] == SPARK_WEIGHTD_MESH_PEER_WIRED &&
        weightd_mesh.wired_boot_ns[peer] != rec->boot_ns)
        wm_changed();
    wm_layout_locked(peer, port, weightd_mesh.ports & link, rec->ports & link);
    weightd_mesh.peer_qp_flags[peer] = SPARK_WEIGHTD_MESH_PEER_QP_SEND_RTS |
        SPARK_WEIGHTD_MESH_PEER_QP_RECV_RTS | weightd_mesh.peer_link_flags[peer];
    wm_peer_set(peer, SPARK_WEIGHTD_MESH_PEER_WIRED, SPARK_STATUS_OK);
    weightd_mesh.failed_boot_ns[peer] = UINT64_C(0);
    weightd_mesh.qp_info[peer].remote_qpn = r_recv;
    weightd_mesh.qp_info[peer].rkey = rkey;
    weightd_mesh.qp_info[peer].remote_addr = rec->recv_addr;
    weightd_mesh.wired_boot_ns[peer] = rec->boot_ns;
    wm_lane_plan_refresh_all();
    weightd_mesh.stat_rewires++;
    fprintf(stderr, "WD-WIRED rank=%u peer=%u addr=%" PRIx64 " rkey=%u boot=%" PRIu64 "\n",
        weightd_mesh.local_rank, peer, rec->recv_addr, rkey, rec->boot_ns);
}

static uint32_t wm_wire_peer_locked(const SparkWeightdMeshWirePlan *plan, uint32_t peer)
{
    uint32_t peer_rank = peer < weightd_mesh.local_rank ? peer : peer + 1u;
    uint32_t mine = weightd_mesh.local_rank < peer_rank
        ? weightd_mesh.local_rank : weightd_mesh.local_rank - 1u;
    const SparkWeightdMeshRecord *rec = &plan->records[peer];
    uint32_t port = plan->port[peer];
    uint32_t pair = port != weightd_mesh.home_port ? 1u : 0u;
    uint32_t rpair = wm_record_slot(rec, port);
    uint32_t sgid = pair != 0u ? weightd_mesh.pair_sgid_index : weightd_mesh.sgid_index;
    uint32_t r_send = rpair != 0u ? rec->pair_send_qpn[mine] : rec->send_qpn[mine];
    uint32_t r_recv = rpair != 0u ? rec->pair_recv_qpn[mine] : rec->recv_qpn[mine];
    uint32_t rkey = rpair != 0u ? rec->pair_rkey : rec->rkey;
    SparkWeightdMeshQpInfo dst = {
        0u, r_recv, rpair != 0u ? rec->pair_lid : rec->lid, {0}, rkey, rec->recv_addr
    };
    const char *qp_name = "send";
    const char *stage = "";
    SparkStatus status;
    memcpy(dst.gid, rpair != 0u ? rec->pair_gid : rec->gid, sizeof(dst.gid));
    (void)wm_drain_cq_locked(SparkMonotonicNs());
    status = wm_peer_slot_locked(peer, pair, &stage);
    if (status == SPARK_STATUS_OK)
        status = wm_transition_qp_stage(weightd_mesh.send_qps[peer], &dst, sgid, &stage);
    (void)wm_drain_cq_locked(SparkMonotonicNs());
    wm_send_queue_reset(peer);
    if (status == SPARK_STATUS_OK) {
        qp_name = "recv";
        dst.remote_qpn = r_send;
        status = wm_transition_qp_stage(weightd_mesh.recv_qps[peer], &dst, sgid, &stage);
    }
    if (status != SPARK_STATUS_OK) {
        wm_log_wire_fail(peer, port, qp_name, stage, &dst);
        return 0u;
    }
    wm_commit_wired_peer(peer, port, r_recv, rkey, rec);
    return 1u;
}

static void wm_wire_ready_locked(uint32_t wired)
{
    char ports[160];
    uint32_t peer;
    uint32_t two_ports = 0u;
    uint32_t one_port = 0u;
    if (wired == 0u) {
        if (weightd_mesh.mesh_ready != 0u) {
            weightd_mesh.stat_unready++;
            weightd_mesh.ready_since_ns = 0u;
            wm_changed();
        }
        __atomic_store_n(&weightd_mesh.mesh_ready, 0u, __ATOMIC_RELEASE);
        return;
    }
    if (weightd_mesh.mesh_ready == 0u) {
        weightd_mesh.ready_since_ns = SparkMonotonicNs();
        wm_changed();
    }
    wm_phase("wired");
    __atomic_store_n(&weightd_mesh.mesh_ready, 1u, __ATOMIC_RELEASE);
    wm_wake();
    __atomic_store_n(&weightd_mesh.send_err_window, UINT64_C(0), __ATOMIC_RELAXED);
    weightd_mesh.degraded_logged = 0u;
    weightd_mesh.quiesce_until_ns = UINT64_C(0);
    printf("weightd-mesh: ready rank=%u peers=%u rkey=%u\n",
        weightd_mesh.local_rank,
        (uint32_t)__builtin_popcount(weightd_mesh.rank_mask) - 1u,
        weightd_mesh.recv_mr->rkey);
    fflush(stdout);
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        uint32_t bit = 1u << (peer < weightd_mesh.local_rank ? peer : peer + 1u);
        uint32_t kind = weightd_mesh.peer_layout[peer] & 3u;
        if (weightd_mesh.peer_state[peer] != SPARK_WEIGHTD_MESH_PEER_WIRED)
            continue;
        if (kind == SPARK_WEIGHTD_MESH_LAYOUT_TWO_PORTS)
            two_ports |= bit;
        else if (kind == SPARK_WEIGHTD_MESH_LAYOUT_ONE_PORT)
            one_port |= bit;
    }
    wm_ports_text(weightd_mesh.ports, ports, sizeof(ports));
    fprintf(stderr,
        "WD-MESH-LAYOUT-READY rank=%u ports=%s two_ports=0x%04x one_port=0x%04x degraded=0x%04x\n",
        weightd_mesh.local_rank, ports, two_ports, one_port, wm_degraded_mask());
}

static void wm_peer_reset_locked(uint32_t peer, const char *reason, uint64_t record_boot_ns)
{
    uint64_t mask = UINT64_C(0xF) << (4u * peer);
    uint32_t index;
    uint32_t cells = 0u;
    uint32_t bits = 0u;
    uint32_t physical = peer < weightd_mesh.local_rank ? peer : peer + 1u;
    uint32_t send = weightd_mesh.send_pending[peer];
    uint32_t rpc = weightd_mesh.rpc_pending[peer];
    for (index = 0u; index < SPARK_WEIGHTD_MESH_RECORDS; index++) {
        uint64_t lost = weightd_mesh.transfers[index].pending & mask;
        if (lost == 0u)
            continue;
        weightd_mesh.transfers[index].pending &= ~mask;
        weightd_mesh.transfers[index].chained &= ~(1u << peer);
        if (weightd_mesh.transfers[index].failed == 0u) {
            weightd_mesh.transfers[index].failed = SPARK_WEIGHTD_MESH_TRANSFER_PEER_RESET;
            weightd_mesh.transfers[index].reset_peer = physical;
            wm_changed();
        }
        cells++;
        bits += (uint32_t)__builtin_popcountll(lost);
    }
    weightd_mesh.send_pending_total -=
        send <= weightd_mesh.send_pending_total ? send : weightd_mesh.send_pending_total;
    weightd_mesh.send_pending[peer] = 0u;
    weightd_mesh.send_queues[peer].wr_retired = weightd_mesh.send_queues[peer].wr_issued;
    weightd_mesh.rpc_pending[peer] = 0u;
    weightd_mesh.wire_epoch[peer]++;
    if (cells == 0u && send == 0u && rpc == 0u)
        return;
    weightd_mesh.peer_resets[peer]++;
    weightd_mesh.stat_peer_resets++;
    weightd_mesh.stat_peer_reset_bits += bits;
    fprintf(stderr,
        "WD-PEER-RESET rank=%u peer=%u physical=%u reason=%s wired_boot=%" PRIu64
        " record_boot=%" PRIu64 " cells=%u bits=%u send_pending=%u rpc_pending=%u\n",
        weightd_mesh.local_rank, peer, physical, reason,
        weightd_mesh.wired_boot_ns[peer], record_boot_ns, cells, bits, send, rpc);
}

static void wm_apply_forced_wire(SparkWeightdMeshWirePlan *plan, uint32_t peer, uint32_t *republish)
{
    uint32_t booted = plan->records[peer].boot_ns != weightd_mesh.wired_boot_ns[peer] ? 1u : 0u;
    const char *why = "peer-resync";
    if (booted != 0u)
        why = "record";
    else if (plan->repair[peer] != 0u)
        why = "qp-repair";
    wm_peer_reset_locked(peer, why, plan->records[peer].boot_ns);
    if (wm_wire_peer_locked(plan, peer) == 0u) {
        plan->wired = 0u;
        return;
    }
    if (weightd_mesh.peer_generation_seen[peer] != plan->records[peer].wire_generation) {
        weightd_mesh.peer_generation_seen[peer] = plan->records[peer].wire_generation;
        *republish = 1u;
    }
    if (booted != 0u) {
        weightd_mesh.resync_generation[peer] = 0u;
    } else if (plan->repair[peer] != 0u) {
        weightd_mesh.resync_generation[peer] = weightd_mesh.wire_generation;
        weightd_mesh.stat_resyncs++;
        *republish = 1u;
    }
}

static void wm_apply_wire_plan(SparkWeightdMeshWirePlan *plan)
{
    uint32_t peer;
    uint32_t republish = 0u;
    uint32_t bumped = 0u;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        if (plan->repair[peer] != 0u &&
            plan->records[peer].boot_ns == weightd_mesh.wired_boot_ns[peer])
            bumped = 1u;
    }
    if (bumped != 0u)
        weightd_mesh.wire_generation++;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        if (plan->force_wire[peer] != 0u)
            wm_apply_forced_wire(plan, peer, &republish);
    }
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        if (weightd_mesh.resync_generation[peer] != 0u)
            plan->wired = 0u;
    }
    if (republish != 0u || bumped != 0u) {
        SparkWeightdMeshRecord own_record;
        wm_fill_record(&own_record);
        if (wm_write_record(&own_record) != SPARK_STATUS_OK) {
            fprintf(stderr,
                "WD-QP-RESYNC-PUBLISH-FAILED rank=%u generation=%" PRIu64
                "; peers keep their old view until the next scan\n",
                weightd_mesh.local_rank, weightd_mesh.wire_generation);
        }
    }
}

static void wm_try_wire(void)
{
    SparkWeightdMeshWirePlan plan;
    uint32_t peer;
    uint32_t repair;
    plan.changed = __atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_ACQUIRE) == 0u ? 1u : 0u;
    plan.wired = 1u;
    weightd_mesh.stat_trywire++;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++)
        wm_wire_scan_peer(&plan, peer);
    if (plan.changed == 0u)
        return;
    wm_wire_acquire();
    wm_hybrid_revoke_locked();
    repair = wm_drain_cq_locked(SparkMonotonicNs());
    wm_apply_wire_plan(&plan);
    wm_wire_ready_locked(plan.wired);
    if (plan.wired != 0u)
        wm_hybrid_refresh_locked(weightd_mesh.hybrid_owner_band);
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    wm_ready_marker_sync();
    if (repair != 0u)
        __atomic_store_n(&weightd_mesh.repair_pending, 1u, __ATOMIC_RELEASE);
}

static struct ibv_context *wm_open_context(const char *interface_name)
{
    struct ibv_device **devices;
    struct ibv_context *context = 0;
    int32_t device_count = 0;
    int32_t idx;
    devices = ibv_get_device_list(&device_count);
    for (idx = 0; devices != 0 && idx < device_count && context == 0; idx++) {
        const char *name = ibv_get_device_name(devices[idx]);
        if (name != 0 && strcmp(name, interface_name) == 0)
            context = ibv_open_device(devices[idx]);
    }
    if (devices != 0)
        ibv_free_device_list(devices);
    if (context == 0) {
        fprintf(stderr, "WD-MESH-PORT interface=%s: no such RDMA device; the port is not used\n",
            interface_name);
    }
    return context;
}

static const char *wm_port_probe(SparkWeightdMeshPort *port, uint32_t *active)
{
    struct ibv_port_attr attributes;
    union ibv_gid gid;
    *active = 0u;
    if (ibv_query_port(port->context, 1, &attributes) != 0 || attributes.state != IBV_PORT_ACTIVE)
        return "port 1 not active";
    *active = 1u;
    if (ibv_query_gid(port->context, 1, (int32_t)port->sgid_index, &gid) != 0)
        return "gid query failed";
    if (wm_gid_address(gid.raw) == 0u)
        return "gid holds no IPv4 RoCE address";
    port->lid = (uint16_t)attributes.lid;
    memcpy(port->gid, gid.raw, sizeof(port->gid));
    return 0;
}

static uint32_t wm_port_poll_step(
    SparkWeightdMeshPort *port, uint32_t index, uint64_t started,
    uint64_t *first_up, uint32_t *usable)
{
    uint64_t now = SparkMonotonicNs();
    uint32_t active = 0u;
    const char *reason;
    char text[40];
    if (port->state != SPARK_WEIGHTD_MESH_PORT_PENDING)
        return 0u;
    reason = wm_port_probe(port, &active);
    if (reason == 0) {
        port->state = SPARK_WEIGHTD_MESH_PORT_UP;
        if (*usable == 0u)
            *first_up = now;
        *usable |= 1u << index;
        wm_gid_text(port->gid, text, sizeof(text));
        fprintf(stderr, "WD-MESH-ADDRESS interface=%s sgid=%u address=%s waited=%" PRIu64 " ms\n",
            port->name, port->sgid_index, text, (now - started) / UINT64_C(1000000));
        return 0u;
    }
    if (reason != port->logged) {
        fprintf(stderr, "WD-MESH-WAIT-ADDRESS interface=%s sgid=%u: %s\n",
            port->name, port->sgid_index, reason);
        port->logged = reason;
    }
    if (now - started >= weightd_mesh_address_wait_ns) {
        fprintf(stderr,
            "WD-MESH-ADDRESS-DEADLINE interface=%s sgid=%u after %" PRIu64
            " ms: %s; the port is not used\n",
            port->name, port->sgid_index, (now - started) / UINT64_C(1000000), reason);
        port->state = SPARK_WEIGHTD_MESH_PORT_UNUSED;
        return 0u;
    }
    if (active == 0u && *usable != 0u && now - *first_up >= weightd_mesh_port_grace_ns) {
        fprintf(stderr,
            "WD-MESH-PORT interface=%s sgid=%u: %s %" PRIu64
            " ms after another port came up; the port is not used\n",
            port->name, port->sgid_index, reason, (now - *first_up) / UINT64_C(1000000));
        port->state = SPARK_WEIGHTD_MESH_PORT_UNUSED;
        return 0u;
    }
    return 1u << index;
}

static SparkStatus wm_wait_ports(SparkWeightdMeshPort *ports, uint32_t count, uint32_t *usable)
{
    struct timespec pause = {0, SPARK_WEIGHTD_MESH_ADDRESS_POLL_NS};
    uint64_t started = SparkMonotonicNs();
    uint64_t first_up = 0u;
    uint32_t index;
    *usable = 0u;
    for (;;) {
        uint32_t pending = 0u;
        for (index = 0u; index < count; index++)
            pending |= wm_port_poll_step(&ports[index], index, started, &first_up, usable);
        if (pending == 0u)
            break;
        if (nanosleep(&pause, 0) != 0 && errno == EINTR) {
            fprintf(stderr, "WD-MESH-WAIT-ADDRESS: interrupted; startup stopped\n");
            return SPARK_STATUS_IO_ERROR;
        }
    }
    if (*usable == 0u) {
        fprintf(stderr,
            "WD-MESH-NO-PORT rank=%u: no configured port is active with an IPv4 RoCE address; "
            "startup failed\n", weightd_mesh.local_rank);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    return SPARK_STATUS_OK;
}

#endif
