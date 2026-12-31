#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_WIRE_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_WIRE_H
#include "sparkpipe/spark_dry.h"
#include "weightd_mesh_wait.h"

static uint32_t wm_qp_in_rts(struct ibv_qp *qp)
{
    struct ibv_qp_attr a = {0};
    struct ibv_qp_init_attr ia = {0};
    return !qp || (!ibv_query_qp(qp, &a, IBV_QP_STATE, &ia) && a.qp_state == IBV_QPS_RTS);
}

static const char *wm_record_check_reason(
    uint32_t peer, const SparkWeightdMeshRecord *r, uint32_t loc, uint32_t rem, uint32_t *port)
{
    uint32_t pr = wm_peer_rank(peer), mine = weightd_mesh.local_rank - (weightd_mesh.local_rank >= pr);
    if (!r->ports || (r->ports & ~3u))
        return "peer record names no usable port";
    if (!(loc & rem))
        return "no port in common";
    *port = wm_peer_port(peer, loc & rem);
    uint32_t rs = *port != !(r->ports & 1u);
    if (rs && !r->pair_rkey)
        return "peer record has no key on the second link";
    if (!(rs ? r->pair_send_qpn[mine] : r->send_qpn[mine]) || !(rs ? r->pair_recv_qpn[mine] : r->recv_qpn[mine]))
        return "peer record has no queue pair for this link";
    return wm_gid_address(rs ? r->pair_gid : r->gid) ? 0 : "gid is not an IPv4 RoCE address";
}

static uint32_t wm_record_usable(uint32_t peer, const SparkWeightdMeshRecord *r, uint32_t *port)
{
    uint32_t link = wm_link_ports(wm_peer_rank(peer), r->switched_pair);
    uint32_t loc = weightd_mesh.ports & link, rem = r->ports & link;
    *port = 0u;
    const char *why = wm_record_check_reason(peer, r, loc, rem, port);
    if (!why) {
        weightd_mesh.invalid_boot_ns[peer] = 0u;
        return 1u;
    }
    weightd_mesh.stat_record_invalid++;
    if (weightd_mesh.invalid_boot_ns[peer] != r->boot_ns) {
        uint32_t rs = (loc & rem) && (*port != !(r->ports & 1u));
        char gt[40], lt[160], rt[160];
        weightd_mesh.invalid_boot_ns[peer] = r->boot_ns;
        wm_gid_text(rs ? r->pair_gid : r->gid, gt, sizeof gt);
        wm_ports_text(loc, lt, sizeof lt);
        wm_ports_text(rem, rt, sizeof rt);
        SP_ERR("WD-MESH-RECORD-INVALID rank=%u peer=%u link=%s gid=%s boot=%" PRIu64
            " ports=%s/%s: %s; waiting for a new record\n",
            weightd_mesh.local_rank, peer, *port ? "pair" : "switch", gt, r->boot_ns, lt, rt, why);
    }
    return 0u;
}

static SparkStatus wm_peer_slot_locked(uint32_t peer, uint32_t slot, const char **stage)
{
    struct ibv_qp *sq = weightd_mesh.slot_send_qps[slot][peer], *rq = weightd_mesh.slot_recv_qps[slot][peer];
    if (!sq || !rq) {
        *stage = "SLOT";
        errno = ENODEV;
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (weightd_mesh.send_qps[peer] == sq && weightd_mesh.recv_qps[peer] == rq)
        return SPARK_STATUS_OK;
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_RESET};
    if (weightd_mesh.send_qps[peer])
        ibv_modify_qp(weightd_mesh.send_qps[peer], &a, IBV_QP_STATE);
    if (weightd_mesh.recv_qps[peer])
        ibv_modify_qp(weightd_mesh.recv_qps[peer], &a, IBV_QP_STATE);
    weightd_mesh.send_qps[peer] = sq;
    weightd_mesh.recv_qps[peer] = rq;
    weightd_mesh.pair_slot_peers = (weightd_mesh.pair_slot_peers & ~(1u << peer)) | (slot << peer);
    *stage = "SQ";
    return wm_send_queue_init(peer, sq, slot, weightd_mesh.slot_send_inline[slot][peer]);
}

static void wm_layout_locked(uint32_t peer, uint32_t port, uint32_t loc, uint32_t rem)
{
    uint32_t pr = wm_peer_rank(peer), lay = loc == 3u ? SPARK_WEIGHTD_MESH_LAYOUT_TWO_PORTS
        : SPARK_WEIGHTD_MESH_LAYOUT_ONE_PORT;
    if (loc != rem)
        lay = SPARK_WEIGHTD_MESH_LAYOUT_DEGRADED;
    uint32_t pk = lay | (port << 2u) | (loc << 4u) | (rem << 6u);
    SP_AS(&weightd_mesh.peer_link_flags[peer], (port ? SPARK_WEIGHTD_MESH_PEER_QP_PAIR_LINK : 0u) |
        (lay == SPARK_WEIGHTD_MESH_LAYOUT_DEGRADED ? SPARK_WEIGHTD_MESH_PEER_QP_DEGRADED : 0u));
    if (weightd_mesh.peer_layout[peer] == pk)
        return;
    weightd_mesh.peer_layout[peer] = pk;
    char lt[160], rt[160];
    wm_ports_text(loc, lt, sizeof lt);
    wm_ports_text(rem, rt, sizeof rt);
    if (lay != SPARK_WEIGHTD_MESH_LAYOUT_DEGRADED) {
        SP_ERR("WD-MESH-LAYOUT rank=%u peer=%u peer_rank=%u port=%s layout=%s ports=%s/%s\n",
            weightd_mesh.local_rank, peer, pr, wm_port_name(port),
            lay == SPARK_WEIGHTD_MESH_LAYOUT_TWO_PORTS ? "two-ports" : "one-port", lt, rt);
        return;
    }
    uint32_t lm = loc & ~rem, miss = lm ? lm : (rem & ~loc);
    SP_ERR("WD-MESH-LAYOUT rank=%u peer=%u peer_rank=%u port=%s layout=degraded "
        "ports=%s/%s: %s %u has no %s port up, so the link shares %s\n",
        weightd_mesh.local_rank, peer, pr, wm_port_name(port), lt, rt,
        lm ? "rank" : "this node, rank", lm ? pr : weightd_mesh.local_rank,
        wm_port_name(!(miss & 1u)), wm_port_name(port));
}

static void wm_wire_scan_rts(SparkWeightdMeshWirePlan *p, uint32_t peer)
{
    uint32_t sr = wm_qp_in_rts(weightd_mesh.send_qps[peer]), rr = wm_qp_in_rts(weightd_mesh.recv_qps[peer]);
    weightd_mesh.peer_qp_flags[peer] = sr * SPARK_WEIGHTD_MESH_PEER_QP_SEND_RTS |
        rr * SPARK_WEIGHTD_MESH_PEER_QP_RECV_RTS | SP_AL(&weightd_mesh.peer_link_flags[peer]);
    p->force_wire[peer] = p->repair[peer] = SparkWeightdMeshRewireNeeded(
        p->records[peer].boot_ns, weightd_mesh.wired_boot_ns[peer], sr, rr);
    if (p->records[peer].wire_generation != weightd_mesh.peer_generation_seen[peer]) {
        p->force_wire[peer] = 1u;
        SP_ERR("WD-QP-RESYNC rank=%u peer=%u generation=%" PRIu64
            " — the peer repaired its queue pairs; re-transitioning ours so both restart at PSN 0\n",
            weightd_mesh.local_rank, peer, p->records[peer].wire_generation);
    }
    if (!p->force_wire[peer]) {
        if (weightd_mesh.resync_generation[peer]) {
            p->wired = 0u;
            p->changed = 1u;
        }
        else
            wm_peer_set(peer, SPARK_WEIGHTD_MESH_PEER_WIRED, SPARK_STATUS_OK);
        return;
    }
    p->changed = 1u;
    if (p->repair[peer])
        SP_ERR("WD-QP-REPAIR rank=%u peer=%u — qp left RTS after errors; "
            "re-transitioning on the same record and asking the peer to resynchronize\n",
            weightd_mesh.local_rank, peer);
}

static void wm_wire_scan_peer(SparkWeightdMeshWirePlan *p, uint32_t peer, SparkStatus st)
{
    uint32_t pr = wm_peer_rank(peer), mine = weightd_mesh.local_rank - (weightd_mesh.local_rank >= pr);
    p->force_wire[peer] = p->repair[peer] = 0u;
    if (!(weightd_mesh.rank_mask & (1u << pr)))
        return;
    if (st) {
        p->wired = 0u;
        p->changed = 1u;
        weightd_mesh.stat_record_failures++;
        wm_peer_set(peer, st == SPARK_STATUS_BUSY ? SPARK_WEIGHTD_MESH_PEER_NO_RECORD
            : SPARK_WEIGHTD_MESH_PEER_RECORD_REJECTED, (uint32_t)st);
        return;
    }
    SP_AS(&weightd_mesh.peer_record_boot_ns[peer], p->records[peer].boot_ns);
    if (!wm_record_usable(peer, &p->records[peer], &p->port[peer])) {
        p->wired = 0u;
        p->changed = 1u;
        wm_peer_set(peer, SPARK_WEIGHTD_MESH_PEER_RECORD_INVALID, SPARK_STATUS_OK);
        return;
    }
    if (p->records[peer].boot_ns != weightd_mesh.wired_boot_ns[peer]) {
        p->changed = p->force_wire[peer] = 1u;
        return;
    }
    if (weightd_mesh.resync_generation[peer] &&
        p->records[peer].seen_generation[mine] >= weightd_mesh.resync_generation[peer]) {
        SP_ERR("WD-QP-RESYNC-DONE rank=%u peer=%u generation=%" PRIu64
            " — the peer re-transitioned its queue pairs; both sides restart at PSN 0\n",
            weightd_mesh.local_rank, peer, weightd_mesh.resync_generation[peer]);
        weightd_mesh.resync_generation[peer] = 0u;
        p->changed = 1u;
    }
    wm_wire_scan_rts(p, peer);
}

static uint32_t wm_fail_wire_peer(
    uint32_t peer, uint32_t port, const char *qpn, const char *stg, const SparkWeightdMeshQpInfo *dst)
{
    int32_t err = errno;
    uint64_t bn = weightd_mesh.peer_record_boot_ns[peer];
    weightd_mesh.stat_wire_failures++;
    if (weightd_mesh.failed_boot_ns[peer] != bn) {
        char gt[40];
        weightd_mesh.failed_boot_ns[peer] = bn;
        wm_gid_text(dst->gid, gt, sizeof gt);
        SP_ERR("WD-WIRE-FAIL rank=%u peer=%u link=%s qp=%s transition=%s errno=%" PRId32
            " target_qpn=%u gid=%s boot=%" PRIu64 "; repeats are counted in WD-MESH-STATS\n",
            weightd_mesh.local_rank, peer, port ? "pair" : "switch", qpn, stg, err, dst->remote_qpn, gt, bn);
    }
    weightd_mesh.peer_qp_flags[peer] &=
        ~(SPARK_WEIGHTD_MESH_PEER_QP_SEND_RTS | SPARK_WEIGHTD_MESH_PEER_QP_RECV_RTS);
    wm_peer_set(peer, SPARK_WEIGHTD_MESH_PEER_WIRE_FAILED, SPARK_STATUS_DRIVER_LOAD_ERROR);
    return 0u;
}

static uint32_t wm_commit_wired(
    uint32_t peer, uint32_t port, uint32_t r_recv, uint32_t rkey, const SparkWeightdMeshRecord *rec)
{
    uint32_t pr = wm_peer_rank(peer), link = wm_link_ports(pr, rec->switched_pair);
    if (weightd_mesh.peer_state[peer] == SPARK_WEIGHTD_MESH_PEER_WIRED &&
        weightd_mesh.wired_boot_ns[peer] != rec->boot_ns)
        WM_CHG;
    wm_layout_locked(peer, port, weightd_mesh.ports & link, rec->ports & link);
    weightd_mesh.peer_qp_flags[peer] = SPARK_WEIGHTD_MESH_PEER_QP_SEND_RTS |
        SPARK_WEIGHTD_MESH_PEER_QP_RECV_RTS | SP_AL(&weightd_mesh.peer_link_flags[peer]);
    wm_peer_set(peer, SPARK_WEIGHTD_MESH_PEER_WIRED, SPARK_STATUS_OK);
    weightd_mesh.failed_boot_ns[peer] = 0u;
    weightd_mesh.qp_info[peer].remote_qpn = r_recv;
    weightd_mesh.qp_info[peer].rkey = rkey;
    weightd_mesh.qp_info[peer].remote_addr = rec->recv_addr;
    weightd_mesh.wired_boot_ns[peer] = rec->boot_ns;
    wm_lane_plan_refresh_all();
    weightd_mesh.stat_rewires++;
    SP_ERR("WD-WIRED rank=%u peer=%u addr=%" PRIx64 " rkey=%u boot=%" PRIu64 "\n",
        weightd_mesh.local_rank, peer, rec->recv_addr, rkey, rec->boot_ns);
    return 1u;
}

static uint32_t wm_wire_peer_locked(const SparkWeightdMeshWirePlan *plan, uint32_t peer)
{
    uint32_t pr = wm_peer_rank(peer), mine = weightd_mesh.local_rank - (weightd_mesh.local_rank >= pr);
    const SparkWeightdMeshRecord *rec = &plan->records[peer];
    uint32_t port = plan->port[peer], pair = port != weightd_mesh.home_port, rp = port != !(rec->ports & 1u);
    uint32_t sgid = pair ? weightd_mesh.pair_sgid_index : weightd_mesh.sgid_index;
    uint32_t r_send = rp ? rec->pair_send_qpn[mine] : rec->send_qpn[mine];
    uint32_t r_recv = rp ? rec->pair_recv_qpn[mine] : rec->recv_qpn[mine], rkey = rp ? rec->pair_rkey : rec->rkey;
    SparkWeightdMeshQpInfo dst = {0u, r_recv, rp ? rec->pair_lid : rec->lid, {0}, rkey, rec->recv_addr};
    const char *qpn = "send", *stg = "";
    memcpy(dst.gid, rp ? rec->pair_gid : rec->gid, sizeof dst.gid);
    wm_drain_cq_locked(WM_NOW);
    SparkStatus st = wm_peer_slot_locked(peer, pair, &stg);
    if (!st)
        st = wm_transition_qp_stage(weightd_mesh.send_qps[peer], &dst, sgid, &stg);
    int32_t err = errno;
    wm_drain_cq_locked(WM_NOW);
    wm_send_queue_reset(peer);
    if (!st) {
        qpn = "recv";
        dst.remote_qpn = r_send;
        st = wm_transition_qp_stage(weightd_mesh.recv_qps[peer], &dst, sgid, &stg);
        err = errno;
    }
    if (st) {
        errno = err;
        return wm_fail_wire_peer(peer, port, qpn, stg, &dst);
    }
    return wm_commit_wired(peer, port, r_recv, rkey, rec);
}

static void wm_wire_ready_locked(uint32_t wired)
{
    if (!wired) {
        if (weightd_mesh.mesh_ready) {
            weightd_mesh.stat_unready++;
            weightd_mesh.ready_since_ns = 0u;
            WM_CHG;
        }
        SP_AS(&weightd_mesh.mesh_ready, 0u);
        return;
    }
    if (!weightd_mesh.mesh_ready) {
        weightd_mesh.ready_since_ns = WM_NOW;
        WM_CHG;
    }
    wm_phase("wired");
    SP_AS(&weightd_mesh.mesh_ready, 1u);
    wm_wake();
    SP_SRX(&weightd_mesh.send_err_window, 0u);
    weightd_mesh.degraded_logged = weightd_mesh.quiesce_until_ns = 0u;
    printf("weightd-mesh: ready rank=%u peers=%u rkey=%u\n", weightd_mesh.local_rank,
        (uint32_t)__builtin_popcount(weightd_mesh.rank_mask) - 1u, weightd_mesh.recv_mr->rkey);
    fflush(stdout);
    uint32_t tp = 0u, op = 0u;
    SP_FOR(peer, SPARK_WEIGHTD_MESH_PEERS) {
        uint32_t bit = 1u << wm_peer_rank(peer), k = weightd_mesh.peer_layout[peer] & 3u;
        if (weightd_mesh.peer_state[peer] == SPARK_WEIGHTD_MESH_PEER_WIRED) {
            tp |= k == SPARK_WEIGHTD_MESH_LAYOUT_TWO_PORTS ? bit : 0u;
            op |= k == SPARK_WEIGHTD_MESH_LAYOUT_ONE_PORT ? bit : 0u;
        }
    }
    char pt[160];
    wm_ports_text(weightd_mesh.ports, pt, sizeof pt);
    SP_ERR("WD-MESH-LAYOUT-READY rank=%u ports=%s two_ports=0x%04x one_port=0x%04x degraded=0x%04x\n",
        weightd_mesh.local_rank, pt, tp, op, wm_degraded_mask());
}

static void wm_peer_reset_locked(uint32_t peer, const char *why, uint64_t rbn)
{
    uint64_t mask = UINT64_C(0xF) << (4u * peer);
    uint32_t cells = 0u, bits = 0u, ph = wm_peer_rank(peer);
    uint32_t sp = weightd_mesh.send_pending[peer], rp = weightd_mesh.rpc_pending[peer];
    SP_FOR(i, SPARK_WEIGHTD_MESH_RECORDS) {
        SparkWeightdMeshTransfer *t = WM_TR(i);
        uint64_t lost = t->pending & mask;
        if (!lost)
            continue;
        t->pending &= ~mask;
        t->chained &= ~(1u << peer);
        if (!t->failed) {
            t->failed = SPARK_WEIGHTD_MESH_TRANSFER_PEER_RESET;
            t->reset_peer = ph;
            WM_CHG;
        }
        cells++;
        bits += (uint32_t)__builtin_popcountll(lost);
    }
    weightd_mesh.send_pending_total -= sp <= weightd_mesh.send_pending_total ? sp : weightd_mesh.send_pending_total;
    weightd_mesh.send_pending[peer] = weightd_mesh.rpc_pending[peer] = 0u;
    WM_SQ(peer)->wr_retired = WM_SQ(peer)->wr_issued;
    weightd_mesh.wire_epoch[peer]++;
    if (!cells && !sp && !rp)
        return;
    weightd_mesh.peer_resets[peer]++;
    weightd_mesh.stat_peer_resets++;
    weightd_mesh.stat_peer_reset_bits += bits;
    SP_ERR("WD-PEER-RESET rank=%u peer=%u physical=%u reason=%s wired_boot=%" PRIu64
        " record_boot=%" PRIu64 " cells=%u bits=%u send_pending=%u rpc_pending=%u\n",
        weightd_mesh.local_rank, peer, ph, why, weightd_mesh.wired_boot_ns[peer], rbn, cells, bits, sp, rp);
}

static void wm_apply_forced_wire(SparkWeightdMeshWirePlan *p, uint32_t peer, uint32_t *repub)
{
    uint32_t bt = p->records[peer].boot_ns != weightd_mesh.wired_boot_ns[peer];
    const char *why = bt ? "record" : "peer-resync";
    if (!bt && p->repair[peer])
        why = "qp-repair";
    wm_peer_reset_locked(peer, why, p->records[peer].boot_ns);
    if (!wm_wire_peer_locked(p, peer)) {
        p->wired = 0u;
        return;
    }
    if (weightd_mesh.peer_generation_seen[peer] != p->records[peer].wire_generation) {
        weightd_mesh.peer_generation_seen[peer] = p->records[peer].wire_generation;
        *repub = 1u;
    }
    if (bt) {
        weightd_mesh.resync_generation[peer] = 0u;
    } else if (p->repair[peer]) {
        weightd_mesh.resync_generation[peer] = weightd_mesh.wire_generation;
        weightd_mesh.stat_resyncs++;
        *repub = 1u;
    }
}

static void wm_apply_wire_plan(SparkWeightdMeshWirePlan *p)
{
    uint32_t repub = 0u, bump = 0u;
    SP_FOR(i, SPARK_WEIGHTD_MESH_PEERS)
        if (p->repair[i] && p->records[i].boot_ns == weightd_mesh.wired_boot_ns[i])
            bump = 1u;
    weightd_mesh.wire_generation += bump;
    SP_FOR(i, SPARK_WEIGHTD_MESH_PEERS)
        if (p->force_wire[i])
            wm_apply_forced_wire(p, i, &repub);
    SP_FOR(i, SPARK_WEIGHTD_MESH_PEERS)
        if (weightd_mesh.resync_generation[i])
            p->wired = 0u;
    if (repub || bump) {
        SparkWeightdMeshRecord own;
        wm_fill_record(&own);
        if (wm_write_record(&own))
            SP_ERR("WD-QP-RESYNC-PUBLISH-FAILED rank=%u generation=%" PRIu64
                "; peers keep their old view until the next scan\n",
                weightd_mesh.local_rank, weightd_mesh.wire_generation);
    }
}

static void wm_try_wire(void)
{
    SparkWeightdMeshWirePlan p = {0};
    SparkStatus rst[SPARK_WEIGHTD_MESH_PEERS];
    SP_FOR(i, SPARK_WEIGHTD_MESH_PEERS) {
        uint32_t pr = wm_peer_rank(i);
        rst[i] = (weightd_mesh.rank_mask & (1u << pr)) ? wm_read_peer_record(pr, &p.records[i]) : SPARK_STATUS_OK;
    }
    WM_WLK;
    p.changed = !SP_AL(&weightd_mesh.mesh_ready);
    p.wired = 1u;
    weightd_mesh.stat_trywire++;
    SP_FOR(i, SPARK_WEIGHTD_MESH_PEERS)
        wm_wire_scan_peer(&p, i, rst[i]);
    if (!p.changed) {
        WM_WUL;
        return;
    }
    wm_hybrid_revoke_locked();
    uint32_t rep = wm_drain_cq_locked(WM_NOW);
    wm_apply_wire_plan(&p);
    wm_wire_ready_locked(p.wired);
    if (p.wired)
        wm_hybrid_refresh_locked(weightd_mesh.hybrid_owner_band);
    uint32_t rdy = SP_AL(&weightd_mesh.mesh_ready);
    WM_WUL;
    if (!rdy)
        wm_ready_marker_remove(0u);
    else if (!wm_ready_marker_current())
        wm_ready_marker_write();
    if (rep)
        SP_AS(&weightd_mesh.repair_pending, 1u);
}

static struct ibv_context *wm_open_context(const char *ifn)
{
    int32_t n = 0;
    struct ibv_device **devs = ibv_get_device_list(&n);
    struct ibv_context *ctx = 0;
    for (int32_t i = 0; devs && i < n && !ctx; i++) {
        const char *nm = ibv_get_device_name(devs[i]);
        if (nm && !strcmp(nm, ifn))
            ctx = ibv_open_device(devs[i]);
    }
    if (devs)
        ibv_free_device_list(devs);
    if (!ctx)
        SP_ERR("WD-MESH-PORT interface=%s: no such RDMA device; the port is not used\n", ifn);
    return ctx;
}

static const char *wm_port_probe(SparkWeightdMeshPort *p, uint32_t *act)
{
    struct ibv_port_attr a;
    union ibv_gid g;
    *act = 0u;
    if (ibv_query_port(p->context, 1, &a) || a.state != IBV_PORT_ACTIVE)
        return "port 1 not active";
    *act = 1u;
    if (ibv_query_gid(p->context, 1, (int32_t)p->sgid_index, &g))
        return "gid query failed";
    if (!wm_gid_address(g.raw))
        return "gid holds no IPv4 RoCE address";
    p->lid = (uint16_t)a.lid;
    memcpy(p->gid, g.raw, sizeof p->gid);
    return 0;
}

static uint32_t wm_port_poll_step(
    SparkWeightdMeshPort *p, uint32_t idx, uint64_t st, uint64_t *first_up, uint32_t *usable)
{
    if (p->state != SPARK_WEIGHTD_MESH_PORT_PENDING)
        return 0u;
    uint64_t now = WM_NOW;
    uint32_t act = 0u;
    const char *why = wm_port_probe(p, &act);
    if (!why) {
        char gt[40];
        p->state = SPARK_WEIGHTD_MESH_PORT_UP;
        if (!*usable)
            *first_up = now;
        *usable |= 1u << idx;
        wm_gid_text(p->gid, gt, sizeof gt);
        SP_ERR("WD-MESH-ADDRESS interface=%s sgid=%u address=%s waited=%" PRIu64 " ms\n",
            p->name, p->sgid_index, gt, (now - st) / 1000000u);
        return 0u;
    }
    if (why != p->logged) {
        SP_ERR("WD-MESH-WAIT-ADDRESS interface=%s sgid=%u: %s\n", p->name, p->sgid_index, why);
        p->logged = why;
    }
    if (now - st >= weightd_mesh_address_wait_ns) {
        SP_ERR("WD-MESH-ADDRESS-DEADLINE interface=%s sgid=%u after %" PRIu64 " ms: %s; the port is not used\n",
            p->name, p->sgid_index, (now - st) / 1000000u, why);
        p->state = SPARK_WEIGHTD_MESH_PORT_UNUSED;
        return 0u;
    }
    if (!act && *usable && now - *first_up >= weightd_mesh_port_grace_ns) {
        SP_ERR("WD-MESH-PORT interface=%s sgid=%u: %s %" PRIu64
            " ms after another port came up; the port is not used\n",
            p->name, p->sgid_index, why, (now - *first_up) / 1000000u);
        p->state = SPARK_WEIGHTD_MESH_PORT_UNUSED;
        return 0u;
    }
    return 1u << idx;
}

static SparkStatus wm_wait_ports(SparkWeightdMeshPort *ports, uint32_t count, uint32_t *usable)
{
    struct timespec ps = {0, SPARK_WEIGHTD_MESH_ADDRESS_POLL_NS};
    uint64_t st = WM_NOW, fu = 0u;
    *usable = 0u;
    for (;;) {
        uint32_t pend = 0u;
        SP_FOR(i, count)
            pend |= wm_port_poll_step(&ports[i], i, st, &fu, usable);
        if (!pend)
            break;
        if (nanosleep(&ps, 0) && errno == EINTR) {
            SP_ERR("WD-MESH-WAIT-ADDRESS: interrupted; startup stopped\n");
            return SPARK_STATUS_IO_ERROR;
        }
    }
    if (!*usable) {
        SP_ERR("WD-MESH-NO-PORT rank=%u: no configured port is active with an IPv4 RoCE address; "
            "startup failed\n", weightd_mesh.local_rank);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    return SPARK_STATUS_OK;
}
#endif
