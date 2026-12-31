#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_HYBRID_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_HYBRID_H
#include "sparkpipe/spark_dry.h"
#include "weightd_mesh_init.h"

static uint32_t wm_hybrid_lane_capable(uint32_t lane)
{
    if (lane >= SPARK_WEIGHTD_MESH_MAX_LANES || !weightd_mesh.hybrid_shm.base || !wm_hybrid_ctrl_ptr())
        return 0u;
    const SparkWeightdMeshLanePlan *p = WM_LP(lane);
    if ((weightd_mesh.hybrid_quarantined & (1u << lane)) || !p->valid || !p->peer_count)
        return 0u;
    if (p->peer_count > SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS)
        return 0u;
    SP_FOR(i, p->peer_count) {
        const SparkWeightdMeshSendQueue *q = WM_SQ(p->peers[i].peer);
        if (!q->buffer || q->sq_shm_off == SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE)
            return 0u;
        if (q->depth < SPARK_WEIGHTD_MESH_SEND_CAPACITY || (q->depth & (q->depth - 1u)))
            return 0u;
    }
    return 1u;
}

static void wm_hybrid_update_credits(void)
{
    SparkWeightdMeshHybridCtrl *c = wm_hybrid_ctrl_ptr();
    if (!weightd_mesh.hybrid_active || weightd_mesh.hybrid_owner_lane >= SPARK_WEIGHTD_MESH_MAX_LANES || !c)
        return;
    const SparkWeightdMeshLanePlan *p = WM_LP(weightd_mesh.hybrid_owner_lane);
    uint32_t up = 0u;
    SP_FOR(i, p->peer_count) {
        const SparkWeightdMeshSendQueue *q = WM_SQ(p->peers[i].peer);
        uint32_t sl = q->retired + q->depth, wl = q->wr_retired + SPARK_WEIGHTD_MESH_SEND_CAPACITY;
        if (c->cpu_sq_limit[i] != sl) {
            SP_SRX(&c->cpu_sq_limit[i], sl);
            up = 1u;
        }
        if (c->cpu_wr_limit[i] != wl) {
            SP_SRX(&c->cpu_wr_limit[i], wl);
            up = 1u;
        }
    }
    if (up)
        __atomic_thread_fence(__ATOMIC_RELEASE);
}

static void wm_hybrid_issued_publish(uint32_t index, uint64_t seq)
{
    SparkWeightdMeshHybridCtrl *c = wm_hybrid_ctrl_ptr();
    uint32_t cell;
    if (c && wm_hybrid_owner_cell(&cell) && index == cell)
        SP_AS(&c->cpu_issued_seq, seq);
}

static uint32_t wm_hyb_ds_ok(
    const SparkWeightdMeshPlanPeer *p, const WmSlotReq *req, uint64_t sbase, uint8_t *wqe)
{
    uint32_t xlen = (uint32_t)(req->bytes + 8u);
    struct mlx5_wqe_data_seg dseg;
    size_t pad = 16u;
    memcpy(&dseg, wqe + 32u, sizeof dseg);
    memset(wqe + 48u, 0, pad);
    if (dseg.byte_count != htobe32(xlen))
        return 0u;
    uint64_t la = be64toh(dseg.addr);
    if (dseg.lkey == p->recv_lkey_be)
        return la == (uint64_t)(uintptr_t)weightd_mesh.recv_buffer + sbase;
    if (dseg.lkey != p->staging_lkey_be)
        return 0u;
    uint64_t sb = (uint64_t)(uintptr_t)weightd_mesh.staging_buffer +
        (uint64_t)req->band * SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES + p->staging_peer_off;
    return la >= sb && la - sb <= SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES &&
        xlen <= SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES - (la - sb);
}

static uint32_t wm_hyb_read_shm(const SparkWeightdMeshSendQueue *q, uint32_t prod, uint32_t nbb, uint8_t *wqe)
{
    uint64_t sqb = (uint64_t)q->depth * 64u;
    if (!weightd_mesh.hybrid_shm.base || q->sq_shm_off == SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE)
        return 0u;
    if (!nbb || nbb > 15u || (uint64_t)q->sq_shm_off + sqb > weightd_mesh.hybrid_shm.bytes)
        return 0u;
    wm_ring_read(weightd_mesh.hybrid_shm.base + q->sq_shm_off, (size_t)sqb,
        (size_t)(prod & q->mask) * 64u, wqe, (size_t)nbb * 64u);
    return 1u;
}

static uint32_t wm_hybrid_peer_hdr_ok(
    const SparkWeightdMeshPlanPeer *p, uint32_t ds, const WmSlotReq *req, uint64_t sbase, uint32_t adv)
{
    const SparkWeightdMeshSendQueue *q = WM_SQ(p->peer);
    uint32_t prod = q->produced + adv, nbb = (ds + 3u) >> 2u, xlen = (uint32_t)(req->bytes + 8u);
    uint8_t *wqe = weightd_mesh.hybrid_wqe_stage[p->peer];
    if (adv >= wm_sq_free(q) || wm_sq_free(q) - adv < nbb || !wm_hyb_read_shm(q, prod, nbb, wqe))
        return 0u;
    struct mlx5_wqe_ctrl_seg cs;
    struct mlx5_wqe_raddr_seg rs;
    memcpy(&cs, wqe, sizeof cs);
    memcpy(&rs, wqe + 16u, sizeof rs);
    if (cs.opmod_idx_opcode != htobe32(((uint32_t)(uint16_t)prod << 8u) | MLX5_OPCODE_RDMA_WRITE) ||
        cs.qpn_ds != htobe32(p->qpn_shifted | ds) || cs.fm_ce_se != MLX5_WQE_CTRL_CQ_UPDATE)
        return 0u;
    if (cs.signature | cs.dci_stream_channel_id | cs.imm | rs.reserved)
        return 0u;
    if (sbase > SPARK_WEIGHTD_MESH_REGION_BYTES || xlen > SPARK_WEIGHTD_MESH_REGION_BYTES - sbase)
        return 0u;
    if (rs.raddr != htobe64(p->remote_base + sbase) || rs.rkey != p->rkey_be)
        return 0u;
    struct mlx5_wqe_inl_data_seg is;
    memcpy(&is, wqe + 32u, sizeof is);
    if (!(be32toh(is.byte_count) & MLX5_INLINE_SEG))
        return ds == 3u && wm_hyb_ds_ok(p, req, sbase, wqe);
    size_t used = 36u + (size_t)xlen, cap = (size_t)nbb * 64u;
    if (xlen > q->max_inline || ds != ((36u + xlen + 15u) >> 4u))
        return 0u;
    if (is.byte_count != htobe32(xlen | MLX5_INLINE_SEG) || used > cap)
        return 0u;
    if (cap > used)
        memset(wqe + used, 0, cap - used);
    return 1u;
}

static uint32_t wm_hybrid_header_ok(
    const SparkWeightdMeshLanePlan *plan, uint32_t pmask, uint32_t ds,
    const WmSlotReq *req, const uint32_t *sq_adv)
{
    uint64_t sb = ((uint64_t)req->band * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND + req->slot) *
        SPARK_WEIGHTD_MESH_SLOT_BYTES;
    SP_FOR(i, plan->peer_count) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        if ((pmask & (1u << p->target)) &&
            !wm_hybrid_peer_hdr_ok(p, ds, req, sb, sq_adv ? sq_adv[p->peer] : 0u))
            return 0u;
    }
    return 1u;
}

static uint32_t wm_hybrid_ordered_triggers(
    const SparkWeightdMeshHybridCtrl *c, uint64_t is, uint32_t ord[2], uint64_t seqs[2])
{
    uint32_t n = 0u;
    seqs[0] = SP_AL(&c->trigger[0].seq);
    seqs[1] = SP_AL(&c->trigger[1].seq);
    if (seqs[1] > is) {
        uint64_t r0 = SP_AL(&c->trigger[0].seq);
        if (r0 > seqs[0])
            seqs[0] = r0;
    }
    if (seqs[0] > is)
        ord[n++] = 0u;
    if (seqs[1] > is)
        ord[n++] = 1u;
    if (n == 2u && seqs[ord[0]] > seqs[ord[1]]) {
        uint32_t t = ord[0];
        ord[0] = ord[1];
        ord[1] = t;
    }
    return n;
}

static uint32_t wm_hybrid_trigger_valid(
    const SparkWeightdMeshLanePlan *p, uint64_t meta, uint64_t slot, uint64_t bytes)
{
    uint32_t pm = SparkWeightdMeshHybridMetaPeerMask(meta), ds = SparkWeightdMeshHybridMetaDs(meta);
    uint32_t nbb = SparkWeightdMeshHybridMetaNumBb(meta), gen = SparkWeightdMeshHybridMetaGrantGen(meta);
    if (!p->valid || gen != weightd_mesh.hybrid_grant_gen || !pm || (pm & ~p->all_peers_mask))
        return 0u;
    if (slot >= SPARK_WEIGHTD_MESH_SLOTS_PER_BAND || slot / SPARK_WEIGHTD_MESH_SLOTS_PER_RANK != p->local_rank)
        return 0u;
    if (!bytes || bytes > SPARK_WEIGHTD_MESH_SLOT_BYTES - 16u)
        return 0u;
    if (ds == 3u)
        return nbb == 1u;
    uint32_t xl = (uint32_t)(bytes + 8u);
    if (!nbb || nbb > 15u || xl > p->min_max_inline)
        return 0u;
    return ds == ((36u + xl + 15u) >> 4u) && nbb == ((ds + 3u) >> 2u);
}

static uint32_t wm_hybrid_has_room(const SparkWeightdMeshLanePlan *plan, uint32_t pmask, uint32_t nbb)
{
    SP_FOR(i, plan->peer_count) {
        uint32_t peer = plan->peers[i].peer;
        if ((pmask & (1u << plan->peers[i].target)) &&
            (weightd_mesh.send_pending[peer] >= SPARK_WEIGHTD_MESH_SEND_CAPACITY || wm_sq_free(WM_SQ(peer)) < nbb))
            return 0u;
    }
    return 1u;
}

static void wm_record_post_timing(uint32_t rec, uint64_t seq, uint64_t now_ns, uint32_t set_pub)
{
    uint64_t spent = WM_NOW - now_ns;
    weightd_mesh.timing.route_count++;
    weightd_mesh.timing.route_ns += spent;
    if (spent > weightd_mesh.timing.route_max_ns)
        weightd_mesh.timing.route_max_ns = spent;
    weightd_mesh.post_ns[rec] = now_ns;
    if (set_pub && weightd_mesh.publish_seq[rec] != seq) {
        weightd_mesh.publish_seq[rec] = seq;
        weightd_mesh.publish_ns[rec] = now_ns;
    }
    if (weightd_mesh.publish_seq[rec] == seq)
        SparkLatencyAdd(&weightd_mesh.timing.post, weightd_mesh.publish_ns[rec], now_ns);
}

static uint32_t wm_hybrid_prepare_ring(
    const SparkWeightdMeshLanePlan *plan, uint32_t pmask, uint32_t nbb, uint32_t rec, uint64_t now_ns)
{
    SparkWeightdMeshTransfer *tr = WM_TR(rec);
    if (tr->pending) {
        wm_drain_cq_locked(now_ns);
        if (tr->pending)
            return 0u;
    }
    if (SparkWeightdMeshNextTransferGeneration == (SPARK_WEIGHTD_MESH_TRANSFER_ID >> 16u) - 1u)
        return 0u;
    if (!wm_hybrid_has_room(plan, pmask, nbb)) {
        wm_drain_cq_locked(now_ns);
        if (!wm_hybrid_has_room(plan, pmask, nbb))
            return 0u;
    }
    return 1u;
}

static void wm_hybrid_commit_ring(
    const SparkWeightdMeshLanePlan *plan, SparkWeightdMeshHybridCtrl *ctrl,
    uint64_t meta, uint32_t idx, uint64_t seq)
{
    uint32_t pmask = SparkWeightdMeshHybridMetaPeerMask(meta), ds = SparkWeightdMeshHybridMetaDs(meta);
    uint32_t nbb = SparkWeightdMeshHybridMetaNumBb(meta), rec = SPARK_WEIGHTD_MESH_RECORD_OF(idx, seq), cnt = 0u;
    SparkWeightdMeshTransfer *tr = WM_TR(rec);
    *tr = (SparkWeightdMeshTransfer){.seq = seq, .generation = ++SparkWeightdMeshNextTransferGeneration};
    uint64_t wrb = SPARK_WEIGHTD_MESH_TRANSFER_ID | (tr->generation << 16u) | ((uint64_t)rec << 6u) | 3u;
    uint8_t ord[SPARK_WEIGHTD_MESH_PEERS];
    SP_FOR(i, plan->peer_count) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        if (!(pmask & (1u << p->target)))
            continue;
        SparkWeightdMeshSendQueue *q = WM_SQ(p->peer);
        uint32_t si = q->produced & q->mask;
        uint32_t w0 = htobe32(((uint32_t)(uint16_t)q->produced << 8u) | MLX5_OPCODE_RDMA_WRITE);
        wm_ring_write(q->buffer, (size_t)q->depth * 64u, (size_t)si * 64u,
            weightd_mesh.hybrid_wqe_stage[p->peer], (size_t)nbb * 64u);
        q->ring_word = (uint64_t)w0 | ((uint64_t)htobe32(p->qpn_shifted | ds) << 32u);
        q->wr_id[si] = wrb | ((uint64_t)p->peer << 2u);
        q->wqe_bbs[si] = (uint8_t)nbb;
        q->produced += nbb;
        q->wr_issued++;
        tr->pending |= 1ULL << (p->peer * 4u + 3u);
        weightd_mesh.send_pending[p->peer]++;
        ord[cnt++] = p->peer;
    }
    weightd_mesh.send_pending_total += cnt;
    weightd_mesh.issued[idx] = seq;
    SP_AS(&ctrl->cpu_issued_seq, seq);
    wm_sq_ring_order(ord, cnt);
}

static uint32_t wm_hybrid_ring_one(
    SparkWeightdMeshHybridCtrl *ctrl, uint32_t tslot, uint64_t seq, uint64_t now_ns)
{
    uint32_t ol = weightd_mesh.hybrid_owner_lane, ob = weightd_mesh.hybrid_owner_band;
    uint64_t meta = SP_RLX(&ctrl->trigger[tslot].meta), slot = SP_RLX(&ctrl->trigger[tslot].slot);
    uint64_t bytes = SP_RLX(&ctrl->trigger[tslot].bytes);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (SP_AL(&ctrl->trigger[tslot].seq) != seq || ol >= SPARK_WEIGHTD_MESH_MAX_LANES || ob >= SPARK_WEIGHTD_MESH_BANDS)
        return 0u;
    const SparkWeightdMeshLanePlan *plan = WM_LP(ol);
    if (!wm_hybrid_trigger_valid(plan, meta, slot, bytes))
        return 0u;
    uint32_t idx = ob * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + plan->local_rank;
    if (seq <= weightd_mesh.issued[idx] || wm_cell_failed(idx))
        return 0u;
    uint32_t pm = SparkWeightdMeshHybridMetaPeerMask(meta), ds = SparkWeightdMeshHybridMetaDs(meta);
    uint32_t nbb = SparkWeightdMeshHybridMetaNumBb(meta), rec = SPARK_WEIGHTD_MESH_RECORD_OF(idx, seq);
    if (!wm_hybrid_prepare_ring(plan, pm, nbb, rec, now_ns))
        return 0u;
    WmSlotReq req = {seq, slot, bytes, now_ns, ob, plan->local_rank};
    if (!wm_hybrid_header_ok(plan, pm, ds, &req, 0)) {
        WM_TR(rec)->seq = seq;
        WM_TR(rec)->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        WM_CHG;
        return 0u;
    }
    wm_hybrid_commit_ring(plan, ctrl, meta, idx, seq);
    weightd_mesh.stat_hybrid_rings++;
    wm_record_post_timing(rec, seq, now_ns, 1u);
    return 1u;
}

static uint32_t wm_cpu_doorbell_precedes(uint32_t idx, uint64_t is, uint64_t cand)
{
    uint64_t c0 = SP_AL(&wm_doorbell_at(idx, 0u)[0]), c1 = SP_AL(&wm_doorbell_at(idx, 1u)[0]);
    return (c0 > is && c0 < cand) || (c1 > is && c1 < cand);
}

static uint32_t wm_hybrid_poll_locked(uint64_t now_ns)
{
    SparkWeightdMeshHybridCtrl *c = wm_hybrid_ctrl_ptr();
    uint32_t idx, ord[2] = {0u, 0u}, rung = 0u;
    if (!weightd_mesh.hybrid_active || !SP_AL(&weightd_mesh.mesh_ready) || !wm_hybrid_owner_cell(&idx))
        return 0u;
    uint64_t is = weightd_mesh.issued[idx], seqs[2];
    uint32_t n = wm_hybrid_ordered_triggers(c, is, ord, seqs);
    SP_FOR(i, n) {
        uint64_t cand = seqs[ord[i]];
        if ((cand != is + 1u && wm_cpu_doorbell_precedes(idx, is, cand)) || !wm_hybrid_ring_one(c, ord[i], cand,
            now_ns))
            break;
        is = weightd_mesh.issued[idx];
        rung++;
    }
    return rung;
}

static uint32_t wm_hybrid_pending_trigger(const SparkWeightdMeshHybridCtrl *c)
{
    uint32_t idx, ord[2] = {0u, 0u};
    if (!c || !SP_AL(&weightd_mesh.mesh_ready) || !wm_hybrid_owner_cell(&idx) || wm_cell_failed(idx))
        return 0u;
    uint64_t is = weightd_mesh.issued[idx], seqs[2];
    uint32_t n = wm_hybrid_ordered_triggers(c, is, ord, seqs);
    SP_FOR(i, n)
        if (!wm_cpu_doorbell_precedes(idx, is, seqs[ord[i]]))
            return 1u;
    return 0u;
}

static uint32_t wm_hyb_def_pay(
    const SparkWeightdMeshLanePlan *plan, SparkWeightdMeshHybridDeferred *def, uint32_t nbb, uint32_t *sq_adv)
{
    size_t xl = (size_t)(def->bytes + 8u);
    uint32_t saw = 0u;
    SP_FOR(i, plan->peer_count) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        if (!(def->peer_mask & (1u << p->target)))
            continue;
        const uint8_t *wqe = weightd_mesh.hybrid_wqe_stage[p->peer];
        struct mlx5_wqe_data_seg ds;
        memcpy(&ds, wqe + 32u, sizeof ds);
        uint32_t inl = (be32toh(ds.byte_count) & MLX5_INLINE_SEG) != 0u;
        if (saw && def->is_inline != inl)
            return 0u;
        def->is_inline = inl;
        if (inl) {
            if (xl > sizeof def->inline_data[0])
                return 0u;
            memcpy(def->inline_data[p->peer], wqe + 36u, xl);
        } else if (!saw) {
            def->is_peer = ds.lkey == p->staging_lkey_be;
        }
        saw = 1u;
        sq_adv[p->peer] += nbb;
    }
    return saw;
}

static int32_t wm_hybrid_capture_one(
    SparkWeightdMeshHybridCtrl *ctrl, const SparkWeightdMeshLanePlan *plan,
    uint32_t tslot, uint64_t seq, uint32_t *sq_adv)
{
    uint32_t ol = weightd_mesh.hybrid_owner_lane, ob = weightd_mesh.hybrid_owner_band;
    uint64_t meta = SP_RLX(&ctrl->trigger[tslot].meta), slot = SP_RLX(&ctrl->trigger[tslot].slot);
    uint64_t bytes = SP_RLX(&ctrl->trigger[tslot].bytes);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (SP_AL(&ctrl->trigger[tslot].seq) != seq || !wm_hybrid_trigger_valid(plan, meta, slot, bytes))
        return 1;
    SP_FOR(d, weightd_mesh.hybrid_deferred_count) {
        const SparkWeightdMeshHybridDeferred *cur = &weightd_mesh.hybrid_deferred[d];
        if (cur->band == ob && cur->rank == plan->local_rank && cur->seq == seq) {
            SP_AS(&ctrl->trigger[tslot].seq, 0u);
            return 1;
        }
    }
    if (weightd_mesh.hybrid_deferred_count >= SPARK_WEIGHTD_MESH_HYBRID_DEFERRED_CAP)
        return 0;
    uint32_t pm = SparkWeightdMeshHybridMetaPeerMask(meta), ds = SparkWeightdMeshHybridMetaDs(meta);
    WmSlotReq req = {seq, slot, bytes, 0u, ob, plan->local_rank};
    if (!wm_hybrid_header_ok(plan, pm, ds, &req, sq_adv)) {
        uint32_t rec = SPARK_WEIGHTD_MESH_RECORD_OF(ob * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + plan->local_rank, seq);
        WM_TR(rec)->seq = seq;
        WM_TR(rec)->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        WM_CHG;
        return 0;
    }
    SparkWeightdMeshHybridDeferred *def = &weightd_mesh.hybrid_deferred[weightd_mesh.hybrid_deferred_count];
    *def = (SparkWeightdMeshHybridDeferred){.seq = seq, .slot = slot, .bytes = bytes,
        .lane = ol, .band = ob, .rank = plan->local_rank, .peer_mask = pm};
    if (!wm_hyb_def_pay(plan, def, SparkWeightdMeshHybridMetaNumBb(meta), sq_adv))
        return 0;
    weightd_mesh.hybrid_deferred_count++;
    SP_AS(&ctrl->trigger[tslot].seq, 0u);
    return 1;
}

static uint32_t wm_hybrid_capture_deferred(SparkWeightdMeshHybridCtrl *ctrl)
{
    uint32_t idx, ord[2] = {0u, 0u}, sq_adv[SPARK_WEIGHTD_MESH_PEERS] = {0};
    uint64_t seqs[2];
    if (!ctrl || !SP_AL(&weightd_mesh.mesh_ready) || !wm_hybrid_owner_cell(&idx) || wm_cell_failed(idx))
        return 1u;
    const SparkWeightdMeshLanePlan *plan = WM_LP(weightd_mesh.hybrid_owner_lane);
    uint32_t n = wm_hybrid_ordered_triggers(ctrl, weightd_mesh.issued[idx], ord, seqs);
    SP_FOR(c, n)
        if (!wm_hybrid_capture_one(ctrl, plan, ord[c], seqs[ord[c]], sq_adv))
            return 0u;
    return !n || !wm_hybrid_ordered_triggers(ctrl, weightd_mesh.issued[idx], ord, seqs);
}

static void wm_hybrid_quarantine_locked(SparkWeightdMeshHybridCtrl *ctrl)
{
    uint32_t lane = weightd_mesh.hybrid_owner_lane;
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_RESET};
    WM_ZA(ctrl->trigger);
    SP_AS(&ctrl->grant_gen, 0u);
    weightd_mesh.hybrid_quarantined |= lane < SPARK_WEIGHTD_MESH_MAX_LANES ? (1u << lane) : ~0u;
    weightd_mesh.hybrid_deferred_count = 0u;
    wm_shm_slab_release(1u);
    SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS) {
        WM_SQ(p)->sq_shm_off = WM_SQ(p)->dbrec_shm_off = SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE;
        if (weightd_mesh.send_qps[p])
            ibv_modify_qp(weightd_mesh.send_qps[p], &a, IBV_QP_STATE);
        if (weightd_mesh.recv_qps[p])
            ibv_modify_qp(weightd_mesh.recv_qps[p], &a, IBV_QP_STATE);
        if (weightd_mesh.send_qps[p] || weightd_mesh.recv_qps[p]) {
            wm_send_queue_reset(p);
            wm_peer_reset_locked(p, "hybrid-revoke-timeout", weightd_mesh.wired_boot_ns[p]);
            weightd_mesh.peer_qp_flags[p] &=
                ~(SPARK_WEIGHTD_MESH_PEER_QP_SEND_RTS | SPARK_WEIGHTD_MESH_PEER_QP_RECV_RTS);
        }
    }
    SP_FOR(l, SPARK_WEIGHTD_MESH_MAX_LANES) {
        weightd_mesh.hybrid_lane_capable[l] = 0u;
        wm_advertise_lane(l);
    }
    SP_AS(&weightd_mesh.mesh_ready, 0u);
    SP_AS(&weightd_mesh.repair_pending, 1u);
    WM_CHG;
}

static void wm_hybrid_revoke_locked(void)
{
    SparkWeightdMeshHybridCtrl *c = wm_hybrid_ctrl_ptr();
    if (!weightd_mesh.hybrid_active || !c) {
        if (c && !weightd_mesh.hybrid_active)
            __atomic_store_n(&c->cpu_mode, 0u, __ATOMIC_SEQ_CST);
        if (weightd_mesh.hybrid_active) {
            weightd_mesh.hybrid_active = 0u;
            weightd_mesh.stat_hybrid_revokes++;
        }
        return;
    }
    __atomic_store_n(&c->cpu_mode, 0u, __ATOMIC_SEQ_CST);
    wm_full_barrier();
    uint64_t dl = WM_NOW + weightd_mesh_hybrid_revoke_ns;
    while (SP_AL(&c->gpu_busy) && WM_NOW < dl)
        wm_cpu_relax();
    while (!SP_AL(&c->gpu_busy) && WM_NOW < dl && wm_hybrid_pending_trigger(c)) {
        uint64_t now = WM_NOW;
        wm_drain_cq_locked(now);
        if (wm_hybrid_poll_locked(now))
            wm_drain_cq_locked(WM_NOW);
        else
            wm_cpu_relax();
    }
    if (SP_AL(&c->gpu_busy) || wm_hybrid_pending_trigger(c) || !wm_hybrid_capture_deferred(c))
        wm_hybrid_quarantine_locked(c);
    weightd_mesh.hybrid_active = 0u;
    weightd_mesh.stat_hybrid_revokes++;
}

static void wm_hybrid_grant_locked(uint32_t lane, uint32_t band)
{
    SparkWeightdMeshHybridCtrl *c = wm_hybrid_ctrl_ptr();
    const SparkWeightdMeshLanePlan *plan = WM_LP(lane);
    if (!c || !plan->valid)
        return;
    if (weightd_mesh.hybrid_active)
        wm_hybrid_revoke_locked();
    WM_ZA(c->trigger);
    c->recv_iova_base = (uint64_t)(uintptr_t)weightd_mesh.recv_buffer;
    c->staging_iova_base = (uint64_t)(uintptr_t)weightd_mesh.staging_buffer;
    c->owner_lane = lane;
    c->owner_band = band;
    c->owner_rank = plan->local_rank;
    c->degree = plan->degree;
    c->peer_count = plan->peer_count;
    c->all_peers_mask = plan->all_peers_mask;
    c->min_max_inline = plan->min_max_inline;
    c->dbrec_in_shm = 0u;
    c->flags = weightd_mesh.bf_all_unique ? SPARK_WEIGHTD_MESH_HYBRID_FLAG_BF_UNIQUE : 0u;
    SP_FOR(i, plan->peer_count) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        const SparkWeightdMeshSendQueue *q = WM_SQ(p->peer);
        c->peers[i] = (SparkWeightdMeshHybridPeer){
            .sq_shm_off = q->sq_shm_off, .dbrec_shm_off = SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE,
            .sq_depth = q->depth, .sq_mask = q->mask, .qpn_shifted = p->qpn_shifted,
            .rkey_be = p->rkey_be, .recv_lkey_be = p->recv_lkey_be, .staging_lkey_be = p->staging_lkey_be,
            .remote_base = p->remote_base, .staging_peer_off = p->staging_peer_off,
            .max_inline = q->max_inline, .peer = p->peer, .target = p->target,
        };
        c->gpu_pi[i] = q->produced;
        c->gpu_wrs[i] = q->wr_issued;
        c->cpu_sq_limit[i] = q->retired + q->depth;
        c->cpu_wr_limit[i] = q->wr_retired + SPARK_WEIGHTD_MESH_SEND_CAPACITY;
    }
    uint32_t gen = weightd_mesh.hybrid_grant_gen + 1u;
    weightd_mesh.hybrid_grant_gen = gen ? gen : 1u;
    weightd_mesh.hybrid_owner_lane = lane;
    weightd_mesh.hybrid_owner_band = band;
    weightd_mesh.hybrid_active = 1u;
    SP_AS(&c->cpu_issued_seq, weightd_mesh.issued[band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + plan->local_rank]);
    SP_AS(&c->grant_gen, (uint64_t)weightd_mesh.hybrid_grant_gen);
    wm_full_barrier();
    __atomic_store_n(&c->cpu_mode, 1u, __ATOMIC_SEQ_CST);
    wm_full_barrier();
}

static uint32_t wm_select_hybrid_candidate(void)
{
    uint32_t ac = 0u, al = UINT32_MAX, cc = 0u, cl = UINT32_MAX;
    SP_FOR(l, SPARK_WEIGHTD_MESH_MAX_LANES) {
        uint8_t cap = (uint8_t)wm_hybrid_lane_capable(l);
        if (weightd_mesh.hybrid_lane_capable[l] != cap) {
            weightd_mesh.hybrid_lane_capable[l] = cap;
            wm_advertise_lane(l);
        }
        if (weightd_mesh.lane_activity[l]) {
            ac++;
            al = l;
        }
        if ((weightd_mesh.configured_lane_mask & (1u << l)) && weightd_mesh.lane_topology[l].rank_count >= 2u) {
            cc++;
            cl = l;
        }
    }
    if (ac == 1u)
        return al;
    return (!ac && cc == 1u) ? cl : UINT32_MAX;
}

static void wm_hybrid_refresh_locked(uint32_t pband)
{
    uint32_t cand = wm_select_hybrid_candidate();
    if (!SP_AL(&weightd_mesh.mesh_ready) || !weightd_mesh.hybrid_shm.base || !wm_hybrid_lane_capable(cand)) {
        wm_hybrid_revoke_locked();
        return;
    }
    if (weightd_mesh.hybrid_deferred_count)
        return;
    uint32_t band = (pband < SPARK_WEIGHTD_MESH_BANDS && pband / 2u == cand) ? pband : 2u * cand;
    if (weightd_mesh.hybrid_active && weightd_mesh.hybrid_owner_lane == cand && weightd_mesh.hybrid_owner_band == band)
        wm_hybrid_update_credits();
    else
        wm_hybrid_grant_locked(cand, band);
}
#endif
