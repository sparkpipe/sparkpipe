#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_POST_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_POST_H
#include "sparkpipe/spark_dry.h"
#include "weightd_mesh_hybrid.h"

typedef struct {
    uint64_t slot, slot_base, bytes;
    uint32_t record, band, local;
} WmRouteCtx;

static void wm_sub_pending(uint32_t peer, uint32_t n)
{
    weightd_mesh.send_pending[peer] -= n;
    WM_SQ(peer)->wr_retired += n;
    weightd_mesh.send_pending_total -= n <= weightd_mesh.send_pending_total ? n : weightd_mesh.send_pending_total;
}

static void wm_ship_advance(uint32_t rec, uint64_t now_ns)
{
    uint32_t idx = rec / 2u, b = idx / SPARK_WEIGHTD_MESH_RANKS_PER_BAND, r = idx % SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    const SparkWeightdMeshTransfer *tr = WM_TR(rec), *ot = WM_TR(rec ^ 1u);
    uint64_t sh = tr->seq;
    SparkLatencyAdd(&weightd_mesh.timing.ship, weightd_mesh.post_ns[rec], now_ns);
    if (ot->seq < tr->seq && ot->seq > weightd_mesh.doorbell_posted[idx] && (ot->pending || ot->failed))
        return;
    if (ot->seq > sh && ot->seq <= weightd_mesh.issued[idx] && !ot->pending && !ot->failed)
        sh = ot->seq;
    if (sh > weightd_mesh.doorbell_posted[idx]) {
        weightd_mesh.doorbell_posted[idx] = sh;
        weightd_mesh.doorbell_stuck[idx] = 0u;
        SP_AS((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer + SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(b, r)), sh);
        weightd_mesh.ship_log_count++;
    }
}

static void wm_retire_rpc_completion(uint64_t wid)
{
    uint64_t p = wid & 0xffu;
    uint32_t ret = (wid & SPARK_WEIGHTD_MESH_RPC_CHAINED) ? 2u : 1u;
    uint32_t ep = (uint32_t)((wid & ~SPARK_WEIGHTD_MESH_RPC_CHAINED) >> SPARK_WEIGHTD_MESH_RPC_EPOCH_SHIFT);
    if (p >= SPARK_WEIGHTD_MESH_PEERS || ep != weightd_mesh.wire_epoch[p] || !weightd_mesh.rpc_pending[p])
        return;
    uint32_t dr = ret <= weightd_mesh.rpc_pending[p] ? ret : weightd_mesh.rpc_pending[p];
    weightd_mesh.rpc_pending[p] -= dr;
    wm_sub_pending((uint32_t)p, dr <= weightd_mesh.send_pending[p] ? dr : weightd_mesh.send_pending[p]);
}

static void wm_complete_transfer(uint64_t wid, int32_t ok, uint64_t now_ns)
{
    if (!(wid & SPARK_WEIGHTD_MESH_TRANSFER_ID)) {
        wm_retire_rpc_completion(wid);
        return;
    }
    uint32_t rec = (uint32_t)((wid >> 6u) & 1023u), bit = (uint32_t)(wid & 63u), ps = bit / 4u;
    if (rec >= SPARK_WEIGHTD_MESH_RECORDS)
        return;
    SparkWeightdMeshTransfer *tr = WM_TR(rec);
    if (tr->generation != ((wid & ~SPARK_WEIGHTD_MESH_TRANSFER_ID) >> 16u))
        return;
    if (!(tr->pending & (1ULL << bit))) {
        if (!ok && (bit & 3u) == 2u && (tr->chained & (1u << ps)) && !tr->failed) {
            tr->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
            WM_CHG;
        }
        return;
    }
    tr->pending &= ~(1ULL << bit);
    uint32_t drop = 1u;
    if ((bit & 3u) == 3u && (tr->chained & (1u << ps))) {
        drop += tr->chained_writes[ps];
        tr->chained &= ~(1u << ps);
    }
    wm_sub_pending(ps, drop);
    if (!ok && !tr->failed) {
        tr->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        WM_CHG;
    }
    if (!tr->pending && !tr->failed)
        wm_ship_advance(rec, now_ns);
}

static uint32_t wm_peer_cap_ready(uint32_t peer, uint32_t nwr, uint32_t nbb)
{
    if (peer >= SPARK_WEIGHTD_MESH_PEERS || !weightd_mesh.wired_boot_ns[peer] || !nbb)
        return 0u;
    const SparkWeightdMeshSendQueue *q = WM_SQ(peer);
    if (!q->buffer || nbb > q->depth)
        return 0u;
    if (weightd_mesh.send_pending[peer] > SPARK_WEIGHTD_MESH_SEND_CAPACITY - nwr) {
        wm_drain_cq_locked(WM_NOW);
        if (weightd_mesh.send_pending[peer] > SPARK_WEIGHTD_MESH_SEND_CAPACITY - nwr)
            return 0u;
    }
    return !(wm_sq_free(q) < nbb && wm_sq_ensure_room(peer, nbb)) && wm_sq_free(q) >= nbb;
}

static void wm_account_posted_wrs(SparkWeightdMeshTransfer *tr, uint32_t peer, uint32_t cw)
{
    if (cw) {
        tr->chained |= 1u << peer;
        tr->chained_writes[peer] = (uint8_t)cw;
    }
    tr->pending |= 1ULL << (peer * 4u + 3u);
    weightd_mesh.send_pending[peer] += cw + 1u;
    WM_SQ(peer)->wr_issued += cw + 1u;
    weightd_mesh.send_pending_total += cw + 1u;
}

static uint32_t wm_post_peer_two(
    const WmPeerSpan *sp, SparkWeightdMeshRoute rt, const uint64_t *tag, uint64_t la, uint32_t lk)
{
    SparkWeightdMeshTransfer *tr = WM_TR(sp->record);
    SparkWeightdMeshSendQueue *q = WM_SQ(sp->peer);
    uint64_t base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (tr->generation << 16u) |
        ((uint64_t)sp->record << 6u) | (uint64_t)(sp->peer * 4u);
    uint32_t nb = (sp->length ? wm_sq_wqe_bbs(q, (uint32_t)sp->length, 0u) : 0u) + wm_sq_wqe_bbs(q, 0u, 1u);
    if (!q->buffer || (wm_sq_free(q) < nb && wm_sq_ensure_room(sp->peer, nb))) {
        tr->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        return 0u;
    }
    uint32_t sp_prod = q->produced;
    uint64_t sp_ring = q->ring_word;
    SparkStatus st = SPARK_STATUS_OK;
    if (sp->length) {
        WmSqOp op = {base | 2u, la, sp->slot_base + sp->offset, sp->peer, 0u, lk, (uint32_t)sp->length};
        st = wm_sq_write(&op, 0);
    }
    if (!st) {
        WmSqOp top = {base | 3u, 0u, sp->slot_base + SPARK_WEIGHTD_MESH_TAIL_OFFSET(rt.fields.half), sp->peer, 1u,
            0u, 0u};
        st = wm_sq_write(&top, tag);
    }
    if (st) {
        q->produced = sp_prod;
        q->ring_word = sp_ring;
        tr->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        return 0u;
    }
    wm_account_posted_wrs(tr, sp->peer, sp->length != 0u);
    return 1u;
}

static uint32_t wm_post_peer_span(const WmPeerSpan *sp, SparkWeightdMeshRoute rt, const uint64_t *tag)
{
    SparkWeightdMeshTransfer *tr = WM_TR(sp->record);
    uint64_t slot = sp->slot_base / SPARK_WEIGHTD_MESH_SLOT_BYTES;
    uint64_t base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (tr->generation << 16u) |
        ((uint64_t)sp->record << 6u) | (uint64_t)(sp->peer * 4u);
    uint32_t is_p = rt.fields.mode == SPARK_WEIGHTD_MESH_ROUTE_PEER;
    uint32_t lk = is_p ? wm_peer_mr(sp->peer, weightd_mesh.staging_mr, weightd_mesh.pair_staging_mr)->lkey
        : wm_peer_mr(sp->peer, weightd_mesh.recv_mr, weightd_mesh.pair_recv_mr)->lkey;
    uint32_t cmp = rt.fields.compact_tail && sp->length;
    uint64_t hoff = 0u;
    if (cmp ? (sp->length + 8u <= SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES)
            : (rt.fields.half != SPARK_WEIGHTD_MESH_ROUTE_HALF_WHOLE))
        hoff = SPARK_WEIGHTD_MESH_STAGING_HALF_OFFSET(slot);
    uint64_t la = is_p ? (uint64_t)(uintptr_t)weightd_mesh.staging_buffer +
        SPARK_WEIGHTD_MESH_STAGING_OFFSET(sp->band, sp->target) + hoff
        : (uint64_t)(uintptr_t)weightd_mesh.recv_buffer + sp->slot_base + sp->offset;
    if (cmp) {
        WmSqOp op = {base | 3u, la, sp->slot_base + sp->offset, sp->peer, 1u, lk, (uint32_t)(sp->length + 8u)};
        if (wm_sq_write(&op, 0)) {
            tr->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
            return 0u;
        }
        wm_account_posted_wrs(tr, sp->peer, 0u);
        return 1u;
    }
    return wm_post_peer_two(sp, rt, tag, la, lk);
}

static uint32_t wm_pair_first_bbs(
    const SparkWeightdMeshSendQueue *q, uint32_t tgt, uint32_t loc, uint32_t ranks, uint64_t bytes)
{
    uint64_t grp = SparkWeightdMeshPairFirstGroupBytes(bytes), pr = SparkWeightdMeshPairFirstPairBytes(bytes);
    uint32_t bbs = wm_sq_wqe_bbs(q, 0u, 1u);
    if (!((tgt ^ loc) & 1u) && grp)
        return bbs + wm_sq_wqe_bbs(q, (uint32_t)grp, 0u);
    if (tgt == (loc ^ 1u) && pr)
        for (uint32_t s = tgt & 1u; s < ranks; s += 2u)
            bbs += wm_sq_wqe_bbs(q, (uint32_t)pr, 0u);
    return bbs;
}

static SparkStatus wm_write_pair_segs(
    const WmRouteCtx *ctx, uint32_t peer, uint32_t tgt, SparkWeightdMeshRoute rt, uint32_t *w_out)
{
    uint32_t ranks = weightd_mesh.lane_topology[ctx->band / 2u].rank_count;
    uint64_t base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (WM_TR(ctx->record)->generation << 16u) |
        ((uint64_t)ctx->record << 6u) | (uint64_t)(peer * 4u) | 2u;
    uint64_t grp = SparkWeightdMeshPairFirstGroupBytes(ctx->bytes), pr = SparkWeightdMeshPairFirstPairBytes(ctx->bytes);
    uint64_t sb = (uint64_t)(uintptr_t)weightd_mesh.staging_buffer + SPARK_WEIGHTD_MESH_STAGING_HALF_OFFSET(ctx->slot);
    uint32_t lk = wm_peer_mr(peer, weightd_mesh.staging_mr, weightd_mesh.pair_staging_mr)->lkey;
    *w_out = 0u;
    if (!((tgt ^ ctx->local) & 1u) && grp) {
        WmSqOp op = {base, sb + SPARK_WEIGHTD_MESH_STAGING_OFFSET(ctx->band, tgt),
            ctx->slot_base + SPARK_WEIGHTD_MESH_HALF_OFFSET(rt.fields.half), peer, 0u, lk, (uint32_t)grp};
        if (wm_sq_write(&op, 0))
            return SPARK_STATUS_IO_ERROR;
        *w_out = 1u;
        return SPARK_STATUS_OK;
    }
    if (tgt != (ctx->local ^ 1u) || !pr)
        return SPARK_STATUS_OK;
    for (uint32_t s = tgt & 1u; s < ranks; s += 2u) {
        WmSqOp op = {base, sb + SPARK_WEIGHTD_MESH_STAGING_OFFSET(ctx->band, s),
            SparkWeightdMeshPairFirstArea(ctx->band, s ^ 1u, ctx->slot, rt.fields.half), peer, 0u, lk, (uint32_t)pr};
        if (wm_sq_write(&op, 0))
            return SPARK_STATUS_IO_ERROR;
        (*w_out)++;
    }
    return SPARK_STATUS_OK;
}

static uint32_t wm_post_pair_first(
    const WmRouteCtx *ctx, uint32_t peer, uint32_t tgt, SparkWeightdMeshRoute rt, const uint64_t *tag)
{
    SparkWeightdMeshTransfer *tr = WM_TR(ctx->record);
    SparkWeightdMeshSendQueue *q = WM_SQ(peer);
    uint32_t nb = wm_pair_first_bbs(q, tgt, ctx->local, weightd_mesh.lane_topology[ctx->band / 2u].rank_count,
        ctx->bytes);
    if (!q->buffer || (wm_sq_free(q) < nb && wm_sq_ensure_room(peer, nb))) {
        tr->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        return 0u;
    }
    uint32_t sp = q->produced, wr = 0u;
    uint64_t sr = q->ring_word;
    SparkStatus st = wm_write_pair_segs(ctx, peer, tgt, rt, &wr);
    if (!st) {
        uint64_t base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (tr->generation << 16u) |
            ((uint64_t)ctx->record << 6u) | (uint64_t)(peer * 4u) | 3u;
        WmSqOp top = {base, 0u, ctx->slot_base + SPARK_WEIGHTD_MESH_TAIL_OFFSET(rt.fields.half), peer, 1u, 0u, 0u};
        st = wm_sq_write(&top, tag);
    }
    if (st) {
        q->produced = sp;
        q->ring_word = sr;
        tr->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        return 0u;
    }
    wm_account_posted_wrs(tr, peer, wr);
    return 1u;
}

static void wm_post_route(const WmRouteCtx *ctx, SparkWeightdMeshRoute rt, uint32_t pmask, const uint8_t *logi)
{
    const SparkWeightdMeshTopology *top = &weightd_mesh.lane_topology[ctx->band / 2u];
    uint64_t tag = rt.fields.compact_tail ? 0u : SP_AL((const uint64_t *)((const uint8_t *)weightd_mesh.recv_buffer +
        ctx->slot_base + SPARK_WEIGHTD_MESH_TAIL_OFFSET(rt.fields.half)));
    uint8_t ord[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t cnt = 0u;
    for (uint32_t step = 1u; step < top->rank_count; step++) {
        uint32_t pr = top->physical_ranks[SparkWeightdMeshSchedulePeer(ctx->local, top->rank_count, step)];
        if (!(pmask & (1u << pr)) || pr == weightd_mesh.local_rank)
            continue;
        uint32_t peer = pr - (pr > weightd_mesh.local_rank), ok;
        if (rt.fields.pair_first) {
            ok = wm_post_pair_first(ctx, peer, logi[pr], rt, &tag);
        } else {
            uint64_t len = 0u, off = SparkWeightdMeshRouteSpan(rt, logi[pr], ctx->local, ctx->bytes, &len);
            WmPeerSpan sp = {ctx->slot_base, off, len, ctx->record, ctx->band, peer, logi[pr]};
            ok = wm_post_peer_span(&sp, rt, &tag);
        }
        if (ok)
            ord[cnt++] = (uint8_t)peer;
    }
    wm_sq_ring_order(ord, cnt);
    if (!SparkWeightdMeshPollingThread)
        wm_wake();
}

static SparkStatus wm_slot_postable(const WmSlotReq *req, SparkWeightdMeshRoute rt)
{
    uint32_t pm = (uint32_t)rt.fields.peer_mask;
    if (req->band >= SPARK_WEIGHTD_MESH_BANDS || req->rank >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (!req->seq || req->slot >= SPARK_WEIGHTD_MESH_SLOTS_PER_BAND || !pm)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (req->slot / SPARK_WEIGHTD_MESH_SLOTS_PER_RANK != req->rank || !SparkWeightdMeshRouteFits(rt, req->bytes))
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (rt.fields.mode == SPARK_WEIGHTD_MESH_ROUTE_PEER && !weightd_mesh.staging_mr)
        return SPARK_STATUS_UNSUPPORTED;
    const SparkWeightdMeshTopology *top = &weightd_mesh.lane_topology[req->band / 2u];
    if (!top->rank_count || req->rank != top->local_rank)
        return SPARK_STATUS_INVALID_ARGUMENT;
    return (pm & (~((1u << top->rank_count) - 1u) | (1u << req->rank)))
        ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_OK;
}

static uint32_t wm_doorbell_shippable(uint32_t idx)
{
    uint32_t hcell;
    if (wm_cell_failed(idx))
        return 0u;
    SP_FOR(d, weightd_mesh.hybrid_deferred_count) {
        const SparkWeightdMeshHybridDeferred *def = &weightd_mesh.hybrid_deferred[d];
        if (def->band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + def->rank == idx && def->seq > weightd_mesh.issued[idx])
            return 1u;
    }
    if (wm_hybrid_trig_pending() && wm_hybrid_owner_cell(&hcell) && idx == hcell)
        return 1u;
    SP_FOR(alt, 2u) {
        volatile uint64_t *e = wm_doorbell_at(idx, alt);
        uint64_t seq = SP_AL(&e[0]), b1 = SP_RLX(&e[1]), s2 = SP_RLX(&e[2]), r3 = SP_RLX(&e[3]);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (SP_RLX(&e[0]) != seq)
            continue;
        WmSlotReq req = {seq, s2, b1, 0u, idx / SPARK_WEIGHTD_MESH_RANKS_PER_BAND,
            idx % SPARK_WEIGHTD_MESH_RANKS_PER_BAND};
        if (seq > weightd_mesh.issued[idx] && b1 && !wm_slot_postable(&req, (SparkWeightdMeshRoute){r3}))
            return 1u;
    }
    return 0u;
}

typedef struct {
    uint64_t slot_base, stg_base, wr_base;
    uint32_t xfer_len, num_bb, is_peer, is_inline;
    uint8_t ds;
} WmFastPost;

static void wm_write_fast_wqe(const SparkWeightdMeshPlanPeer *p, const WmFastPost *fp, const uint8_t *isrc)
{
    SparkWeightdMeshSendQueue *q = WM_SQ(p->peer);
    uint32_t si = q->produced & q->mask, w0 = htobe32(((uint32_t)(uint16_t)q->produced << 8u) | MLX5_OPCODE_RDMA_WRITE);
    uint32_t w1 = htobe32(p->qpn_shifted | fp->ds);
    uint64_t la = fp->is_peer ? fp->stg_base + p->staging_peer_off
        : (uint64_t)(uintptr_t)weightd_mesh.recv_buffer + fp->slot_base;
    struct mlx5_wqe_ctrl_seg *ctrl = (struct mlx5_wqe_ctrl_seg *)(q->buffer + (uint64_t)si * 64u);
    struct mlx5_wqe_raddr_seg *rem = (struct mlx5_wqe_raddr_seg *)(ctrl + 1);
    *ctrl = (struct mlx5_wqe_ctrl_seg){.opmod_idx_opcode = w0, .qpn_ds = w1, .fm_ce_se = MLX5_WQE_CTRL_CQ_UPDATE};
    *rem = (struct mlx5_wqe_raddr_seg){.raddr = htobe64(p->remote_base + fp->slot_base), .rkey = p->rkey_be};
    if (fp->is_inline) {
        ((struct mlx5_wqe_inl_data_seg *)(rem + 1))->byte_count = htobe32(fp->xfer_len | MLX5_INLINE_SEG);
        wm_sq_copy_inline(q, si, isrc ? isrc : (const uint8_t *)(uintptr_t)la, fp->xfer_len);
    } else {
        *(struct mlx5_wqe_data_seg *)(rem + 1) = (struct mlx5_wqe_data_seg){
            .byte_count = htobe32(fp->xfer_len),
            .lkey = fp->is_peer ? p->staging_lkey_be : p->recv_lkey_be,
            .addr = htobe64(la)};
    }
    q->wr_id[si] = fp->wr_base | ((uint64_t)p->peer << 2u);
    q->wqe_bbs[si] = (uint8_t)fp->num_bb;
    q->ring_word = (uint64_t)w0 | ((uint64_t)w1 << 32u);
    q->produced += fp->num_bb;
    q->wr_issued++;
}

static void wm_init_fast_post(
    WmFastPost *fp, const WmSlotReq *req, SparkWeightdMeshRoute rt, uint32_t min_inl, uint32_t hovr)
{
    uint32_t xl = (uint32_t)(req->bytes + 8u), inl = hovr || xl <= min_inl;
    uint8_t ds = inl ? (uint8_t)((36u + xl + 15u) >> 4u) : 3u;
    uint64_t hoff = xl <= SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES
        ? SPARK_WEIGHTD_MESH_STAGING_HALF_OFFSET(req->slot) : 0u;
    *fp = (WmFastPost){
        ((uint64_t)req->band * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND + req->slot) * SPARK_WEIGHTD_MESH_SLOT_BYTES,
        (uint64_t)(uintptr_t)weightd_mesh.staging_buffer +
            (uint64_t)req->band * SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES + hoff,
        0u, xl, (uint32_t)((ds + 3u) >> 2u), rt.fields.mode == SPARK_WEIGHTD_MESH_ROUTE_PEER, inl, ds};
}

static SparkStatus wm_post_compact_fast(
    const WmSlotReq *req, SparkWeightdMeshRoute rt,
    const uint8_t (*inl_ovr)[SPARK_WEIGHTD_MESH_INLINE_MAX_BYTES + 8u])
{
    const SparkWeightdMeshLanePlan *plan = WM_LP(req->band / 2u);
    uint32_t idx = req->band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + req->rank, hovr = inl_ovr != 0;
    uint32_t rec = SPARK_WEIGHTD_MESH_RECORD_OF(idx, req->seq), pmask = (uint32_t)rt.fields.peer_mask;
    WmFastPost fp;
    wm_init_fast_post(&fp, req, rt, plan->min_max_inline, hovr);
    SP_FOR(i, plan->peer_count)
        if ((pmask & (1u << plan->peers[i].target)) && !wm_peer_cap_ready(plan->peers[i].peer, 1u, fp.num_bb))
            return SPARK_STATUS_BUSY;
    SparkWeightdMeshTransfer *tr = WM_TR(rec);
    *tr = (SparkWeightdMeshTransfer){.seq = req->seq, .generation = ++SparkWeightdMeshNextTransferGeneration};
    weightd_mesh.issued[idx] = req->seq;
    wm_hybrid_issued_publish(idx, req->seq);
    fp.wr_base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (tr->generation << 16u) | ((uint64_t)rec << 6u) | 3u;
    uint8_t ord[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t cnt = 0u;
    SP_FOR(i, plan->peer_count) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        if (!(pmask & (1u << p->target)))
            continue;
        if (!hovr && fp.is_peer && i + 1u < plan->peer_count)
            __builtin_prefetch((const uint8_t *)(uintptr_t)(fp.stg_base + plan->peers[i + 1u].staging_peer_off), 0, 0);
        wm_write_fast_wqe(p, &fp, hovr ? inl_ovr[p->peer] : 0);
        tr->pending |= 1ULL << (p->peer * 4u + 3u);
        weightd_mesh.send_pending[p->peer]++;
        ord[cnt++] = p->peer;
    }
    weightd_mesh.send_pending_total += cnt;
    wm_sq_ring_order(ord, cnt);
    if (hovr)
        weightd_mesh.stat_hybrid_rings++;
    else if (!SparkWeightdMeshPollingThread)
        wm_wake();
    wm_record_post_timing(rec, req->seq, req->now_ns, hovr);
    return SPARK_STATUS_OK;
}

static void wm_pop_hybrid_deferred(void)
{
    weightd_mesh.hybrid_deferred_count--;
    if (weightd_mesh.hybrid_deferred_count)
        memmove(&weightd_mesh.hybrid_deferred[0], &weightd_mesh.hybrid_deferred[1],
            (size_t)weightd_mesh.hybrid_deferred_count * sizeof weightd_mesh.hybrid_deferred[0]);
}

static int32_t wm_drain_one_deferred(uint64_t now_ns, uint32_t *lband)
{
    const SparkWeightdMeshHybridDeferred *def = &weightd_mesh.hybrid_deferred[0];
    uint32_t idx = def->band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + def->rank;
    SparkWeightdMeshTransfer *tr = WM_TR(SPARK_WEIGHTD_MESH_RECORD_OF(idx, def->seq));
    uint64_t is = weightd_mesh.issued[idx];
    *lband = def->band;
    if (def->seq <= is || wm_cell_failed(idx) || !WM_LP(def->lane)->valid) {
        wm_pop_hybrid_deferred();
        return -1;
    }
    if (wm_cpu_doorbell_precedes(idx, is, def->seq))
        return 0;
    if (tr->pending) {
        wm_drain_cq_locked(now_ns);
        if (tr->pending)
            return 0;
    }
    if (SparkWeightdMeshNextTransferGeneration == (SPARK_WEIGHTD_MESH_TRANSFER_ID >> 16u) - 1u)
        return 0;
    SparkWeightdMeshRoute rt = {.fields = {.peer_mask = def->peer_mask, .compact_tail = 1u,
        .mode = def->is_peer ? SPARK_WEIGHTD_MESH_ROUTE_PEER : SPARK_WEIGHTD_MESH_ROUTE_FULL}};
    WmSlotReq req = {def->seq, def->slot, def->bytes, now_ns, def->band, def->rank};
    if (wm_post_compact_fast(&req, rt, def->is_inline ? def->inline_data : 0))
        return 0;
    wm_pop_hybrid_deferred();
    return 1;
}

static uint32_t wm_hybrid_drain_deferred(uint64_t now_ns)
{
    uint32_t posted = 0u, lb = UINT32_MAX;
    while (weightd_mesh.hybrid_deferred_count && SP_AL(&weightd_mesh.mesh_ready)) {
        int32_t rc = wm_drain_one_deferred(now_ns, &lb);
        if (!rc)
            break;
        posted += rc > 0;
    }
    if (!weightd_mesh.hybrid_deferred_count && posted && lb < SPARK_WEIGHTD_MESH_BANDS)
        wm_hybrid_refresh_locked(lb);
    return posted;
}

static void wm_route_peer_need(
    const WmRouteCtx *ctx, SparkWeightdMeshRoute rt, uint32_t peer, uint32_t tgt, uint32_t *wr_out)
{
    const SparkWeightdMeshSendQueue *q = WM_SQ(peer);
    if (rt.fields.pair_first) {
        uint32_t ranks = weightd_mesh.lane_topology[ctx->band / 2u].rank_count, ex = 0u;
        if (!((tgt ^ ctx->local) & 1u) && SparkWeightdMeshPairFirstGroupBytes(ctx->bytes))
            ex = 1u;
        else if (tgt == (ctx->local ^ 1u) && SparkWeightdMeshPairFirstPairBytes(ctx->bytes))
            ex = (ranks - (tgt & 1u) + 1u) / 2u;
        wr_out[0] = 1u + ex;
        wr_out[1] = wm_pair_first_bbs(q, tgt, ctx->local, ranks, ctx->bytes);
        return;
    }
    uint64_t len = 0u;
    (void)SparkWeightdMeshRouteSpan(rt, tgt, ctx->local, ctx->bytes, &len);
    if (rt.fields.compact_tail && len) {
        wr_out[0] = 1u;
        wr_out[1] = wm_sq_wqe_bbs(q, (uint32_t)(len + 8u), 0u);
        return;
    }
    wr_out[0] = (len != 0u) + 1u;
    wr_out[1] = (len ? wm_sq_wqe_bbs(q, (uint32_t)len, 0u) : 0u) + wm_sq_wqe_bbs(q, 0u, 1u);
}

static uint32_t wm_route_peers_have_room(
    const WmRouteCtx *ctx, SparkWeightdMeshRoute rt, uint32_t pmask, const uint8_t *logi)
{
    uint32_t wb[SPARK_WEIGHTD_MESH_PEERS][2], m = pmask & ~(1u << weightd_mesh.local_rank);
    for (uint32_t x = m; x; x &= x - 1u) {
        uint32_t pr = (uint32_t)__builtin_ctz(x), p = pr - (pr > weightd_mesh.local_rank);
        if (p < SPARK_WEIGHTD_MESH_PEERS) {
            wm_route_peer_need(ctx, rt, p, logi[pr], wb[p]);
            if (!wm_peer_cap_ready(p, wb[p][0], wb[p][1]))
                return 0u;
        }
    }
    for (uint32_t x = m; x; x &= x - 1u) {
        uint32_t pr = (uint32_t)__builtin_ctz(x), p = pr - (pr > weightd_mesh.local_rank);
        if (p < SPARK_WEIGHTD_MESH_PEERS &&
            (weightd_mesh.send_pending[p] > SPARK_WEIGHTD_MESH_SEND_CAPACITY - wb[p][0] || wm_sq_free(WM_SQ(
                p)) < wb[p][1]))
            return 0u;
    }
    return 1u;
}

static SparkStatus wm_post_slot_slow(const WmSlotReq *req, SparkWeightdMeshRoute rt, uint32_t idx, uint32_t rec)
{
    const SparkWeightdMeshTopology *top = &weightd_mesh.lane_topology[req->band / 2u];
    uint8_t logi[SPARK_WEIGHTD_MESH_RANKS_PER_BAND];
    uint32_t pmask = 0u, lmask = (uint32_t)rt.fields.peer_mask;
    SP_FOR(p, top->rank_count) {
        logi[top->physical_ranks[p]] = (uint8_t)p;
        if (lmask & (1u << p))
            pmask |= 1u << top->physical_ranks[p];
    }
    WmRouteCtx ctx = {req->slot,
        ((uint64_t)req->band * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND + req->slot) * SPARK_WEIGHTD_MESH_SLOT_BYTES,
        req->bytes, rec, req->band, req->rank};
    if (!wm_route_peers_have_room(&ctx, rt, pmask, logi))
        return SPARK_STATUS_BUSY;
    SparkWeightdMeshTransfer *tr = WM_TR(rec);
    *tr = (SparkWeightdMeshTransfer){.seq = req->seq, .generation = ++SparkWeightdMeshNextTransferGeneration};
    weightd_mesh.issued[idx] = req->seq;
    wm_hybrid_issued_publish(idx, req->seq);
    wm_post_route(&ctx, rt, pmask, logi);
    wm_record_post_timing(rec, req->seq, req->now_ns, 0u);
    return tr->failed ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
}

static SparkStatus wm_post_go(const WmSlotReq *req, SparkWeightdMeshRoute rt, uint32_t idx, uint32_t rec)
{
    uint32_t had = weightd_mesh.hybrid_active;
    if (had) {
        wm_hybrid_revoke_locked();
        if (!SP_AL(&weightd_mesh.mesh_ready))
            return SPARK_STATUS_BUSY;
        if (req->seq <= weightd_mesh.issued[idx] || WM_TR(rec)->pending) {
            wm_hybrid_refresh_locked(req->band);
            return WM_TR(rec)->pending ? SPARK_STATUS_BUSY : SPARK_STATUS_OK;
        }
    }
    SparkStatus st = (rt.fields.compact_tail && WM_LP(req->band / 2u)->valid)
        ? wm_post_compact_fast(req, rt, 0) : wm_post_slot_slow(req, rt, idx, rec);
    if (had)
        wm_hybrid_refresh_locked(req->band);
    if (st == SPARK_STATUS_IO_ERROR)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return st;
}

static SparkStatus wm_post_slot(const WmSlotReq *req, SparkWeightdMeshRoute rt)
{
    uint32_t idx = req->band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + req->rank;
    uint32_t rec = SPARK_WEIGHTD_MESH_RECORD_OF(idx, req->seq);
    SparkStatus st = wm_slot_postable(req, rt);
    if (st)
        return st;
    if (!SP_AL(&weightd_mesh.mesh_ready))
        return SPARK_STATUS_BUSY;
    if (wm_cell_failed(idx))
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (req->seq <= weightd_mesh.issued[idx])
        return SPARK_STATUS_OK;
    if (WM_TR(rec)->pending)
        return SPARK_STATUS_BUSY;
    if (SparkWeightdMeshNextTransferGeneration == (SPARK_WEIGHTD_MESH_TRANSFER_ID >> 16u) - 1u)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    return wm_post_go(req, rt, idx, rec);
}

static uint64_t wm_retire_sq_entry(uint32_t which, uint32_t qpn, uint16_t cnt)
{
    uint32_t p = wm_peer_by_qpn(which, qpn);
    if (p >= SPARK_WEIGHTD_MESH_PEERS)
        return UINT64_MAX;
    SparkWeightdMeshSendQueue *sq = WM_SQ(p);
    uint32_t inf = sq->produced - sq->retired, bbs = sq->wqe_bbs[cnt & sq->mask];
    uint32_t adv = (uint16_t)((uint16_t)(cnt + (bbs ? bbs : 1u)) - (uint16_t)sq->retired);
    sq->completed = cnt;
    if (adv && adv <= inf)
        sq->retired += adv;
    return sq->wr_id[cnt & sq->mask];
}

static uint32_t wm_account_cqe_outcome(uint64_t wid, int32_t st, uint32_t verr, uint64_t now_ns)
{
    int32_t ok = st == IBV_WC_SUCCESS;
    wm_complete_transfer(wid, ok, now_ns);
    uint32_t p = (wid & SPARK_WEIGHTD_MESH_TRANSFER_ID) ? (uint32_t)(wid & 63u) / 4u : (uint32_t)(wid & 0xffu);
    if (p < SPARK_WEIGHTD_MESH_PEERS) {
        if (ok) {
            weightd_mesh.peer_last_ok_ns[p] = now_ns;
            weightd_mesh.peer_cq_err_since_ok[p] = 0u;
        } else {
            weightd_mesh.peer_last_err_ns[p] = now_ns;
            weightd_mesh.peer_cq_err_since_ok[p] += weightd_mesh.peer_cq_err_since_ok[p] != UINT32_MAX;
        }
    }
    if (ok) {
        __atomic_add_fetch(&weightd_mesh.send_ok, 1ULL, __ATOMIC_RELAXED);
        SP_SRX(&weightd_mesh.send_err_window, 0u);
        return 0u;
    }
    __atomic_add_fetch(&weightd_mesh.send_err, 1ULL, __ATOMIC_RELAXED);
    __atomic_add_fetch(&weightd_mesh.send_err_window, 1ULL, __ATOMIC_RELAXED);
    if (st != IBV_WC_WR_FLUSH_ERR)
        SP_ERR("WD-MESH-CQERR wr=%" PRIu64 " opcode=%u status=%u vendor=%u\n",
            wid, (uint32_t)IBV_WC_RDMA_WRITE, (uint32_t)st, verr);
    return 1u;
}

static uint32_t wm_drain_cq_queue(uint32_t which, uint64_t now_ns)
{
    SparkWeightdMeshCompletionQueue *q = &weightd_mesh.completion_queues[which];
    if (!q->buffer)
        return 0u;
    uint32_t rep = 0u, dr = 0u;
    for (;;) {
        struct mlx5_cqe64 *e = (struct mlx5_cqe64 *)(q->buffer +
            (uint64_t)(q->consumed & (q->count - 1u)) * q->size + q->size - 64u);
        uint8_t oo = SP_AL(&e->op_own), op = oo >> 4u;
        if (op == MLX5_CQE_INVALID || (oo & MLX5_CQE_OWNER_MASK) != !!(q->consumed & q->count))
            break;
        int32_t st = IBV_WC_SUCCESS;
        uint32_t verr = 0u;
        if (op != MLX5_CQE_REQ) {
            const struct mlx5_err_cqe *er = (const struct mlx5_err_cqe *)e;
            st = (op == MLX5_CQE_REQ_ERR || op == MLX5_CQE_RESP_ERR) ? wm_cqe_status(er->syndrome) : IBV_WC_GENERAL_ERR;
            verr = er->vendor_err_synd;
        }
        uint64_t wid = wm_retire_sq_entry(which, be32toh(e->sop_drop_qpn) & 0xffffffu, be16toh(e->wqe_counter));
        q->consumed++;
        dr++;
        rep |= wm_account_cqe_outcome(wid, st, verr, now_ns);
    }
    if (dr) {
        SP_AS(&q->record[0], htobe32(q->consumed & 0xffffffu));
        wm_hybrid_update_credits();
    }
    return rep;
}

static uint32_t wm_drain_cq_locked(uint64_t now_ns)
{
    uint32_t rep = wm_drain_cq_queue(0u, now_ns) | (weightd_mesh.pair_cq ? wm_drain_cq_queue(1u, now_ns) : 0u);
    uint64_t win = SP_RLX(&weightd_mesh.send_err_window);
    if (win > 256ULL && !weightd_mesh.degraded_logged) {
        SP_ERR("WD-MESH-DEGRADED window=%" PRIu64 " total=%" PRIu64 " — one 100ms quiesce pass\n",
            win, SP_RLX(&weightd_mesh.send_err));
        weightd_mesh.degraded_logged = 1u;
        weightd_mesh.quiesce_until_ns = WM_NOW + 100000000ULL;
        SP_SRX(&weightd_mesh.send_err_window, 0u);
    }
    return rep;
}

static void wm_drain_cq(void)
{
    WM_WLK;
    uint32_t rep = wm_drain_cq_locked(WM_NOW);
    WM_WUL;
    if (rep)
        SP_AS(&weightd_mesh.repair_pending, 1u);
}

#define WM_PCT(h, p) SparkLatencyPercentileUs(&(h), (p))
#define WM_CNT(h) SparkLatencyCount(&(h))

static void wm_timing_report(void)
{
    SparkWeightdMeshTiming tm;
    WM_WLK;
    tm = weightd_mesh.timing;
    SP_Z0(weightd_mesh.timing);
    WM_WUL;
    if (!WM_CNT(tm.post) && !WM_CNT(tm.credit) && !WM_CNT(tm.gate))
        return;
    char peers[SPARK_WEIGHTD_MESH_RANKS * SPARK_WEIGHTD_MESH_TIMING_PEER_TEXT];
    size_t used = 0u;
    peers[0] = '\0';
    for (uint32_t p = 0u; p < SPARK_WEIGHTD_MESH_RANKS && used < sizeof peers; p++)
        if (WM_CNT(tm.lag[p]))
            used += (size_t)snprintf(peers + used, sizeof peers - used,
                "%s%u:%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64,
                used ? "," : "", p, WM_PCT(tm.lag[p], 50u), WM_PCT(tm.lag[p], 99u),
                tm.last[p], tm.start_last[p], tm.excess_ns[p] / 1000u);
    SP_ERR("WD-MESH-ROUTE routes=%" PRIu64 " route_avg_ns=%" PRIu64
        " route_max_ns=%" PRIu64 " ring_barriers=%" PRIu64 "\n",
        tm.route_count, tm.route_count ? tm.route_ns / tm.route_count : 0u, tm.route_max_ns, tm.ring_barriers);
    SP_ERR("WD-MESH-TIMING posts=%" PRIu64 " post_us=%" PRIu64 "/%" PRIu64
        " ship_us=%" PRIu64 "/%" PRIu64 " credits=%" PRIu64 " credit_us=%" PRIu64 "/%" PRIu64
        " gates=%" PRIu64 " gate_us=%" PRIu64 "/%" PRIu64 " gate_ms=%" PRIu64
        " self=%" PRIu64 " starts=%" PRIu64 " start_us=%" PRIu64 "/%" PRIu64
        " start_ms=%" PRIu64 " start_self=%" PRIu64 " worst_us=%" PRIu64
        " worst_tag=%" PRIu64 ":%" PRIu64 " worst_closer=%u peers=%s\n",
        WM_CNT(tm.post), WM_PCT(tm.post, 50u), WM_PCT(tm.post, 99u), WM_PCT(tm.ship, 50u), WM_PCT(tm.ship, 99u),
        WM_CNT(tm.credit), WM_PCT(tm.credit, 50u), WM_PCT(tm.credit, 99u),
        WM_CNT(tm.gate), WM_PCT(tm.gate, 50u), WM_PCT(tm.gate, 99u),
        tm.gate.total_ns / 1000000u, tm.self, WM_CNT(tm.start), WM_PCT(tm.start, 50u), WM_PCT(tm.start, 99u),
        tm.start.total_ns / 1000000u, tm.start_self, tm.worst_ns / 1000u,
        tm.worst_tag >> 32u, (uint64_t)(uint32_t)tm.worst_tag, tm.worst_closer, peers);
}
#undef WM_PCT
#undef WM_CNT

static void wm_log_mesh_stats(void)
{
    WM_WLK;
    uint64_t s[] = {
        weightd_mesh.stat_trywire, weightd_mesh.stat_record_failures, weightd_mesh.stat_record_invalid,
        weightd_mesh.stat_wire_failures, weightd_mesh.stat_rewires, weightd_mesh.stat_unready,
        SP_RLX(&weightd_mesh.stat_repairs), SP_RLX(&weightd_mesh.send_ok), SP_RLX(&weightd_mesh.send_err),
        weightd_mesh.stat_peer_resets, weightd_mesh.stat_peer_reset_bits, weightd_mesh.stat_lane_resets,
        weightd_mesh.stat_resyncs, weightd_mesh.wire_generation, weightd_mesh.stat_sq_full_waits,
        weightd_mesh.stat_hybrid_rings, weightd_mesh.stat_hybrid_revokes};
    uint32_t rdy = SP_AL(&weightd_mesh.mesh_ready), deg = wm_degraded_mask(), hyb = weightd_mesh.hybrid_active;
    WM_WUL;
    SP_ERR("WD-MESH-STATS trywire=%" PRIu64 " record_failures=%" PRIu64
        " record_invalid=%" PRIu64 " wire_failures=%" PRIu64 " rewires=%" PRIu64
        " unready=%" PRIu64 " repairs=%" PRIu64 " cq_ok=%" PRIu64 " cq_err=%" PRIu64
        " ready=%u peer_resets=%" PRIu64 " peer_reset_bits=%" PRIu64
        " lane_resets=%" PRIu64 " resyncs=%" PRIu64 " wire_generation=%" PRIu64
        " degraded=0x%04x sq_full_waits=%" PRIu64 " hybrid_rings=%" PRIu64
        " hybrid_revokes=%" PRIu64 " hybrid_active=%u\n",
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], rdy,
        s[9], s[10], s[11], s[12], s[13], deg, s[14], s[15], s[16], hyb);
}

static void wm_repair_and_report(void)
{
    uint64_t now = WM_NOW, pr = SP_RLX(&weightd_mesh.repair_ns), ps = SP_RLX(&weightd_mesh.stat_logged_ns);
    if (SP_AL(&weightd_mesh.repair_pending) && now - pr >= SPARK_WEIGHTD_MESH_REPAIR_INTERVAL_NS &&
        __atomic_compare_exchange_n(&weightd_mesh.repair_ns, &pr, now, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        SP_AS(&weightd_mesh.repair_pending, 0u);
        __atomic_add_fetch(&weightd_mesh.stat_repairs, 1ULL, __ATOMIC_RELAXED);
        wm_try_wire();
    }
    if (now - ps >= SPARK_WEIGHTD_MESH_STATS_NS &&
        __atomic_compare_exchange_n(&weightd_mesh.stat_logged_ns, &ps, now, false, __ATOMIC_RELAXED,
            __ATOMIC_RELAXED)) {
        wm_log_mesh_stats();
        wm_timing_report();
    }
}
#endif
