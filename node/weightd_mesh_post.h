#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_POST_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_POST_H

#include "weightd_mesh_hybrid.h"

typedef struct WmRouteCtx {
    uint64_t slot, slot_base, bytes;
    uint32_t record, band, local;
} WmRouteCtx;

static void wm_ship_advance(uint32_t record, uint64_t now_ns)
{
    uint32_t index = record / 2u;
    uint32_t band = index / SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t rank = index % SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    const SparkWeightdMeshTransfer *transfer = &weightd_mesh.transfers[record];
    const SparkWeightdMeshTransfer *other = &weightd_mesh.transfers[record ^ 1u];
    uint64_t shipped = transfer->seq;
    SparkLatencyAdd(&weightd_mesh.timing.ship, weightd_mesh.post_ns[record], now_ns);
    if (other->seq < transfer->seq && other->seq > weightd_mesh.doorbell_posted[index] &&
        (other->pending != 0u || other->failed != 0u))
        return;
    if (other->seq > shipped && other->seq <= weightd_mesh.issued[index] &&
        other->pending == 0u && other->failed == 0u)
        shipped = other->seq;
    if (shipped <= weightd_mesh.doorbell_posted[index])
        return;
    weightd_mesh.doorbell_posted[index] = shipped;
    weightd_mesh.doorbell_stuck[index] = 0u;
    __atomic_store_n((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, rank)), shipped, __ATOMIC_RELEASE);
    weightd_mesh.ship_log_count++;
}

static void wm_retire_rpc_completion(uint64_t work_id)
{
    uint64_t peer = work_id & 0xffu;
    uint32_t retire = (work_id & SPARK_WEIGHTD_MESH_RPC_CHAINED) != 0u ? 2u : 1u;
    uint32_t epoch = (uint32_t)((work_id & ~SPARK_WEIGHTD_MESH_RPC_CHAINED) >>
        SPARK_WEIGHTD_MESH_RPC_EPOCH_SHIFT);
    uint32_t drop;
    uint32_t drop_send;
    if (peer >= SPARK_WEIGHTD_MESH_PEERS || epoch != weightd_mesh.wire_epoch[peer] ||
        weightd_mesh.rpc_pending[peer] == 0u)
        return;
    drop = retire <= weightd_mesh.rpc_pending[peer] ? retire : weightd_mesh.rpc_pending[peer];
    drop_send = drop <= weightd_mesh.send_pending[peer] ? drop : weightd_mesh.send_pending[peer];
    weightd_mesh.rpc_pending[peer] -= drop;
    weightd_mesh.send_pending[peer] -= drop_send;
    weightd_mesh.send_queues[peer].wr_retired += drop_send;
    weightd_mesh.send_pending_total -=
        drop_send <= weightd_mesh.send_pending_total ? drop_send : weightd_mesh.send_pending_total;
}

static void wm_complete_transfer(uint64_t work_id, int32_t success, uint64_t now_ns)
{
    uint32_t record;
    uint32_t bit;
    uint32_t peer_slot;
    SparkWeightdMeshTransfer *transfer;
    if ((work_id & SPARK_WEIGHTD_MESH_TRANSFER_ID) == 0u) {
        wm_retire_rpc_completion(work_id);
        return;
    }
    record = (uint32_t)((work_id >> 6u) & 1023u);
    bit = (uint32_t)(work_id & 63u);
    peer_slot = bit / 4u;
    if (record >= SPARK_WEIGHTD_MESH_RECORDS)
        return;
    transfer = &weightd_mesh.transfers[record];
    if (transfer->generation != ((work_id & ~SPARK_WEIGHTD_MESH_TRANSFER_ID) >> 16u))
        return;
    if ((transfer->pending & (UINT64_C(1) << bit)) == 0u) {
        if (success == 0 && (bit & 3u) == 2u &&
            (transfer->chained & (1u << peer_slot)) != 0u && transfer->failed == 0u) {
            transfer->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
            wm_changed();
        }
        return;
    }
    transfer->pending &= ~(UINT64_C(1) << bit);
    if ((bit & 3u) == 3u && (transfer->chained & (1u << peer_slot)) != 0u) {
        uint32_t cw = transfer->chained_writes[peer_slot];
        transfer->chained &= ~(1u << peer_slot);
        weightd_mesh.send_pending[peer_slot] -= cw;
        weightd_mesh.send_queues[peer_slot].wr_retired += cw;
        weightd_mesh.send_pending_total -= cw;
    }
    weightd_mesh.send_pending[peer_slot]--;
    weightd_mesh.send_queues[peer_slot].wr_retired++;
    weightd_mesh.send_pending_total--;
    if (success == 0 && transfer->failed == 0u) {
        transfer->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        wm_changed();
    }
    if (transfer->pending == 0u && transfer->failed == 0u)
        wm_ship_advance(record, now_ns);
}

static uint32_t wm_physical_mask(
    const SparkWeightdMeshTopology *topology, uint32_t peer_rank_mask, uint8_t *logical)
{
    uint32_t peer;
    uint32_t physical_mask = 0u;
    for (peer = 0u; peer < topology->rank_count; peer++) {
        logical[topology->physical_ranks[peer]] = (uint8_t)peer;
        if ((peer_rank_mask & (1u << peer)) != 0u)
            physical_mask |= 1u << topology->physical_ranks[peer];
    }
    return physical_mask;
}

static uint32_t wm_send_room(uint32_t physical_mask, uint32_t needed, uint32_t needed_bbs)
{
    uint32_t mask = physical_mask & ~(1u << weightd_mesh.local_rank);
    while (mask != 0u) {
        uint32_t peer_rank = (uint32_t)__builtin_ctz(mask);
        uint32_t peer = peer_rank < weightd_mesh.local_rank ? peer_rank : peer_rank - 1u;
        mask &= mask - 1u;
        if (peer >= SPARK_WEIGHTD_MESH_PEERS)
            continue;
        if (weightd_mesh.send_pending[peer] > SPARK_WEIGHTD_MESH_SEND_CAPACITY - needed)
            return 0u;
        if (wm_sq_free(&weightd_mesh.send_queues[peer]) < needed_bbs &&
            wm_sq_ensure_room(peer, needed_bbs) != SPARK_STATUS_OK)
            return 0u;
    }
    return 1u;
}

static void wm_account_posted_wrs(
    SparkWeightdMeshTransfer *transfer, uint32_t peer, uint32_t chained_writes)
{
    SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[peer];
    if (chained_writes != 0u) {
        transfer->chained |= 1u << peer;
        transfer->chained_writes[peer] = (uint8_t)chained_writes;
        weightd_mesh.send_pending[peer] += chained_writes;
        queue->wr_issued += chained_writes;
        weightd_mesh.send_pending_total += chained_writes;
    }
    transfer->pending |= UINT64_C(1) << (peer * 4u + 3u);
    weightd_mesh.send_pending[peer]++;
    queue->wr_issued++;
    weightd_mesh.send_pending_total++;
}

static uint64_t wm_peer_span_addr(
    const WmPeerSpan *sp, SparkWeightdMeshRoute route, uint64_t half_off)
{
    if (route.fields.mode == SPARK_WEIGHTD_MESH_ROUTE_PEER) {
        return (uint64_t)(uintptr_t)weightd_mesh.staging_buffer +
            SPARK_WEIGHTD_MESH_STAGING_OFFSET(sp->band, sp->target) + half_off;
    }
    return (uint64_t)(uintptr_t)weightd_mesh.recv_buffer + sp->slot_base + sp->offset;
}

static uint32_t wm_peer_source_lkey(uint32_t peer, SparkWeightdMeshRoute route)
{
    if (route.fields.mode == SPARK_WEIGHTD_MESH_ROUTE_PEER)
        return wm_peer_mr(peer, weightd_mesh.staging_mr, weightd_mesh.pair_staging_mr)->lkey;
    return wm_peer_mr(peer, weightd_mesh.recv_mr, weightd_mesh.pair_recv_mr)->lkey;
}

static uint32_t wm_post_peer_compact(
    const WmPeerSpan *sp, SparkWeightdMeshRoute route)
{
    SparkWeightdMeshTransfer *transfer = &weightd_mesh.transfers[sp->record];
    uint64_t slot = sp->slot_base / SPARK_WEIGHTD_MESH_SLOT_BYTES;
    uint64_t base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (transfer->generation << 16u) |
        ((uint64_t)sp->record << 6u) | (uint64_t)(sp->peer * 4u) | 3u;
    uint64_t hoff = sp->length + 8u <= SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES
        ? SPARK_WEIGHTD_MESH_STAGING_HALF_OFFSET(slot) : 0u;
    WmSqOp op = {
        base, wm_peer_span_addr(sp, route, hoff),
        sp->slot_base + sp->offset, sp->peer, 1u, wm_peer_source_lkey(sp->peer, route),
        (uint32_t)(sp->length + 8u)
    };
    if (wm_sq_write(&op, 0) != SPARK_STATUS_OK) {
        transfer->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        return 0u;
    }
    wm_account_posted_wrs(transfer, sp->peer, 0u);
    return 1u;
}

static uint32_t wm_post_peer_span(
    const WmPeerSpan *sp, SparkWeightdMeshRoute route, const uint64_t *tag)
{
    SparkWeightdMeshTransfer *transfer = &weightd_mesh.transfers[sp->record];
    SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[sp->peer];
    uint64_t slot = sp->slot_base / SPARK_WEIGHTD_MESH_SLOT_BYTES;
    uint64_t base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (transfer->generation << 16u) |
        ((uint64_t)sp->record << 6u) | (uint64_t)(sp->peer * 4u);
    uint32_t needed_bbs;
    uint32_t saved_prod;
    uint64_t saved_ring;
    SparkStatus status = SPARK_STATUS_OK;
    if (route.fields.compact_tail != 0u && sp->length != 0u)
        return wm_post_peer_compact(sp, route);
    needed_bbs = (sp->length != 0u ? wm_sq_wqe_bbs(queue, (uint32_t)sp->length, 0u) : 0u) +
        wm_sq_wqe_bbs(queue, 0u, 1u);
    if (queue->buffer == 0 ||
        (wm_sq_free(queue) < needed_bbs && wm_sq_ensure_room(sp->peer, needed_bbs) != SPARK_STATUS_OK)) {
        transfer->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        return 0u;
    }
    saved_prod = queue->produced;
    saved_ring = queue->ring_word;
    if (sp->length != 0u) {
        uint64_t hoff = route.fields.half != SPARK_WEIGHTD_MESH_ROUTE_HALF_WHOLE
            ? SPARK_WEIGHTD_MESH_STAGING_HALF_OFFSET(slot) : 0u;
        WmSqOp op = {
            base | 2u, wm_peer_span_addr(sp, route, hoff),
            sp->slot_base + sp->offset, sp->peer, 0u, wm_peer_source_lkey(sp->peer, route),
            (uint32_t)sp->length
        };
        status = wm_sq_write(&op, 0);
    }
    if (status == SPARK_STATUS_OK) {
        WmSqOp top = {
            base | 3u, 0u, sp->slot_base + SPARK_WEIGHTD_MESH_TAIL_OFFSET(route.fields.half),
            sp->peer, 1u, 0u, 0u
        };
        status = wm_sq_write(&top, tag);
    }
    if (status != SPARK_STATUS_OK) {
        queue->produced = saved_prod;
        queue->ring_word = saved_ring;
        transfer->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        return 0u;
    }
    wm_account_posted_wrs(transfer, sp->peer, sp->length != 0u ? 1u : 0u);
    return 1u;
}

static uint32_t wm_post_peer(
    const WmRouteCtx *ctx, uint32_t peer, uint32_t target,
    SparkWeightdMeshRoute route, const uint64_t *tag)
{
    uint64_t length = 0u;
    uint64_t offset = SparkWeightdMeshRouteSpan(route, target, ctx->local, ctx->bytes, &length);
    WmPeerSpan sp = { ctx->slot_base, offset, length, ctx->record, ctx->band, peer, target };
    return wm_post_peer_span(&sp, route, tag);
}

static uint32_t wm_pair_first_bbs(
    const SparkWeightdMeshSendQueue *queue, uint32_t target, uint32_t local,
    uint32_t ranks, uint64_t bytes)
{
    uint64_t group = SparkWeightdMeshPairFirstGroupBytes(bytes);
    uint64_t pair = SparkWeightdMeshPairFirstPairBytes(bytes);
    uint32_t bbs = wm_sq_wqe_bbs(queue, 0u, 1u);
    uint32_t seg;
    if (((target ^ local) & 1u) == 0u && group != 0u)
        return bbs + wm_sq_wqe_bbs(queue, (uint32_t)group, 0u);
    if (target == (local ^ 1u) && pair != 0u) {
        for (seg = target & 1u; seg < ranks; seg += 2u)
            bbs += wm_sq_wqe_bbs(queue, (uint32_t)pair, 0u);
    }
    return bbs;
}

static SparkStatus wm_write_pair_segs(
    const WmRouteCtx *ctx, uint32_t peer, uint32_t target,
    SparkWeightdMeshRoute route, uint32_t *writes_out)
{
    uint32_t ranks = weightd_mesh.lane_topology[ctx->band / 2u].rank_count;
    const SparkWeightdMeshTransfer *tr = &weightd_mesh.transfers[ctx->record];
    uint64_t base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (tr->generation << 16u) |
        ((uint64_t)ctx->record << 6u) | (uint64_t)(peer * 4u) | 2u;
    uint64_t group = SparkWeightdMeshPairFirstGroupBytes(ctx->bytes);
    uint64_t pair = SparkWeightdMeshPairFirstPairBytes(ctx->bytes);
    uint64_t half = SPARK_WEIGHTD_MESH_STAGING_HALF_OFFSET(ctx->slot);
    uint32_t lkey = wm_peer_mr(peer, weightd_mesh.staging_mr, weightd_mesh.pair_staging_mr)->lkey;
    uint32_t seg;
    *writes_out = 0u;
    if (((target ^ ctx->local) & 1u) == 0u && group != 0u) {
        WmSqOp op = {
            base, (uint64_t)(uintptr_t)weightd_mesh.staging_buffer +
            SPARK_WEIGHTD_MESH_STAGING_OFFSET(ctx->band, target) + half,
            ctx->slot_base + SPARK_WEIGHTD_MESH_HALF_OFFSET(route.fields.half),
            peer, 0u, lkey, (uint32_t)group
        };
        if (wm_sq_write(&op, 0) != SPARK_STATUS_OK)
            return SPARK_STATUS_IO_ERROR;
        *writes_out = 1u;
        return SPARK_STATUS_OK;
    }
    if (target != (ctx->local ^ 1u) || pair == 0u)
        return SPARK_STATUS_OK;
    for (seg = target & 1u; seg < ranks; seg += 2u) {
        WmSqOp op = {
            base, (uint64_t)(uintptr_t)weightd_mesh.staging_buffer +
            SPARK_WEIGHTD_MESH_STAGING_OFFSET(ctx->band, seg) + half,
            SparkWeightdMeshPairFirstArea(ctx->band, seg ^ 1u, ctx->slot, route.fields.half),
            peer, 0u, lkey, (uint32_t)pair
        };
        if (wm_sq_write(&op, 0) != SPARK_STATUS_OK)
            return SPARK_STATUS_IO_ERROR;
        (*writes_out)++;
    }
    return SPARK_STATUS_OK;
}

static uint32_t wm_post_pair_first(
    const WmRouteCtx *ctx, uint32_t peer, uint32_t target,
    SparkWeightdMeshRoute route, const uint64_t *tag)
{
    uint32_t ranks = weightd_mesh.lane_topology[ctx->band / 2u].rank_count;
    SparkWeightdMeshTransfer *transfer = &weightd_mesh.transfers[ctx->record];
    SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[peer];
    uint64_t base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (transfer->generation << 16u) |
        ((uint64_t)ctx->record << 6u) | (uint64_t)(peer * 4u);
    uint32_t needed_bbs = wm_pair_first_bbs(queue, target, ctx->local, ranks, ctx->bytes);
    uint32_t saved_prod = queue->produced;
    uint64_t saved_ring = queue->ring_word;
    uint32_t writes = 0u;
    SparkStatus status;
    if (queue->buffer == 0 ||
        (wm_sq_free(queue) < needed_bbs && wm_sq_ensure_room(peer, needed_bbs) != SPARK_STATUS_OK)) {
        transfer->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        return 0u;
    }
    status = wm_write_pair_segs(ctx, peer, target, route, &writes);
    if (status == SPARK_STATUS_OK) {
        WmSqOp top = {
            base | 3u, 0u, ctx->slot_base + SPARK_WEIGHTD_MESH_TAIL_OFFSET(route.fields.half),
            peer, 1u, 0u, 0u
        };
        status = wm_sq_write(&top, tag);
    }
    if (status != SPARK_STATUS_OK) {
        queue->produced = saved_prod;
        queue->ring_word = saved_ring;
        transfer->failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        return 0u;
    }
    wm_account_posted_wrs(transfer, peer, writes);
    return 1u;
}

static void wm_post_route(
    const WmRouteCtx *ctx, SparkWeightdMeshRoute route, uint32_t physical_mask,
    const uint8_t *logical)
{
    const SparkWeightdMeshTopology *topology = &weightd_mesh.lane_topology[ctx->band / 2u];
    uint64_t tag = route.fields.compact_tail != 0u ? 0u :
        *(volatile uint64_t *)((uint8_t *)weightd_mesh.recv_buffer +
        ctx->slot_base + SPARK_WEIGHTD_MESH_TAIL_OFFSET(route.fields.half));
    uint32_t step;
    uint32_t count = 0u;
    uint8_t order[SPARK_WEIGHTD_MESH_PEERS];
    for (step = 1u; step < topology->rank_count; step++) {
        uint32_t target = SparkWeightdMeshSchedulePeer(ctx->local, topology->rank_count, step);
        uint32_t peer_rank = topology->physical_ranks[target];
        uint32_t peer;
        uint32_t posted;
        if ((physical_mask & (1u << peer_rank)) == 0u || peer_rank == weightd_mesh.local_rank)
            continue;
        peer = peer_rank < weightd_mesh.local_rank ? peer_rank : peer_rank - 1u;
        if (route.fields.pair_first != 0u)
            posted = wm_post_pair_first(ctx, peer, logical[peer_rank], route, &tag);
        else
            posted = wm_post_peer(ctx, peer, logical[peer_rank], route, &tag);
        if (posted != 0u)
            order[count++] = (uint8_t)peer;
    }
    wm_sq_ring_order(order, count);
    if (SparkWeightdMeshPollingThread == 0u)
        wm_wake();
}

static SparkStatus wm_slot_postable(const WmSlotReq *req, SparkWeightdMeshRoute route)
{
    uint32_t peer_rank_mask = (uint32_t)route.fields.peer_mask;
    const SparkWeightdMeshTopology *topology;
    if (req->band >= SPARK_WEIGHTD_MESH_BANDS || req->rank >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (req->seq == 0u || req->slot >= SPARK_WEIGHTD_MESH_SLOTS_PER_BAND || peer_rank_mask == 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (req->slot / SPARK_WEIGHTD_MESH_SLOTS_PER_RANK != req->rank ||
        SparkWeightdMeshRouteFits(route, req->bytes) == 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (route.fields.mode == SPARK_WEIGHTD_MESH_ROUTE_PEER && weightd_mesh.staging_mr == 0)
        return SPARK_STATUS_UNSUPPORTED;
    topology = &weightd_mesh.lane_topology[req->band / 2u];
    if (topology->rank_count == 0u || req->rank != topology->local_rank)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ((peer_rank_mask & ~((1u << topology->rank_count) - 1u)) != 0u ||
        (peer_rank_mask & (1u << req->rank)) != 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    return SPARK_STATUS_OK;
}

static uint32_t wm_doorbell_shippable(uint32_t index)
{
    uint32_t alternate;
    uint32_t d;
    if (wm_cell_failed(index) != 0u)
        return 0u;
    for (d = 0u; d < weightd_mesh.hybrid_deferred_count; d++) {
        const SparkWeightdMeshHybridDeferred *def = &weightd_mesh.hybrid_deferred[d];
        if (def->band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + def->rank == index &&
            def->seq > weightd_mesh.issued[index])
            return 1u;
    }
    if (wm_hybrid_trig_pending() != 0u) {
        SparkWeightdMeshHybridCtrl *ctrl = wm_hybrid_ctrl_ptr();
        if (index == weightd_mesh.hybrid_owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND +
            ctrl->owner_rank)
            return 1u;
    }
    for (alternate = 0u; alternate < 2u; alternate++) {
        volatile uint64_t *entry = wm_doorbell_at(index, alternate);
        uint64_t seq = __atomic_load_n(&entry[0], __ATOMIC_ACQUIRE);
        SparkWeightdMeshRoute route;
        WmSlotReq req = {
            seq, entry[2], entry[1], 0u,
            index / SPARK_WEIGHTD_MESH_RANKS_PER_BAND,
            index % SPARK_WEIGHTD_MESH_RANKS_PER_BAND,
        };
        route.word = entry[3];
        if (seq > weightd_mesh.issued[index] && entry[1] != 0u &&
            wm_slot_postable(&req, route) == SPARK_STATUS_OK)
            return 1u;
    }
    return 0u;
}

static SparkStatus wm_ensure_plan_room(
    const SparkWeightdMeshLanePlan *plan, uint32_t peer_rank_mask, uint32_t num_bb)
{
    uint32_t all_peers = peer_rank_mask == plan->all_peers_mask ? 1u : 0u;
    uint32_t i;
    for (i = 0u; i < plan->peer_count; i++) {
        uint32_t peer = plan->peers[i].peer;
        if (all_peers == 0u && (peer_rank_mask & (1u << plan->peers[i].target)) == 0u)
            continue;
        if (weightd_mesh.send_pending[peer] >= SPARK_WEIGHTD_MESH_SEND_CAPACITY)
            return SPARK_STATUS_BUSY;
        if (wm_sq_free(&weightd_mesh.send_queues[peer]) < num_bb &&
            wm_sq_ensure_room(peer, num_bb) != SPARK_STATUS_OK)
            return SPARK_STATUS_BUSY;
    }
    return SPARK_STATUS_OK;
}

static void wm_prefetch_next_peer(
    const SparkWeightdMeshLanePlan *plan, uint32_t i, uint64_t stg_base,
    uint32_t is_inline, uint32_t xfer_len)
{
    const uint8_t *next_src;
    if (i + 1u >= plan->peer_count)
        return;
    next_src = (const uint8_t *)(uintptr_t)(stg_base + plan->peers[i + 1u].staging_peer_off);
    __builtin_prefetch(next_src, 0, 0);
    if (is_inline != 0u && xfer_len > 64u)
        __builtin_prefetch(next_src + 64u, 0, 0);
    if (is_inline != 0u && xfer_len > 128u)
        __builtin_prefetch(next_src + 128u, 0, 0);
}

typedef struct WmFastPost {
    uint64_t slot_base;
    uint64_t stg_base;
    uint64_t wr_base;
    uint32_t xfer_len;
    uint32_t num_bb;
    uint32_t is_peer;
    uint32_t is_inline;
    uint8_t ds;
} WmFastPost;

static void wm_write_fast_wqe(
    const SparkWeightdMeshPlanPeer *p, const WmFastPost *fp, const uint8_t *inl_src)
{
    SparkWeightdMeshSendQueue *q = &weightd_mesh.send_queues[p->peer];
    uint32_t sq_idx = q->produced & q->mask;
    uint32_t w0 = htobe32(((uint32_t)(uint16_t)q->produced << 8u) | MLX5_OPCODE_RDMA_WRITE);
    uint32_t w1 = htobe32(p->qpn_shifted | fp->ds);
    uint64_t laddr = fp->is_peer != 0u
        ? (fp->stg_base + p->staging_peer_off)
        : ((uint64_t)(uintptr_t)weightd_mesh.recv_buffer + fp->slot_base);
    struct mlx5_wqe_ctrl_seg *ctrl =
        (struct mlx5_wqe_ctrl_seg *)(q->buffer + (uint64_t)sq_idx * 64u);
    struct mlx5_wqe_raddr_seg *rem = (struct mlx5_wqe_raddr_seg *)(ctrl + 1);
    *ctrl = (struct mlx5_wqe_ctrl_seg){
        .opmod_idx_opcode = w0, .qpn_ds = w1, .fm_ce_se = MLX5_WQE_CTRL_CQ_UPDATE
    };
    *rem = (struct mlx5_wqe_raddr_seg){
        .raddr = htobe64(p->remote_base + fp->slot_base), .rkey = p->rkey_be
    };
    if (fp->is_inline != 0u) {
        const uint8_t *src = inl_src != 0 ? inl_src : (const uint8_t *)(uintptr_t)laddr;
        struct mlx5_wqe_inl_data_seg *iseg = (struct mlx5_wqe_inl_data_seg *)(rem + 1);
        iseg->byte_count = htobe32(fp->xfer_len | MLX5_INLINE_SEG);
        wm_sq_copy_inline(q, sq_idx, src, fp->xfer_len);
    } else {
        struct mlx5_wqe_data_seg *dseg = (struct mlx5_wqe_data_seg *)(rem + 1);
        dseg->byte_count = htobe32(fp->xfer_len);
        dseg->lkey = fp->is_peer != 0u ? p->staging_lkey_be : p->recv_lkey_be;
        dseg->addr = htobe64(laddr);
    }
    q->wr_id[sq_idx] = fp->wr_base | ((uint64_t)p->peer << 2u);
    q->wqe_bbs[sq_idx] = (uint8_t)fp->num_bb;
    q->ring_word = (uint64_t)w0 | ((uint64_t)w1 << 32u);
    q->produced += fp->num_bb;
    q->wr_issued++;
}

static void wm_init_fast_post(
    WmFastPost *fp, const WmSlotReq *req, SparkWeightdMeshRoute route,
    uint32_t min_inline, uint32_t has_override)
{
    uint32_t xfer_len = (uint32_t)(req->bytes + 8u);
    uint32_t is_inline = (has_override != 0u || xfer_len <= min_inline) ? 1u : 0u;
    uint8_t ds = is_inline != 0u ? (uint8_t)((36u + xfer_len + 15u) >> 4u) : 3u;
    uint64_t half_off = xfer_len <= SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES
        ? SPARK_WEIGHTD_MESH_STAGING_HALF_OFFSET(req->slot) : 0u;
    *fp = (WmFastPost){
        .slot_base = ((uint64_t)req->band * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND + req->slot) *
            SPARK_WEIGHTD_MESH_SLOT_BYTES,
        .stg_base = (uint64_t)(uintptr_t)weightd_mesh.staging_buffer +
            (uint64_t)req->band * SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES + half_off,
        .wr_base = 0u,
        .xfer_len = xfer_len,
        .num_bb = (uint32_t)((ds + 3u) >> 2u),
        .is_peer = route.fields.mode == SPARK_WEIGHTD_MESH_ROUTE_PEER ? 1u : 0u,
        .is_inline = is_inline,
        .ds = ds,
    };
}

static SparkStatus wm_post_compact_fast(
    const WmSlotReq *req, SparkWeightdMeshRoute route,
    const uint8_t (*inline_override)[SPARK_WEIGHTD_MESH_INLINE_MAX_BYTES + 8u])
{
    const SparkWeightdMeshLanePlan *plan = &weightd_mesh.lane_plan[req->band / 2u];
    uint32_t index = req->band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + req->rank;
    uint32_t record = SPARK_WEIGHTD_MESH_RECORD_OF(index, req->seq);
    SparkWeightdMeshTransfer *transfer = &weightd_mesh.transfers[record];
    uint32_t peer_mask = (uint32_t)route.fields.peer_mask;
    uint32_t all_peers = peer_mask == plan->all_peers_mask ? 1u : 0u;
    uint32_t has_ovr = inline_override != 0 ? 1u : 0u;
    WmFastPost fp;
    uint8_t order[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t count = 0u;
    uint32_t i;
    wm_init_fast_post(&fp, req, route, plan->min_max_inline, has_ovr);
    if (wm_ensure_plan_room(plan, peer_mask, fp.num_bb) != SPARK_STATUS_OK)
        return SPARK_STATUS_BUSY;
    memset(transfer, 0, sizeof(*transfer));
    transfer->seq = req->seq;
    transfer->generation = ++SparkWeightdMeshNextTransferGeneration;
    weightd_mesh.issued[index] = req->seq;
    wm_hybrid_issued_publish(index, req->seq);
    fp.wr_base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (transfer->generation << 16u) |
        ((uint64_t)record << 6u) | 3u;
    for (i = 0u; i < plan->peer_count; i++) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        if (all_peers == 0u && (peer_mask & (1u << p->target)) == 0u)
            continue;
        if (has_ovr == 0u && fp.is_peer != 0u)
            wm_prefetch_next_peer(plan, i, fp.stg_base, fp.is_inline, fp.xfer_len);
        wm_write_fast_wqe(p, &fp, has_ovr != 0u ? inline_override[p->peer] : 0);
        transfer->pending |= UINT64_C(1) << (p->peer * 4u + 3u);
        weightd_mesh.send_pending[p->peer]++;
        order[count++] = p->peer;
    }
    weightd_mesh.send_pending_total += count;
    wm_sq_ring_order(order, count);
    if (has_ovr != 0u)
        weightd_mesh.stat_hybrid_rings++;
    else if (SparkWeightdMeshPollingThread == 0u)
        wm_wake();
    wm_record_post_timing(record, req->seq, req->now_ns, has_ovr);
    return SPARK_STATUS_OK;
}

static void wm_pop_hybrid_deferred(void)
{
    weightd_mesh.hybrid_deferred_count--;
    if (weightd_mesh.hybrid_deferred_count != 0u)
        weightd_mesh.hybrid_deferred[0] = weightd_mesh.hybrid_deferred[1];
}

static int32_t wm_drain_one_deferred(uint64_t now_ns, uint32_t *last_band)
{
    const SparkWeightdMeshHybridDeferred *def = &weightd_mesh.hybrid_deferred[0];
    uint32_t index = def->band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + def->rank;
    uint32_t record = SPARK_WEIGHTD_MESH_RECORD_OF(index, def->seq);
    SparkWeightdMeshTransfer *transfer = &weightd_mesh.transfers[record];
    uint64_t issued = weightd_mesh.issued[index];
    SparkWeightdMeshRoute route = {0};
    WmSlotReq req = {def->seq, def->slot, def->bytes, now_ns, def->band, def->rank};
    *last_band = def->band;
    if (def->seq <= issued || wm_cell_failed(index) != 0u ||
        weightd_mesh.lane_plan[def->lane].valid == 0u) {
        wm_pop_hybrid_deferred();
        return -1;
    }
    if (wm_cpu_doorbell_precedes(index, issued, def->seq) != 0u)
        return 0;
    if (transfer->pending != 0u) {
        (void)wm_drain_cq_locked(now_ns);
        if (transfer->pending != 0u)
            return 0;
    }
    if (SparkWeightdMeshNextTransferGeneration == (SPARK_WEIGHTD_MESH_TRANSFER_ID >> 16u) - 1u)
        return 0;
    route.fields.peer_mask = def->peer_mask;
    route.fields.mode = def->is_peer != 0u
        ? SPARK_WEIGHTD_MESH_ROUTE_PEER : SPARK_WEIGHTD_MESH_ROUTE_FULL;
    route.fields.compact_tail = 1u;
    if (wm_post_compact_fast(&req, route, def->is_inline != 0u ? def->inline_data : 0) !=
        SPARK_STATUS_OK)
        return 0;
    wm_pop_hybrid_deferred();
    return 1;
}

static uint32_t wm_hybrid_drain_deferred(uint64_t now_ns)
{
    uint32_t posted = 0u;
    uint32_t last_band = UINT32_MAX;
    while (weightd_mesh.hybrid_deferred_count != 0u && weightd_mesh.mesh_ready != 0u) {
        int32_t rc = wm_drain_one_deferred(now_ns, &last_band);
        if (rc == 0)
            break;
        if (rc > 0)
            posted++;
    }
    if (weightd_mesh.hybrid_deferred_count == 0u && posted != 0u &&
        last_band < SPARK_WEIGHTD_MESH_BANDS)
        wm_hybrid_refresh_locked(last_band);
    return posted;
}

static SparkStatus wm_post_slot_slow(
    const WmSlotReq *req, SparkWeightdMeshRoute route, uint32_t index, uint32_t record)
{
    SparkWeightdMeshTransfer *transfer = &weightd_mesh.transfers[record];
    uint8_t logical[SPARK_WEIGHTD_MESH_RANKS_PER_BAND];
    uint32_t physical_mask = wm_physical_mask(
        &weightd_mesh.lane_topology[req->band / 2u], (uint32_t)route.fields.peer_mask, logical);
    uint32_t need_wr = route.fields.compact_tail != 0u ? 1u : 2u;
    uint32_t need_bb = 16u;
    WmRouteCtx ctx = {
        req->slot,
        ((uint64_t)req->band * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND + req->slot) *
            SPARK_WEIGHTD_MESH_SLOT_BYTES,
        req->bytes, record, req->band, req->rank,
    };
    if (route.fields.pair_first != 0u) {
        need_wr = 2u + SPARK_WEIGHTD_MESH_RANKS_PER_BAND / 2u;
        need_bb = 16u + SPARK_WEIGHTD_MESH_RANKS_PER_BAND * 8u;
    }
    if (wm_send_room(physical_mask, need_wr, need_bb) == 0u)
        return SPARK_STATUS_BUSY;
    memset(transfer, 0, sizeof(*transfer));
    transfer->seq = req->seq;
    transfer->generation = ++SparkWeightdMeshNextTransferGeneration;
    weightd_mesh.issued[index] = req->seq;
    wm_hybrid_issued_publish(index, req->seq);
    wm_post_route(&ctx, route, physical_mask, logical);
    wm_record_post_timing(record, req->seq, req->now_ns, 0u);
    return transfer->failed != 0u ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
}

static SparkStatus wm_post_slot(const WmSlotReq *req, SparkWeightdMeshRoute route)
{
    uint32_t index = req->band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + req->rank;
    uint32_t record = SPARK_WEIGHTD_MESH_RECORD_OF(index, req->seq);
    uint32_t had_hybrid;
    SparkWeightdMeshTransfer *transfer;
    SparkStatus status = wm_slot_postable(req, route);
    if (status != SPARK_STATUS_OK)
        return status;
    if (weightd_mesh.mesh_ready == 0u)
        return SPARK_STATUS_BUSY;
    if (wm_cell_failed(index) != 0u)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (req->seq <= weightd_mesh.issued[index])
        return SPARK_STATUS_OK;
    transfer = &weightd_mesh.transfers[record];
    if (transfer->pending != 0u)
        return SPARK_STATUS_BUSY;
    if (SparkWeightdMeshNextTransferGeneration == (SPARK_WEIGHTD_MESH_TRANSFER_ID >> 16u) - 1u)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    had_hybrid = weightd_mesh.hybrid_active;
    if (had_hybrid != 0u) {
        wm_hybrid_revoke_locked();
        if (req->seq <= weightd_mesh.issued[index]) {
            wm_hybrid_refresh_locked(req->band);
            return SPARK_STATUS_OK;
        }
        if (transfer->pending != 0u) {
            wm_hybrid_refresh_locked(req->band);
            return SPARK_STATUS_BUSY;
        }
    }
    if (route.fields.compact_tail != 0u && weightd_mesh.lane_plan[req->band / 2u].valid != 0u)
        status = wm_post_compact_fast(req, route, 0);
    else
        status = wm_post_slot_slow(req, route, index, record);
    if (had_hybrid != 0u)
        wm_hybrid_refresh_locked(req->band);
    if (status == SPARK_STATUS_IO_ERROR)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return status;
}

static void wm_peer_completion(uint64_t work_id, int32_t success, uint64_t now_ns)
{
    uint32_t peer = (work_id & SPARK_WEIGHTD_MESH_TRANSFER_ID) != 0u
        ? (uint32_t)(work_id & 63u) / 4u : (uint32_t)(work_id & 0xffu);
    if (peer >= SPARK_WEIGHTD_MESH_PEERS)
        return;
    if (success != 0) {
        weightd_mesh.peer_last_ok_ns[peer] = now_ns;
        weightd_mesh.peer_cq_err_since_ok[peer] = 0u;
        return;
    }
    weightd_mesh.peer_last_err_ns[peer] = now_ns;
    if (weightd_mesh.peer_cq_err_since_ok[peer] != UINT32_MAX)
        weightd_mesh.peer_cq_err_since_ok[peer]++;
}

static uint64_t wm_retire_sq_entry(uint32_t which, uint32_t qpn, uint16_t counter)
{
    uint32_t peer = wm_peer_by_qpn(which, qpn);
    SparkWeightdMeshSendQueue *sq;
    uint32_t inflight;
    uint32_t bbs;
    uint32_t advance;
    uint64_t wr_id;
    if (peer >= SPARK_WEIGHTD_MESH_PEERS)
        return UINT64_MAX;
    sq = &weightd_mesh.send_queues[peer];
    inflight = sq->produced - sq->retired;
    bbs = sq->wqe_bbs[counter & sq->mask];
    advance = (uint16_t)((uint16_t)(counter + (bbs != 0u ? bbs : 1u)) - (uint16_t)sq->retired);
    wr_id = sq->wr_id[counter & sq->mask];
    sq->completed = counter;
    if (advance != 0u && advance <= inflight)
        sq->retired += advance;
    return wr_id;
}

static uint32_t wm_account_cqe_outcome(
    uint64_t wr_id, int32_t status, uint32_t vendor_err, uint64_t now_ns)
{
    int32_t ok = status == IBV_WC_SUCCESS ? 1 : 0;
    wm_complete_transfer(wr_id, ok, now_ns);
    wm_peer_completion(wr_id, ok, now_ns);
    if (ok != 0) {
        __atomic_add_fetch(&weightd_mesh.send_ok, UINT64_C(1), __ATOMIC_RELAXED);
        __atomic_store_n(&weightd_mesh.send_err_window, UINT64_C(0), __ATOMIC_RELAXED);
        return 0u;
    }
    __atomic_add_fetch(&weightd_mesh.send_err, UINT64_C(1), __ATOMIC_RELAXED);
    __atomic_add_fetch(&weightd_mesh.send_err_window, UINT64_C(1), __ATOMIC_RELAXED);
    if (status != IBV_WC_WR_FLUSH_ERR) {
        fprintf(stderr, "WD-MESH-CQERR wr=%" PRIu64 " opcode=%u status=%u vendor=%u\n",
            wr_id, (uint32_t)IBV_WC_RDMA_WRITE, (uint32_t)status, vendor_err);
    }
    return 1u;
}

static uint32_t wm_drain_cq_queue(uint32_t which, uint64_t now_ns)
{
    SparkWeightdMeshCompletionQueue *queue = &weightd_mesh.completion_queues[which];
    uint32_t repair_needed = 0u;
    uint32_t drained = 0u;
    if (queue->buffer == 0)
        return 0u;
    for (;;) {
        struct mlx5_cqe64 *entry = (struct mlx5_cqe64 *)(queue->buffer +
            (uint64_t)(queue->consumed & (queue->count - 1u)) * queue->size + queue->size - 64u);
        uint8_t op_own = __atomic_load_n(&entry->op_own, __ATOMIC_ACQUIRE);
        uint8_t opcode = op_own >> 4u;
        uint32_t owner_bit = (queue->consumed & queue->count) != 0u ? 1u : 0u;
        int32_t status = IBV_WC_SUCCESS;
        uint32_t vendor_err = 0u;
        uint64_t wr_id;
        if (opcode == MLX5_CQE_INVALID || (op_own & MLX5_CQE_OWNER_MASK) != owner_bit)
            break;
        if (opcode != MLX5_CQE_REQ) {
            const struct mlx5_err_cqe *err = (const struct mlx5_err_cqe *)entry;
            status = (opcode == MLX5_CQE_REQ_ERR || opcode == MLX5_CQE_RESP_ERR)
                ? wm_cqe_status(err->syndrome) : IBV_WC_GENERAL_ERR;
            vendor_err = err->vendor_err_synd;
        }
        wr_id = wm_retire_sq_entry(
            which, be32toh(entry->sop_drop_qpn) & 0xffffffu, be16toh(entry->wqe_counter));
        queue->consumed++;
        drained++;
        repair_needed |= wm_account_cqe_outcome(wr_id, status, vendor_err, now_ns);
    }
    if (drained != 0u) {
        __atomic_store_n(&queue->record[0], htobe32(queue->consumed & 0xffffffu), __ATOMIC_RELEASE);
        wm_hybrid_update_credits();
    }
    return repair_needed;
}

static uint32_t wm_drain_cq_locked(uint64_t now_ns)
{
    uint32_t repair_needed = wm_drain_cq_queue(0u, now_ns);
    if (weightd_mesh.pair_cq != 0)
        repair_needed |= wm_drain_cq_queue(1u, now_ns);
    if (weightd_mesh.send_err_window > UINT64_C(256) && weightd_mesh.degraded_logged == 0u) {
        fprintf(stderr,
            "WD-MESH-DEGRADED window=%" PRIu64 " total=%" PRIu64 " — one 100ms quiesce pass\n",
            weightd_mesh.send_err_window, weightd_mesh.send_err);
        weightd_mesh.degraded_logged = 1u;
        weightd_mesh.quiesce_until_ns = wm_realtime_ns() + UINT64_C(100000000);
        weightd_mesh.send_err_window = UINT64_C(0);
    }
    return repair_needed;
}

static void wm_drain_cq(void)
{
    uint32_t repair_needed;
    wm_wire_acquire();
    repair_needed = wm_drain_cq_locked(SparkMonotonicNs());
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    if (repair_needed != 0u)
        __atomic_store_n(&weightd_mesh.repair_pending, 1u, __ATOMIC_RELEASE);
}

static void wm_timing_peers(const SparkWeightdMeshTiming *timing, char *text, size_t capacity)
{
    size_t used = 0u;
    uint32_t peer;
    text[0] = '\0';
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_RANKS && used < capacity; peer++) {
        if (SparkLatencyCount(&timing->lag[peer]) == 0u)
            continue;
        used += (size_t)snprintf(text + used, capacity - used,
            "%s%u:%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64,
            used != 0u ? "," : "", peer,
            SparkLatencyPercentileUs(&timing->lag[peer], 50u),
            SparkLatencyPercentileUs(&timing->lag[peer], 99u),
            timing->last[peer], timing->start_last[peer], timing->excess_ns[peer] / 1000u);
    }
}

static void wm_timing_report(void)
{
    SparkWeightdMeshTiming timing;
    char peers[SPARK_WEIGHTD_MESH_RANKS * SPARK_WEIGHTD_MESH_TIMING_PEER_TEXT];
    wm_wire_acquire();
    timing = weightd_mesh.timing;
    memset(&weightd_mesh.timing, 0, sizeof(weightd_mesh.timing));
    pthread_mutex_unlock(&SparkWeightdMeshWireLock);
    if (SparkLatencyCount(&timing.post) == 0u && SparkLatencyCount(&timing.credit) == 0u &&
        SparkLatencyCount(&timing.gate) == 0u)
        return;
    wm_timing_peers(&timing, peers, sizeof(peers));
    fprintf(stderr,
        "WD-MESH-ROUTE routes=%" PRIu64 " route_avg_ns=%" PRIu64
        " route_max_ns=%" PRIu64 " ring_barriers=%" PRIu64 "\n",
        timing.route_count,
        timing.route_count != 0u ? timing.route_ns / timing.route_count : 0u,
        timing.route_max_ns, timing.ring_barriers);
    fprintf(stderr,
        "WD-MESH-TIMING posts=%" PRIu64 " post_us=%" PRIu64 "/%" PRIu64
        " ship_us=%" PRIu64 "/%" PRIu64 " credits=%" PRIu64 " credit_us=%" PRIu64 "/%" PRIu64
        " gates=%" PRIu64 " gate_us=%" PRIu64 "/%" PRIu64 " gate_ms=%" PRIu64
        " self=%" PRIu64 " starts=%" PRIu64 " start_us=%" PRIu64 "/%" PRIu64
        " start_ms=%" PRIu64 " start_self=%" PRIu64 " worst_us=%" PRIu64
        " worst_tag=%" PRIu64 ":%" PRIu64 " worst_closer=%u peers=%s\n",
        SparkLatencyCount(&timing.post),
        SparkLatencyPercentileUs(&timing.post, 50u), SparkLatencyPercentileUs(&timing.post, 99u),
        SparkLatencyPercentileUs(&timing.ship, 50u), SparkLatencyPercentileUs(&timing.ship, 99u),
        SparkLatencyCount(&timing.credit),
        SparkLatencyPercentileUs(&timing.credit, 50u), SparkLatencyPercentileUs(&timing.credit, 99u),
        SparkLatencyCount(&timing.gate),
        SparkLatencyPercentileUs(&timing.gate, 50u), SparkLatencyPercentileUs(&timing.gate, 99u),
        timing.gate.total_ns / 1000000u, timing.self, SparkLatencyCount(&timing.start),
        SparkLatencyPercentileUs(&timing.start, 50u), SparkLatencyPercentileUs(&timing.start, 99u),
        timing.start.total_ns / 1000000u, timing.start_self, timing.worst_ns / 1000u,
        timing.worst_tag >> 32u, (uint64_t)(uint32_t)timing.worst_tag, timing.worst_closer, peers);
}

static void wm_repair_and_report(void)
{
    uint64_t now = SparkMonotonicNs();
    uint64_t prev_rep = __atomic_load_n(&weightd_mesh.repair_ns, __ATOMIC_RELAXED);
    uint64_t prev_stat = __atomic_load_n(&weightd_mesh.stat_logged_ns, __ATOMIC_RELAXED);
    if (__atomic_load_n(&weightd_mesh.repair_pending, __ATOMIC_ACQUIRE) != 0u &&
        now - prev_rep >= SPARK_WEIGHTD_MESH_REPAIR_INTERVAL_NS &&
        __atomic_compare_exchange_n(&weightd_mesh.repair_ns, &prev_rep,
            now, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        __atomic_store_n(&weightd_mesh.repair_pending, 0u, __ATOMIC_RELEASE);
        __atomic_add_fetch(&weightd_mesh.stat_repairs, UINT64_C(1), __ATOMIC_RELAXED);
        wm_try_wire();
    }
    if (now - prev_stat < SPARK_WEIGHTD_MESH_STATS_NS ||
        !__atomic_compare_exchange_n(&weightd_mesh.stat_logged_ns, &prev_stat,
            now, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        return;
    fprintf(stderr,
        "WD-MESH-STATS trywire=%" PRIu64 " record_failures=%" PRIu64
        " record_invalid=%" PRIu64 " wire_failures=%" PRIu64 " rewires=%" PRIu64
        " unready=%" PRIu64 " repairs=%" PRIu64 " cq_ok=%" PRIu64 " cq_err=%" PRIu64
        " ready=%u peer_resets=%" PRIu64 " peer_reset_bits=%" PRIu64
        " lane_resets=%" PRIu64 " resyncs=%" PRIu64 " wire_generation=%" PRIu64
        " degraded=0x%04x sq_full_waits=%" PRIu64 " hybrid_rings=%" PRIu64
        " hybrid_revokes=%" PRIu64 " hybrid_active=%u\n",
        weightd_mesh.stat_trywire, weightd_mesh.stat_record_failures,
        weightd_mesh.stat_record_invalid, weightd_mesh.stat_wire_failures,
        weightd_mesh.stat_rewires, weightd_mesh.stat_unready, weightd_mesh.stat_repairs,
        __atomic_load_n(&weightd_mesh.send_ok, __ATOMIC_RELAXED),
        __atomic_load_n(&weightd_mesh.send_err, __ATOMIC_RELAXED),
        __atomic_load_n(&weightd_mesh.mesh_ready, __ATOMIC_RELAXED),
        weightd_mesh.stat_peer_resets, weightd_mesh.stat_peer_reset_bits,
        weightd_mesh.stat_lane_resets, weightd_mesh.stat_resyncs,
        weightd_mesh.wire_generation, wm_degraded_mask(), weightd_mesh.stat_sq_full_waits,
        weightd_mesh.stat_hybrid_rings, weightd_mesh.stat_hybrid_revokes,
        weightd_mesh.hybrid_active);
    wm_timing_report();
}

#endif
