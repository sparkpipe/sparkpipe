#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_HYBRID_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_HYBRID_H

#include "weightd_mesh_init.h"

static uint32_t wm_hybrid_lane_capable(uint32_t lane, uint32_t *dbrec_in_shm_out)
{
    const SparkWeightdMeshLanePlan *plan;
    uint32_t i;
    if (dbrec_in_shm_out != 0)
        *dbrec_in_shm_out = 0u;
    if (lane >= SPARK_WEIGHTD_MESH_MAX_LANES || weightd_mesh.hybrid_shm.base == 0)
        return 0u;
    if (wm_hybrid_ctrl_ptr() == 0)
        return 0u;
    plan = &weightd_mesh.lane_plan[lane];
    if (plan->valid == 0u || plan->peer_count == 0u ||
        plan->peer_count > SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS)
        return 0u;
    for (i = 0u; i < plan->peer_count; i++) {
        const SparkWeightdMeshSendQueue *q = &weightd_mesh.send_queues[plan->peers[i].peer];
        if (q->buffer == 0 || q->sq_shm_off == SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE)
            return 0u;
        if (q->depth < SPARK_WEIGHTD_MESH_SEND_CAPACITY || (q->depth & (q->depth - 1u)) != 0u)
            return 0u;
    }
    return 1u;
}

static void wm_hybrid_update_credits(void)
{
    SparkWeightdMeshHybridCtrl *ctrl = wm_hybrid_ctrl_ptr();
    const SparkWeightdMeshLanePlan *plan;
    uint32_t i;
    uint32_t updated = 0u;
    if (weightd_mesh.hybrid_active == 0u ||
        weightd_mesh.hybrid_owner_lane >= SPARK_WEIGHTD_MESH_MAX_LANES || ctrl == 0)
        return;
    plan = &weightd_mesh.lane_plan[weightd_mesh.hybrid_owner_lane];
    for (i = 0u; i < plan->peer_count; i++) {
        const SparkWeightdMeshSendQueue *q = &weightd_mesh.send_queues[plan->peers[i].peer];
        uint32_t sq_lim = q->retired + q->depth;
        uint32_t wr_lim = q->wr_retired + SPARK_WEIGHTD_MESH_SEND_CAPACITY;
        if (ctrl->cpu_sq_limit[i] != sq_lim) {
            __atomic_store_n(&ctrl->cpu_sq_limit[i], sq_lim, __ATOMIC_RELAXED);
            updated = 1u;
        }
        if (ctrl->cpu_wr_limit[i] != wr_lim) {
            __atomic_store_n(&ctrl->cpu_wr_limit[i], wr_lim, __ATOMIC_RELAXED);
            updated = 1u;
        }
    }
    if (updated != 0u)
        __atomic_thread_fence(__ATOMIC_RELEASE);
}

static void wm_hybrid_issued_publish(uint32_t index, uint64_t seq)
{
    SparkWeightdMeshHybridCtrl *ctrl = wm_hybrid_ctrl_ptr();
    if (ctrl == 0 || weightd_mesh.hybrid_owner_band >= SPARK_WEIGHTD_MESH_BANDS)
        return;
    if (ctrl->owner_rank >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return;
    if (index == weightd_mesh.hybrid_owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND +
        ctrl->owner_rank)
        __atomic_store_n(&ctrl->cpu_issued_seq, seq, __ATOMIC_RELEASE);
}

static uint32_t wm_hybrid_peer_hdr_ok(
    const SparkWeightdMeshPlanPeer *p, uint32_t ds, uint64_t slot_base,
    uint64_t bytes, uint32_t adv)
{
    const SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[p->peer];
    uint32_t prod = queue->produced + adv;
    uint32_t sq_idx = prod & queue->mask;
    uint32_t w0 = htobe32(((uint32_t)(uint16_t)prod << 8u) | MLX5_OPCODE_RDMA_WRITE);
    uint32_t w1 = htobe32(p->qpn_shifted | ds);
    uint64_t expected_hdr = (uint64_t)w0 | ((uint64_t)w1 << 32u);
    uint64_t actual_hdr = 0u;
    struct mlx5_wqe_raddr_seg rseg;
    struct mlx5_wqe_data_seg dseg;
    memcpy(&actual_hdr, queue->buffer + (uint64_t)sq_idx * 64u, sizeof(actual_hdr));
    if (actual_hdr != expected_hdr) {
        fprintf(stderr,
            "WD-MESH-HYBRID-HDR-MISMATCH rank=%u peer=%u prod=%u ds=%u "
            "expected=%016" PRIx64 " actual=%016" PRIx64 "\n",
            weightd_mesh.local_rank, p->peer, prod & 0xffffu, ds, expected_hdr, actual_hdr);
        return 0u;
    }
    if (ds != 3u)
        return 1u;
    memcpy(&rseg, queue->buffer + (uint64_t)sq_idx * 64u + 16u, sizeof(rseg));
    memcpy(&dseg, queue->buffer + (uint64_t)sq_idx * 64u + 32u, sizeof(dseg));
    if (rseg.raddr == htobe64(p->remote_base + slot_base) && rseg.rkey == p->rkey_be &&
        dseg.byte_count == htobe32((uint32_t)(bytes + 8u))) {
        if (dseg.lkey == p->recv_lkey_be || dseg.lkey == p->staging_lkey_be)
            return 1u;
    }
    fprintf(stderr,
        "WD-MESH-HYBRID-HDR-MISMATCH rank=%u peer=%u prod=%u ds=%u "
        "raddr=%016" PRIx64 " expected=%016" PRIx64 " len=%u\n",
        weightd_mesh.local_rank, p->peer, prod & 0xffffu, ds,
        be64toh(rseg.raddr), p->remote_base + slot_base, be32toh(dseg.byte_count));
    return 0u;
}

static uint32_t wm_hybrid_header_ok(
    const SparkWeightdMeshLanePlan *plan, uint32_t peer_mask, uint32_t ds,
    const WmSlotReq *req, const uint32_t *sq_adv)
{
    uint32_t i;
    uint32_t all_peers = peer_mask == plan->all_peers_mask ? 1u : 0u;
    uint64_t slot_base = ((uint64_t)req->band * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND + req->slot) *
        SPARK_WEIGHTD_MESH_SLOT_BYTES;
    for (i = 0u; i < plan->peer_count; i++) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        uint32_t adv;
        if (all_peers == 0u && (peer_mask & (1u << p->target)) == 0u)
            continue;
        adv = sq_adv != 0 ? sq_adv[p->peer] : 0u;
        if (wm_hybrid_peer_hdr_ok(p, ds, slot_base, req->bytes, adv) == 0u)
            return 0u;
    }
    return 1u;
}

static uint32_t wm_hybrid_ordered_triggers(
    const SparkWeightdMeshHybridCtrl *ctrl, uint64_t issued, uint32_t order[2], uint64_t seqs[2])
{
    uint32_t count = 0u;
    seqs[0] = __atomic_load_n(&ctrl->trigger[0].seq, __ATOMIC_ACQUIRE);
    seqs[1] = __atomic_load_n(&ctrl->trigger[1].seq, __ATOMIC_ACQUIRE);
    if (seqs[1] > issued) {
        uint64_t recheck0 = __atomic_load_n(&ctrl->trigger[0].seq, __ATOMIC_ACQUIRE);
        if (recheck0 > seqs[0])
            seqs[0] = recheck0;
    }
    if (seqs[0] > issued)
        order[count++] = 0u;
    if (seqs[1] > issued)
        order[count++] = 1u;
    if (count == 2u && seqs[order[0]] > seqs[order[1]]) {
        uint32_t tmp = order[0];
        order[0] = order[1];
        order[1] = tmp;
    }
    return count;
}

static uint32_t wm_hybrid_trigger_valid(
    const SparkWeightdMeshLanePlan *plan, uint64_t meta, uint64_t slot, uint64_t bytes)
{
    uint32_t peer_mask = SparkWeightdMeshHybridMetaPeerMask(meta);
    uint32_t ds = SparkWeightdMeshHybridMetaDs(meta);
    uint32_t num_bb = SparkWeightdMeshHybridMetaNumBb(meta);
    uint32_t gen = SparkWeightdMeshHybridMetaGrantGen(meta);
    uint32_t xfer_len;
    if (plan->valid == 0u || gen != weightd_mesh.hybrid_grant_gen || peer_mask == 0u)
        return 0u;
    if ((peer_mask & ~plan->all_peers_mask) != 0u || slot >= SPARK_WEIGHTD_MESH_SLOTS_PER_BAND)
        return 0u;
    if (slot / SPARK_WEIGHTD_MESH_SLOTS_PER_RANK != plan->local_rank)
        return 0u;
    if (bytes == 0u || bytes > SPARK_WEIGHTD_MESH_SLOT_BYTES - 16u)
        return 0u;
    if (ds == 3u)
        return num_bb == 1u ? 1u : 0u;
    xfer_len = (uint32_t)(bytes + 8u);
    if (xfer_len > plan->min_max_inline || ds != ((36u + xfer_len + 15u) >> 4u))
        return 0u;
    if (num_bb == 0u || num_bb > 15u)
        return 0u;
    return num_bb == ((ds + 3u) >> 2u) ? 1u : 0u;
}

static uint32_t wm_hybrid_has_room(
    const SparkWeightdMeshLanePlan *plan, uint32_t peer_mask, uint32_t all_peers, uint32_t num_bb)
{
    uint32_t i;
    for (i = 0u; i < plan->peer_count; i++) {
        uint32_t peer = plan->peers[i].peer;
        if (all_peers == 0u && (peer_mask & (1u << plan->peers[i].target)) == 0u)
            continue;
        if (weightd_mesh.send_pending[peer] >= SPARK_WEIGHTD_MESH_SEND_CAPACITY)
            return 0u;
        if (wm_sq_free(&weightd_mesh.send_queues[peer]) < num_bb)
            return 0u;
    }
    return 1u;
}

static void wm_hybrid_ring_unique_bf(
    const SparkWeightdMeshLanePlan *plan, uint32_t peer_mask, uint32_t all_peers, uint32_t ds)
{
    uint32_t i;
    for (i = 0u; i < plan->peer_count; i++) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        SparkWeightdMeshSendQueue *queue;
        uint32_t w0;
        uint32_t w1;
        uint64_t ring_word;
        volatile uint64_t *db;
        if (all_peers == 0u && (peer_mask & (1u << p->target)) == 0u)
            continue;
        queue = &weightd_mesh.send_queues[p->peer];
        w0 = htobe32(((uint32_t)(uint16_t)queue->produced << 8u) | MLX5_OPCODE_RDMA_WRITE);
        w1 = htobe32(p->qpn_shifted | ds);
        ring_word = (uint64_t)w0 | ((uint64_t)w1 << 32u);
        db = (volatile uint64_t *)((volatile uint8_t *)queue->doorbell + queue->bf_offset);
        *db = ring_word;
        queue->bf_offset ^= queue->combining_bytes;
        queue->ring_word = ring_word;
    }
    wm_store_barrier();
}

static void wm_hybrid_commit_ring_peers(
    const SparkWeightdMeshLanePlan *plan, uint64_t meta, uint32_t record, uint64_t seq)
{
    uint32_t peer_mask = SparkWeightdMeshHybridMetaPeerMask(meta);
    uint32_t ds = SparkWeightdMeshHybridMetaDs(meta);
    uint32_t num_bb = SparkWeightdMeshHybridMetaNumBb(meta);
    uint32_t all_peers = peer_mask == plan->all_peers_mask ? 1u : 0u;
    SparkWeightdMeshTransfer *transfer = &weightd_mesh.transfers[record];
    uint64_t wr_base;
    uint64_t pending_mask = 0u;
    uint8_t order[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t count = 0u;
    uint32_t i;
    transfer->seq = seq;
    transfer->generation = ++SparkWeightdMeshNextTransferGeneration;
    transfer->failed = 0u;
    transfer->reset_peer = 0u;
    transfer->chained = 0u;
    wr_base = SPARK_WEIGHTD_MESH_TRANSFER_ID | (transfer->generation << 16u) |
        ((uint64_t)record << 6u) | 3u;
    for (i = 0u; i < plan->peer_count; i++) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        SparkWeightdMeshSendQueue *q;
        uint32_t sq_idx;
        if (all_peers == 0u && (peer_mask & (1u << p->target)) == 0u)
            continue;
        q = &weightd_mesh.send_queues[p->peer];
        sq_idx = q->produced & q->mask;
        if (weightd_mesh.bf_all_unique == 0u) {
            uint32_t w0 = htobe32(((uint32_t)(uint16_t)q->produced << 8u) | MLX5_OPCODE_RDMA_WRITE);
            uint32_t w1 = htobe32(p->qpn_shifted | ds);
            q->ring_word = (uint64_t)w0 | ((uint64_t)w1 << 32u);
        }
        q->wr_id[sq_idx] = wr_base | ((uint64_t)p->peer << 2u);
        q->wqe_bbs[sq_idx] = (uint8_t)num_bb;
        q->produced += num_bb;
        q->wr_issued++;
        pending_mask |= UINT64_C(1) << (p->peer * 4u + 3u);
        weightd_mesh.send_pending[p->peer]++;
        order[count++] = p->peer;
    }
    transfer->pending = pending_mask;
    weightd_mesh.send_pending_total += count;
    if (weightd_mesh.bf_all_unique == 0u) {
        wm_sq_ring_order(order, count);
    } else {
        memcpy(weightd_mesh.ring_order, order, count);
        weightd_mesh.ring_count = count;
    }
}

static void wm_hybrid_update_dbr(
    const SparkWeightdMeshLanePlan *plan, uint32_t peer_mask, uint32_t all_peers, uint32_t num_bb)
{
    uint32_t i;
    for (i = 0u; i < plan->peer_count; i++) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        if (all_peers == 0u && (peer_mask & (1u << p->target)) == 0u)
            continue;
        weightd_mesh.send_queues[p->peer].record[MLX5_SND_DBR] =
            htobe32((weightd_mesh.send_queues[p->peer].produced + num_bb) & 0xffffu);
    }
    wm_store_barrier();
}

static void wm_record_post_timing(uint32_t record, uint64_t seq, uint64_t now_ns, uint32_t set_pub)
{
    uint64_t spent = SparkMonotonicNs() - now_ns;
    weightd_mesh.timing.route_count++;
    weightd_mesh.timing.route_ns += spent;
    if (spent > weightd_mesh.timing.route_max_ns)
        weightd_mesh.timing.route_max_ns = spent;
    weightd_mesh.post_ns[record] = now_ns;
    if (set_pub != 0u && weightd_mesh.publish_seq[record] != seq) {
        weightd_mesh.publish_seq[record] = seq;
        weightd_mesh.publish_ns[record] = now_ns;
    }
    if (weightd_mesh.publish_seq[record] == seq)
        SparkLatencyAdd(&weightd_mesh.timing.post, weightd_mesh.publish_ns[record], now_ns);
}

static uint32_t wm_hybrid_prepare_ring(
    const SparkWeightdMeshLanePlan *plan, uint32_t peer_mask, uint32_t num_bb,
    uint32_t record, uint64_t now_ns)
{
    uint32_t all_peers = peer_mask == plan->all_peers_mask ? 1u : 0u;
    SparkWeightdMeshTransfer *transfer = &weightd_mesh.transfers[record];
    if (transfer->pending != 0u) {
        (void)wm_drain_cq_locked(now_ns);
        if (transfer->pending != 0u)
            return 0u;
    }
    if (SparkWeightdMeshNextTransferGeneration == (SPARK_WEIGHTD_MESH_TRANSFER_ID >> 16u) - 1u)
        return 0u;
    if (wm_hybrid_has_room(plan, peer_mask, all_peers, num_bb) == 0u) {
        (void)wm_drain_cq_locked(now_ns);
        if (wm_hybrid_has_room(plan, peer_mask, all_peers, num_bb) == 0u)
            return 0u;
    }
    return 1u;
}

static uint32_t wm_hybrid_ring_one(
    SparkWeightdMeshHybridCtrl *ctrl, uint32_t trig_slot, uint64_t seq, uint64_t now_ns)
{
    uint32_t owner_lane = weightd_mesh.hybrid_owner_lane;
    uint32_t owner_band = weightd_mesh.hybrid_owner_band;
    const SparkWeightdMeshLanePlan *plan;
    uint64_t meta = __atomic_load_n(&ctrl->trigger[trig_slot].meta, __ATOMIC_RELAXED);
    uint64_t slot = __atomic_load_n(&ctrl->trigger[trig_slot].slot, __ATOMIC_RELAXED);
    uint64_t bytes = __atomic_load_n(&ctrl->trigger[trig_slot].bytes, __ATOMIC_RELAXED);
    uint32_t peer_mask = SparkWeightdMeshHybridMetaPeerMask(meta);
    uint32_t ds = SparkWeightdMeshHybridMetaDs(meta);
    uint32_t num_bb = SparkWeightdMeshHybridMetaNumBb(meta);
    uint32_t index;
    uint32_t record;
    uint32_t all_peers;
    if (__atomic_load_n(&ctrl->trigger[trig_slot].seq, __ATOMIC_ACQUIRE) != seq)
        return 0u;
    if (owner_lane >= SPARK_WEIGHTD_MESH_MAX_LANES || owner_band >= SPARK_WEIGHTD_MESH_BANDS)
        return 0u;
    plan = &weightd_mesh.lane_plan[owner_lane];
    if (wm_hybrid_trigger_valid(plan, meta, slot, bytes) == 0u)
        return 0u;
    index = owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + plan->local_rank;
    if (seq <= weightd_mesh.issued[index] || wm_cell_failed(index) != 0u)
        return 0u;
    record = SPARK_WEIGHTD_MESH_RECORD_OF(index, seq);
    if (wm_hybrid_prepare_ring(plan, peer_mask, num_bb, record, now_ns) == 0u)
        return 0u;
    if (weightd_mesh.hybrid_verify != 0u) {
        WmSlotReq req = {seq, slot, bytes, now_ns, owner_band, plan->local_rank};
        if (wm_hybrid_header_ok(plan, peer_mask, ds, &req, 0) == 0u) {
            weightd_mesh.transfers[record].seq = seq;
            weightd_mesh.transfers[record].failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
            wm_changed();
            return 0u;
        }
    }
    all_peers = peer_mask == plan->all_peers_mask ? 1u : 0u;
    if (ctrl->dbrec_in_shm == 0u)
        wm_hybrid_update_dbr(plan, peer_mask, all_peers, num_bb);
    if (weightd_mesh.bf_all_unique != 0u)
        wm_hybrid_ring_unique_bf(plan, peer_mask, all_peers, ds);
    weightd_mesh.issued[index] = seq;
    __atomic_store_n(&ctrl->cpu_issued_seq, seq, __ATOMIC_RELEASE);
    wm_hybrid_commit_ring_peers(plan, meta, record, seq);
    weightd_mesh.stat_hybrid_rings++;
    wm_record_post_timing(record, seq, now_ns, 1u);
    return 1u;
}

static uint32_t wm_cpu_doorbell_precedes(uint32_t index, uint64_t issued, uint64_t cand)
{
    uint64_t cpu0 = __atomic_load_n(&wm_doorbell_at(index, 0u)[0], __ATOMIC_ACQUIRE);
    uint64_t cpu1 = __atomic_load_n(&wm_doorbell_at(index, 1u)[0], __ATOMIC_ACQUIRE);
    if (cpu0 > issued && cpu0 < cand)
        return 1u;
    return (cpu1 > issued && cpu1 < cand) ? 1u : 0u;
}

static uint32_t wm_hybrid_poll_locked(uint64_t now_ns)
{
    SparkWeightdMeshHybridCtrl *ctrl;
    uint32_t owner_band = weightd_mesh.hybrid_owner_band;
    uint32_t index;
    uint32_t order[2] = {0u, 0u};
    uint32_t count;
    uint32_t c;
    uint32_t rung = 0u;
    uint64_t issued;
    uint64_t seqs[2];
    if (weightd_mesh.hybrid_active == 0u || weightd_mesh.mesh_ready == 0u)
        return 0u;
    ctrl = wm_hybrid_ctrl_ptr();
    if (ctrl == 0 || owner_band >= SPARK_WEIGHTD_MESH_BANDS ||
        ctrl->owner_rank >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return 0u;
    index = owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + ctrl->owner_rank;
    issued = weightd_mesh.issued[index];
    count = wm_hybrid_ordered_triggers(ctrl, issued, order, seqs);
    for (c = 0u; c < count; c++) {
        uint64_t cand = seqs[order[c]];
        if (cand != issued + 1u && wm_cpu_doorbell_precedes(index, issued, cand) != 0u)
            break;
        if (wm_hybrid_ring_one(ctrl, order[c], cand, now_ns) == 0u)
            break;
        issued = weightd_mesh.issued[index];
        rung++;
    }
    return rung;
}

static uint32_t wm_hybrid_pending_trigger(const SparkWeightdMeshHybridCtrl *ctrl)
{
    uint32_t owner_band = weightd_mesh.hybrid_owner_band;
    uint32_t index;
    uint32_t order[2] = {0u, 0u};
    uint32_t count;
    uint32_t c;
    uint64_t issued;
    uint64_t seqs[2];
    if (ctrl == 0 || weightd_mesh.mesh_ready == 0u || owner_band >= SPARK_WEIGHTD_MESH_BANDS)
        return 0u;
    if (ctrl->owner_rank >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return 0u;
    index = owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + ctrl->owner_rank;
    if (wm_cell_failed(index) != 0u)
        return 0u;
    issued = weightd_mesh.issued[index];
    count = wm_hybrid_ordered_triggers(ctrl, issued, order, seqs);
    for (c = 0u; c < count; c++) {
        if (wm_cpu_doorbell_precedes(index, issued, seqs[order[c]]) == 0u)
            return 1u;
    }
    return 0u;
}

static uint32_t wm_hybrid_deferred_exists(uint32_t band, uint32_t rank, uint64_t seq)
{
    uint32_t d;
    for (d = 0u; d < weightd_mesh.hybrid_deferred_count; d++) {
        const SparkWeightdMeshHybridDeferred *cur = &weightd_mesh.hybrid_deferred[d];
        if (cur->band == band && cur->rank == rank && cur->seq == seq)
            return 1u;
    }
    return 0u;
}

static void wm_hybrid_copy_peer_def(
    const SparkWeightdMeshPlanPeer *p, SparkWeightdMeshHybridDeferred *def,
    uint32_t sq_idx, uint32_t *saw_peer)
{
    const SparkWeightdMeshSendQueue *q = &weightd_mesh.send_queues[p->peer];
    uint32_t xfer_len = (uint32_t)(def->bytes + 8u);
    if (def->is_inline != 0u) {
        uint32_t sq_bytes = q->depth * 64u;
        uint32_t src_off = sq_idx * 64u + 36u;
        uint32_t tail_room = sq_bytes - src_off;
        if (xfer_len <= tail_room) {
            memcpy(def->inline_data[p->peer], q->buffer + src_off, xfer_len);
        } else {
            memcpy(def->inline_data[p->peer], q->buffer + src_off, tail_room);
            memcpy(def->inline_data[p->peer] + tail_room, q->buffer, xfer_len - tail_room);
        }
        return;
    }
    if (*saw_peer == 0u) {
        struct mlx5_wqe_data_seg dseg;
        memcpy(&dseg, q->buffer + (uint64_t)sq_idx * 64u + 32u, sizeof(dseg));
        def->is_peer = dseg.lkey == p->staging_lkey_be ? 1u : 0u;
        *saw_peer = 1u;
    }
}

static uint32_t wm_hybrid_copy_def_payload(
    const SparkWeightdMeshLanePlan *plan, SparkWeightdMeshHybridDeferred *def,
    uint32_t num_bb, uint32_t *sq_adv)
{
    uint32_t all_peers = def->peer_mask == plan->all_peers_mask ? 1u : 0u;
    uint32_t xfer_len = (uint32_t)(def->bytes + 8u);
    uint32_t saw_peer = 0u;
    uint32_t i;
    if (def->is_inline != 0u && xfer_len > sizeof(def->inline_data[0]))
        return 0u;
    for (i = 0u; i < plan->peer_count; i++) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        const SparkWeightdMeshSendQueue *q = &weightd_mesh.send_queues[p->peer];
        uint32_t sq_idx = (q->produced + sq_adv[p->peer]) & q->mask;
        if (all_peers == 0u && (def->peer_mask & (1u << p->target)) == 0u)
            continue;
        wm_hybrid_copy_peer_def(p, def, sq_idx, &saw_peer);
        sq_adv[p->peer] += num_bb;
    }
    return 1u;
}

static int32_t wm_hybrid_capture_one(
    SparkWeightdMeshHybridCtrl *ctrl, const SparkWeightdMeshLanePlan *plan,
    uint32_t trig_slot, uint64_t seq, uint32_t *sq_adv)
{
    uint32_t owner_lane = weightd_mesh.hybrid_owner_lane;
    uint32_t owner_band = weightd_mesh.hybrid_owner_band;
    uint32_t index = owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + plan->local_rank;
    uint64_t meta = __atomic_load_n(&ctrl->trigger[trig_slot].meta, __ATOMIC_RELAXED);
    uint64_t slot = __atomic_load_n(&ctrl->trigger[trig_slot].slot, __ATOMIC_RELAXED);
    uint64_t bytes = __atomic_load_n(&ctrl->trigger[trig_slot].bytes, __ATOMIC_RELAXED);
    uint32_t peer_mask = SparkWeightdMeshHybridMetaPeerMask(meta);
    uint32_t ds = SparkWeightdMeshHybridMetaDs(meta);
    uint32_t num_bb = SparkWeightdMeshHybridMetaNumBb(meta);
    WmSlotReq req = {seq, slot, bytes, 0u, owner_band, plan->local_rank};
    SparkWeightdMeshHybridDeferred *def;
    if (__atomic_load_n(&ctrl->trigger[trig_slot].seq, __ATOMIC_ACQUIRE) != seq)
        return 1;
    if (wm_hybrid_trigger_valid(plan, meta, slot, bytes) == 0u)
        return 1;
    if (wm_hybrid_deferred_exists(owner_band, plan->local_rank, seq) != 0u) {
        __atomic_store_n(&ctrl->trigger[trig_slot].seq, 0u, __ATOMIC_RELEASE);
        return 1;
    }
    if (weightd_mesh.hybrid_deferred_count >= 2u)
        return 0;
    if (wm_hybrid_header_ok(plan, peer_mask, ds, &req, sq_adv) == 0u) {
        uint32_t rec = SPARK_WEIGHTD_MESH_RECORD_OF(index, seq);
        weightd_mesh.transfers[rec].seq = seq;
        weightd_mesh.transfers[rec].failed = SPARK_WEIGHTD_MESH_TRANSFER_FAILED;
        wm_changed();
        return 0;
    }
    def = &weightd_mesh.hybrid_deferred[weightd_mesh.hybrid_deferred_count];
    def->seq = seq;
    def->slot = slot;
    def->bytes = bytes;
    def->lane = owner_lane;
    def->band = owner_band;
    def->rank = plan->local_rank;
    def->peer_mask = peer_mask;
    def->is_inline = ds > 3u ? 1u : 0u;
    def->is_peer = 0u;
    if (wm_hybrid_copy_def_payload(plan, def, num_bb, sq_adv) == 0u)
        return 0;
    weightd_mesh.hybrid_deferred_count++;
    __atomic_store_n(&ctrl->trigger[trig_slot].seq, 0u, __ATOMIC_RELEASE);
    return 1;
}

static void wm_hybrid_capture_deferred(SparkWeightdMeshHybridCtrl *ctrl)
{
    uint32_t owner_lane = weightd_mesh.hybrid_owner_lane;
    uint32_t owner_band = weightd_mesh.hybrid_owner_band;
    const SparkWeightdMeshLanePlan *plan;
    uint32_t index;
    uint32_t order[2] = {0u, 0u};
    uint32_t sq_adv[SPARK_WEIGHTD_MESH_PEERS];
    uint64_t seqs[2];
    uint32_t count;
    uint32_t c;
    if (ctrl == 0 || weightd_mesh.mesh_ready == 0u ||
        owner_lane >= SPARK_WEIGHTD_MESH_MAX_LANES || owner_band >= SPARK_WEIGHTD_MESH_BANDS)
        return;
    plan = &weightd_mesh.lane_plan[owner_lane];
    index = owner_band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + plan->local_rank;
    if (plan->valid == 0u || wm_cell_failed(index) != 0u)
        return;
    count = wm_hybrid_ordered_triggers(ctrl, weightd_mesh.issued[index], order, seqs);
    if (count == 0u)
        return;
    memset(sq_adv, 0, sizeof(sq_adv));
    for (c = 0u; c < count; c++) {
        if (!wm_hybrid_capture_one(ctrl, plan, order[c], seqs[order[c]], sq_adv))
            break;
    }
}

static void wm_hybrid_revoke_locked(void)
{
    SparkWeightdMeshHybridCtrl *ctrl = wm_hybrid_ctrl_ptr();
    uint64_t deadline;
    if (weightd_mesh.hybrid_active == 0u) {
        if (ctrl != 0)
            __atomic_store_n(&ctrl->cpu_mode, 0u, __ATOMIC_SEQ_CST);
        return;
    }
    if (ctrl != 0) {
        __atomic_store_n(&ctrl->cpu_mode, 0u, __ATOMIC_SEQ_CST);
        wm_full_barrier();
        deadline = SparkMonotonicNs() + SPARK_WEIGHTD_MESH_HYBRID_REVOKE_NS;
        while (__atomic_load_n(&ctrl->gpu_busy, __ATOMIC_ACQUIRE) != 0u &&
            SparkMonotonicNs() < deadline)
            wm_cpu_relax();
        deadline = SparkMonotonicNs() + SPARK_WEIGHTD_MESH_HYBRID_REVOKE_NS;
        while (wm_hybrid_pending_trigger(ctrl) != 0u) {
            uint64_t now = SparkMonotonicNs();
            (void)wm_drain_cq_locked(now);
            if (wm_hybrid_poll_locked(now) != 0u)
                (void)wm_drain_cq_locked(SparkMonotonicNs());
            else if (SparkMonotonicNs() >= deadline)
                break;
            else
                wm_cpu_relax();
        }
        wm_hybrid_capture_deferred(ctrl);
    }
    weightd_mesh.hybrid_active = 0u;
    weightd_mesh.stat_hybrid_revokes++;
}

static void wm_hybrid_fill_peers(
    SparkWeightdMeshHybridCtrl *ctrl, const SparkWeightdMeshLanePlan *plan)
{
    uint32_t i;
    for (i = 0u; i < plan->peer_count; i++) {
        const SparkWeightdMeshPlanPeer *p = &plan->peers[i];
        const SparkWeightdMeshSendQueue *q = &weightd_mesh.send_queues[p->peer];
        ctrl->peers[i] = (SparkWeightdMeshHybridPeer){
            .sq_shm_off = q->sq_shm_off, .dbrec_shm_off = q->dbrec_shm_off,
            .sq_depth = q->depth, .sq_mask = q->mask, .qpn_shifted = p->qpn_shifted,
            .rkey_be = p->rkey_be, .recv_lkey_be = p->recv_lkey_be,
            .staging_lkey_be = p->staging_lkey_be, .remote_base = p->remote_base,
            .staging_peer_off = p->staging_peer_off, .max_inline = q->max_inline,
            .peer = p->peer, .target = p->target,
        };
        ctrl->gpu_pi[i] = q->produced;
        ctrl->gpu_wrs[i] = q->wr_issued;
        ctrl->cpu_sq_limit[i] = q->retired + q->depth;
        ctrl->cpu_wr_limit[i] = q->wr_retired + SPARK_WEIGHTD_MESH_SEND_CAPACITY;
    }
}

static void wm_hybrid_grant_locked(uint32_t lane, uint32_t band, uint32_t dbrec_in_shm)
{
    SparkWeightdMeshHybridCtrl *ctrl = wm_hybrid_ctrl_ptr();
    const SparkWeightdMeshLanePlan *plan = &weightd_mesh.lane_plan[lane];
    uint32_t gen;
    if (ctrl == 0 || plan->valid == 0u)
        return;
    if (weightd_mesh.hybrid_active != 0u)
        wm_hybrid_revoke_locked();
    memset(ctrl->trigger, 0, sizeof(ctrl->trigger));
    ctrl->recv_iova_base = (uint64_t)(uintptr_t)weightd_mesh.recv_buffer;
    ctrl->staging_iova_base = (uint64_t)(uintptr_t)weightd_mesh.staging_buffer;
    ctrl->owner_lane = lane;
    ctrl->owner_band = band;
    ctrl->owner_rank = plan->local_rank;
    ctrl->degree = plan->degree;
    ctrl->peer_count = plan->peer_count;
    ctrl->all_peers_mask = plan->all_peers_mask;
    ctrl->min_max_inline = plan->min_max_inline;
    ctrl->dbrec_in_shm = dbrec_in_shm;
    ctrl->flags = (dbrec_in_shm != 0u ? SPARK_WEIGHTD_MESH_HYBRID_FLAG_DBREC_IN_SHM : 0u) |
        (weightd_mesh.bf_all_unique != 0u ? SPARK_WEIGHTD_MESH_HYBRID_FLAG_BF_UNIQUE : 0u);
    wm_hybrid_fill_peers(ctrl, plan);
    gen = weightd_mesh.hybrid_grant_gen + 1u;
    if (gen == 0u)
        gen = 1u;
    weightd_mesh.hybrid_grant_gen = gen;
    weightd_mesh.hybrid_owner_lane = lane;
    weightd_mesh.hybrid_owner_band = band;
    weightd_mesh.hybrid_active = 1u;
    __atomic_store_n(&ctrl->cpu_issued_seq,
        weightd_mesh.issued[band * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + plan->local_rank],
        __ATOMIC_RELEASE);
    __atomic_store_n(&ctrl->grant_gen, (uint64_t)gen, __ATOMIC_RELEASE);
    wm_full_barrier();
    __atomic_store_n(&ctrl->cpu_mode, 1u, __ATOMIC_SEQ_CST);
    wm_full_barrier();
}

static uint32_t wm_select_hybrid_candidate(void)
{
    uint32_t lane;
    uint32_t active_count = 0u;
    uint32_t active_lane = UINT32_MAX;
    uint32_t cfg_count = 0u;
    uint32_t cfg_lane = UINT32_MAX;
    for (lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++) {
        uint32_t dbr = 0u;
        uint32_t cap = wm_hybrid_lane_capable(lane, &dbr);
        if (weightd_mesh.hybrid_lane_capable[lane] != (uint8_t)cap) {
            weightd_mesh.hybrid_lane_capable[lane] = (uint8_t)cap;
            wm_advertise_lane(lane);
        }
        if (weightd_mesh.lane_activity[lane] != 0u) {
            active_count++;
            active_lane = lane;
        }
        if ((weightd_mesh.configured_lane_mask & (1u << lane)) != 0u &&
            weightd_mesh.lane_topology[lane].rank_count >= 2u) {
            cfg_count++;
            cfg_lane = lane;
        }
    }
    if (active_count == 1u)
        return active_lane;
    return (active_count == 0u && cfg_count == 1u) ? cfg_lane : UINT32_MAX;
}

static void wm_hybrid_refresh_locked(uint32_t preferred_band)
{
    uint32_t dbrec_in_shm = 0u;
    uint32_t candidate = wm_select_hybrid_candidate();
    uint32_t band;
    if (weightd_mesh.mesh_ready == 0u || weightd_mesh.hybrid_shm.base == 0 ||
        candidate == UINT32_MAX || wm_hybrid_lane_capable(candidate, &dbrec_in_shm) == 0u) {
        wm_hybrid_revoke_locked();
        return;
    }
    if (weightd_mesh.hybrid_deferred_count != 0u)
        return;
    band = (preferred_band < SPARK_WEIGHTD_MESH_BANDS && preferred_band / 2u == candidate)
        ? preferred_band : (2u * candidate);
    if (weightd_mesh.hybrid_active != 0u &&
        weightd_mesh.hybrid_owner_lane == candidate &&
        weightd_mesh.hybrid_owner_band == band) {
        wm_hybrid_update_credits();
        return;
    }
    wm_hybrid_grant_locked(candidate, band, dbrec_in_shm);
}

#endif
