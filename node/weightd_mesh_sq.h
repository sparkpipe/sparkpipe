#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_SQ_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_SQ_H

#include "weightd_mesh_slab.h"

static uint32_t wm_drain_cq_locked(uint64_t now_ns);
static void wm_hybrid_revoke_locked(void);
static void wm_hybrid_refresh_locked(uint32_t preferred_band);
static void wm_hybrid_update_credits(void);
static uint32_t wm_hybrid_poll_locked(uint64_t now_ns);
static uint32_t wm_doorbell_shippable(uint32_t index);

static void wm_send_queue_reset(uint32_t peer)
{
    SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[peer];
    queue->produced = 0u;
    queue->retired = 0u;
    queue->completed = 0u;
    queue->wr_issued = 0u;
    queue->wr_retired = 0u;
    queue->ring_word = 0u;
    queue->bf_offset = 0u;
    memset(queue->wr_id, 0xff, sizeof(queue->wr_id));
    memset(queue->wqe_bbs, 1, sizeof(queue->wqe_bbs));
}

static uint32_t wm_inline_limit(uint32_t requested, uint32_t depth)
{
    uint32_t limit = requested > SPARK_WEIGHTD_MESH_INLINE_MAX_BYTES
        ? SPARK_WEIGHTD_MESH_INLINE_MAX_BYTES : requested;
    uint32_t max_bbs = depth / 4u;
    uint32_t max_by_depth;
    if (max_bbs > 15u)
        max_bbs = 15u;
    max_by_depth = max_bbs != 0u ? max_bbs * 64u - 36u : SPARK_WEIGHTD_MESH_INLINE_BYTES;
    if (limit > max_by_depth)
        limit = max_by_depth;
    return limit >= SPARK_WEIGHTD_MESH_INLINE_BYTES ? limit : SPARK_WEIGHTD_MESH_INLINE_BYTES;
}

static uint32_t wm_sq_view_valid(const struct mlx5dv_qp *view)
{
    if (view->sq.stride != 64u || view->sq.wqe_cnt < SPARK_WEIGHTD_MESH_SEND_CAPACITY)
        return 0u;
    if (view->sq.wqe_cnt > SPARK_WEIGHTD_MESH_SQ_SLOTS)
        return 0u;
    if ((view->sq.wqe_cnt & (view->sq.wqe_cnt - 1u)) != 0u)
        return 0u;
    return (view->bf.reg != 0 && view->dbrec != 0) ? 1u : 0u;
}

static SparkStatus wm_send_queue_init(
    uint32_t peer, struct ibv_qp *qp, uint32_t completion_queue, uint32_t max_inline)
{
    SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[peer];
    struct mlx5dv_qp view;
    struct mlx5dv_obj object;
    memset(&view, 0, sizeof(view));
    memset(&object, 0, sizeof(object));
    object.qp.in = qp;
    object.qp.out = &view;
    if (mlx5dv_init_obj(&object, MLX5DV_OBJ_QP) != 0 || wm_sq_view_valid(&view) == 0u) {
        fprintf(stderr, "WD-MESH-DIRECT-SQ-FAIL peer=%u errno=%d stride=%u wqe_cnt=%u bf=%p\n",
            peer, errno, view.sq.stride, view.sq.wqe_cnt, view.bf.reg);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    queue->buffer = (uint8_t *)view.sq.buf;
    queue->record = (volatile uint32_t *)view.dbrec;
    queue->doorbell = (volatile uint64_t *)view.bf.reg;
    queue->depth = view.sq.wqe_cnt;
    queue->mask = view.sq.wqe_cnt - 1u;
    queue->qpn = qp->qp_num;
    queue->completion_queue = completion_queue;
    queue->combining_bytes = view.bf.size;
    queue->max_inline = wm_inline_limit(max_inline, view.sq.wqe_cnt);
    queue->sq_shm_off = wm_shm_offset(view.sq.buf, (size_t)view.sq.wqe_cnt * 64u);
    queue->dbrec_shm_off = wm_shm_offset((const void *)view.dbrec, 8u);
    wm_send_queue_reset(peer);
    wm_rebuild_fast_maps();
    fprintf(stderr,
        "WD-MESH-DIRECT-SQ peer=%u qpn=%u wqe_cnt=%u doorbell=%p bf_size=%u "
        "max_inline=%u bf_unique=%u sq_shm=%u dbrec_shm=%u\n",
        peer, queue->qpn, view.sq.wqe_cnt, view.bf.reg, view.bf.size,
        queue->max_inline, weightd_mesh.bf_all_unique,
        queue->sq_shm_off != SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE ? 1u : 0u,
        queue->dbrec_shm_off != SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE ? 1u : 0u);
    return SPARK_STATUS_OK;
}

static uint32_t wm_cq_view_valid(const struct mlx5dv_cq *view)
{
    if (view->cqe_cnt == 0u || (view->cqe_cnt & (view->cqe_cnt - 1u)) != 0u)
        return 0u;
    if (view->cqe_size != 64u && view->cqe_size != 128u)
        return 0u;
    return view->dbrec != 0 ? 1u : 0u;
}

static SparkStatus wm_cq_init(uint32_t which, struct ibv_cq *cq)
{
    SparkWeightdMeshCompletionQueue *queue = &weightd_mesh.completion_queues[which];
    struct mlx5dv_cq view;
    struct mlx5dv_obj object;
    memset(&view, 0, sizeof(view));
    memset(&object, 0, sizeof(object));
    object.cq.in = cq;
    object.cq.out = &view;
    if (mlx5dv_init_obj(&object, MLX5DV_OBJ_CQ) != 0 || wm_cq_view_valid(&view) == 0u) {
        fprintf(stderr, "WD-MESH-DIRECT-CQ-FAIL which=%u errno=%d cqe_cnt=%u cqe_size=%u\n",
            which, errno, view.cqe_cnt, view.cqe_size);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    queue->buffer = (uint8_t *)view.buf;
    queue->record = (volatile uint32_t *)view.dbrec;
    queue->count = view.cqe_cnt;
    queue->size = view.cqe_size;
    queue->consumed = 0u;
    return SPARK_STATUS_OK;
}

static uint32_t wm_sq_free(const SparkWeightdMeshSendQueue *queue)
{
    uint32_t inflight = queue->produced - queue->retired;
    return inflight < queue->depth ? queue->depth - inflight : 0u;
}

static SparkStatus wm_sq_ensure_room(uint32_t peer, uint32_t needed)
{
    SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[peer];
    uint64_t deadline;
    uint32_t repair_needed = 0u;
    uint32_t polls = 0u;
    if (queue->buffer == 0 || needed == 0u || needed > queue->depth)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (wm_sq_free(queue) >= needed)
        return SPARK_STATUS_OK;
    weightd_mesh.stat_sq_full_waits++;
    deadline = SparkMonotonicNs() + weightd_mesh_sq_wait_ns;
    for (;;) {
        uint64_t now = SparkMonotonicNs();
        repair_needed |= wm_drain_cq_locked(now);
        if (wm_sq_free(queue) >= needed) {
            if (repair_needed != 0u)
                __atomic_store_n(&weightd_mesh.repair_pending, 1u, __ATOMIC_RELEASE);
            return SPARK_STATUS_OK;
        }
        polls++;
        if (polls >= SPARK_WEIGHTD_MESH_SQ_WAIT_POLLS && now >= deadline)
            break;
        wm_cpu_relax();
    }
    if (repair_needed != 0u)
        __atomic_store_n(&weightd_mesh.repair_pending, 1u, __ATOMIC_RELEASE);
    SPARK_FAIL(SPARK_STATUS_BUSY);
}

static uint32_t wm_sq_wqe_bbs(
    const SparkWeightdMeshSendQueue *queue, uint32_t length, uint32_t has_inline_word)
{
    uint32_t max_inline = queue->max_inline != 0u
        ? queue->max_inline : SPARK_WEIGHTD_MESH_INLINE_BYTES;
    uint32_t inline_len = has_inline_word != 0u ? (uint32_t)sizeof(uint64_t) : length;
    uint8_t ds = (has_inline_word != 0u || (length != 0u && length <= max_inline))
        ? (uint8_t)((36u + inline_len + 15u) >> 4u) : 3u;
    return (uint32_t)((ds + 3u) >> 2u);
}

static void wm_sq_copy_inline(
    SparkWeightdMeshSendQueue *queue, uint32_t index, const void *src, uint32_t len)
{
    uint32_t sq_bytes = queue->depth * 64u;
    uint32_t dst_off = index * 64u + 36u;
    uint32_t tail_room = sq_bytes - dst_off;
    if (len <= tail_room) {
        memcpy(queue->buffer + dst_off, src, len);
        return;
    }
    memcpy(queue->buffer + dst_off, src, tail_room);
    memcpy(queue->buffer, (const uint8_t *)src + tail_room, len - tail_room);
}

static const void *wm_sq_inline_src(
    const WmSqOp *op, const uint64_t *inline_word, uint32_t max_inline)
{
    if (inline_word != 0)
        return (const void *)inline_word;
    if (op->length != 0u && op->length <= max_inline && op->local_addr != 0u)
        return (const void *)(uintptr_t)op->local_addr;
    return 0;
}

static SparkStatus wm_sq_write(const WmSqOp *op, const uint64_t *inline_word)
{
    SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[op->peer];
    uint32_t max_inline = queue->max_inline != 0u
        ? queue->max_inline : SPARK_WEIGHTD_MESH_INLINE_BYTES;
    const void *inline_src = wm_sq_inline_src(op, inline_word, max_inline);
    uint32_t inline_len = inline_word != 0 ? (uint32_t)sizeof(*inline_word) : op->length;
    uint8_t ds = inline_src != 0 ? (uint8_t)((36u + inline_len + 15u) >> 4u) : 3u;
    uint32_t num_bb = (uint32_t)((ds + 3u) >> 2u);
    uint32_t index;
    struct mlx5_wqe_ctrl_seg *control;
    struct mlx5_wqe_raddr_seg *remote;
    if (queue->buffer == 0 || wm_sq_free(queue) < num_bb) {
        SparkStatus room = wm_sq_ensure_room(op->peer, num_bb);
        if (room != SPARK_STATUS_OK)
            return room;
    }
    index = queue->produced & queue->mask;
    control = (struct mlx5_wqe_ctrl_seg *)(queue->buffer + (uint64_t)index * 64u);
    remote = (struct mlx5_wqe_raddr_seg *)(control + 1);
    control->dci_stream_channel_id = 0u;
    mlx5dv_set_ctrl_seg(control, (uint16_t)queue->produced, MLX5_OPCODE_RDMA_WRITE, 0u,
        queue->qpn, op->signaled != 0u ? MLX5_WQE_CTRL_CQ_UPDATE : 0u, ds, 0u, 0u);
    remote->raddr = htobe64(weightd_mesh.qp_info[op->peer].remote_addr + op->remote_offset);
    remote->rkey = htobe32(weightd_mesh.qp_info[op->peer].rkey);
    remote->reserved = 0u;
    if (inline_src != 0) {
        struct mlx5_wqe_inl_data_seg *seg = (struct mlx5_wqe_inl_data_seg *)(remote + 1);
        seg->byte_count = htobe32(inline_len | MLX5_INLINE_SEG);
        wm_sq_copy_inline(queue, index, inline_src, inline_len);
    } else {
        mlx5dv_set_data_seg((struct mlx5_wqe_data_seg *)(remote + 1),
            op->length, op->lkey, (uintptr_t)op->local_addr);
    }
    queue->wr_id[index] = op->wr_id;
    queue->wqe_bbs[index] = (uint8_t)num_bb;
    memcpy(&queue->ring_word, control, sizeof(queue->ring_word));
    queue->produced += num_bb;
    return SPARK_STATUS_OK;
}

static uint32_t wm_doorbell_used(
    volatile uint64_t *const *written, uint32_t used, volatile uint64_t *cand)
{
    uint32_t k;
    for (k = 0u; k < used; k++) {
        if (written[k] == cand)
            return 1u;
    }
    return 0u;
}

static void wm_sq_ring_shared_bf(const uint8_t *order, uint32_t count)
{
    volatile uint64_t *written[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t used = 0u;
    uint32_t i;
    for (i = 0u; i < count; i++) {
        SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[order[i]];
        volatile uint64_t *db = queue->doorbell;
        if (queue->combining_bytes != 0u) {
            if (wm_doorbell_used(written, used, db) != 0u)
                db = (volatile uint64_t *)((volatile uint8_t *)queue->doorbell +
                    queue->combining_bytes);
            if (wm_doorbell_used(written, used, db) != 0u) {
                wm_store_barrier();
                weightd_mesh.timing.ring_barriers++;
                used = 0u;
                db = queue->doorbell;
            }
            written[used++] = db;
        }
        *db = queue->ring_word;
    }
    wm_store_barrier();
}

static void wm_sq_ring_order(const uint8_t *order, uint32_t count)
{
    uint32_t i;
    weightd_mesh.ring_count = count;
    if (count == 0u)
        return;
    wm_dma_store_barrier();
    for (i = 0u; i < count; i++) {
        uint32_t peer = order[i];
        weightd_mesh.ring_order[i] = (uint8_t)peer;
        weightd_mesh.send_queues[peer].record[MLX5_SND_DBR] =
            htobe32(weightd_mesh.send_queues[peer].produced & 0xffffu);
    }
    wm_store_barrier();
    if (weightd_mesh.bf_all_unique != 0u) {
        for (i = 0u; i < count; i++) {
            SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[order[i]];
            volatile uint64_t *db =
                (volatile uint64_t *)((volatile uint8_t *)queue->doorbell + queue->bf_offset);
            *db = queue->ring_word;
            queue->bf_offset ^= queue->combining_bytes;
        }
        wm_store_barrier();
        return;
    }
    wm_sq_ring_shared_bf(order, count);
}

static void wm_sq_ring(uint32_t peers)
{
    uint8_t order[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t peer;
    uint32_t count = 0u;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        if ((peers & (1u << peer)) != 0u)
            order[count++] = (uint8_t)peer;
    }
    wm_sq_ring_order(order, count);
}

static int32_t wm_cqe_status(uint8_t syndrome)
{
    switch (syndrome) {
    case MLX5_CQE_SYNDROME_WR_FLUSH_ERR: return IBV_WC_WR_FLUSH_ERR;
    case MLX5_CQE_SYNDROME_LOCAL_LENGTH_ERR: return IBV_WC_LOC_LEN_ERR;
    case MLX5_CQE_SYNDROME_LOCAL_QP_OP_ERR: return IBV_WC_LOC_QP_OP_ERR;
    case MLX5_CQE_SYNDROME_LOCAL_PROT_ERR: return IBV_WC_LOC_PROT_ERR;
    case MLX5_CQE_SYNDROME_REMOTE_ACCESS_ERR: return IBV_WC_REM_ACCESS_ERR;
    case MLX5_CQE_SYNDROME_REMOTE_OP_ERR: return IBV_WC_REM_OP_ERR;
    case MLX5_CQE_SYNDROME_TRANSPORT_RETRY_EXC_ERR: return IBV_WC_RETRY_EXC_ERR;
    case MLX5_CQE_SYNDROME_RNR_RETRY_EXC_ERR: return IBV_WC_RNR_RETRY_EXC_ERR;
    default: return IBV_WC_GENERAL_ERR;
    }
}

static uint32_t wm_peer_matches_qpn(uint32_t peer, uint32_t which, uint32_t qpn)
{
    if (weightd_mesh.send_qps[peer] == 0)
        return 0u;
    if (weightd_mesh.send_queues[peer].qpn != qpn)
        return 0u;
    return weightd_mesh.send_queues[peer].completion_queue == which ? 1u : 0u;
}

static uint32_t wm_peer_by_qpn(uint32_t which, uint32_t qpn)
{
    uint32_t peer = weightd_mesh.qpn_map[which][qpn & (SPARK_WEIGHTD_MESH_QPN_MAP_SIZE - 1u)];
    if (peer < SPARK_WEIGHTD_MESH_PEERS && wm_peer_matches_qpn(peer, which, qpn) != 0u)
        return peer;
    if (peer == SPARK_WEIGHTD_MESH_QPN_MAP_EMPTY)
        return SPARK_WEIGHTD_MESH_PEERS;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        if (wm_peer_matches_qpn(peer, which, qpn) != 0u)
            return peer;
    }
    return SPARK_WEIGHTD_MESH_PEERS;
}

static SparkStatus wm_qp_to_rtr(
    struct ibv_qp *qp, uint32_t remote_qpn, uint16_t dlid, const uint8_t *dgid, uint32_t sgid_idx)
{
    struct ibv_qp_attr attr;
    int32_t flags = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = remote_qpn;
    attr.rq_psn = 0;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.dlid = dlid;
    attr.ah_attr.port_num = 1;
    memcpy(attr.ah_attr.grh.dgid.raw, dgid, sizeof(attr.ah_attr.grh.dgid.raw));
    attr.ah_attr.grh.sgid_index = (uint8_t)sgid_idx;
    attr.ah_attr.grh.hop_limit = 1;
    attr.ah_attr.grh.traffic_class = (uint8_t)weightd_mesh.traffic_class;
    return ibv_modify_qp(qp, &attr, flags) == 0
        ? SPARK_STATUS_OK : SPARK_STATUS_DRIVER_LOAD_ERROR;
}

static SparkStatus wm_transition_qp(
    struct ibv_qp *qp, uint32_t remote_qpn, uint16_t dlid, const uint8_t *dgid, uint32_t sgid_idx)
{
    struct ibv_qp_attr attr;
    int32_t flags;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RESET;
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE) != 0)
        return SPARK_STATUS_PENDING;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_LOCAL_WRITE;
    flags = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    if (ibv_modify_qp(qp, &attr, flags) != 0)
        return SPARK_STATUS_IO_ERROR;
    if (wm_qp_to_rtr(qp, remote_qpn, dlid, dgid, sgid_idx) != SPARK_STATUS_OK)
        return SPARK_STATUS_BUSY;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = 0;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.max_rd_atomic = 1;
    flags = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
        IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(qp, &attr, flags) != 0)
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    return SPARK_STATUS_OK;
}

static SparkStatus wm_transition_qp_stage(
    struct ibv_qp *qp, const SparkWeightdMeshQpInfo *dst, uint32_t sgid_idx, const char **stage)
{
    SparkStatus st = wm_transition_qp(qp, dst->remote_qpn, dst->lid, dst->gid, sgid_idx);
    if (st == SPARK_STATUS_OK)
        return SPARK_STATUS_OK;
    if (st == SPARK_STATUS_PENDING)
        *stage = "RESET";
    else if (st == SPARK_STATUS_IO_ERROR)
        *stage = "INIT";
    else if (st == SPARK_STATUS_BUSY)
        *stage = "RTR";
    else
        *stage = "RTS";
    return SPARK_STATUS_DRIVER_LOAD_ERROR;
}

static void wm_wire_acquire(void)
{
    if (SparkWeightdMeshPollingThread != 0u) {
        while (__atomic_load_n(&SparkWeightdMeshWireWaiters, __ATOMIC_ACQUIRE) != 0u)
            wm_cpu_relax();
        pthread_mutex_lock(&SparkWeightdMeshWireLock);
        return;
    }
    __atomic_add_fetch(&SparkWeightdMeshWireWaiters, 1u, __ATOMIC_ACQ_REL);
    pthread_mutex_lock(&SparkWeightdMeshWireLock);
    __atomic_sub_fetch(&SparkWeightdMeshWireWaiters, 1u, __ATOMIC_ACQ_REL);
}

static void wm_wake(void)
{
    weightd_mesh.work_ns = SparkMonotonicNs();
    if (SparkWeightdMeshPollingThread == 0u)
        pthread_cond_broadcast(&SparkWeightdMeshActivityCondition);
}

static void wm_advertise_lane(uint32_t lane)
{
    SparkWeightdMeshWaitRequest *requests;
    uint32_t index;
    uint32_t end;
    uint64_t caps;
    if (weightd_mesh.recv_buffer == 0 || lane >= SPARK_WEIGHTD_MESH_MAX_LANES)
        return;
    caps = (uint64_t)SPARK_WEIGHTD_MESH_CAPABILITIES;
    if (weightd_mesh.pair_protection_domain != 0 && weightd_mesh.second_rail == 0u)
        caps |= (uint64_t)SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK;
    if (weightd_mesh.hybrid_lane_capable[lane] != 0u)
        caps |= (uint64_t)SPARK_WEIGHTD_MESH_CAPABILITY_HYBRID_SQ;
    requests = (SparkWeightdMeshWaitRequest *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_WAIT_OFFSET);
    end = 2u * (lane + 1u) * SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    for (index = 2u * lane * SPARK_WEIGHTD_MESH_RANKS_PER_BAND; index < end; index++)
        __atomic_store_n(&requests[index].capabilities, caps, __ATOMIC_RELEASE);
}

static void wm_lane_busy_locked(uint32_t lane, uint32_t reason, uint32_t index)
{
    static const char *const names[] = {
        "", "activity", "rpc", "buffer", "pending", "wait", "doorbell"
    };
    if (weightd_mesh.lane_busy_logged[lane] == reason)
        return;
    weightd_mesh.lane_busy_logged[lane] = reason;
    fprintf(stderr, "WD-LANE-BUSY rank=%u lane=%u reason=%s index=%u\n",
        weightd_mesh.local_rank, lane, names[reason], index);
}

static void wm_reset_lane_cell(uint32_t index, uint32_t *failed, uint32_t *stale)
{
    uint32_t band = index / SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t rank = index % SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t alternate;
    SparkWeightdMeshWaitRequest *req =
        (SparkWeightdMeshWaitRequest *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_WAIT_OFFSET + index * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
    if (wm_cell_failed(index) != 0u)
        (*failed)++;
    for (alternate = 0u; alternate < 2u; alternate++) {
        volatile uint64_t *entry = wm_doorbell_at(index, alternate);
        if (__atomic_load_n(&entry[0], __ATOMIC_ACQUIRE) > weightd_mesh.issued[index])
            (*stale)++;
        __atomic_store_n(&entry[0], 0u, __ATOMIC_RELEASE);
        entry[1] = 0u;
        entry[2] = 0u;
        entry[3] = 0u;
    }
    __atomic_store_n((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, rank)), 0u, __ATOMIC_RELEASE);
    memset(req, 0, SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
    memset(&weightd_mesh.transfers[2u * index], 0, 2u * sizeof(weightd_mesh.transfers[0]));
    weightd_mesh.issued[index] = 0u;
    weightd_mesh.doorbell_posted[index] = 0u;
    weightd_mesh.doorbell_stuck[index] = 0u;
    weightd_mesh.doorbell_seen_seq[index] = 0u;
    weightd_mesh.doorbell_seen_ns[index] = 0u;
    weightd_mesh.doorbell_logged_ns[index] = 0u;
    weightd_mesh.wait_seen[index] = 0u;
    weightd_mesh.wait_terminal[index] = 0u;
    weightd_mesh.wait_started[index] = 0u;
    memset(&weightd_mesh.publish_seq[2u * index], 0, 2u * sizeof(weightd_mesh.publish_seq[0]));
    memset(&weightd_mesh.publish_ns[2u * index], 0, 2u * sizeof(weightd_mesh.publish_ns[0]));
    memset(&weightd_mesh.post_ns[2u * index], 0, 2u * sizeof(weightd_mesh.post_ns[0]));
    weightd_mesh.arrived[index] = 0u;
    weightd_mesh.arrival_ns[index] = 0u;
    weightd_mesh.previous_arrival_ns[index] = 0u;
    weightd_mesh.last_peer[index] = 0u;
}

static void wm_lane_reset_locked(uint32_t lane)
{
    uint32_t index;
    uint32_t end = 2u * (lane + 1u) * SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    uint32_t failed = 0u;
    uint32_t stale = 0u;
    uint32_t d;
    uint32_t kept = 0u;
    for (index = 2u * lane * SPARK_WEIGHTD_MESH_RANKS_PER_BAND; index < end; index++)
        wm_reset_lane_cell(index, &failed, &stale);
    if (weightd_mesh.hybrid_owner_lane == lane) {
        SparkWeightdMeshHybridCtrl *ctrl = wm_hybrid_ctrl_ptr();
        if (ctrl != 0) {
            memset(ctrl->trigger, 0, sizeof(ctrl->trigger));
            __atomic_store_n(&ctrl->cpu_issued_seq, 0u, __ATOMIC_RELEASE);
            ctrl->owner_band = UINT32_MAX;
        }
    }
    for (d = 0u; d < weightd_mesh.hybrid_deferred_count; d++) {
        if (weightd_mesh.hybrid_deferred[d].lane != lane) {
            if (kept != d)
                weightd_mesh.hybrid_deferred[kept] = weightd_mesh.hybrid_deferred[d];
            kept++;
        }
    }
    weightd_mesh.hybrid_deferred_count = kept;
    weightd_mesh.stat_lane_resets++;
    fprintf(stderr,
        "WD-LANE-RESET rank=%u lane=%u bands=%u,%u failed_cells=%u stale_doorbells=%u\n",
        weightd_mesh.local_rank, lane, 2u * lane, 2u * lane + 1u, failed, stale);
}

static uint32_t wm_lane_cell_busy_reason(uint32_t index)
{
    const SparkWeightdMeshWaitRequest *req =
        (const SparkWeightdMeshWaitRequest *)((const uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_WAIT_OFFSET + index * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
    if (wm_cell_pending(index) != 0u)
        return SPARK_WEIGHTD_MESH_LANE_BUSY_PENDING;
    if (__atomic_load_n(&req->request_id, __ATOMIC_ACQUIRE) > weightd_mesh.wait_terminal[index])
        return SPARK_WEIGHTD_MESH_LANE_BUSY_WAIT;
    if (wm_doorbell_shippable(index) != 0u)
        return SPARK_WEIGHTD_MESH_LANE_BUSY_DOORBELL;
    return 0u;
}

static uint32_t wm_lane_check_locked(uint32_t lane, uint32_t *where)
{
    uint32_t rank;
    uint32_t index;
    uint32_t end = 2u * (lane + 1u) * SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    *where = 0u;
    if (weightd_mesh.lane_activity[lane] != 0u)
        return SPARK_WEIGHTD_MESH_LANE_BUSY_ACTIVITY;
    for (rank = 0u; rank < SPARK_WEIGHTD_MESH_PEERS; rank++) {
        if (weightd_mesh.rpc_pending[rank] != 0u) {
            *where = rank;
            return SPARK_WEIGHTD_MESH_LANE_BUSY_RPC;
        }
    }
    if (weightd_mesh.recv_buffer == 0)
        return SPARK_WEIGHTD_MESH_LANE_BUSY_BUFFER;
    for (index = 2u * lane * SPARK_WEIGHTD_MESH_RANKS_PER_BAND; index < end; index++) {
        uint32_t reason = wm_lane_cell_busy_reason(index);
        *where = index;
        if (reason != 0u)
            return reason;
    }
    return 0u;
}

#endif
