#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_SQ_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_SQ_H
#include "sparkpipe/spark_dry.h"
#include "weightd_mesh_slab.h"

static uint32_t wm_drain_cq_locked(uint64_t now_ns);
static void wm_hybrid_revoke_locked(void);
static void wm_hybrid_refresh_locked(uint32_t preferred_band);
static void wm_hybrid_update_credits(void);
static uint32_t wm_hybrid_poll_locked(uint64_t now_ns);
static uint32_t wm_doorbell_shippable(uint32_t index);

static void wm_send_queue_reset(uint32_t peer)
{
    SparkWeightdMeshSendQueue *q = WM_SQ(peer);
    q->produced = q->retired = q->completed = q->wr_issued = q->wr_retired = q->bf_offset = 0u;
    q->ring_word = 0u;
    memset(q->wr_id, 0xff, sizeof q->wr_id);
    memset(q->wqe_bbs, 1, sizeof q->wqe_bbs);
}

static uint32_t wm_inline_limit(uint32_t req, uint32_t depth)
{
    uint32_t lim = req > SPARK_WEIGHTD_MESH_INLINE_MAX_BYTES ? SPARK_WEIGHTD_MESH_INLINE_MAX_BYTES : req;
    uint32_t mb = depth / 4u > 15u ? 15u : depth / 4u;
    uint32_t md = mb ? mb * 64u - 36u : SPARK_WEIGHTD_MESH_INLINE_BYTES;
    if (lim > md)
        lim = md;
    return lim >= SPARK_WEIGHTD_MESH_INLINE_BYTES ? lim : SPARK_WEIGHTD_MESH_INLINE_BYTES;
}

static SparkStatus wm_send_queue_init(uint32_t peer, struct ibv_qp *qp, uint32_t cq_idx, uint32_t max_inl)
{
    SparkWeightdMeshSendQueue *q = WM_SQ(peer);
    struct mlx5dv_qp v = {0};
    struct mlx5dv_obj obj = {.qp = {.in = qp, .out = &v}};
    int32_t rc = mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP);
    uint32_t cnt = v.sq.wqe_cnt;
    uint32_t ok = !rc && v.sq.stride == 64u && cnt >= SPARK_WEIGHTD_MESH_SEND_CAPACITY;
    if (!ok || cnt > SPARK_WEIGHTD_MESH_SQ_SLOTS || (cnt & (cnt - 1u)) || !v.bf.reg)
        ok = 0u;
    if (!ok || !v.dbrec) {
        SP_ERR("WD-MESH-DIRECT-SQ-FAIL peer=%u errno=%d stride=%u wqe_cnt=%u bf=%p\n",
            peer, errno, v.sq.stride, cnt, v.bf.reg);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    q->buffer = (uint8_t *)v.sq.buf;
    q->record = (volatile uint32_t *)v.dbrec;
    q->doorbell = (volatile uint64_t *)v.bf.reg;
    q->depth = cnt;
    q->mask = cnt - 1u;
    q->qpn = qp->qp_num;
    q->completion_queue = cq_idx;
    q->combining_bytes = v.bf.size;
    q->max_inline = wm_inline_limit(max_inl, cnt);
    q->sq_shm_off = wm_shm_offset(v.sq.buf, (size_t)cnt * 64u);
    q->dbrec_shm_off = SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE;
#ifndef SPARK_WEIGHTD_MESH_DIR
    if (q->sq_shm_off == SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE && weightd_mesh.hybrid_shm.base)
        q->sq_shm_off = wm_shm_offset(wm_shm_slab_alloc(
            &weightd_mesh.hybrid_shm, (size_t)cnt * 64u, weightd_mesh.hybrid_shm.page_size), (size_t)cnt * 64u);
#endif
    wm_send_queue_reset(peer);
    wm_rebuild_fast_maps();
    SP_ERR("WD-MESH-DIRECT-SQ peer=%u qpn=%u wqe_cnt=%u doorbell=%p bf_size=%u "
        "max_inline=%u bf_unique=%u sq_shm=%u dbrec_shm=%u\n",
        peer, q->qpn, cnt, v.bf.reg, v.bf.size, q->max_inline, weightd_mesh.bf_all_unique,
        q->sq_shm_off != SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE, 0u);
    return SPARK_STATUS_OK;
}

static SparkStatus wm_cq_init(uint32_t which, struct ibv_cq *cq)
{
    SparkWeightdMeshCompletionQueue *q = &weightd_mesh.completion_queues[which];
    struct mlx5dv_cq v = {0};
    struct mlx5dv_obj obj = {.cq = {.in = cq, .out = &v}};
    int32_t rc = mlx5dv_init_obj(&obj, MLX5DV_OBJ_CQ);
    uint32_t ok = !rc && v.cqe_cnt && !(v.cqe_cnt & (v.cqe_cnt - 1u)) && v.dbrec;
    if (!ok || (v.cqe_size != 64u && v.cqe_size != 128u)) {
        SP_ERR("WD-MESH-DIRECT-CQ-FAIL which=%u errno=%d cqe_cnt=%u cqe_size=%u\n",
            which, errno, v.cqe_cnt, v.cqe_size);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    *q = (SparkWeightdMeshCompletionQueue){(uint8_t *)v.buf, (volatile uint32_t *)v.dbrec, v.cqe_cnt, v.cqe_size, 0u};
    return SPARK_STATUS_OK;
}

static uint32_t wm_sq_free(const SparkWeightdMeshSendQueue *q)
{
    uint32_t inf = q->produced - q->retired;
    return inf < q->depth ? q->depth - inf : 0u;
}

static SparkStatus wm_sq_ensure_room(uint32_t peer, uint32_t needed)
{
    SparkWeightdMeshSendQueue *q = WM_SQ(peer);
    if (!q->buffer || !needed || needed > q->depth)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (wm_sq_free(q) >= needed)
        return SPARK_STATUS_OK;
    weightd_mesh.stat_sq_full_waits++;
    uint64_t dl = WM_NOW + weightd_mesh_sq_wait_ns;
    uint32_t rep = 0u, polls = 0u;
    for (;;) {
        uint64_t now = WM_NOW;
        rep |= wm_drain_cq_locked(now);
        if (wm_sq_free(q) >= needed || (++polls >= SPARK_WEIGHTD_MESH_SQ_WAIT_POLLS && now >= dl))
            break;
        wm_cpu_relax();
    }
    if (rep)
        SP_AS(&weightd_mesh.repair_pending, 1u);
    if (wm_sq_free(q) >= needed)
        return SPARK_STATUS_OK;
    SPARK_FAIL(SPARK_STATUS_BUSY);
}

static uint32_t wm_sq_wqe_bbs(const SparkWeightdMeshSendQueue *q, uint32_t len, uint32_t has_w)
{
    uint32_t mi = q->max_inline ? q->max_inline : SPARK_WEIGHTD_MESH_INLINE_BYTES;
    uint32_t il = has_w ? 8u : len;
    uint8_t ds = (has_w || (len && len <= mi)) ? (uint8_t)((36u + il + 15u) >> 4u) : 3u;
    return (uint32_t)((ds + 3u) >> 2u);
}

static void wm_sq_copy_inline(SparkWeightdMeshSendQueue *q, uint32_t idx, const void *src, uint32_t len)
{
    wm_ring_write(q->buffer, (size_t)q->depth * 64u, (size_t)idx * 64u + 36u, src, len);
}

static SparkStatus wm_sq_write(const WmSqOp *op, const uint64_t *inl_w)
{
    SparkWeightdMeshSendQueue *q = WM_SQ(op->peer);
    uint32_t mi = q->max_inline ? q->max_inline : SPARK_WEIGHTD_MESH_INLINE_BYTES;
    const void *isrc = inl_w;
    if (!isrc && op->length && op->length <= mi)
        isrc = (const void *)(uintptr_t)op->local_addr;
    uint32_t ilen = inl_w ? (uint32_t)sizeof *inl_w : op->length;
    uint8_t ds = isrc ? (uint8_t)((36u + ilen + 15u) >> 4u) : 3u;
    uint32_t nbb = (uint32_t)((ds + 3u) >> 2u);
    if (!q->buffer || wm_sq_free(q) < nbb) {
        SparkStatus st = wm_sq_ensure_room(op->peer, nbb);
        if (st)
            return st;
    }
    uint32_t idx = q->produced & q->mask;
    struct mlx5_wqe_ctrl_seg *ctrl = (struct mlx5_wqe_ctrl_seg *)(q->buffer + (uint64_t)idx * 64u);
    struct mlx5_wqe_raddr_seg *rem = (struct mlx5_wqe_raddr_seg *)(ctrl + 1);
    ctrl->dci_stream_channel_id = 0u;
    mlx5dv_set_ctrl_seg(ctrl, (uint16_t)q->produced, MLX5_OPCODE_RDMA_WRITE, 0u,
        q->qpn, op->signaled ? MLX5_WQE_CTRL_CQ_UPDATE : 0u, ds, 0u, 0u);
    rem->raddr = htobe64(weightd_mesh.qp_info[op->peer].remote_addr + op->remote_offset);
    rem->rkey = htobe32(weightd_mesh.qp_info[op->peer].rkey);
    rem->reserved = 0u;
    if (isrc) {
        ((struct mlx5_wqe_inl_data_seg *)(rem + 1))->byte_count = htobe32(ilen | MLX5_INLINE_SEG);
        wm_sq_copy_inline(q, idx, isrc, ilen);
    } else {
        mlx5dv_set_data_seg((struct mlx5_wqe_data_seg *)(rem + 1), op->length, op->lkey, (uintptr_t)op->local_addr);
    }
    q->wr_id[idx] = op->wr_id;
    q->wqe_bbs[idx] = (uint8_t)nbb;
    memcpy(&q->ring_word, ctrl, sizeof q->ring_word);
    q->produced += nbb;
    return SPARK_STATUS_OK;
}

static uint32_t wm_doorbell_used(volatile uint64_t *const *w, uint32_t used, volatile uint64_t *c)
{
    SP_FOR(k, used)
        if (w[k] == c)
            return 1u;
    return 0u;
}

static void wm_sq_ring_shared_bf(const uint8_t *order, uint32_t count)
{
    volatile uint64_t *w[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t used = 0u;
    SP_FOR(i, count) {
        SparkWeightdMeshSendQueue *q = WM_SQ(order[i]);
        volatile uint64_t *db = q->doorbell;
        if (q->combining_bytes) {
            if (wm_doorbell_used(w, used, db))
                db = (volatile uint64_t *)((volatile uint8_t *)q->doorbell + q->combining_bytes);
            if (wm_doorbell_used(w, used, db)) {
                wm_store_barrier();
                weightd_mesh.timing.ring_barriers++;
                used = 0u;
                db = q->doorbell;
            }
            w[used++] = db;
        }
        *db = q->ring_word;
    }
    wm_store_barrier();
}

static void wm_sq_ring_order(const uint8_t *order, uint32_t count)
{
    weightd_mesh.ring_count = count;
    if (!count)
        return;
    wm_dma_store_barrier();
    SP_FOR(i, count) {
        uint32_t p = order[i];
        weightd_mesh.ring_order[i] = (uint8_t)p;
        WM_SQ(p)->record[MLX5_SND_DBR] = htobe32(WM_SQ(p)->produced & 0xffffu);
    }
    wm_store_barrier();
    if (!weightd_mesh.bf_all_unique) {
        wm_sq_ring_shared_bf(order, count);
        return;
    }
    SP_FOR(i, count) {
        SparkWeightdMeshSendQueue *q = WM_SQ(order[i]);
        *(volatile uint64_t *)((volatile uint8_t *)q->doorbell + q->bf_offset) = q->ring_word;
        q->bf_offset ^= q->combining_bytes;
    }
    wm_store_barrier();
}

static void wm_sq_ring(uint32_t peers)
{
    uint8_t ord[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t n = 0u;
    SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS)
        if (peers & (1u << p))
            ord[n++] = (uint8_t)p;
    wm_sq_ring_order(ord, n);
}

static int32_t wm_cqe_status(uint8_t syn)
{
    switch (syn) {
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

static uint32_t wm_peer_by_qpn(uint32_t which, uint32_t qpn)
{
    uint32_t p = weightd_mesh.qpn_map[which][qpn & (SPARK_WEIGHTD_MESH_QPN_MAP_SIZE - 1u)];
    if (p < SPARK_WEIGHTD_MESH_PEERS && weightd_mesh.send_qps[p] &&
        WM_SQ(p)->qpn == qpn && WM_SQ(p)->completion_queue == which)
        return p;
    if (p == SPARK_WEIGHTD_MESH_QPN_MAP_EMPTY)
        return SPARK_WEIGHTD_MESH_PEERS;
    SP_FOR(i, SPARK_WEIGHTD_MESH_PEERS)
        if (weightd_mesh.send_qps[i] && WM_SQ(i)->qpn == qpn && WM_SQ(i)->completion_queue == which)
            return i;
    return SPARK_WEIGHTD_MESH_PEERS;
}

static SparkStatus wm_transition_qp_stage(
    struct ibv_qp *qp, const SparkWeightdMeshQpInfo *dst, uint32_t sgid_idx, const char **stage)
{
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_RESET};
    *stage = "RESET";
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE))
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_INIT, .port_num = 1,
        .qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_LOCAL_WRITE};
    *stage = "INIT";
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTR, .path_mtu = IBV_MTU_4096, .dest_qp_num = dst->remote_qpn,
        .max_dest_rd_atomic = 1, .min_rnr_timer = 12, .ah_attr = {.is_global = 1, .dlid = dst->lid, .port_num = 1,
            .grh = {.sgid_index = (uint8_t)sgid_idx, .hop_limit = 1,
                .traffic_class = (uint8_t)weightd_mesh.traffic_class}}};
    memcpy(a.ah_attr.grh.dgid.raw, dst->gid, sizeof a.ah_attr.grh.dgid.raw);
    *stage = "RTR";
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTS, .timeout = 14, .retry_cnt = 7, .rnr_retry = 7,
        .max_rd_atomic = 1};
    *stage = "RTS";
    return ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
        IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)
        ? SPARK_STATUS_DRIVER_LOAD_ERROR : SPARK_STATUS_OK;
}

static void wm_wire_acquire(void)
{
    if (SparkWeightdMeshPollingThread) {
        while (SP_AL(&SparkWeightdMeshWireWaiters))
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
    wm_cond_ready();
    weightd_mesh.work_ns = WM_NOW;
    if (!SparkWeightdMeshPollingThread)
        pthread_cond_broadcast(&SparkWeightdMeshActivityCondition);
}

static void wm_advertise_lane(uint32_t lane)
{
    if (!weightd_mesh.recv_buffer || lane >= SPARK_WEIGHTD_MESH_MAX_LANES)
        return;
    uint64_t caps = SPARK_WEIGHTD_MESH_CAPABILITIES;
    if (weightd_mesh.pair_protection_domain && !weightd_mesh.second_rail)
        caps |= SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK;
    if (weightd_mesh.hybrid_lane_capable[lane])
        caps |= SPARK_WEIGHTD_MESH_CAPABILITY_HYBRID_SQ;
    SparkWeightdMeshWaitRequest *reqs =
        (SparkWeightdMeshWaitRequest *)((uint8_t *)weightd_mesh.recv_buffer + SPARK_WEIGHTD_MESH_WAIT_OFFSET);
    uint32_t end = 2u * (lane + 1u) * SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    for (uint32_t i = 2u * lane * SPARK_WEIGHTD_MESH_RANKS_PER_BAND; i < end; i++)
        SP_AS(&reqs[i].capabilities, caps);
}

static void wm_lane_busy_locked(uint32_t lane, uint32_t reason, uint32_t index)
{
    static const char *const names[] = {"", "activity", "rpc", "buffer", "pending", "wait", "doorbell"};
    if (weightd_mesh.lane_busy_logged[lane] != reason) {
        weightd_mesh.lane_busy_logged[lane] = reason;
        SP_ERR("WD-LANE-BUSY rank=%u lane=%u reason=%s index=%u\n",
            weightd_mesh.local_rank, lane, names[reason], index);
    }
}

static void wm_reset_lane_cell(uint32_t idx, uint32_t *failed, uint32_t *stale)
{
    uint32_t b = idx / SPARK_WEIGHTD_MESH_RANKS_PER_BAND, r = idx % SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    SparkWeightdMeshWaitRequest *req = (SparkWeightdMeshWaitRequest *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_WAIT_OFFSET + idx * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
    *failed += wm_cell_failed(idx);
    SP_FOR(alt, 2u) {
        volatile uint64_t *e = wm_doorbell_at(idx, alt);
        *stale += SP_AL(&e[0]) > weightd_mesh.issued[idx];
        SP_AS(&e[0], 0u);
        SP_SRX(&e[1], 0u);
        SP_SRX(&e[2], 0u);
        SP_SRX(&e[3], 0u);
    }
    SP_AS((uint64_t *)((uint8_t *)weightd_mesh.recv_buffer + SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(b, r)), 0u);
    memset(req, 0, SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
    SP_FOR(k, 2u) {
        uint32_t ri = 2u * idx + k;
        *WM_TR(ri) = (SparkWeightdMeshTransfer){0};
        weightd_mesh.publish_seq[ri] = weightd_mesh.publish_ns[ri] = weightd_mesh.post_ns[ri] = 0u;
    }
    weightd_mesh.issued[idx] = weightd_mesh.doorbell_posted[idx] = weightd_mesh.doorbell_seen_seq[idx] = 0u;
    weightd_mesh.doorbell_seen_ns[idx] = weightd_mesh.doorbell_logged_ns[idx] = 0u;
    weightd_mesh.wait_seen[idx] = weightd_mesh.wait_terminal[idx] = weightd_mesh.wait_started[idx] = 0u;
    weightd_mesh.arrived[idx] = weightd_mesh.arrival_ns[idx] = weightd_mesh.previous_arrival_ns[idx] = 0u;
    weightd_mesh.doorbell_stuck[idx] = weightd_mesh.last_peer[idx] = 0u;
}

static void wm_lane_reset_locked(uint32_t lane)
{
    uint32_t end = 2u * (lane + 1u) * SPARK_WEIGHTD_MESH_RANKS_PER_BAND, failed = 0u, stale = 0u, kept = 0u;
    for (uint32_t i = 2u * lane * SPARK_WEIGHTD_MESH_RANKS_PER_BAND; i < end; i++)
        wm_reset_lane_cell(i, &failed, &stale);
    SparkWeightdMeshHybridCtrl *ctrl = weightd_mesh.hybrid_owner_lane == lane ? wm_hybrid_ctrl_ptr() : 0;
    if (ctrl) {
        WM_ZA(ctrl->trigger);
        SP_AS(&ctrl->cpu_issued_seq, 0u);
        ctrl->owner_band = UINT32_MAX;
    }
    SP_FOR(d, weightd_mesh.hybrid_deferred_count) {
        if (weightd_mesh.hybrid_deferred[d].lane != lane)
            weightd_mesh.hybrid_deferred[kept++] = weightd_mesh.hybrid_deferred[d];
    }
    weightd_mesh.hybrid_deferred_count = kept;
    weightd_mesh.stat_lane_resets++;
    SP_ERR("WD-LANE-RESET rank=%u lane=%u bands=%u,%u failed_cells=%u stale_doorbells=%u\n",
        weightd_mesh.local_rank, lane, 2u * lane, 2u * lane + 1u, failed, stale);
}

static uint32_t wm_lane_check_locked(uint32_t lane, uint32_t *where)
{
    *where = 0u;
    if (weightd_mesh.lane_activity[lane])
        return SPARK_WEIGHTD_MESH_LANE_BUSY_ACTIVITY;
    SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS)
        if (weightd_mesh.rpc_pending[p]) {
            *where = p;
            return SPARK_WEIGHTD_MESH_LANE_BUSY_RPC;
        }
    if (!weightd_mesh.recv_buffer)
        return SPARK_WEIGHTD_MESH_LANE_BUSY_BUFFER;
    uint32_t end = 2u * (lane + 1u) * SPARK_WEIGHTD_MESH_RANKS_PER_BAND;
    for (uint32_t i = 2u * lane * SPARK_WEIGHTD_MESH_RANKS_PER_BAND; i < end; i++) {
        const SparkWeightdMeshWaitRequest *r = (const SparkWeightdMeshWaitRequest *)(
            (const uint8_t *)weightd_mesh.recv_buffer + SPARK_WEIGHTD_MESH_WAIT_OFFSET +
            i * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
        *where = i;
        if (wm_cell_pending(i))
            return SPARK_WEIGHTD_MESH_LANE_BUSY_PENDING;
        if (SP_AL(&r->request_id) > weightd_mesh.wait_terminal[i])
            return SPARK_WEIGHTD_MESH_LANE_BUSY_WAIT;
        if (wm_doorbell_shippable(i))
            return SPARK_WEIGHTD_MESH_LANE_BUSY_DOORBELL;
    }
    return 0u;
}
#endif
