#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_INIT_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_INIT_H
#include "sparkpipe/spark_dry.h"
#include "weightd_mesh_wire.h"

static SparkStatus wm_open_pair(const SparkWeightdMeshPort *p)
{
    struct ibv_pd *pd = ibv_alloc_pd(p->context);
    struct ibv_cq *cq = pd ? ibv_create_cq(p->context, SPARK_WEIGHTD_MESH_CQ_ENTRIES, 0, 0, 0) : 0;
    weightd_mesh.pair_context = p->context;
    weightd_mesh.pair_sgid_index = p->sgid_index;
    weightd_mesh.pair_lid = p->lid;
    memcpy(weightd_mesh.pair_gid, p->gid, sizeof weightd_mesh.pair_gid);
    weightd_mesh.pair_protection_domain = pd;
    weightd_mesh.pair_cq = cq;
    if (cq) {
        weightd_mesh.pair_recv_mr = ibv_reg_mr(pd, weightd_mesh.recv_buffer,
            SPARK_WEIGHTD_MESH_REGION_BYTES, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        weightd_mesh.pair_staging_mr = ibv_reg_mr(pd, weightd_mesh.staging_buffer,
            SPARK_WEIGHTD_MESH_STAGING_BYTES, IBV_ACCESS_LOCAL_WRITE);
        weightd_mesh.pair_seq_mr = ibv_reg_mr(pd, &weightd_mesh.seq_storage,
            sizeof weightd_mesh.seq_storage, IBV_ACCESS_LOCAL_WRITE);
    }
    uint32_t ok = cq && !wm_cq_init(1u, cq) && weightd_mesh.pair_recv_mr;
    if (!ok || !weightd_mesh.pair_staging_mr || !weightd_mesh.pair_seq_mr) {
        SP_ERR("weightd-mesh: pair %s pd/cq/mr failed errno=%d\n", p->name, errno);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    return SPARK_STATUS_OK;
}

static struct ibv_qp *wm_try_inl(struct ibv_pd *dom, struct ibv_cq *cq, uint32_t *out)
{
    static const uint16_t lad[5] = {896u, 768u, 512u, 256u, 64u};
    SP_FOR(i, 5u) {
        struct ibv_qp_init_attr a = {.send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
            .cap = {SPARK_WEIGHTD_MESH_SEND_CAPACITY, 64u, 1u, 1u, lad[i]}};
        struct ibv_qp *qp = ibv_create_qp(dom, &a);
        if (qp) {
            *out = a.cap.max_inline_data;
            return qp;
        }
    }
    return 0;
}

static SparkStatus wm_init_slot_qps(uint32_t s, uint32_t peer)
{
    struct ibv_context *ctx = s ? weightd_mesh.pair_context : weightd_mesh.context;
    struct ibv_pd *base = s ? weightd_mesh.pair_protection_domain : weightd_mesh.protection_domain, *dom = base;
    struct ibv_cq *cq = s ? weightd_mesh.pair_cq : weightd_mesh.cq;
    struct ibv_td *td = ibv_alloc_td(ctx, &(struct ibv_td_init_attr){0});
    if (td) {
        struct ibv_pd *par = ibv_alloc_parent_domain(ctx, &(struct ibv_parent_domain_init_attr){.pd = base, .td = td});
        if (par) {
            weightd_mesh.slot_send_tds[s][peer] = td;
            dom = weightd_mesh.slot_send_pds[s][peer] = par;
        } else {
            ibv_dealloc_td(td);
        }
    }
    uint32_t *ginl = &weightd_mesh.slot_send_inline[s][peer];
    *ginl = SPARK_WEIGHTD_MESH_INLINE_BYTES;
    struct ibv_qp *sqp = wm_try_inl(dom, cq, ginl);
    if (!sqp && dom != base)
        sqp = wm_try_inl(base, cq, ginl);
    struct ibv_qp_init_attr ra = {.send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
        .cap = {SPARK_WEIGHTD_MESH_SEND_CAPACITY, 64u, 1u, 1u, 0u}};
    weightd_mesh.slot_send_qps[s][peer] = sqp;
    weightd_mesh.slot_recv_qps[s][peer] = sqp ? ibv_create_qp(base, &ra) : 0;
    if (!sqp || !weightd_mesh.slot_recv_qps[s][peer]) {
        SP_ERR("weightd-mesh: %s qp create peer=%u slot=%u failed\n", sqp ? "recv" : "send", peer, s);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wm_init_peer_qps(uint32_t peer, uint32_t pr, uint32_t partner)
{
    if (wm_init_slot_qps(0u, peer))
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    if (weightd_mesh.pair_protection_domain && (weightd_mesh.second_rail || pr == partner) &&
        wm_init_slot_qps(1u, peer))
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    weightd_mesh.send_qps[peer] = weightd_mesh.slot_send_qps[0][peer];
    weightd_mesh.recv_qps[peer] = weightd_mesh.slot_recv_qps[0][peer];
    return wm_send_queue_init(peer, weightd_mesh.send_qps[peer], 0u, weightd_mesh.slot_send_inline[0][peer]);
}

static void wm_cleanup_qps_mrs(void)
{
    struct ibv_mr **mrs[6] = {&weightd_mesh.pair_seq_mr, &weightd_mesh.pair_staging_mr,
        &weightd_mesh.pair_recv_mr, &weightd_mesh.seq_mr, &weightd_mesh.staging_mr, &weightd_mesh.recv_mr};
    SP_FOR(s, 2u)
        SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS) {
            if (weightd_mesh.slot_send_qps[s][p])
                ibv_destroy_qp(weightd_mesh.slot_send_qps[s][p]);
            if (weightd_mesh.slot_recv_qps[s][p])
                ibv_destroy_qp(weightd_mesh.slot_recv_qps[s][p]);
        }
    WM_ZA(weightd_mesh.slot_send_qps);
    WM_ZA(weightd_mesh.slot_recv_qps);
    WM_ZA(weightd_mesh.send_qps);
    WM_ZA(weightd_mesh.recv_qps);
    WM_ZA(weightd_mesh.send_queues);
    SP_FOR(i, 8u)
        if (weightd_mesh.burn_mrs[i]) {
            ibv_dereg_mr(weightd_mesh.burn_mrs[i]);
            weightd_mesh.burn_mrs[i] = 0;
        }
    SP_FOR(i, 6u)
        if (*mrs[i]) {
            ibv_dereg_mr(*mrs[i]);
            *mrs[i] = 0;
        }
}

static void wm_cleanup_resources(void)
{
    wm_cleanup_qps_mrs();
    if (weightd_mesh.pair_cq)
        ibv_destroy_cq(weightd_mesh.pair_cq);
    if (weightd_mesh.cq)
        ibv_destroy_cq(weightd_mesh.cq);
    weightd_mesh.pair_cq = weightd_mesh.cq = 0;
    WM_ZA(weightd_mesh.completion_queues);
    SP_FOR(s, 2u)
        SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS) {
            if (weightd_mesh.slot_send_pds[s][p])
                ibv_dealloc_pd(weightd_mesh.slot_send_pds[s][p]);
            if (weightd_mesh.slot_send_tds[s][p])
                ibv_dealloc_td(weightd_mesh.slot_send_tds[s][p]);
        }
    WM_ZA(weightd_mesh.slot_send_pds);
    WM_ZA(weightd_mesh.slot_send_tds);
    if (weightd_mesh.pair_protection_domain)
        ibv_dealloc_pd(weightd_mesh.pair_protection_domain);
    if (weightd_mesh.protection_domain)
        ibv_dealloc_pd(weightd_mesh.protection_domain);
    weightd_mesh.pair_protection_domain = weightd_mesh.protection_domain = 0;
    if (weightd_mesh.pair_context && weightd_mesh.pair_context != weightd_mesh.context)
        ibv_close_device(weightd_mesh.pair_context);
    if (weightd_mesh.context)
        ibv_close_device(weightd_mesh.context);
    weightd_mesh.pair_context = weightd_mesh.context = 0;
    wm_shm_slab_release(1u);
    if (weightd_mesh.staging_buffer)
        munmap(weightd_mesh.staging_buffer, SPARK_WEIGHTD_MESH_STAGING_BYTES);
    if (weightd_mesh.staging_memfd >= 0)
        close(weightd_mesh.staging_memfd);
    if (weightd_mesh.recv_buffer)
        munmap(weightd_mesh.recv_buffer, SPARK_WEIGHTD_MESH_REGION_BYTES);
    if (weightd_mesh.memfd >= 0)
        close(weightd_mesh.memfd);
    weightd_mesh.staging_buffer = weightd_mesh.recv_buffer = 0;
    weightd_mesh.staging_memfd = weightd_mesh.memfd = -1;
    SP_AS(&weightd_mesh.mesh_ready, 0u);
    SP_AS(&weightd_mesh.mesh_active, 0u);
}

static SparkStatus wm_alloc_mapped_mr(
    const char *tag, uint64_t bytes, int32_t acc, int32_t *fd_out, void **buf_out)
{
    int32_t fd = (int32_t)memfd_create(tag, 0u);
    if (fd < 0 || ftruncate(fd, (off_t)bytes)) {
        SP_ERR("weightd-mesh: %s memfd failed errno=%d\n", tag, errno);
        if (fd >= 0)
            close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    void *buf = mmap(0, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (buf == MAP_FAILED) {
        SP_ERR("weightd-mesh: %s mmap failed errno=%d\n", tag, errno);
        close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    struct ibv_mr *mr = ibv_reg_mr(weightd_mesh.protection_domain, buf, (size_t)bytes, acc);
    if (!mr) {
        SP_ERR("weightd-mesh: %s mr failed errno=%d\n", tag, errno);
        munmap(buf, (size_t)bytes);
        close(fd);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    *fd_out = fd;
    *buf_out = buf;
    *(bytes == SPARK_WEIGHTD_MESH_REGION_BYTES ? &weightd_mesh.recv_mr : &weightd_mesh.staging_mr) = mr;
    return SPARK_STATUS_OK;
}

static SparkStatus wm_validate_init_args(const WmInitSpec *s, uint32_t *cnt)
{
    *cnt = 1u;
    if (s->mdir && *s->mdir)
        weightd_mesh_dir = s->mdir;
    uint32_t ok = s->rank < SPARK_WEIGHTD_MESH_RANKS && s->ifn && *s->ifn;
    ok = ok && s->sgid <= 255u && s->tc <= 255u && (s->rmask & (1u << s->rank));
    if (!ok || (s->rmask >> SPARK_WEIGHTD_MESH_RANKS) || __builtin_popcount(s->rmask) < 2) {
        SP_ERR("weightd-mesh: bad init rank=%u interface=%s sgid=%u traffic_class=%u\n",
            s->rank, s->ifn ? s->ifn : "(null)", s->sgid, s->tc);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (s->pifn && *s->pifn) {
        if (s->psgid > 255u || (!weightd_mesh_second_rail && !(s->rmask & (1u << (s->rank ^ 1u))))) {
            SP_ERR("weightd-mesh: pair %s sgid=%u needs sgid 0..255 and, "
                "without --mesh-second-rail, partner rank %u in the mesh\n",
                s->pifn, s->psgid, s->rank ^ 1u);
            return SPARK_STATUS_INVALID_ARGUMENT;
        }
        *cnt = 2u;
    }
    return SPARK_STATUS_OK;
}

static void wm_reset_state_for_init(const WmInitSpec *s, uint32_t cnt)
{
    char rp[256], tp[264];
    if (weightd_mesh.boot_ns || weightd_mesh.context || weightd_mesh.hybrid_shm.base)
        wm_cleanup_resources();
    else if (weightd_mesh.hybrid_shm.path[0])
        wm_cleanup_resources();
    SP_Z0(weightd_mesh);
    weightd_mesh.memfd = weightd_mesh.staging_memfd = weightd_mesh.hybrid_shm.fd = -1;
    weightd_mesh.hybrid_owner_lane = weightd_mesh.hybrid_owner_band = UINT32_MAX;
    weightd_mesh.local_rank = s->rank;
    weightd_mesh.rank_mask = s->rmask;
    weightd_mesh.traffic_class = s->tc;
    weightd_mesh.second_rail = cnt == 2u ? weightd_mesh_second_rail : 0u;
    weightd_mesh.switched_pair = cnt == 2u ? weightd_mesh_second_rail : 1u;
    weightd_mesh.port_name[0] = s->ifn;
    weightd_mesh.port_name[1] = cnt == 2u ? s->pifn : 0;
    weightd_mesh.boot_ns = wm_realtime_ns();
    weightd_mesh_boot_phase_ns = WM_NOW;
    wm_phase("init-begin");
    wm_ready_path(rp, sizeof rp);
    SP_SN(tp, "%s.tmp", rp);
    unlink(rp);
    unlink(tp);
    SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS)
        if (s->rmask & (1u << wm_peer_rank(p))) {
            weightd_mesh.peer_state[p] = SPARK_WEIGHTD_MESH_PEER_NO_RECORD;
            weightd_mesh.peer_record_status[p] = SPARK_STATUS_BUSY;
            weightd_mesh.peer_since_ns[p] = WM_NOW;
        }
}

static SparkStatus wm_setup_primary_mrs(void)
{
    SparkStatus st;
    SP_FOR(i, 8u) {
        weightd_mesh.burn_mrs[i] = ibv_reg_mr(weightd_mesh.protection_domain, &weightd_mesh.seq_storage,
            sizeof weightd_mesh.seq_storage, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!weightd_mesh.burn_mrs[i])
            break;
    }
    SP_CHK(st, wm_alloc_mapped_mr("recv", SPARK_WEIGHTD_MESH_REGION_BYTES,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE, &weightd_mesh.memfd, &weightd_mesh.recv_buffer));
    printf("weightd-mesh region bytes=%" PRIu64 " (bands=%u ranks=%u slots/rank=%u rows/slot=%u slot_bytes=%u)\n",
        (uint64_t)SPARK_WEIGHTD_MESH_REGION_BYTES, SPARK_WEIGHTD_MESH_BANDS, SPARK_WEIGHTD_MESH_RANKS_PER_BAND,
        SPARK_WEIGHTD_MESH_SLOTS_PER_RANK, SPARK_WEIGHTD_MESH_SLOT_ROWS, SPARK_WEIGHTD_MESH_SLOT_BYTES);
    fflush(stdout);
    wm_phase("recv-mr-registered");
    SP_CHK(st, wm_alloc_mapped_mr("staging", SPARK_WEIGHTD_MESH_STAGING_BYTES,
        IBV_ACCESS_LOCAL_WRITE, &weightd_mesh.staging_memfd, &weightd_mesh.staging_buffer));
    printf("weightd-mesh staging bytes=%" PRIu64 " (bands=%u peers=%u slot_bytes=%" PRIu64
        " capabilities=%u abi=%u)\n", (uint64_t)SPARK_WEIGHTD_MESH_STAGING_BYTES, SPARK_WEIGHTD_MESH_BANDS,
        SPARK_WEIGHTD_MESH_RANKS_PER_BAND, (uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,
        SPARK_WEIGHTD_MESH_CAPABILITIES, SPARK_WEIGHTD_IPC_ABI_VERSION);
    fflush(stdout);
    wm_phase("staging-mr-registered");
    weightd_mesh.seq_mr = ibv_reg_mr(weightd_mesh.protection_domain, &weightd_mesh.seq_storage,
        sizeof weightd_mesh.seq_storage, IBV_ACCESS_LOCAL_WRITE);
    if (!weightd_mesh.seq_mr)
        SP_ERR("weightd-mesh: seq mr failed errno=%d\n", errno);
    return weightd_mesh.seq_mr ? SPARK_STATUS_OK : SPARK_STATUS_DRIVER_LOAD_ERROR;
}

static SparkStatus wm_open_devices_pd(
    const WmInitSpec *s, uint32_t cnt, SparkWeightdMeshPort ports[2], uint32_t *u_out)
{
    uint32_t usable = 0u;
    ports[0] = (SparkWeightdMeshPort){.name = s->ifn, .sgid_index = s->sgid};
    ports[1] = (SparkWeightdMeshPort){.name = s->pifn, .sgid_index = s->psgid};
    setenv("MLX5_TOTAL_UUARS", "64", 0);
    setenv("MLX5_NUM_LOW_LAT_UUARS", "32", 0);
    SP_FOR(i, cnt) {
        ports[i].context = wm_open_context(ports[i].name);
        ports[i].state = ports[i].context ? SPARK_WEIGHTD_MESH_PORT_PENDING : SPARK_WEIGHTD_MESH_PORT_UNUSED;
    }
    SparkStatus st = wm_wait_ports(ports, cnt, &usable);
    SP_FOR(i, cnt)
        if (ports[i].context && !(usable & (1u << i))) {
            ibv_close_device(ports[i].context);
            ports[i].context = 0;
        }
    if (st)
        return st;
    uint32_t hp = !(usable & 1u);
    *u_out = weightd_mesh.ports = usable;
    weightd_mesh.home_port = hp;
    weightd_mesh.context = ports[hp].context;
    weightd_mesh.pair_context = usable == 3u ? ports[1].context : 0;
    weightd_mesh.sgid_index = ports[hp].sgid_index;
    weightd_mesh.lid = ports[hp].lid;
    memcpy(weightd_mesh.gid, ports[hp].gid, sizeof weightd_mesh.gid);
    weightd_mesh.protection_domain = ibv_alloc_pd(weightd_mesh.context);
    weightd_mesh.cq = weightd_mesh.protection_domain
        ? ibv_create_cq(weightd_mesh.context, SPARK_WEIGHTD_MESH_CQ_ENTRIES, 0, 0, 0) : 0;
    if (!weightd_mesh.protection_domain || !weightd_mesh.cq) {
        SP_ERR("weightd-mesh: %s failed\n", weightd_mesh.protection_domain ? "cq" : "pd");
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    return wm_cq_init(0u, weightd_mesh.cq);
}

static uint32_t wm_log_ports_qps(uint32_t rank, uint32_t cnt, uint32_t usable, const SparkWeightdMeshRecord *r)
{
    char pt[160];
    uint32_t tot = 0u;
    wm_ports_text(usable, pt, sizeof pt);
    if (usable == 3u)
        SP_ERR("WD-MESH-PORTS rank=%u ports=%s: %s\n", rank, pt, weightd_mesh.second_rail
            ? "a peer with both ports up uses the second port when its rank parity "
            "differs from ours, the first otherwise"
            : "the partner uses the second port, every other peer the first");
    else
        SP_ERR("WD-MESH-PORTS rank=%u ports=%s: every peer uses %s%s%s\n", rank, pt,
            wm_port_name(weightd_mesh.home_port), cnt == 2u ? "; not used: " : "",
            cnt == 2u ? wm_port_name(weightd_mesh.home_port ^ 1u) : "");
    SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS)
        tot += (r->send_qpn[p] != 0u) + (r->recv_qpn[p] != 0u) +
            (r->pair_send_qpn[p] != 0u) + (r->pair_recv_qpn[p] != 0u);
    return tot;
}

static SparkStatus wm_init_mesh(const WmInitSpec *s)
{
    SparkWeightdMeshRecord rec;
    SparkWeightdMeshPort ports[SPARK_WEIGHTD_MESH_PORTS];
    uint32_t cnt = 1u, usable = 0u;
    SparkStatus st = wm_validate_init_args(s, &cnt);
    if (st)
        return st;
    wm_cond_ready();
    if (wm_ensure_mesh_dir())
        return SPARK_STATUS_IO_ERROR;
    wm_reset_state_for_init(s, cnt);
    st = wm_open_devices_pd(s, cnt, ports, &usable);
    if (!st)
        st = wm_setup_primary_mrs();
    if (!st && usable == 3u)
        st = wm_open_pair(&ports[1]);
    if (!st) {
        wm_shm_slab_init(s->rank);
        SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS)
            if (!st && (s->rmask & (1u << wm_peer_rank(p))))
                st = wm_init_peer_qps(p, wm_peer_rank(p), s->rank ^ 1u);
    }
    if (st) {
        wm_cleanup_resources();
        return st;
    }
    wm_hybrid_header_init();
    wm_fill_record(&rec);
    printf("weightd-mesh: rank=%u publishing %u QPs traffic_class=%u\n",
        weightd_mesh.local_rank, wm_log_ports_qps(s->rank, cnt, usable, &rec), weightd_mesh.traffic_class);
    fflush(stdout);
    if (wm_write_record(&rec)) {
        wm_cleanup_resources();
        return SPARK_STATUS_IO_ERROR;
    }
    printf("weightd-mesh: published; wiring continues as peers appear\n");
    fflush(stdout);
    wm_phase("published");
    weightd_mesh.mesh_generation = 1u;
    SP_AS(&SparkWeightdMeshDoorbellStop, 0u);
    SP_AS(&weightd_mesh.mesh_active, 1u);
    return SPARK_STATUS_BUSY;
}
#endif
