#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_INIT_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_INIT_H

#include "weightd_mesh_wire.h"

static SparkStatus wm_open_pair(const SparkWeightdMeshPort *port)
{
    weightd_mesh.pair_context = port->context;
    weightd_mesh.pair_sgid_index = port->sgid_index;
    weightd_mesh.pair_lid = port->lid;
    memcpy(weightd_mesh.pair_gid, port->gid, sizeof(weightd_mesh.pair_gid));
    weightd_mesh.pair_protection_domain = ibv_alloc_pd(weightd_mesh.pair_context);
    weightd_mesh.pair_cq = weightd_mesh.pair_protection_domain != 0
        ? ibv_create_cq(weightd_mesh.pair_context, SPARK_WEIGHTD_MESH_CQ_ENTRIES, 0, 0, 0) : 0;
    if (weightd_mesh.pair_cq != 0) {
        weightd_mesh.pair_recv_mr = ibv_reg_mr(
            weightd_mesh.pair_protection_domain, weightd_mesh.recv_buffer,
            SPARK_WEIGHTD_MESH_REGION_BYTES, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        weightd_mesh.pair_staging_mr = ibv_reg_mr(
            weightd_mesh.pair_protection_domain, weightd_mesh.staging_buffer,
            SPARK_WEIGHTD_MESH_STAGING_BYTES, IBV_ACCESS_LOCAL_WRITE);
        weightd_mesh.pair_seq_mr = ibv_reg_mr(
            weightd_mesh.pair_protection_domain, &weightd_mesh.seq_storage,
            sizeof(weightd_mesh.seq_storage), IBV_ACCESS_LOCAL_WRITE);
    }
    if (weightd_mesh.pair_cq != 0 &&
        wm_cq_init(1u, weightd_mesh.pair_cq) != SPARK_STATUS_OK)
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    if (weightd_mesh.pair_recv_mr == 0 || weightd_mesh.pair_staging_mr == 0 ||
        weightd_mesh.pair_seq_mr == 0) {
        fprintf(stderr, "weightd-mesh: pair %s pd/cq/mr failed errno=%d\n", port->name, errno);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    return SPARK_STATUS_OK;
}

static struct ibv_pd *wm_send_domain(
    uint32_t slot, uint32_t peer, struct ibv_context *context, struct ibv_pd *base_pd)
{
    struct ibv_td_init_attr td_attr;
    struct ibv_parent_domain_init_attr pd_attr;
    struct ibv_td *td;
    struct ibv_pd *parent = 0;
    memset(&td_attr, 0, sizeof(td_attr));
    td = ibv_alloc_td(context, &td_attr);
    if (td == 0)
        return base_pd;
#ifdef IBV_ALLOCATOR_USE_DEFAULT
    if (weightd_mesh.hybrid_shm.base != 0) {
        memset(&pd_attr, 0, sizeof(pd_attr));
        pd_attr.pd = base_pd;
        pd_attr.td = td;
        pd_attr.comp_mask = IBV_PARENT_DOMAIN_INIT_ATTR_ALLOCATORS |
            IBV_PARENT_DOMAIN_INIT_ATTR_PD_CONTEXT;
        pd_attr.alloc = wm_shm_alloc_cb;
        pd_attr.free = wm_shm_free_cb;
        pd_attr.pd_context = &weightd_mesh.hybrid_shm;
        parent = ibv_alloc_parent_domain(context, &pd_attr);
    }
#endif
    if (parent == 0) {
        memset(&pd_attr, 0, sizeof(pd_attr));
        pd_attr.pd = base_pd;
        pd_attr.td = td;
        parent = ibv_alloc_parent_domain(context, &pd_attr);
    }
    if (parent == 0) {
        (void)ibv_dealloc_td(td);
        return base_pd;
    }
    weightd_mesh.slot_send_tds[slot][peer] = td;
    weightd_mesh.slot_send_pds[slot][peer] = parent;
    return parent;
}

static struct ibv_qp *wm_try_inline_ladder(
    struct ibv_pd *target, struct ibv_cq *cq, uint32_t *granted_inline)
{
    static const uint32_t ladder[] = {896u, 768u, 512u, 256u, 64u};
    struct ibv_qp_init_attr attr;
    uint32_t i;
    for (i = 0u; i < sizeof(ladder) / sizeof(ladder[0]); i++) {
        struct ibv_qp *qp;
        memset(&attr, 0, sizeof(attr));
        attr.send_cq = cq;
        attr.recv_cq = cq;
        attr.cap.max_send_wr = SPARK_WEIGHTD_MESH_SEND_CAPACITY;
        attr.cap.max_recv_wr = 64u;
        attr.cap.max_send_sge = 1u;
        attr.cap.max_recv_sge = 1u;
        attr.cap.max_inline_data = ladder[i];
        attr.qp_type = IBV_QPT_RC;
        qp = ibv_create_qp(target, &attr);
        if (qp != 0) {
            *granted_inline = attr.cap.max_inline_data;
            return qp;
        }
    }
    return 0;
}

static struct ibv_qp *wm_create_send_qp(uint32_t slot, uint32_t peer, uint32_t *granted_inline)
{
    struct ibv_context *ctx = slot != 0u ? weightd_mesh.pair_context : weightd_mesh.context;
    struct ibv_pd *base_pd = slot != 0u
        ? weightd_mesh.pair_protection_domain : weightd_mesh.protection_domain;
    struct ibv_cq *cq = slot != 0u ? weightd_mesh.pair_cq : weightd_mesh.cq;
    struct ibv_pd *domain = wm_send_domain(slot, peer, ctx, base_pd);
    struct ibv_qp *qp;
    *granted_inline = SPARK_WEIGHTD_MESH_INLINE_BYTES;
    qp = wm_try_inline_ladder(domain, cq, granted_inline);
    if (qp == 0 && base_pd != domain)
        qp = wm_try_inline_ladder(base_pd, cq, granted_inline);
    return qp;
}

static uint32_t wm_slot_needed(uint32_t slot, uint32_t peer_rank, uint32_t partner)
{
    if (slot == 0u)
        return 1u;
    if (weightd_mesh.pair_protection_domain == 0)
        return 0u;
    return (weightd_mesh.second_rail != 0u || peer_rank == partner) ? 1u : 0u;
}

static SparkStatus wm_init_peer_qps(
    uint32_t peer, uint32_t peer_rank, uint32_t partner, struct ibv_qp_init_attr *recv_attr)
{
    uint32_t slot;
    for (slot = 0u; slot < 2u; slot++) {
        struct ibv_pd *dom = slot != 0u
            ? weightd_mesh.pair_protection_domain : weightd_mesh.protection_domain;
        struct ibv_cq *cq = slot != 0u ? weightd_mesh.pair_cq : weightd_mesh.cq;
        if (wm_slot_needed(slot, peer_rank, partner) == 0u)
            continue;
        weightd_mesh.slot_send_qps[slot][peer] =
            wm_create_send_qp(slot, peer, &weightd_mesh.slot_send_inline[slot][peer]);
        if (weightd_mesh.slot_send_qps[slot][peer] == 0) {
            fprintf(stderr, "weightd-mesh: send qp create peer=%u slot=%u failed\n", peer, slot);
            return SPARK_STATUS_DRIVER_LOAD_ERROR;
        }
        recv_attr->send_cq = cq;
        recv_attr->recv_cq = cq;
        weightd_mesh.slot_recv_qps[slot][peer] = ibv_create_qp(dom, recv_attr);
        if (weightd_mesh.slot_recv_qps[slot][peer] == 0) {
            fprintf(stderr, "weightd-mesh: recv qp create peer=%u slot=%u failed\n", peer, slot);
            return SPARK_STATUS_DRIVER_LOAD_ERROR;
        }
    }
    weightd_mesh.send_qps[peer] = weightd_mesh.slot_send_qps[0][peer];
    weightd_mesh.recv_qps[peer] = weightd_mesh.slot_recv_qps[0][peer];
    return wm_send_queue_init(
        peer, weightd_mesh.send_qps[peer], 0u, weightd_mesh.slot_send_inline[0][peer]);
}

static SparkStatus wm_init_qps(uint32_t rank, uint32_t rank_mask, uint32_t partner)
{
    struct ibv_qp_init_attr recv_attr;
    uint32_t peer;
    memset(&recv_attr, 0, sizeof(recv_attr));
    recv_attr.cap.max_send_wr = SPARK_WEIGHTD_MESH_SEND_CAPACITY;
    recv_attr.cap.max_recv_wr = 64u;
    recv_attr.cap.max_send_sge = 1u;
    recv_attr.cap.max_recv_sge = 1u;
    recv_attr.cap.max_inline_data = 0u;
    recv_attr.qp_type = IBV_QPT_RC;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        uint32_t peer_rank = peer < rank ? peer : peer + 1u;
        SparkStatus status;
        if ((rank_mask & (1u << peer_rank)) == 0u)
            continue;
        status = wm_init_peer_qps(peer, peer_rank, partner, &recv_attr);
        if (status != SPARK_STATUS_OK)
            return status;
    }
    return SPARK_STATUS_OK;
}

static void wm_destroy_one_qp(struct ibv_qp **qp_ptr)
{
    if (*qp_ptr != 0) {
        (void)ibv_destroy_qp(*qp_ptr);
        *qp_ptr = 0;
    }
}

static void wm_destroy_slot_qps(void)
{
    uint32_t idx;
    for (idx = 0u; idx < 2u * SPARK_WEIGHTD_MESH_PEERS; idx++) {
        uint32_t slot = idx / SPARK_WEIGHTD_MESH_PEERS;
        uint32_t peer = idx % SPARK_WEIGHTD_MESH_PEERS;
        wm_destroy_one_qp(&weightd_mesh.slot_send_qps[slot][peer]);
        wm_destroy_one_qp(&weightd_mesh.slot_recv_qps[slot][peer]);
    }
}

static void wm_dealloc_peer_domain(uint32_t slot, uint32_t peer)
{
    if (weightd_mesh.slot_send_pds[slot][peer] != 0) {
        (void)ibv_dealloc_pd(weightd_mesh.slot_send_pds[slot][peer]);
        weightd_mesh.slot_send_pds[slot][peer] = 0;
    }
    if (weightd_mesh.slot_send_tds[slot][peer] != 0) {
        (void)ibv_dealloc_td(weightd_mesh.slot_send_tds[slot][peer]);
        weightd_mesh.slot_send_tds[slot][peer] = 0;
    }
}

static void wm_destroy_slot_pds(void)
{
    uint32_t slot;
    uint32_t peer;
    for (slot = 0u; slot < 2u; slot++) {
        for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++)
            wm_dealloc_peer_domain(slot, peer);
    }
}

static void wm_unmap_buffers(void)
{
    wm_shm_slab_release(1u);
    if (weightd_mesh.staging_buffer != 0) {
        (void)munmap(weightd_mesh.staging_buffer, SPARK_WEIGHTD_MESH_STAGING_BYTES);
        weightd_mesh.staging_buffer = 0;
    }
    if (weightd_mesh.staging_memfd >= 0) {
        (void)close(weightd_mesh.staging_memfd);
        weightd_mesh.staging_memfd = -1;
    }
    if (weightd_mesh.recv_buffer != 0) {
        (void)munmap(weightd_mesh.recv_buffer, SPARK_WEIGHTD_MESH_REGION_BYTES);
        weightd_mesh.recv_buffer = 0;
    }
    if (weightd_mesh.memfd >= 0) {
        (void)close(weightd_mesh.memfd);
        weightd_mesh.memfd = -1;
    }
}

static void wm_cleanup_resources(void)
{
    uint32_t i;
    struct ibv_mr **mrs[] = {
        &weightd_mesh.pair_seq_mr, &weightd_mesh.pair_staging_mr, &weightd_mesh.pair_recv_mr,
        &weightd_mesh.seq_mr, &weightd_mesh.staging_mr, &weightd_mesh.recv_mr,
    };
    wm_destroy_slot_qps();
    memset(weightd_mesh.send_qps, 0, sizeof(weightd_mesh.send_qps));
    memset(weightd_mesh.recv_qps, 0, sizeof(weightd_mesh.recv_qps));
    memset(weightd_mesh.send_queues, 0, sizeof(weightd_mesh.send_queues));
    for (i = 0u; i < 8u; i++) {
        if (weightd_mesh.burn_mrs[i] != 0) {
            (void)ibv_dereg_mr(weightd_mesh.burn_mrs[i]);
            weightd_mesh.burn_mrs[i] = 0;
        }
    }
    for (i = 0u; i < sizeof(mrs) / sizeof(mrs[0]); i++) {
        if (*mrs[i] != 0) {
            (void)ibv_dereg_mr(*mrs[i]);
            *mrs[i] = 0;
        }
    }
    if (weightd_mesh.pair_cq != 0) {
        (void)ibv_destroy_cq(weightd_mesh.pair_cq);
        weightd_mesh.pair_cq = 0;
    }
    if (weightd_mesh.cq != 0) {
        (void)ibv_destroy_cq(weightd_mesh.cq);
        weightd_mesh.cq = 0;
    }
    memset(weightd_mesh.completion_queues, 0, sizeof(weightd_mesh.completion_queues));
    wm_destroy_slot_pds();
    if (weightd_mesh.pair_protection_domain != 0) {
        (void)ibv_dealloc_pd(weightd_mesh.pair_protection_domain);
        weightd_mesh.pair_protection_domain = 0;
    }
    if (weightd_mesh.protection_domain != 0) {
        (void)ibv_dealloc_pd(weightd_mesh.protection_domain);
        weightd_mesh.protection_domain = 0;
    }
    if (weightd_mesh.pair_context != 0) {
        if (weightd_mesh.pair_context != weightd_mesh.context)
            (void)ibv_close_device(weightd_mesh.pair_context);
        weightd_mesh.pair_context = 0;
    }
    if (weightd_mesh.context != 0) {
        (void)ibv_close_device(weightd_mesh.context);
        weightd_mesh.context = 0;
    }
    wm_unmap_buffers();
    __atomic_store_n(&weightd_mesh.mesh_ready, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&weightd_mesh.mesh_active, 0u, __ATOMIC_RELEASE);
}

static SparkStatus wm_alloc_mapped_mr(
    const char *tag, const char *memfd_name, uint64_t bytes, int32_t access, WmMrTarget *out)
{
    int32_t fd = (int32_t)memfd_create(memfd_name, 0u);
    void *buf;
    struct ibv_mr *mr;
    if (fd < 0 || ftruncate(fd, (off_t)bytes) != 0) {
        fprintf(stderr, "weightd-mesh: %s memfd failed errno=%d\n", tag, errno);
        if (fd >= 0)
            (void)close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    buf = mmap(0, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (buf == MAP_FAILED) {
        fprintf(stderr, "weightd-mesh: %s mmap failed errno=%d\n", tag, errno);
        (void)close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    mr = ibv_reg_mr(weightd_mesh.protection_domain, buf, (size_t)bytes, access);
    if (mr == 0) {
        fprintf(stderr, "weightd-mesh: %s mr failed errno=%d\n", tag, errno);
        (void)munmap(buf, (size_t)bytes);
        (void)close(fd);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    *out->fd_out = fd;
    *out->buf_out = buf;
    *out->mr_out = mr;
    return SPARK_STATUS_OK;
}

static uint32_t wm_primary_args_valid(const WmInitPrimary *p)
{
    if (p->rank >= SPARK_WEIGHTD_MESH_RANKS || p->interface_name == 0 ||
        p->interface_name[0] == '\0')
        return 0u;
    if (p->sgid_index > 255u || p->traffic_class > 255u)
        return 0u;
    if ((p->rank_mask & (1u << p->rank)) == 0u ||
        (p->rank_mask >> SPARK_WEIGHTD_MESH_RANKS) != 0u)
        return 0u;
    return __builtin_popcount(p->rank_mask) >= 2 ? 1u : 0u;
}

static SparkStatus wm_validate_init_args(
    const WmInitPrimary *p, const WmInitPair *pair, uint32_t *count_out)
{
    uint32_t partner = p->rank ^ 1u;
    *count_out = 1u;
    if (p->mesh_dir != 0 && p->mesh_dir[0] != '\0')
        weightd_mesh_dir = p->mesh_dir;
    if (wm_primary_args_valid(p) == 0u) {
        fprintf(stderr, "weightd-mesh: bad init rank=%u interface=%s sgid=%u traffic_class=%u\n",
            p->rank, p->interface_name != 0 ? p->interface_name : "(null)",
            p->sgid_index, p->traffic_class);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (pair->pair_interface_name != 0 && pair->pair_interface_name[0] != '\0') {
        if (pair->pair_sgid_index > 255u ||
            (weightd_mesh_second_rail == 0u && (p->rank_mask & (1u << partner)) == 0u)) {
            fprintf(stderr,
                "weightd-mesh: pair %s sgid=%u needs sgid 0..255 and, without "
                "--mesh-second-rail, partner rank %u in the mesh\n",
                pair->pair_interface_name, pair->pair_sgid_index, partner);
            return SPARK_STATUS_INVALID_ARGUMENT;
        }
        *count_out = 2u;
    }
    return SPARK_STATUS_OK;
}

static void wm_reset_state_for_init(
    const WmInitPrimary *p, const WmInitPair *pair, uint32_t count)
{
    char ready_path[256];
    char temp_path[264];
    uint32_t peer;
    if (weightd_mesh.boot_ns != 0u || weightd_mesh.context != 0)
        wm_cleanup_resources();
    else if (weightd_mesh.hybrid_shm.base != 0 || weightd_mesh.hybrid_shm.path[0] != '\0')
        wm_cleanup_resources();
    memset(&weightd_mesh, 0, sizeof(weightd_mesh));
    weightd_mesh.memfd = -1;
    weightd_mesh.staging_memfd = -1;
    weightd_mesh.hybrid_shm.fd = -1;
    weightd_mesh.hybrid_owner_lane = UINT32_MAX;
    weightd_mesh.hybrid_owner_band = UINT32_MAX;
    weightd_mesh.local_rank = p->rank;
    weightd_mesh.rank_mask = p->rank_mask;
    weightd_mesh.traffic_class = p->traffic_class;
    weightd_mesh.second_rail = count == 2u ? weightd_mesh_second_rail : 0u;
    weightd_mesh.switched_pair = count == 2u ? weightd_mesh_second_rail : 1u;
    weightd_mesh.port_name[0] = p->interface_name;
    weightd_mesh.port_name[1] = count == 2u ? pair->pair_interface_name : 0;
    weightd_mesh.boot_ns = wm_realtime_ns();
    weightd_mesh_boot_phase_ns = weightd_mesh.boot_ns;
    wm_phase("init-begin");
    wm_ready_path(ready_path, sizeof(ready_path));
    (void)snprintf(temp_path, sizeof(temp_path), "%s.tmp", ready_path);
    (void)unlink(ready_path);
    (void)unlink(temp_path);
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        uint32_t peer_rank = peer < p->rank ? peer : peer + 1u;
        if ((p->rank_mask & (1u << peer_rank)) != 0u) {
            weightd_mesh.peer_state[peer] = SPARK_WEIGHTD_MESH_PEER_NO_RECORD;
            weightd_mesh.peer_record_status[peer] = SPARK_STATUS_BUSY;
            weightd_mesh.peer_since_ns[peer] = SparkMonotonicNs();
        }
    }
}

static SparkStatus wm_setup_primary_mrs(void)
{
    uint32_t burn_index;
    SparkStatus status;
    WmMrTarget recv_t = {&weightd_mesh.memfd, &weightd_mesh.recv_buffer, &weightd_mesh.recv_mr};
    WmMrTarget stg_t = {
        &weightd_mesh.staging_memfd, &weightd_mesh.staging_buffer, &weightd_mesh.staging_mr
    };
    for (burn_index = 0u; burn_index < 8u; burn_index++) {
        weightd_mesh.burn_mrs[burn_index] = ibv_reg_mr(
            weightd_mesh.protection_domain, &weightd_mesh.seq_storage,
            sizeof(weightd_mesh.seq_storage), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (weightd_mesh.burn_mrs[burn_index] == 0)
            break;
    }
    status = wm_alloc_mapped_mr("recv", "spark-mesh", SPARK_WEIGHTD_MESH_REGION_BYTES,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE, &recv_t);
    if (status != SPARK_STATUS_OK)
        return status;
    printf("weightd-mesh region bytes=%" PRIu64
        " (bands=%u ranks=%u slots/rank=%u rows/slot=%u slot_bytes=%u)\n",
        (uint64_t)SPARK_WEIGHTD_MESH_REGION_BYTES, (uint32_t)SPARK_WEIGHTD_MESH_BANDS,
        (uint32_t)SPARK_WEIGHTD_MESH_RANKS_PER_BAND, (uint32_t)SPARK_WEIGHTD_MESH_SLOTS_PER_RANK,
        (uint32_t)SPARK_WEIGHTD_MESH_SLOT_ROWS, (uint32_t)SPARK_WEIGHTD_MESH_SLOT_BYTES);
    fflush(stdout);
    wm_phase("recv-mr-registered");
    status = wm_alloc_mapped_mr("staging", "spark-mesh-staging", SPARK_WEIGHTD_MESH_STAGING_BYTES,
        IBV_ACCESS_LOCAL_WRITE, &stg_t);
    if (status != SPARK_STATUS_OK)
        return status;
    printf("weightd-mesh staging bytes=%" PRIu64
        " (bands=%u peers=%u slot_bytes=%" PRIu64 " capabilities=%u abi=%u)\n",
        (uint64_t)SPARK_WEIGHTD_MESH_STAGING_BYTES, (uint32_t)SPARK_WEIGHTD_MESH_BANDS,
        (uint32_t)SPARK_WEIGHTD_MESH_RANKS_PER_BAND,
        (uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,
        (uint32_t)SPARK_WEIGHTD_MESH_CAPABILITIES, (uint32_t)SPARK_WEIGHTD_IPC_ABI_VERSION);
    fflush(stdout);
    wm_phase("staging-mr-registered");
    weightd_mesh.seq_mr = ibv_reg_mr(weightd_mesh.protection_domain, &weightd_mesh.seq_storage,
        sizeof(weightd_mesh.seq_storage), IBV_ACCESS_LOCAL_WRITE);
    if (weightd_mesh.seq_mr == 0) {
        fprintf(stderr, "weightd-mesh: seq mr failed errno=%d\n", errno);
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wm_open_devices_pd(
    const WmInitPrimary *p, const WmInitPair *pair, uint32_t count,
    SparkWeightdMeshPort ports[SPARK_WEIGHTD_MESH_PORTS], uint32_t *usable_out)
{
    uint32_t port;
    uint32_t usable = 0u;
    SparkStatus status;
    memset(ports, 0, sizeof(SparkWeightdMeshPort) * SPARK_WEIGHTD_MESH_PORTS);
    ports[0].name = p->interface_name;
    ports[0].sgid_index = p->sgid_index;
    ports[1].name = pair->pair_interface_name;
    ports[1].sgid_index = pair->pair_sgid_index;
    (void)setenv("MLX5_TOTAL_UUARS", "64", 0);
    (void)setenv("MLX5_NUM_LOW_LAT_UUARS", "32", 0);
    for (port = 0u; port < count; port++) {
        ports[port].context = wm_open_context(ports[port].name);
        ports[port].state = ports[port].context != 0
            ? SPARK_WEIGHTD_MESH_PORT_PENDING : SPARK_WEIGHTD_MESH_PORT_UNUSED;
    }
    status = wm_wait_ports(ports, count, &usable);
    for (port = 0u; port < count; port++) {
        if (ports[port].context != 0 && (usable & (1u << port)) == 0u) {
            (void)ibv_close_device(ports[port].context);
            ports[port].context = 0;
        }
    }
    if (status != SPARK_STATUS_OK)
        return status;
    *usable_out = usable;
    weightd_mesh.ports = usable;
    weightd_mesh.home_port = wm_home_port(usable);
    weightd_mesh.context = ports[weightd_mesh.home_port].context;
    weightd_mesh.pair_context = usable == 3u ? ports[1].context : 0;
    weightd_mesh.sgid_index = ports[weightd_mesh.home_port].sgid_index;
    weightd_mesh.lid = ports[weightd_mesh.home_port].lid;
    memcpy(weightd_mesh.gid, ports[weightd_mesh.home_port].gid, sizeof(weightd_mesh.gid));
    weightd_mesh.protection_domain = ibv_alloc_pd(weightd_mesh.context);
    if (weightd_mesh.protection_domain == 0) {
        fprintf(stderr, "weightd-mesh: pd failed\n");
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    weightd_mesh.cq = ibv_create_cq(
        weightd_mesh.context, SPARK_WEIGHTD_MESH_CQ_ENTRIES, 0, 0, 0);
    if (weightd_mesh.cq == 0) {
        fprintf(stderr, "weightd-mesh: cq failed\n");
        return SPARK_STATUS_DRIVER_LOAD_ERROR;
    }
    return wm_cq_init(0u, weightd_mesh.cq);
}

static uint32_t wm_count_record_qps(const SparkWeightdMeshRecord *rec)
{
    uint32_t peer;
    uint32_t total = 0u;
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        total += (uint32_t)(rec->send_qpn[peer] != 0u) +
            (uint32_t)(rec->recv_qpn[peer] != 0u) +
            (uint32_t)(rec->pair_send_qpn[peer] != 0u) +
            (uint32_t)(rec->pair_recv_qpn[peer] != 0u);
    }
    return total;
}

static void wm_log_ports_qps(
    uint32_t rank, uint32_t count, uint32_t usable, const SparkWeightdMeshRecord *rec,
    uint32_t *qp_total)
{
    char ports_text[160];
    wm_ports_text(usable, ports_text, sizeof(ports_text));
    if (usable == 3u) {
        const char *desc = weightd_mesh.second_rail != 0u
            ? "a peer with both ports up uses the second port when its rank parity differs "
              "from ours, the first otherwise"
            : "the partner uses the second port, every other peer the first";
        fprintf(stderr, "WD-MESH-PORTS rank=%u ports=%s: %s\n", rank, ports_text, desc);
    } else {
        const char *sep = count == 2u ? "; not used: " : "";
        const char *unused = count == 2u ? wm_port_name(weightd_mesh.home_port ^ 1u) : "";
        fprintf(stderr, "WD-MESH-PORTS rank=%u ports=%s: every peer uses %s%s%s\n",
            rank, ports_text, wm_port_name(weightd_mesh.home_port), sep, unused);
    }
    *qp_total = wm_count_record_qps(rec);
}

static SparkStatus wm_init_mesh(const WmInitPrimary *p, const WmInitPair *pair)
{
    SparkWeightdMeshRecord own_record;
    SparkWeightdMeshPort ports[SPARK_WEIGHTD_MESH_PORTS];
    uint32_t count = 1u;
    uint32_t usable = 0u;
    uint32_t qp_total = 0u;
    SparkStatus status = wm_validate_init_args(p, pair, &count);
    if (status != SPARK_STATUS_OK)
        return status;
    wm_reset_state_for_init(p, pair, count);
    status = wm_open_devices_pd(p, pair, count, ports, &usable);
    if (status == SPARK_STATUS_OK)
        status = wm_setup_primary_mrs();
    if (status == SPARK_STATUS_OK && usable == 3u)
        status = wm_open_pair(&ports[1]);
    if (status == SPARK_STATUS_OK) {
        wm_shm_slab_init(p->rank);
        status = wm_init_qps(p->rank, p->rank_mask, p->rank ^ 1u);
    }
    if (status != SPARK_STATUS_OK) {
        wm_cleanup_resources();
        return status;
    }
    wm_hybrid_header_init();
    wm_fill_record(&own_record);
    wm_log_ports_qps(p->rank, count, usable, &own_record, &qp_total);
    printf("weightd-mesh: rank=%u publishing %u QPs traffic_class=%u\n",
        weightd_mesh.local_rank, qp_total, weightd_mesh.traffic_class);
    fflush(stdout);
    if (wm_write_record(&own_record) != SPARK_STATUS_OK) {
        wm_cleanup_resources();
        return SPARK_STATUS_IO_ERROR;
    }
    printf("weightd-mesh: published; wiring continues as peers appear\n");
    fflush(stdout);
    wm_phase("published");
    weightd_mesh.mesh_generation = 1u;
    __atomic_store_n(&SparkWeightdMeshDoorbellStop, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&weightd_mesh.mesh_active, 1u, __ATOMIC_RELEASE);
    return SPARK_STATUS_BUSY;
}

#endif
