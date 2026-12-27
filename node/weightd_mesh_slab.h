#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_SLAB_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_SLAB_H

#include "weightd_mesh_types.h"

static uint32_t wm_ready_marker_read(char *text, size_t bytes)
{
    char path[256];
    ssize_t got;
    int32_t fd;
    wm_ready_path(path, sizeof(path));
    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0u;
    got = read(fd, text, bytes - 1u);
    (void)close(fd);
    if (got <= 0)
        return 0u;
    text[got] = '\0';
    return 1u;
}

static int32_t wm_ready_text(char *text, size_t bytes)
{
    char ports[160];
    wm_ports_text(weightd_mesh.ports, ports, sizeof(ports));
    return (int32_t)snprintf(text, bytes,
        "weightd-ready v1 pid=%" PRId64 " boot_ns=%" PRIu64
        " rank=%u rank_mask=0x%04x ports=%s degraded=0x%04x\n",
        (int64_t)getpid(), weightd_mesh.boot_ns, weightd_mesh.local_rank,
        weightd_mesh.rank_mask, ports, wm_degraded_mask());
}

static uint32_t wm_ready_marker_owned(void)
{
    char text[384];
    char expected[96];
    if (wm_ready_marker_read(text, sizeof(text)) == 0u)
        return 0u;
    (void)snprintf(expected, sizeof(expected),
        "weightd-ready v1 pid=%" PRId64 " boot_ns=%" PRIu64 " ",
        (int64_t)getpid(), weightd_mesh.boot_ns);
    return strncmp(text, expected, strlen(expected)) == 0 ? 1u : 0u;
}

static uint32_t wm_ready_marker_current(void)
{
    char text[384];
    char expected[384];
    if (wm_ready_marker_read(text, sizeof(text)) == 0u)
        return 0u;
    (void)wm_ready_text(expected, sizeof(expected));
    return strcmp(text, expected) == 0 ? 1u : 0u;
}

static int32_t wm_write_all(int32_t fd, const void *data, size_t bytes)
{
    const uint8_t *cursor = (const uint8_t *)data;
    size_t remaining = bytes;
    while (remaining > 0u) {
        const ssize_t written = write(fd, cursor, remaining);
        if (written < 0) {
            if (errno == EINTR)
                continue;
            return errno != 0 ? (int32_t)errno : EIO;
        }
        if (written == 0)
            return EIO;
        cursor += (size_t)written;
        remaining -= (size_t)written;
    }
    return 0;
}

static int32_t wm_read_all(int32_t fd, void *data, size_t bytes)
{
    uint8_t *cursor = (uint8_t *)data;
    size_t remaining = bytes;
    while (remaining > 0u) {
        const ssize_t got = read(fd, cursor, remaining);
        if (got < 0) {
            if (errno == EINTR)
                continue;
            return -1;
        }
        if (got == 0)
            return -1;
        cursor += (size_t)got;
        remaining -= (size_t)got;
    }
    return 0;
}

static int32_t wm_format_record_path(char *path, size_t capacity, uint32_t rank)
{
    const int32_t n = (int32_t)snprintf(path, capacity, "%s/mesh-%x.rec", weightd_mesh_dir, rank);
    return n > 0 && (size_t)n < capacity ? 1 : 0;
}

static int32_t wm_write_temp_file(const char *temp, const char *path, const void *buf, size_t len)
{
    int32_t fd;
    int32_t err;
    do {
        fd = open(temp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0)
        return (int32_t)errno;
    err = wm_write_all(fd, buf, len);
    (void)close(fd);
    if (err == 0 && rename(temp, path) != 0)
        err = (int32_t)errno;
    if (err != 0)
        (void)unlink(temp);
    return err;
}

static void wm_ready_marker_write(void)
{
    char path[256];
    char temp[264];
    char text[384];
    int32_t length;
    int32_t error;
    int32_t tp_n;
    wm_ready_path(path, sizeof(path));
    tp_n = (int32_t)snprintf(temp, sizeof(temp), "%s.tmp", path);
    length = wm_ready_text(text, sizeof(text));
    if (tp_n <= 0 || (size_t)tp_n >= sizeof(temp)) {
        error = ENAMETOOLONG;
    } else {
        if (length < 0)
            length = 0;
        else if ((size_t)length >= sizeof(text))
            length = (int32_t)sizeof(text) - 1;
        error = wm_write_temp_file(temp, path, text, (size_t)length);
    }
    if (error == 0) {
        weightd_mesh.ready_write_logged = 0u;
        return;
    }
    if (weightd_mesh.ready_write_logged == 0u)
        fprintf(stderr, "WD-MESH-READY-WRITE-FAIL path=%s errno=%" PRId32 "\n", path, error);
    weightd_mesh.ready_write_logged = 1u;
}

static uint32_t wm_ready_marker_remove(uint32_t only_owned)
{
    char path[256];
    if (only_owned != 0u && wm_ready_marker_owned() == 0u)
        return 0u;
    wm_ready_path(path, sizeof(path));
    return unlink(path) == 0 ? 1u : 0u;
}

static void wm_ready_marker_sync(void)
{
    if (weightd_mesh.mesh_ready == 0u)
        (void)wm_ready_marker_remove(0u);
    else if (wm_ready_marker_current() == 0u)
        wm_ready_marker_write();
}

static uint32_t wm_gid_address(const uint8_t *gid)
{
    static const uint8_t mapped[12] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0xffu, 0xffu};
    if (memcmp(gid, mapped, sizeof(mapped)) != 0)
        return 0u;
    return ((uint32_t)gid[12] << 24u) | ((uint32_t)gid[13] << 16u) |
        ((uint32_t)gid[14] << 8u) | (uint32_t)gid[15];
}

static void wm_gid_text(const uint8_t *gid, char *text, size_t bytes)
{
    uint32_t address = wm_gid_address(gid);
    uint32_t index;
    size_t used = 0u;
    if (address != 0u) {
        (void)snprintf(text, bytes, "%u.%u.%u.%u",
            address >> 24u, (address >> 16u) & 0xffu, (address >> 8u) & 0xffu, address & 0xffu);
        return;
    }
    text[0] = '\0';
    for (index = 0u; index < 16u && used + 3u < bytes; index++) {
        (void)snprintf(text + used, bytes - used, "%02x", gid[index]);
        used += 2u;
    }
}

static void wm_phase(const char *name)
{
    uint64_t now = wm_realtime_ns();
    uint64_t elapsed_ms = (now - weightd_mesh_boot_phase_ns) / UINT64_C(1000000);
    fprintf(stderr, "weightd-mesh phase %s at +%" PRIu64 " ms\n", name, elapsed_ms);
}

static SparkStatus wm_write_record(const SparkWeightdMeshRecord *record)
{
    char path[256];
    char temp[280];
    int32_t fd;
    int32_t tp_n;
    (void)mkdir(weightd_mesh_dir, 0755);
    if (!wm_format_record_path(path, sizeof(path), weightd_mesh.local_rank))
        return SPARK_STATUS_INVALID_ARGUMENT;
    tp_n = (int32_t)snprintf(temp, sizeof(temp), "%s.tmp", path);
    if (tp_n <= 0 || (size_t)tp_n >= sizeof(temp))
        return SPARK_STATUS_INVALID_ARGUMENT;
    do {
        fd = open(temp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        fprintf(stderr, "weightd-mesh: open %s failed errno=%d\n", temp, errno);
        return SPARK_STATUS_IO_ERROR;
    }
    if (wm_write_all(fd, record, sizeof(*record)) != 0 || fsync(fd) != 0) {
        (void)close(fd);
        (void)unlink(temp);
        return SPARK_STATUS_IO_ERROR;
    }
    (void)close(fd);
    if (rename(temp, path) != 0) {
        (void)unlink(temp);
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wm_read_peer_record(uint32_t peer_rank, SparkWeightdMeshRecord *record)
{
    char path[256];
    int32_t fd;
    if (!wm_format_record_path(path, sizeof(path), peer_rank))
        return SPARK_STATUS_INVALID_ARGUMENT;
    do {
        fd = open(path, O_RDONLY);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0)
        return SPARK_STATUS_BUSY;
    if (wm_read_all(fd, record, sizeof(*record)) != 0) {
        (void)close(fd);
        return SPARK_STATUS_BUSY;
    }
    (void)close(fd);
    if (record->magic != SPARK_WEIGHTD_MESH_MAGIC) {
        fprintf(stderr, "WD-MESH-ABI-MISMATCH peer=%u magic=%" PRIx64 " expected=%" PRIx64 "\n",
            peer_rank, record->magic, SPARK_WEIGHTD_MESH_MAGIC);
        return SPARK_STATUS_ABI_MISMATCH;
    }
    if (record->rank != peer_rank || record->rank_mask != weightd_mesh.rank_mask) {
        fprintf(stderr, "WD-MESH-GROUP-MISMATCH peer=%u rank=%u mask=%x expected=%x\n",
            peer_rank, record->rank, record->rank_mask, weightd_mesh.rank_mask);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SPARK_STATUS_OK;
}

static int32_t wm_lane_plan_fill_peer(
    uint32_t target, uint32_t peer_rank, SparkWeightdMeshPlanPeer *dst, uint32_t *min_inline)
{
    uint32_t peer = peer_rank < weightd_mesh.local_rank ? peer_rank : peer_rank - 1u;
    uint32_t q_inline;
    struct ibv_mr *rmr;
    struct ibv_mr *smr;
    if (peer >= SPARK_WEIGHTD_MESH_PEERS || weightd_mesh.send_queues[peer].buffer == 0)
        return 0;
    if (weightd_mesh.qp_info[peer].remote_addr == 0u)
        return 0;
    rmr = wm_peer_mr(peer, weightd_mesh.recv_mr, weightd_mesh.pair_recv_mr);
    smr = wm_peer_mr(peer, weightd_mesh.staging_mr, weightd_mesh.pair_staging_mr);
    if (rmr == 0 || smr == 0)
        return 0;
    dst->peer = (uint8_t)peer;
    dst->target = (uint8_t)target;
    dst->pad = 0u;
    dst->rkey_be = htobe32(weightd_mesh.qp_info[peer].rkey);
    dst->recv_lkey_be = htobe32(rmr->lkey);
    dst->staging_lkey_be = htobe32(smr->lkey);
    dst->qpn_shifted = weightd_mesh.send_queues[peer].qpn << 8u;
    dst->remote_base = weightd_mesh.qp_info[peer].remote_addr;
    dst->staging_peer_off = (uint64_t)target * SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES;
    q_inline = weightd_mesh.send_queues[peer].max_inline != 0u
        ? weightd_mesh.send_queues[peer].max_inline
        : SPARK_WEIGHTD_MESH_INLINE_BYTES;
    if (q_inline < *min_inline)
        *min_inline = q_inline;
    return 1;
}

static void wm_lane_plan_build(uint32_t lane)
{
    const SparkWeightdMeshTopology *topology;
    SparkWeightdMeshLanePlan *plan;
    uint32_t step;
    uint32_t count = 0u;
    uint32_t min_inline = UINT32_MAX;
    if (lane >= SPARK_WEIGHTD_MESH_MAX_LANES)
        return;
    topology = &weightd_mesh.lane_topology[lane];
    plan = &weightd_mesh.lane_plan[lane];
    plan->valid = 0u;
    if (topology->rank_count < 2u || weightd_mesh.recv_mr == 0 || weightd_mesh.staging_mr == 0)
        return;
    for (step = 1u; step < topology->rank_count; step++) {
        uint32_t target = SparkWeightdMeshSchedulePeer(
            topology->local_rank, topology->rank_count, step);
        uint32_t peer_rank = topology->physical_ranks[target];
        if (peer_rank == weightd_mesh.local_rank)
            continue;
        if (!wm_lane_plan_fill_peer(target, peer_rank, &plan->peers[count], &min_inline))
            return;
        count++;
    }
    plan->degree = topology->rank_count;
    plan->local_rank = topology->local_rank;
    plan->all_peers_mask = ((1u << topology->rank_count) - 1u) & ~(1u << topology->local_rank);
    plan->peer_count = count;
    plan->min_max_inline = min_inline == UINT32_MAX ? 0u : min_inline;
    plan->valid = count != 0u ? 1u : 0u;
}

static void wm_lane_plan_refresh_all(void)
{
    uint32_t lane;
    for (lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++)
        wm_lane_plan_build(lane);
}

static uint32_t wm_bf_doorbell_clashes(uint32_t peer, const SparkWeightdMeshSendQueue *queue)
{
    uint32_t other;
    for (other = 0u; other < peer; other++) {
        const SparkWeightdMeshSendQueue *prev = &weightd_mesh.send_queues[other];
        if (weightd_mesh.send_qps[other] == 0 || prev->combining_bytes == 0u)
            continue;
        if (prev->doorbell == queue->doorbell)
            return 1u;
    }
    return 0u;
}

static void wm_rebuild_fast_maps(void)
{
    uint32_t peer;
    uint32_t unique = 1u;
    uint32_t has_bf = 0u;
    memset(weightd_mesh.qpn_map, SPARK_WEIGHTD_MESH_QPN_MAP_EMPTY, sizeof(weightd_mesh.qpn_map));
    for (peer = 0u; peer < SPARK_WEIGHTD_MESH_PEERS; peer++) {
        const SparkWeightdMeshSendQueue *queue = &weightd_mesh.send_queues[peer];
        uint32_t which;
        uint32_t slot;
        if (weightd_mesh.send_qps[peer] == 0 || queue->buffer == 0)
            continue;
        which = queue->completion_queue < 2u ? queue->completion_queue : 0u;
        slot = queue->qpn & (SPARK_WEIGHTD_MESH_QPN_MAP_SIZE - 1u);
        weightd_mesh.qpn_map[which][slot] =
            weightd_mesh.qpn_map[which][slot] == SPARK_WEIGHTD_MESH_QPN_MAP_EMPTY
            ? (uint8_t)peer : SPARK_WEIGHTD_MESH_QPN_MAP_COLLISION;
        if (queue->combining_bytes == 0u)
            continue;
        has_bf = 1u;
        if (unique != 0u && wm_bf_doorbell_clashes(peer, queue) != 0u)
            unique = 0u;
    }
    weightd_mesh.bf_all_unique = (has_bf != 0u && unique != 0u) ? 1u : 0u;
    wm_lane_plan_refresh_all();
}

static SparkWeightdMeshHybridCtrl *wm_hybrid_ctrl_ptr(void)
{
    if (weightd_mesh.recv_buffer == 0)
        return 0;
    return (SparkWeightdMeshHybridCtrl *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET);
}

static uint32_t wm_shm_offset(const void *ptr, size_t bytes)
{
    uintptr_t base;
    uintptr_t addr;
    uintptr_t end;
    if (weightd_mesh.hybrid_shm.base == 0 || ptr == 0 || bytes == 0u)
        return SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE;
    base = (uintptr_t)weightd_mesh.hybrid_shm.base;
    addr = (uintptr_t)ptr;
    end = base + (uintptr_t)weightd_mesh.hybrid_shm.bytes;
    if (addr < base || addr > end || bytes > (size_t)(end - addr))
        return SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE;
    return (uint32_t)(addr - base);
}

static void wm_shm_slab_release(uint32_t unmap_region)
{
    if (weightd_mesh.hybrid_shm.path[0] != '\0') {
        (void)unlink(weightd_mesh.hybrid_shm.path);
        weightd_mesh.hybrid_shm.path[0] = '\0';
    }
    if (unmap_region != 0u && weightd_mesh.hybrid_shm.base != 0) {
        (void)munmap(weightd_mesh.hybrid_shm.base, (size_t)weightd_mesh.hybrid_shm.bytes);
        weightd_mesh.hybrid_shm.base = 0;
    }
    if (weightd_mesh.hybrid_shm.fd >= 0) {
        (void)close(weightd_mesh.hybrid_shm.fd);
        weightd_mesh.hybrid_shm.fd = -1;
    }
}

static int32_t wm_shm_open_file(uint32_t rank)
{
    int32_t fd;
    (void)snprintf(weightd_mesh.hybrid_shm.path, sizeof(weightd_mesh.hybrid_shm.path),
        "/dev/shm/spark-mesh-sq-%x-%" PRId64 "-%" PRIu64,
        rank, (int64_t)getpid(), weightd_mesh.boot_ns);
    fd = open(weightd_mesh.hybrid_shm.path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0 && (errno == ENOENT || errno == EROFS || errno == EACCES)) {
        (void)snprintf(weightd_mesh.hybrid_shm.path, sizeof(weightd_mesh.hybrid_shm.path),
            "/tmp/spark-mesh-sq-%x-%" PRId64 "-%" PRIu64,
            rank, (int64_t)getpid(), weightd_mesh.boot_ns);
        fd = open(weightd_mesh.hybrid_shm.path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    }
    return fd;
}

static void wm_shm_slab_init(uint32_t rank)
{
    const char *env = getenv("SPARK_WEIGHTD_MESH_HYBRID");
    const char *verify_env = getenv("SPARK_WEIGHTD_MESH_HYBRID_VERIFY");
    int64_t ps;
    int32_t fd;
    void *mapped;
    weightd_mesh.hybrid_shm.fd = -1;
    weightd_mesh.hybrid_verify =
        (verify_env != 0 && verify_env[0] != '\0' && strcmp(verify_env, "0") != 0) ? 1u : 0u;
    if (env != 0 && strcmp(env, "0") == 0)
        return;
    ps = (int64_t)sysconf(_SC_PAGESIZE);
    weightd_mesh.hybrid_shm.page_size = ps > INT64_C(4096) ? (uint32_t)ps : 4096u;
    fd = wm_shm_open_file(rank);
    if (fd < 0) {
        weightd_mesh.hybrid_shm.path[0] = '\0';
        return;
    }
    mapped = ftruncate(fd, (off_t)SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES) == 0
        ? mmap(0, SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
        : MAP_FAILED;
    if (mapped == MAP_FAILED) {
        (void)close(fd);
        (void)unlink(weightd_mesh.hybrid_shm.path);
        weightd_mesh.hybrid_shm.path[0] = '\0';
        return;
    }
    memset(mapped, 0, SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES);
    weightd_mesh.hybrid_shm.base = (uint8_t *)mapped;
    weightd_mesh.hybrid_shm.bytes = SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES;
    weightd_mesh.hybrid_shm.dbr_cursor = 0u;
    weightd_mesh.hybrid_shm.sq_cursor = SPARK_WEIGHTD_MESH_HYBRID_DBR_ARENA_BYTES;
    weightd_mesh.hybrid_shm.entry_count = 0u;
    weightd_mesh.hybrid_shm.fd = fd;
    weightd_mesh.hybrid_shm_gen = weightd_mesh.boot_ns != 0u ? weightd_mesh.boot_ns : 1u;
}

#if defined(IBV_ALLOCATOR_USE_DEFAULT) || defined(SPARK_WEIGHTD_MESH_DIR)
static void *wm_shm_reuse_entry(
    SparkWeightdMeshShmSlab *slab, uint32_t is_dbr, uint32_t span, uint32_t align, size_t size)
{
    uint32_t i;
    for (i = 0u; i < slab->entry_count; i++) {
        SparkWeightdMeshShmAllocEntry *e = &slab->entries[i];
        if (e->in_use == 0u && e->is_dbr == is_dbr && e->bytes >= span &&
            (e->offset & (align - 1u)) == 0u) {
            e->in_use = 1u;
            memset(slab->base + e->offset, 0, size);
            return slab->base + e->offset;
        }
    }
    return 0;
}

static void *wm_shm_slab_alloc(SparkWeightdMeshShmSlab *slab, size_t size, size_t alignment)
{
    uint32_t is_dbr;
    uint32_t min_align;
    uint32_t align;
    uint32_t span;
    uint32_t cursor;
    uint32_t off;
    uint32_t limit;
    void *reused;
    if (slab == 0 || slab->base == 0 || size == 0u || size > 1048576u)
        return 0;
    if (alignment != 0u && (alignment & (alignment - 1u)) != 0u)
        return 0;
    is_dbr = size <= 64u ? 1u : 0u;
    min_align = is_dbr != 0u ? 64u : slab->page_size;
    align = alignment > min_align ? (uint32_t)alignment : min_align;
    span = (uint32_t)((size + min_align - 1u) & ~(size_t)(min_align - 1u));
    reused = wm_shm_reuse_entry(slab, is_dbr, span, align, size);
    if (reused != 0)
        return reused;
    if (slab->entry_count >= SPARK_WEIGHTD_MESH_HYBRID_ALLOC_MAX)
        return 0;
    cursor = is_dbr != 0u ? slab->dbr_cursor : slab->sq_cursor;
    off = (cursor + align - 1u) & ~(align - 1u);
    limit = is_dbr != 0u ? SPARK_WEIGHTD_MESH_HYBRID_DBR_ARENA_BYTES : (uint32_t)slab->bytes;
    if (off > limit || span > limit - off)
        return 0;
    slab->entries[slab->entry_count] =
        (SparkWeightdMeshShmAllocEntry){off, span, 1u, (uint8_t)is_dbr, 0u};
    slab->entry_count++;
    if (is_dbr != 0u)
        slab->dbr_cursor = off + span;
    else
        slab->sq_cursor = off + span;
    memset(slab->base + off, 0, size);
    return slab->base + off;
}

static void wm_shm_trim_top(SparkWeightdMeshShmSlab *slab, uint32_t i)
{
    const SparkWeightdMeshShmAllocEntry *e = &slab->entries[i];
    if (i + 1u != slab->entry_count)
        return;
    if (e->is_dbr != 0u && e->offset + e->bytes == slab->dbr_cursor) {
        slab->dbr_cursor = e->offset;
        slab->entry_count--;
    } else if (e->is_dbr == 0u && e->offset + e->bytes == slab->sq_cursor) {
        slab->sq_cursor = e->offset;
        slab->entry_count--;
    }
}

static void wm_shm_slab_free(SparkWeightdMeshShmSlab *slab, void *ptr)
{
    uint32_t i;
    uint32_t off;
    if (slab == 0 || slab->base == 0 || ptr == 0)
        return;
    if ((uintptr_t)ptr < (uintptr_t)slab->base ||
        (uintptr_t)ptr >= (uintptr_t)(slab->base + slab->bytes))
        return;
    off = (uint32_t)((uintptr_t)ptr - (uintptr_t)slab->base);
    for (i = 0u; i < slab->entry_count; i++) {
        if (slab->entries[i].offset == off && slab->entries[i].in_use != 0u) {
            slab->entries[i].in_use = 0u;
            wm_shm_trim_top(slab, i);
            return;
        }
    }
}
#endif

#ifdef IBV_ALLOCATOR_USE_DEFAULT
static void *wm_shm_alloc_cb(
    struct ibv_pd *pd, void *pd_context, size_t size, size_t alignment, uint64_t resource_type)
{
    void *ptr;
    (void)pd;
    (void)resource_type;
    ptr = wm_shm_slab_alloc((SparkWeightdMeshShmSlab *)pd_context, size, alignment);
    return ptr != 0 ? ptr : IBV_ALLOCATOR_USE_DEFAULT;
}

static void wm_shm_free_cb(
    struct ibv_pd *pd, void *pd_context, void *ptr, uint64_t resource_type)
{
    (void)pd;
    (void)resource_type;
    wm_shm_slab_free((SparkWeightdMeshShmSlab *)pd_context, ptr);
}
#endif

static void wm_hybrid_header_init(void)
{
    SparkWeightdMeshHybridCtrl *ctrl = wm_hybrid_ctrl_ptr();
    if (ctrl == 0)
        return;
    memset(ctrl, 0, sizeof(*ctrl));
    if (weightd_mesh.hybrid_shm.base == 0)
        return;
    ctrl->magic = SPARK_WEIGHTD_MESH_HYBRID_MAGIC;
    ctrl->version = SPARK_WEIGHTD_MESH_HYBRID_VERSION;
    ctrl->shm_generation = weightd_mesh.hybrid_shm_gen;
    ctrl->shm_bytes = weightd_mesh.hybrid_shm.bytes;
    ctrl->recv_iova_base = (uint64_t)(uintptr_t)weightd_mesh.recv_buffer;
    ctrl->staging_iova_base = (uint64_t)(uintptr_t)weightd_mesh.staging_buffer;
    ctrl->owner_lane = UINT32_MAX;
    ctrl->owner_band = UINT32_MAX;
    memcpy(ctrl->shm_path, weightd_mesh.hybrid_shm.path, sizeof(ctrl->shm_path));
}

#endif
