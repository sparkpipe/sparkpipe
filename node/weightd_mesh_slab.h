#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_SLAB_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_SLAB_H
#include "sparkpipe/spark_dry.h"
#include "weightd_mesh_types.h"

static int32_t wm_ensure_mesh_dir(void)
{
    struct stat st;
    if (!weightd_mesh_dir || !*weightd_mesh_dir)
        return -1;
    (void)mkdir(weightd_mesh_dir, 0700u);
    if (lstat(weightd_mesh_dir, &st) || !S_ISDIR(st.st_mode))
        return -1;
    return (st.st_uid == geteuid() && !(st.st_mode & 0077u)) ? 0 : -1;
}

static int32_t wm_open_reg_read(const char *path)
{
    struct stat st;
    int32_t fd;
    do {
        fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0)
        return -1;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0077u)) {
        close(fd);
        errno = EACCES;
        return -1;
    }
    return fd;
}

static uint32_t wm_ready_marker_read(char *text, size_t bytes)
{
    char path[256];
    if (wm_ensure_mesh_dir())
        return 0u;
    wm_ready_path(path, sizeof path);
    int32_t fd = wm_open_reg_read(path);
    ssize_t got = fd >= 0 ? read(fd, text, bytes - 1u) : -1;
    if (fd >= 0)
        close(fd);
    if (got <= 0)
        return 0u;
    text[got] = '\0';
    return 1u;
}

static int32_t wm_ready_text(char *text, size_t bytes)
{
    char ports[160];
    wm_ports_text(weightd_mesh.ports, ports, sizeof ports);
    return snprintf(text, bytes,
        "weightd-ready v1 pid=%" PRId64 " boot_ns=%" PRIu64 " rank=%u rank_mask=0x%04x ports=%s degraded=0x%04x\n",
        (int64_t)getpid(), weightd_mesh.boot_ns, weightd_mesh.local_rank,
        weightd_mesh.rank_mask, ports, wm_degraded_mask());
}

static uint32_t wm_ready_match(uint32_t full)
{
    char text[384], exp[384];
    if (!wm_ready_marker_read(text, sizeof text))
        return 0u;
    if (full) {
        wm_ready_text(exp, sizeof exp);
        return !strcmp(text, exp);
    }
    SP_SN(exp, "weightd-ready v1 pid=%" PRId64 " boot_ns=%" PRIu64 " ", (int64_t)getpid(), weightd_mesh.boot_ns);
    return !strncmp(text, exp, strlen(exp));
}
#define wm_ready_marker_owned() wm_ready_match(0u)
#define wm_ready_marker_current() wm_ready_match(1u)

static int32_t wm_write_all(int32_t fd, const void *data, size_t bytes)
{
    const uint8_t *p = (const uint8_t *)data;
    while (bytes) {
        ssize_t w = write(fd, p, bytes);
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0)
            return w < 0 && errno ? errno : EIO;
        p += (size_t)w;
        bytes -= (size_t)w;
    }
    return 0;
}

static int32_t wm_read_all(int32_t fd, void *data, size_t bytes)
{
    uint8_t *p = (uint8_t *)data;
    while (bytes) {
        ssize_t r = read(fd, p, bytes);
        if (r < 0 && errno == EINTR)
            continue;
        if (r <= 0)
            return -1;
        p += (size_t)r;
        bytes -= (size_t)r;
    }
    return 0;
}

static int32_t wm_format_record_path(char *path, size_t cap, uint32_t rank)
{
    int32_t n = snprintf(path, cap, "%s/mesh-%x.rec", weightd_mesh_dir, rank);
    return n > 0 && (size_t)n < cap;
}

static int32_t wm_write_atomic_0600(const char *tmp, const char *path, const void *buf, size_t len, uint32_t sync_d)
{
    int32_t fd, err;
    if (wm_ensure_mesh_dir())
        return EACCES;
    unlink(tmp);
    fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600u);
    if (fd < 0)
        return errno ? errno : EIO;
    err = fchmod(fd, 0600u) ? errno : wm_write_all(fd, buf, len);
    if (!err && sync_d && fsync(fd))
        err = errno;
    close(fd);
    if (!err && (sync_d > 1u ? link(tmp, path) : rename(tmp, path)))
        err = errno;
    if (err || sync_d > 1u)
        unlink(tmp);
    return err;
}

static void wm_ready_marker_write(void)
{
    char path[256], tmp[264], text[384];
    wm_ready_path(path, sizeof path);
    int32_t tn = SP_SN(tmp, "%s.tmp", path), len = wm_ready_text(text, sizeof text);
    size_t n = len > 0 ? (size_t)len : 0u;
    if (n >= sizeof text)
        n = sizeof text - 1u;
    int32_t err = (tn <= 0 || (size_t)tn >= sizeof tmp)
        ? ENAMETOOLONG : wm_write_atomic_0600(tmp, path, text, n, 0u);
    if (!err) {
        weightd_mesh.ready_write_logged = 0u;
        return;
    }
    if (!weightd_mesh.ready_write_logged)
        SP_ERR("WD-MESH-READY-WRITE-FAIL path=%s errno=%d\n", path, err);
    weightd_mesh.ready_write_logged = 1u;
}

static uint32_t wm_ready_marker_remove(uint32_t only_owned)
{
    char path[256];
    if (only_owned && !wm_ready_marker_owned())
        return 0u;
    wm_ready_path(path, sizeof path);
    return unlink(path) == 0;
}

static uint32_t wm_gid_address(const uint8_t *gid)
{
    static const uint8_t map[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xffu, 0xffu};
    return memcmp(gid, map, sizeof map) ? 0u
        : (((uint32_t)gid[12] << 24u) | ((uint32_t)gid[13] << 16u) | ((uint32_t)gid[14] << 8u) | gid[15]);
}

static void wm_gid_text(const uint8_t *gid, char *text, size_t bytes)
{
    uint32_t a = wm_gid_address(gid);
    if (a) {
        snprintf(text, bytes, "%u.%u.%u.%u", a >> 24u, (a >> 16u) & 0xffu, (a >> 8u) & 0xffu, a & 0xffu);
        return;
    }
    text[0] = '\0';
    for (uint32_t i = 0u; i < 16u && (size_t)i * 2u + 3u < bytes; i++)
        snprintf(text + (size_t)i * 2u, bytes - (size_t)i * 2u, "%02x", gid[i]);
}

static void wm_phase(const char *name)
{
    SP_ERR("weightd-mesh phase %s at +%" PRIu64 " ms\n", name, (WM_NOW - weightd_mesh_boot_phase_ns) / 1000000u);
}

static int32_t wm_resolve_dir_key(uint8_t key[128], size_t *klen)
{
    char kp[272], kt[304];
    if (wm_ensure_mesh_dir() || SP_SN(kp, "%s/.mesh.key", weightd_mesh_dir) <= 0 ||
        SP_SN(kt, "%s.tmp.%d", kp, (int32_t)getpid()) <= 0)
        return -1;
    int32_t fd = wm_open_reg_read(kp);
    if (fd < 0 && errno == ENOENT) {
        int32_t ufd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
        int32_t err = (ufd < 0 || wm_read_all(ufd, key, 32u)) ? EIO : 0;
        if (ufd >= 0)
            close(ufd);
        if (!err)
            err = wm_write_atomic_0600(kt, kp, key, 32u, 2u);
        if (!err)
            return *klen = 32u, 0;
        if (err == EEXIST)
            fd = wm_open_reg_read(kp);
    }
    if (fd < 0)
        return -1;
    int32_t rc = wm_read_all(fd, key, 32u);
    close(fd);
    return *klen = 32u, rc;
}

static int32_t wm_read_hmac_file(const char *kf, uint8_t key[128], size_t *klen)
{
    uint8_t b[128] = {0};
    int32_t fd = wm_open_reg_read(kf), rc = -1;
    ssize_t n = fd >= 0 ? read(fd, b, sizeof b) : -1;
    if (fd >= 0)
        close(fd);
    while (n > 0 && (b[n - 1] == '\n' || b[n - 1] == '\r'))
        n--;
    if (n >= 16) {
        memcpy(key, b, *klen = (size_t)n);
        rc = 0;
    }
    SP_Z0(b);
    return rc;
}

static int32_t wm_resolve_hmac_key(uint8_t key[128], size_t *klen)
{
    const char *kf = getenv("SPARK_WEIGHTD_MESH_HMAC_KEY_FILE"), *kv = getenv("SPARK_WEIGHTD_MESH_HMAC_KEY");
    if (kf && *kf)
        return wm_read_hmac_file(kf, key, klen);
    if (kv && *kv) {
        size_t n = strlen(kv);
        if (n < 16u)
            return -1;
        memcpy(key, kv, *klen = n > 128u ? 128u : n);
        return 0;
    }
    const char *req = getenv("SPARK_WEIGHTD_MESH_REQUIRE_HMAC");
    return (req && !strcmp(req, "1")) ? -1 : wm_resolve_dir_key(key, klen);
}

static int32_t wm_mac_record(const SparkWeightdMeshRecord *rec, uint8_t out[32])
{
    static const char dom[] = "SPARKPIPE-WM-REC-V1";
    uint8_t key[128];
    size_t klen = 0u;
    SparkHmacSha256 hm;
    if (wm_resolve_hmac_key(key, &klen))
        return -1;
    spark_hmac_init(&hm, key, klen);
    spark_hmac_update(&hm, dom, sizeof dom - 1u);
    spark_hmac_update(&hm, rec, offsetof(SparkWeightdMeshRecord, hmac));
    spark_hmac_final(&hm, out);
    SP_Z0(key);
    return 0;
}

#define wm_sign_record(r) wm_mac_record((r), (r)->hmac)

static uint32_t wm_record_hmac_ok(const SparkWeightdMeshRecord *rec)
{
    uint8_t want[32];
    return !wm_mac_record(rec, want) && spark_ct_eq32(rec->hmac, want);
}

static SparkStatus wm_write_record(const SparkWeightdMeshRecord *record)
{
    SparkWeightdMeshRecord sr = *record;
    char path[256], tmp[280];
    if (!wm_format_record_path(path, sizeof path, weightd_mesh.local_rank))
        return SPARK_STATUS_INVALID_ARGUMENT;
    int32_t tn = SP_SN(tmp, "%s.tmp", path);
    if (tn <= 0 || (size_t)tn >= sizeof tmp)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (wm_sign_record(&sr) || wm_write_atomic_0600(tmp, path, &sr, sizeof sr, 1u))
        return SPARK_STATUS_IO_ERROR;
    return SPARK_STATUS_OK;
}

static SparkStatus wm_read_peer_record(uint32_t peer_rank, SparkWeightdMeshRecord *rec)
{
    char path[256];
    if (!wm_format_record_path(path, sizeof path, peer_rank) || wm_ensure_mesh_dir())
        return SPARK_STATUS_INVALID_ARGUMENT;
    int32_t fd = wm_open_reg_read(path);
    if (fd < 0)
        return errno == ENOENT ? SPARK_STATUS_BUSY : SPARK_STATUS_INVALID_ARGUMENT;
    int32_t bad = wm_read_all(fd, rec, sizeof *rec);
    close(fd);
    if (bad)
        return SPARK_STATUS_BUSY;
    if (rec->magic != SPARK_WEIGHTD_MESH_MAGIC) {
        SP_ERR("WD-MESH-ABI-MISMATCH peer=%u magic=%" PRIx64 " expected=%" PRIx64 "\n",
            peer_rank, rec->magic, SPARK_WEIGHTD_MESH_MAGIC);
        return SPARK_STATUS_ABI_MISMATCH;
    }
    if (rec->rank != peer_rank || rec->rank_mask != weightd_mesh.rank_mask) {
        SP_ERR("WD-MESH-GROUP-MISMATCH peer=%u rank=%u mask=%x expected=%x\n",
            peer_rank, rec->rank, rec->rank_mask, weightd_mesh.rank_mask);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (!wm_record_hmac_ok(rec)) {
        SP_ERR("WD-MESH-HMAC-MISMATCH peer=%u\n", peer_rank);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SPARK_STATUS_OK;
}

static int32_t wm_fill_plan_peer(uint32_t tgt, uint32_t pr, SparkWeightdMeshPlanPeer *dst, uint32_t *min_inl)
{
    uint32_t peer = pr < weightd_mesh.local_rank ? pr : pr - 1u;
    if (peer >= SPARK_WEIGHTD_MESH_PEERS || !WM_SQ(peer)->buffer || !weightd_mesh.qp_info[peer].remote_addr)
        return 0;
    struct ibv_mr *rmr = wm_peer_mr(peer, weightd_mesh.recv_mr, weightd_mesh.pair_recv_mr);
    struct ibv_mr *smr = wm_peer_mr(peer, weightd_mesh.staging_mr, weightd_mesh.pair_staging_mr);
    if (!rmr || !smr)
        return 0;
    *dst = (SparkWeightdMeshPlanPeer){
        (uint8_t)peer, (uint8_t)tgt, 0u, htobe32(weightd_mesh.qp_info[peer].rkey),
        htobe32(rmr->lkey), htobe32(smr->lkey), WM_SQ(peer)->qpn << 8u,
        weightd_mesh.qp_info[peer].remote_addr, (uint64_t)tgt * SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES
    };
    uint32_t qi = WM_SQ(peer)->max_inline ? WM_SQ(peer)->max_inline : SPARK_WEIGHTD_MESH_INLINE_BYTES;
    if (qi < *min_inl)
        *min_inl = qi;
    return 1;
}

static void wm_lane_plan_build(uint32_t lane)
{
    if (lane >= SPARK_WEIGHTD_MESH_MAX_LANES)
        return;
    const SparkWeightdMeshTopology *t = &weightd_mesh.lane_topology[lane];
    SparkWeightdMeshLanePlan *plan = WM_LP(lane);
    uint32_t cnt = 0u, min_inl = UINT32_MAX;
    plan->valid = 0u;
    if (t->rank_count < 2u || !weightd_mesh.recv_mr || !weightd_mesh.staging_mr)
        return;
    for (uint32_t step = 1u; step < t->rank_count; step++) {
        uint32_t tgt = SparkWeightdMeshSchedulePeer(t->local_rank, t->rank_count, step);
        uint32_t pr = t->physical_ranks[tgt];
        if (pr != weightd_mesh.local_rank) {
            if (!wm_fill_plan_peer(tgt, pr, &plan->peers[cnt++], &min_inl))
                return;
        }
    }
    plan->degree = t->rank_count;
    plan->local_rank = t->local_rank;
    plan->all_peers_mask = ((1u << t->rank_count) - 1u) & ~(1u << t->local_rank);
    plan->peer_count = cnt;
    plan->min_max_inline = min_inl == UINT32_MAX ? 0u : min_inl;
    plan->valid = cnt != 0u;
}

#define wm_lane_plan_refresh_all() do { SP_FOR(l_, SPARK_WEIGHTD_MESH_MAX_LANES) wm_lane_plan_build(l_); } while (0)

static uint32_t wm_bf_clash(uint32_t peer, const SparkWeightdMeshSendQueue *q)
{
    SP_FOR(o, peer) {
        if (weightd_mesh.send_qps[o] && WM_SQ(o)->combining_bytes && WM_SQ(o)->doorbell == q->doorbell)
            return 1u;
    }
    return 0u;
}

static void wm_rebuild_fast_maps(void)
{
    uint32_t uniq = 1u, has_bf = 0u;
    memset(weightd_mesh.qpn_map, SPARK_WEIGHTD_MESH_QPN_MAP_EMPTY, sizeof weightd_mesh.qpn_map);
    SP_FOR(peer, SPARK_WEIGHTD_MESH_PEERS) {
        const SparkWeightdMeshSendQueue *q = WM_SQ(peer);
        if (!weightd_mesh.send_qps[peer] || !q->buffer)
            continue;
        uint8_t *cell = &weightd_mesh.qpn_map[q->completion_queue < 2u ? q->completion_queue : 0u]
            [q->qpn & (SPARK_WEIGHTD_MESH_QPN_MAP_SIZE - 1u)];
        *cell = *cell == SPARK_WEIGHTD_MESH_QPN_MAP_EMPTY ? (uint8_t)peer : SPARK_WEIGHTD_MESH_QPN_MAP_COLLISION;
        if (q->combining_bytes) {
            has_bf = 1u;
            if (uniq && wm_bf_clash(peer, q))
                uniq = 0u;
        }
    }
    weightd_mesh.bf_all_unique = has_bf && uniq;
    wm_lane_plan_refresh_all();
}

static SparkWeightdMeshHybridCtrl *wm_hybrid_ctrl_ptr(void)
{
    return weightd_mesh.recv_buffer ? (SparkWeightdMeshHybridCtrl *)((uint8_t *)weightd_mesh.recv_buffer +
        SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET) : 0;
}

static uint32_t wm_hybrid_owner_cell(uint32_t *cell_out)
{
    uint32_t l = weightd_mesh.hybrid_owner_lane, b = weightd_mesh.hybrid_owner_band;
    if (!wm_hybrid_ctrl_ptr() || l >= SPARK_WEIGHTD_MESH_MAX_LANES || b >= SPARK_WEIGHTD_MESH_BANDS)
        return 0u;
    const SparkWeightdMeshLanePlan *p = WM_LP(l);
    if (!p->valid || p->local_rank >= SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
        return 0u;
    *cell_out = b * SPARK_WEIGHTD_MESH_RANKS_PER_BAND + p->local_rank;
    return 1u;
}

static uint32_t wm_shm_offset(const void *ptr, size_t bytes)
{
    uintptr_t b = (uintptr_t)weightd_mesh.hybrid_shm.base, a = (uintptr_t)ptr;
    uintptr_t e = b + (uintptr_t)weightd_mesh.hybrid_shm.bytes;
    if (!b || !a || !bytes)
        return SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE;
    return (a < b || a > e || bytes > (size_t)(e - a)) ? SPARK_WEIGHTD_MESH_HYBRID_OFFSET_NONE : (uint32_t)(a - b);
}

static void wm_shm_slab_release(uint32_t unmap_r)
{
    SparkWeightdMeshShmSlab *s = &weightd_mesh.hybrid_shm;
    if (s->path[0]) {
        unlink(s->path);
        s->path[0] = '\0';
    }
    if (unmap_r && s->base) {
        munmap(s->base, (size_t)s->bytes);
        s->base = 0;
    }
    if (s->fd >= 0) {
        close(s->fd);
        s->fd = -1;
    }
}

static void wm_shm_slab_init(uint32_t rank)
{
    SparkWeightdMeshShmSlab *s = &weightd_mesh.hybrid_shm;
    const char *env = getenv("SPARK_WEIGHTD_MESH_HYBRID");
    s->fd = -1;
    weightd_mesh.hybrid_verify = 1u;
    if (env && !strcmp(env, "0"))
        return;
    int64_t ps = (int64_t)sysconf(_SC_PAGESIZE);
    s->page_size = ps > 4096 ? (uint32_t)ps : 4096u;
    static const char *const dirs[2] = {"/dev/shm", "/tmp"};
    int32_t fd = -1;
    SP_FOR(d, 2u) {
        if (d && !(errno == ENOENT || errno == EROFS || errno == EACCES))
            break;
        SP_SN(s->path, "%s/spark-mesh-sq-%x-%" PRId64 "-%" PRIu64,
            dirs[d], rank, (int64_t)getpid(), weightd_mesh.boot_ns);
        fd = open(s->path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd >= 0)
            break;
    }
    if (fd < 0) {
        s->path[0] = '\0';
        return;
    }
    (void)fchmod(fd, 0600u);
    void *m = !ftruncate(fd, (off_t)SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES)
        ? mmap(0, SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    if (m == MAP_FAILED) {
        close(fd);
        unlink(s->path);
        s->path[0] = '\0';
        return;
    }
    memset(m, 0, SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES);
    s->base = (uint8_t *)m;
    s->bytes = SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES;
    s->dbr_cursor = s->entry_count = 0u;
    s->sq_cursor = SPARK_WEIGHTD_MESH_HYBRID_DBR_ARENA_BYTES;
    s->fd = fd;
    weightd_mesh.hybrid_shm_gen = weightd_mesh.boot_ns ? weightd_mesh.boot_ns : 1u;
}

static void *wm_shm_slab_alloc(SparkWeightdMeshShmSlab *s, size_t size, size_t alignment)
{
    if (!s || !s->base || !size || size > 1048576u)
        return 0;
    if (alignment && (alignment & (alignment - 1u)))
        return 0;
    uint32_t is_dbr = size <= 64u, min_a = is_dbr ? 64u : s->page_size;
    uint32_t align = alignment > min_a ? (uint32_t)alignment : min_a, span = (uint32_t)((size + min_a - 1u) & ~(
        size_t)(min_a - 1u));
    SP_FOR(i, s->entry_count) {
        SparkWeightdMeshShmAllocEntry *e = &s->entries[i];
        if (!e->in_use && e->is_dbr == is_dbr && e->bytes >= span && !(e->offset & (align - 1u))) {
            e->in_use = 1u;
            return memset(s->base + e->offset, 0, size);
        }
    }
    uint32_t off = ((is_dbr ? s->dbr_cursor : s->sq_cursor) + align - 1u) & ~(align - 1u), lim = is_dbr
        ? SPARK_WEIGHTD_MESH_HYBRID_DBR_ARENA_BYTES : (uint32_t)s->bytes;
    if (s->entry_count >= SPARK_WEIGHTD_MESH_HYBRID_ALLOC_MAX || off > lim || span > lim - off)
        return 0;
    s->entries[s->entry_count++] = (SparkWeightdMeshShmAllocEntry){off, span, 1u, (uint8_t)is_dbr, 0u};
    if (is_dbr)
        s->dbr_cursor = off + span;
    else
        s->sq_cursor = off + span;
    return memset(s->base + off, 0, size);
}

static inline void wm_shm_slab_free(SparkWeightdMeshShmSlab *s, void *ptr)
{
    if (!s || !s->base || (uint8_t *)ptr < s->base || (uint8_t *)ptr >= s->base + s->bytes)
        return;
    uint32_t off = (uint32_t)((uint8_t *)ptr - s->base);
    SP_FOR(i, s->entry_count) {
        SparkWeightdMeshShmAllocEntry *e = &s->entries[i];
        if (e->offset == off && e->in_use) {
            e->in_use = 0u;
            uint32_t *cur = e->is_dbr ? &s->dbr_cursor : &s->sq_cursor;
            if (i + 1u == s->entry_count && e->offset + e->bytes == *cur) {
                *cur = e->offset;
                s->entry_count--;
            }
            return;
        }
    }
}

static void wm_hybrid_header_init(void)
{
    SparkWeightdMeshHybridCtrl *c = wm_hybrid_ctrl_ptr();
    if (!c)
        return;
    memset(c, 0, sizeof *c);
    if (!weightd_mesh.hybrid_shm.base)
        return;
    c->magic = SPARK_WEIGHTD_MESH_HYBRID_MAGIC;
    c->version = SPARK_WEIGHTD_MESH_HYBRID_VERSION;
    c->shm_generation = weightd_mesh.hybrid_shm_gen;
    c->shm_bytes = weightd_mesh.hybrid_shm.bytes;
    c->recv_iova_base = (uint64_t)(uintptr_t)weightd_mesh.recv_buffer;
    c->staging_iova_base = (uint64_t)(uintptr_t)weightd_mesh.staging_buffer;
    c->owner_lane = c->owner_band = UINT32_MAX;
    memcpy(c->shm_path, weightd_mesh.hybrid_shm.path, sizeof c->shm_path);
}

#endif
