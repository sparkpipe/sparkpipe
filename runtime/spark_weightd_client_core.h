#ifndef SPARKPIPE_WEIGHTD_CLIENT_CORE_H
#define SPARKPIPE_WEIGHTD_CLIENT_CORE_H

typedef struct WdCliFrame {
    uint32_t kind;
    void *req;
    uint32_t req_bytes;
    void *resp;
    uint32_t resp_bytes;
    uint64_t timeout_ns;
} WdCliFrame;

typedef struct WdCliFdFrame {
    WdCliFrame base;
    int32_t *fds;
    uint32_t fds_cap;
    uint32_t received;
    uint32_t close_on_schema;
} WdCliFdFrame;

static SparkStatus wd_deadline_rem(uint64_t deadline_ns, int32_t *timeout_ms) {
    uint64_t now = wd_now_ns();
    uint64_t rem_ms;
    if (now == 0ull)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    if (now >= deadline_ns)
        SPARK_FAIL(SPARK_STATUS_BUSY);
    rem_ms = (deadline_ns - now) / UINT64_C(1000000) + UINT64_C(1);
    *timeout_ms = rem_ms > (uint64_t)INT32_MAX ? INT32_MAX : (int32_t)rem_ms;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_exchange_frame(SparkWeightdClient *client, const WdCliFrame *f) {
    const SparkWeightdIpcHeader *req_hdr = (const SparkWeightdIpcHeader *)f->req;
    SparkWeightdIpcHeader *res_hdr = (SparkWeightdIpcHeader *)f->resp;
    uint64_t now = wd_now_ns();
    uint64_t timeout = f->timeout_ns != 0ull ? f->timeout_ns : SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS;
    uint64_t deadline;
    SparkStatus status;
    if (client == 0 || client->fd < 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (now == 0ull || timeout > UINT64_MAX - now) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    deadline = now + timeout;
    status = wd_sock_send_before(client->fd, f->req, f->req_bytes, deadline);
    if (status == SPARK_STATUS_OK) {
        status = wd_sock_recv_before(client->fd, f->resp, f->resp_bytes, deadline);
    }
    if (status == SPARK_STATUS_OK) {
        status = SparkWeightdIpcValidateHeader(res_hdr, f->resp_bytes,
            wd_kind_result_kind(req_hdr->kind));
    }
    if (status == SPARK_STATUS_OK && res_hdr->request_id != req_hdr->request_id) {
        status = SPARK_STATUS_SCHEMA_ERROR;
    }
    if (status != SPARK_STATUS_OK) {
        (void)close(client->fd);
        client->fd = -1;
    }
    SPARK_RETURN(status);
}

static int32_t wd_poll_connect_done(int32_t fd, int32_t timeout_ms) {
    struct pollfd pfd = { fd, POLLOUT, 0 };
    socklen_t bytes = sizeof(int32_t);
    int32_t error = 0;
    if (poll(&pfd, 1u, timeout_ms) <= 0) {
        return ETIMEDOUT;
    }
    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &bytes) != 0) {
        return errno;
    }
    return error;
}

static int32_t wd_cli_connect_sock(int32_t fd, const struct sockaddr_un *address,
    uint64_t deadline_ns) {
    struct timespec pause = { 0, INT64_C(10000000) };
    int32_t timeout_ms = 0;
    for (;;) {
        int32_t error;
        if (connect(fd, (const struct sockaddr *)address, sizeof(*address)) == 0) {
            return 0;
        }
        error = errno;
        if (error == EINTR) {
            continue;
        }
        if (error != EAGAIN && error != EINPROGRESS) {
            return error;
        }
        if (wd_deadline_rem(deadline_ns, &timeout_ms) != SPARK_STATUS_OK) {
            return error == EAGAIN ? EAGAIN : ETIMEDOUT;
        }
        if (error == EAGAIN) {
            (void)nanosleep(&pause, 0);
            continue;
        }
        return wd_poll_connect_done(fd, timeout_ms);
    }
}

static int32_t wd_cli_dial_nonblock(int32_t fd, const char *socket_path, uint64_t deadline) {
    struct sockaddr_un address;
    int32_t flags = fcntl(fd, F_GETFL);
    int32_t error;
#if defined(SO_NOSIGPIPE)
    int32_t enable = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enable, sizeof(enable)) != 0) {
        return errno != 0 ? errno : EIO;
    }
#endif
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, socket_path, strlen(socket_path) + 1u);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
        return errno != 0 ? errno : EIO;
    }
    error = wd_cli_connect_sock(fd, &address, deadline);
    if (error == 0 && fcntl(fd, F_SETFL, flags) != 0) {
        error = errno;
    }
    return error;
}

static SparkStatus wd_cli_handshake(SparkWeightdClient *inst, uint64_t deadline,
    SparkWeightdHelloResult *hello_out) {
    SparkWeightdIpcHello wire_hello;
    SparkWeightdIpcHelloAck wire_ack;
    WdCliFrame frame;
    uint64_t now = wd_now_ns();
    SparkStatus st;
    if (now >= deadline) {
        return SPARK_STATUS_BUSY;
    }
    memset(&wire_hello, 0, sizeof(wire_hello));
    SparkWeightdBuildHeader((uint8_t *)&wire_hello, SPARK_WEIGHTD_IPC_KIND_HELLO,
        ++inst->next_request_id);
    memset(&wire_ack, 0, sizeof(wire_ack));
    frame.kind = SPARK_WEIGHTD_IPC_KIND_HELLO;
    frame.req = &wire_hello;
    frame.req_bytes = SPARK_WEIGHTD_IPC_HELLO_BYTES;
    frame.resp = &wire_ack;
    frame.resp_bytes = SPARK_WEIGHTD_IPC_HELLO_ACK_BYTES;
    frame.timeout_ns = deadline - now;
    st = wd_cli_exchange_frame(inst, &frame);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (wire_ack.status != (uint32_t)SPARK_STATUS_OK) {
        return wd_status_from_wire(wire_ack.status);
    }
    if (hello_out != 0) {
        hello_out->status = SPARK_STATUS_OK;
        hello_out->daemon_generation = wire_ack.daemon_generation;
        hello_out->resident_bytes = wire_ack.resident_bytes;
        hello_out->device_bytes_max = wire_ack.device_bytes_max;
        hello_out->arena_count = wire_ack.arena_count;
    }
    inst->daemon_generation = wire_ack.daemon_generation;
    return SPARK_STATUS_OK;
}

static void wd_cli_close(SparkWeightdClient *client) {
    if (client == 0) {
        return;
    }
    if (client->fd >= 0) {
        (void)close(client->fd);
    }
    free(client);
}

static uint32_t wd_cli_open_args_ok(const char *socket_path, SparkWeightdClient **client,
    uint64_t now, uint64_t timeout) {
    struct sockaddr_un addr;
    if (socket_path == 0 || socket_path[0] == '\0' || strlen(socket_path) >= sizeof(addr.sun_path)) {
        return 0u;
    }
    return client != 0 && now != 0ull && timeout <= UINT64_MAX - now ? 1u : 0u;
}

static SparkStatus wd_cli_open(const char *socket_path, uint64_t timeout_ns,
    SparkWeightdClient **client, SparkWeightdHelloResult *hello_out, int32_t *connect_errno) {
    SparkWeightdClient *inst;
    uint64_t now = wd_now_ns();
    uint64_t timeout = timeout_ns != 0ull ? timeout_ns : SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS;
    int32_t err;
    SparkStatus st;
    if (connect_errno != 0) {
        *connect_errno = 0;
    }
    if (wd_cli_open_args_ok(socket_path, client, now, timeout) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (hello_out != 0) {
        memset(hello_out, 0, sizeof(*hello_out));
    }
    inst = (SparkWeightdClient *)calloc(1u, sizeof(*inst));
    if (inst == 0) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    inst->lane = SPARK_WEIGHTD_LANE_NONE;
    inst->fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (inst->fd < 0) {
        free(inst);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    err = wd_cli_dial_nonblock(inst->fd, socket_path, now + timeout);
    if (err != 0) {
        wd_cli_close(inst);
        if (connect_errno != 0) {
            *connect_errno = err;
        }
        SPARK_FAIL(err == EAGAIN || err == ETIMEDOUT ? SPARK_STATUS_BUSY : SPARK_STATUS_IO_ERROR);
    }
    st = wd_cli_handshake(inst, now + timeout, hello_out);
    if (st != SPARK_STATUS_OK) {
        wd_cli_close(inst);
        SPARK_RETURN(st);
    }
    *client = inst;
    return SPARK_STATUS_OK;
}

static uint64_t wd_query_rem(uint64_t started_ns, uint64_t timeout_ns, uint64_t floor_ns) {
    uint64_t now = wd_now_ns();
    uint64_t elapsed = now > started_ns ? now - started_ns : 0ull;
    uint64_t rem = elapsed < timeout_ns ? timeout_ns - elapsed : 0ull;
    return rem > floor_ns ? rem : floor_ns;
}

static void wd_close_fds(int32_t *fds, uint32_t count) {
    while (count != 0u) {
        (void)close(fds[--count]);
    }
}

static SparkStatus wd_cli_call(SparkWeightdClient *client, uint32_t kind,
    void *req, uint32_t req_bytes, WdCliFrame *out_resp) {
    WdCliFrame frame = *out_resp;
    frame.kind = kind;
    frame.req = req;
    frame.req_bytes = req_bytes;
    SparkWeightdBuildHeader((uint8_t *)req, kind, ++client->next_request_id);
    memset(frame.resp, 0, frame.resp_bytes);
    return wd_cli_exchange_frame(client, &frame);
}

static SparkStatus wd_cli_prep_attach(const SparkWeightdIdentity *src_id, const char *pack_path,
    SparkWeightdIdentity *dst_id, char *dst_path) {
    SparkStatus st;
    *dst_id = *src_id;
    st = wd_identity_prepare(dst_id);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (wd_str_bounded(pack_path, SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memcpy(dst_path, pack_path, strlen(pack_path) + 1u);
    return SPARK_STATUS_OK;
}

static uint32_t wd_extract_cmsg_fds(const struct cmsghdr *hdr, int32_t *fds,
    uint32_t capacity, uint32_t *count) {
    uint32_t bytes = (uint32_t)(hdr->cmsg_len - CMSG_LEN(0));
    uint32_t n = bytes / (uint32_t)sizeof(int32_t);
    uint32_t bad = (bytes % (uint32_t)sizeof(int32_t)) != 0u ? 1u : 0u;
    for (uint32_t i = 0u; i < n; i++) {
        int32_t fd = -1;
        memcpy(&fd, (const uint8_t *)CMSG_DATA(hdr) + i * sizeof(int32_t), sizeof(fd));
        if (*count >= capacity || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
            (void)close(fd);
            bad = 1u;
        } else {
            fds[(*count)++] = fd;
        }
    }
    return bad;
}

static SparkStatus SparkWeightdReceiveFds(struct msghdr *message, int32_t *fds,
    uint32_t capacity, uint32_t *count) {
    uint32_t bad = (message->msg_flags & MSG_CTRUNC) != 0 ? 1u : 0u;
    for (struct cmsghdr *hdr = CMSG_FIRSTHDR(message); hdr != 0; hdr = CMSG_NXTHDR(message, hdr)) {
        if (hdr->cmsg_level != SOL_SOCKET || hdr->cmsg_type != SCM_RIGHTS) {
            continue;
        }
        if (hdr->cmsg_len < CMSG_LEN(0)) {
            return SPARK_STATUS_IO_ERROR;
        }
        bad |= wd_extract_cmsg_fds(hdr, fds, capacity, count);
    }
    return bad != 0u ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
}

static ssize_t wd_recv_initial_cmsg(int32_t sock_fd, uint8_t *buf, uint32_t bytes,
    WdCliFdFrame *ff, uint32_t *fd_count) {
    char ctrl[253u * CMSG_SPACE(sizeof(int32_t))];
    struct msghdr msg;
    struct iovec vec;
    ssize_t chunk;
    memset(&msg, 0, sizeof(msg));
    vec.iov_base = buf;
    vec.iov_len = bytes;
    msg.msg_iov = &vec;
    msg.msg_iovlen = 1u;
    msg.msg_control = ctrl;
    msg.msg_controllen = sizeof(ctrl);
#ifdef MSG_CMSG_CLOEXEC
    chunk = recvmsg(sock_fd, &msg, MSG_CMSG_CLOEXEC);
#else
    chunk = recvmsg(sock_fd, &msg, 0);
#endif
    if (chunk > 0 && SparkWeightdReceiveFds(&msg, ff->fds, ff->fds_cap, fd_count) != SPARK_STATUS_OK) {
        return -2;
    }
    return chunk;
}

static SparkStatus wd_cli_read_fd_frame(SparkWeightdClient *client, WdCliFdFrame *ff,
    uint64_t deadline_ns) {
    uint8_t *buf = (uint8_t *)ff->base.resp;
    uint32_t bytes = ff->base.resp_bytes;
    uint32_t received = 0u;
    uint32_t fd_count = 0u;
    ff->received = 0u;
    while (received < bytes) {
        struct pollfd pfd = { client->fd, POLLIN, 0 };
        int32_t timeout_ms = 0;
        ssize_t chunk;
        if (wd_deadline_rem(deadline_ns, &timeout_ms) != SPARK_STATUS_OK ||
            poll(&pfd, 1u, timeout_ms) <= 0) {
            wd_close_fds(ff->fds, fd_count);
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        chunk = received == 0u
            ? wd_recv_initial_cmsg(client->fd, buf, bytes, ff, &fd_count)
            : recv(client->fd, buf + received, bytes - received, 0);
        if (chunk == -1 && errno == EINTR) {
            continue;
        }
        if (chunk <= 0) {
            wd_close_fds(ff->fds, fd_count);
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        received += (uint32_t)chunk;
    }
    ff->received = fd_count;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_fd_call(SparkWeightdClient *client, WdCliFdFrame *ff) {
    uint64_t now = wd_now_ns();
    uint64_t timeout = ff->base.timeout_ns != 0u
        ? ff->base.timeout_ns : SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS;
    uint64_t deadline;
    SparkStatus st;
    ff->received = 0u;
    if (client->next_request_id == UINT64_MAX) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (now == 0u || timeout > UINT64_MAX - now) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    deadline = now + timeout;
    SparkWeightdBuildHeader((uint8_t *)ff->base.req, ff->base.kind, ++client->next_request_id);
    memset(ff->base.resp, 0, ff->base.resp_bytes);
    st = wd_sock_send_before(client->fd, ff->base.req, ff->base.req_bytes, deadline);
    if (st == SPARK_STATUS_OK) {
        st = wd_cli_read_fd_frame(client, ff, deadline);
    }
    if (st != SPARK_STATUS_OK) {
        (void)close(client->fd);
        client->fd = -1;
        SPARK_RETURN(st);
    }
    st = SparkWeightdIpcValidateHeader((const SparkWeightdIpcHeader *)ff->base.resp,
        ff->base.resp_bytes, wd_kind_result_kind(ff->base.kind));
    if (st == SPARK_STATUS_OK &&
        ((const SparkWeightdIpcHeader *)ff->base.resp)->request_id !=
            ((const SparkWeightdIpcHeader *)ff->base.req)->request_id) {
        st = SPARK_STATUS_SCHEMA_ERROR;
    }
    if (st != SPARK_STATUS_OK) {
        wd_close_fds(ff->fds, ff->received);
        ff->received = 0u;
        if (ff->close_on_schema != 0u) {
            (void)close(client->fd);
            client->fd = -1;
        }
    }
    SPARK_RETURN(st);
}

static uint32_t wd_shared_fd_size_ok(int32_t fd, uint64_t bytes, uint64_t expected_bytes) {
    const size_t align = SPARK_WEIGHTD_MESH_HOST_PAGE_BYTES;
    struct stat info;
    if (bytes != expected_bytes || bytes > SIZE_MAX - align) {
        return 0u;
    }
    return fstat(fd, &info) == 0 && info.st_size >= 0 && (uint64_t)info.st_size >= bytes ? 1u : 0u;
}

static SparkStatus wd_map_shared_fd(int32_t fd, uint64_t bytes, uint64_t expected_bytes,
    void **out) {
    const size_t align = SPARK_WEIGHTD_MESH_HOST_PAGE_BYTES;
    uint8_t *raw;
    void *mapped;
    size_t reserved;
    size_t prefix;
    size_t suffix;
    uintptr_t aligned;
    *out = 0;
    if (wd_shared_fd_size_ok(fd, bytes, expected_bytes) == 0u) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    reserved = (size_t)bytes + align;
    raw = (uint8_t *)mmap(0, reserved, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        return SPARK_STATUS_IO_ERROR;
    }
    aligned = ((uintptr_t)raw + align - 1u) & ~(uintptr_t)(align - 1u);
    prefix = aligned - (uintptr_t)raw;
    suffix = reserved - prefix - (size_t)bytes;
    mapped = mmap((void *)aligned, (size_t)bytes, PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_FIXED, fd, 0);
    if (mapped == MAP_FAILED) {
        (void)munmap(raw, reserved);
        return SPARK_STATUS_IO_ERROR;
    }
    if (prefix != 0u && munmap(raw, prefix) != 0) {
        (void)munmap(raw, reserved);
        return SPARK_STATUS_IO_ERROR;
    }
    if (suffix != 0u && munmap((uint8_t *)mapped + bytes, suffix) != 0) {
        (void)munmap(mapped, (size_t)bytes + suffix);
        return SPARK_STATUS_IO_ERROR;
    }
    *out = mapped;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_copy_lazy_attach_res(const SparkWeightdIpcAttachLazyResult *wr,
    int32_t pool_fd, SparkWeightdLazyAttachResult *res) {
    if (wr->status != (uint32_t)SPARK_STATUS_OK) {
        if (pool_fd >= 0) {
            (void)close(pool_fd);
        }
        if (res->mesh_mapping != 0) {
            (void)munmap(res->mesh_mapping, wr->mesh_send_buffer_bytes);
            res->mesh_mapping = 0;
        }
        res->status = wd_status_from_wire(wr->status);
        res->resident_bytes = wr->resident_bytes;
        res->arena_count = wr->arena_count;
        return res->status;
    }
    res->status = SPARK_STATUS_OK;
    res->arena_generation = wr->arena_generation;
    res->device_handle = wr->device_handle;
    res->arena_bytes = wr->arena_bytes;
    res->resident_bytes = wr->resident_bytes;
    res->expert_pool_bytes = wr->expert_pool_bytes;
    res->refcount = wr->refcount;
    res->arena_count = wr->arena_count;
    res->expert_count = wr->expert_count;
    memcpy(res->manifest_sha256, wr->manifest_sha256, sizeof(res->manifest_sha256));
    res->chunk_bytes = wr->chunk_bytes;
    res->chunk_count = wr->chunk_count;
    res->loaded_from_pack = wr->loaded_from_pack;
    res->mesh_ready = wr->mesh_ready;
    res->mesh_send_buffer_addr = wr->mesh_send_buffer_addr;
    res->mesh_send_buffer_bytes = wr->mesh_send_buffer_bytes;
    res->pool_fd = pool_fd;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_map_lazy_mesh_fd(int32_t mesh_fd, int32_t pool_fd,
    SparkWeightdIpcAttachLazyResult *wr, SparkWeightdLazyAttachResult *res) {
    void *mapped = 0;
    SparkStatus st;
    if (mesh_fd < 0) {
        wr->mesh_send_buffer_addr = 0u;
        return SPARK_STATUS_OK;
    }
    st = wd_map_shared_fd(mesh_fd, wr->mesh_send_buffer_bytes, SPARK_WEIGHTD_MESH_REGION_BYTES, &mapped);
    (void)close(mesh_fd);
    if (st != SPARK_STATUS_OK) {
        if (pool_fd >= 0) {
            (void)close(pool_fd);
        }
        return st;
    }
    wr->mesh_send_buffer_addr = (uint64_t)(uintptr_t)mapped;
    res->mesh_mapping = mapped;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_attach_lazy_kind(SparkWeightdClient *client,
    const SparkWeightdLazyAttachRequest *req, SparkWeightdLazyAttachResult *res,
    uint64_t timeout_ns, uint32_t kind) {
    SparkWeightdIpcAttachLazy wire;
    SparkWeightdIpcAttachLazyResult wr;
    int32_t fds[2];
    WdCliFdFrame ff = { { kind, &wire, sizeof(wire), &wr, sizeof(wr), timeout_ns }, fds, 2u, 0u, 1u };
    uint32_t expected;
    int32_t mesh_fd = -1;
    int32_t pool_fd = -1;
    SparkStatus st;
    if (client == 0 || req == 0 || res == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(res, 0, sizeof(*res));
    res->pool_fd = -1;
    memset(&wire, 0, sizeof(wire));
    st = wd_cli_prep_attach(&req->identity, req->pack_path, &wire.identity, wire.pack_path);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    wire.expert_pool_bytes = req->expert_pool_bytes;
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    expected = (wr.mesh_ready != 0u ? 1u : 0u) + (wr.pool_fd_staged != 0u ? 1u : 0u);
    if (ff.received != expected) {
        wd_close_fds(fds, ff.received);
        (void)close(client->fd);
        client->fd = -1;
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    if (wr.mesh_ready != 0u) {
        mesh_fd = fds[0];
    }
    if (wr.pool_fd_staged != 0u) {
        pool_fd = fds[wr.mesh_ready != 0u ? 1u : 0u];
    }
    st = wd_map_lazy_mesh_fd(mesh_fd, pool_fd, &wr, res);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return wd_copy_lazy_attach_res(&wr, pool_fd, res);
}

static uint32_t wd_staging_map_geom_ok(const SparkWeightdIpcMeshStagingMapResult *st) {
    if ((st->capabilities & SPARK_WEIGHTD_MESH_CAPABILITY_PEER_ROUTES) == 0u) {
        return 0u;
    }
    return st->slot_bytes == SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES &&
        st->band_bytes == SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES ? 1u : 0u;
}

static SparkStatus wd_check_mesh_map_resp(uint32_t staging, uint32_t received,
    const SparkWeightdIpcMeshMapResult *map_res,
    const SparkWeightdIpcMeshStagingMapResult *stage_res, uint64_t *got_bytes) {
    uint32_t wstatus = staging != 0u ? stage_res->status : map_res->status;
    SparkStatus st = wd_status_from_wire(wstatus);
    if ((staging == 0u && map_res->reserved != 0u) ||
        received != (wstatus == SPARK_STATUS_OK ? 1u : 0u)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    if (st == SPARK_STATUS_OK && staging != 0u && wd_staging_map_geom_ok(stage_res) == 0u) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    *got_bytes = staging != 0u ? stage_res->bytes : map_res->bytes;
    return st;
}

static SparkStatus wd_cli_mesh_map_kind(SparkWeightdClient *client, uint32_t staging,
    void **mapping, uint64_t timeout_ns) {
    SparkWeightdIpcHeader req;
    union {
        SparkWeightdIpcMeshMapResult map;
        SparkWeightdIpcMeshStagingMapResult stage;
    } resp;
    int32_t fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
    uint32_t kind = staging != 0u
        ? SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP : SPARK_WEIGHTD_IPC_KIND_MESH_MAP;
    uint32_t rbytes = staging != 0u ? (uint32_t)sizeof(resp.stage) : (uint32_t)sizeof(resp.map);
    uint64_t exp_bytes = staging != 0u
        ? SPARK_WEIGHTD_MESH_STAGING_BYTES : SPARK_WEIGHTD_MESH_REGION_BYTES;
    WdCliFdFrame ff = {
        { kind, &req, sizeof(req), &resp, rbytes, timeout_ns },
        fds, SPARK_WEIGHTD_EXPORT_BATCH_MAX, 0u, 0u
    };
    uint64_t got_bytes = 0u;
    SparkStatus st;
    if (client == 0 || mapping == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    *mapping = 0;
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = wd_check_mesh_map_resp(staging, ff.received, &resp.map, &resp.stage, &got_bytes);
    if (st == SPARK_STATUS_OK) {
        st = wd_map_shared_fd(fds[0], got_bytes, exp_bytes, mapping);
    }
    wd_close_fds(fds, ff.received);
    return st;
}

#endif
