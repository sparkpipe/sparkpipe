#ifndef SPARKPIPE_WEIGHTD_SRV_LOOP_H
#define SPARKPIPE_WEIGHTD_SRV_LOOP_H

static void wd_dispatch_work(void *context) {
    SparkWeightdServer *server = (SparkWeightdServer *)context;
    SparkWeightdConnection *conn = &server->connections[server->dispatch_connection];
    uint8_t byte = 1u;
    conn->response_bytes = SparkWeightdServerDispatch(server, conn, conn->request, conn->response);
    atomic_store_explicit(&server->dispatch_state, 2u, memory_order_release);
    while (write(server->dispatch_notify[1], &byte, 1u) < 0 && errno == EINTR) {
    }
}

static void wd_srv_publish(SparkWeightdServer *server) {
    uint32_t owned = 0u;
    uint32_t orphan;
    wd_lane_lock(server);
    for (uint32_t lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++) {
        if (server->lane_owner[lane]) {
            owned |= 1u << lane;
        }
    }
    orphan = server->orphan_lanes;
    wd_lane_unlock(server);
    atomic_store_explicit(&server->published_resident_bytes, server->resident_bytes, memory_order_release);
    atomic_store_explicit(&server->published_arena_count, server->arena_count, memory_order_release);
    atomic_store_explicit(&server->published_lane_owned, owned, memory_order_release);
    atomic_store_explicit(&server->published_lane_orphan, orphan, memory_order_release);
    atomic_store_explicit(&server->published_kv_committed_bytes, server->kv_committed_bytes, memory_order_release);
    atomic_store_explicit(&server->published_kv_pool_count, server->kv_pool_count, memory_order_release);
}

static uint32_t wd_srv_expire_kv(SparkWeightdServer *server, uint64_t now_ns) {
    const uint64_t limit_ns = SPARK_KV_DETACHED_POOL_SECONDS * UINT64_C(1000000000);
    uint32_t released = 0u;
    if (!server)
        return 0u;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; i++) {
        const SparkWeightdKvPool *pool = &server->kv_pools[i];
        if (wd_kv_is_detached_cand(pool, 0) == 0u || !pool->detached_ns)
            continue;
        if (now_ns >= pool->detached_ns + limit_ns) {
            wd_kv_pool_release(server, i, "detached_retention");
            released++;
        }
    }
    if (released) {
        wd_srv_publish(server);
    }
    return released;
}

static void wd_srv_complete_work(SparkWeightdServer *server) {
    SparkWeightdConnection *conn;
    const SparkWeightdIpcHeader *req;
    if (atomic_load_explicit(&server->dispatch_state, memory_order_acquire) != 2u) {
        return;
    }
    conn = &server->connections[server->dispatch_connection];
    req = (const SparkWeightdIpcHeader *)conn->request;
    if (conn->state == SPARK_WEIGHTD_CONNECTION_OPEN &&
        (req->kind == SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY ||
         req->kind == SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED) &&
        conn->response_bytes == SPARK_WEIGHTD_IPC_ATTACH_LAZY_RESULT_BYTES) {
        wd_stage_mesh_fd(conn);
    }
    conn->request_ready = 0u;
    conn->request_bytes = 0u;
    conn->response_written = 0u;
    if (!conn->response_bytes)
        conn->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
    wd_srv_publish(server);
    atomic_store_explicit(&server->dispatch_state, 0u, memory_order_release);
}

static void wd_release_conn_lanes(SparkWeightdServer *server, SparkWeightdConnection *conn) {
    uint16_t self_owner = (uint16_t)(conn - server->connections) + 1u;
    if (!conn->lane_mask) {
        return;
    }
    wd_lane_lock(server);
    for (uint32_t lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++) {
        if ((conn->lane_mask & (uint16_t)(1u << lane)) != 0u &&
            server->lane_owner[lane] == self_owner) {
            server->lane_owner[lane] = 0u;
        }
    }
    conn->lane_mask = 0u;
    wd_lane_unlock(server);
}

static void wd_srv_close_conn(SparkWeightdServer *server, uint32_t conn_idx) {
    SparkWeightdConnection *conn = &server->connections[conn_idx];
    atomic_store_explicit(&conn->serving_until_ns, 0u, memory_order_release);
    wd_lane_lock(server);
    if (conn->mesh_active) {
        server->orphan_lanes |= (uint16_t)(1u << conn->mesh_lane);
        (void)SparkWeightdMeshSetActivity(conn->mesh_lane, 0u);
        fprintf(stderr,
            "weightd mesh owner disconnected before GPU drain: owner=%" PRIu64 " "
            "generation=%" PRIu64 " lane=%u; lane quarantined until a verified reconfigure\n",
            conn->owner, conn->mesh_generation, conn->mesh_lane);
        conn->mesh_active = 0u;
    }
    conn->mesh_generation = 0u;
    wd_lane_unlock(server);
    if (conn->owner && conn->attach_count) {
        for (uint32_t a = 0u; a < server->arena_count; a++) {
            if (server->arenas[a].leases)
                (void)SparkWeightdLeaseReleaseOwner(server->arenas[a].leases, conn->owner);
        }
    }
    while (conn->attach_count) {
        wd_detach_release(server, conn, 0u);
    }
    wd_kv_detach_conn(server, conn_idx);
    if (conn->fd >= 0)
        (void)close(conn->fd);
    wd_release_conn_lanes(server, conn);
    wd_close_staged_fds(conn);
    conn->fd = -1;
    __atomic_store_n(&conn->peer_pid, 0u, __ATOMIC_RELEASE);
    conn->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
    conn->hello_done = 0u;
    conn->abi_version = 0u;
    conn->request_bytes = 0u;
    conn->request_ready = 0u;
    conn->response_bytes = 0u;
    conn->response_written = 0u;
}

static ssize_t wd_sendmsg_with_fds(SparkWeightdConnection *conn) {
    struct msghdr msg;
    struct iovec vec;
    struct cmsghdr *cmsg;
    char ctrl[CMSG_SPACE(SPARK_WEIGHTD_EXPORT_BATCH_MAX * sizeof(int32_t))];
    size_t fd_bytes = conn->response_fd_count * sizeof(int32_t);
    memset(&msg, 0, sizeof(msg));
    vec.iov_base = conn->response + conn->response_written;
    vec.iov_len = conn->response_bytes - conn->response_written;
    msg.msg_iov = &vec;
    msg.msg_iovlen = 1u;
    msg.msg_control = ctrl;
    msg.msg_controllen = CMSG_SPACE(fd_bytes);
    cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(fd_bytes);
    memcpy(CMSG_DATA(cmsg), conn->response_fds, fd_bytes);
    return sendmsg(conn->fd, &msg, MSG_NOSIGNAL);
}

static ssize_t wd_flush_step_io(SparkWeightdConnection *conn) {
    if (conn->response_fd_count) {
        ssize_t n = wd_sendmsg_with_fds(conn);
        if (n >= 0)
            wd_close_staged_fds(conn);
        return n;
    }
    return send(conn->fd, conn->response + conn->response_written,
        conn->response_bytes - conn->response_written, MSG_NOSIGNAL);
}

static SparkStatus wd_srv_flush_resp(SparkWeightdConnection *conn) {
    while (conn->response_written < conn->response_bytes) {
        ssize_t chunk = wd_flush_step_io(conn);
        if (chunk < 0) {
            if (errno == EINTR)
                continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                SPARK_FAIL(SPARK_STATUS_PENDING);
            }
            wd_close_staged_fds(conn);
            return SPARK_STATUS_IO_ERROR;
        }
        conn->response_written += (uint32_t)chunk;
    }
    conn->response_bytes = 0u;
    conn->response_written = 0u;
    return SPARK_STATUS_OK;
}

static uint32_t wd_req_header_valid(const SparkWeightdConnection *conn,
    const SparkWeightdIpcHeader *hdr) {
    if (hdr->magic != SPARK_WEIGHTD_IPC_MAGIC ||
        SparkWeightdIpcAbiServed(hdr->abi_version) == 0u) {
        return 0u;
    }
    if (conn->abi_version && conn->abi_version != hdr->abi_version)
        return 0u;
    if (wd_kind_result_kind(hdr->kind) == 0u ||
        hdr->body_bytes > SPARK_WEIGHTD_IPC_MESSAGE_BYTES_MAX - SPARK_WEIGHTD_IPC_HEADER_BYTES) {
        return 0u;
    }
    return 1u;
}

static uint32_t wd_is_fast_inline_kind(uint32_t kind) {
    if (kind == SPARK_WEIGHTD_IPC_KIND_HELLO || kind == SPARK_WEIGHTD_IPC_KIND_MESH_WRITE)
        return 1u;
    if (kind == SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST ||
        kind == SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY ||
        kind == SPARK_WEIGHTD_IPC_KIND_MESH_STATUS) {
        return 1u;
    }
    return 0u;
}

static void wd_mark_conn_closed(SparkWeightdConnection *conn) {
    wd_close_staged_fds(conn);
    conn->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
}

static uint32_t wd_consume_req_bytes(SparkWeightdServer *server, SparkWeightdConnection *conn) {
    const SparkWeightdIpcHeader *hdr = (const SparkWeightdIpcHeader *)conn->request;
    uint32_t expected;
    if (conn->request_bytes < SPARK_WEIGHTD_IPC_HEADER_BYTES)
        return 1u;
    if (!wd_req_header_valid(conn, hdr)) {
        wd_mark_conn_closed(conn);
        return 0u;
    }
    expected = SPARK_WEIGHTD_IPC_HEADER_BYTES + hdr->body_bytes;
    if (conn->request_bytes < expected)
        return 1u;
    if (conn->request_bytes > expected) {
        fprintf(stderr,
            "weightd connection closed: %u bytes arrived for a %u-byte kind %u request; "
            "requests are one at a time\n",
            conn->request_bytes, expected, hdr->kind);
        wd_mark_conn_closed(conn);
        return 0u;
    }
    if (SparkWeightdIpcValidateHeaderVersion(hdr, expected, hdr->kind, hdr->abi_version) !=
        SPARK_STATUS_OK) {
        wd_mark_conn_closed(conn);
        return 0u;
    }
    conn->abi_version = hdr->abi_version;
    if (!wd_is_fast_inline_kind(hdr->kind)) {
        conn->request_ready = 1u;
        return 0u;
    }
    conn->response_bytes = SparkWeightdServerDispatch(server, conn, conn->request, conn->response);
    conn->response_written = 0u;
    conn->request_bytes = 0u;
    if (!conn->response_bytes) {
        wd_mark_conn_closed(conn);
        return 0u;
    }
    return 1u;
}

static void SparkWeightdServerHandleReadable(SparkWeightdServer *server,
    SparkWeightdConnection *conn) {
    while (!conn->request_ready && !conn->response_bytes) {
        ssize_t chunk = recv(conn->fd, conn->request + conn->request_bytes,
            sizeof(conn->request) - conn->request_bytes, 0);
        if (chunk < 0) {
            if (errno == EINTR)
                continue;
            if (errno != EAGAIN && errno != EWOULDBLOCK)
                wd_mark_conn_closed(conn);
            return;
        }
        if (!chunk) {
            wd_mark_conn_closed(conn);
            return;
        }
        conn->request_bytes += (uint32_t)chunk;
        if (!wd_consume_req_bytes(server, conn)) {
            return;
        }
    }
}

static uint32_t wd_conn_active(const SparkWeightdServer *server, uint32_t busy, uint32_t idx) {
    return (busy != 0u && server->dispatch_connection == idx) ? 1u : 0u;
}

static uint32_t SparkWeightdServerClosable(SparkWeightdServer *server, uint32_t conn_idx) {
    const SparkWeightdConnection *conn = &server->connections[conn_idx];
    uint32_t busy = atomic_load_explicit(&server->dispatch_state, memory_order_acquire) != 0u ? 1u : 0u;
    if (wd_conn_active(server, busy, conn_idx))
        return 0u;
    if (conn->state != SPARK_WEIGHTD_CONNECTION_CLOSED || conn->fd < 0)
        return 0u;
    if (!busy)
        return 1u;
    if (conn->attach_count || conn->kv_pool_count != 0u)
        return 0u;
    return !conn->lane_mask && !conn->mesh_active ? 1u : 0u;
}

static SparkStatus wd_submit_ready_conn(SparkWeightdServer *server) {
    wd_srv_publish(server);
    for (uint32_t off = 0u; off < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; off++) {
        uint32_t idx = (server->dispatch_next + off) % SPARK_WEIGHTD_CONNECTION_COUNT_MAX;
        SparkWeightdConnection *conn = &server->connections[idx];
        SparkStatus st;
        if (conn->state != SPARK_WEIGHTD_CONNECTION_OPEN || !conn->request_ready)
            continue;
        server->dispatch_connection = idx;
        server->dispatch_next = (idx + 1u) % SPARK_WEIGHTD_CONNECTION_COUNT_MAX;
        atomic_store_explicit(&server->dispatch_state, 1u, memory_order_release);
        st = SparkWeightdWorkerSubmit(server->worker, wd_dispatch_work, server);
        if (st != SPARK_STATUS_OK) {
            atomic_store_explicit(&server->dispatch_state, 0u, memory_order_release);
            SPARK_RETURN(st);
        }
        break;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_srv_flush_dispatch(SparkWeightdServer *server) {
    uint32_t busy = atomic_load_explicit(&server->dispatch_state, memory_order_acquire) != 0u ? 1u : 0u;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; i++) {
        SparkWeightdConnection *conn = &server->connections[i];
        if (wd_conn_active(server, busy, i))
            continue;
        if (conn->state == SPARK_WEIGHTD_CONNECTION_OPEN &&
            conn->response_bytes != 0u && wd_srv_flush_resp(conn) == SPARK_STATUS_IO_ERROR) {
            wd_mark_conn_closed(conn);
        }
    }
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; i++) {
        if (SparkWeightdServerClosable(server, i)) {
            wd_srv_close_conn(server, i);
        }
    }
    if (atomic_load_explicit(&server->dispatch_state, memory_order_acquire) == 0u)
        return wd_submit_ready_conn(server);
    return SPARK_STATUS_OK;
}

static uint32_t wd_has_free_slot(const SparkWeightdServer *server, uint32_t busy) {
    if (server->listen_fd < 0)
        return 0u;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; i++) {
        if (!wd_conn_active(server, busy, i) && server->connections[i].fd < 0)
            return 1u;
    }
    return 0u;
}

static uint32_t wd_build_poll_fds(SparkWeightdServer *server, struct pollfd *pfds,
    uint32_t *listen_polled_out) {
    uint32_t count = 0u;
    uint32_t busy = atomic_load_explicit(&server->dispatch_state, memory_order_acquire) != 0u ? 1u : 0u;
    uint32_t listen_polled = wd_has_free_slot(server, busy);
    if (listen_polled) {
        pfds[count].fd = server->listen_fd;
        pfds[count].events = POLLIN;
        pfds[count].revents = 0;
        count++;
    }
    pfds[count].fd = server->dispatch_notify[0];
    pfds[count].events = POLLIN;
    pfds[count].revents = 0;
    count++;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; i++) {
        SparkWeightdConnection *conn = &server->connections[i];
        int16_t events;
        if (wd_conn_active(server, busy, i))
            continue;
        if (conn->state != SPARK_WEIGHTD_CONNECTION_OPEN)
            continue;
        events = conn->request_ready != 0u ? 0 : POLLIN;
        if (conn->response_bytes)
            events = (int16_t)(events | POLLOUT);
        pfds[count].fd = conn->fd;
        pfds[count].events = events;
        pfds[count].revents = 0;
        count++;
    }
    *listen_polled_out = listen_polled;
    return count;
}

static void wd_accept_pending(SparkWeightdServer *server) {
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; i++) {
        SparkWeightdConnection *conn = &server->connections[i];
        int32_t fd;
        if (conn->fd >= 0)
            continue;
        fd = accept(server->listen_fd, 0, 0);
        if (fd < 0)
            break;
        (void)fcntl(fd, F_SETFL, O_NONBLOCK);
        conn->fd = fd;
        __atomic_store_n(&conn->peer_pid, SparkWeightdConnectionPeerPid(fd), __ATOMIC_RELEASE);
        conn->state = SPARK_WEIGHTD_CONNECTION_OPEN;
        conn->hello_done = 0u;
        conn->abi_version = 0u;
        conn->request_bytes = 0u;
        conn->request_ready = 0u;
        conn->response_bytes = 0u;
        conn->response_written = 0u;
        conn->response_fd_count = 0u;
    }
}

static void wd_service_polled_conns(SparkWeightdServer *server, const struct pollfd *pfds,
    uint32_t poll_index, uint32_t poll_count) {
    uint32_t busy = atomic_load_explicit(&server->dispatch_state, memory_order_acquire) != 0u ? 1u : 0u;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; i++) {
        SparkWeightdConnection *conn = &server->connections[i];
        int16_t revents;
        if (wd_conn_active(server, busy, i))
            continue;
        if (conn->state != SPARK_WEIGHTD_CONNECTION_OPEN)
            continue;
        if (poll_index >= poll_count || pfds[poll_index].fd != conn->fd)
            continue;
        revents = pfds[poll_index++].revents;
        if ((revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
            wd_mark_conn_closed(conn);
        } else if ((revents & POLLIN) != 0) {
            SparkWeightdServerHandleReadable(server, conn);
        }
    }
}

static SparkStatus wd_srv_step(SparkWeightdServer *server) {
    struct pollfd pfds[SPARK_WEIGHTD_CONNECTION_COUNT_MAX + 2u];
    uint32_t listen_polled = 0u;
    uint32_t poll_count;
    uint32_t poll_idx = 0u;
    int32_t rc;
    SparkStatus st;
    if (!server) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    wd_srv_complete_work(server);
    st = wd_srv_flush_dispatch(server);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    SparkWeightdMeshPoll();
    if (atomic_load_explicit(&server->dispatch_state, memory_order_acquire) == 0u)
        (void)wd_srv_expire_kv(server, wd_now_ns());
    poll_count = wd_build_poll_fds(server, pfds, &listen_polled);
    rc = poll(pfds, (nfds_t)poll_count, (int32_t)SPARK_WEIGHTD_SERVER_POLL_TIMEOUT_MS);
    if (rc < 0) {
        if (errno == EINTR)
            return SPARK_STATUS_OK;
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (listen_polled) {
        if ((pfds[0].revents & POLLIN) != 0) {
            wd_accept_pending(server);
        }
        poll_idx = 1u;
    }
    if ((pfds[poll_idx].revents & POLLIN) != 0) {
        uint8_t drain[64];
        while (read(server->dispatch_notify[0], drain, sizeof(drain)) > 0) {
        }
        wd_srv_complete_work(server);
    }
    wd_service_polled_conns(server, pfds, poll_idx + 1u, poll_count);
    return wd_srv_flush_dispatch(server);
}

static SparkStatus wd_srv_init_meminfo(SparkWeightdServer *inst, const char *cfg_meminfo) {
    const char *meminfo = cfg_meminfo != 0 ? cfg_meminfo : SPARK_WEIGHTD_MEMINFO_PATH;
    uint64_t total = 0u;
    uint64_t avail = 0u;
    if (strlen(meminfo) >= sizeof(inst->meminfo_path))
        return SPARK_STATUS_INVALID_ARGUMENT;
    memcpy(inst->meminfo_path, meminfo, strlen(meminfo) + 1u);
    inst->config.meminfo_path = inst->meminfo_path;
    inst->kv_margin_bytes = SparkWeightdMemInfoRead(meminfo, &total, &avail) == SPARK_STATUS_OK
        ? SparkWeightdKvMemoryMargin(total) : UINT64_MAX;
    if (inst->kv_margin_bytes == UINT64_MAX) {
        fprintf(stderr,
            "weightd kv memory margin unknown: %s gives no MemTotal and MemAvailable, "
            "so every KV pool grow is refused\n",
            meminfo);
    } else {
        fprintf(stderr,
            "weightd kv memory margin_bytes=%" PRIu64 ": earlyoom's %u%% of MemTotal %" PRIu64 " "
            "plus %" PRIu64 " runtime headroom\n",
            inst->kv_margin_bytes, SPARK_WEIGHTD_KV_EARLYOOM_PERCENT, total,
            (uint64_t)SPARK_WEIGHTD_KV_RUNTIME_HEADROOM_BYTES);
    }
    return SPARK_STATUS_OK;
}

static void wd_srv_close_fds_handles(SparkWeightdServer *server) {
    if (server->listen_fd >= 0)
        (void)close(server->listen_fd);
    if (server->dispatch_notify[0] >= 0)
        (void)close(server->dispatch_notify[0]);
    if (server->dispatch_notify[1] >= 0)
        (void)close(server->dispatch_notify[1]);
    if (server->bound)
        (void)unlink(server->config.socket_path);
    if (server->lane_lock_initialized)
        (void)pthread_mutex_destroy(&server->lane_lock);
}

static void wd_srv_destroy_free(SparkWeightdServer *server) {
    if (!server) {
        return;
    }
    if (server->worker) {
        while (SparkWeightdWorkerWaitIdle(server->worker, UINT64_C(1000000000)) == SPARK_STATUS_BUSY) {
        }
        if (SparkWeightdWorkerDestroy(server->worker) != SPARK_STATUS_OK) {
            return;
        }
        server->worker = 0;
    }
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; i++) {
        server->connections[i].state = SPARK_WEIGHTD_CONNECTION_CLOSED;
        if (server->connections[i].fd >= 0) {
            wd_srv_close_conn(server, i);
        }
    }
    while (server->arena_count) {
        wd_free_arena_slot(server, server->arena_count - 1u);
    }
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; i++) {
        wd_kv_pool_release(server, i, "daemon_exit");
    }
#ifdef SPARK_WD_HAS_HOLD
    for (uint32_t i = 0u; i < server->held_pack_count; i++)
        (void)SparkDeviceMemoryRelease(server->held_packs[i].memory);
    server->held_pack_count = 0u;
#endif
    wd_srv_close_fds_handles(server);
    free(server);
}

static uint32_t wd_srv_cfg_valid(const SparkWeightdServerConfig *cfg,
    SparkWeightdServer **srv_out) {
    struct sockaddr_un addr;
    if (cfg == 0 || srv_out == 0 || cfg->socket_path == 0 || cfg->socket_path[0] == '\0')
        return 0u;
    if (strlen(cfg->socket_path) >= sizeof(addr.sun_path) || !cfg->device_bytes_max)
        return 0u;
    return cfg->kv_reserve_bytes < cfg->device_bytes_max ? 1u : 0u;
}

static void wd_srv_reset_tables(SparkWeightdServer *inst) {
    inst->listen_fd = -1;
    inst->dispatch_notify[0] = -1;
    inst->dispatch_notify[1] = -1;
    atomic_init(&inst->dispatch_state, 0u);
    atomic_init(&inst->published_arena_count, 0u);
    atomic_init(&inst->published_resident_bytes, 0u);
    atomic_init(&inst->published_lane_owned, 0u);
    atomic_init(&inst->published_lane_orphan, 0u);
    atomic_init(&inst->published_kv_committed_bytes, 0u);
    atomic_init(&inst->published_kv_pool_count, 0u);
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; i++) {
        inst->connections[i].fd = -1;
        inst->connections[i].state = SPARK_WEIGHTD_CONNECTION_CLOSED;
    }
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; i++) {
        inst->kv_pools[i].metadata_fd = -1;
    }
}

static SparkStatus wd_srv_create_init(const SparkWeightdServerConfig *cfg,
    SparkWeightdServer **srv_out) {
    SparkWeightdServer *inst;
    if (wd_srv_cfg_valid(cfg, srv_out) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    inst = (SparkWeightdServer *)calloc(1u, sizeof(*inst));
    if (!inst) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    inst->config = *cfg;
    inst->config.socket_path = inst->socket_path;
    memcpy(inst->socket_path, cfg->socket_path, strlen(cfg->socket_path) + 1u);
    if (wd_srv_init_meminfo(inst, cfg->meminfo_path) != SPARK_STATUS_OK) {
        free(inst);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    wd_srv_reset_tables(inst);
    (void)SparkWeightdPacerInitialize(&inst->pacer, cfg->load_pace_bytes_per_second,
        SparkWeightdPacerNow, SparkWeightdPacerSleepNs, 0);
    (void)signal(SIGPIPE, SIG_IGN);
    if (pthread_mutex_init(&inst->lane_lock, 0) != 0) {
        free(inst);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    inst->lane_lock_initialized = 1u;
    if (pipe(inst->dispatch_notify) != 0 ||
        fcntl(inst->dispatch_notify[0], F_SETFL, O_NONBLOCK) != 0 ||
        fcntl(inst->dispatch_notify[1], F_SETFL, O_NONBLOCK) != 0) {
        wd_srv_destroy_free(inst);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (wd_dev_probe_ready() != SPARK_STATUS_OK ||
        SparkWeightdWorkerCreate(&inst->worker) != SPARK_STATUS_OK) {
        wd_srv_destroy_free(inst);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    *srv_out = inst;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_unlink_stale_sock(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0)
        return errno == ENOENT ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    if (!S_ISSOCK(st.st_mode) || st.st_uid != geteuid())
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return unlink(path) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus wd_srv_listen(SparkWeightdServer *server) {
    struct sockaddr_un addr = {0};
    if (!server || server->listen_fd >= 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    size_t plen = strlen(server->socket_path);
    if (!plen || plen >= sizeof(addr.sun_path))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkStatus ust = wd_unlink_stale_sock(server->socket_path);
    if (ust != SPARK_STATUS_OK)
        SPARK_FAIL(ust);
    server->listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (server->listen_fd < 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, server->socket_path, plen + 1u);
    mode_t old_mask = umask(0077);
    int32_t brc = bind(server->listen_fd, (const struct sockaddr *)&addr, sizeof(addr));
    (void)umask(old_mask);
    if (brc || listen(server->listen_fd, (int32_t)SPARK_WEIGHTD_CONNECTION_COUNT_MAX) != 0
        || fcntl(server->listen_fd, F_SETFL, O_NONBLOCK) != 0) {
        (void)close(server->listen_fd);
        server->listen_fd = -1;
        if (!brc)
            (void)unlink(server->socket_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    server->bound = 1u;
    (void)chmod(server->socket_path, 0600);
    server->daemon_generation = wd_now_ns();
    return SPARK_STATUS_OK;
}

#endif
