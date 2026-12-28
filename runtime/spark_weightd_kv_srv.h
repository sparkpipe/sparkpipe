#ifndef SPARKPIPE_WEIGHTD_KV_SRV_H
#define SPARKPIPE_WEIGHTD_KV_SRV_H

static void wd_close_staged_fds(SparkWeightdConnection *connection);
static SparkStatus wd_export_one(SparkWeightdConnection *connection, void *handle);

static void wd_kv_pool_free(SparkWeightdKvPool *pool) {
    if (pool->chunk_handles != 0) {
        for (uint32_t i = 0u; i < pool->chunk_count; i++) {
            if (pool->chunk_handles[i] != 0) {
                (void)wd_dev_release(pool->chunk_handles[i]);
            }
        }
    }
    free(pool->chunk_handles);
    if (pool->metadata_map != 0) {
        (void)munmap(pool->metadata_map, (size_t)pool->metadata_bytes);
    }
    if (pool->metadata_fd >= 0) {
        (void)close(pool->metadata_fd);
    }
    memset(pool, 0, sizeof(*pool));
    pool->metadata_fd = -1;
}

static void wd_kv_pool_release(SparkWeightdServer *server, uint32_t slot, const char *reason) {
    SparkWeightdKvPool *pool = &server->kv_pools[slot];
    if (pool->generation == 0u) {
        return;
    }
    server->kv_committed_bytes -= pool->chunk_bytes * pool->chunk_count;
    fprintf(stderr,
        "weightd kv pool released label=%s generation=%" PRIu64 " bytes=%" PRIu64 " "
        "reason=%s kv_committed=%" PRIu64 " kv_reserve=%" PRIu64 "\n",
        pool->label, pool->generation, pool->chunk_bytes * pool->chunk_count, reason,
        server->kv_committed_bytes, server->config.kv_reserve_bytes);
    wd_kv_pool_free(pool);
    server->kv_pool_count--;
}

static void SparkWeightdKvPoolRelease(SparkWeightdServer *server, uint32_t slot, const char *reason) {
    wd_kv_pool_release(server, slot, reason);
}

static uint32_t wd_kv_is_detached_cand(const SparkWeightdKvPool *pool, const SparkWeightdKvPool *keep) {
    if (pool->generation == 0u || pool == keep || pool->owner_connection != 0u) {
        return 0u;
    }
    if (pool->shared != 0u && pool->holder_mask != 0u) {
        return 0u;
    }
    return 1u;
}

static uint32_t wd_kv_oldest_detached(const SparkWeightdServer *server, const SparkWeightdKvPool *keep) {
    uint32_t oldest = SPARK_WEIGHTD_KV_POOL_COUNT_MAX;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; i++) {
        const SparkWeightdKvPool *pool = &server->kv_pools[i];
        if (wd_kv_is_detached_cand(pool, keep) == 0u) {
            continue;
        }
        if (oldest == SPARK_WEIGHTD_KV_POOL_COUNT_MAX ||
            pool->detached_ns < server->kv_pools[oldest].detached_ns) {
            oldest = i;
        }
    }
    return oldest;
}

static uint64_t wd_kv_room_of(const SparkWeightdServer *server, SparkWeightdKvRoom *room) {
    uint64_t limit = wd_kv_limit(server);
    uint64_t used = server->resident_bytes + server->kv_committed_bytes;
    uint64_t total = 0u;
    room->limit_free = limit > server->kv_committed_bytes ? limit - server->kv_committed_bytes : 0u;
    room->device_free = used < server->config.device_bytes_max ? server->config.device_bytes_max - used : 0u;
    room->memory_available = 0u;
    if (SparkWeightdMemInfoRead(server->meminfo_path, &total, &room->memory_available) !=
        SPARK_STATUS_OK) {
        room->memory_available = 0u;
    }
    room->memory_free = room->memory_available > server->kv_margin_bytes
        ? room->memory_available - server->kv_margin_bytes : 0u;
    used = room->limit_free < room->device_free ? room->limit_free : room->device_free;
    return used < room->memory_free ? used : room->memory_free;
}

static uint64_t wd_kv_free_bytes(const SparkWeightdServer *server) {
    SparkWeightdKvRoom room;
    return wd_kv_room_of(server, &room);
}

static uint32_t wd_kv_short_reason(const SparkWeightdKvRoom *room, uint32_t created_failed) {
    if (created_failed != 0u) {
        return 4u;
    }
    if (room->memory_free <= room->limit_free && room->memory_free <= room->device_free) {
        return 3u;
    }
    return room->limit_free <= room->device_free ? 1u : 2u;
}

static void wd_kv_log_grow(SparkWeightdServer *server, SparkWeightdKvPool *pool,
    uint32_t before, uint32_t target, uint32_t created_failed) {
    static const char *const reasons[] = {
        "", "kv_limit", "ceiling", "memory_margin", "allocation_failed"
    };
    SparkWeightdKvRoom room;
    uint32_t reason;
    (void)wd_kv_room_of(server, &room);
    if (pool->chunk_count >= target) {
        pool->short_reason = 0u;
        if (pool->chunk_count > before) {
            fprintf(stderr,
                "weightd kv capacity label=%s generation=%" PRIu64 " chunks=%u->%u of %u "
                "bytes=%" PRIu64 " kv_committed=%" PRIu64 " kv_limit=%" PRIu64 " "
                "mem_available=%" PRIu64 " margin_bytes=%" PRIu64 "\n",
                pool->label, pool->generation, before, pool->chunk_count, pool->chunk_capacity,
                pool->chunk_bytes * pool->chunk_count, server->kv_committed_bytes,
                wd_kv_limit(server), room.memory_available, server->kv_margin_bytes);
        }
        return;
    }
    reason = wd_kv_short_reason(&room, created_failed);
    if (reason == pool->short_reason && pool->chunk_count == pool->short_chunks) {
        return;
    }
    pool->short_reason = reason;
    pool->short_chunks = pool->chunk_count;
    fprintf(stderr,
        "weightd kv capacity refused label=%s generation=%" PRIu64 " chunks=%u->%u of %u "
        "wanted=%u reason=%s kv_committed=%" PRIu64 " kv_limit=%" PRIu64 " device_free=%" PRIu64 " "
        "mem_available=%" PRIu64 " margin_bytes=%" PRIu64 "\n",
        pool->label, pool->generation, before, pool->chunk_count, pool->chunk_capacity,
        target - pool->chunk_count, reasons[reason], server->kv_committed_bytes,
        wd_kv_limit(server), room.device_free, room.memory_available, server->kv_margin_bytes);
}

static void wd_kv_make_room(SparkWeightdServer *server, const SparkWeightdKvPool *keep,
    uint64_t bytes) {
    uint64_t floor;
    while (wd_kv_free_bytes(server) < bytes) {
        uint32_t victim = wd_kv_oldest_detached(server, keep);
        if (victim == SPARK_WEIGHTD_KV_POOL_COUNT_MAX) {
            break;
        }
        wd_kv_pool_release(server, victim, "evicted_detached");
    }
    floor = wd_kv_floor(server);
    if (wd_kv_free_bytes(server) < bytes && server->kv_committed_bytes + bytes > floor) {
        wd_reclaim_cold_weights(server, server->kv_committed_bytes + bytes - floor);
    }
}

static uint32_t wd_kv_pool_grow(SparkWeightdServer *server, SparkWeightdKvPool *pool,
    uint32_t target) {
    uint64_t room;
    uint32_t grant;
    uint32_t before = pool->chunk_count;
    uint32_t created_failed = 0u;
    if (target > pool->chunk_capacity) {
        target = pool->chunk_capacity;
    }
    if (target <= pool->chunk_count) {
        pool->wanted_chunks = 0u;
        return pool->chunk_count;
    }
    wd_kv_make_room(server, pool, (uint64_t)(target - pool->chunk_count) * pool->chunk_bytes);
    room = wd_kv_free_bytes(server) / pool->chunk_bytes;
    grant = target - pool->chunk_count < room ? target : pool->chunk_count + (uint32_t)room;
    if (wd_dev_open() != SPARK_STATUS_OK) {
        return pool->chunk_count;
    }
    while (pool->chunk_count < grant) {
        void *handle = 0;
        if (wd_dev_alloc(pool->chunk_bytes, "weightd kv chunk", &handle) != SPARK_STATUS_OK) {
            created_failed = 1u;
            break;
        }
        pool->chunk_handles[pool->chunk_count++] = handle;
        server->kv_committed_bytes += pool->chunk_bytes;
    }
    wd_kv_log_grow(server, pool, before, target, created_failed);
    pool->wanted_chunks = target > pool->chunk_count ? target - pool->chunk_count : 0u;
    return pool->chunk_count;
}

static uint64_t wd_kv_chunks_for(uint64_t bytes, uint64_t chunk_bytes) {
    return bytes / chunk_bytes + (bytes % chunk_bytes != 0u ? 1u : 0u);
}

static uint32_t wd_kv_req_shape_valid(const SparkWeightdIpcKvPoolAttach *req) {
    uint32_t nonzero = 0u;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_KEY_BYTES; i++) {
        nonzero |= req->key[i];
    }
    if (nonzero == 0u || req->device_bytes == 0u || req->chunk_bytes == 0u) {
        return 0u;
    }
    if (req->minimum_bytes > req->device_bytes ||
        req->metadata_bytes > SPARK_WEIGHTD_KV_POOL_METADATA_BYTES_MAX ||
        wd_kv_chunks_for(req->device_bytes, req->chunk_bytes) > SPARK_WEIGHTD_KV_POOL_CHUNKS_MAX) {
        return 0u;
    }
    return memchr(req->label, '\0', sizeof(req->label)) != 0 && req->label[0] != '\0' ? 1u : 0u;
}

static SparkStatus wd_kv_req_valid(const SparkWeightdIpcKvPoolAttach *request) {
    uint64_t gran = 0u;
    if (wd_kv_req_shape_valid(request) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (wd_dev_open() != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    if (wd_dev_granularity(1u, &gran) != SPARK_STATUS_OK || gran == 0u ||
        request->chunk_bytes % gran != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static uint32_t wd_kv_pool_find(const SparkWeightdServer *server,
    const uint8_t key[SPARK_WEIGHTD_KV_POOL_KEY_BYTES]) {
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; i++) {
        if (server->kv_pools[i].generation != 0u &&
            memcmp(server->kv_pools[i].key, key, SPARK_WEIGHTD_KV_POOL_KEY_BYTES) == 0) {
            return i;
        }
    }
    return SPARK_WEIGHTD_KV_POOL_COUNT_MAX;
}

static uint32_t wd_kv_min_chunks(const SparkWeightdIpcKvPoolAttach *request) {
    uint64_t chunks = wd_kv_chunks_for(request->minimum_bytes, request->chunk_bytes);
    return chunks == 0u ? 1u : (uint32_t)chunks;
}

static int32_t wd_kv_open_meta_fd(void) {
#if defined(__linux__)
    return memfd_create("spark-kv-pool", MFD_CLOEXEC);
#else
    char path[] = "/tmp/spark-kv-pool-XXXXXX";
    int32_t fd = mkstemp(path);
    if (fd >= 0) {
        (void)unlink(path);
        (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    return fd;
#endif
}

static SparkStatus wd_kv_check_min_budget(const SparkWeightdServer *server,
    const SparkWeightdIpcKvPoolAttach *req) {
    uint64_t budget = 0u;
    uint32_t min_chunks = wd_kv_min_chunks(req);
    uint64_t limit = wd_kv_limit(server);
    uint32_t attached;
    if ((uint64_t)min_chunks * req->chunk_bytes <= limit) {
        return SPARK_STATUS_OK;
    }
    attached = wd_attached_arena_budget(server, &budget);
    fprintf(stderr,
        "weightd kv pool refused label=%s: the minimum %" PRIu64 " bytes (%u chunks of %" PRIu64 ") "
        "exceed the KV limit %" PRIu64 ": kv_reserve=%" PRIu64 ", and %u attached arenas hold "
        "%" PRIu64 " of the %" PRIu64 "-byte ceiling%s\n",
        req->label, req->minimum_bytes, min_chunks, req->chunk_bytes, limit,
        server->config.kv_reserve_bytes, attached, budget, server->config.device_bytes_max,
        server->config.kv_reserve_bytes == 0u ? "; weightd runs without --kv-reserve-bytes" : "");
    SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
}

static uint32_t wd_kv_short_fatal(const SparkWeightdServer *server,
    const SparkWeightdKvPool *pool, uint32_t min_chunks) {
    const uint64_t own_bytes = (uint64_t)pool->chunk_count * pool->chunk_bytes;
    if (pool->chunk_count >= min_chunks) {
        return 0u;
    }
    return (pool->short_reason == 4u || server->kv_committed_bytes <= own_bytes) ? 1u : 0u;
}

static SparkStatus wd_kv_pool_create(SparkWeightdServer *server,
    const SparkWeightdIpcKvPoolAttach *request, uint32_t *slot_out) {
    SparkWeightdKvPool *pool;
    uint32_t slot = 0u;
    uint32_t min_chunks = wd_kv_min_chunks(request);
    SparkStatus st = wd_kv_check_min_budget(server, request);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    while (server->kv_pool_count >= SPARK_WEIGHTD_KV_POOL_COUNT_MAX) {
        uint32_t victim = wd_kv_oldest_detached(server, 0);
        if (victim == SPARK_WEIGHTD_KV_POOL_COUNT_MAX) {
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        wd_kv_pool_release(server, victim, "evicted_detached");
    }
    while (server->kv_pools[slot].generation != 0u) {
        slot++;
    }
    server->kv_pool_count++;
    pool = &server->kv_pools[slot];
    memset(pool, 0, sizeof(*pool));
    pool->metadata_fd = -1;
    memcpy(pool->key, request->key, sizeof(pool->key));
    memcpy(pool->label, request->label, sizeof(pool->label));
    pool->requested_bytes = request->device_bytes;
    pool->chunk_bytes = request->chunk_bytes;
    pool->metadata_bytes = request->metadata_bytes;
    pool->chunk_capacity = (uint32_t)wd_kv_chunks_for(request->device_bytes, request->chunk_bytes);
    pool->chunk_handles = (void **)calloc(pool->chunk_capacity, sizeof(void *));
    pool->generation = ++server->next_kv_pool_generation;
    if (pool->chunk_handles != 0 && request->metadata_bytes != 0u) {
        pool->metadata_fd = wd_kv_open_meta_fd();
    }
    if (pool->chunk_handles == 0 ||
        (request->metadata_bytes != 0u &&
         (pool->metadata_fd < 0 || ftruncate(pool->metadata_fd, (off_t)request->metadata_bytes) != 0))) {
        wd_kv_pool_release(server, slot, "create_failed");
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    (void)wd_kv_pool_grow(server, pool, min_chunks);
    if (wd_kv_short_fatal(server, pool, min_chunks) != 0u) {
        wd_kv_pool_release(server, slot, "create_short");
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    pool->wanted_chunks = pool->chunk_count < min_chunks
        ? min_chunks - pool->chunk_count : 0u;
    *slot_out = slot;
    return SPARK_STATUS_OK;
}

static inline SparkStatus SparkWeightdKvPoolCreate(SparkWeightdServer *server,
    const SparkWeightdIpcKvPoolAttach *request, uint32_t *slot_out) {
    return wd_kv_pool_create(server, request, slot_out);
}

static uint32_t wd_kv_pool_matches(const SparkWeightdKvPool *pool,
    const SparkWeightdIpcKvPoolAttach *req) {
    if (pool->requested_bytes != req->device_bytes || pool->chunk_bytes != req->chunk_bytes) {
        return 0u;
    }
    if (pool->metadata_bytes != req->metadata_bytes || pool->chunk_count < wd_kv_min_chunks(req)) {
        return 0u;
    }
    return 1u;
}

static SparkStatus wd_kv_pool_admit(SparkWeightdServer *server, SparkWeightdConnection *conn,
    const SparkWeightdIpcKvPoolAttach *request, uint32_t *slot_out, uint32_t *reattached) {
    SparkWeightdKvPool *pool;
    uint32_t slot;
    SparkStatus status = wd_kv_req_valid(request);
    *reattached = 0u;
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    slot = wd_kv_pool_find(server, request->key);
    if (slot != SPARK_WEIGHTD_KV_POOL_COUNT_MAX &&
        (server->kv_pools[slot].owner_connection != 0u || server->kv_pools[slot].shared != 0u)) {
        fprintf(stderr,
            "weightd kv pool refused label=%s: pool generation=%" PRIu64 " is attached by another connection\n",
            request->label, server->kv_pools[slot].generation);
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    if (slot != SPARK_WEIGHTD_KV_POOL_COUNT_MAX &&
        wd_kv_pool_matches(&server->kv_pools[slot], request) == 0u) {
        wd_kv_pool_release(server, slot, "resized");
        slot = SPARK_WEIGHTD_KV_POOL_COUNT_MAX;
    }
    if (slot == SPARK_WEIGHTD_KV_POOL_COUNT_MAX) {
        status = wd_kv_pool_create(server, request, &slot);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
    } else {
        *reattached = 1u;
    }
    pool = &server->kv_pools[slot];
    pool->owner_connection = (uint32_t)(conn - server->connections) + 1u;
    pool->detached_ns = 0u;
    conn->kv_pool_count++;
    *slot_out = slot;
    fprintf(stderr,
        "weightd kv pool attached label=%s generation=%" PRIu64 " reattached=%u bytes=%" PRIu64 " "
        "of %" PRIu64 " chunks=%u/%u chunk_bytes=%" PRIu64 " metadata_bytes=%" PRIu64 " "
        "kv_committed=%" PRIu64 " kv_reserve=%" PRIu64 " kv_limit=%" PRIu64 " margin_bytes=%" PRIu64 "\n",
        pool->label, pool->generation, *reattached, pool->chunk_bytes * pool->chunk_count,
        pool->requested_bytes, pool->chunk_count, pool->chunk_capacity, pool->chunk_bytes,
        pool->metadata_bytes, server->kv_committed_bytes, server->config.kv_reserve_bytes,
        wd_kv_limit(server), server->kv_margin_bytes);
    return SPARK_STATUS_OK;
}

static uint32_t wd_kv_pool_holder(const SparkWeightdKvPool *pool, uint32_t owner) {
    if (pool->shared == 0u) {
        return SPARK_KV_SHARED_NO_HOLDER;
    }
    for (uint32_t h = 0u; h < SPARK_KV_SHARED_INDEX_HOLDERS_MAX; h++) {
        if ((pool->holder_mask & (UINT64_C(1) << h)) != 0u && pool->holder_connection[h] == owner) {
            return h;
        }
    }
    return SPARK_KV_SHARED_NO_HOLDER;
}

static void wd_kv_detach_shared_holder(SparkWeightdKvPool *pool, SparkWeightdConnection *conn,
    uint32_t holder) {
    uint32_t freed = SparkKvSharedIndexClearHolder(pool->metadata_map, pool->metadata_bytes, holder);
    pool->holder_mask &= ~(UINT64_C(1) << holder);
    pool->holder_connection[holder] = 0u;
    conn->kv_pool_count--;
    fprintf(stderr,
        "weightd kv shared pool holder left label=%s generation=%" PRIu64 " holder=%u "
        "writing_slots_freed=%u holders_left=%u\n",
        pool->label, pool->generation, holder, freed, (uint32_t)__builtin_popcountll(pool->holder_mask));
    if (pool->holder_mask == 0u) {
        pool->detached_ns = wd_now_ns();
        fprintf(stderr,
            "weightd kv shared pool detached label=%s generation=%" PRIu64 " bytes=%" PRIu64 "; kept for reattach\n",
            pool->label, pool->generation, pool->chunk_bytes * pool->chunk_count);
    }
}

static void wd_kv_detach_conn(SparkWeightdServer *server, uint32_t conn_idx) {
    SparkWeightdConnection *conn = &server->connections[conn_idx];
    uint32_t owner = conn_idx + 1u;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX && conn->kv_pool_count != 0u; i++) {
        SparkWeightdKvPool *pool = &server->kv_pools[i];
        uint32_t holder = wd_kv_pool_holder(pool, owner);
        if (pool->generation != 0u && holder != SPARK_KV_SHARED_NO_HOLDER) {
            wd_kv_detach_shared_holder(pool, conn, holder);
        }
    }
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX && conn->kv_pool_count != 0u; i++) {
        SparkWeightdKvPool *pool = &server->kv_pools[i];
        if (pool->generation == 0u || pool->owner_connection != owner) {
            continue;
        }
        pool->owner_connection = 0u;
        pool->wanted_chunks = 0u;
        pool->detached_ns = wd_now_ns();
        conn->kv_pool_count--;
        fprintf(stderr,
            "weightd kv pool detached label=%s generation=%" PRIu64 " bytes=%" PRIu64 "; kept for reattach\n",
            pool->label, pool->generation, pool->chunk_bytes * pool->chunk_count);
    }
    conn->kv_pool_count = 0u;
}

static SparkWeightdKvPool *wd_kv_pool_owned(SparkWeightdServer *server,
    const SparkWeightdConnection *conn, uint64_t generation) {
    uint32_t owner = (uint32_t)(conn - server->connections) + 1u;
    if (generation == 0u) {
        return 0;
    }
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; i++) {
        SparkWeightdKvPool *pool = &server->kv_pools[i];
        if (pool->generation == generation &&
            (pool->owner_connection == owner ||
             wd_kv_pool_holder(pool, owner) != SPARK_KV_SHARED_NO_HOLDER)) {
            return pool;
        }
    }
    return 0;
}

static uint64_t wd_kv_reclaim_wanted(const SparkWeightdServer *server,
    const SparkWeightdKvPool *asking) {
    uint64_t wanted = 0u;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; i++) {
        const SparkWeightdKvPool *pool = &server->kv_pools[i];
        if (pool->generation != 0u && pool != asking && pool->owner_connection != 0u) {
            wanted += (uint64_t)pool->wanted_chunks * pool->chunk_bytes;
        }
    }
    return wanted;
}

static uint32_t wd_on_kv_pool_attach(WdDispatchCtx *d) {
    const SparkWeightdIpcKvPoolAttach *req = (const SparkWeightdIpcKvPoolAttach *)d->req;
    SparkWeightdIpcKvPoolAttachResult *res = (SparkWeightdIpcKvPoolAttachResult *)d->resp;
    uint32_t slot = SPARK_WEIGHTD_KV_POOL_COUNT_MAX;
    uint32_t reattached = 0u;
    SparkStatus st;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    st = wd_kv_pool_admit(d->server, d->conn, req, &slot, &reattached);
    res->kv_reserve_bytes = d->server->config.kv_reserve_bytes;
    res->kv_committed_bytes = d->server->kv_committed_bytes;
    if (st == SPARK_STATUS_OK && d->server->kv_pools[slot].metadata_fd >= 0) {
        int32_t fd = fcntl(d->server->kv_pools[slot].metadata_fd, F_DUPFD_CLOEXEC, 0);
        if (fd < 0) {
            SparkWeightdKvPool *p = &d->server->kv_pools[slot];
            fprintf(stderr,
                "weightd kv pool attach rolled back label=%s generation=%" PRIu64 ": "
                "the metadata fd could not be duplicated (errno %d)\n",
                p->label, p->generation, errno);
            p->owner_connection = 0u;
            p->wanted_chunks = 0u;
            p->detached_ns = wd_now_ns();
            d->conn->kv_pool_count--;
            st = SPARK_STATUS_IO_ERROR;
        } else {
            d->conn->response_fds[d->conn->response_fd_count++] = fd;
        }
    }
    if (st != SPARK_STATUS_OK) {
        wd_close_staged_fds(d->conn);
        res->status = (uint32_t)st;
        return sizeof(*res);
    }
    res->status = (uint32_t)SPARK_STATUS_OK;
    res->reattached = reattached;
    res->pool_generation = d->server->kv_pools[slot].generation;
    res->chunk_bytes = d->server->kv_pools[slot].chunk_bytes;
    res->chunk_capacity = d->server->kv_pools[slot].chunk_capacity;
    res->chunk_count = d->server->kv_pools[slot].chunk_count;
    res->metadata_fd_count = d->server->kv_pools[slot].metadata_fd >= 0 ? 1u : 0u;
    res->device_bytes = res->chunk_bytes * res->chunk_capacity;
    res->metadata_bytes = d->server->kv_pools[slot].metadata_bytes;
    return sizeof(*res);
}

static SparkStatus wd_kv_shared_build_req(const SparkWeightdServer *server,
    const SparkWeightdIpcKvSharedAttach *req, SparkWeightdIpcKvPoolAttach *pool_req,
    uint32_t *slots_out) {
    uint64_t pages;
    uint64_t dev_bytes;
    if (req->page_bytes == 0u || req->alignment_pages == 0u ||
        req->reserved0 != 0u || req->chunk_bytes == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (server->config.kv_shared_window_bytes == 0u) {
        fprintf(stderr,
            "weightd kv shared pool off label=%s: weightd runs without --kv-shared-window-bytes, "
            "so the engine keeps its prefixes private\n",
            req->label);
        return SPARK_STATUS_UNSUPPORTED;
    }
    pages = server->config.kv_shared_window_bytes / req->page_bytes /
        req->alignment_pages * req->alignment_pages;
    if (pages > SPARK_KV_SHARED_INDEX_SLOTS_MAX) {
        pages = SPARK_KV_SHARED_INDEX_SLOTS_MAX / req->alignment_pages * req->alignment_pages;
    }
    if (pages == 0u) {
        fprintf(stderr,
            "weightd kv shared pool refused label=%s: a window of %" PRIu64 " bytes holds no "
            "aligned group of %u pages of %" PRIu64 " bytes\n",
            req->label, server->config.kv_shared_window_bytes, req->alignment_pages, req->page_bytes);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    dev_bytes = pages * req->page_bytes;
    if (dev_bytes % req->chunk_bytes != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *slots_out = (uint32_t)pages;
    memset(pool_req, 0, sizeof(*pool_req));
    memcpy(pool_req->key, req->key, sizeof(pool_req->key));
    pool_req->device_bytes = dev_bytes;
    pool_req->minimum_bytes = dev_bytes;
    pool_req->chunk_bytes = req->chunk_bytes;
    pool_req->metadata_bytes = SparkKvSharedIndexBytes((uint32_t)pages);
    memcpy(pool_req->label, req->label, sizeof(pool_req->label));
    return wd_kv_req_valid(pool_req);
}

static SparkStatus wd_kv_shared_create_format(SparkWeightdServer *server,
    const SparkWeightdIpcKvSharedAttach *req, const SparkWeightdIpcKvPoolAttach *pool_req,
    uint32_t slot_count, uint32_t *slot_out) {
    SparkWeightdKvPool *pool;
    uint32_t slot = 0u;
    SparkStatus st = wd_kv_pool_create(server, pool_req, &slot);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    pool = &server->kv_pools[slot];
    pool->shared = 1u;
    pool->metadata_map = mmap(0, (size_t)pool_req->metadata_bytes,
        PROT_READ | PROT_WRITE, MAP_SHARED, pool->metadata_fd, 0);
    if (pool->metadata_map == MAP_FAILED) {
        pool->metadata_map = 0;
    }
    if (pool->chunk_count != pool->chunk_capacity || pool->metadata_map == 0 ||
        SparkKvSharedIndexFormat(pool->metadata_map, pool_req->metadata_bytes,
            slot_count, req->page_bytes, req->layout_sha256) != SPARK_STATUS_OK) {
        fprintf(stderr,
            "weightd kv shared pool refused label=%s: %u of %u chunks granted within the KV limit "
            "%" PRIu64 " (kv_reserve=%" PRIu64 " kv_committed=%" PRIu64 ")\n",
            req->label, pool->chunk_count, pool->chunk_capacity, wd_kv_limit(server),
            server->config.kv_reserve_bytes, server->kv_committed_bytes);
        wd_kv_pool_release(server, slot, "shared_create_failed");
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    *slot_out = slot;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_kv_shared_check_existing(const SparkWeightdKvPool *pool,
    const SparkWeightdIpcKvSharedAttach *req, const SparkWeightdIpcKvPoolAttach *pool_req) {
    SparkKvSharedIndex idx;
    if (pool->shared == 0u) {
        fprintf(stderr, "weightd kv shared pool refused label=%s: its key names a private pool\n",
            req->label);
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    if (pool->requested_bytes != pool_req->device_bytes ||
        pool->chunk_bytes != req->chunk_bytes ||
        pool->metadata_bytes != pool_req->metadata_bytes ||
        SparkKvSharedIndexAttach(&idx, pool->metadata_map, pool_req->metadata_bytes,
            0u, req->page_bytes, req->layout_sha256) != SPARK_STATUS_OK) {
        fprintf(stderr,
            "weightd kv shared pool refused label=%s: the attached pool has another geometry or layout\n",
            req->label);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

typedef struct WdKvSharedGrantOut {
	uint32_t slot, holder;
	uint32_t created;
} WdKvSharedGrantOut;

static SparkStatus wd_kv_shared_admit(SparkWeightdServer *server, SparkWeightdConnection *conn,
    const SparkWeightdIpcKvSharedAttach *req, WdKvSharedGrantOut *out) {
    SparkWeightdIpcKvPoolAttach pool_req;
    SparkWeightdKvPool *pool;
    uint32_t slot_count = 0u;
    uint32_t slot;
    uint32_t holder = 0u;
    uint32_t owner = (uint32_t)(conn - server->connections) + 1u;
    SparkStatus st = wd_kv_shared_build_req(server, req, &pool_req, &slot_count);
    out->created = 0u;
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    slot = wd_kv_pool_find(server, req->key);
    if (slot != SPARK_WEIGHTD_KV_POOL_COUNT_MAX) {
        st = wd_kv_shared_check_existing(&server->kv_pools[slot], req, &pool_req);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    } else {
        st = wd_kv_shared_create_format(server, req, &pool_req, slot_count, &slot);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        out->created = 1u;
    }
    pool = &server->kv_pools[slot];
    while (holder < SPARK_KV_SHARED_INDEX_HOLDERS_MAX &&
           (pool->holder_mask & (UINT64_C(1) << holder)) != 0u) {
        holder++;
    }
    if (holder == SPARK_KV_SHARED_INDEX_HOLDERS_MAX ||
        wd_kv_pool_holder(pool, owner) != SPARK_KV_SHARED_NO_HOLDER) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    pool->holder_mask |= UINT64_C(1) << holder;
    pool->holder_connection[holder] = owner;
    pool->detached_ns = 0u;
    conn->kv_pool_count++;
    fprintf(stderr,
        "weightd kv shared pool attached label=%s generation=%" PRIu64 " holder=%u created=%u "
        "slots=%u bytes=%" PRIu64 " holders=%u kv_committed=%" PRIu64 " kv_reserve=%" PRIu64 " kv_limit=%" PRIu64 "\n",
        pool->label, pool->generation, holder, out->created, slot_count,
        pool->chunk_bytes * pool->chunk_count, (uint32_t)__builtin_popcountll(pool->holder_mask),
        server->kv_committed_bytes, server->config.kv_reserve_bytes, wd_kv_limit(server));
    out->slot = slot;
    out->holder = holder;
    return SPARK_STATUS_OK;
}

static uint32_t wd_on_kv_shared_attach(WdDispatchCtx *d) {
    const SparkWeightdIpcKvSharedAttach *req = (const SparkWeightdIpcKvSharedAttach *)d->req;
    SparkWeightdIpcKvSharedAttachResult *res = (SparkWeightdIpcKvSharedAttachResult *)d->resp;
    WdKvSharedGrantOut out = { SPARK_WEIGHTD_KV_POOL_COUNT_MAX, 0u, 0u };
    SparkWeightdKvPool *pool;
    SparkStatus st;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    st = wd_kv_shared_admit(d->server, d->conn, req, &out);
    if (st == SPARK_STATUS_OK) {
        int32_t fd = fcntl(d->server->kv_pools[out.slot].metadata_fd, F_DUPFD_CLOEXEC, 0);
        if (fd < 0) {
            pool = &d->server->kv_pools[out.slot];
            fprintf(stderr,
                "weightd kv shared pool attach rolled back label=%s generation=%" PRIu64 " holder=%u: "
                "the metadata fd could not be duplicated (errno %d)\n",
                pool->label, pool->generation, out.holder, errno);
            (void)SparkKvSharedIndexClearHolder(pool->metadata_map, pool->metadata_bytes, out.holder);
            pool->holder_mask &= ~(UINT64_C(1) << out.holder);
            pool->holder_connection[out.holder] = 0u;
            d->conn->kv_pool_count--;
            if (pool->holder_mask == 0u) {
                pool->detached_ns = wd_now_ns();
            }
            st = SPARK_STATUS_IO_ERROR;
        } else {
            d->conn->response_fds[d->conn->response_fd_count++] = fd;
        }
    }
    if (st != SPARK_STATUS_OK) {
        wd_close_staged_fds(d->conn);
        res->status = (uint32_t)st;
        return sizeof(*res);
    }
    pool = &d->server->kv_pools[out.slot];
    res->status = (uint32_t)SPARK_STATUS_OK;
    res->holder = out.holder;
    res->pool_generation = pool->generation;
    res->chunk_bytes = pool->chunk_bytes;
    res->device_bytes = pool->chunk_bytes * pool->chunk_capacity;
    res->metadata_bytes = pool->metadata_bytes;
    res->chunk_count = pool->chunk_count;
    res->metadata_fd_count = 1u;
    res->created = out.created;
    res->slot_count = ((const SparkKvSharedIndexHeader *)pool->metadata_map)->slot_count;
    return sizeof(*res);
}

static uint32_t wd_on_kv_pool_resize(WdDispatchCtx *d) {
    const SparkWeightdIpcKvPoolResize *req = (const SparkWeightdIpcKvPoolResize *)d->req;
    SparkWeightdIpcKvPoolResizeResult *res = (SparkWeightdIpcKvPoolResizeResult *)d->resp;
    SparkWeightdKvPool *pool = wd_kv_pool_owned(d->server, d->conn, req->pool_generation);
    uint32_t before;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    if (pool == 0 || req->reserved0 != 0u ||
        req->target_chunks > pool->chunk_capacity || pool->shared != 0u) {
        res->status = (uint32_t)(pool == 0 ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_INVALID_ARGUMENT);
        return sizeof(*res);
    }
    before = pool->chunk_count;
    if (req->target_chunks >= pool->chunk_count) {
        (void)wd_kv_pool_grow(d->server, pool, req->target_chunks);
    } else {
        while (pool->chunk_count > req->target_chunks) {
            pool->chunk_count--;
            (void)wd_dev_release(pool->chunk_handles[pool->chunk_count]);
            pool->chunk_handles[pool->chunk_count] = 0;
            d->server->kv_committed_bytes -= pool->chunk_bytes;
        }
        pool->wanted_chunks = 0u;
    }
    if (pool->chunk_count != before) {
        fprintf(stderr,
            "weightd kv pool resized label=%s generation=%" PRIu64 " chunks=%u->%u of %u "
            "wanted=%u kv_committed=%" PRIu64 " kv_reserve=%" PRIu64 " kv_limit=%" PRIu64 "\n",
            pool->label, pool->generation, before, pool->chunk_count, pool->chunk_capacity,
            pool->wanted_chunks, d->server->kv_committed_bytes,
            d->server->config.kv_reserve_bytes, wd_kv_limit(d->server));
    }
    res->status = (uint32_t)SPARK_STATUS_OK;
    res->chunk_count = pool->chunk_count;
    res->wanted_chunks = pool->wanted_chunks;
    res->kv_committed_bytes = d->server->kv_committed_bytes;
    return sizeof(*res);
}

static uint32_t wd_kv_export_range_ok(const SparkWeightdKvPool *pool,
    const SparkWeightdIpcKvPoolExport *req) {
    if (pool == 0 || req->chunk_count == 0u ||
        req->chunk_count > SPARK_WEIGHTD_KV_POOL_EXPORT_MAX) {
        return 0u;
    }
    if (req->first_chunk >= pool->chunk_count ||
        req->chunk_count > pool->chunk_count - req->first_chunk) {
        return 0u;
    }
    return 1u;
}

static uint32_t wd_on_kv_pool_export(WdDispatchCtx *d) {
    const SparkWeightdIpcKvPoolExport *req = (const SparkWeightdIpcKvPoolExport *)d->req;
    SparkWeightdIpcKvPoolExportResult *res = (SparkWeightdIpcKvPoolExportResult *)d->resp;
    SparkWeightdKvPool *pool = wd_kv_pool_owned(d->server, d->conn, req->pool_generation);
    SparkStatus st = SPARK_STATUS_OK;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    if (wd_kv_export_range_ok(pool, req) == 0u) {
        res->status = (uint32_t)(pool == 0 ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_INVALID_ARGUMENT);
        return sizeof(*res);
    }
    for (uint32_t i = 0u; i < req->chunk_count && st == SPARK_STATUS_OK; i++) {
        st = wd_export_one(d->conn, pool->chunk_handles[req->first_chunk + i]);
    }
    if (st != SPARK_STATUS_OK) {
        wd_close_staged_fds(d->conn);
        res->status = (uint32_t)st;
        return sizeof(*res);
    }
    res->status = (uint32_t)SPARK_STATUS_OK;
    res->first_chunk = req->first_chunk;
    res->chunk_count = req->chunk_count;
    return sizeof(*res);
}

static uint32_t wd_on_kv_pool_status(WdDispatchCtx *d) {
    const SparkWeightdIpcKvPoolStatus *req = (const SparkWeightdIpcKvPoolStatus *)d->req;
    SparkWeightdIpcKvPoolStatusResult *res = (SparkWeightdIpcKvPoolStatusResult *)d->resp;
    SparkWeightdKvPool *pool = wd_kv_pool_owned(d->server, d->conn, req->pool_generation);
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    res->kv_reserve_bytes = d->server->config.kv_reserve_bytes;
    res->kv_committed_bytes = d->server->kv_committed_bytes;
    if (pool == 0) {
        res->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return sizeof(*res);
    }
    res->status = (uint32_t)SPARK_STATUS_OK;
    res->chunk_count = pool->chunk_count;
    res->chunk_capacity = pool->chunk_capacity;
    res->wanted_chunks = pool->wanted_chunks;
    res->reclaim_wanted_bytes = wd_kv_reclaim_wanted(d->server, pool);
    return sizeof(*res);
}

static uint32_t wd_on_kv_pool_drop(WdDispatchCtx *d) {
    const SparkWeightdIpcKvPoolDrop *drop = (const SparkWeightdIpcKvPoolDrop *)d->req;
    SparkWeightdIpcKvPoolDropResult *res = (SparkWeightdIpcKvPoolDropResult *)d->resp;
    char label[SPARK_WEIGHTD_KV_POOL_LABEL_BYTES];
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    memcpy(label, drop->label, sizeof(label));
    label[sizeof(label) - 1u] = '\0';
    if (label[0] == '\0' || memchr(drop->label, '\0', sizeof(drop->label)) == 0) {
        res->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return SPARK_WEIGHTD_IPC_KV_POOL_DROP_RESULT_BYTES;
    }
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; i++) {
        SparkWeightdKvPool *pool = &d->server->kv_pools[i];
        if (pool->generation == 0u || strcmp(pool->label, label) != 0) {
            continue;
        }
        if (pool->owner_connection != 0u || (pool->shared != 0u && pool->holder_mask != 0u)) {
            res->busy_count++;
            continue;
        }
        res->released_bytes += pool->chunk_bytes * pool->chunk_count;
        res->released_count++;
        wd_kv_pool_release(d->server, i, "dropped");
    }
    res->status = (uint32_t)SPARK_STATUS_OK;
    fprintf(stderr,
        "weightd kv pool drop label=%s released=%u bytes=%" PRIu64 " busy=%u kv_committed=%" PRIu64 "\n",
        label, res->released_count, res->released_bytes, res->busy_count,
        d->server->kv_committed_bytes);
    return SPARK_WEIGHTD_IPC_KV_POOL_DROP_RESULT_BYTES;
}

#endif
