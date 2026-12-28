#ifndef SPARKPIPE_WEIGHTD_ATTACH_HELPERS_H
#define SPARKPIPE_WEIGHTD_ATTACH_HELPERS_H

static SparkStatus SparkWeightdPreloadSpine(SparkWeightdServer *server, SparkWeightdArena *arena,
    int32_t fd);
static SparkStatus wd_arena_chunk_ensure(SparkWeightdServer *server, SparkWeightdArena *arena,
    uint32_t first_chunk, uint32_t last_chunk);
static SparkStatus wd_alloc_direct_chunk(SparkWeightdServer *server, SparkWeightdArena *arena,
    uintptr_t base, uint32_t index);

static SparkStatus wd_expert_manifest_alloc(const char *pack_path, uint64_t arena_bytes,
    SparkWeightdManifest *manifest, SparkWeightdExpertEntry **entries_out, uint32_t *count_out) {
    char path[SPARK_WEIGHTD_PATH_BYTES + 10];
    SparkWeightdExpertEntry *entries;
    SparkStatus status;
    int32_t written = snprintf(path, sizeof(path), "%s.experts", pack_path);
    if (written <= 0 || (uint32_t)written >= sizeof(path)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    status = SparkWeightdManifestLoad(path, arena_bytes, manifest);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    entries = (SparkWeightdExpertEntry *)calloc(manifest->group_count + 1u, sizeof(*entries));
    if (!entries) {
        SparkWeightdManifestDestroy(manifest);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    for (uint32_t i = 0u; i < manifest->group_count; i++) {
        entries[i].layer = manifest->groups[i].layer;
        entries[i].expert = manifest->groups[i].expert;
    }
    *entries_out = entries;
    *count_out = manifest->group_count;
    return SPARK_STATUS_OK;
}

static void wd_stage_mesh_fd(SparkWeightdConnection *connection) {
    SparkWeightdIpcAttachLazyResult *result =
        (SparkWeightdIpcAttachLazyResult *)connection->response;
    int32_t fd;
    if (result->status != (uint32_t)SPARK_STATUS_OK) {
        return;
    }
    result->mesh_ready = SparkWeightdMeshReady();
    result->mesh_send_buffer_bytes = SPARK_WEIGHTD_MESH_REGION_BYTES;
    result->mesh_send_buffer_addr = result->mesh_ready != 0u ? SparkWeightdMeshBufferAddress() : 0u;
    if (!result->mesh_ready) {
        return;
    }
    fd = SparkWeightdMeshBufferFd();
    if (fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0 ||
        connection->response_fd_count >= SPARK_WEIGHTD_EXPORT_BATCH_MAX) {
        if (fd >= 0) {
            (void)close(fd);
        }
        while (connection->response_fd_count) {
            (void)close(connection->response_fds[--connection->response_fd_count]);
        }
        result->mesh_ready = 0u;
        result->pool_fd_staged = 0u;
        result->status = (uint32_t)SPARK_STATUS_IO_ERROR;
        return;
    }
    memmove(connection->response_fds + 1u, connection->response_fds,
        connection->response_fd_count * sizeof(connection->response_fds[0]));
    connection->response_fds[0] = fd;
    connection->response_fd_count++;
}

static SparkStatus wd_slots_fill(SparkWeightdServer *server, SparkWeightdArena *arena) {
    if (wd_dev_open() != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    for (uint32_t index = 0u; index < arena->slot_count; index++) {
        void *handle = 0;
        uint64_t ceiling = wd_arena_ceiling(server);
        if (arena->slot_handles[index]) {
            continue;
        }
        if (server->resident_bytes > ceiling ||
            arena->chunk_bytes > ceiling - server->resident_bytes ||
            wd_dev_alloc(arena->chunk_bytes, "weightd expert slot", &handle) != SPARK_STATUS_OK) {
            fprintf(stderr,
                "weightd expert pool refused: slot %u of %u (%" PRIu64 " bytes) does not fit "
                "beside %" PRIu64 " resident bytes under the %" PRIu64 "-byte arena ceiling\n",
                index, arena->slot_count, arena->chunk_bytes, server->resident_bytes, ceiling);
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        arena->slot_handles[index] = handle;
        arena->free_slots[arena->free_slot_count++] = index;
        arena->live_slot_count++;
        server->resident_bytes += arena->chunk_bytes;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_slot_release(SparkWeightdServer *server, SparkWeightdArena *arena) {
    uint32_t index;
    if (!arena->free_slot_count) {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    index = arena->free_slots[arena->free_slot_count - 1u];
    if (wd_dev_release(arena->slot_handles[index]) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    arena->free_slot_count--;
    arena->slot_handles[index] = 0;
    arena->live_slot_count--;
    server->resident_bytes -= arena->chunk_bytes;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_slots_create(SparkWeightdServer *server, SparkWeightdArena *arena) {
    uint32_t count = (uint32_t)(arena->expert_pool_bytes / arena->chunk_bytes);
    uint64_t slot_bytes = (uint64_t)count * arena->chunk_bytes;
    uint64_t ceiling = wd_arena_ceiling(server);
    SparkStatus status;
    if (!count || count > arena->chunk_count) {
        fprintf(stderr,
            "weightd lazy attach rejected: expert_pool_bytes %" PRIu64 " holds %u chunks of "
            "%" PRIu64 " bytes; the pool needs 1..%u chunks\n",
            arena->expert_pool_bytes, count, arena->chunk_bytes, arena->chunk_count);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (server->resident_bytes > ceiling || slot_bytes > ceiling - server->resident_bytes) {
        fprintf(stderr,
            "weightd lazy attach refused: model=%s needs a %" PRIu64 "-byte expert pool beside "
            "%" PRIu64 " resident under the ceiling %" PRIu64 ", kv_committed=%" PRIu64 " "
            "kv_reserve=%" PRIu64 " held by KV pools\n",
            arena->identity.model, slot_bytes, server->resident_bytes, ceiling,
            server->kv_committed_bytes, server->config.kv_reserve_bytes);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    status = wd_node_mem_admit(server, slot_bytes, "expert pool", arena->identity.model);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    arena->slot_handles = (void **)calloc(count, sizeof(*arena->slot_handles));
    arena->free_slots = (uint32_t *)calloc(count, sizeof(*arena->free_slots));
    arena->chunk_slots = (uint32_t *)calloc(arena->chunk_count, sizeof(*arena->chunk_slots));
    if (!arena->slot_handles || !arena->free_slots || !arena->chunk_slots) {
        free(arena->slot_handles);
        free(arena->free_slots);
        free(arena->chunk_slots);
        arena->slot_handles = 0;
        arena->free_slots = 0;
        arena->chunk_slots = 0;
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    arena->slot_count = count;
    for (uint32_t i = 0u; i < arena->chunk_count; i++) {
        arena->chunk_slots[i] = SPARK_WEIGHTD_SLOT_NONE;
    }
    status = wd_slots_fill(server, arena);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    printf("pool slots=%u chunk_bytes=%" PRIu64 " bytes=%" PRIu64 " arena=%" PRIu64 " "
        "(fixed physical pool; an eviction reassigns a slot)\n",
        count, arena->chunk_bytes, slot_bytes, arena->identity.arena_bytes);
    fflush(stdout);
    return SPARK_STATUS_OK;
}

static SparkStatus wd_premap_pool(SparkWeightdServer *server, SparkWeightdArena *arena) {
    void *handle = 0;
    uintptr_t base = (uintptr_t)arena->device_base;
    uint64_t gran = 0u;
    uint64_t span_bytes;
    uint64_t create_bytes;
    uint64_t ceiling;
    uint64_t started_ns;
    if (arena->expert_pool_bytes <= arena->identity.arena_bytes) {
        SPARK_RETURN(wd_slots_create(server, arena));
    }
    if (wd_dev_open() != SPARK_STATUS_OK ||
        wd_dev_granularity(1u, &gran) != SPARK_STATUS_OK || !gran) {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    span_bytes = arena->chunk_bytes * (uint64_t)arena->chunk_count;
    create_bytes = wd_vmm_round_up(span_bytes, gran);
    ceiling = wd_arena_ceiling(server);
    if (server->resident_bytes > ceiling || create_bytes > ceiling - server->resident_bytes) {
        fprintf(stderr,
            "weightd lazy attach refused: model=%s needs a %" PRIu64 "-byte pool allocation beside "
            "%" PRIu64 " resident under the ceiling %" PRIu64 ", kv_committed=%" PRIu64 " "
            "kv_reserve=%" PRIu64 " held by KV pools\n",
            arena->identity.model, create_bytes, server->resident_bytes, ceiling,
            server->kv_committed_bytes, server->config.kv_reserve_bytes);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (wd_node_mem_admit(server, create_bytes, "expert pool", arena->identity.model) !=
        SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    started_ns = wd_now_ns();
    if (wd_dev_alloc(create_bytes, "weightd expert pool", &handle) != SPARK_STATUS_OK) {
        fprintf(stderr, "WD-POOL-PREMAP-FAIL single-alloc create span=%" PRIu64 " failed\n",
            create_bytes);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (wd_dev_map(base, span_bytes, handle, 1u) != SPARK_STATUS_OK) {
        fprintf(stderr, "WD-POOL-PREMAP-FAIL map base=%" PRIu64 " span=%" PRIu64 "\n",
            (uint64_t)base, span_bytes);
        (void)wd_dev_release(handle);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    wd_mesh_device_probe("pool", arena->device_base, span_bytes);
    arena->pool_export_handle = handle;
    for (uint32_t i = 0u; i < arena->chunk_count; i++) {
        arena->chunk_handles[i] = handle;
    }
    arena->pool_committed_bytes += span_bytes;
    server->resident_bytes += span_bytes;
    printf("pool single-alloc chunks=%u span=%" PRIu64 " seconds=%.3f "
        "(one allocation for the whole arena; pooled chunks never evicted)\n",
        arena->chunk_count, span_bytes, (double)(wd_now_ns() - started_ns) / 1e9);
    fflush(stdout);
    return SPARK_STATUS_OK;
}

static void wd_fill_attach_lazy_res(const SparkWeightdServer *server,
    SparkWeightdConnection *conn, const SparkWeightdArena *arena,
    uint32_t loaded_from_pack, SparkWeightdIpcAttachLazyResult *result) {
    result->status = (uint32_t)SPARK_STATUS_OK;
    result->arena_generation = arena->generation;
    result->device_handle = (uint64_t)(uintptr_t)arena->device_base;
    result->arena_bytes = arena->identity.arena_bytes;
    result->resident_bytes = server->resident_bytes;
    result->expert_pool_bytes = arena->lazy != 0u ? arena->expert_pool_bytes : arena->identity.arena_bytes;
    result->refcount = arena->refcount;
    result->arena_count = server->arena_count;
    result->expert_count = arena->expert_count;
    result->chunk_bytes = arena->chunk_bytes;
    result->chunk_count = arena->chunk_count;
    result->loaded_from_pack = loaded_from_pack;
    if (arena->pool_export_handle && conn->response_fd_count < SPARK_WEIGHTD_EXPORT_BATCH_MAX) {
        int32_t pool_fd = -1;
        if (wd_dev_export_fd(arena->pool_export_handle, &pool_fd) == SPARK_STATUS_OK && pool_fd >= 0) {
            (void)fcntl(pool_fd, F_SETFD, FD_CLOEXEC);
            conn->response_fds[conn->response_fd_count++] = pool_fd;
            result->pool_fd_staged = 1u;
        }
    }
    (void)wd_manifest_identity(&arena->manifest, result->manifest_sha256);
}

typedef struct WdAttachCtx {
    SparkWeightdServer *server;
    SparkWeightdConnection *connection;
    const SparkWeightdIpcAttachLazy *request;
    SparkWeightdIpcAttachLazyResult *result;
    SparkWeightdIdentity identity;
    SparkWeightdManifest manifest;
    SparkWeightdExpertEntry *entries;
    struct stat pack_stat;
    uint32_t expert_count;
    uint32_t share_only;
    int32_t pack_fd;
} WdAttachCtx;

static void wd_attach_free_tmp(WdAttachCtx *ctx) {
    free(ctx->entries);
    ctx->entries = 0;
    SparkWeightdManifestDestroy(&ctx->manifest);
}

static void wd_attach_close_free(WdAttachCtx *ctx) {
    if (ctx->pack_fd >= 0) {
        (void)close(ctx->pack_fd);
        ctx->pack_fd = -1;
    }
    wd_attach_free_tmp(ctx);
}

static SparkStatus wd_attach_validate(WdAttachCtx *ctx) {
    uint64_t pool_bytes = ctx->request->expert_pool_bytes;
    uint64_t max_bytes = ctx->server->config.device_bytes_max - ctx->server->config.kv_reserve_bytes;
    if (wd_str_bounded(ctx->request->pack_path, SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (!pool_bytes || pool_bytes == UINT64_MAX || pool_bytes > max_bytes) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (stat(ctx->request->pack_path, &ctx->pack_stat) != 0 || ctx->pack_stat.st_size < 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if ((uint64_t)ctx->pack_stat.st_size != ctx->identity.arena_bytes) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SPARK_STATUS_OK;
}

static uint32_t wd_attach_can_replace(const SparkWeightdArena *arena, uint64_t pool_bytes,
    uint32_t share_only) {
    if (!arena || share_only || !arena->lazy) {
        return 0u;
    }
    if (pool_bytes == arena->expert_pool_bytes || arena->refcount) {
        return 0u;
    }
    return wd_arena_has_leases(arena) == 0u ? 1u : 0u;
}

static SparkStatus wd_attach_manifest_match(const SparkWeightdArena *arena,
    const SparkWeightdManifest *manifest) {
    size_t range_bytes = manifest->range_count * sizeof(*manifest->ranges);
    if (!arena->lazy || arena->manifest.range_count != manifest->range_count) {
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (memcmp(arena->manifest.ranges, manifest->ranges, range_bytes) != 0) {
        return SPARK_STATUS_HASH_MISMATCH;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_attach_refill_slots(SparkWeightdServer *server,
    SparkWeightdConnection *conn, uint32_t *slot_ptr) {
    uint32_t slot = *slot_ptr;
    SparkWeightdArena *arena = &server->arenas[slot];
    uint64_t generation = arena->generation;
    uint64_t reclaim_bytes;
    SparkStatus status;
    if (!arena->slot_handles || arena->live_slot_count >= arena->slot_count) {
        return SPARK_STATUS_OK;
    }
    reclaim_bytes = (uint64_t)(arena->slot_count - arena->live_slot_count) * arena->chunk_bytes;
    wd_reclaim_cold(server, reclaim_bytes);
    for (uint32_t i = 0u; i < server->arena_count; i++) {
        if (server->arenas[i].generation == generation) {
            slot = i;
        }
    }
    *slot_ptr = slot;
    status = wd_slots_fill(server, &server->arenas[slot]);
    if (status != SPARK_STATUS_OK) {
        wd_detach_release(server, conn, conn->attach_count - 1u);
    }
    return status;
}

static void wd_attach_reuse_arena(WdAttachCtx *ctx, SparkWeightdArena *arena) {
    SparkStatus status = wd_attach_manifest_match(arena, &ctx->manifest);
    uint32_t slot;
    wd_attach_free_tmp(ctx);
    if (status != SPARK_STATUS_OK) {
        ctx->result->status = (uint32_t)status;
        return;
    }
    if (ctx->request->expert_pool_bytes != arena->expert_pool_bytes) {
        fprintf(stderr,
            "weightd lazy attach rejected: model=%s pack_sha256=%s matches arena generation %" PRIu64 " "
            "but expert_pool_bytes %" PRIu64 " != the arena's %" PRIu64 "\n",
            ctx->identity.model, ctx->identity.pack_sha256, arena->generation,
            ctx->request->expert_pool_bytes, arena->expert_pool_bytes);
        ctx->result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return;
    }
    slot = (uint32_t)(arena - ctx->server->arenas);
    status = wd_attach_register(ctx->server, ctx->connection, slot);
    if (status == SPARK_STATUS_OK) {
        status = wd_attach_refill_slots(ctx->server, ctx->connection, &slot);
    }
    ctx->result->status = (uint32_t)status;
    if (status != SPARK_STATUS_OK) {
        return;
    }
    arena = &ctx->server->arenas[slot];
    if (ctx->share_only) {
        fprintf(stderr,
            "weightd shared attach model=%s pack_sha256=%s generation=%" PRIu64 " refcount=%u pool=%" PRIu64 "\n",
            ctx->identity.model, ctx->identity.pack_sha256, arena->generation,
            arena->refcount, arena->expert_pool_bytes);
    }
    wd_fill_attach_lazy_res(ctx->server, ctx->connection, arena, 0u, ctx->result);
}

static SparkStatus wd_attach_open_pack(WdAttachCtx *ctx) {
    WdPackLoadArgs args;
    ctx->pack_fd = open(ctx->request->pack_path, O_RDONLY | O_CLOEXEC);
    if (ctx->pack_fd < 0 || fstat(ctx->pack_fd, &ctx->pack_stat) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (S_ISREG(ctx->pack_stat.st_mode) == 0 ||
        (uint64_t)ctx->pack_stat.st_size != ctx->identity.arena_bytes) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (wd_skip_lazy_preverify(ctx->request->expert_pool_bytes, ctx->identity.arena_bytes)) {
        return SPARK_STATUS_OK;
    }
    memset(&args, 0, sizeof(args));
    args.server = ctx->server;
    args.pack_path = ctx->request->pack_path;
    args.fd = ctx->pack_fd;
    args.identity = &ctx->identity;
    args.before = &ctx->pack_stat;
    return wd_pack_verified_load(&args);
}

static SparkStatus wd_attach_init_arena(WdAttachCtx *ctx, uint32_t slot) {
    SparkWeightdArena *arena = &ctx->server->arenas[slot];
    memset(arena, 0, sizeof(*arena));
    arena->identity = ctx->identity;
    if (wd_vmm_reserve_alloc(ctx->identity.arena_bytes, arena, 1u) != SPARK_STATUS_OK) {
        memset(arena, 0, sizeof(*arena));
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    arena->lazy = 1u;
    arena->expert_pool_bytes = ctx->request->expert_pool_bytes;
    arena->experts = ctx->entries;
    arena->manifest = ctx->manifest;
    arena->expert_count = ctx->expert_count;
    arena->pack_stat = ctx->pack_stat;
    memcpy(arena->pack_path, ctx->request->pack_path, strlen(ctx->request->pack_path) + 1u);
    arena->generation = ++ctx->server->next_arena_generation;
    ctx->server->arena_count++;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_attach_alloc_chunks(SparkWeightdArena *arena) {
    SparkStatus status;
    arena->needed_chunks = (uint8_t *)calloc(arena->chunk_count, 1u);
    arena->created_chunks = (uint8_t *)calloc(arena->chunk_count, 1u);
    status = SparkWeightdLeaseTableCreate(&arena->manifest, &arena->leases);
    if (status != SPARK_STATUS_OK || arena->needed_chunks == 0 || arena->created_chunks == 0) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_attach_premap_load(WdAttachCtx *ctx, SparkWeightdArena *arena) {
    struct stat preloaded;
    uint32_t fused_spine = 0u;
    SparkStatus status = wd_premap_pool(ctx->server, arena);
#ifdef SPARK_WD_HAS_SPINE_LIB
    if (status == SPARK_STATUS_OK && arena->pool_export_handle) {
        WdPackLoadArgs args;
        memset(&args, 0, sizeof(args));
        args.server = ctx->server;
        args.pack_path = ctx->request->pack_path;
        args.fd = ctx->pack_fd;
        args.identity = &ctx->identity;
        args.spine_manifest = &arena->manifest;
        args.device = (uint8_t *)arena->device_base;
        args.before = &ctx->pack_stat;
        args.streamed_out = &fused_spine;
        status = wd_pack_verified_load(&args);
    }
#endif
    if (status == SPARK_STATUS_OK && fused_spine == 0u &&
        (wd_always_preload_spine() || arena->pool_export_handle)) {
        status = SparkWeightdPreloadSpine(ctx->server, arena, ctx->pack_fd);
    }
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (fstat(ctx->pack_fd, &preloaded) != 0 || SparkWeightdPackStatSame(&ctx->pack_stat, &preloaded) == 0) {
        return SPARK_STATUS_HASH_MISMATCH;
    }
    return SPARK_STATUS_OK;
}

static void wd_attach_fail_slot(WdAttachCtx *ctx, uint32_t slot, SparkStatus status) {
    wd_free_arena_slot(ctx->server, slot);
    ctx->result->status = (uint32_t)status;
    ctx->result->resident_bytes = ctx->server->resident_bytes;
    ctx->result->arena_count = ctx->server->arena_count;
}

static SparkStatus wd_attach_prepare_slot(WdAttachCtx *ctx, uint32_t *slot_out) {
    SparkStatus status = wd_attach_open_pack(ctx);
    uint32_t slot;
    if (status != SPARK_STATUS_OK) {
        wd_attach_close_free(ctx);
        ctx->result->status = (uint32_t)status;
        return status;
    }
    wd_reclaim_cold(ctx->server, ctx->request->expert_pool_bytes);
    wd_reclaim_arena_slot(ctx->server);
    if (ctx->server->arena_count >= SPARK_WEIGHTD_ARENA_COUNT_MAX) {
        fprintf(stderr,
            "weightd lazy attach refused: model=%s finds all %u arenas held by attached or leased packs\n",
            ctx->identity.model, SPARK_WEIGHTD_ARENA_COUNT_MAX);
        wd_attach_close_free(ctx);
        ctx->result->status = (uint32_t)SPARK_STATUS_CAPACITY_EXCEEDED;
        ctx->result->resident_bytes = ctx->server->resident_bytes;
        ctx->result->arena_count = ctx->server->arena_count;
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    slot = ctx->server->arena_count;
    status = wd_attach_init_arena(ctx, slot);
    if (status != SPARK_STATUS_OK) {
        wd_attach_close_free(ctx);
        ctx->result->status = (uint32_t)status;
        return status;
    }
    *slot_out = slot;
    return SPARK_STATUS_OK;
}

static void wd_attach_load_new(WdAttachCtx *ctx) {
    uint32_t slot = 0u;
    SparkWeightdArena *arena;
    SparkStatus status = wd_attach_prepare_slot(ctx, &slot);
    if (status != SPARK_STATUS_OK) {
        return;
    }
    arena = &ctx->server->arenas[slot];
    status = wd_load_recorded_wset(arena);
    if (status == SPARK_STATUS_OK) {
        status = wd_attach_alloc_chunks(arena);
    }
    if (status != SPARK_STATUS_OK) {
        (void)close(ctx->pack_fd);
        wd_attach_fail_slot(ctx, slot, status);
        return;
    }
    status = wd_attach_premap_load(ctx, arena);
    (void)close(ctx->pack_fd);
    if (status != SPARK_STATUS_OK) {
        wd_attach_fail_slot(ctx, slot, status);
        return;
    }
    arena->preload_chunk_bytes = arena->pool_committed_bytes -
        (arena->slot_handles ? (uint64_t)(arena->live_slot_count - arena->free_slot_count) * arena->chunk_bytes : 0u);
    status = wd_attach_register(ctx->server, ctx->connection, slot);
    if (status != SPARK_STATUS_OK) {
        wd_attach_fail_slot(ctx, slot, status);
        return;
    }
    wd_fill_attach_lazy_res(ctx->server, ctx->connection, &ctx->server->arenas[slot], 1u, ctx->result);
    printf("weightd lazy-attach model=%s experts=%u arena=%" PRIu64 " pool=%" PRIu64 "\n",
        ctx->identity.model, ctx->expert_count, ctx->identity.arena_bytes, ctx->request->expert_pool_bytes);
    fflush(stdout);
}

static void wd_srv_attach_lazy(SparkWeightdServer *server, SparkWeightdConnection *conn,
    const SparkWeightdIpcAttachLazy *request, SparkWeightdIpcAttachLazyResult *result,
    uint32_t share_only) {
    WdAttachCtx ctx;
    SparkWeightdArena *arena;
    SparkStatus status;
    memset(&ctx, 0, sizeof(ctx));
    ctx.server = server;
    ctx.connection = conn;
    ctx.request = request;
    ctx.result = result;
    ctx.identity = request->identity;
    ctx.share_only = share_only;
    ctx.pack_fd = -1;
    result->resident_bytes = server->resident_bytes;
    result->arena_count = server->arena_count;
    status = wd_identity_prepare(&ctx.identity);
    if (status == SPARK_STATUS_OK) {
        status = wd_attach_validate(&ctx);
    }
    if (status != SPARK_STATUS_OK) {
        result->status = (uint32_t)status;
        return;
    }
    status = wd_expert_manifest_alloc(request->pack_path, ctx.identity.arena_bytes,
        &ctx.manifest, &ctx.entries, &ctx.expert_count);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr,
            "weightd lazy attach rejected: %s.experts status=%s; "
            "generate the model-specific expert manifest before loading\n",
            request->pack_path, SparkStatusToString(status));
        result->status = (uint32_t)status;
        return;
    }
    arena = wd_find_arena(server, &ctx.identity);
    if (!arena && share_only) {
        fprintf(stderr,
            "weightd shared attach refused: no resident arena for model=%s revision=%s "
            "pack_sha256=%s; a share-only lane never loads its own copy\n",
            ctx.identity.model, ctx.identity.revision, ctx.identity.pack_sha256);
        wd_attach_free_tmp(&ctx);
        result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return;
    }
    if (wd_attach_can_replace(arena, request->expert_pool_bytes, share_only) != 0u) {
        fprintf(stderr,
            "weightd lazy attach replacing unreferenced arena: model=%s gen=%" PRIu64 " "
            "pool %" PRIu64 " -> %" PRIu64 "\n",
            ctx.identity.model, arena->generation, arena->expert_pool_bytes,
            request->expert_pool_bytes);
        wd_free_arena_slot(server, (uint32_t)(arena - server->arenas));
        arena = 0;
    }
    if (arena) {
        wd_attach_reuse_arena(&ctx, arena);
        return;
    }
    wd_attach_load_new(&ctx);
}

#ifdef SPARK_WD_HAS_SPINE_LIB
static SparkStatus wd_spine_pace_srv(void *context, uint64_t bytes) {
    return SparkWeightdServerPace((SparkWeightdServer *)context, bytes);
}
#else
static SparkStatus wd_spine_copy_span(SparkWeightdServer *server, SparkWeightdArena *arena,
    int32_t fd, const SparkWeightdSpan *span) {
    uint64_t off = span->offset;
    uint64_t end = span->offset + span->bytes;
    while (off < end) {
        uint64_t rem = end - off;
        size_t bytes = rem < SPARK_WEIGHTD_ARENA_STAGING_BYTES
            ? (size_t)rem : (size_t)SPARK_WEIGHTD_ARENA_STAGING_BYTES;
        SparkStatus paced = SparkWeightdServerPace(server, (uint64_t)bytes);
        ssize_t moved;
        if (paced != SPARK_STATUS_OK) {
            return paced;
        }
        moved = pread(fd, arena->staging, bytes, (off_t)off);
        if (moved < 0 && errno == EINTR) {
            continue;
        }
        if (moved <= 0 ||
            wd_dev_write((uint8_t *)arena->device_base + off, arena->staging, (uint64_t)moved) !=
                SPARK_STATUS_OK) {
            return SPARK_STATUS_IO_ERROR;
        }
#ifdef POSIX_FADV_DONTNEED
        (void)posix_fadvise(fd, (off_t)off, (off_t)moved, POSIX_FADV_DONTNEED);
#endif
        off += (uint64_t)moved;
    }
    return SPARK_STATUS_OK;
}
#endif

static uint64_t wd_count_spine_missing(const SparkWeightdArena *arena, const SparkWeightdSpan *s) {
    uint64_t missing = 0u;
    uint32_t first = (uint32_t)(s->offset / arena->chunk_bytes);
    uint32_t last = (uint32_t)((s->offset + (s->bytes - 1u)) / arena->chunk_bytes);
    for (uint32_t c = first; c <= last; c++) {
        if (!arena->chunk_handles[c]) {
            missing += arena->chunk_bytes;
        }
    }
    return missing;
}

static SparkStatus wd_ensure_span_chunks(SparkWeightdServer *server, SparkWeightdArena *arena,
    const SparkWeightdSpan *s) {
    uintptr_t base = (uintptr_t)arena->device_base;
    uint32_t first = (uint32_t)(s->offset / arena->chunk_bytes);
    uint32_t last = (uint32_t)((s->offset + (s->bytes - 1u)) / arena->chunk_bytes);
    for (uint32_t c = first; c <= last; c++) {
        if (!arena->chunk_handles[c]) {
            SparkStatus st = wd_alloc_direct_chunk(server, arena, base, c);
            if (st != SPARK_STATUS_OK) {
                SPARK_RETURN(st);
            }
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_ensure_spine_chunks(SparkWeightdServer *server, SparkWeightdArena *arena) {
    uint64_t missing = 0u;
    if (wd_dev_open() != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    for (uint32_t i = 0u; i < arena->manifest.spine_count; i++) {
        missing += wd_count_spine_missing(arena, &arena->manifest.spine[i]);
    }
    if (missing) {
        SparkStatus st = wd_node_mem_admit(server, missing, "weight spine", arena->identity.model);
        if (st != SPARK_STATUS_OK) {
            SPARK_RETURN(st);
        }
    }
    for (uint32_t i = 0u; i < arena->manifest.spine_count; i++) {
        SparkStatus st = wd_ensure_span_chunks(server, arena, &arena->manifest.spine[i]);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdPreloadSpine(SparkWeightdServer *server, SparkWeightdArena *arena,
    int32_t fd) {
    SparkStatus st;
    if (!arena->manifest.spine_count) {
        return SPARK_STATUS_OK;
    }
#ifdef SPARK_WD_HAS_SPINE_LIB
    if (!arena->chunk_bytes ||
        !SparkWeightdSpineSpansValid(&arena->manifest, (uint64_t)arena->chunk_count * arena->chunk_bytes)) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
#else
    if (!arena->staging) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
#endif
    st = wd_ensure_spine_chunks(server, arena);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
#ifdef SPARK_WD_HAS_SPINE_LIB
    return SparkWeightdSpinePreload(fd, &arena->manifest, arena->device_base, wd_spine_pace_srv, server);
#else
    for (uint32_t i = 0u; i < arena->manifest.spine_count; i++) {
        st = wd_spine_copy_span(server, arena, fd, &arena->manifest.spine[i]);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
#endif
}

static SparkStatus wd_map_pooled_chunk(SparkWeightdArena *arena, uintptr_t base, uint32_t index) {
    uint32_t pool_slot;
    if (!arena->free_slot_count) {
        fprintf(stderr, "WD-CHUNK-FAIL no free pool slot idx=%u slots=%u\n", index, arena->slot_count);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    pool_slot = arena->free_slots[arena->free_slot_count - 1u];
    if (wd_dev_map(base + (uintptr_t)index * arena->chunk_bytes, arena->chunk_bytes,
            arena->slot_handles[pool_slot], 1u) != SPARK_STATUS_OK) {
        fprintf(stderr, "WD-CHUNK-FAIL map idx=%u slot=%u\n", index, pool_slot);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    arena->free_slot_count--;
    arena->chunk_handles[index] = arena->slot_handles[pool_slot];
    arena->chunk_slots[index] = pool_slot;
    arena->pool_committed_bytes += arena->chunk_bytes;
    arena->created_chunks[index] = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_alloc_direct_chunk(SparkWeightdServer *server, SparkWeightdArena *arena,
    uintptr_t base, uint32_t index) {
    void *handle = 0;
    uint64_t ceiling = wd_arena_ceiling(server);
    if (server->resident_bytes > ceiling || arena->chunk_bytes > ceiling - server->resident_bytes) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (wd_dev_alloc(arena->chunk_bytes, "weightd arena chunk", &handle) != SPARK_STATUS_OK) {
        fprintf(stderr, "WD-CHUNK-FAIL create idx=%u bytes=%" PRIu64 "\n", index, arena->chunk_bytes);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (wd_dev_map(base + (uintptr_t)index * arena->chunk_bytes, arena->chunk_bytes, handle, 1u) !=
        SPARK_STATUS_OK) {
        (void)wd_dev_release(handle);
        fprintf(stderr, "WD-CHUNK-FAIL map idx=%u bytes=%" PRIu64 "\n", index, arena->chunk_bytes);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    arena->chunk_handles[index] = handle;
    arena->pool_committed_bytes += arena->chunk_bytes;
    server->resident_bytes += arena->chunk_bytes;
    arena->created_chunks[index] = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_arena_chunk_ensure(SparkWeightdServer *server, SparkWeightdArena *arena,
    uint32_t first_chunk, uint32_t last_chunk) {
    uintptr_t base = (uintptr_t)arena->device_base;
    if (wd_dev_open() != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    for (uint32_t index = first_chunk; index <= last_chunk; index++) {
        SparkStatus st = SPARK_STATUS_OK;
        if (arena->chunk_handles[index]) {
            continue;
        }
        if (arena->slot_handles) {
            st = wd_map_pooled_chunk(arena, base, index);
        } else {
            st = wd_alloc_direct_chunk(server, arena, base, index);
        }
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkWeightdArena *wd_attached_arena(SparkWeightdServer *server,
    SparkWeightdConnection *connection, uint64_t generation) {
    for (uint32_t i = 0u; i < connection->attach_count; i++) {
        uint32_t slot = connection->attaches[i].arena_slot;
        if (connection->attaches[i].arena_generation == generation &&
            slot < server->arena_count && server->arenas[slot].generation == generation) {
            return &server->arenas[slot];
        }
    }
    return 0;
}

#endif
