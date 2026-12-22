#include <inttypes.h>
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
    if (SparkWeightdStringBounded(ctx->request->pack_path, SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (pool_bytes == 0ull || pool_bytes == UINT64_MAX || pool_bytes > max_bytes) {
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

static uint32_t wd_attach_can_replace(const SparkWeightdArena *arena, uint64_t pool_bytes, uint32_t share_only) {
    if (arena == 0 || share_only != 0u || arena->lazy == 0u) {
        return 0u;
    }
    if (pool_bytes == arena->expert_pool_bytes || arena->refcount != 0u) {
        return 0u;
    }
    if (SparkWeightdArenaHasLeases(arena) != 0u) {
        return 0u;
    }
    return 1u;
}

static SparkStatus wd_attach_manifest_match(const SparkWeightdArena *arena, const SparkWeightdManifest *manifest) {
    size_t range_bytes = manifest->range_count * sizeof(*manifest->ranges);
    if (arena->lazy == 0u || arena->manifest.range_count != manifest->range_count) {
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (memcmp(arena->manifest.ranges, manifest->ranges, range_bytes) != 0) {
        return SPARK_STATUS_HASH_MISMATCH;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_attach_refill_slots(SparkWeightdServer *server, SparkWeightdConnection *conn,
    uint32_t *slot_ptr) {
    uint32_t slot = *slot_ptr;
    SparkWeightdArena *arena = &server->arenas[slot];
    uint64_t generation = arena->generation;
    uint64_t reclaim_bytes;
    uint32_t index;
    SparkStatus status;
    if (arena->slot_handles == 0 || arena->live_slot_count >= arena->slot_count) {
        return SPARK_STATUS_OK;
    }
    reclaim_bytes = (uint64_t)(arena->slot_count - arena->live_slot_count) * arena->chunk_bytes;
    SparkWeightdServerReclaimCold(server, reclaim_bytes);
    for (index = 0u; index < server->arena_count; index++) {
        if (server->arenas[index].generation == generation) {
            slot = index;
        }
    }
    *slot_ptr = slot;
    arena = &server->arenas[slot];
    status = SparkWeightdSlotsFill(server, arena);
    if (status != SPARK_STATUS_OK) {
        SparkWeightdServerDetachRelease(server, conn, conn->attach_count - 1u);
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
    status = SparkWeightdServerAttachRegister(ctx->server, ctx->connection, slot);
    if (status == SPARK_STATUS_OK) {
        status = wd_attach_refill_slots(ctx->server, ctx->connection, &slot);
    }
    ctx->result->status = (uint32_t)status;
    if (status != SPARK_STATUS_OK) {
        return;
    }
    arena = &ctx->server->arenas[slot];
    if (ctx->share_only != 0u) {
        fprintf(stderr,
            "weightd shared attach model=%s pack_sha256=%s generation=%" PRIu64 " refcount=%u pool=%" PRIu64 "\n",
            ctx->identity.model, ctx->identity.pack_sha256, arena->generation,
            arena->refcount, arena->expert_pool_bytes);
    }
    SparkWeightdFillAttachLazyResult(ctx->server, ctx->connection, arena, 0u, ctx->result);
}

static SparkStatus wd_attach_open_pack(WdAttachCtx *ctx) {
    ctx->pack_fd = open(ctx->request->pack_path, O_RDONLY | O_CLOEXEC);
    if (ctx->pack_fd < 0 || fstat(ctx->pack_fd, &ctx->pack_stat) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (S_ISREG(ctx->pack_stat.st_mode) == 0 || (uint64_t)ctx->pack_stat.st_size != ctx->identity.arena_bytes) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (ctx->request->expert_pool_bytes > ctx->identity.arena_bytes) {
        return SPARK_STATUS_OK;
    }
    return SparkWeightdPackVerifiedLoad(ctx->server, ctx->request->pack_path, ctx->pack_fd,
        &ctx->identity, 0, 0, 0, 0, &ctx->pack_stat, 0);
}

static SparkStatus wd_attach_init_arena(WdAttachCtx *ctx, uint32_t slot) {
    SparkWeightdArena *arena = &ctx->server->arenas[slot];
    memset(arena, 0, sizeof(*arena));
    arena->identity = ctx->identity;
    if (SparkWeightdVmmReserve(ctx->identity.arena_bytes, arena) != SPARK_STATUS_OK) {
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
    ctx->server->next_arena_generation++;
    arena->generation = ctx->server->next_arena_generation;
    ctx->server->arena_count++;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_attach_alloc_chunks(SparkWeightdArena *arena) {
    SparkStatus status;
    arena->needed_chunks = calloc(arena->chunk_count, 1u);
    arena->created_chunks = calloc(arena->chunk_count, 1u);
    status = SparkWeightdLeaseTableCreate(&arena->manifest, &arena->leases);
    if (status != SPARK_STATUS_OK || arena->needed_chunks == 0 || arena->created_chunks == 0) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_attach_premap_load(WdAttachCtx *ctx, SparkWeightdArena *arena) {
    struct stat preloaded;
    uint32_t fused_spine = 0u;
    SparkStatus status = SparkWeightdPremapPool(ctx->server, arena);
    if (status == SPARK_STATUS_OK && arena->pool_export_handle != 0) {
        status = SparkWeightdPackVerifiedLoad(ctx->server, ctx->request->pack_path, ctx->pack_fd,
            &ctx->identity, 0, &arena->manifest, (uint8_t *)arena->device_base, 0, &ctx->pack_stat, &fused_spine);
    }
    if (status == SPARK_STATUS_OK && arena->pool_export_handle != 0 && fused_spine == 0u) {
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
    SparkWeightdServerFreeArenaSlot(ctx->server, slot);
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
    SparkWeightdServerReclaimCold(ctx->server, ctx->request->expert_pool_bytes);
    SparkWeightdServerReclaimArenaSlot(ctx->server);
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
    status = SparkWeightdLoadRecordedWorkingSet(arena);
    if (status != SPARK_STATUS_OK) {
        (void)close(ctx->pack_fd);
        SparkWeightdServerFreeArenaSlot(ctx->server, slot);
        ctx->result->status = (uint32_t)status;
        ctx->result->arena_count = ctx->server->arena_count;
        return;
    }
    status = wd_attach_alloc_chunks(arena);
    if (status != SPARK_STATUS_OK) {
        (void)close(ctx->pack_fd);
        SparkWeightdServerFreeArenaSlot(ctx->server, slot);
        ctx->result->status = (uint32_t)status;
        return;
    }
    status = wd_attach_premap_load(ctx, arena);
    (void)close(ctx->pack_fd);
    if (status != SPARK_STATUS_OK) {
        wd_attach_fail_slot(ctx, slot, status);
        return;
    }
    arena->preload_chunk_bytes = arena->pool_committed_bytes;
    status = SparkWeightdServerAttachRegister(ctx->server, ctx->connection, slot);
    if (status != SPARK_STATUS_OK) {
        wd_attach_fail_slot(ctx, slot, status);
        return;
    }
    SparkWeightdFillAttachLazyResult(ctx->server, ctx->connection, &ctx->server->arenas[slot], 1u, ctx->result);
    printf("weightd lazy-attach model=%s experts=%u arena=%" PRIu64 " pool=%" PRIu64 "\n",
        ctx->identity.model, ctx->expert_count,
        ctx->identity.arena_bytes, ctx->request->expert_pool_bytes);
    fflush(stdout);
}
