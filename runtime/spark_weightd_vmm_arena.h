#ifndef SPARKPIPE_WEIGHTD_VMM_ARENA_H
#define SPARKPIPE_WEIGHTD_VMM_ARENA_H

static uint32_t wd_kv_oldest_detached(const SparkWeightdServer *server, const SparkWeightdKvPool *keep);
static void SparkWeightdKvPoolRelease(SparkWeightdServer *server, uint32_t slot, const char *reason);
static SparkStatus wd_evict_group(SparkWeightdServer *server, SparkWeightdArena *arena, uint32_t group_index);
static SparkStatus wd_slot_release(SparkWeightdServer *server, SparkWeightdArena *arena);
static SparkStatus wd_load_recorded_wset(SparkWeightdArena *arena);

static uint64_t wd_vmm_round_up(uint64_t value, uint64_t multiple) {
    return (value + multiple - 1ull) / multiple * multiple;
}

static void wd_vmm_unmap_chunks(SparkWeightdArena *arena, uintptr_t base) {
    if (base == 0u) {
        return;
    }
    if (arena->pool_export_handle != 0) {
        (void)wd_dev_unmap(base, arena->chunk_bytes * arena->chunk_count);
    } else if (arena->chunk_handles != 0) {
        for (uint32_t i = 0u; i < arena->chunk_count; i++) {
            if (arena->chunk_handles[i] != 0) {
                (void)wd_dev_unmap(base + (uintptr_t)i * arena->chunk_bytes, arena->chunk_bytes);
            }
        }
    }
    if (arena->epoch_device != 0) {
        (void)wd_dev_unmap((uintptr_t)arena->epoch_device, arena->chunk_bytes);
    }
}

static void wd_vmm_free_handles(SparkWeightdArena *arena) {
    void *pool = arena->pool_export_handle;
    if (arena->epoch_handle != 0) {
        (void)wd_dev_release(arena->epoch_handle);
        arena->epoch_handle = 0;
    }
    if (pool != 0) {
        (void)wd_dev_release(pool);
        arena->pool_export_handle = 0;
    }
    if (arena->slot_handles != 0) {
        for (uint32_t i = 0u; i < arena->slot_count; i++) {
            if (arena->slot_handles[i] != 0) {
                (void)wd_dev_release(arena->slot_handles[i]);
            }
        }
        free(arena->slot_handles);
        free(arena->chunk_slots);
        free(arena->free_slots);
        free(arena->chunk_handles);
    } else if (arena->chunk_handles != 0) {
        for (uint32_t i = 0u; i < arena->chunk_count; i++) {
            if (arena->chunk_handles[i] != 0 && arena->chunk_handles[i] != pool) {
                (void)wd_dev_release(arena->chunk_handles[i]);
            }
        }
        free(arena->chunk_handles);
    }
}

static void wd_vmm_release(SparkWeightdArena *arena) {
    uintptr_t base = (uintptr_t)arena->device_base;
    uint64_t va_bytes = arena->virtual_bytes + (arena->epoch_device != 0 ? arena->chunk_bytes : 0ull);
    wd_vmm_unmap_chunks(arena, base);
    wd_vmm_free_handles(arena);
    free(arena->chunk_refs);
    free(arena->staging);
#ifdef SPARK_WD_HAS_MULTI_DIRECT
    for (uint32_t w = 0u; w < SPARK_WEIGHTD_LOAD_WORKERS; w++) {
        SparkWeightdDirectDestroy(arena->direct[w]);
        arena->direct[w] = 0;
    }
#else
    SparkWeightdDirectDestroy(arena->direct);
    arena->direct = 0;
#endif
    free(arena->recorded_keys);
    free(arena->recorded_groups);
    if (base != 0u) {
        wd_dev_va_free(base, va_bytes);
    }
    arena->slot_handles = 0;
    arena->chunk_slots = 0;
    arena->free_slots = 0;
    arena->slot_count = 0u;
    arena->live_slot_count = 0u;
    arena->free_slot_count = 0u;
    arena->chunk_handles = 0;
    arena->chunk_refs = 0;
    arena->chunk_count = 0u;
    arena->device_base = 0;
    arena->virtual_bytes = 0ull;
    arena->chunk_bytes = 0ull;
    arena->epoch_device = 0;
    arena->staging = 0;
    arena->recorded_keys = 0;
    arena->recorded_groups = 0;
    arena->recorded_count = 0u;
    arena->recorded_capacity = 0u;
}

static SparkStatus wd_vmm_map_epoch(SparkWeightdArena *arena, uintptr_t base,
    uint32_t chunk_count, uint64_t chunk_bytes) {
    void *epoch = 0;
    uintptr_t addr = base + (uintptr_t)chunk_count * chunk_bytes;
    SparkStatus st = wd_dev_alloc(chunk_bytes, "weightd epoch", &epoch);
    arena->epoch_handle = epoch;
    if (st == SPARK_STATUS_OK) {
        st = wd_dev_map(addr, chunk_bytes, epoch, wd_epoch_writable());
    }
    if (st == SPARK_STATUS_OK) {
        arena->epoch_device = (void *)addr;
        arena->epoch = 0ull;
    }
    return st;
}

static SparkStatus wd_vmm_reserve_alloc(uint64_t arena_bytes, SparkWeightdArena *arena,
    uint32_t with_epoch) {
    uintptr_t base = 0u;
    uint64_t gran = 0u;
    uint64_t floor_chunk = with_epoch != 0u ? SPARK_WEIGHTD_EXPERT_CHUNK_BYTES : SPARK_WEIGHTD_VMM_CHUNK_BYTES;
    uint64_t chunk_bytes;
    uint64_t reserve_bytes;
    uint32_t chunk_count;
    SparkStatus st;
    if (wd_dev_open() != SPARK_STATUS_OK ||
        wd_dev_granularity(with_epoch, &gran) != SPARK_STATUS_OK || gran == 0u) {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    chunk_bytes = gran < floor_chunk ? floor_chunk : gran;
    if (with_epoch == 0u) {
        chunk_bytes = wd_vmm_round_up(chunk_bytes, gran);
    }
    chunk_count = (uint32_t)((arena_bytes + chunk_bytes - 1ull) / chunk_bytes);
    arena->chunk_handles = (void **)calloc(chunk_count, sizeof(void *));
    arena->chunk_refs = (uint32_t *)calloc(chunk_count, sizeof(uint32_t));
    if (arena->chunk_handles == 0 || arena->chunk_refs == 0) {
        wd_vmm_release(arena);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    reserve_bytes = ((uint64_t)chunk_count + (with_epoch != 0u ? 1ull : 0ull)) * chunk_bytes;
    st = wd_dev_va_reserve(reserve_bytes, "weightd arena", &base);
    if (st == SPARK_STATUS_OK && with_epoch != 0u) {
        st = wd_vmm_map_epoch(arena, base, chunk_count, chunk_bytes);
    }
    if (st != SPARK_STATUS_OK) {
        if (base != 0u) {
            wd_dev_va_free(base, reserve_bytes);
        }
        wd_vmm_release(arena);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    arena->device_base = (void *)base;
    arena->virtual_bytes = (uint64_t)chunk_count * chunk_bytes;
    arena->chunk_bytes = chunk_bytes;
    arena->chunk_count = chunk_count;
    arena->staging = (uint8_t *)malloc(SPARK_WEIGHTD_ARENA_STAGING_BYTES);
    if (arena->staging == 0) {
        wd_vmm_release(arena);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_vmm_ensure_range(SparkWeightdArena *arena, uint64_t offset, uint64_t bytes) {
    uintptr_t base = (uintptr_t)arena->device_base;
    uint32_t first;
    uint32_t last;
    if (bytes == 0u) {
        return SPARK_STATUS_OK;
    }
    first = (uint32_t)(offset / arena->chunk_bytes);
    last = (uint32_t)((offset + bytes - 1ull) / arena->chunk_bytes);
    for (uint32_t index = first; index <= last && index < arena->chunk_count; index++) {
        void *handle = 0;
        if (arena->chunk_handles[index] != 0) {
            continue;
        }
        if (wd_dev_alloc(arena->chunk_bytes, "weightd arena", &handle) != SPARK_STATUS_OK) {
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        if (wd_dev_map(base + (uintptr_t)index * arena->chunk_bytes,
                arena->chunk_bytes, handle, 1u) != SPARK_STATUS_OK) {
            (void)wd_dev_release(handle);
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        arena->chunk_handles[index] = handle;
    }
    return SPARK_STATUS_OK;
}

static SparkWeightdArena *wd_find_arena(SparkWeightdServer *server,
    const SparkWeightdIdentity *identity) {
    for (uint32_t index = 0u; index < server->arena_count; index++) {
        if (SparkWeightdIdentityEqual(&server->arenas[index].identity, identity)) {
            return &server->arenas[index];
        }
    }
    return 0;
}

static uint32_t wd_arena_has_owner_leases(const SparkWeightdArena *arena, uint64_t owner) {
    if (arena->leases == 0) {
        return 0u;
    }
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_LEASE_COUNT_MAX; i++) {
        if (arena->leases->leases[i].count != 0u &&
            (owner == 0u || arena->leases->leases[i].owner == owner)) {
            return 1u;
        }
    }
    return 0u;
}

static uint32_t wd_arena_has_leases(const SparkWeightdArena *arena) {
    return wd_arena_has_owner_leases(arena, 0u);
}

static uint64_t wd_arena_resident_bytes(const SparkWeightdArena *arena) {
    if (arena->lazy == 0u) {
        return arena->identity.arena_bytes;
    }
    if (arena->slot_handles != 0) {
        return (uint64_t)arena->live_slot_count * arena->chunk_bytes;
    }
    return arena->pool_committed_bytes;
}

static void wd_remap_moved_arena(SparkWeightdServer *server, uint64_t moved_gen, uint32_t moved_slot) {
    for (uint32_t index = 0u; index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; index++) {
        SparkWeightdConnection *conn = &server->connections[index];
        for (uint32_t a = 0u; a < conn->attach_count; a++) {
            if (conn->attaches[a].arena_generation == moved_gen &&
                conn->attaches[a].arena_slot != moved_slot) {
                conn->attaches[a].arena_slot = moved_slot;
            }
        }
    }
}

static void wd_free_arena_slot(SparkWeightdServer *server, uint32_t slot) {
    uint64_t moved_generation;
    uint64_t resident = wd_arena_resident_bytes(&server->arenas[slot]);
    if (server->arenas[slot].device_base != 0) {
        wd_vmm_release(&server->arenas[slot]);
    }
    server->resident_bytes -= resident;
    free(server->arenas[slot].experts);
    if (server->arenas[slot].leases != 0) {
        free(server->arenas[slot].leases->pins);
        free(server->arenas[slot].leases);
    }
    SparkWeightdManifestDestroy(&server->arenas[slot].manifest);
    free(server->arenas[slot].needed_chunks);
    free(server->arenas[slot].created_chunks);
    server->arena_count--;
    if (slot == server->arena_count) {
        memset(&server->arenas[slot], 0, sizeof(server->arenas[slot]));
        return;
    }
    moved_generation = server->arenas[server->arena_count].generation;
    server->arenas[slot] = server->arenas[server->arena_count];
    if (server->arenas[slot].leases != 0) {
        server->arenas[slot].leases->manifest = &server->arenas[slot].manifest;
    }
    memset(&server->arenas[server->arena_count], 0, sizeof(server->arenas[server->arena_count]));
    wd_remap_moved_arena(server, moved_generation, slot);
}

static uint64_t wd_kv_floor(const SparkWeightdServer *server) {
    return server->kv_committed_bytes > server->config.kv_reserve_bytes
        ? server->kv_committed_bytes : server->config.kv_reserve_bytes;
}

static uint64_t wd_arena_ceiling(const SparkWeightdServer *server) {
    return server->config.device_bytes_max - wd_kv_floor(server);
}

static uint64_t wd_arena_full_bytes(const SparkWeightdArena *arena) {
    if (arena->lazy == 0u) {
        return arena->identity.arena_bytes;
    }
    if (arena->pool_export_handle != 0) {
        return arena->chunk_bytes * (uint64_t)arena->chunk_count;
    }
    return arena->preload_chunk_bytes + arena->expert_pool_bytes;
}

static uint32_t wd_attached_arena_budget(const SparkWeightdServer *server, uint64_t *budget) {
    uint32_t attached = 0u;
    *budget = 0u;
    for (uint32_t index = 0u; index < server->arena_count; index++) {
        if (server->arenas[index].refcount != 0u) {
            *budget += wd_arena_full_bytes(&server->arenas[index]);
            attached++;
        }
    }
    return attached;
}

static uint64_t wd_kv_limit(const SparkWeightdServer *server) {
    uint64_t budget = 0u;
    uint64_t lent;
    if (wd_attached_arena_budget(server, &budget) == 0u || server->config.kv_reserve_bytes == 0u) {
        return server->config.kv_reserve_bytes;
    }
    lent = budget < server->config.device_bytes_max ? server->config.device_bytes_max - budget : 0u;
    return lent > server->config.kv_reserve_bytes ? lent : server->config.kv_reserve_bytes;
}

static uint32_t wd_srv_short(const SparkWeightdServer *server, uint64_t needed_bytes) {
    uint64_t ceiling = wd_arena_ceiling(server);
    if (server->resident_bytes > ceiling || needed_bytes > ceiling - server->resident_bytes) {
        return 1u;
    }
    return 0u;
}

static uint32_t wd_coldest_group(const SparkWeightdArena *arena) {
    uint32_t victim = arena->manifest.group_count;
    for (uint32_t i = 0u; i < arena->manifest.group_count; i++) {
        if (arena->experts[i].present != 0u &&
            (victim == arena->manifest.group_count ||
             arena->experts[i].last_use_ns < arena->experts[victim].last_use_ns)) {
            victim = i;
        }
    }
    return victim;
}

static void wd_evict_cold_groups(SparkWeightdServer *server, SparkWeightdArena *arena,
    uint64_t needed_bytes) {
    if (arena->lazy == 0u || arena->pool_export_handle != 0 ||
        arena->experts == 0 || arena->leases == 0) {
        return;
    }
    while (wd_srv_short(server, needed_bytes) != 0u) {
        uint32_t victim;
        if (arena->slot_handles != 0 && arena->free_slot_count != 0u) {
            if (wd_slot_release(server, arena) != SPARK_STATUS_OK) {
                return;
            }
            continue;
        }
        victim = wd_coldest_group(arena);
        if (victim == arena->manifest.group_count ||
            wd_evict_group(server, arena, victim) != SPARK_STATUS_OK) {
            return;
        }
    }
}

static uint32_t wd_arena_older(const SparkWeightdArena *cand, const SparkWeightdArena *cur) {
    if (cand->last_use_ns != cur->last_use_ns) {
        return cand->last_use_ns < cur->last_use_ns ? 1u : 0u;
    }
    return cand->generation < cur->generation ? 1u : 0u;
}

static uint32_t wd_find_coldest_arena(const SparkWeightdServer *server, uint32_t need_free_slots) {
    uint32_t best = server->arena_count;
    for (uint32_t i = 0u; i < server->arena_count; i++) {
        const SparkWeightdArena *a = &server->arenas[i];
        if (a->refcount != 0u || wd_arena_has_leases(a) != 0u) {
            continue;
        }
        if (need_free_slots != 0u && (a->slot_handles == 0 || a->free_slot_count == 0u)) {
            continue;
        }
        if (best == server->arena_count || wd_arena_older(a, &server->arenas[best]) != 0u) {
            best = i;
        }
    }
    return best;
}

static void wd_reclaim_cold_weights(SparkWeightdServer *server, uint64_t needed_bytes) {
    while (wd_srv_short(server, needed_bytes) != 0u) {
        uint32_t slot = wd_find_coldest_arena(server, 1u);
        if (slot == server->arena_count ||
            wd_slot_release(server, &server->arenas[slot]) != SPARK_STATUS_OK) {
            break;
        }
    }
    while (wd_srv_short(server, needed_bytes) != 0u) {
        uint32_t slot = wd_find_coldest_arena(server, 0u);
        if (slot == server->arena_count) {
            return;
        }
        wd_evict_cold_groups(server, &server->arenas[slot], needed_bytes);
        if (wd_srv_short(server, needed_bytes) == 0u) {
            return;
        }
        wd_free_arena_slot(server, slot);
    }
}

static void wd_reclaim_cold(SparkWeightdServer *server, uint64_t needed_bytes) {
    while (wd_srv_short(server, needed_bytes) != 0u &&
           server->kv_committed_bytes > server->config.kv_reserve_bytes) {
        uint32_t victim = wd_kv_oldest_detached(server, 0);
        if (victim == SPARK_WEIGHTD_KV_POOL_COUNT_MAX) {
            break;
        }
        SparkWeightdKvPoolRelease(server, victim, "arena_needs_room");
    }
    wd_reclaim_cold_weights(server, needed_bytes);
}

static void wd_reclaim_arena_slot(SparkWeightdServer *server) {
    uint32_t slot;
    if (server->arena_count < SPARK_WEIGHTD_ARENA_COUNT_MAX) {
        return;
    }
    slot = wd_find_coldest_arena(server, 0u);
    if (slot != server->arena_count) {
        wd_free_arena_slot(server, slot);
    }
}

static SparkStatus wd_attach_register(SparkWeightdServer *server,
    SparkWeightdConnection *connection, uint32_t arena_slot) {
    SparkWeightdArena *arena = &server->arenas[arena_slot];
    for (uint32_t index = 0u; index < connection->attach_count; index++) {
        if (connection->attaches[index].arena_generation == arena->generation) {
            SPARK_FAIL(SPARK_STATUS_DUPLICATE);
        }
    }
    if (connection->attach_count >= SPARK_WEIGHTD_ATTACHES_PER_CONNECTION_MAX) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    arena->refcount++;
    arena->last_use_ns = wd_now_ns();
    connection->attaches[connection->attach_count].arena_generation = arena->generation;
    connection->attaches[connection->attach_count].arena_slot = arena_slot;
    connection->attach_count++;
    return SPARK_STATUS_OK;
}

static void wd_detach_release(SparkWeightdServer *server, SparkWeightdConnection *connection,
    uint32_t attach_index) {
    uint32_t slot = connection->attaches[attach_index].arena_slot;
    uint64_t gen = connection->attaches[attach_index].arena_generation;
    if (slot < server->arena_count && server->arenas[slot].generation == gen &&
        server->arenas[slot].refcount != 0u) {
        server->arenas[slot].refcount--;
        server->arenas[slot].last_use_ns = wd_now_ns();
    }
    for (uint32_t i = attach_index; i + 1u < connection->attach_count; i++) {
        connection->attaches[i] = connection->attaches[i + 1u];
    }
    connection->attach_count--;
}

static SparkStatus wd_sidecar_ck128(const char *pack_path, char hex[SPARK_CK128_HEX_BYTES]) {
    char sidecar_path[SPARK_WEIGHTD_PATH_BYTES + 8];
    FILE *sidecar;
    int32_t written = snprintf(sidecar_path, sizeof(sidecar_path), "%s.ck128", pack_path);
    if (written <= 0 || (size_t)written >= sizeof(sidecar_path)) {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    sidecar = fopen(sidecar_path, "rb");
    if (sidecar == 0) {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (fread(hex, sizeof(hex[0]), SPARK_CK128_HEX_BYTES - 1u, sidecar) !=
        SPARK_CK128_HEX_BYTES - 1u || hex[0] == '\0') {
        (void)fclose(sidecar);
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    hex[32] = '\0';
    (void)fclose(sidecar);
    for (uint32_t i = 0u; i < 32u; i++) {
        char c = hex[i];
        if ((c < '0' || c > '9') && (c < 'a' || c > 'f')) {
            SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
        }
    }
    return SPARK_STATUS_OK;
}

static int32_t SparkWeightdSpineSpansValid(const SparkWeightdManifest *m, uint64_t limit_bytes) {
    if (m == 0 || (m->spine_count != 0u && m->spine == 0)) {
        return 0;
    }
    for (uint32_t i = 0u; i < m->spine_count; i++) {
        const SparkWeightdSpan *s = &m->spine[i];
        if (s->bytes == 0u || s->bytes > UINT64_MAX - s->offset) {
            return 0;
        }
        if (limit_bytes != 0u && s->offset + s->bytes > limit_bytes) {
            return 0;
        }
        if (i > 0u && s->offset < m->spine[i - 1u].offset + m->spine[i - 1u].bytes) {
            return 0;
        }
    }
    return 1;
}

static SparkStatus wd_sink_write_spine(SparkWeightdVerifySink *sink, const uint8_t *data,
    uint64_t offset, uint64_t bytes) {
    uint64_t limit = offset + bytes;
    if (!SparkWeightdSpineSpansValid(sink->spine_manifest, 0u)) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    while (sink->spine_index < sink->spine_manifest->spine_count) {
        const SparkWeightdSpan *span = &sink->spine_manifest->spine[sink->spine_index];
        uint64_t start = span->offset > offset ? span->offset : offset;
        uint64_t end = span->offset + span->bytes;
        if (span->offset >= limit) {
            break;
        }
        if (end > limit) {
            end = limit;
        }
        if (end > start) {
            SparkStatus st = wd_dev_write(sink->device + start, data + (start - offset), end - start);
            if (st != SPARK_STATUS_OK) {
                SPARK_RETURN(st);
            }
        }
        if (span->offset + span->bytes > limit) {
            break;
        }
        sink->spine_index++;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdVerifySinkWrite(void *context, const uint8_t *data,
    uint64_t offset, uint64_t bytes) {
    SparkWeightdVerifySink *sink = (SparkWeightdVerifySink *)context;
    SparkStatus paced;
    if (bytes > UINT64_MAX - offset) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    paced = SparkWeightdServerPace(sink->server, bytes);
    if (paced != SPARK_STATUS_OK) {
        return paced;
    }
    if (sink->hash == 1u) {
        SparkSha256Update(&sink->sha, data, (size_t)bytes);
    } else if (sink->hash == 2u) {
        SparkCk128Update(&sink->ck, data, (size_t)bytes);
    }
    if (sink->host != 0) {
        memcpy(sink->host + offset, data, (size_t)bytes);
        return SPARK_STATUS_OK;
    }
    if (sink->arena != 0) {
        SparkStatus ens = wd_vmm_ensure_range(sink->arena, offset, bytes);
        if (ens != SPARK_STATUS_OK) {
            SPARK_RETURN(ens);
        }
    }
    if (sink->device != 0 && sink->spine_manifest != 0) {
        return wd_sink_write_spine(sink, data, offset, bytes);
    }
    if (sink->device != 0) {
        SPARK_RETURN(wd_dev_write(sink->device + offset, data, bytes));
    }
    return SPARK_STATUS_OK;
}

typedef struct WdPackLoadArgs {
    SparkWeightdServer *server;
    const char *pack_path;
    int32_t fd;
    const SparkWeightdIdentity *identity;
    SparkWeightdArena *arena;
    const SparkWeightdManifest *spine_manifest;
    uint8_t *device;
    uint8_t *host;
    const struct stat *before;
    uint32_t *streamed_out;
} WdPackLoadArgs;

static SparkStatus wd_pack_check_digest(SparkWeightdVerifySink *sink, const WdPackLoadArgs *a,
    int32_t sidecar, const char *ck_hex, const char *mode) {
    char computed[SPARK_SHA256_HEX_BYTES];
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    const char *tag = a->host != 0 ? "hold" : "pack-verify";
    const char *expected = sidecar != 0 ? ck_hex : a->identity->pack_sha256;
    struct stat after;
    if (sink->hash == 2u) {
        SparkCk128Finalize(&sink->ck, digest);
        SparkCk128DigestToHex(digest, computed);
    } else if (sink->hash == 1u) {
        SparkSha256Finalize(&sink->sha, digest);
        SparkSha256DigestToHex(digest, computed);
    }
    if (sink->hash != 0u && strcmp(computed, expected) != 0) {
        fprintf(stderr, "weightd %s HASH MISMATCH path=%s mode=%s expected=%s computed=%s\n",
            tag, a->pack_path, mode, expected, computed);
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (fstat(a->fd, &after) != 0 || SparkWeightdPackStatSame(a->before, &after) == 0) {
        fprintf(stderr, "weightd %s path=%s changed while it was read\n", tag, a->pack_path);
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (sink->hash != 0u &&
        SparkWeightdReceiptRecord(a->pack_path, a->fd, a->before,
            sink->hash == 1u ? a->identity->pack_sha256 : 0,
            sink->hash == 2u ? ck_hex : 0, "weightd") != SPARK_STATUS_OK) {
        fprintf(stderr, "weightd %s path=%s receipt not written: the next cold load verifies again\n",
            tag, a->pack_path);
    }
    return SPARK_STATUS_OK;
}

static const char *wd_pack_init_sink(SparkWeightdVerifySink *sink, const WdPackLoadArgs *a,
    int32_t sidecar, const char *ck_hex) {
    const char *reason = "absent";
    SparkStatus st;
    memset(sink, 0, sizeof(*sink));
    sink->server = a->server;
    sink->arena = a->arena;
    sink->spine_manifest = a->spine_manifest;
    sink->device = a->device;
    sink->host = a->host;
    st = SparkWeightdReceiptCheck(a->pack_path, a->fd, a->identity->pack_sha256,
        sidecar != 0 ? ck_hex : 0, &reason);
    if (st == SPARK_STATUS_OK) {
        return "receipt";
    }
    sink->hash = sidecar != 0 ? 2u : 1u;
    if (a->host == 0) {
        fprintf(stderr, "weightd pack-verify path=%s receipt=%s status=%s: full %s verification\n",
            a->pack_path, reason, SparkStatusToString(st), sidecar != 0 ? "ck128" : "sha256");
    }
    if (sidecar != 0) {
        SparkCk128Initialize(&sink->ck);
        return "ck128";
    }
    SparkSha256Initialize(&sink->sha);
    return "sha256";
}

static SparkStatus wd_pack_verified_load(const WdPackLoadArgs *a) {
    SparkWeightdVerifySink sink;
    SparkWeightdStreamStats stats;
    char ck_hex[SPARK_SHA256_HEX_BYTES];
    const char *tag = a->host != 0 ? "hold" : "pack-verify";
    int32_t sidecar = wd_sidecar_ck128(a->pack_path, ck_hex) == SPARK_STATUS_OK ? 1 : 0;
    const char *mode = wd_pack_init_sink(&sink, a, sidecar, ck_hex);
    SparkStatus st = SPARK_STATUS_OK;
    double gbps;
    if (a->streamed_out != 0) {
        *a->streamed_out = 0u;
    }
    memset(&stats, 0, sizeof(stats));
    if (sink.hash != 0u || a->host != 0 || (a->device != 0 && a->spine_manifest == 0)) {
        st = SparkWeightdPackStream(a->pack_path, a->fd, a->identity->arena_bytes,
            SparkWeightdVerifySinkWrite, &sink, &stats);
        if (st == SPARK_STATUS_OK && a->streamed_out != 0) {
            *a->streamed_out = 1u;
        }
    }
    if (st != SPARK_STATUS_OK) {
        fprintf(stderr, "weightd %s path=%s read failed status=%s\n",
            tag, a->pack_path, SparkStatusToString(st));
        return st;
    }
    st = wd_pack_check_digest(&sink, a, sidecar, ck_hex, mode);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    gbps = stats.elapsed_ns != 0u ? (double)stats.bytes / (double)stats.elapsed_ns : 0.0;
    printf("weightd %s path=%s mode=%s bytes=%" PRIu64 " seconds=%.3f gbps=%.2f io=%s "
        "read_wait_s=%.3f work_s=%.3f\n",
        a->host != 0 ? "hold-verify" : "pack-verify", a->pack_path, mode, stats.bytes,
        (double)stats.elapsed_ns / 1e9, gbps, stats.direct != 0u ? "direct" : "buffered",
        (double)stats.wait_ns / 1e9, (double)stats.sink_ns / 1e9);
    fflush(stdout);
    return SPARK_STATUS_OK;
}

static SparkStatus wd_open_cold_pack(const char *pack_path, uint64_t arena_bytes,
    struct stat *st_out, int32_t *fd_out) {
    int32_t fd = open(pack_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "WDATTACH open-fail path=%s errno=%d\n", pack_path, errno);
        return SPARK_STATUS_IO_ERROR;
    }
    if (fstat(fd, st_out) != 0 || S_ISREG(st_out->st_mode) == 0 ||
        st_out->st_size < 0 || (uint64_t)st_out->st_size != arena_bytes) {
        fprintf(stderr, "WDATTACH size-mismatch path=%s size=%" PRId64 " arena=%" PRIu64 "\n",
            pack_path, (int64_t)st_out->st_size, arena_bytes);
        (void)close(fd);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    *fd_out = fd;
    return SPARK_STATUS_OK;
}

static void wd_fill_cold_attach_ok(SparkWeightdServer *server, uint32_t slot,
    uint32_t loaded, SparkWeightdIpcAttachResult *result) {
    const SparkWeightdArena *a = &server->arenas[slot];
    result->status = (uint32_t)SPARK_STATUS_OK;
    result->loaded_from_pack = loaded;
    result->refcount = a->refcount;
    result->arena_generation = a->generation;
    result->device_handle = (uint64_t)(uintptr_t)a->device_base;
    result->arena_bytes = a->identity.arena_bytes;
    result->resident_bytes = server->resident_bytes;
    result->arena_count = server->arena_count;
}

static SparkStatus wd_admit_cold_arena(SparkWeightdServer *server,
    const SparkWeightdIdentity *id) {
    wd_reclaim_cold(server, id->arena_bytes);
    wd_reclaim_arena_slot(server);
    if (server->resident_bytes + id->arena_bytes > wd_arena_ceiling(server) ||
        server->arena_count >= SPARK_WEIGHTD_ARENA_COUNT_MAX) {
        fprintf(stderr,
            "weightd attach refused: model=%s needs %" PRIu64 " bytes beside %" PRIu64 " resident "
            "under the ceiling %" PRIu64 ", %u of %u arenas held by attached or leased packs, "
            "kv_committed=%" PRIu64 " kv_reserve=%" PRIu64 " held by KV pools\n",
            id->model, id->arena_bytes, server->resident_bytes, wd_arena_ceiling(server),
            server->arena_count, SPARK_WEIGHTD_ARENA_COUNT_MAX,
            server->kv_committed_bytes, server->config.kv_reserve_bytes);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    return wd_node_mem_admit(server, id->arena_bytes, "weight arena", id->model);
}

static SparkStatus wd_load_cold_pending(WdPackLoadArgs *args, SparkWeightdArena *pending) {
    SparkStatus st = wd_vmm_reserve_alloc(args->identity->arena_bytes, pending, 0u);
    if (st != SPARK_STATUS_OK) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    args->arena = pending;
    args->device = (uint8_t *)pending->device_base;
    st = wd_pack_verified_load(args);
    if (st == SPARK_STATUS_OK) {
        st = wd_vmm_ensure_range(pending, 0u, args->identity->arena_bytes);
    }
    if (st != SPARK_STATUS_OK) {
        wd_vmm_release(pending);
    }
    return st;
}

static void wd_commit_cold_arena(SparkWeightdServer *server, SparkWeightdConnection *conn,
    const SparkWeightdIdentity *id, SparkWeightdArena *pending,
    SparkWeightdIpcAttachResult *result) {
    uint32_t slot = server->arena_count;
    SparkStatus st;
    free(pending->chunk_refs);
    free(pending->staging);
    memset(&server->arenas[slot], 0, sizeof(server->arenas[slot]));
    server->arenas[slot].identity = *id;
    server->arenas[slot].device_base = pending->device_base;
    server->arenas[slot].virtual_bytes = pending->virtual_bytes;
    server->arenas[slot].chunk_bytes = pending->chunk_bytes;
    server->arenas[slot].chunk_handles = pending->chunk_handles;
    server->arenas[slot].chunk_count = pending->chunk_count;
    server->arenas[slot].generation = ++server->next_arena_generation;
    server->arena_count++;
    server->resident_bytes += id->arena_bytes;
    st = wd_attach_register(server, conn, slot);
    if (st != SPARK_STATUS_OK) {
        wd_free_arena_slot(server, slot);
        result->status = (uint32_t)st;
        result->resident_bytes = server->resident_bytes;
        result->arena_count = server->arena_count;
        return;
    }
    wd_fill_cold_attach_ok(server, slot, 1u, result);
}

static void wd_srv_attach_cold(SparkWeightdServer *server, SparkWeightdConnection *conn,
    const SparkWeightdIpcAttach *request, SparkWeightdIpcAttachResult *result) {
    SparkWeightdIdentity identity = request->identity;
    SparkWeightdArena *arena;
    SparkWeightdArena pending;
    struct stat st_before;
    int32_t pack_fd = -1;
    SparkStatus st;
    memset(&pending, 0, sizeof(pending));
    result->resident_bytes = server->resident_bytes;
    result->arena_count = server->arena_count;
    st = wd_identity_prepare(&identity);
    if (st == SPARK_STATUS_OK) {
        st = wd_str_bounded(request->pack_path, SPARK_WEIGHTD_PATH_BYTES);
    }
    if (st != SPARK_STATUS_OK) {
        result->status = (uint32_t)st;
        return;
    }
    arena = wd_find_arena(server, &identity);
    if (arena != 0) {
        uint32_t slot = (uint32_t)(arena - server->arenas);
        st = arena->lazy != 0u ? SPARK_STATUS_INVALID_ARGUMENT
                               : wd_attach_register(server, conn, slot);
        result->status = (uint32_t)st;
        if (st == SPARK_STATUS_OK) {
            wd_fill_cold_attach_ok(server, slot, 0u, result);
        }
        return;
    }
    st = wd_open_cold_pack(request->pack_path, identity.arena_bytes, &st_before, &pack_fd);
    if (st != SPARK_STATUS_OK) {
        result->status = (uint32_t)st;
        return;
    }
    st = wd_admit_cold_arena(server, &identity);
    if (st == SPARK_STATUS_OK) {
        {
            WdPackLoadArgs args;
            memset(&args, 0, sizeof(args));
            args.server = server;
            args.pack_path = request->pack_path;
            args.fd = pack_fd;
            args.identity = &identity;
            args.before = &st_before;
            st = wd_load_cold_pending(&args, &pending);
        }
    }
    (void)close(pack_fd);
    result->resident_bytes = server->resident_bytes;
    result->arena_count = server->arena_count;
    if (st != SPARK_STATUS_OK) {
        result->status = (uint32_t)st;
        return;
    }
    wd_commit_cold_arena(server, conn, &identity, &pending, result);
}

#endif
