#ifndef SPARKPIPE_WEIGHTD_WORKING_SET_H
#define SPARKPIPE_WEIGHTD_WORKING_SET_H

static void wd_mark_group_chunks(SparkWeightdArena *arena, uint32_t group_index) {
    const SparkWeightdRangeGroup *group = &arena->manifest.groups[group_index];
    for (uint32_t i = 0u; i < group->range_count; i++) {
        const SparkWeightdRange *range = &arena->manifest.ranges[group->first_range + i];
        uint32_t first = (uint32_t)(range->offset / arena->chunk_bytes);
        uint32_t last = (uint32_t)((range->offset + range->bytes - 1u) / arena->chunk_bytes);
        memset(arena->needed_chunks + first, 1u, last - first + 1u);
    }
}

static SparkStatus wd_free_chunk(SparkWeightdServer *server, SparkWeightdArena *arena,
    uint32_t index) {
    uintptr_t base = (uintptr_t)arena->device_base;
    uintptr_t addr = base + (uintptr_t)index * arena->chunk_bytes;
    if (arena->pool_export_handle && arena->chunk_handles[index] == arena->pool_export_handle)
        return SPARK_STATUS_OK;
    if (!arena->chunk_handles[index])
        return SPARK_STATUS_OK;
    if (arena->slot_handles) {
        if (arena->chunk_slots[index] == SPARK_WEIGHTD_SLOT_NONE)
            return SPARK_STATUS_OK;
        if (arena->chunk_slots[index] >= arena->slot_count ||
            wd_dev_unmap(addr, arena->chunk_bytes) != SPARK_STATUS_OK) {
            arena->failure_status = SPARK_STATUS_IO_ERROR;
            return SPARK_STATUS_IO_ERROR;
        }
        arena->free_slots[arena->free_slot_count++] = arena->chunk_slots[index];
        arena->chunk_slots[index] = SPARK_WEIGHTD_SLOT_NONE;
        arena->chunk_handles[index] = 0;
        arena->pool_committed_bytes -= arena->chunk_bytes;
        return SPARK_STATUS_OK;
    }
    if (wd_dev_unmap(addr, arena->chunk_bytes) != SPARK_STATUS_OK ||
        wd_dev_release(arena->chunk_handles[index]) != SPARK_STATUS_OK) {
        arena->failure_status = SPARK_STATUS_IO_ERROR;
        return SPARK_STATUS_IO_ERROR;
    }
    arena->chunk_handles[index] = 0;
    arena->pool_committed_bytes -= arena->chunk_bytes;
    server->resident_bytes -= arena->chunk_bytes;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_unref_range_chunks(SparkWeightdServer *server, SparkWeightdArena *arena,
    const SparkWeightdRange *range) {
    uint32_t first = (uint32_t)(range->offset / arena->chunk_bytes);
    uint32_t last = (uint32_t)((range->offset + range->bytes - 1u) / arena->chunk_bytes);
    SparkStatus err = SPARK_STATUS_OK;
    for (uint32_t j = first; j <= last; j++) {
        if (!arena->chunk_refs[j]) {
            arena->failure_status = SPARK_STATUS_INTERNAL_ERROR;
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        arena->chunk_refs[j]--;
        if (!arena->chunk_refs[j]) {
            SparkStatus st = wd_free_chunk(server, arena, j);
            if (st != SPARK_STATUS_OK && err == SPARK_STATUS_OK)
                err = st;
        }
    }
    arena->expert_present_bytes -= range->bytes;
    return err;
}

static SparkStatus wd_evict_group(SparkWeightdServer *server, SparkWeightdArena *arena,
    uint32_t group_index) {
    const SparkWeightdRangeGroup *group = &arena->manifest.groups[group_index];
    SparkStatus err = SPARK_STATUS_OK;
    if (arena->pool_export_handle || arena->leases->pins[group_index])
        return SPARK_STATUS_BUSY;
    if (!arena->experts[group_index].present)
        return SPARK_STATUS_OK;
    arena->experts[group_index].present = 0u;
    arena->epoch++;
    if (arena->epoch_device) {
        SparkStatus st = wd_dev_write(arena->epoch_device, &arena->epoch, sizeof(uint64_t));
        if (wd_strict_epoch_write() != 0u && st != SPARK_STATUS_OK) {
            arena->epoch--;
            arena->experts[group_index].present = 1u;
            SPARK_RETURN(st);
        }
    }
    for (uint32_t i = 0u; i < group->range_count; i++) {
        SparkStatus st = wd_unref_range_chunks(server, arena,
            &arena->manifest.ranges[group->first_range + i]);
        if (st != SPARK_STATUS_OK && err == SPARK_STATUS_OK)
            err = st;
    }
    return err;
}

static void wd_log_mem_holders(const SparkWeightdServer *server, const SparkWeightdArena *arena,
    const char *reason, uint64_t need) {
    fprintf(stderr,
        "weightd acquire refused (%s): model=%s gen=%" PRIu64 " need=%" PRIu64 " "
        "resident=%" PRIu64 " ceiling=%" PRIu64 " holders:",
        reason, arena->identity.model, arena->generation, need,
        server->resident_bytes, wd_arena_ceiling(server));
    for (uint32_t i = 0u; i < server->arena_count; i++) {
        fprintf(stderr, " [%s gen=%" PRIu64 " ref=%u bytes=%" PRIu64 "]",
            server->arenas[i].identity.model, server->arenas[i].generation,
            server->arenas[i].refcount, wd_arena_resident_bytes(&server->arenas[i]));
    }
    fprintf(stderr, "\n");
}

static uint32_t wd_victim_before(const SparkWeightdArena *arena, uint32_t lhs, uint32_t rhs) {
    if (arena->experts[lhs].last_use_ns != arena->experts[rhs].last_use_ns)
        return arena->experts[lhs].last_use_ns < arena->experts[rhs].last_use_ns ? 1u : 0u;
    return lhs < rhs ? 1u : 0u;
}

static void wd_victim_sift_down(const SparkWeightdArena *arena, uint32_t *heap,
    uint32_t count, uint32_t root) {
    for (;;) {
        uint32_t best = root;
        uint32_t left = root * 2u + 1u;
        uint32_t right = left + 1u;
        uint32_t tmp;
        if (left < count && wd_victim_before(arena, heap[left], heap[best]) != 0u)
            best = left;
        if (right < count && wd_victim_before(arena, heap[right], heap[best]) != 0u)
            best = right;
        if (best == root)
            return;
        tmp = heap[root];
        heap[root] = heap[best];
        heap[best] = tmp;
        root = best;
    }
}

static uint32_t wd_victim_build_heap(const SparkWeightdArena *arena, uint32_t *heap) {
    uint32_t count = 0u;
    if (!heap || arena->manifest.group_count == 0u)
        return 0u;
    for (uint32_t i = 0u; i < arena->manifest.group_count; i++) {
        if (arena->experts[i].present && !arena->leases->pins[i])
            heap[count++] = i;
    }
    for (uint32_t i = count / 2u; i > 0u; i--)
        wd_victim_sift_down(arena, heap, count, i - 1u);
    return count;
}

static uint64_t wd_mark_pinned_retained(SparkWeightdArena *arena, uint64_t *new_needed_out) {
    uint64_t retained = 0u;
    uint64_t new_needed = 0u;
    memset(arena->needed_chunks, 0, arena->chunk_count);
    for (uint32_t i = 0u; i < arena->manifest.group_count; i++) {
        if (arena->leases->pins[i])
            wd_mark_group_chunks(arena, i);
    }
    for (uint32_t i = 0u; i < arena->chunk_count; i++) {
        if (arena->needed_chunks[i]) {
            retained += arena->chunk_bytes;
            if (!arena->chunk_handles[i]) {
                arena->needed_chunks[i] = 2u;
                new_needed += arena->chunk_bytes;
            }
        }
    }
    *new_needed_out = new_needed;
    return retained;
}

static uint32_t wd_budget_fits(const SparkWeightdArena *arena, uint64_t bytes, uint64_t avail) {
    if (bytes > avail)
        return 0u;
    if (bytes <= arena->preload_chunk_bytes)
        return 1u;
    return (bytes - arena->preload_chunk_bytes <= arena->expert_pool_bytes) ? 1u : 0u;
}

static uint32_t wd_victim_pop_valid(SparkWeightdArena *arena, uint32_t *heap_count_io,
    uint32_t *victim_out) {
    while (*heap_count_io > 0u) {
        uint32_t victim = arena->victim_heap[0];
        uint32_t count = --(*heap_count_io);
        if (count > 0u) {
            arena->victim_heap[0] = arena->victim_heap[count];
            wd_victim_sift_down(arena, arena->victim_heap, count, 0u);
        }
        if (arena->experts[victim].present && !arena->leases->pins[victim]) {
            *victim_out = victim;
            return 1u;
        }
    }
    return 0u;
}

static SparkStatus SparkWeightdAcquireBudget(SparkWeightdServer *server,
    SparkWeightdArena *arena) {
    uint64_t new_needed = 0u;
    uint64_t retained = wd_mark_pinned_retained(arena, &new_needed);
    uint64_t other = server->resident_bytes - wd_arena_resident_bytes(arena);
    uint64_t ceiling = wd_arena_ceiling(server);
    uint64_t budget = arena->pool_export_handle
        ? arena->chunk_bytes * (uint64_t)arena->chunk_count : arena->expert_pool_bytes;
    uint32_t heap_count;
    if (retained > budget || other > ceiling || retained > ceiling - other) {
        wd_log_mem_holders(server, arena, "budget", retained);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (new_needed <= UINT64_MAX - arena->pool_committed_bytes &&
        wd_budget_fits(arena, arena->pool_committed_bytes + new_needed, ceiling - other) != 0u)
        return SPARK_STATUS_OK;
    heap_count = wd_victim_build_heap(arena, arena->victim_heap);
    for (;;) {
        uint64_t bytes = arena->pool_committed_bytes + new_needed;
        uint32_t victim = 0u;
        SparkStatus st;
        if (wd_budget_fits(arena, bytes, ceiling - other) != 0u)
            return SPARK_STATUS_OK;
        if (wd_victim_pop_valid(arena, &heap_count, &victim) == 0u) {
            wd_log_mem_holders(server, arena, "no_victim", bytes);
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        st = wd_evict_group(server, arena, victim);
        if (st != SPARK_STATUS_OK)
            SPARK_RETURN(st);
        (void)wd_mark_pinned_retained(arena, &new_needed);
    }
}

static SparkStatus wd_load_range_staging(SparkWeightdArena *arena, const SparkWeightdRange *range,
    const uint8_t *staging, uint64_t staging_base) {
    SparkCk128Context ctx;
    uint8_t digest[16];
    const uint8_t *source = staging + (range->offset - staging_base);
    SparkCk128Initialize(&ctx);
    SparkCk128Update(&ctx, source, (size_t)range->bytes);
    SparkCk128Finalize(&ctx, digest);
    if (memcmp(digest, range->digest, sizeof(digest)) != 0)
        return SPARK_STATUS_HASH_MISMATCH;
    if (wd_dev_write((uint8_t *)arena->device_base + range->offset, source, range->bytes) !=
        SPARK_STATUS_OK) {
        fprintf(stderr, "WD-LOADRANGE-FAIL write dst_off=%" PRIu64 " bytes=%" PRIu64 " gpu=%s\n",
            range->offset, range->bytes, wd_dev_last_err_str());
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

typedef struct WdLeaseSink {
    SparkWeightdServer *server;
    SparkWeightdArena *arena;
    const SparkWeightdRange **ranges;
    pthread_mutex_t *pace;
    SparkCk128Context context;
} WdLeaseSink;

typedef struct WdLoadWork {
    SparkWeightdServer *server;
    SparkWeightdArena *arena;
    SparkWeightdDirect *direct;
    pthread_mutex_t *pace;
    const SparkWeightdRange **ranges;
    uint32_t count;
    int32_t fd;
    uint32_t is_direct;
    SparkStatus status;
} WdLoadWork;

static int32_t wd_cmp_range_offset(const void *left, const void *right) {
    const SparkWeightdRange *a = *(const SparkWeightdRange *const *)left;
    const SparkWeightdRange *b = *(const SparkWeightdRange *const *)right;
    return a->offset < b->offset ? -1 : (a->offset > b->offset ? 1 : 0);
}

static SparkStatus wd_lease_sink_range(void *context, uint32_t span_index, uint64_t span_offset,
    const uint8_t *data, uint64_t bytes) {
    WdLeaseSink *sink = (WdLeaseSink *)context;
    const SparkWeightdRange *range = sink->ranges[span_index];
    uint8_t digest[16];
    SparkStatus paced;
    if (sink->pace)
        pthread_mutex_lock(sink->pace);
    paced = SparkWeightdServerPace(sink->server, bytes);
    if (sink->pace)
        pthread_mutex_unlock(sink->pace);
    if (paced != SPARK_STATUS_OK)
        SPARK_RETURN(paced);
    if (!span_offset && bytes == range->bytes)
        return wd_load_range_staging(sink->arena, range, data, range->offset);
    if (!span_offset)
        SparkCk128Initialize(&sink->context);
    SparkCk128Update(&sink->context, data, (size_t)bytes);
    if (wd_dev_write((uint8_t *)sink->arena->device_base + range->offset + span_offset,
            data, bytes) != SPARK_STATUS_OK) {
        fprintf(stderr, "WD-LOADRANGE-FAIL write dst_off=%" PRIu64 " bytes=%" PRIu64 " gpu=%s\n",
            range->offset + span_offset, bytes, wd_dev_last_err_str());
        return SPARK_STATUS_IO_ERROR;
    }
    if (span_offset + bytes == range->bytes) {
        SparkCk128Finalize(&sink->context, digest);
        if (memcmp(digest, range->digest, sizeof(digest)) != 0)
            return SPARK_STATUS_HASH_MISMATCH;
    }
    return SPARK_STATUS_OK;
}

static void *wd_load_worker_alloc(void *context) {
    WdLoadWork *work = (WdLoadWork *)context;
    SparkWeightdDirectSpan *spans = (SparkWeightdDirectSpan *)calloc(work->count, sizeof(*spans));
    WdLeaseSink sink;
    if (!spans) {
        work->status = SPARK_STATUS_CAPACITY_EXCEEDED;
        return 0;
    }
    for (uint32_t i = 0u; i < work->count; i++) {
        spans[i].offset = work->ranges[i]->offset;
        spans[i].bytes = work->ranges[i]->bytes;
    }
    memset(&sink, 0, sizeof(sink));
    sink.server = work->server;
    sink.arena = work->arena;
    sink.ranges = work->ranges;
    sink.pace = work->pace;
    work->status = SparkWeightdDirectStream(work->direct, work->fd, work->is_direct,
        spans, work->count, wd_lease_sink_range, &sink, 0);
    free(spans);
    return 0;
}

typedef struct WdLoadRangesReq {
    SparkWeightdServer *server;
    SparkWeightdArena *arena;
    int32_t fd;
    uint32_t is_direct;
    const SparkWeightdRange **ranges;
    uint32_t count;
} WdLoadRangesReq;

static uint32_t wd_partition_load_works(const WdLoadRangesReq *req, uint32_t workers,
    pthread_mutex_t *pace, WdLoadWork works[SPARK_WEIGHTD_LOAD_WORKERS]) {
    uint64_t total = 0u;
    uint64_t taken = 0u;
    uint64_t share;
    uint32_t first = 0u;
    uint32_t used = 0u;
    for (uint32_t i = 0u; i < req->count; i++) {
        total += req->ranges[i]->bytes;
    }
    share = total / workers + 1u;
    for (uint32_t i = 0u; i < req->count && used < workers; i++) {
        taken += req->ranges[i]->bytes;
        if (taken >= share * (used + 1u) || i + 1u == req->count) {
            works[used].server = req->server;
            works[used].arena = req->arena;
#ifdef SPARK_WD_HAS_MULTI_DIRECT
            works[used].direct = req->arena->direct[used];
#else
            works[used].direct = req->arena->direct;
#endif
            works[used].pace = pace;
            works[used].ranges = &req->ranges[first];
            works[used].count = i + 1u - first;
            works[used].fd = req->fd;
            works[used].is_direct = req->is_direct;
            works[used].status = SPARK_STATUS_OK;
            first = i + 1u;
            used++;
        }
    }
    return used;
}

static SparkStatus wd_prepare_load_workers(SparkWeightdArena *arena,
    const SparkWeightdRange **ranges, uint32_t count, uint32_t *workers_out) {
    uint64_t total = 0u;
    uint32_t max_w = wd_max_load_workers();
    uint32_t workers;
    qsort(ranges, count, sizeof(*ranges), wd_cmp_range_offset);
    for (uint32_t i = 0u; i < count; i++) {
        total += ranges[i]->bytes;
    }
    workers = total / SPARK_WEIGHTD_LOAD_WORKER_MIN_BYTES < max_w
        ? (uint32_t)(total / SPARK_WEIGHTD_LOAD_WORKER_MIN_BYTES) : max_w;
    workers = workers ? workers : 1u;
#ifdef SPARK_WD_HAS_MULTI_DIRECT
    for (uint32_t i = 0u; i < workers; i++) {
        if (!arena->direct[i]) {
            SparkStatus st = SparkWeightdDirectCreate(SPARK_WEIGHTD_DIRECT_BLOCK_BYTES,
                SPARK_WEIGHTD_DIRECT_READERS, &arena->direct[i]);
            if (st != SPARK_STATUS_OK)
                return st;
        }
    }
#else
    if (!arena->direct) {
        SparkStatus st = SparkWeightdDirectCreate(SPARK_WEIGHTD_DIRECT_BLOCK_BYTES,
            SPARK_WEIGHTD_DIRECT_READERS, &arena->direct);
        if (st != SPARK_STATUS_OK)
            return st;
    }
#endif
    *workers_out = workers;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_load_ranges_run(const WdLoadRangesReq *req) {
    WdLoadWork works[SPARK_WEIGHTD_LOAD_WORKERS];
    pthread_t threads[SPARK_WEIGHTD_LOAD_WORKERS];
    pthread_mutex_t pace = PTHREAD_MUTEX_INITIALIZER;
    uint32_t workers = 1u;
    uint32_t used;
    uint32_t launched = 0u;
    SparkStatus st;
    if (!req->count)
        return SPARK_STATUS_OK;
    st = wd_prepare_load_workers(req->arena, req->ranges, req->count, &workers);
    if (st != SPARK_STATUS_OK)
        SPARK_RETURN(st);
    used = wd_partition_load_works(req, workers, wd_max_load_workers() > 1u ? &pace : 0, works);
    for (uint32_t i = 1u; i < used; i++) {
        if (pthread_create(&threads[launched], 0, wd_load_worker_alloc, &works[i]) != 0)
        break;
        launched++;
    }
    (void)wd_load_worker_alloc(&works[0]);
    for (uint32_t i = 1u + launched; i < used; i++) {
        (void)wd_load_worker_alloc(&works[i]);
    }
    for (uint32_t i = 0u; i < launched; i++) {
        (void)pthread_join(threads[i], 0);
    }
    for (uint32_t i = 0u; i < used && st == SPARK_STATUS_OK; i++) {
        st = works[i].status;
    }
    SPARK_RETURN(st);
}

static uint32_t wd_pack_stat_unchanged(const SparkWeightdArena *arena, int32_t fd,
    uint32_t check_inode) {
    struct stat info;
    if (fstat(fd, &info) != 0)
        return 0u;
    if (check_inode &&
        (info.st_dev != arena->pack_stat.st_dev || info.st_ino != arena->pack_stat.st_ino))
        return 0u;
    if (info.st_size != arena->pack_stat.st_size ||
        SparkWeightdPackMtimeNs(&info) != SparkWeightdPackMtimeNs(&arena->pack_stat))
        return 0u;
    return 1u;
}

static SparkStatus wd_load_lease_alloc(SparkWeightdServer *server, SparkWeightdArena *arena,
    int32_t fd, uint32_t is_direct, const SparkWeightdLease *lease) {
    const SparkWeightdRange **ranges;
    uint32_t count = 0u;
    WdLoadRangesReq req;
    SparkStatus status;
    if (wd_pack_stat_unchanged(arena, fd, 1u) == 0u)
        return SPARK_STATUS_HASH_MISMATCH;
    for (uint32_t i = 0u; i < lease->count; i++) {
        if (!arena->experts[lease->groups[i]].present)
        count += arena->manifest.groups[lease->groups[i]].range_count;
    }
    if (!count)
        return SPARK_STATUS_OK;
    ranges = (const SparkWeightdRange **)calloc(count, sizeof(*ranges));
    if (!ranges)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    count = 0u;
    for (uint32_t i = 0u; i < lease->count; i++) {
        const SparkWeightdRangeGroup *grp = &arena->manifest.groups[lease->groups[i]];
        if (arena->experts[lease->groups[i]].present)
        continue;
        for (uint32_t j = 0u; j < grp->range_count; j++) {
            ranges[count++] = &arena->manifest.ranges[grp->first_range + j];
        }
    }
    req.server = server;
    req.arena = arena;
    req.fd = fd;
    req.is_direct = is_direct;
    req.ranges = ranges;
    req.count = count;
    status = wd_load_ranges_run(&req);
    free(ranges);
    if (status != SPARK_STATUS_OK)
        SPARK_RETURN(status);
    return wd_pack_stat_unchanged(arena, fd, 0u) != 0u ? SPARK_STATUS_OK : SPARK_STATUS_HASH_MISMATCH;
}

static void wd_commit_lease_group(SparkWeightdArena *arena, uint32_t index) {
    const SparkWeightdRangeGroup *group = &arena->manifest.groups[index];
    for (uint32_t j = 0u; j < group->range_count; j++) {
        const SparkWeightdRange *range = &arena->manifest.ranges[group->first_range + j];
        uint32_t first = (uint32_t)(range->offset / arena->chunk_bytes);
        uint32_t last = (uint32_t)((range->offset + range->bytes - 1u) / arena->chunk_bytes);
        for (uint32_t k = first; k <= last; k++) {
            arena->chunk_refs[k]++;
        }
        arena->expert_present_bytes += range->bytes;
    }
    arena->experts[index].present = 1u;
}

static void wd_commit_lease(SparkWeightdArena *arena, const SparkWeightdLease *lease) {
    uint64_t now = wd_now_ns();
    arena->last_use_ns = now;
    for (uint32_t i = 0u; i < lease->count; i++) {
        uint32_t index = lease->groups[i];
        arena->experts[index].last_use_ns = now;
        if (!arena->experts[index].present)
        wd_commit_lease_group(arena, index);
    }
}

static uint32_t wd_lease_present(const SparkWeightdArena *arena, const SparkWeightdLease *lease) {
    for (uint32_t i = 0u; i < lease->count; i++) {
        if (!arena->experts[lease->groups[i]].present)
            return 0u;
    }
    return 1u;
}

static uint64_t wd_missing_needed_bytes(const SparkWeightdArena *arena) {
    uint64_t missing = 0u;
    if (arena->slot_handles)
        return 0u;
    for (uint32_t i = 0u; i < arena->chunk_count; i++) {
        if (arena->needed_chunks[i] && !arena->chunk_handles[i])
        missing += arena->chunk_bytes;
    }
    return missing;
}

static SparkStatus wd_admit_missing_chunks(SparkWeightdServer *server, SparkWeightdArena *arena) {
    uint64_t missing = wd_missing_needed_bytes(arena);
    if (missing) {
        SparkStatus st = wd_node_mem_admit(server, missing, "expert chunks", arena->identity.model);
        if (st != SPARK_STATUS_OK) {
            fprintf(stderr, "ACQUIRE-LOAD-STAGE stage=node_memory status=%u\n", (uint32_t)st);
            SPARK_RETURN(st);
        }
    }
    for (uint32_t i = 0u; i < arena->chunk_count; i++) {
        if (arena->needed_chunks[i] && !arena->chunk_handles[i]) {
            SparkStatus st = wd_arena_chunk_ensure(server, arena, i, i);
            if (st != SPARK_STATUS_OK) {
                fprintf(stderr, "ACQUIRE-LOAD-STAGE stage=chunk_ensure index=%u status=%u\n",
                    i, (uint32_t)st);
                SPARK_RETURN(st);
            }
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_acquire_load(SparkWeightdServer *server, SparkWeightdArena *arena,
    const SparkWeightdLease *lease) {
    uint32_t is_direct = 0u;
    int32_t fd;
    SparkStatus status;
    memset(arena->created_chunks, 0, arena->chunk_count);
    status = SparkWeightdAcquireBudget(server, arena);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "ACQUIRE-LOAD-STAGE stage=budget status=%u\n", (uint32_t)status);
        SPARK_RETURN(status);
    }
    status = wd_admit_missing_chunks(server, arena);
    if (status != SPARK_STATUS_OK)
        SPARK_RETURN(status);
    fd = SparkWeightdDirectOpen(arena->pack_path, &is_direct);
    if (fd < 0) {
        fprintf(stderr, "ACQUIRE-LOAD-STAGE stage=open_pack path=%s errno=%d\n",
            arena->pack_path, errno);
        return SPARK_STATUS_IO_ERROR;
    }
    status = wd_load_lease_alloc(server, arena, fd, is_direct, lease);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "ACQUIRE-LOAD-STAGE stage=load_lease status=%u\n", (uint32_t)status);
    } else if (wd_dev_sync() != SPARK_STATUS_OK) {
        fprintf(stderr, "ACQUIRE-LOAD-STAGE stage=load_complete cuda=%d\n", wd_dev_last_err_code());
        status = SPARK_STATUS_IO_ERROR;
    }
    close(fd);
    if (status == SPARK_STATUS_OK)
        wd_commit_lease(arena, lease);
    SPARK_RETURN(status);
}

static SparkStatus wd_record_key_alloc(SparkWeightdArena *arena, uint32_t layer, uint32_t expert) {
    const SparkWeightdRangeGroup *group = SparkWeightdManifestFind(&arena->manifest, layer, expert);
    uint32_t index;
    if (!group)
        return SPARK_STATUS_SCHEMA_ERROR;
    if (!arena->recorded_groups) {
        arena->recorded_groups = (uint8_t *)calloc(arena->manifest.group_count, 1u);
        if (!arena->recorded_groups)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    index = (uint32_t)(group - arena->manifest.groups);
    if (arena->recorded_groups[index])
        return SPARK_STATUS_OK;
    if (arena->recorded_count == arena->recorded_capacity) {
        size_t cap;
        uint64_t *grown;
        if (arena->recorded_capacity > UINT32_MAX / 2u)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        cap = arena->recorded_capacity ? (size_t)arena->recorded_capacity * 2u : 1024u;
        if (cap > SIZE_MAX / sizeof(*grown))
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        grown = (uint64_t *)realloc(arena->recorded_keys, cap * sizeof(*grown));
        if (!grown)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        arena->recorded_keys = grown;
        arena->recorded_capacity = (uint32_t)cap;
    }
    arena->recorded_groups[index] = 1u;
    arena->recorded_keys[arena->recorded_count++] = ((uint64_t)layer << 32u) | expert;
    return SPARK_STATUS_OK;
}

static void wd_forget_keys(SparkWeightdArena *arena, uint32_t original_count) {
    while (arena->recorded_count > original_count) {
        uint64_t key = arena->recorded_keys[--arena->recorded_count];
        const SparkWeightdRangeGroup *group = SparkWeightdManifestFind(&arena->manifest,
            (uint32_t)(key >> 32u), (uint32_t)key);
        if (group && arena->recorded_groups)
        arena->recorded_groups[group - arena->manifest.groups] = 0u;
    }
}

static SparkStatus wd_write_wset_file(const SparkWeightdArena *arena, const uint32_t (*pairs)[2]) {
    char path[SPARK_WEIGHTD_PATH_BYTES + 8u];
    char temporary[SPARK_WEIGHTD_PATH_BYTES + 16u];
    int32_t n1 = snprintf(path, sizeof(path), "%s.wset", arena->pack_path);
    int32_t n2 = snprintf(temporary, sizeof(temporary), "%s.XXXXXX", path);
    int32_t fd;
    SparkStatus status;
    if (n1 <= 0 || (size_t)n1 >= sizeof(path) || n2 <= 0 || (size_t)n2 >= sizeof(temporary))
        return SPARK_STATUS_IO_ERROR;
    fd = mkstemp(temporary);
    if (fd < 0)
        return SPARK_STATUS_IO_ERROR;
    status = wd_fd_write_all(fd, pairs, (size_t)arena->recorded_count * sizeof(*pairs));
    if (close(fd) != 0 && status == SPARK_STATUS_OK)
        status = SPARK_STATUS_IO_ERROR;
    if (status != SPARK_STATUS_OK || rename(temporary, path) != 0) {
        (void)unlink(temporary);
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_record_wset_alloc(SparkWeightdArena *arena, const SparkWeightdExpertKey *keys,
    uint32_t count) {
    uint32_t original_count = arena->recorded_count;
    uint32_t (*pairs)[2];
    SparkStatus status = SPARK_STATUS_OK;
    for (uint32_t i = 0u; i < count; i++) {
        status = wd_record_key_alloc(arena, keys[i].layer, keys[i].expert);
        if (status != SPARK_STATUS_OK) {
            wd_forget_keys(arena, original_count);
            fprintf(stderr, "weightd: recording failed pack=%s status=%d\n",
                arena->pack_path, (int32_t)status);
            return status;
        }
    }
    if (arena->recorded_count == original_count)
        return SPARK_STATUS_OK;
    pairs = (uint32_t (*)[2])calloc((size_t)arena->recorded_count, sizeof(*pairs));
    if (!pairs) {
        wd_forget_keys(arena, original_count);
        fprintf(stderr, "weightd: recording failed pack=%s status=%d\n",
            arena->pack_path, (int32_t)SPARK_STATUS_CAPACITY_EXCEEDED);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    for (uint32_t idx = 0u; idx < arena->recorded_count; idx++) {
        pairs[idx][0] = (uint32_t)(arena->recorded_keys[idx] >> 32u);
        pairs[idx][1] = (uint32_t)arena->recorded_keys[idx];
    }
    status = wd_write_wset_file(arena, (const uint32_t (*)[2])pairs);
    free(pairs);
    if (status != SPARK_STATUS_OK) {
        wd_forget_keys(arena, original_count);
        fprintf(stderr, "weightd: recording failed pack=%s status=%d\n",
            arena->pack_path, (int32_t)status);
    }
    return status;
}

static SparkStatus wd_read_wset_chunk(int32_t fd, uint32_t pairs[512], size_t *fill_out) {
    size_t fill = 0u;
    while (fill < sizeof(uint32_t) * 512u) {
        ssize_t got = read(fd, (uint8_t *)pairs + fill, sizeof(uint32_t) * 512u - fill);
        if (got < 0 && errno == EINTR)
        continue;
        if (got < 0)
            return SPARK_STATUS_IO_ERROR;
        if (!got)
        break;
        fill += (size_t)got;
    }
    *fill_out = fill;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_apply_wset_pairs(SparkWeightdArena *arena, const uint32_t *pairs, size_t fill) {
    size_t count = fill / (2u * sizeof(uint32_t));
    if ((fill % (2u * sizeof(uint32_t))) != 0u)
        return SPARK_STATUS_SCHEMA_ERROR;
    for (size_t idx = 0u; idx < count; idx++) {
        SparkStatus st = wd_record_key_alloc(arena, pairs[2u * idx], pairs[2u * idx + 1u]);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_load_recorded_wset(SparkWeightdArena *arena) {
    char path[SPARK_WEIGHTD_PATH_BYTES + 8u];
    uint32_t pairs[512];
    int32_t n = snprintf(path, sizeof(path), "%s.wset", arena->pack_path);
    int32_t fd;
    SparkStatus status = SPARK_STATUS_OK;
    if (n <= 0 || (size_t)n >= sizeof(path))
        return SPARK_STATUS_INVALID_ARGUMENT;
    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return errno == ENOENT ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    for (;;) {
        size_t fill = 0u;
        status = wd_read_wset_chunk(fd, pairs, &fill);
        if (status != SPARK_STATUS_OK || !fill)
        break;
        status = wd_apply_wset_pairs(arena, pairs, fill);
        if (status != SPARK_STATUS_OK)
        break;
    }
    if (!arena->recorded_count && status == SPARK_STATUS_OK)
        status = SPARK_STATUS_SCHEMA_ERROR;
    if (close(fd) != 0 && status == SPARK_STATUS_OK)
        status = SPARK_STATUS_IO_ERROR;
    fprintf(stderr, "WD-WSET loaded=%u status=%d path=%s\n",
        arena->recorded_count, (int32_t)status, path);
    return status;
}

typedef struct WdAcquireReq {
    SparkWeightdServer *server;
    SparkWeightdConnection *conn;
    SparkWeightdArena *arena;
    const SparkWeightdExpertKey *keys;
    uint32_t count;
} WdAcquireReq;

static void wd_log_acquire_fail(const WdAcquireReq *req, SparkStatus status) {
    static uint64_t fail_count;
    static uint64_t fail_shown;
    uint64_t retained = 0u;
    for (uint32_t i = 0u; i < req->arena->chunk_count; i++) {
        if (req->arena->needed_chunks[i])
        retained += req->arena->chunk_bytes;
    }
    fail_count++;
    if (fail_shown < 8u || (fail_count % 100000u) == 0u) {
        fprintf(stderr,
            "ACQUIRE-FAIL count=%" PRIu64 " layer0=%u expert0=%u key_count=%u status=%u "
            "budget: pool=%" PRIu64 " retained=%" PRIu64 " arena=%" PRIu64 " "
            "other_resident=%" PRIu64 " device_max=%" PRIu64 " chunk_count=%u\n",
            fail_count, req->count ? req->keys[0].layer : 0u,
            req->count ? req->keys[0].expert : 0u, req->count, (uint32_t)status,
            req->arena->expert_pool_bytes, retained,
            req->arena->chunk_bytes * (uint64_t)req->arena->chunk_count,
            req->server->resident_bytes - wd_arena_resident_bytes(req->arena),
            wd_arena_ceiling(req->server), req->arena->chunk_count);
        fail_shown++;
    }
}

static SparkStatus wd_report_sticky_fail(const WdAcquireReq *req) {
    static uint64_t af_count;
    static uint64_t af_shown;
    af_count++;
    if (af_shown < 8u || (af_count % 100000u) == 0u) {
        fprintf(stderr,
            "ACQUIRE-ARENA-FAILED count=%" PRIu64 " sticky_status=%u layer0=%u key_count=%u\n",
            af_count, (uint32_t)req->arena->failure_status,
            req->count ? req->keys[0].layer : 0u, req->count);
        af_shown++;
    }
    return req->arena->failure_status;
}

static SparkStatus wd_acquire_wset(const WdAcquireReq *req, uint64_t *identifier) {
    const SparkWeightdLease *lease;
    SparkStatus status;
    if (!req->arena->lazy)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (req->arena->failure_status != SPARK_STATUS_OK)
        return wd_report_sticky_fail(req);
    status = SparkWeightdLeaseAcquire(req->arena->leases, req->conn->owner,
        wd_conn_lane(req->conn), req->keys, req->count, identifier);
    if (status != SPARK_STATUS_OK)
        SPARK_RETURN(status);
    lease = SparkWeightdLeaseFind(req->arena->leases, req->conn->owner, *identifier);
    if (lease && wd_lease_present(req->arena, lease) != 0u) {
        wd_commit_lease(req->arena, lease);
        return SPARK_STATUS_OK;
    }
    status = wd_acquire_load(req->server, req->arena, lease);
    if (status == SPARK_STATUS_OK)
        SPARK_RETURN(status);
    wd_log_acquire_fail(req, status);
    for (uint32_t i = 0u; i < req->arena->chunk_count; i++) {
        if (req->arena->created_chunks[i] &&
            wd_free_chunk(req->server, req->arena, i) != SPARK_STATUS_OK)
        status = SPARK_STATUS_IO_ERROR;
    }
    (void)SparkWeightdLeaseRelease(req->arena->leases, req->conn->owner, *identifier);
    *identifier = 0u;
    SPARK_RETURN(status);
}

#endif
