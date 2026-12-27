#ifndef SPARKPIPE_WEIGHTD_IPC_EXPORT_H
#define SPARKPIPE_WEIGHTD_IPC_EXPORT_H

static void wd_close_staged_fds(SparkWeightdConnection *connection) {
    for (uint32_t i = 0u; i < connection->response_fd_count; i++)
        (void)close(connection->response_fds[i]);
    connection->response_fd_count = 0u;
}

static SparkStatus wd_export_one(SparkWeightdConnection *connection, void *handle) {
    int32_t fd = -1;
    if (connection->response_fd_count >= SPARK_WEIGHTD_EXPORT_BATCH_MAX)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    if (wd_dev_export_fd(handle, &fd) != SPARK_STATUS_OK || fd < 0)
        return SPARK_STATUS_IO_ERROR;
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
        (void)close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    connection->response_fds[connection->response_fd_count++] = fd;
    return SPARK_STATUS_OK;
}

static void wd_export_batch(SparkWeightdServer *server, SparkWeightdConnection *conn,
    const SparkWeightdIpcExport *request, SparkWeightdIpcExportResult *result) {
    const SparkWeightdArena *arena = wd_attached_arena(server, conn, request->arena_generation);
    uint32_t count;
    result->arena_generation = request->arena_generation;
    result->batch_offset = request->batch_offset;
    if (!arena) {
        result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return;
    }
    if (arena->lazy != 0u || request->batch_offset >= arena->chunk_count) {
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return;
    }
    count = arena->chunk_count - request->batch_offset;
    if (count > SPARK_WEIGHTD_EXPORT_BATCH_MAX)
        count = SPARK_WEIGHTD_EXPORT_BATCH_MAX;
    for (uint32_t i = 0u; i < count; i++) {
        if (arena->chunk_handles[request->batch_offset + i] == 0) {
            result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
            return;
        }
    }
    for (uint32_t i = 0u; i < count; i++) {
        if (wd_export_one(conn, arena->chunk_handles[request->batch_offset + i]) != SPARK_STATUS_OK) {
            wd_close_staged_fds(conn);
            result->status = (uint32_t)SPARK_STATUS_IO_ERROR;
            return;
        }
    }
    result->chunk_bytes = arena->chunk_bytes;
    result->chunk_count = arena->chunk_count;
    result->batch_count = count;
    result->status = (uint32_t)SPARK_STATUS_OK;
}

static uint32_t wd_count_lease_chunks(SparkWeightdArena *arena, const SparkWeightdLease *lease) {
    uint32_t count = 0u;
    memset(arena->needed_chunks, 0, arena->chunk_count);
    for (uint32_t i = 0u; i < lease->count; i++) {
        wd_mark_group_chunks(arena, lease->groups[i]);
    }
    for (uint32_t i = 0u; i < arena->chunk_count; i++) {
        if (arena->needed_chunks[i] != 0u) {
            count++;
        }
    }
    return count;
}

static void wd_export_lease(SparkWeightdServer *server, SparkWeightdConnection *conn,
    const SparkWeightdIpcExportLease *req, SparkWeightdIpcExportLeaseResult *res) {
    SparkWeightdArena *arena = wd_attached_arena(server, conn, req->arena_generation);
    const SparkWeightdLease *lease;
    uint32_t ordinal = 0u;
    uint32_t count;
    res->base.arena_generation = req->arena_generation;
    res->base.batch_offset = req->batch_offset;
    res->lease_identifier = req->lease_identifier;
    res->base.status = (uint32_t)SPARK_STATUS_NOT_FOUND;
    if (!arena || !arena->lazy) {
        return;
    }
    lease = SparkWeightdLeaseFind(arena->leases, conn->owner, req->lease_identifier);
    if (lease == 0) {
        return;
    }
    res->base.status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
    if (req->reserved0 != 0u || arena->failure_status != SPARK_STATUS_OK) {
        return;
    }
    if (arena->pool_export_handle != 0) {
        res->lease_chunk_count = 0u;
        res->base.chunk_bytes = arena->chunk_bytes;
        res->base.chunk_count = arena->chunk_count;
        res->base.batch_count = 0u;
        res->base.status = (uint32_t)SPARK_STATUS_OK;
        return;
    }
    count = wd_count_lease_chunks(arena, lease);
    if (req->batch_offset >= count) {
        return;
    }
    res->lease_chunk_count = count;
    for (uint32_t i = 0u;
         i < arena->chunk_count && conn->response_fd_count < SPARK_WEIGHTD_EXPORT_BATCH_MAX; i++) {
        if (arena->needed_chunks[i] == 0u || ordinal++ < req->batch_offset)
            continue;
        res->chunk_indices[conn->response_fd_count] = i;
        if (arena->chunk_handles[i] == 0 ||
            wd_export_one(conn, arena->chunk_handles[i]) != SPARK_STATUS_OK) {
            wd_close_staged_fds(conn);
            res->base.status = (uint32_t)SPARK_STATUS_IO_ERROR;
            return;
        }
    }
    res->base.chunk_bytes = arena->chunk_bytes;
    res->base.chunk_count = arena->chunk_count;
    res->base.batch_count = conn->response_fd_count;
    res->base.status = (uint32_t)SPARK_STATUS_OK;
}

static uint32_t wd_on_slot_export(WdDispatchCtx *d) {
    const SparkWeightdIpcSlotExport *req = (const SparkWeightdIpcSlotExport *)d->req;
    SparkWeightdIpcSlotExportResult *res = (SparkWeightdIpcSlotExportResult *)d->resp;
    SparkWeightdArena *arena = wd_attached_arena(d->server, d->conn, req->arena_generation);
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    res->arena_generation = req->arena_generation;
    res->slot_offset = req->slot_offset;
    res->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
    if (!arena || !arena->lazy)
        return sizeof(*res);
    res->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
    if (req->reserved0 != 0u || arena->failure_status != SPARK_STATUS_OK)
        return sizeof(*res);
    if ((arena->slot_count != 0u && req->slot_offset >= arena->slot_count) ||
        (!arena->slot_count && req->slot_offset != 0u)) {
        return sizeof(*res);
    }
    res->chunk_bytes = arena->chunk_bytes;
    res->slot_count = arena->slot_count;
    for (uint32_t i = req->slot_offset;
         i < arena->slot_count && d->conn->response_fd_count < SPARK_WEIGHTD_EXPORT_BATCH_MAX; i++) {
        if (wd_export_one(d->conn, arena->slot_handles[i]) != SPARK_STATUS_OK) {
            wd_close_staged_fds(d->conn);
            res->status = (uint32_t)SPARK_STATUS_IO_ERROR;
            return sizeof(*res);
        }
    }
    res->batch_count = d->conn->response_fd_count;
    res->status = (uint32_t)SPARK_STATUS_OK;
    return sizeof(*res);
}

static SparkStatus wd_fill_lease_slots(const SparkWeightdArena *arena, uint32_t batch_offset,
    SparkWeightdIpcLeaseSlotsResult *res) {
    uint32_t ordinal = 0u;
    for (uint32_t i = 0u;
         i < arena->chunk_count && res->batch_count < SPARK_WEIGHTD_LEASE_SLOTS_BATCH_MAX; i++) {
        if (arena->needed_chunks[i] == 0u || ordinal++ < batch_offset)
            continue;
        if (arena->chunk_slots[i] >= arena->slot_count) {
            res->batch_count = 0u;
            return SPARK_STATUS_IO_ERROR;
        }
        res->chunk_indices[res->batch_count] = i;
        res->slot_indices[res->batch_count] = arena->chunk_slots[i];
        res->batch_count++;
    }
    return SPARK_STATUS_OK;
}

static uint32_t wd_on_lease_slots(WdDispatchCtx *d) {
    const SparkWeightdIpcLeaseSlots *req = (const SparkWeightdIpcLeaseSlots *)d->req;
    SparkWeightdIpcLeaseSlotsResult *res = (SparkWeightdIpcLeaseSlotsResult *)d->resp;
    SparkWeightdArena *arena = wd_attached_arena(d->server, d->conn, req->arena_generation);
    const SparkWeightdLease *lease;
    uint32_t count;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    res->arena_generation = req->arena_generation;
    res->lease_identifier = req->lease_identifier;
    res->batch_offset = req->batch_offset;
    res->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
    if (!arena || !arena->lazy)
        return sizeof(*res);
    lease = SparkWeightdLeaseFind(arena->leases, d->conn->owner, req->lease_identifier);
    if (lease == 0)
        return sizeof(*res);
    if (arena->slot_handles == 0) {
        res->status = (uint32_t)SPARK_STATUS_UNSUPPORTED;
        return sizeof(*res);
    }
    res->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
    if (req->reserved0 != 0u || arena->failure_status != SPARK_STATUS_OK)
        return sizeof(*res);
    count = wd_count_lease_chunks(arena, lease);
    if (!count || req->batch_offset >= count)
        return sizeof(*res);
    res->lease_chunk_count = count;
    res->status = (uint32_t)wd_fill_lease_slots(arena, req->batch_offset, res);
    return sizeof(*res);
}

static uint32_t wd_on_hello(WdDispatchCtx *d) {
    SparkWeightdIpcHelloAck *ack = (SparkWeightdIpcHelloAck *)d->resp;
    uint64_t cur = __atomic_load_n(&d->server->next_owner, __ATOMIC_RELAXED);
    do {
        if (d->conn->hello_done || cur == UINT64_MAX)
            return 0u;
    } while (!__atomic_compare_exchange_n(
        &d->server->next_owner, &cur, cur + 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED));
    d->conn->owner = cur + 1u;
    d->conn->hello_done = 1u;
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    ack->daemon_generation = d->server->daemon_generation;
    ack->resident_bytes = atomic_load_explicit(&d->server->published_resident_bytes, memory_order_acquire);
    ack->device_bytes_max = d->server->config.device_bytes_max;
    ack->status = (uint32_t)SPARK_STATUS_OK;
    ack->arena_count = atomic_load_explicit(&d->server->published_arena_count, memory_order_acquire);
    return SPARK_WEIGHTD_IPC_HELLO_ACK_BYTES;
}

static uint32_t wd_on_attach(WdDispatchCtx *d) {
    SparkWeightdIpcAttachResult *res = (SparkWeightdIpcAttachResult *)d->resp;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    wd_srv_attach_cold(d->server, d->conn, (const SparkWeightdIpcAttach *)d->req, res);
    return SPARK_WEIGHTD_IPC_ATTACH_RESULT_BYTES;
}

static uint32_t wd_on_export(WdDispatchCtx *d) {
    SparkWeightdIpcExportResult *res = (SparkWeightdIpcExportResult *)d->resp;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    wd_export_batch(d->server, d->conn, (const SparkWeightdIpcExport *)d->req, res);
    return SPARK_WEIGHTD_IPC_EXPORT_RESULT_BYTES;
}

static uint32_t wd_on_export_lease(WdDispatchCtx *d) {
    SparkWeightdIpcExportLeaseResult *res = (SparkWeightdIpcExportLeaseResult *)d->resp;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    wd_export_lease(d->server, d->conn, (const SparkWeightdIpcExportLease *)d->req, res);
    return sizeof(*res);
}

static uint32_t wd_on_attach_lazy(WdDispatchCtx *d) {
    SparkWeightdIpcAttachLazyResult *res = (SparkWeightdIpcAttachLazyResult *)d->resp;
    uint32_t kind = ((const SparkWeightdIpcHeader *)d->req)->kind;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    wd_srv_attach_lazy(d->server, d->conn, (const SparkWeightdIpcAttachLazy *)d->req, res,
        kind == SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED ? 1u : 0u);
    return SPARK_WEIGHTD_IPC_ATTACH_LAZY_RESULT_BYTES;
}

static uint32_t wd_on_ensure(WdDispatchCtx *d) {
    SparkWeightdIpcEnsureResult *res = (SparkWeightdIpcEnsureResult *)d->resp;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    res->status = (uint32_t)SPARK_STATUS_UNSUPPORTED;
    return SPARK_WEIGHTD_IPC_ENSURE_RESULT_BYTES;
}

static SparkStatus wd_run_acquire_record(WdDispatchCtx *d, SparkWeightdArena *arena,
    const SparkWeightdIpcAcquire *acq, uint64_t *lease_id_out) {
    WdAcquireReq req = { d->server, d->conn, arena, acq->keys, acq->count };
    SparkStatus st;
    if (acq->reserved0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    st = wd_acquire_wset(&req, lease_id_out);
    if (st != SPARK_STATUS_OK)
        return st;
    st = wd_record_wset_alloc(arena, acq->keys, acq->count);
    if (st != SPARK_STATUS_OK) {
        SparkStatus rl = SparkWeightdLeaseRelease(arena->leases, d->conn->owner, *lease_id_out);
        if (rl != SPARK_STATUS_OK)
            arena->failure_status = rl;
        *lease_id_out = 0u;
    }
    return st;
}

static uint32_t wd_on_acquire_release(WdDispatchCtx *d) {
    const SparkWeightdIpcHeader *hdr = (const SparkWeightdIpcHeader *)d->req;
    const SparkWeightdIpcAcquire *acq = (const SparkWeightdIpcAcquire *)d->req;
    const SparkWeightdIpcRelease *rel = (const SparkWeightdIpcRelease *)d->req;
    SparkWeightdIpcAcquireResult *res = (SparkWeightdIpcAcquireResult *)d->resp;
    uint64_t gen = hdr->kind == SPARK_WEIGHTD_IPC_KIND_ACQUIRE
        ? acq->arena_generation : rel->arena_generation;
    SparkWeightdArena *arena = wd_attached_arena(d->server, d->conn, gen);
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    res->arena_generation = gen;
    res->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
    if (arena != 0 && arena->lazy != 0u) {
        if (hdr->kind == SPARK_WEIGHTD_IPC_KIND_RELEASE) {
            res->lease_identifier = rel->lease_identifier;
            res->status = (uint32_t)SparkWeightdLeaseRelease(arena->leases,
                d->conn->owner, rel->lease_identifier);
            arena->last_use_ns = wd_now_ns();
        } else {
            res->status = (uint32_t)wd_run_acquire_record(d, arena, acq, &res->lease_identifier);
        }
    }
    res->resident_bytes = d->server->resident_bytes;
    return sizeof(*res);
}

#endif
