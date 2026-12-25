#ifndef SPARKPIPE_WEIGHTD_CLIENT_OPS_H
#define SPARKPIPE_WEIGHTD_CLIENT_OPS_H

static uint32_t wd_kv_label_valid(const char *label, size_t cap) {
    return label != 0 && label[0] != '\0' && strlen(label) < cap ? 1u : 0u;
}

static uint32_t wd_kv_grant_schema_ok(const SparkWeightdKvPoolRequest *req,
    const SparkWeightdIpcKvPoolAttachResult *resp) {
    if (resp->chunk_bytes != req->chunk_bytes || resp->chunk_capacity == 0u ||
        resp->chunk_capacity > SPARK_WEIGHTD_KV_POOL_CHUNKS_MAX) {
        return 0u;
    }
    if (resp->chunk_count > resp->chunk_capacity ||
        resp->metadata_fd_count != (req->metadata_bytes != 0u ? 1u : 0u) ||
        resp->metadata_bytes != req->metadata_bytes) {
        return 0u;
    }
    return resp->device_bytes == resp->chunk_bytes * resp->chunk_capacity &&
        resp->device_bytes >= req->device_bytes ? 1u : 0u;
}

static SparkStatus wd_cli_kv_attach(SparkWeightdClient *client,
    const SparkWeightdKvPoolRequest *req, SparkWeightdKvPoolGrant *grant, uint64_t timeout_ns) {
    SparkWeightdIpcKvPoolAttach wire;
    SparkWeightdIpcKvPoolAttachResult resp;
    int32_t fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
    WdCliFdFrame ff = {
        { SPARK_WEIGHTD_IPC_KIND_KV_POOL_ATTACH, &wire, sizeof(wire), &resp, sizeof(resp), timeout_ns },
        fds, SPARK_WEIGHTD_EXPORT_BATCH_MAX, 0u, 0u
    };
    SparkStatus st;
    if (client == 0 || req == 0 || grant == 0 || wd_kv_label_valid(req->label, sizeof(wire.label)) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(grant, 0, sizeof(*grant));
    grant->metadata_fd = -1;
    memset(&wire, 0, sizeof(wire));
    memcpy(wire.key, req->key, sizeof(wire.key));
    wire.device_bytes = req->device_bytes;
    wire.minimum_bytes = req->minimum_bytes;
    wire.chunk_bytes = req->chunk_bytes;
    wire.metadata_bytes = req->metadata_bytes;
    memcpy(wire.label, req->label, strlen(req->label));
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    grant->kv_reserve_bytes = resp.kv_reserve_bytes;
    grant->kv_committed_bytes = resp.kv_committed_bytes;
    if (ff.received != (resp.status == SPARK_STATUS_OK ? resp.metadata_fd_count : 0u) ||
        (resp.status == SPARK_STATUS_OK && wd_kv_grant_schema_ok(req, &resp) == 0u)) {
        st = SPARK_STATUS_SCHEMA_ERROR;
    }
    if (st == SPARK_STATUS_OK) {
        st = wd_status_from_wire(resp.status);
    }
    if (st != SPARK_STATUS_OK) {
        wd_close_fds(fds, ff.received);
        SPARK_RETURN(st);
    }
    grant->pool_generation = resp.pool_generation;
    grant->chunk_bytes = resp.chunk_bytes;
    grant->chunk_capacity = resp.chunk_capacity;
    grant->chunk_count = resp.chunk_count;
    grant->device_bytes = resp.device_bytes;
    grant->metadata_bytes = resp.metadata_bytes;
    grant->reattached = resp.reattached;
    grant->metadata_fd = resp.metadata_fd_count != 0u ? fds[0] : -1;
    return SPARK_STATUS_OK;
}

static uint32_t wd_kv_shared_schema_ok(const SparkWeightdKvSharedRequest *req,
    const SparkWeightdIpcKvSharedAttachResult *resp) {
    if (resp->chunk_bytes != req->chunk_bytes || resp->slot_count == 0u ||
        resp->slot_count % req->alignment_pages != 0u) {
        return 0u;
    }
    if (resp->device_bytes != (uint64_t)resp->slot_count * req->page_bytes ||
        resp->chunk_count != resp->device_bytes / resp->chunk_bytes ||
        resp->metadata_fd_count != 1u) {
        return 0u;
    }
    return resp->metadata_bytes == SparkKvSharedIndexBytes(resp->slot_count) &&
        resp->holder < SPARK_KV_SHARED_INDEX_HOLDERS_MAX ? 1u : 0u;
}

static SparkStatus wd_cli_kv_shared_attach(SparkWeightdClient *client,
    const SparkWeightdKvSharedRequest *req, SparkWeightdKvSharedGrant *grant,
    uint64_t timeout_ns) {
    SparkWeightdIpcKvSharedAttach wire;
    SparkWeightdIpcKvSharedAttachResult resp;
    int32_t fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
    WdCliFdFrame ff = {
        { SPARK_WEIGHTD_IPC_KIND_KV_SHARED_ATTACH, &wire, sizeof(wire), &resp, sizeof(resp), timeout_ns },
        fds, SPARK_WEIGHTD_EXPORT_BATCH_MAX, 0u, 0u
    };
    SparkStatus st;
    if (client == 0 || req == 0 || grant == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (wd_kv_label_valid(req->label, sizeof(wire.label)) == 0u || req->alignment_pages == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(grant, 0, sizeof(*grant));
    grant->metadata_fd = -1;
    memset(&wire, 0, sizeof(wire));
    memcpy(wire.key, req->key, sizeof(wire.key));
    memcpy(wire.layout_sha256, req->layout_sha256, sizeof(wire.layout_sha256));
    wire.chunk_bytes = req->chunk_bytes;
    wire.page_bytes = req->page_bytes;
    wire.alignment_pages = req->alignment_pages;
    memcpy(wire.label, req->label, strlen(req->label));
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (ff.received != (resp.status == SPARK_STATUS_OK ? 1u : 0u) ||
        (resp.status == SPARK_STATUS_OK && wd_kv_shared_schema_ok(req, &resp) == 0u)) {
        st = SPARK_STATUS_SCHEMA_ERROR;
    }
    if (st == SPARK_STATUS_OK) {
        st = wd_status_from_wire(resp.status);
    }
    if (st != SPARK_STATUS_OK) {
        wd_close_fds(fds, ff.received);
        if (st == SPARK_STATUS_UNSUPPORTED) {
            return st;
        }
        SPARK_RETURN(st);
    }
    grant->pool_generation = resp.pool_generation;
    grant->chunk_bytes = resp.chunk_bytes;
    grant->device_bytes = resp.device_bytes;
    grant->metadata_bytes = resp.metadata_bytes;
    grant->chunk_count = resp.chunk_count;
    grant->holder = resp.holder;
    grant->created = resp.created;
    grant->slot_count = resp.slot_count;
    grant->metadata_fd = fds[0];
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_kv_control(SparkWeightdClient *client, WdCliFrame *f,
    uint32_t wire_status_off) {
    uint32_t wire_status = 0u;
    SparkStatus st;
    if (client->next_request_id == UINT64_MAX) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    st = wd_cli_call(client, f->kind, f->req, f->req_bytes, f);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    memcpy(&wire_status, (const uint8_t *)f->resp + wire_status_off, sizeof(wire_status));
    SPARK_RETURN(wd_status_from_wire(wire_status));
}

static uint32_t wd_lease_export_hdr_ok(const SparkWeightdIpcExportLease *req,
    const SparkWeightdIpcExportLeaseResult *resp, uint32_t fds_received) {
    const SparkWeightdIpcExportResult *base = &resp->base;
    if (base->arena_generation != req->arena_generation ||
        resp->lease_identifier != req->lease_identifier ||
        base->batch_offset != req->batch_offset) {
        return 0u;
    }
    if (base->batch_count != fds_received ||
        base->batch_count > SPARK_WEIGHTD_EXPORT_BATCH_MAX ||
        base->reserved0 != 0u) {
        return 0u;
    }
    return resp->reserved1 == 0u && base->status <= SPARK_STATUS_UNSUPPORTED ? 1u : 0u;
}

static uint32_t wd_lease_export_geom_ok(const SparkWeightdIpcExportLeaseResult *resp) {
    const SparkWeightdIpcExportResult *base = &resp->base;
    if (base->chunk_bytes == 0u || base->chunk_count == 0u ||
        base->chunk_count > SPARK_WEIGHTD_MAP_CHUNK_COUNT_MAX) {
        return 0u;
    }
    if (base->chunk_bytes > UINT64_MAX / base->chunk_count ||
        resp->lease_chunk_count > base->chunk_count) {
        return 0u;
    }
    return resp->lease_chunk_count == 0u || base->batch_offset < resp->lease_chunk_count ? 1u : 0u;
}

static SparkStatus SparkWeightdValidateLeaseExport(const SparkWeightdIpcExportLease *req,
    const SparkWeightdIpcExportLeaseResult *resp, uint32_t fds_received) {
    const SparkWeightdIpcExportResult *base = &resp->base;
    uint32_t count;
    if (wd_lease_export_hdr_ok(req, resp, fds_received) == 0u) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    if (base->status != SPARK_STATUS_OK) {
        return base->batch_count == 0u ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
    }
    if (wd_lease_export_geom_ok(resp) == 0u) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    count = resp->lease_chunk_count - base->batch_offset;
    if (count > SPARK_WEIGHTD_EXPORT_BATCH_MAX) {
        count = SPARK_WEIGHTD_EXPORT_BATCH_MAX;
    }
    if (base->batch_count != count) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    for (uint32_t i = 0u; i < count; i++) {
        if (resp->chunk_indices[i] >= base->chunk_count ||
            (i != 0u && resp->chunk_indices[i] <= resp->chunk_indices[i - 1u])) {
            return SPARK_STATUS_SCHEMA_ERROR;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_reclaim_common(SparkWeightdClient *client, uint32_t kind,
    void *wire, uint32_t wire_bytes, SparkWeightdReclaimResult *res) {
    SparkWeightdIpcReclaimResult wr;
    WdCliFrame frame = { 0u, 0, 0u, &wr, SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES, res->resident_bytes };
    SparkStatus st = wd_cli_call(client, kind, wire, wire_bytes, &frame);
    res->resident_bytes = 0u;
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    res->status = wd_status_from_wire(wr.status);
    res->reclaimed_bytes = wr.reclaimed_bytes;
    res->resident_bytes = wr.resident_bytes;
    res->reclaimed_arena_count = wr.reclaimed_arena_count;
    res->arena_count = wr.arena_count;
    res->busy_arena_count = wr.busy_arena_count;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_wset_exchange(SparkWeightdClient *client, WdCliFrame *f,
    uint64_t generation, SparkWeightdWorkingSetResult *res) {
    SparkWeightdIpcAcquireResult resp;
    const SparkWeightdIpcHeader *hdr = (const SparkWeightdIpcHeader *)f->req;
    SparkStatus st;
    memset(res, 0, sizeof(*res));
    memset(&resp, 0, sizeof(resp));
    f->resp = &resp;
    f->resp_bytes = sizeof(resp);
    st = wd_cli_exchange_frame(client, f);
    res->status = st;
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (resp.arena_generation != generation ||
        (resp.status == SPARK_STATUS_OK && hdr->kind == SPARK_WEIGHTD_IPC_KIND_ACQUIRE &&
         resp.lease_identifier == 0u)) {
        res->status = SPARK_STATUS_SCHEMA_ERROR;
        return res->status;
    }
    res->status = wd_status_from_wire(resp.status);
    res->arena_generation = resp.arena_generation;
    res->lease_identifier = resp.lease_identifier;
    res->resident_bytes = resp.resident_bytes;
    return res->status;
}

static SparkStatus wd_mesh_query_followup(const char *socket_path, uint64_t rem_ns,
    uint64_t first_gen, uint32_t *outcome) {
    SparkWeightdClient *again_cli = 0;
    SparkWeightdHelloResult again;
    int32_t err = 0;
    SparkStatus st = wd_cli_open(socket_path, rem_ns, &again_cli, &again, &err);
    wd_cli_close(again_cli);
    if (st == SPARK_STATUS_OK && again.daemon_generation == first_gen) {
        fprintf(stderr,
            "WD-STATUS-UNSERVED socket=%s daemon_generation=%" PRIu64 ": "
            "weightd closed the connection on MESH_STATUS (kind 41); it predates the readiness surface\n",
            socket_path, first_gen);
        *outcome = SPARK_WEIGHTD_MESH_QUERY_UNSERVED;
        return SPARK_STATUS_UNSUPPORTED;
    }
    fprintf(stderr, "WD-STATUS-RESTARTED socket=%s\n", socket_path);
    *outcome = SPARK_WEIGHTD_MESH_QUERY_ABSENT;
    return SPARK_STATUS_IO_ERROR;
}

static SparkStatus wd_cli_mesh_status(SparkWeightdClient *client,
    SparkWeightdIpcMeshStatusResult *res, uint64_t timeout_ns) {
    SparkWeightdIpcMeshStatus wire;
    WdCliFrame f = { 0u, 0, 0u, res, sizeof(*res), timeout_ns };
    SparkStatus st;
    if (client == 0 || res == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(&wire, 0, sizeof(wire));
    wire.layout = SPARK_WEIGHTD_MESH_STATUS_LAYOUT;
    st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_MESH_STATUS, &wire, sizeof(wire), &f);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (res->layout == 0u || res->layout_compat == 0u ||
        res->layout_compat > res->layout || res->daemon_generation != client->daemon_generation) {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    if (res->layout_compat > SPARK_WEIGHTD_MESH_STATUS_LAYOUT) {
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if (res->status > (uint32_t)SPARK_STATUS_MAXIMUM) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_mesh_status_query(const char *socket_path, uint64_t timeout_ns,
    SparkWeightdIpcMeshStatusResult *res, uint32_t *outcome) {
    SparkWeightdClient *cli = 0;
    SparkWeightdHelloResult hello;
    uint64_t started = wd_now_ns();
    int32_t conn_err = 0;
    SparkStatus st;
    if (socket_path == 0 || res == 0 || outcome == 0 || timeout_ns == 0ull) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *outcome = SPARK_WEIGHTD_MESH_QUERY_FAULT;
    st = wd_cli_open(socket_path, timeout_ns, &cli, &hello, &conn_err);
    if (st == SPARK_STATUS_OK) {
        st = wd_cli_mesh_status(cli, res, wd_query_rem(started, timeout_ns, UINT64_C(1000000)));
        wd_cli_close(cli);
        if (st == SPARK_STATUS_OK) {
            *outcome = SPARK_WEIGHTD_MESH_QUERY_ANSWERED;
            return SPARK_STATUS_OK;
        }
        if (st == SPARK_STATUS_IO_ERROR) {
            return wd_mesh_query_followup(socket_path,
                wd_query_rem(started, timeout_ns, UINT64_C(1000000000)),
                hello.daemon_generation, outcome);
        }
    } else if (conn_err == ENOENT || conn_err == ECONNREFUSED) {
        *outcome = SPARK_WEIGHTD_MESH_QUERY_ABSENT;
        return st;
    }
    if (st == SPARK_STATUS_BUSY) {
        *outcome = SPARK_WEIGHTD_MESH_QUERY_UNRESPONSIVE;
        return st;
    }
    if (st == SPARK_STATUS_ABI_MISMATCH) {
        *outcome = SPARK_WEIGHTD_MESH_QUERY_INCOMPATIBLE;
        return st;
    }
    SPARK_RETURN(st);
}

static uint32_t wd_slot_batch_schema_ok(const SparkWeightdIpcSlotExportResult *resp,
    uint64_t arena_gen, uint32_t slot_off, uint32_t received) {
    uint32_t expected = resp->slot_count > slot_off ? resp->slot_count - slot_off : 0u;
    if (expected > SPARK_WEIGHTD_EXPORT_BATCH_MAX) {
        expected = SPARK_WEIGHTD_EXPORT_BATCH_MAX;
    }
    if (resp->arena_generation != arena_gen || resp->slot_offset != slot_off ||
        resp->batch_count != received) {
        return 0u;
    }
    if (resp->status > (uint32_t)SPARK_STATUS_MAXIMUM ||
        resp->slot_count > SPARK_WEIGHTD_MAP_CHUNK_COUNT_MAX) {
        return 0u;
    }
    if (resp->status == (uint32_t)SPARK_STATUS_OK) {
        return resp->batch_count == expected ? 1u : 0u;
    }
    return resp->batch_count == 0u ? 1u : 0u;
}

static uint32_t wd_lease_slots_schema_ok(const SparkWeightdIpcLeaseSlots *req,
    const SparkWeightdIpcLeaseSlotsResult *resp) {
    uint32_t exp = resp->lease_chunk_count > req->batch_offset
        ? resp->lease_chunk_count - req->batch_offset : 0u;
    if (exp > SPARK_WEIGHTD_LEASE_SLOTS_BATCH_MAX) {
        exp = SPARK_WEIGHTD_LEASE_SLOTS_BATCH_MAX;
    }
    if (resp->arena_generation != req->arena_generation ||
        resp->lease_identifier != req->lease_identifier ||
        resp->batch_offset != req->batch_offset) {
        return 0u;
    }
    if (resp->status > (uint32_t)SPARK_STATUS_MAXIMUM ||
        resp->lease_chunk_count > SPARK_WEIGHTD_MAP_CHUNK_COUNT_MAX) {
        return 0u;
    }
    if (resp->status == (uint32_t)SPARK_STATUS_OK) {
        if (resp->batch_count != exp || exp == 0u) {
            return 0u;
        }
    } else if (resp->batch_count != 0u) {
        return 0u;
    }
    for (uint32_t i = 1u; i < resp->batch_count; i++) {
        if (resp->chunk_indices[i] <= resp->chunk_indices[i - 1u]) {
            return 0u;
        }
    }
    return 1u;
}

static SparkStatus wd_cli_export_batch(SparkWeightdClient *client, uint64_t arena_generation,
    uint32_t batch_offset, SparkWeightdExportBatch *batch, uint64_t timeout_ns) {
    SparkWeightdIpcExport wire;
    SparkWeightdIpcExportResult wr;
    WdCliFdFrame ff;
    SparkStatus st;
    if (client == 0 || batch == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(batch, 0, sizeof(*batch));
    memset(&wire, 0, sizeof(wire));
    wire.arena_generation = arena_generation;
    wire.batch_offset = batch_offset;
    ff.base = (WdCliFrame){ SPARK_WEIGHTD_IPC_KIND_EXPORT, &wire, sizeof(wire), &wr, sizeof(wr), timeout_ns };
    ff.fds = batch->fds;
    ff.fds_cap = SPARK_WEIGHTD_EXPORT_BATCH_MAX;
    ff.received = 0u;
    ff.close_on_schema = 1u;
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (wr.batch_offset != batch_offset ||
        wr.batch_count > SPARK_WEIGHTD_EXPORT_BATCH_MAX || wr.batch_count != ff.received) {
        wd_close_fds(batch->fds, ff.received);
        (void)close(client->fd);
        client->fd = -1;
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    batch->status = wd_status_from_wire(wr.status);
    batch->arena_generation = wr.arena_generation;
    batch->chunk_bytes = wr.chunk_bytes;
    batch->chunk_count = wr.chunk_count;
    batch->batch_offset = wr.batch_offset;
    batch->batch_count = wr.batch_count;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_export_lease(SparkWeightdClient *client, uint64_t arena_generation,
    uint64_t lease_id, SparkWeightdExportBatch *batch, uint64_t timeout_ns) {
    SparkWeightdIpcExportLease req;
    SparkWeightdIpcExportLeaseResult resp;
    uint32_t batch_offset = batch != 0 ? batch->batch_offset : 0u;
    WdCliFdFrame ff;
    SparkStatus st;
    if (client == 0 || batch == 0 || lease_id == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(batch, 0, sizeof(*batch));
    memset(&req, 0, sizeof(req));
    req.arena_generation = arena_generation;
    req.lease_identifier = lease_id;
    req.batch_offset = batch_offset;
    ff.base = (WdCliFrame){ SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE, &req, sizeof(req), &resp, sizeof(resp), timeout_ns };
    ff.fds = batch->fds;
    ff.fds_cap = SPARK_WEIGHTD_EXPORT_BATCH_MAX;
    ff.received = 0u;
    ff.close_on_schema = 1u;
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    st = SparkWeightdValidateLeaseExport(&req, &resp, ff.received);
    if (st != SPARK_STATUS_OK) {
        wd_close_fds(batch->fds, ff.received);
        (void)close(client->fd);
        client->fd = -1;
        SPARK_RETURN(st);
    }
    batch->status = wd_status_from_wire(resp.base.status);
    batch->arena_generation = resp.base.arena_generation;
    batch->lease_identifier = resp.lease_identifier;
    batch->chunk_bytes = resp.base.chunk_bytes;
    batch->chunk_count = resp.base.chunk_count;
    batch->lease_chunk_count = resp.lease_chunk_count;
    batch->batch_offset = resp.base.batch_offset;
    batch->batch_count = resp.base.batch_count;
    memcpy(batch->chunk_indices, resp.chunk_indices, sizeof(batch->chunk_indices));
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_slot_export(SparkWeightdClient *client, uint64_t arena_generation,
    uint32_t slot_offset, SparkWeightdSlotBatch *batch, uint64_t timeout_ns) {
    SparkWeightdIpcSlotExport req;
    SparkWeightdIpcSlotExportResult resp;
    WdCliFdFrame ff;
    SparkStatus st;
    if (client == 0 || batch == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(batch, 0, sizeof(*batch));
    memset(&req, 0, sizeof(req));
    req.arena_generation = arena_generation;
    req.slot_offset = slot_offset;
    ff.base = (WdCliFrame){ SPARK_WEIGHTD_IPC_KIND_SLOT_EXPORT, &req, sizeof(req), &resp, sizeof(resp), timeout_ns };
    ff.fds = batch->fds;
    ff.fds_cap = SPARK_WEIGHTD_EXPORT_BATCH_MAX;
    ff.received = 0u;
    ff.close_on_schema = 1u;
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (wd_slot_batch_schema_ok(&resp, arena_generation, slot_offset, ff.received) == 0u) {
        wd_close_fds(batch->fds, ff.received);
        (void)close(client->fd);
        client->fd = -1;
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    batch->status = (SparkStatus)resp.status;
    batch->chunk_bytes = resp.chunk_bytes;
    batch->slot_count = resp.slot_count;
    batch->slot_offset = resp.slot_offset;
    batch->batch_count = resp.batch_count;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_lease_slots(SparkWeightdClient *client, uint64_t arena_generation,
    uint64_t lease_id, SparkWeightdLeaseSlotBatch *batch, uint64_t timeout_ns) {
    SparkWeightdIpcLeaseSlots req;
    SparkWeightdIpcLeaseSlotsResult resp;
    uint32_t batch_offset = batch != 0 ? batch->batch_offset : 0u;
    WdCliFrame f = { 0u, 0, 0u, &resp, sizeof(resp), timeout_ns };
    SparkStatus st;
    if (client == 0 || batch == 0 || lease_id == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(batch, 0, sizeof(*batch));
    if (client->next_request_id == UINT64_MAX) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    memset(&req, 0, sizeof(req));
    req.arena_generation = arena_generation;
    req.lease_identifier = lease_id;
    req.batch_offset = batch_offset;
    st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_LEASE_SLOTS, &req, sizeof(req), &f);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (wd_lease_slots_schema_ok(&req, &resp) == 0u) {
        (void)close(client->fd);
        client->fd = -1;
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    batch->status = (SparkStatus)resp.status;
    batch->lease_chunk_count = resp.lease_chunk_count;
    batch->batch_offset = resp.batch_offset;
    batch->batch_count = resp.batch_count;
    memcpy(batch->chunk_indices, resp.chunk_indices, sizeof(batch->chunk_indices));
    memcpy(batch->slot_indices, resp.slot_indices, sizeof(batch->slot_indices));
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_kv_export(SparkWeightdClient *client, uint64_t pool_gen,
    const SparkWeightdIpcKvPoolExport *range, int32_t *fds, uint64_t timeout_ns) {
    SparkWeightdIpcKvPoolExport wire = *range;
    SparkWeightdIpcKvPoolExportResult resp;
    int32_t rfds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
    WdCliFdFrame ff = {
        { SPARK_WEIGHTD_IPC_KIND_KV_POOL_EXPORT, &wire, sizeof(wire), &resp, sizeof(resp), timeout_ns },
        rfds, SPARK_WEIGHTD_EXPORT_BATCH_MAX, 0u, 0u
    };
    SparkStatus st;
    if (client == 0 || fds == 0 || wire.chunk_count == 0u ||
        wire.chunk_count > SPARK_WEIGHTD_KV_POOL_EXPORT_MAX) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    wire.pool_generation = pool_gen;
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (ff.received != (resp.status == SPARK_STATUS_OK ? wire.chunk_count : 0u) ||
        (resp.status == SPARK_STATUS_OK &&
         (resp.first_chunk != wire.first_chunk || resp.chunk_count != wire.chunk_count))) {
        st = SPARK_STATUS_SCHEMA_ERROR;
    }
    if (st == SPARK_STATUS_OK) {
        st = wd_status_from_wire(resp.status);
    }
    if (st != SPARK_STATUS_OK) {
        wd_close_fds(rfds, ff.received);
        SPARK_RETURN(st);
    }
    memcpy(fds, rfds, wire.chunk_count * sizeof(*fds));
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_attach(SparkWeightdClient *client,
    const SparkWeightdAttachRequest *req, SparkWeightdAttachResult *res, uint64_t timeout_ns) {
    SparkWeightdIpcAttach wire;
    SparkWeightdIpcAttachResult wr;
    WdCliFrame f = { 0u, 0, 0u, &wr, sizeof(wr), timeout_ns };
    SparkStatus st;
    if (client == 0 || req == 0 || res == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(res, 0, sizeof(*res));
    memset(&wire, 0, sizeof(wire));
    st = wd_cli_prep_attach(&req->identity, req->pack_path, &wire.identity, wire.pack_path);
    if (st == SPARK_STATUS_OK) {
        st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_ATTACH, &wire, sizeof(wire), &f);
    }
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    res->status = wd_status_from_wire(wr.status);
    res->arena_generation = wr.arena_generation;
    res->device_handle = wr.device_handle;
    res->arena_bytes = wr.arena_bytes;
    res->resident_bytes = wr.resident_bytes;
    res->refcount = wr.refcount;
    res->arena_count = wr.arena_count;
    res->loaded_from_pack = wr.loaded_from_pack;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_lane_acquire(SparkWeightdClient *client, uint32_t requested_lane,
    const SparkWeightdMeshTopology *topology, uint32_t *lane_out, uint64_t timeout_ns) {
    SparkWeightdIpcLaneAcquire wire;
    SparkWeightdIpcLaneAcquireResult wr;
    WdCliFrame f = { 0u, 0, 0u, &wr, sizeof(wr), timeout_ns };
    SparkStatus st;
    if (client == 0 || lane_out == 0 ||
        (requested_lane != SPARK_WEIGHTD_LANE_NONE &&
         requested_lane >= SPARK_WEIGHTD_MESH_MAX_LANES)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(&wire, 0, sizeof(wire));
    wire.requested_lane = requested_lane;
    if (topology != 0) {
        wire.topology = *topology;
    }
    st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_LANE_ACQUIRE, &wire, sizeof(wire), &f);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (wr.status != (uint32_t)SPARK_STATUS_OK) {
        return wd_status_from_wire(wr.status);
    }
    if (wr.lane >= SPARK_WEIGHTD_MESH_MAX_LANES ||
        (requested_lane != SPARK_WEIGHTD_LANE_NONE && wr.lane != requested_lane)) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    client->lane = wr.lane;
    client->topology = wire.topology;
    *lane_out = wr.lane;
    return SPARK_STATUS_OK;
}

static uint32_t wd_lane_bind_args_ok(const SparkWeightdClient *owner,
    const SparkWeightdClient *peer, uint32_t band, const SparkWeightdMeshTopology *top,
    const uint32_t *lane_out) {
    if (owner == 0 || peer == 0 || top == 0 || lane_out == 0) {
        return 0u;
    }
    if (band >= 2u || top->rank_count == 0u || owner->lane >= SPARK_WEIGHTD_MESH_MAX_LANES) {
        return 0u;
    }
    return memcmp(&owner->topology, top, sizeof(*top)) == 0 &&
        owner->daemon_generation == peer->daemon_generation ? 1u : 0u;
}

#ifdef SPARK_WD_HAS_HOLD
static uint32_t wd_hold_args_ok(const SparkWeightdClient *client,
    const SparkWeightdIdentity *id, const char *pack_path, const SparkWeightdHoldResult *res) {
    if (client == 0 || id == 0 || pack_path == 0 || res == 0) {
        return 0u;
    }
    return client->fd >= 0 ? 1u : 0u;
}

static SparkStatus wd_cli_hold(SparkWeightdClient *client, const SparkWeightdIdentity *identity,
    const char *pack_path, SparkWeightdHoldResult *result, uint64_t timeout_ns) {
    SparkWeightdIpcHold wire;
    SparkWeightdIpcHoldResult wr;
    int32_t fds[2];
    WdCliFdFrame ff = {
        { SPARK_WEIGHTD_IPC_KIND_HOLD, &wire, sizeof(wire), &wr, sizeof(wr), timeout_ns },
        fds, 2u, 0u, 0u
    };
    SparkStatus st;
    if (wd_hold_args_ok(client, identity, pack_path, result) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(result, 0, sizeof(*result));
    result->fd = -1;
    memset(&wire, 0, sizeof(wire));
    st = wd_cli_prep_attach(identity, pack_path, &wire.identity, wire.pack_path);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        fprintf(stderr,
            "weightd hold: no reply to kind %u (HOLD), status=%s; a weightd without held packs "
            "closes the connection on that kind, and a device without unified memory binds packs "
            "only through it\n",
            SPARK_WEIGHTD_IPC_KIND_HOLD, SparkStatusToString(st));
        SPARK_RETURN(st);
    }
    st = wd_status_from_wire(wr.status);
    if (st == SPARK_STATUS_OK && (wr.fd_staged != 1u || ff.received != 1u)) {
        st = SPARK_STATUS_IO_ERROR;
    }
    if (st != SPARK_STATUS_OK) {
        wd_close_fds(fds, ff.received);
        result->status = st;
        SPARK_RETURN(st);
    }
    result->status = SPARK_STATUS_OK;
    result->held_bytes = wr.held_bytes;
    result->allocation_bytes = wr.allocation_bytes;
    result->generation = wr.generation;
    result->load_ns = wr.load_ns;
    result->first_hold = wr.first_hold;
    result->held_count = wr.held_count;
    result->fd = fds[0];
    return SPARK_STATUS_OK;
}
#endif

#endif
