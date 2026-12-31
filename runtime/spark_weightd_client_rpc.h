#ifndef SPARKPIPE_WEIGHTD_CLIENT_RPC_H
#define SPARKPIPE_WEIGHTD_CLIENT_RPC_H

static SparkStatus wd_cli_mesh_activity(SparkWeightdClient *client, uint64_t generation,
    uint32_t active, uint64_t timeout_ns) {
    SparkWeightdIpcMeshActivity wire;
    SparkWeightdIpcMeshActivityResult wr;
    WdCliFrame f = { 0u, 0, 0u, &wr, sizeof(wr), timeout_ns };
    SparkStatus st;
    if (client == 0 || generation == 0u || active > 1u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (client->lane >= SPARK_WEIGHTD_MESH_MAX_LANES || client->topology.rank_count == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(&wire, 0, sizeof(wire));
    wire.generation = generation;
    wire.active = active;
    wire.lane = client->lane;
    st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY, &wire, sizeof(wire), &f);
    return st == SPARK_STATUS_OK ? wd_status_from_wire(wr.status) : st;
}

typedef struct WdCliStatusOnlySpec {
    uint32_t kind;
    void *req;
    uint32_t req_bytes;
    void *resp;
    uint32_t resp_bytes;
    const uint32_t *wire_status;
    uint64_t timeout_ns;
} WdCliStatusOnlySpec;

static SparkStatus wd_cli_call_status_only(SparkWeightdClient *client,
    const WdCliStatusOnlySpec *spec) {
    WdCliFrame f = { 0u, 0, 0u, spec->resp, spec->resp_bytes, spec->timeout_ns };
    SparkStatus st;
    if (client == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    st = wd_cli_call(client, spec->kind, spec->req, spec->req_bytes, &f);
    return st == SPARK_STATUS_OK ? wd_status_from_wire(*spec->wire_status) : st;
}

static SparkStatus wd_cli_mesh_req(SparkWeightdClient *client, uint32_t kind,
    const void *in_wire, uint32_t req_bytes, uint64_t timeout_ns) {
    _Static_assert(sizeof(SparkWeightdIpcMeshWriteResult) == sizeof(SparkWeightdIpcMeshBroadcastResult), "mesh res");
    _Static_assert(offsetof(SparkWeightdIpcMeshWriteResult, status) ==
        offsetof(SparkWeightdIpcMeshBroadcastResult, status), "mesh status");
    uint64_t wire_buf[16];
    SparkWeightdIpcMeshWriteResult wr;
    if (in_wire == 0 || req_bytes > sizeof(wire_buf)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memcpy(wire_buf, in_wire, req_bytes);
    const WdCliStatusOnlySpec s = { kind, wire_buf, req_bytes, &wr, sizeof(wr), &wr.status, timeout_ns };
    return wd_cli_call_status_only(client, &s);
}

static SparkStatus wd_cli_mesh_write(SparkWeightdClient *client,
    const SparkWeightdIpcMeshWrite *in_wire, uint64_t timeout_ns) {
    return wd_cli_mesh_req(client, SPARK_WEIGHTD_IPC_KIND_MESH_WRITE, in_wire, sizeof(*in_wire), timeout_ns);
}

static SparkStatus wd_cli_mesh_broadcast(SparkWeightdClient *client,
    const SparkWeightdIpcMeshBroadcast *in_wire, uint64_t timeout_ns) {
    return wd_cli_mesh_req(client, SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST, in_wire, sizeof(*in_wire), timeout_ns);
}

static SparkStatus wd_cli_lane_bind(SparkWeightdClient *owner, SparkWeightdClient *peer,
    uint32_t band, const SparkWeightdMeshTopology *topology, uint32_t *lane_out) {
    uint32_t prior;
    if (wd_lane_bind_args_ok(owner, peer, band, topology, lane_out) == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (SparkWeightdClientAlive(owner) == 0u || SparkWeightdClientAlive(peer) == 0u) {
        return SPARK_STATUS_IO_ERROR;
    }
    prior = atomic_fetch_or_explicit(&owner->lane_bands, 1u << band, memory_order_acq_rel);
    if ((prior & (1u << band)) != 0u) {
        return SPARK_STATUS_DUPLICATE;
    }
    peer->lane = owner->lane;
    peer->topology = owner->topology;
    *lane_out = owner->lane;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_evict(SparkWeightdClient *client, uint32_t target_lane,
    uint32_t *released_out, uint64_t timeout_ns) {
    SparkWeightdIpcEvict wire;
    SparkWeightdIpcEvictResult wr;
    WdCliFrame f = { 0u, 0, 0u, &wr, sizeof(wr), timeout_ns };
    SparkStatus st;
    if (client == 0 || released_out == 0 || target_lane >= SPARK_WEIGHTD_MESH_MAX_LANES) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(&wire, 0, sizeof(wire));
    wire.target_lane = target_lane;
    st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_EVICT, &wire, sizeof(wire), &f);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    *released_out = wr.released_leases;
    return wd_status_from_wire(wr.status);
}

static SparkStatus wd_cli_kv_drop(SparkWeightdClient *client, const char *label,
    SparkWeightdKvPoolDropResult *res, uint64_t timeout_ns) {
    SparkWeightdIpcKvPoolDrop wire;
    SparkWeightdIpcKvPoolDropResult wr;
    WdCliFrame f = { 0u, 0, 0u, &wr, sizeof(wr), timeout_ns };
    SparkStatus st;
    if (client == 0 || res == 0 || wd_kv_label_valid(label, sizeof(wire.label)) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(res, 0, sizeof(*res));
    memset(&wire, 0, sizeof(wire));
    memcpy(wire.label, label, strlen(label));
    st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_KV_POOL_DROP, &wire, sizeof(wire), &f);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (wr.status != (uint32_t)SPARK_STATUS_OK) {
        return wd_status_from_wire(wr.status);
    }
    res->released_bytes = wr.released_bytes;
    res->released_count = wr.released_count;
    res->busy_count = wr.busy_count;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_residency(SparkWeightdClient *client, uint64_t arena_gen,
    SparkWeightdResidency *res, uint64_t timeout_ns) {
    SparkWeightdIpcResidency wire;
    SparkWeightdIpcResidencyResult wr;
    WdCliFrame f = { 0u, 0, 0u, &wr, sizeof(wr), timeout_ns };
    SparkStatus st;
    if (client == 0 || res == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(res, 0, sizeof(*res));
    memset(&wire, 0, sizeof(wire));
    wire.arena_generation = arena_gen;
    st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_RESIDENCY, &wire, sizeof(wire), &f);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (wr.status != (uint32_t)SPARK_STATUS_OK) {
        return wd_status_from_wire(wr.status);
    }
    if (wr.present_count > wr.group_count || wr.fixed_pool > 1u) {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    res->present_bytes = wr.present_bytes;
    res->epoch = wr.epoch;
    res->group_count = wr.group_count;
    res->present_count = wr.present_count;
    res->fixed_pool = wr.fixed_pool;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_ensure(SparkWeightdClient *client, const SparkWeightdIpcEnsure *in_wire,
    SparkWeightdEnsureResult *res, uint64_t timeout_ns) {
    SparkWeightdIpcEnsure wire = *in_wire;
    SparkWeightdIpcEnsureResult wr;
    WdCliFrame f = { 0u, 0, 0u, &wr, SPARK_WEIGHTD_IPC_ENSURE_RESULT_BYTES, timeout_ns };
    SparkStatus st;
    if (client == 0 || res == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(res, 0, sizeof(*res));
    st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_ENSURE, &wire, SPARK_WEIGHTD_IPC_ENSURE_BYTES, &f);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    res->status = wd_status_from_wire(wr.status);
    res->arena_generation = wr.arena_generation;
    res->device_offset = wr.device_offset;
    res->expert_bytes = wr.expert_bytes;
    res->resident_bytes = wr.resident_bytes;
    res->load_ns = wr.load_ns;
    res->loaded = wr.loaded;
    return res->status;
}

static void wd_cli_kv_set_counts(SparkWeightdKvPoolState *state,
    uint32_t chunks, uint32_t wanted, uint64_t committed) {
    state->chunk_count = chunks;
    state->wanted_chunks = wanted;
    state->kv_committed_bytes = committed;
}

static SparkStatus wd_cli_kv_check_ctrl(SparkWeightdClient *client,
    const SparkWeightdKvPoolState *state, WdCliFrame *f, uint32_t status_off) {
    if (client == 0 || state == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return wd_cli_kv_control(client, f, status_off);
}

static SparkStatus wd_cli_kv_resize(SparkWeightdClient *client, uint64_t pool_gen,
    uint32_t target_chunks, SparkWeightdKvPoolState *state, uint64_t timeout_ns) {
    SparkWeightdIpcKvPoolResize wire = { .pool_generation = pool_gen, .target_chunks = target_chunks };
    SparkWeightdIpcKvPoolResizeResult r;
    WdCliFrame f = { SPARK_WEIGHTD_IPC_KIND_KV_POOL_RESIZE, &wire, sizeof(wire), &r, sizeof(r), timeout_ns };
    SparkStatus st = wd_cli_kv_check_ctrl(
        client, state, &f, (uint32_t)offsetof(SparkWeightdIpcKvPoolResizeResult, status));
    if (st == SPARK_STATUS_OK) {
        wd_cli_kv_set_counts(state, r.chunk_count, r.wanted_chunks, r.kv_committed_bytes);
    }
    return st;
}

static SparkStatus wd_cli_kv_status(SparkWeightdClient *client, uint64_t pool_gen,
    SparkWeightdKvPoolState *state, uint64_t timeout_ns) {
    SparkWeightdIpcKvPoolStatus wire = { .pool_generation = pool_gen };
    SparkWeightdIpcKvPoolStatusResult r;
    WdCliFrame f = { SPARK_WEIGHTD_IPC_KIND_KV_POOL_STATUS, &wire, sizeof(wire), &r, sizeof(r), timeout_ns };
    SparkStatus st = wd_cli_kv_check_ctrl(
        client, state, &f, (uint32_t)offsetof(SparkWeightdIpcKvPoolStatusResult, status));
    if (st == SPARK_STATUS_OK) {
        wd_cli_kv_set_counts(state, r.chunk_count, r.wanted_chunks, r.kv_committed_bytes);
        state->chunk_capacity = r.chunk_capacity;
        state->reclaim_wanted_bytes = r.reclaim_wanted_bytes;
        state->kv_reserve_bytes = r.kv_reserve_bytes;
    }
    return st;
}

static SparkStatus wd_cli_epoch_export(SparkWeightdClient *client, uint64_t arena_gen,
    int32_t *fd_out, uint64_t timeout_ns) {
    SparkWeightdIpcEpochExport req;
    SparkWeightdIpcEpochExportResult resp;
    int32_t fds[1] = { -1 };
    WdCliFdFrame ff = {
        { SPARK_WEIGHTD_IPC_KIND_EPOCH_EXPORT, &req, sizeof(req), &resp, sizeof(resp), timeout_ns },
        fds, 1u, 0u, 0u
    };
    SparkStatus st;
    if (client == 0 || fd_out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    *fd_out = -1;
    memset(&req, 0, sizeof(req));
    req.arena_generation = arena_gen;
    st = wd_cli_fd_call(client, &ff);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    if (resp.status != (uint32_t)SPARK_STATUS_OK || ff.received != 1u) {
        wd_close_fds(fds, ff.received);
        return SPARK_STATUS_IO_ERROR;
    }
    *fd_out = fds[0];
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_detach(SparkWeightdClient *client, uint64_t arena_gen,
    SparkWeightdDetachResult *res, uint64_t timeout_ns) {
    SparkWeightdIpcDetach wire;
    SparkWeightdIpcDetachResult wr;
    WdCliFrame f = { 0u, 0, 0u, &wr, SPARK_WEIGHTD_IPC_DETACH_RESULT_BYTES, timeout_ns };
    SparkStatus st;
    if (client == 0 || res == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(res, 0, sizeof(*res));
    memset(&wire, 0, sizeof(wire));
    wire.arena_generation = arena_gen;
    st = wd_cli_call(client, SPARK_WEIGHTD_IPC_KIND_DETACH, &wire, SPARK_WEIGHTD_IPC_DETACH_BYTES, &f);
    if (st != SPARK_STATUS_OK) {
        SPARK_RETURN(st);
    }
    res->status = wd_status_from_wire(wr.status);
    res->resident_bytes = wr.resident_bytes;
    res->refcount = wr.refcount;
    res->arena_count = wr.arena_count;
    return SPARK_STATUS_OK;
}

static SparkStatus wd_cli_acquire(SparkWeightdClient *client, uint64_t arena_gen,
    const SparkWeightdExpertKey *keys, uint32_t count, SparkWeightdWorkingSetResult *res) {
    SparkWeightdIpcAcquire wire;
    uint64_t timeout_ns = res != 0 ? res->resident_bytes : 0u;
    WdCliFrame f = { SPARK_WEIGHTD_IPC_KIND_ACQUIRE, &wire, sizeof(wire), 0, 0u, timeout_ns };
    if (client == 0 || res == 0 || keys == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u || count > SPARK_WEIGHTD_LEASE_GROUPS_MAX) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (client->next_request_id == UINT64_MAX) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    memset(&wire, 0, sizeof(wire));
    SparkWeightdBuildHeader((uint8_t *)&wire, SPARK_WEIGHTD_IPC_KIND_ACQUIRE,
        ++client->next_request_id);
    wire.arena_generation = arena_gen;
    wire.count = count;
    memcpy(wire.keys, keys, count * sizeof(*keys));
    return wd_cli_wset_exchange(client, &f, arena_gen, res);
}

static SparkStatus wd_cli_release(SparkWeightdClient *client, uint64_t arena_gen,
    uint64_t lease_id, SparkWeightdWorkingSetResult *res, uint64_t timeout_ns) {
    SparkWeightdIpcRelease wire;
    WdCliFrame f = { SPARK_WEIGHTD_IPC_KIND_RELEASE, &wire, sizeof(wire), 0, 0u, timeout_ns };
    if (client == 0 || res == 0 || lease_id == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (client->next_request_id == UINT64_MAX) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    memset(&wire, 0, sizeof(wire));
    SparkWeightdBuildHeader((uint8_t *)&wire, SPARK_WEIGHTD_IPC_KIND_RELEASE,
        ++client->next_request_id);
    wire.arena_generation = arena_gen;
    wire.lease_identifier = lease_id;
    return wd_cli_wset_exchange(client, &f, arena_gen, res);
}

#endif
