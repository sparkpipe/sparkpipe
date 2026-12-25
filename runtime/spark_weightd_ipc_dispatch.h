#ifndef SPARKPIPE_WEIGHTD_IPC_DISPATCH_H
#define SPARKPIPE_WEIGHTD_IPC_DISPATCH_H

static SparkStatus wd_mesh_act_owner_ok(const SparkWeightdServer *srv,
    const SparkWeightdConnection *conn, const SparkWeightdIpcMeshActivity *act) {
    uint16_t self_owner = (uint16_t)(conn - srv->connections) + 1u;
    uint16_t lane_owner = act->lane < SPARK_WEIGHTD_MESH_MAX_LANES ? srv->lane_owner[act->lane] : 0u;
    if (act->generation == 0u || act->active > 1u || lane_owner == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (lane_owner != self_owner &&
        (conn->peer_pid == 0u || srv->connections[lane_owner - 1u].peer_pid != conn->peer_pid)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus wd_mesh_act_check(const SparkWeightdServer *srv,
    const SparkWeightdConnection *conn, const SparkWeightdIpcMeshActivity *act) {
    SparkStatus st = wd_mesh_act_owner_ok(srv, conn, act);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (act->active == 0u) {
        if (conn->mesh_active == 0u || act->generation != conn->mesh_generation ||
            act->lane != conn->mesh_lane) {
            return SPARK_STATUS_INVALID_ARGUMENT;
        }
        return SPARK_STATUS_OK;
    }
    if ((srv->orphan_lanes & (1u << act->lane)) != 0u) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (conn->mesh_active != 0u) {
        return act->generation == conn->mesh_generation ? SPARK_STATUS_DUPLICATE : SPARK_STATUS_BUSY;
    }
    return act->generation > conn->mesh_generation ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

static uint32_t wd_on_mesh_activity(WdDispatchCtx *d) {
    const SparkWeightdIpcMeshActivity *act = (const SparkWeightdIpcMeshActivity *)d->req;
    SparkWeightdIpcMeshActivityResult *res = (SparkWeightdIpcMeshActivityResult *)d->resp;
    SparkStatus st;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    wd_lane_lock(d->server);
    st = wd_mesh_act_check(d->server, d->conn, act);
    if (st == SPARK_STATUS_OK) {
        st = SparkWeightdMeshSetActivity(act->lane, act->active);
        if (st == SPARK_STATUS_OK) {
            uint64_t until = act->active != 0u
                ? UINT64_MAX : wd_now_ns() + SPARK_WEIGHTD_SERVING_LINGER_NS;
            d->conn->mesh_generation = act->generation;
            d->conn->mesh_active = act->active;
            d->conn->mesh_lane = act->lane;
            atomic_store_explicit(&d->conn->serving_until_ns, until, memory_order_release);
        }
    }
    wd_lane_unlock(d->server);
    res->status = (uint32_t)st;
    return sizeof(*res);
}

static uint32_t wd_on_mesh_status(WdDispatchCtx *d) {
    const SparkWeightdIpcMeshStatus *query = (const SparkWeightdIpcMeshStatus *)d->req;
    SparkWeightdIpcMeshStatusResult *res = (SparkWeightdIpcMeshStatusResult *)d->resp;
    uint32_t owned = atomic_load_explicit(&d->server->published_lane_owned, memory_order_acquire);
    uint32_t orphan = atomic_load_explicit(&d->server->published_lane_orphan, memory_order_acquire);
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    res->layout = SPARK_WEIGHTD_MESH_STATUS_LAYOUT;
    res->layout_compat = SPARK_WEIGHTD_MESH_STATUS_LAYOUT_COMPAT;
    res->pid = (uint32_t)getpid();
    res->daemon_generation = d->server->daemon_generation;
    res->pair_rank = UINT32_MAX;
    if (query->reserved != 0u || query->layout == 0u) {
        res->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return sizeof(*res);
    }
    res->status = (uint32_t)SparkWeightdMeshStatusFill(res);
    for (uint32_t lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++) {
        res->lanes[lane].flags |= ((owned >> lane) & 1u) * SPARK_WEIGHTD_MESH_LANE_OWNED |
            ((orphan >> lane) & 1u) * SPARK_WEIGHTD_MESH_LANE_QUARANTINED;
    }
    return sizeof(*res);
}

static uint32_t wd_mesh_range_inside(uint64_t offset, uint64_t length,
    uint64_t first, uint64_t end) {
    if (offset < first || length > end - first) {
        return 0u;
    }
    return offset - first <= end - first - length ? 1u : 0u;
}

static uint32_t wd_mesh_range_in_band(uint64_t offset, uint64_t length, uint32_t band) {
    uint64_t slots = (uint64_t)SPARK_WEIGHTD_MESH_SLOT_BYTES * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND;
    uint64_t cells = SPARK_WEIGHTD_MESH_DOORBELL_OFFSET +
        (uint64_t)(SPARK_WEIGHTD_MESH_DOORBELL_CELL_BASE + 2u * band) *
            SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
    if (wd_mesh_range_inside(offset, length, (uint64_t)band * slots,
            (uint64_t)(band + 1u) * slots) != 0u) {
        return 1u;
    }
    if (wd_mesh_range_inside(offset, length, SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band, 0u),
            SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band, SPARK_WEIGHTD_MESH_RANKS_PER_BAND)) != 0u) {
        return 1u;
    }
    if (wd_mesh_range_inside(offset, length, cells,
            cells + 2u * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES) != 0u) {
        return 1u;
    }
    if (wd_mesh_range_inside(offset, length, SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, 0u),
            SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, SPARK_WEIGHTD_MESH_RANKS_PER_BAND)) != 0u) {
        return 1u;
    }
    return wd_mesh_range_inside(offset, length, SPARK_WEIGHTD_MESH_WAIT_ENTRY(band, 0u),
        SPARK_WEIGHTD_MESH_WAIT_ENTRY(band, SPARK_WEIGHTD_MESH_RANKS_PER_BAND));
}

static SparkStatus SparkWeightdMeshRangeAllowed(const SparkWeightdConnection *conn,
    const char *what, uint64_t offset, uint64_t length) {
    uint32_t lane = SPARK_WEIGHTD_MESH_MAX_LANES;
    if (conn->mesh_active != 0u) {
        lane = conn->mesh_lane;
    } else if (conn->lane_mask != 0u && (conn->lane_mask & (conn->lane_mask - 1u)) == 0u) {
        lane = (uint32_t)__builtin_ctz(conn->lane_mask);
    }
    if (length == 0u || wd_mesh_range_inside(offset, length, 0u, SPARK_WEIGHTD_MESH_REGION_BYTES) == 0u) {
        fprintf(stderr,
            "weightd mesh request refused: %s offset=%" PRIu64 " length=%" PRIu64 " "
            "lies outside the %" PRIu64 "-byte registered region\n",
            what, offset, length, (uint64_t)SPARK_WEIGHTD_MESH_REGION_BYTES);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (lane >= SPARK_WEIGHTD_MESH_MAX_LANES) {
        fprintf(stderr,
            "weightd mesh request refused: %s from a connection that is neither mesh-active "
            "on a lane nor the owner of exactly one lane\n",
            what);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (wd_mesh_range_in_band(offset, length, 2u * lane) == 0u &&
        wd_mesh_range_in_band(offset, length, 2u * lane + 1u) == 0u) {
        fprintf(stderr,
            "weightd mesh request refused: %s offset=%" PRIu64 " length=%" PRIu64 " "
            "lies outside lane %u's bands\n",
            what, offset, length, lane);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static uint32_t wd_on_mesh_write(WdDispatchCtx *d) {
    SparkWeightdIpcMeshWriteResult *res = (SparkWeightdIpcMeshWriteResult *)d->resp;
    const SparkWeightdIpcMeshWrite *wr = (const SparkWeightdIpcMeshWrite *)d->req;
    SparkStatus st;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    st = SparkWeightdMeshRangeAllowed(d->conn, "write source", wr->source_offset, wr->length);
    if (st == SPARK_STATUS_OK) {
        st = SparkWeightdMeshRangeAllowed(d->conn, "write destination", wr->remote_offset, wr->length);
    }
    if (st != SPARK_STATUS_OK) {
        res->status = (uint32_t)st;
        return sizeof(*res);
    }
    res->status = (uint32_t)SparkWeightdMeshPostWrite(wr->peer_rank,
        SparkWeightdMeshBufferAddress() + wr->source_offset,
        SparkWeightdMeshBufferLkey(), wr->length, wr->remote_offset);
    return sizeof(*res);
}

static uint32_t wd_on_mesh_broadcast(WdDispatchCtx *d) {
    SparkWeightdIpcMeshBroadcastResult *res = (SparkWeightdIpcMeshBroadcastResult *)d->resp;
    const SparkWeightdIpcMeshBroadcast *bc = (const SparkWeightdIpcMeshBroadcast *)d->req;
    SparkStatus st;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    st = SparkWeightdMeshRangeAllowed(d->conn, "broadcast source", bc->source_offset, bc->length);
    if (st == SPARK_STATUS_OK) {
        st = SparkWeightdMeshRangeAllowed(d->conn, "broadcast destination",
            bc->remote_offset, bc->length);
    }
    if (st == SPARK_STATUS_OK && bc->seq_remote_offset != 0u) {
        st = SparkWeightdMeshRangeAllowed(d->conn, "broadcast sequence",
            bc->seq_remote_offset, sizeof(uint64_t));
    }
    if (st != SPARK_STATUS_OK) {
        res->status = (uint32_t)st;
        return sizeof(*res);
    }
    res->posted_count = SparkWeightdMeshBroadcast(bc->peer_mask, bc->source_offset, bc->length,
        bc->remote_offset, bc->seq_value, bc->seq_remote_offset);
    res->status = res->posted_count != 0u ? (uint32_t)SPARK_STATUS_OK : (uint32_t)SPARK_STATUS_BUSY;
    return sizeof(*res);
}

static uint32_t wd_on_detach(WdDispatchCtx *d) {
    SparkWeightdIpcDetachResult *res = (SparkWeightdIpcDetachResult *)d->resp;
    const SparkWeightdIpcDetach *det = (const SparkWeightdIpcDetach *)d->req;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    res->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
    for (uint32_t i = 0u; i < d->conn->attach_count; i++) {
        uint32_t slot;
        if (d->conn->attaches[i].arena_generation != det->arena_generation) {
            continue;
        }
        slot = d->conn->attaches[i].arena_slot;
        if (slot < d->server->arena_count &&
            wd_arena_has_owner_leases(&d->server->arenas[slot], d->conn->owner) != 0u) {
            res->status = (uint32_t)SPARK_STATUS_BUSY;
            res->refcount = d->server->arenas[slot].refcount;
            break;
        }
        wd_detach_release(d->server, d->conn, i);
        res->status = (uint32_t)SPARK_STATUS_OK;
        if (slot < d->server->arena_count &&
            d->server->arenas[slot].generation == det->arena_generation) {
            res->refcount = d->server->arenas[slot].refcount;
        }
        break;
    }
    res->resident_bytes = d->server->resident_bytes;
    res->arena_count = d->server->arena_count;
    return SPARK_WEIGHTD_IPC_DETACH_RESULT_BYTES;
}

static uint32_t wd_on_mesh_map_kind(WdDispatchCtx *d, uint32_t staging) {
    int32_t fd = -1;
    uint32_t size = staging != 0u
        ? (uint32_t)sizeof(SparkWeightdIpcMeshStagingMapResult)
        : (uint32_t)sizeof(SparkWeightdIpcMeshMapResult);
    uint32_t status = (uint32_t)SPARK_STATUS_OK;
    memset(d->resp, 0, size);
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    if (d->conn->lane_mask == 0u) {
        status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
    } else if (SparkWeightdMeshReady() == 0u) {
        status = (uint32_t)SPARK_STATUS_BUSY;
    } else {
        fd = staging != 0u ? SparkWeightdMeshStagingFd() : SparkWeightdMeshBufferFd();
        if (fd < 0) {
            status = (uint32_t)(staging != 0u ? SPARK_STATUS_UNSUPPORTED : SPARK_STATUS_IO_ERROR);
        } else {
            d->conn->response_fds[d->conn->response_fd_count++] = fd;
            if (staging != 0u) {
                SparkWeightdIpcMeshStagingMapResult *r = (SparkWeightdIpcMeshStagingMapResult *)d->resp;
                r->capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES;
                r->bytes = SPARK_WEIGHTD_MESH_STAGING_BYTES;
                r->slot_bytes = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES;
                r->band_bytes = SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES;
            } else {
                ((SparkWeightdIpcMeshMapResult *)d->resp)->bytes = SPARK_WEIGHTD_MESH_REGION_BYTES;
            }
        }
    }
    if (staging != 0u) {
        ((SparkWeightdIpcMeshStagingMapResult *)d->resp)->status = status;
    } else {
        ((SparkWeightdIpcMeshMapResult *)d->resp)->status = status;
    }
    return size;
}

static void wd_claim_lane_locked(SparkWeightdServer *srv, SparkWeightdConnection *conn,
    const SparkWeightdIpcLaneAcquire *acq, SparkWeightdIpcLaneAcquireResult *res) {
    for (uint32_t lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++) {
        if (srv->lane_owner[lane] != 0u) {
            continue;
        }
        if (acq->requested_lane != SPARK_WEIGHTD_LANE_NONE && acq->requested_lane != lane) {
            continue;
        }
        if ((srv->orphan_lanes & (1u << lane)) != 0u && acq->topology.rank_count == 0u) {
            res->status = (uint32_t)SPARK_STATUS_BUSY;
            continue;
        }
        if (acq->topology.rank_count != 0u) {
            res->status = (uint32_t)SparkWeightdMeshLaneConfigure(lane, &acq->topology);
            if (res->status != (uint32_t)SPARK_STATUS_OK) {
                break;
            }
        }
        srv->orphan_lanes &= (uint16_t)~(1u << lane);
        srv->lane_owner[lane] = (uint16_t)(conn - srv->connections) + 1u;
        conn->lane_mask |= (uint16_t)(1u << lane);
        res->status = (uint32_t)SPARK_STATUS_OK;
        res->lane = lane;
        break;
    }
}

static uint32_t wd_lane_acq_valid(const SparkWeightdIpcLaneAcquire *acq) {
    const SparkWeightdMeshTopology empty_top = {0};
    if (acq->reserved != 0u) {
        return 0u;
    }
    if (acq->topology.rank_count == 0u &&
        memcmp(&acq->topology, &empty_top, sizeof(empty_top)) != 0) {
        return 0u;
    }
    return acq->requested_lane == SPARK_WEIGHTD_LANE_NONE ||
        acq->requested_lane < SPARK_WEIGHTD_MESH_MAX_LANES ? 1u : 0u;
}

static uint32_t wd_on_lane_acquire(WdDispatchCtx *d) {
    SparkWeightdIpcLaneAcquireResult *res = (SparkWeightdIpcLaneAcquireResult *)d->resp;
    const SparkWeightdIpcLaneAcquire *acq = (const SparkWeightdIpcLaneAcquire *)d->req;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    res->lane = SPARK_WEIGHTD_LANE_NONE;
    if (wd_lane_acq_valid(acq) == 0u) {
        res->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return sizeof(*res);
    }
    if (d->conn->lane_mask != 0u) {
        res->status = (uint32_t)SPARK_STATUS_DUPLICATE;
        return sizeof(*res);
    }
    res->status = (uint32_t)SPARK_STATUS_NO_LANE;
    wd_lane_lock(d->server);
    wd_claim_lane_locked(d->server, d->conn, acq, res);
    wd_lane_unlock(d->server);
    return sizeof(*res);
}

static uint32_t wd_on_evict(WdDispatchCtx *d) {
    SparkWeightdIpcEvictResult *res = (SparkWeightdIpcEvictResult *)d->resp;
    const SparkWeightdIpcEvict *req = (const SparkWeightdIpcEvict *)d->req;
    uint32_t req_lane = wd_conn_lane(d->conn);
    uint32_t released = 0u;
    uint16_t target_owner;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    if (req->target_lane >= SPARK_WEIGHTD_MESH_MAX_LANES || req_lane == SPARK_WEIGHTD_LANE_NONE) {
        res->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return sizeof(*res);
    }
    if (req_lane >= req->target_lane) {
        res->status = (uint32_t)SPARK_STATUS_EVICT_DENIED;
        fprintf(stderr, "weightd evict_denied requester_lane=%u target_lane=%u\n",
            req_lane, req->target_lane);
        return sizeof(*res);
    }
    for (uint32_t s = 0u; s < d->server->arena_count; s++) {
        SparkWeightdLeaseTable *leases = d->server->arenas[s].leases;
        uint32_t lane_rel = 0u;
        if (leases != 0 &&
            SparkWeightdLeaseReleaseForLane(leases, req->target_lane, &lane_rel) == SPARK_STATUS_OK) {
            released += lane_rel;
        }
    }
    wd_lane_lock(d->server);
    target_owner = d->server->lane_owner[req->target_lane];
    wd_lane_unlock(d->server);
    if (released == 0u && target_owner == 0u) {
        res->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return sizeof(*res);
    }
    fprintf(stderr, "weightd evict requester_lane=%u target_lane=%u released=%u\n",
        req_lane, req->target_lane, released);
    res->status = (uint32_t)SPARK_STATUS_OK;
    res->released_leases = released;
    return sizeof(*res);
}

static uint32_t wd_on_residency(WdDispatchCtx *d) {
    SparkWeightdIpcResidencyResult *res = (SparkWeightdIpcResidencyResult *)d->resp;
    const SparkWeightdIpcResidency *req = (const SparkWeightdIpcResidency *)d->req;
    SparkWeightdArena *arena = wd_attached_arena(d->server, d->conn, req->arena_generation);
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    if (arena == 0 || arena->lazy == 0u || arena->experts == 0) {
        res->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return sizeof(*res);
    }
    for (uint32_t i = 0u; i < arena->manifest.group_count; i++) {
        if (arena->experts[i].present != 0u) {
            res->present_count++;
        }
    }
    res->group_count = arena->manifest.group_count;
    res->present_bytes = arena->expert_present_bytes;
    res->epoch = arena->epoch;
    res->fixed_pool = arena->pool_export_handle != 0 ? 1u : 0u;
    res->status = (uint32_t)arena->failure_status;
    return sizeof(*res);
}

static uint32_t wd_on_epoch_export(WdDispatchCtx *d) {
    SparkWeightdIpcEpochExportResult *res = (SparkWeightdIpcEpochExportResult *)d->resp;
    const SparkWeightdIpcEpochExport *req = (const SparkWeightdIpcEpochExport *)d->req;
    SparkWeightdArena *arena = wd_attached_arena(d->server, d->conn, req->arena_generation);
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    if (arena == 0 || arena->epoch_handle == 0 ||
        wd_export_one(d->conn, arena->epoch_handle) != SPARK_STATUS_OK) {
        if (arena != 0 && arena->epoch_handle != 0) {
            wd_close_staged_fds(d->conn);
        }
        res->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return SPARK_WEIGHTD_IPC_EPOCH_EXPORT_RESULT_BYTES;
    }
    res->status = (uint32_t)SPARK_STATUS_OK;
    return SPARK_WEIGHTD_IPC_EPOCH_EXPORT_RESULT_BYTES;
}

static uint32_t wd_reclaim_matching(WdDispatchCtx *d, const char *pack_sha256) {
    SparkWeightdIpcReclaimResult *res = (SparkWeightdIpcReclaimResult *)d->resp;
    uint64_t resident_before = d->server->resident_bytes;
    uint32_t arenas_before = d->server->arena_count;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    for (uint32_t i = d->server->arena_count; i > 0u; i--) {
        SparkWeightdArena *arena = &d->server->arenas[i - 1u];
        if (pack_sha256 != 0 && strcmp(arena->identity.pack_sha256, pack_sha256) != 0) {
            continue;
        }
        if (arena->refcount == 0u && wd_arena_has_leases(arena) == 0u) {
            wd_free_arena_slot(d->server, i - 1u);
        } else {
            res->busy_arena_count++;
        }
    }
    res->status = (uint32_t)SPARK_STATUS_OK;
    res->reclaimed_bytes = resident_before - d->server->resident_bytes;
    res->resident_bytes = d->server->resident_bytes;
    res->reclaimed_arena_count = arenas_before - d->server->arena_count;
    res->arena_count = d->server->arena_count;
    fprintf(stderr,
        "weightd reclaim scope=%s freed_arenas=%u freed_bytes=%" PRIu64 " busy=%u "
        "resident=%" PRIu64 " arenas=%u\n",
        pack_sha256 != 0 ? pack_sha256 : "all-cold", res->reclaimed_arena_count,
        res->reclaimed_bytes, res->busy_arena_count, res->resident_bytes, res->arena_count);
    return SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES;
}

#ifdef SPARK_WD_HAS_HOLD
static SparkWeightdHeldPack *wd_held_find(SparkWeightdServer *server,
    const SparkWeightdIdentity *identity) {
    for (uint32_t i = 0u; i < server->held_pack_count; i++) {
        if (SparkWeightdIdentityEqual(&server->held_packs[i].identity, identity)) {
            return &server->held_packs[i];
        }
    }
    return 0;
}

static SparkStatus wd_held_stream_host(SparkWeightdServer *server, const char *pack_path,
    int32_t pack_fd, const SparkWeightdIdentity *identity, SparkDeviceMemoryHandle memory) {
    SparkDeviceAddress address = 0u;
    struct stat before;
    uint64_t gran = 0u;
    uint64_t alloc_bytes;
    uint32_t mapped = 0u;
    WdPackLoadArgs args;
    SparkStatus st = wd_dev_granularity(1u, &gran);
    if (st != SPARK_STATUS_OK || gran == 0u || fstat(pack_fd, &before) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    alloc_bytes = (identity->arena_bytes + gran - 1u) / gran * gran;
    st = SparkDeviceAddressReserve(&address, alloc_bytes, "weightd held pack");
    if (st == SPARK_STATUS_OK) {
        st = SparkDeviceMemoryMap(address, alloc_bytes, memory, 0u,
            SPARK_DEVICE_ACCESS_HOST_READ | SPARK_DEVICE_ACCESS_HOST_WRITE);
        mapped = st == SPARK_STATUS_OK ? 1u : 0u;
    }
    if (st == SPARK_STATUS_UNSUPPORTED) {
        fprintf(stderr, "weightd hold refused: model=%s: %s\n",
            identity->model, SparkDeviceLastError()->text);
    }
    if (st == SPARK_STATUS_OK) {
        memset(&args, 0, sizeof(args));
        args.server = server;
        args.pack_path = pack_path;
        args.fd = pack_fd;
        args.identity = identity;
        args.host = (uint8_t *)(uintptr_t)address;
        args.before = &before;
        st = wd_pack_verified_load(&args);
    }
    if (mapped != 0u && SparkDeviceMemoryUnmap(address, alloc_bytes) != SPARK_STATUS_OK &&
        st == SPARK_STATUS_OK) {
        st = SPARK_STATUS_IO_ERROR;
    }
    if (address != 0u && SparkDeviceAddressRelease(address, alloc_bytes) != SPARK_STATUS_OK &&
        st == SPARK_STATUS_OK) {
        st = SPARK_STATUS_IO_ERROR;
    }
    return st;
}

static SparkStatus wd_held_admit_alloc(SparkWeightdServer *server,
    const SparkWeightdIdentity *identity, uint64_t *alloc_bytes_out,
    SparkDeviceMemoryHandle *mem_out) {
    uint64_t gran = 0u;
    uint64_t alloc_bytes;
    SparkStatus st = wd_dev_open();
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (wd_dev_granularity(1u, &gran) != SPARK_STATUS_OK || gran == 0u) {
        return SPARK_STATUS_UNSUPPORTED;
    }
    alloc_bytes = (identity->arena_bytes + gran - 1u) / gran * gran;
    st = wd_node_mem_admit(server, alloc_bytes, "held pack", identity->model);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkDeviceMemoryCreateHost(mem_out, alloc_bytes, "weightd held pack");
    if (st == SPARK_STATUS_UNSUPPORTED) {
        fprintf(stderr, "weightd hold refused: model=%s: %s\n",
            identity->model, SparkDeviceLastError()->text);
    }
    *alloc_bytes_out = alloc_bytes;
    return st;
}

static SparkStatus wd_held_create(SparkWeightdServer *server, const char *pack_path,
    const SparkWeightdIdentity *identity, SparkWeightdHeldPack **held_out) {
    SparkWeightdHeldPack *held;
    SparkDeviceMemoryHandle memory = 0u;
    struct stat before;
    uint64_t started_ns = wd_now_ns();
    uint64_t alloc_bytes = 0u;
    SparkStatus st = SPARK_STATUS_OK;
    int32_t pack_fd;
    if (server->held_pack_count >= SPARK_WEIGHTD_HELD_PACK_COUNT_MAX) {
        fprintf(stderr,
            "weightd hold refused: model=%s finds all %u held packs taken; "
            "a held pack stays until weightd exits\n",
            identity->model, SPARK_WEIGHTD_HELD_PACK_COUNT_MAX);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    pack_fd = open(pack_path, O_RDONLY | O_CLOEXEC);
    if (pack_fd < 0) {
        return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
    }
    if (fstat(pack_fd, &before) != 0 || S_ISREG(before.st_mode) == 0 ||
        before.st_size < 0 || (uint64_t)before.st_size != identity->arena_bytes) {
        st = SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (st == SPARK_STATUS_OK) {
        st = wd_held_admit_alloc(server, identity, &alloc_bytes, &memory);
    }
    if (st == SPARK_STATUS_OK) {
        st = wd_held_stream_host(server, pack_path, pack_fd, identity, memory);
    }
    (void)close(pack_fd);
    if (st != SPARK_STATUS_OK) {
        if (memory != 0u) {
            (void)SparkDeviceMemoryRelease(memory);
        }
        SPARK_RETURN(st);
    }
    held = &server->held_packs[server->held_pack_count++];
    held->identity = *identity;
    held->generation = ++server->next_held_generation;
    held->load_ns = wd_now_ns() - started_ns;
    held->allocation_bytes = alloc_bytes;
    held->memory = memory;
    server->held_pack_bytes += alloc_bytes;
    printf("weightd held model=%s revision=%s bytes=%" PRIu64 " pinned=%" PRIu64 " "
        "seconds=%.3f held=%u held_bytes=%" PRIu64 "\n",
        identity->model, identity->revision, identity->arena_bytes, alloc_bytes,
        (double)held->load_ns / 1e9, server->held_pack_count, server->held_pack_bytes);
    fflush(stdout);
    *held_out = held;
    return SPARK_STATUS_OK;
}

static uint32_t wd_on_hold(WdDispatchCtx *d) {
    const SparkWeightdIpcHold *hold = (const SparkWeightdIpcHold *)d->req;
    SparkWeightdIpcHoldResult *res = (SparkWeightdIpcHoldResult *)d->resp;
    SparkWeightdIdentity identity = hold->identity;
    SparkWeightdHeldPack *held = 0;
    SparkStatus st;
    memset(res, 0, sizeof(*res));
    SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
    st = wd_identity_prepare(&identity);
    if (st == SPARK_STATUS_OK &&
        wd_str_bounded(hold->pack_path, SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK) {
        st = SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (st == SPARK_STATUS_OK) {
        held = wd_held_find(d->server, &identity);
        if (held == 0) {
            st = wd_held_create(d->server, hold->pack_path, &identity, &held);
            res->first_hold = 1u;
        }
    }
    if (st == SPARK_STATUS_OK && d->conn->response_fd_count >= SPARK_WEIGHTD_EXPORT_BATCH_MAX) {
        st = SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (st == SPARK_STATUS_OK) {
        int32_t fd = -1;
        if (SparkDeviceMemoryExport(held->memory, &fd) != SPARK_STATUS_OK ||
            fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
            if (fd >= 0) {
                (void)close(fd);
            }
            st = SPARK_STATUS_IO_ERROR;
        } else {
            d->conn->response_fds[d->conn->response_fd_count++] = fd;
            res->held_bytes = held->identity.arena_bytes;
            res->allocation_bytes = held->allocation_bytes;
            res->generation = held->generation;
            res->load_ns = held->load_ns;
            res->fd_staged = 1u;
        }
    }
    res->held_count = d->server->held_pack_count;
    res->status = (uint32_t)st;
    return SPARK_WEIGHTD_IPC_HOLD_RESULT_BYTES;
}
#endif

static uint32_t wd_on_reclaim_pack(WdDispatchCtx *d) {
    const SparkWeightdIpcReclaimPack *rec = (const SparkWeightdIpcReclaimPack *)d->req;
    SparkWeightdIpcReclaimResult *res = (SparkWeightdIpcReclaimResult *)d->resp;
    char pack_sha256[SPARK_WEIGHTD_SHA256_HEX_BYTES];
    uint32_t bad = 0u;
    memcpy(pack_sha256, rec->pack_sha256, sizeof(pack_sha256));
    for (uint32_t i = 0u; i < sizeof(rec->reserved); i++) {
        if (rec->reserved[i] != 0u) {
            bad = 1u;
        }
    }
    if (bad != 0u || pack_sha256[SPARK_WEIGHTD_SHA256_HEX_BYTES - 1u] != '\0' ||
        !SparkSha256HexIsValid(pack_sha256)) {
        memset(res, 0, sizeof(*res));
        SparkWeightdBuildHeader(d->resp, d->res_kind, d->req_id);
        res->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        res->resident_bytes = d->server->resident_bytes;
        res->arena_count = d->server->arena_count;
        return SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES;
    }
    return wd_reclaim_matching(d, pack_sha256);
}

static uint32_t wd_dispatch_kv_mesh(WdDispatchCtx *d, uint32_t kind) {
    switch (kind) {
        case SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY:
            return wd_on_mesh_activity(d);
        case SPARK_WEIGHTD_IPC_KIND_MESH_STATUS:
            return wd_on_mesh_status(d);
        case SPARK_WEIGHTD_IPC_KIND_MESH_WRITE:
            return wd_on_mesh_write(d);
        case SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST:
            return wd_on_mesh_broadcast(d);
        case SPARK_WEIGHTD_IPC_KIND_MESH_MAP:
            return wd_on_mesh_map_kind(d, 0u);
        case SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP:
            return wd_on_mesh_map_kind(d, 1u);
        case SPARK_WEIGHTD_IPC_KIND_LANE_ACQUIRE:
            return wd_on_lane_acquire(d);
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_DROP:
            return wd_on_kv_pool_drop(d);
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_ATTACH:
            return wd_on_kv_pool_attach(d);
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_RESIZE:
            return wd_on_kv_pool_resize(d);
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_EXPORT:
            return wd_on_kv_pool_export(d);
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_STATUS:
            return wd_on_kv_pool_status(d);
        case SPARK_WEIGHTD_IPC_KIND_KV_SHARED_ATTACH:
            return wd_on_kv_shared_attach(d);
        default:
            return 0u;
    }
}

static uint32_t wd_dispatch_kind(WdDispatchCtx *d, uint32_t kind) {
    if (kind == SPARK_WEIGHTD_IPC_KIND_HELLO) {
        return wd_on_hello(d);
    }
    if (d->conn->hello_done == 0u) {
        return 0u;
    }
    switch (kind) {
        case SPARK_WEIGHTD_IPC_KIND_ATTACH:
            return wd_on_attach(d);
        case SPARK_WEIGHTD_IPC_KIND_EXPORT:
            return wd_on_export(d);
        case SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE:
            return wd_on_export_lease(d);
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY:
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED:
            return wd_on_attach_lazy(d);
        case SPARK_WEIGHTD_IPC_KIND_ENSURE:
            return wd_on_ensure(d);
        case SPARK_WEIGHTD_IPC_KIND_ACQUIRE:
        case SPARK_WEIGHTD_IPC_KIND_RELEASE:
            return wd_on_acquire_release(d);
        case SPARK_WEIGHTD_IPC_KIND_DETACH:
            return wd_on_detach(d);
        case SPARK_WEIGHTD_IPC_KIND_EVICT:
            return wd_on_evict(d);
        case SPARK_WEIGHTD_IPC_KIND_RESIDENCY:
            return wd_on_residency(d);
        case SPARK_WEIGHTD_IPC_KIND_EPOCH_EXPORT:
            return wd_on_epoch_export(d);
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM:
            return wd_reclaim_matching(d, 0);
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM_PACK:
            return wd_on_reclaim_pack(d);
#ifdef SPARK_WD_HAS_HOLD
        case SPARK_WEIGHTD_IPC_KIND_HOLD:
            return wd_on_hold(d);
#endif
        case SPARK_WEIGHTD_IPC_KIND_SLOT_EXPORT:
            return wd_on_slot_export(d);
        case SPARK_WEIGHTD_IPC_KIND_LEASE_SLOTS:
            return wd_on_lease_slots(d);
        default:
            return wd_dispatch_kv_mesh(d, kind);
    }
}

static uint32_t SparkWeightdServerDispatch(SparkWeightdServer *server,
    SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response) {
    const SparkWeightdIpcHeader *hdr = (const SparkWeightdIpcHeader *)request;
    WdDispatchCtx ctx = {
        server, connection, request, response, wd_kind_result_kind(hdr->kind), hdr->request_id
    };
    uint32_t bytes = wd_dispatch_kind(&ctx, hdr->kind);
    if (bytes >= SPARK_WEIGHTD_IPC_HEADER_BYTES) {
        ((SparkWeightdIpcHeader *)response)->abi_version = connection->abi_version;
    }
    return bytes;
}

#endif
