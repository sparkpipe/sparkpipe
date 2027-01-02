#ifndef SPARKPIPE_WEIGHTD_TYPES_H
#define SPARKPIPE_WEIGHTD_TYPES_H

#include <inttypes.h>

#define SPARK_WEIGHTD_LOAD_WORKERS 4u
#define SPARK_WEIGHTD_LOAD_WORKER_MIN_BYTES (512ull * 1024ull * 1024ull)
#define SPARK_WEIGHTD_LOAD_CHUNK_BYTES (64ull * 1024ull * 1024ull)
#define SPARK_WEIGHTD_VMM_CHUNK_BYTES (64ull * 1024ull * 1024ull)
#define SPARK_WEIGHTD_ARENA_STAGING_BYTES (4ull * 1024ull * 1024ull)
#define SPARK_WEIGHTD_DIRECT_BLOCK_BYTES (8ull * 1024ull * 1024ull)
#define SPARK_WEIGHTD_DIRECT_READERS 4u
#define SPARK_WEIGHTD_SERVING_LINGER_NS UINT64_C(1000000000)

typedef struct SparkWeightdExpertEntry {
    uint64_t last_use_ns;
    uint32_t layer, expert, present;
} SparkWeightdExpertEntry;

_Static_assert(
    sizeof(SparkWeightdExpertEntry) + sizeof(((SparkWeightdLeaseTable *)0)->pins[0]) <=
        SPARK_WEIGHTD_MANIFEST_GROUP_STATE_BYTES_MAX,
    "per-group daemon state must fit the manifest table budget");
_Static_assert(
    (uint64_t)SPARK_WEIGHTD_ARENA_COUNT_MAX * SPARK_WEIGHTD_MANIFEST_TABLE_BYTES_MAX <=
        SPARK_WEIGHTD_MANIFEST_DAEMON_BYTES_MAX,
    "every arena slot holding a maximal manifest must fit the daemon manifest budget");

typedef struct SparkWeightdArena {
    SparkWeightdIdentity identity;
    void *device_base;
    uint64_t virtual_bytes;
    uint64_t chunk_bytes;
    void **chunk_handles;
    uint32_t *chunk_refs;
    uint32_t chunk_count;
    uint64_t generation;
    uint64_t last_use_ns;
    uint32_t refcount;
    uint32_t lazy;
    uint64_t expert_pool_bytes;
    uint64_t preload_chunk_bytes;
    uint64_t pool_committed_bytes;
    uint64_t expert_present_bytes;
    uint32_t expert_count;
    struct stat pack_stat;
    char pack_path[SPARK_WEIGHTD_PATH_BYTES];
    SparkWeightdExpertEntry *experts;
    SparkWeightdManifest manifest;
    SparkStatus failure_status;
    SparkWeightdLeaseTable *leases;
    uint8_t *needed_chunks;
    uint8_t *created_chunks;
    uint32_t *victim_heap;
    void *epoch_device;
    void *epoch_handle;
    uint64_t epoch;
    void *pool_export_handle;
    void **slot_handles;
    uint32_t *chunk_slots;
    uint32_t *free_slots;
    uint32_t slot_count;
    uint32_t live_slot_count;
    uint32_t free_slot_count;
    uint8_t *staging;
#ifdef SPARK_WD_HAS_MULTI_DIRECT
    SparkWeightdDirect *direct[SPARK_WEIGHTD_LOAD_WORKERS];
#else
    SparkWeightdDirect *direct;
#endif
    uint64_t *recorded_keys;
    uint8_t *recorded_groups;
    uint32_t recorded_count;
    uint32_t recorded_capacity;
} SparkWeightdArena;

typedef struct SparkWeightdAttachRef {
	uint64_t arena_generation;
	uint32_t arena_slot, reserved0;
} SparkWeightdAttachRef;

typedef enum SparkWeightdConnectionState {
    SPARK_WEIGHTD_CONNECTION_OPEN = 0,
    SPARK_WEIGHTD_CONNECTION_CLOSED = 1
} SparkWeightdConnectionState;

typedef struct SparkWeightdConnection {
    int32_t fd;
    uint32_t state;
    uint32_t hello_done;
    uint64_t owner;
    uint64_t peer_pid;
    uint64_t mesh_generation;
    uint32_t mesh_active;
    _Atomic uint64_t serving_until_ns;
    uint32_t mesh_lane;
    uint32_t request_bytes;
    uint32_t request_ready;
    uint32_t attach_count;
    uint32_t abi_version;
    _Alignas(SparkWeightdIpcHeader) uint8_t request[SPARK_WEIGHTD_IPC_MESSAGE_BYTES_MAX];
    _Alignas(SparkWeightdIpcHeader) uint8_t response[SPARK_WEIGHTD_IPC_MESSAGE_BYTES_MAX];
    uint32_t response_bytes;
    uint32_t response_written;
    uint32_t response_fd_count;
    int32_t response_fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
    uint32_t lane_mask;
    uint32_t kv_pool_count;
    SparkWeightdAttachRef attaches[SPARK_WEIGHTD_ATTACHES_PER_CONNECTION_MAX];
} SparkWeightdConnection;

typedef struct SparkWeightdKvPool {
    uint8_t key[SPARK_WEIGHTD_KV_POOL_KEY_BYTES];
    uint64_t requested_bytes;
    uint64_t chunk_bytes;
    uint64_t metadata_bytes;
    uint64_t generation;
    uint64_t detached_ns;
    uint32_t chunk_capacity;
    uint32_t chunk_count;
    uint32_t wanted_chunks;
    uint32_t owner_connection;
    uint32_t short_reason;
    uint32_t short_chunks;
    int32_t metadata_fd;
    void **chunk_handles;
    char label[SPARK_WEIGHTD_KV_POOL_LABEL_BYTES];
    uint32_t shared;
    uint64_t holder_mask;
    uint32_t holder_connection[SPARK_KV_SHARED_INDEX_HOLDERS_MAX];
    void *metadata_map;
} SparkWeightdKvPool;

#ifdef SPARK_WD_HAS_HOLD
typedef struct SparkWeightdHeldPack {
    SparkWeightdIdentity identity;
    uint64_t generation;
    uint64_t load_ns;
    uint64_t allocation_bytes;
    SparkDeviceMemoryHandle memory;
} SparkWeightdHeldPack;
#endif

struct SparkWeightdServer {
    SparkWeightdServerConfig config;
    char socket_path[SPARK_WEIGHTD_SOCKET_PATH_BYTES];
    int32_t listen_fd;
    int32_t dispatch_notify[2];
    SparkWeightdWorker *worker;
    SparkWeightdPacer pacer;
    atomic_uint dispatch_state;
    uint32_t dispatch_connection;
    uint32_t dispatch_next;
    atomic_uint published_arena_count;
    atomic_ullong published_resident_bytes;
    atomic_uint published_lane_owned;
    atomic_uint published_lane_orphan;
    uint32_t bound;
    uint64_t daemon_generation;
    uint64_t next_arena_generation;
    uint64_t next_owner;
    uint16_t orphan_lanes;
    uint32_t arena_count;
    uint64_t resident_bytes;
    uint16_t lane_owner[SPARK_WEIGHTD_MESH_MAX_LANES];
    pthread_mutex_t lane_lock;
    uint32_t lane_lock_initialized;
    uint32_t kv_pool_count;
    uint64_t kv_committed_bytes;
    uint64_t kv_margin_bytes;
    char meminfo_path[SPARK_WEIGHTD_SOCKET_PATH_BYTES];
    uint64_t next_kv_pool_generation;
    atomic_ullong published_kv_committed_bytes;
    atomic_uint published_kv_pool_count;
    SparkWeightdKvPool kv_pools[SPARK_WEIGHTD_KV_POOL_COUNT_MAX];
    SparkWeightdArena arenas[SPARK_WEIGHTD_ARENA_COUNT_MAX];
    SparkWeightdConnection connections[SPARK_WEIGHTD_CONNECTION_COUNT_MAX];
#ifdef SPARK_WD_HAS_HOLD
    SparkWeightdHeldPack held_packs[SPARK_WEIGHTD_HELD_PACK_COUNT_MAX];
    uint32_t held_pack_count;
    uint64_t held_pack_bytes;
    uint64_t next_held_generation;
#endif
};

struct SparkWeightdClient {
    atomic_int fd;
    uint64_t next_request_id;
    uint64_t daemon_generation;
    uint32_t lane;
    atomic_uint lane_bands;
    SparkWeightdMeshTopology topology;
};

typedef struct SparkWeightdVerifySink {
    SparkWeightdServer *server;
    SparkWeightdArena *arena;
    const SparkWeightdManifest *spine_manifest;
    uint8_t *device;
    uint8_t *host;
    SparkSha256Context sha;
    SparkCk128Context ck;
    uint32_t hash;
    uint32_t spine_index;
} SparkWeightdVerifySink;

typedef struct SparkWeightdKvRoom {
	uint64_t limit_free, device_free;
	uint64_t memory_free;
	uint64_t memory_available;
} SparkWeightdKvRoom;

typedef struct WdDispatchCtx {
    SparkWeightdServer *server;
    SparkWeightdConnection *conn;
    const uint8_t *req;
    uint8_t *resp;
    uint32_t res_kind;
    uint64_t req_id;
} WdDispatchCtx;

typedef struct SparkWeightdKindSpec {
    uint16_t kind;
    uint16_t result_kind;
    uint32_t body_bytes;
} SparkWeightdKindSpec;

#define SPARK_WD_BODY(T) ((uint32_t)(sizeof(T) - SPARK_WEIGHTD_IPC_HEADER_BYTES))
#define SPARK_WD_PAIR(REQ, RES, REQT, REST) \
    { SPARK_WEIGHTD_IPC_KIND_##REQ, SPARK_WEIGHTD_IPC_KIND_##RES, SPARK_WD_BODY(REQT) }, \
    { SPARK_WEIGHTD_IPC_KIND_##RES, 0u, SPARK_WD_BODY(REST) }

static const SparkWeightdKindSpec spark_weightd_kind_specs[] = {
    { SPARK_WEIGHTD_IPC_KIND_MESH_MAP, SPARK_WEIGHTD_IPC_KIND_MESH_MAP_RESULT, 0u },
    { SPARK_WEIGHTD_IPC_KIND_MESH_MAP_RESULT, 0u, SPARK_WD_BODY(SparkWeightdIpcMeshMapResult) },
    { SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP, SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP_RESULT, 0u },
    { SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP_RESULT, 0u,
      SPARK_WD_BODY(SparkWeightdIpcMeshStagingMapResult) },
    SPARK_WD_PAIR(MESH_STATUS, MESH_STATUS_RESULT,
        SparkWeightdIpcMeshStatus, SparkWeightdIpcMeshStatusResult),
    SPARK_WD_PAIR(KV_POOL_ATTACH, KV_POOL_ATTACH_RESULT,
        SparkWeightdIpcKvPoolAttach, SparkWeightdIpcKvPoolAttachResult),
    SPARK_WD_PAIR(KV_POOL_RESIZE, KV_POOL_RESIZE_RESULT,
        SparkWeightdIpcKvPoolResize, SparkWeightdIpcKvPoolResizeResult),
    SPARK_WD_PAIR(KV_POOL_EXPORT, KV_POOL_EXPORT_RESULT,
        SparkWeightdIpcKvPoolExport, SparkWeightdIpcKvPoolExportResult),
    SPARK_WD_PAIR(KV_POOL_STATUS, KV_POOL_STATUS_RESULT,
        SparkWeightdIpcKvPoolStatus, SparkWeightdIpcKvPoolStatusResult),
    SPARK_WD_PAIR(KV_SHARED_ATTACH, KV_SHARED_ATTACH_RESULT,
        SparkWeightdIpcKvSharedAttach, SparkWeightdIpcKvSharedAttachResult),
    SPARK_WD_PAIR(MESH_ACTIVITY, MESH_ACTIVITY_RESULT,
        SparkWeightdIpcMeshActivity, SparkWeightdIpcMeshActivityResult),
    SPARK_WD_PAIR(MESH_WRITE, MESH_WRITE_RESULT,
        SparkWeightdIpcMeshWrite, SparkWeightdIpcMeshWriteResult),
    SPARK_WD_PAIR(MESH_BROADCAST, MESH_BROADCAST_RESULT,
        SparkWeightdIpcMeshBroadcast, SparkWeightdIpcMeshBroadcastResult),
    SPARK_WD_PAIR(SLOT_EXPORT, SLOT_EXPORT_RESULT,
        SparkWeightdIpcSlotExport, SparkWeightdIpcSlotExportResult),
    SPARK_WD_PAIR(LEASE_SLOTS, LEASE_SLOTS_RESULT,
        SparkWeightdIpcLeaseSlots, SparkWeightdIpcLeaseSlotsResult),
    SPARK_WD_PAIR(EXPORT_LEASE, EXPORT_LEASE_RESULT,
        SparkWeightdIpcExportLease, SparkWeightdIpcExportLeaseResult),
    SPARK_WD_PAIR(EPOCH_EXPORT, EPOCH_EXPORT_RESULT,
        SparkWeightdIpcEpochExport, SparkWeightdIpcEpochExportResult),
    SPARK_WD_PAIR(LANE_ACQUIRE, LANE_ACQUIRE_RESULT,
        SparkWeightdIpcLaneAcquire, SparkWeightdIpcLaneAcquireResult),
    SPARK_WD_PAIR(RESIDENCY, RESIDENCY_RESULT,
        SparkWeightdIpcResidency, SparkWeightdIpcResidencyResult),
    SPARK_WD_PAIR(KV_POOL_DROP, KV_POOL_DROP_RESULT,
        SparkWeightdIpcKvPoolDrop, SparkWeightdIpcKvPoolDropResult),
    SPARK_WD_PAIR(ACQUIRE, ACQUIRE_RESULT,
        SparkWeightdIpcAcquire, SparkWeightdIpcAcquireResult),
    SPARK_WD_PAIR(RELEASE, RELEASE_RESULT,
        SparkWeightdIpcRelease, SparkWeightdIpcAcquireResult),
    SPARK_WD_PAIR(EVICT, EVICT_RESULT,
        SparkWeightdIpcEvict, SparkWeightdIpcEvictResult),
#ifdef SPARK_WD_HAS_HOLD
    SPARK_WD_PAIR(HOLD, HOLD_RESULT, SparkWeightdIpcHold, SparkWeightdIpcHoldResult),
#endif
    SPARK_WD_PAIR(HELLO, HELLO_ACK, SparkWeightdIpcHello, SparkWeightdIpcHelloAck),
    SPARK_WD_PAIR(ATTACH, ATTACH_RESULT, SparkWeightdIpcAttach, SparkWeightdIpcAttachResult),
    SPARK_WD_PAIR(DETACH, DETACH_RESULT, SparkWeightdIpcDetach, SparkWeightdIpcDetachResult),
    SPARK_WD_PAIR(RECLAIM, RECLAIM_RESULT, SparkWeightdIpcReclaim, SparkWeightdIpcReclaimResult),
    SPARK_WD_PAIR(RECLAIM_PACK, RECLAIM_PACK_RESULT,
        SparkWeightdIpcReclaimPack, SparkWeightdIpcReclaimResult),
    SPARK_WD_PAIR(EXPORT, EXPORT_RESULT, SparkWeightdIpcExport, SparkWeightdIpcExportResult),
    SPARK_WD_PAIR(ATTACH_LAZY, ATTACH_LAZY_RESULT,
        SparkWeightdIpcAttachLazy, SparkWeightdIpcAttachLazyResult),
    SPARK_WD_PAIR(ATTACH_LAZY_SHARED, ATTACH_LAZY_SHARED_RESULT,
        SparkWeightdIpcAttachLazy, SparkWeightdIpcAttachLazyResult),
    SPARK_WD_PAIR(ENSURE, ENSURE_RESULT, SparkWeightdIpcEnsure, SparkWeightdIpcEnsureResult),
};

#undef SPARK_WD_BODY
#undef SPARK_WD_PAIR

static const SparkWeightdKindSpec *wd_find_kind_spec(uint32_t kind) {
    size_t count = sizeof(spark_weightd_kind_specs) / sizeof(spark_weightd_kind_specs[0]);
    for (size_t i = 0u; i < count; i++) {
        if (spark_weightd_kind_specs[i].kind == kind) {
            return &spark_weightd_kind_specs[i];
        }
    }
    return 0;
}

static uint32_t wd_kind_body_bytes(uint32_t kind) {
    const SparkWeightdKindSpec *spec = wd_find_kind_spec(kind);
    return spec != 0 ? spec->body_bytes : 0u;
}

static uint32_t wd_kind_result_kind(uint32_t kind) {
    const SparkWeightdKindSpec *spec = wd_find_kind_spec(kind);
    return spec != 0 ? spec->result_kind : 0u;
}

static void SparkWeightdBuildHeader(uint8_t *response, uint32_t kind, uint64_t request_id) {
    SparkWeightdIpcHeader *header = (SparkWeightdIpcHeader *)response;
    header->magic = SPARK_WEIGHTD_IPC_MAGIC;
    header->abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    header->kind = kind;
    header->body_bytes = wd_kind_body_bytes(kind);
    header->request_id = request_id;
}

static SparkStatus wd_status_from_wire(uint32_t wire_status) {
    if (wire_status > (uint32_t)SPARK_STATUS_MAXIMUM) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return (SparkStatus)wire_status;
}

static uint32_t wd_conn_lane(const SparkWeightdConnection *connection) {
    if (connection->lane_mask == 0u || (connection->lane_mask & (connection->lane_mask - 1u)) != 0u) {
        return SPARK_WEIGHTD_LANE_NONE;
    }
    for (uint32_t lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++) {
        if ((connection->lane_mask & (uint16_t)(1u << lane)) != 0u) {
            return lane;
        }
    }
    return SPARK_WEIGHTD_LANE_NONE;
}

static uint64_t SparkWeightdPacerNow(void *context) {
    (void)context;
    return wd_now_ns();
}

static void SparkWeightdPacerSleepNs(void *context, uint64_t nanoseconds) {
    struct timespec pause;
    (void)context;
    pause.tv_sec = (time_t)(nanoseconds / 1000000000ull);
    pause.tv_nsec = (int64_t)(nanoseconds % 1000000000ull);
    while (nanosleep(&pause, &pause) != 0 && errno == EINTR) {
    }
}

static uint64_t SparkWeightdConnectionPeerPid(int32_t fd) {
#if defined(__linux__)
    struct ucred credentials;
    socklen_t length = sizeof(credentials);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &credentials, &length) == 0 && credentials.pid > 0) {
        return (uint64_t)credentials.pid;
    }
#elif defined(__APPLE__)
    pid_t pid = 0;
    socklen_t length = sizeof(pid);
    if (getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &length) == 0 && pid > 0) {
        return (uint64_t)pid;
    }
#endif
    (void)fd;
    return 0u;
}

static uint32_t wd_conn_is_other_serving(const SparkWeightdServer *server, uint32_t index,
    uint64_t requester, uint64_t now) {
    const SparkWeightdConnection *conn = &server->connections[index];
    if (index == server->dispatch_connection) {
        return 0u;
    }
    if (requester != 0u && conn->peer_pid == requester) {
        return 0u;
    }
    return atomic_load_explicit(&conn->serving_until_ns, memory_order_acquire) > now ? 1u : 0u;
}

static uint32_t SparkWeightdServerServingOther(SparkWeightdServer *server) {
    uint64_t now = wd_now_ns();
    uint64_t requester = 0u;
    if (server->dispatch_connection < SPARK_WEIGHTD_CONNECTION_COUNT_MAX) {
        requester = server->connections[server->dispatch_connection].peer_pid;
    }
    for (uint32_t index = 0u; index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; index++) {
        if (wd_conn_is_other_serving(server, index, requester, now) != 0u) {
            return 1u;
        }
    }
    return 0u;
}

static SparkStatus SparkWeightdServerPace(SparkWeightdServer *server, uint64_t bytes) {
    SparkStatus status;
    if (server == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    status = SparkWeightdPacerTake(&server->pacer, bytes, SparkWeightdServerServingOther(server));
    if (status == SPARK_STATUS_CAPACITY_EXCEEDED) {
        fprintf(stderr,
            "weightd load refused: another lane is serving and weightd runs without "
            "--load-pace-bytes-per-second, so the load would compete unbounded (refused=%" PRIu64 ")\n",
            server->pacer.refused_count);
    }
    return status;
}

static SparkStatus wd_str_bounded(const char *text, uint32_t capacity) {
    for (uint32_t index = 0u; index < capacity; index++) {
        if (text[index] == '\0') {
            return SPARK_STATUS_OK;
        }
    }
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static void wd_encode_manifest_range(const SparkWeightdRange *range, uint8_t record[48]) {
    uint32_t values[4];
    values[0] = range->layer;
    values[1] = range->expert;
    values[2] = range->kind;
    values[3] = SPARK_WEIGHTD_RANGE_MANIFEST_VERSION;
    for (uint32_t j = 0u; j < 16u; j++) {
        record[j] = (uint8_t)(values[j / 4u] >> ((j % 4u) * 8u));
    }
    for (uint32_t j = 0u; j < 8u; j++) {
        record[16u + j] = (uint8_t)(range->offset >> (j * 8u));
        record[24u + j] = (uint8_t)(range->bytes >> (j * 8u));
    }
    memcpy(record + 32u, range->digest, sizeof(range->digest));
}

static SparkStatus wd_manifest_identity(const SparkWeightdManifest *manifest, uint8_t digest[32]) {
    SparkSha256Context hash;
    uint8_t record[48];
    if (manifest == 0 || digest == 0 || manifest->ranges == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(record, 0, sizeof(record));
    SparkSha256Initialize(&hash);
    for (uint32_t i = 0u; i < manifest->range_count; i++) {
        wd_encode_manifest_range(&manifest->ranges[i], record);
        SparkSha256Update(&hash, record, sizeof(record));
    }
    SparkSha256Finalize(&hash, digest);
    return SPARK_STATUS_OK;
}

static SparkStatus wd_identity_prepare(SparkWeightdIdentity *identity) {
    size_t model_bytes;
    size_t revision_bytes;
    if (identity == 0 || identity->abi_version == 0u || identity->arena_bytes == 0ull) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (wd_str_bounded(identity->model, SPARK_WEIGHTD_ID_BYTES) != SPARK_STATUS_OK ||
        wd_str_bounded(identity->revision, SPARK_WEIGHTD_REVISION_BYTES) != SPARK_STATUS_OK ||
        !SparkSha256HexIsValid(identity->pack_sha256)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    model_bytes = strlen(identity->model) + 1u;
    revision_bytes = strlen(identity->revision) + 1u;
    identity->reserved0 = 0u;
    identity->reserved1 = 0u;
    memset(identity->reserved_tail, 0, sizeof(identity->reserved_tail));
    memset(identity->model + model_bytes, 0, SPARK_WEIGHTD_ID_BYTES - model_bytes);
    memset(identity->revision + revision_bytes, 0, SPARK_WEIGHTD_REVISION_BYTES - revision_bytes);
    return SPARK_STATUS_OK;
}

#endif
