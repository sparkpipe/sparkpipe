#pragma once
#include "sparkpipe/spark_weightd_ipc_wire.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct SparkWeightdIpcKvPoolResize {
    SparkWeightdIpcHeader header;
    uint64_t pool_generation;
    uint32_t target_chunks;
    uint32_t reserved0;
} SparkWeightdIpcKvPoolResize;

typedef struct SparkWeightdIpcKvPoolResizeResult {
    SparkWeightdIpcHeader header;
    uint32_t status;
    uint32_t chunk_count;
    uint32_t wanted_chunks;
    uint32_t reserved0;
    uint64_t kv_committed_bytes;
} SparkWeightdIpcKvPoolResizeResult;

typedef struct SparkWeightdIpcKvPoolExport {
    SparkWeightdIpcHeader header;
    uint64_t pool_generation;
    uint32_t first_chunk;
    uint32_t chunk_count;
} SparkWeightdIpcKvPoolExport;

typedef struct SparkWeightdIpcKvPoolExportResult {
    SparkWeightdIpcHeader header;
    uint32_t status;
    uint32_t first_chunk;
    uint32_t chunk_count;
    uint32_t reserved0;
} SparkWeightdIpcKvPoolExportResult;

typedef struct SparkWeightdIpcKvPoolStatus {
    SparkWeightdIpcHeader header;
    uint64_t pool_generation;
} SparkWeightdIpcKvPoolStatus;

typedef struct SparkWeightdIpcKvPoolStatusResult {
    SparkWeightdIpcHeader header;
    uint32_t status;
    uint32_t chunk_count;
    uint32_t chunk_capacity;
    uint32_t wanted_chunks;
    uint64_t reclaim_wanted_bytes;
    uint64_t kv_reserve_bytes;
    uint64_t kv_committed_bytes;
} SparkWeightdIpcKvPoolStatusResult;

typedef struct SparkWeightdIpcKvSharedAttach {
    SparkWeightdIpcHeader header;
    uint8_t key[SPARK_WEIGHTD_KV_POOL_KEY_BYTES];
    uint8_t layout_sha256[32];
    uint64_t chunk_bytes;
    uint64_t page_bytes;
    uint32_t alignment_pages;
    uint32_t reserved0;
    char label[SPARK_WEIGHTD_KV_POOL_LABEL_BYTES];
} SparkWeightdIpcKvSharedAttach;

typedef struct SparkWeightdIpcKvSharedAttachResult {
    SparkWeightdIpcHeader header;
    uint32_t status;
    uint32_t holder;
    uint64_t pool_generation;
    uint64_t chunk_bytes;
    uint64_t device_bytes;
    uint64_t metadata_bytes;
    uint32_t chunk_count;
    uint32_t metadata_fd_count;
    uint32_t created;
    uint32_t slot_count;
} SparkWeightdIpcKvSharedAttachResult;

static_assert(sizeof(SparkWeightdIpcKvPoolAttach) == 152u && sizeof(SparkWeightdIpcKvPoolAttachResult) == 96u &&
    sizeof(SparkWeightdIpcKvPoolResize) == 40u && sizeof(SparkWeightdIpcKvPoolResizeResult) == 48u &&
    sizeof(SparkWeightdIpcKvPoolExport) == 40u && sizeof(SparkWeightdIpcKvPoolExportResult) == 40u &&
    sizeof(SparkWeightdIpcKvPoolStatus) == 32u && sizeof(SparkWeightdIpcKvPoolStatusResult) == 64u,
        "kv pool frames are fixed for ABI 14");

#define SPARK_WEIGHTD_HELD_PACK_COUNT_MAX 8u

typedef struct SparkWeightdIpcHold {
    SparkWeightdIpcHeader header;
    SparkWeightdIdentity identity;
    char pack_path[SPARK_WEIGHTD_PATH_BYTES];
} SparkWeightdIpcHold;

typedef struct SparkWeightdIpcHoldResult {
    SparkWeightdIpcHeader header;
    uint64_t held_bytes;
    uint64_t allocation_bytes;
    uint64_t generation;
    uint64_t load_ns;
    uint32_t status;
    uint32_t first_hold;
    uint32_t held_count;
    uint32_t fd_staged;
} SparkWeightdIpcHoldResult;

static_assert(sizeof(SparkWeightdIpcHold) == 1344u && sizeof(SparkWeightdIpcHoldResult) == 72u,
    "hold frames are fixed for ABI 17");

#define SPARK_WEIGHTD_IPC_HEADER_BYTES ((uint32_t)sizeof(SparkWeightdIpcHeader))
#define SPARK_WEIGHTD_IPC_HELLO_BYTES ((uint32_t)sizeof(SparkWeightdIpcHello))
#define SPARK_WEIGHTD_IPC_HELLO_ACK_BYTES ((uint32_t)sizeof(SparkWeightdIpcHelloAck))
#define SPARK_WEIGHTD_IPC_ATTACH_BYTES ((uint32_t)sizeof(SparkWeightdIpcAttach))
#define SPARK_WEIGHTD_IPC_ATTACH_RESULT_BYTES ((uint32_t)sizeof(SparkWeightdIpcAttachResult))
#define SPARK_WEIGHTD_IPC_DETACH_BYTES ((uint32_t)sizeof(SparkWeightdIpcDetach))
#define SPARK_WEIGHTD_IPC_DETACH_RESULT_BYTES ((uint32_t)sizeof(SparkWeightdIpcDetachResult))
#define SPARK_WEIGHTD_IPC_RECLAIM_BYTES ((uint32_t)sizeof(SparkWeightdIpcReclaim))
#define SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES ((uint32_t)sizeof(SparkWeightdIpcReclaimResult))
#define SPARK_WEIGHTD_IPC_RECLAIM_PACK_BYTES ((uint32_t)sizeof(SparkWeightdIpcReclaimPack))
#define SPARK_WEIGHTD_IPC_KV_POOL_DROP_RESULT_BYTES ((uint32_t)sizeof(SparkWeightdIpcKvPoolDropResult))
#define SPARK_WEIGHTD_IPC_EXPORT_BYTES ((uint32_t)sizeof(SparkWeightdIpcExport))
#define SPARK_WEIGHTD_IPC_EXPORT_RESULT_BYTES ((uint32_t)sizeof(SparkWeightdIpcExportResult))
#define SPARK_WEIGHTD_IPC_ATTACH_LAZY_BYTES ((uint32_t)sizeof(SparkWeightdIpcAttachLazy))
#define SPARK_WEIGHTD_IPC_ATTACH_LAZY_RESULT_BYTES ((uint32_t)sizeof(SparkWeightdIpcAttachLazyResult))
#define SPARK_WEIGHTD_IPC_ENSURE_BYTES ((uint32_t)sizeof(SparkWeightdIpcEnsure))
#define SPARK_WEIGHTD_IPC_ENSURE_RESULT_BYTES ((uint32_t)sizeof(SparkWeightdIpcEnsureResult))
#define SPARK_WEIGHTD_IPC_HOLD_BYTES ((uint32_t)sizeof(SparkWeightdIpcHold))
#define SPARK_WEIGHTD_IPC_HOLD_RESULT_BYTES ((uint32_t)sizeof(SparkWeightdIpcHoldResult))

SparkStatus SparkWeightdIdentityPrepare(SparkWeightdIdentity *identity);

bool SparkWeightdIdentityEqual(const SparkWeightdIdentity *left, const SparkWeightdIdentity *right);

SparkStatus SparkWeightdIpcValidateHeader(const SparkWeightdIpcHeader *header, uint32_t message_bytes,
    uint32_t expected_kind);

SparkStatus SparkWeightdIpcValidateHeaderVersion(const SparkWeightdIpcHeader *header, uint32_t message_bytes,
    uint32_t expected_kind, uint32_t abi_version);

uint32_t SparkWeightdIpcAbiServed(uint32_t abi_version);

typedef struct SparkWeightdServerConfig {
    const char *socket_path;
    uint64_t device_bytes_max;
    uint64_t kv_reserve_bytes;
    uint64_t load_pace_bytes_per_second;
    uint64_t kv_shared_window_bytes;
    const char *meminfo_path;
} SparkWeightdServerConfig;

typedef struct SparkWeightdServer SparkWeightdServer;

SparkStatus SparkWeightdServerCreate(const SparkWeightdServerConfig *config, SparkWeightdServer **server);
SparkStatus SparkWeightdServerCreateUnbound(const SparkWeightdServerConfig *config, SparkWeightdServer **server);
SparkStatus SparkWeightdServerListen(SparkWeightdServer *server);
SparkStatus SparkWeightdMeshStatusFill(SparkWeightdIpcMeshStatusResult *result);
void SparkWeightdMeshStop(void);

SparkStatus SparkWeightdServerStep(SparkWeightdServer *server);

SparkStatus SparkWeightdServerRun(SparkWeightdServer *server, const volatile sig_atomic_t *stop);

void SparkWeightdServerDestroy(SparkWeightdServer *server);

uint32_t SparkWeightdServerArenaCount(const SparkWeightdServer *server);
uint64_t SparkWeightdServerResidentBytes(const SparkWeightdServer *server);

typedef struct SparkWeightdClient SparkWeightdClient;

typedef struct SparkWeightdHelloResult {
    SparkStatus status;
    uint64_t daemon_generation;
    uint64_t resident_bytes;
    uint64_t device_bytes_max;
    uint32_t arena_count;
} SparkWeightdHelloResult;

typedef struct SparkWeightdAttachRequest {
    SparkWeightdIdentity identity;
    char pack_path[SPARK_WEIGHTD_PATH_BYTES];
} SparkWeightdAttachRequest;

typedef struct SparkWeightdAttachResult {
    SparkStatus status;
    uint64_t arena_generation;
    uint64_t device_handle;
    uint64_t arena_bytes;
    uint64_t resident_bytes;
    uint32_t refcount;
    uint32_t arena_count;
    uint32_t loaded_from_pack;
} SparkWeightdAttachResult;

typedef struct SparkWeightdDetachResult {
    SparkStatus status;
    uint64_t resident_bytes;
    uint32_t refcount;
    uint32_t arena_count;
} SparkWeightdDetachResult;

typedef struct SparkWeightdReclaimResult {
    SparkStatus status;
    uint64_t reclaimed_bytes;
    uint64_t resident_bytes;
    uint32_t reclaimed_arena_count;
    uint32_t arena_count;
    uint32_t busy_arena_count;
} SparkWeightdReclaimResult;

SparkStatus SparkWeightdManifestIdentity(const SparkWeightdManifest *manifest,uint8_t digest[32]);

typedef struct SparkWeightdLazyAttachRequest {
    SparkWeightdIdentity identity;
    char pack_path[SPARK_WEIGHTD_PATH_BYTES];
    uint64_t expert_pool_bytes;
} SparkWeightdLazyAttachRequest;

typedef struct SparkWeightdLazyAttachResult {
    SparkStatus status;
    uint64_t arena_generation;
    uint64_t device_handle;
    uint64_t arena_bytes;
    uint64_t resident_bytes;
    uint64_t expert_pool_bytes;
    uint32_t refcount;
    uint32_t arena_count;
    uint32_t expert_count;
    uint32_t loaded_from_pack;
    uint32_t mesh_ready;
    uint64_t mesh_send_buffer_addr;
    uint64_t mesh_send_buffer_bytes;
    int32_t pool_fd;
    void *mesh_mapping;
    uint64_t chunk_bytes;
    uint32_t chunk_count;
    uint8_t manifest_sha256[32];
} SparkWeightdLazyAttachResult;

typedef struct SparkWeightdEnsureResult {
    SparkStatus status;
    uint64_t arena_generation;
    uint64_t device_offset;
    uint64_t expert_bytes;
    uint64_t resident_bytes;
    uint64_t load_ns;
    uint32_t loaded;
} SparkWeightdEnsureResult;

SparkStatus SparkWeightdClientConnect(const char *socket_path, SparkWeightdClient **client,
    SparkWeightdHelloResult *hello_out);
SparkStatus SparkWeightdClientConnectWithin(const char *socket_path, uint64_t timeout_nanoseconds,
    SparkWeightdClient **client, SparkWeightdHelloResult *hello_out);
SparkStatus SparkWeightdClientMeshStatus(SparkWeightdClient *client, SparkWeightdIpcMeshStatusResult *result,
    uint64_t timeout_nanoseconds);
SparkStatus SparkWeightdMeshStatusQuery(const char *socket_path, uint64_t timeout_nanoseconds,
    SparkWeightdIpcMeshStatusResult *result, uint32_t *outcome);

void SparkWeightdClientClose(SparkWeightdClient *client);
uint32_t SparkWeightdClientAlive(const SparkWeightdClient *client);

SparkStatus SparkWeightdClientMeshActivity(SparkWeightdClient *client,
    uint64_t generation, uint32_t active, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientMeshWrite(SparkWeightdClient *client, uint32_t peer_rank,
    uint64_t source_offset, uint64_t remote_offset, uint32_t length, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientMeshBroadcast(SparkWeightdClient *client, uint32_t peer_mask,
    uint64_t source_offset, uint64_t remote_offset, uint32_t length, uint64_t seq_value,
    uint64_t seq_remote_offset, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientAttach(SparkWeightdClient *client, const SparkWeightdAttachRequest *request,
    SparkWeightdAttachResult *result, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientAttachLazy(SparkWeightdClient *client, const SparkWeightdLazyAttachRequest *request,
    SparkWeightdLazyAttachResult *result, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientEnsure(SparkWeightdClient *client, uint64_t arena_generation, uint32_t layer,
    uint32_t expert,
    SparkWeightdEnsureResult *result, uint64_t timeout_nanoseconds);

typedef struct SparkWeightdResidency {
    uint64_t present_bytes;
    uint64_t epoch;
    uint32_t group_count;
    uint32_t present_count;
    uint32_t fixed_pool;
} SparkWeightdResidency;

SparkStatus SparkWeightdClientResidency(SparkWeightdClient *client, uint64_t arena_generation,
    SparkWeightdResidency *residency, uint64_t timeout_nanoseconds);

typedef struct SparkWeightdKvPoolDropResult {
    uint64_t released_bytes;
    uint32_t released_count;
    uint32_t busy_count;
} SparkWeightdKvPoolDropResult;

SparkStatus SparkWeightdClientKvPoolDrop(SparkWeightdClient *client, const char *label,
    SparkWeightdKvPoolDropResult *result, uint64_t timeout_nanoseconds);

typedef struct SparkWeightdWorkingSetResult {
	SparkStatus status;
	uint64_t arena_generation;
	uint64_t lease_identifier;
	uint64_t resident_bytes;
} SparkWeightdWorkingSetResult;

SparkStatus SparkWeightdClientAcquire(SparkWeightdClient *client,uint64_t arena_generation,
    const SparkWeightdExpertKey *keys,uint32_t count,SparkWeightdWorkingSetResult *result,uint64_t timeout_nanoseconds);
SparkStatus SparkWeightdClientRelease(SparkWeightdClient *client,uint64_t arena_generation,uint64_t lease_identifier,
    SparkWeightdWorkingSetResult *result,uint64_t timeout_nanoseconds);

typedef struct SparkWeightdExportBatch {
    SparkStatus status;
    uint64_t arena_generation;
    uint64_t chunk_bytes;
    uint32_t chunk_count;
    uint32_t batch_offset;
    uint32_t batch_count;
    uint32_t reserved0;
    int32_t fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
    uint64_t lease_identifier;
    uint32_t lease_chunk_count;
    uint32_t chunk_indices[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
} SparkWeightdExportBatch;

SparkStatus SparkWeightdClientExportLeaseBatch(SparkWeightdClient *client,uint64_t arena_generation,
    uint64_t lease_identifier,uint32_t batch_offset,SparkWeightdExportBatch *batch,uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientExportBatch(SparkWeightdClient *client, uint64_t arena_generation,
    uint32_t batch_offset, SparkWeightdExportBatch *batch, uint64_t timeout_nanoseconds);

typedef struct SparkWeightdSlotBatch {
    SparkStatus status;
    uint64_t chunk_bytes;
    uint32_t slot_count;
    uint32_t slot_offset;
    uint32_t batch_count;
    int32_t fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
} SparkWeightdSlotBatch;

SparkStatus SparkWeightdClientSlotExportBatch(SparkWeightdClient *client,uint64_t arena_generation,uint32_t slot_offset,
    SparkWeightdSlotBatch *batch,uint64_t timeout_nanoseconds);

typedef struct SparkWeightdLeaseSlotBatch {
    SparkStatus status;
    uint32_t lease_chunk_count;
    uint32_t batch_offset;
    uint32_t batch_count;
    uint32_t chunk_indices[SPARK_WEIGHTD_LEASE_SLOTS_BATCH_MAX];
    uint32_t slot_indices[SPARK_WEIGHTD_LEASE_SLOTS_BATCH_MAX];
} SparkWeightdLeaseSlotBatch;

SparkStatus SparkWeightdClientLeaseSlotsBatch(SparkWeightdClient *client,uint64_t arena_generation,
    uint64_t lease_identifier,uint32_t batch_offset,SparkWeightdLeaseSlotBatch *batch,uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientDetach(SparkWeightdClient *client, uint64_t arena_generation,
    SparkWeightdDetachResult *result, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientEpochExport(SparkWeightdClient *client, uint64_t arena_generation,
    int32_t *fd_out, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdMeshLaneConfigure(uint32_t lane, const SparkWeightdMeshTopology *topology);
SparkStatus SparkWeightdMeshSetActivity(uint32_t lane,uint32_t active);

SparkStatus SparkWeightdClientMeshMap(SparkWeightdClient *client, void **mapping,uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientMeshStagingMap(SparkWeightdClient *client, void **mapping,uint64_t timeout_nanoseconds);

typedef struct SparkWeightdKvPoolRequest {
    uint8_t key[SPARK_WEIGHTD_KV_POOL_KEY_BYTES];
    uint64_t device_bytes;
    uint64_t minimum_bytes;
    uint64_t chunk_bytes;
    uint64_t metadata_bytes;
    const char *label;
    void *device_base;
    uint64_t reservation_bytes;
} SparkWeightdKvPoolRequest;

typedef struct SparkWeightdKvPoolGrant {
    uint64_t pool_generation;
    uint64_t chunk_bytes;
    uint64_t device_bytes;
    uint64_t metadata_bytes;
    uint64_t kv_reserve_bytes;
    uint64_t kv_committed_bytes;
    uint32_t chunk_capacity;
    uint32_t chunk_count;
    uint32_t reattached;
    int32_t metadata_fd;
} SparkWeightdKvPoolGrant;

typedef struct SparkWeightdKvSharedRequest {
    uint8_t key[SPARK_WEIGHTD_KV_POOL_KEY_BYTES];
    uint8_t layout_sha256[32];
    uint64_t chunk_bytes;
    uint64_t page_bytes;
    uint32_t alignment_pages;
    const char *label;
} SparkWeightdKvSharedRequest;

typedef struct SparkWeightdKvSharedGrant {
    uint64_t pool_generation;
    uint64_t chunk_bytes;
    uint64_t device_bytes;
    uint64_t metadata_bytes;
    uint32_t chunk_count;
    uint32_t holder;
    uint32_t created;
    uint32_t slot_count;
    int32_t metadata_fd;
} SparkWeightdKvSharedGrant;

typedef struct SparkWeightdKvPoolState {
    uint32_t chunk_count;
    uint32_t chunk_capacity;
    uint32_t wanted_chunks;
    uint32_t reserved0;
    uint64_t reclaim_wanted_bytes;
    uint64_t kv_reserve_bytes;
    uint64_t kv_committed_bytes;
} SparkWeightdKvPoolState;

SparkStatus SparkWeightdClientKvPoolAttach(SparkWeightdClient *client,
    const SparkWeightdKvPoolRequest *request,SparkWeightdKvPoolGrant *grant, uint64_t timeout_nanoseconds);
SparkStatus SparkWeightdClientKvPoolExport(SparkWeightdClient *client,uint64_t pool_generation,
    uint32_t first_chunk,uint32_t chunk_count,int32_t *fds,uint64_t timeout_nanoseconds);
SparkStatus SparkWeightdClientKvPoolResize(SparkWeightdClient *client,uint64_t pool_generation,
    uint32_t target_chunks,SparkWeightdKvPoolState *state,uint64_t timeout_nanoseconds);
SparkStatus SparkWeightdClientKvPoolStatus(SparkWeightdClient *client,uint64_t pool_generation,
    SparkWeightdKvPoolState *state,uint64_t timeout_nanoseconds);
SparkStatus SparkWeightdClientKvSharedAttach(SparkWeightdClient *client,
    const SparkWeightdKvSharedRequest *request,SparkWeightdKvSharedGrant *grant, uint64_t timeout_nanoseconds);
uint64_t SparkWeightdServerKvCommittedBytes(const SparkWeightdServer *server);
SparkStatus SparkWeightdMemInfoRead(const char *path,uint64_t *total_bytes,uint64_t *available_bytes);
uint64_t SparkWeightdKvMemoryMargin(uint64_t total_bytes);
SparkStatus SparkWeightdNodeMemoryAdmit(const char *meminfo_path,uint64_t bytes,const char *what,const char *model);
SparkStatus SparkWeightdNodeMemoryLock(const char *lock_path,int32_t *lock_fd);
void SparkWeightdNodeMemoryUnlock(int32_t lock_fd);
uint64_t SparkWeightdServerKvMarginBytes(const SparkWeightdServer *server);
uint32_t SparkWeightdServerKvPoolCount(const SparkWeightdServer *server);
uint32_t SparkWeightdServerExpireKv(SparkWeightdServer *server,uint64_t now_ns);

SparkStatus SparkWeightdClientLaneAcquire(SparkWeightdClient *client, uint32_t requested_lane,
    const SparkWeightdMeshTopology *topology, uint32_t *lane_out, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientLaneBind(SparkWeightdClient *owner, SparkWeightdClient *peer,uint32_t band,
    const SparkWeightdMeshTopology *topology,uint32_t *lane_out);
SparkStatus SparkWeightdClientLaneUnbind(SparkWeightdClient *owner,uint32_t band);

SparkStatus SparkWeightdClientEvict(SparkWeightdClient *client, uint32_t target_lane,
    uint32_t *released_leases_out, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientReclaim(SparkWeightdClient *client, SparkWeightdReclaimResult *result,
    uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientAttachLazyShared(SparkWeightdClient *client, const SparkWeightdLazyAttachRequest *request,
    SparkWeightdLazyAttachResult *result, uint64_t timeout_nanoseconds);

typedef struct SparkWeightdHoldResult {
    SparkStatus status;
    uint64_t held_bytes;
    uint64_t allocation_bytes;
    uint64_t generation;
    uint64_t load_ns;
    uint32_t first_hold;
    uint32_t held_count;
    int32_t fd;
} SparkWeightdHoldResult;

SparkStatus SparkWeightdClientHold(SparkWeightdClient *client, const SparkWeightdIdentity *identity,
    const char *pack_path, SparkWeightdHoldResult *result, uint64_t timeout_nanoseconds);

SparkStatus SparkWeightdClientReclaimPack(SparkWeightdClient *client, const char *pack_sha256,
    SparkWeightdReclaimResult *result, uint64_t timeout_nanoseconds);

void SparkWeightdClientClose(SparkWeightdClient *client);

#ifdef __cplusplus
}
#endif
