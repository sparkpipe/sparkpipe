#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif

#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_io.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_weightd_worker.h"
#include "sparkpipe/spark_weightd_pacer.h"
#include "sparkpipe/spark_weightd_spine.h"
#include "sparkpipe/spark_weightd_direct.h"
#include "sparkpipe/spark_weightd_receipt.h"
#include "sparkpipe/spark_kv_shared_index.h"
#include "sparkpipe/spark_kv_snapshot.h"
#include <stdatomic.h>

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include "sparkpipe/spark_gpu.h"

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#ifndef POLLRDHUP
#define POLLRDHUP 0
#endif

extern uint32_t SparkWeightdMeshReady(void);
extern uint64_t SparkWeightdMeshBufferAddress(void);
extern uint32_t SparkWeightdMeshBufferLkey(void);
extern int SparkWeightdMeshBufferFd(void);
extern int SparkWeightdMeshStagingFd(void);
extern void SparkWeightdMeshPoll(void);
extern SparkStatus SparkWeightdMeshPostWrite(uint32_t peer,
    uint64_t local_addr, uint32_t lkey, uint32_t length,
    uint64_t remote_offset);
extern uint32_t SparkWeightdMeshBroadcast(uint32_t peer_mask,
    uint64_t source_offset, uint32_t length, uint64_t remote_offset,
    uint64_t seq_value, uint64_t seq_remote_offset);

__attribute__((weak)) uint32_t SparkWeightdMeshReady(void) { return 0u; }
__attribute__((weak)) uint64_t SparkWeightdMeshBufferAddress(void) { return 0ull; }
__attribute__((weak)) uint32_t SparkWeightdMeshBufferLkey(void) { return 0u; }
__attribute__((weak)) int SparkWeightdMeshBufferFd(void) { return -1; }
__attribute__((weak)) int SparkWeightdMeshStagingFd(void) { return -1; }

__attribute__((weak)) void SparkWeightdMeshPoll(void) { }
__attribute__((weak)) SparkStatus SparkWeightdMeshStatusFill(SparkWeightdIpcMeshStatusResult *result)
{
    (void)result;
    return SPARK_STATUS_UNSUPPORTED;
}
__attribute__((weak)) SparkStatus SparkWeightdMeshLaneConfigure(uint32_t lane,
    const SparkWeightdMeshTopology *topology)
{
    (void)lane; (void)topology;
    return SPARK_STATUS_UNSUPPORTED;
}
__attribute__((weak)) SparkStatus SparkWeightdMeshSetActivity(uint32_t lane,uint32_t active)
{
    (void)lane; (void)active;
    return SPARK_STATUS_UNSUPPORTED;
}
__attribute__((weak)) SparkStatus SparkWeightdMeshPostWrite(uint32_t peer,
    uint64_t local_addr, uint32_t lkey, uint32_t length,
    uint64_t remote_offset)
{
    (void)peer;(void)local_addr;(void)lkey;(void)length;(void)remote_offset;
    return SPARK_STATUS_UNSUPPORTED;
}
__attribute__((weak)) uint32_t SparkWeightdMeshBroadcast(uint32_t peer_mask,
    uint64_t source_offset, uint32_t length, uint64_t remote_offset,
    uint64_t seq_value, uint64_t seq_remote_offset)
{
    (void)peer_mask;(void)source_offset;(void)length;(void)remote_offset;
    (void)seq_value;(void)seq_remote_offset;
    return 0u;
}

#include "sparkpipe/spark_weightd_device.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_ck128.h"
#define SPARK_WEIGHTD_LOAD_WORKERS 4u
#define SPARK_WEIGHTD_LOAD_WORKER_MIN_BYTES (512ull * 1024ull * 1024ull)

#define SPARK_WEIGHTD_LOAD_CHUNK_BYTES (64ull * 1024ull * 1024ull)

#define SPARK_WEIGHTD_VMM_CHUNK_BYTES (64ull * 1024ull * 1024ull)

typedef struct SparkWeightdExpertEntry
{
    uint64_t last_use_ns;
    uint32_t layer;
    uint32_t expert;
    uint32_t present;
} SparkWeightdExpertEntry;

_Static_assert(sizeof(SparkWeightdExpertEntry) + sizeof(((SparkWeightdLeaseTable *)0)->pins[0]) <= SPARK_WEIGHTD_MANIFEST_GROUP_STATE_BYTES_MAX,
    "per-group daemon state (expert entry and lease pin) must fit the manifest table budget");
_Static_assert((uint64_t)SPARK_WEIGHTD_ARENA_COUNT_MAX * SPARK_WEIGHTD_MANIFEST_TABLE_BYTES_MAX <= SPARK_WEIGHTD_MANIFEST_DAEMON_BYTES_MAX,
    "every arena slot holding a maximal manifest must fit the daemon manifest budget");

typedef struct SparkWeightdArena
{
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
    SparkWeightdDirect *direct[SPARK_WEIGHTD_LOAD_WORKERS];
    uint64_t *recorded_keys;
    uint8_t *recorded_groups;
    uint32_t recorded_count;
    uint32_t recorded_capacity;
} SparkWeightdArena;

#define SPARK_WEIGHTD_ARENA_STAGING_BYTES (4ull * 1024ull * 1024ull)
#define SPARK_WEIGHTD_DIRECT_BLOCK_BYTES (8ull * 1024ull * 1024ull)
#define SPARK_WEIGHTD_DIRECT_READERS 4u

static SparkStatus SparkWeightdLoadRecordedWorkingSet(SparkWeightdArena *arena);

typedef struct SparkWeightdAttachRef
{
    uint64_t arena_generation;
    uint32_t arena_slot;
    uint32_t reserved0;
} SparkWeightdAttachRef;

typedef enum SparkWeightdConnectionState
{
    SPARK_WEIGHTD_CONNECTION_OPEN = 0,
    SPARK_WEIGHTD_CONNECTION_CLOSED = 1
} SparkWeightdConnectionState;

typedef struct SparkWeightdConnection
{
    int fd;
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
    int response_fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
    uint32_t lane_mask;
    uint32_t kv_pool_count;
    SparkWeightdAttachRef attaches[SPARK_WEIGHTD_ATTACHES_PER_CONNECTION_MAX];
} SparkWeightdConnection;

typedef struct SparkWeightdKvPool
{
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
    int metadata_fd;
    void **chunk_handles;
    char label[SPARK_WEIGHTD_KV_POOL_LABEL_BYTES];
    uint32_t shared;
    uint64_t holder_mask;
    uint32_t holder_connection[SPARK_KV_SHARED_INDEX_HOLDERS_MAX];
    void *metadata_map;
} SparkWeightdKvPool;

typedef struct SparkWeightdHeldPack
{
    SparkWeightdIdentity identity;
    uint64_t generation;
    uint64_t load_ns;
    uint64_t allocation_bytes;
    SparkDeviceMemoryHandle memory;
} SparkWeightdHeldPack;

struct SparkWeightdServer
{
    SparkWeightdServerConfig config;
    char socket_path[SPARK_WEIGHTD_SOCKET_PATH_BYTES];
    int listen_fd;
    int dispatch_notify[2];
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
    SparkWeightdHeldPack held_packs[SPARK_WEIGHTD_HELD_PACK_COUNT_MAX];
    uint32_t held_pack_count;
    uint64_t held_pack_bytes;
    uint64_t next_held_generation;
};

struct SparkWeightdClient
{
    atomic_int fd;
    uint64_t next_request_id;
    uint64_t daemon_generation;
    uint32_t lane;
    atomic_uint lane_bands;
    SparkWeightdMeshTopology topology;
};

uint32_t SparkWeightdClientAlive(const SparkWeightdClient *client)
{
    struct pollfd pfd;
    char probe;
    ssize_t got;
    if ( client == 0 || client->fd < 0 )
        return(0u);
    memset(&pfd,0,sizeof(pfd));
    pfd.fd = client->fd;
    pfd.events = POLLIN | POLLHUP | POLLERR | POLLRDHUP;
    if ( poll(&pfd,1,0) < 0 )
        return(0u);
    if ( (pfd.revents & (POLLHUP | POLLERR | POLLRDHUP)) != 0 )
        return(0u);
    if ( (pfd.revents & POLLIN) != 0 )
    {
        got = recv(client->fd,&probe,1u,MSG_PEEK | MSG_DONTWAIT);
        if ( got == 0 )
            return(0u);
    }
    return(1u);
}

#define SPARK_WEIGHTD_SERVING_LINGER_NS UINT64_C(1000000000)

static uint64_t SparkWeightdPacerNow(void *context)
{
    (void)context;
    return SparkMonotonicNs();
}

static void SparkWeightdPacerSleepNs(void *context, uint64_t nanoseconds)
{
    struct timespec pause;
    (void)context;
    pause.tv_sec = (time_t)(nanoseconds / 1000000000ull);
    pause.tv_nsec = (long)(nanoseconds % 1000000000ull);
    while (nanosleep(&pause, &pause) != 0 && errno == EINTR)
        ;
}

static uint64_t SparkWeightdConnectionPeerPid(int fd)
{
#if defined(__linux__)
    struct ucred credentials;
    socklen_t length = sizeof(credentials);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &credentials, &length) == 0 && credentials.pid > 0)
        return (uint64_t)credentials.pid;
#elif defined(__APPLE__)
    pid_t pid = 0;
    socklen_t length = sizeof(pid);
    if (getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &length) == 0 && pid > 0)
        return (uint64_t)pid;
#endif
    return 0u;
}

static uint32_t SparkWeightdServerServingOther(SparkWeightdServer *server)
{
    uint64_t now = SparkMonotonicNs();
    uint64_t requester = 0u;
    uint32_t index;
    if (server->dispatch_connection < SPARK_WEIGHTD_CONNECTION_COUNT_MAX)
        requester = server->connections[server->dispatch_connection].peer_pid;
    for (index = 0u; index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; index++)
        if (index != server->dispatch_connection &&
            (requester == 0u || server->connections[index].peer_pid != requester) &&
            atomic_load_explicit(&server->connections[index].serving_until_ns, memory_order_acquire) > now)
            return 1u;
    return 0u;
}

static SparkStatus SparkWeightdServerPace(SparkWeightdServer *server, uint64_t bytes)
{
    SparkStatus status;
    if (server == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    status = SparkWeightdPacerTake(&server->pacer, bytes, SparkWeightdServerServingOther(server));
    if (status == SPARK_STATUS_CAPACITY_EXCEEDED)
        fprintf(stderr, "weightd load refused: another lane is serving and weightd runs without --load-pace-bytes-per-second, so the load would compete unbounded (refused=%llu)\n",
            (unsigned long long)server->pacer.refused_count);
    return status;
}

static SparkStatus SparkWeightdStringBounded(const char *text, uint32_t capacity)
{
    uint32_t index;
    for (index = 0u; index < capacity; index++)
    {
        if (text[index] == '\0')
        {
            return SPARK_STATUS_OK;
        }
    }
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}


SparkStatus SparkWeightdManifestIdentity(const SparkWeightdManifest *manifest,uint8_t digest[32])
{
	SparkSha256Context hash;
	const SparkWeightdRange *range;
	uint8_t record[48] = {0};
	uint32_t i,j,values[4];
	if ( manifest == 0 || digest == 0 || manifest->ranges == 0 )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	SparkSha256Initialize(&hash);
	for (i=0u; i<manifest->range_count; i++)
	{
		range = &manifest->ranges[i];
		values[0] = range->layer;
		values[1] = range->expert;
		values[2] = range->kind;
		values[3] = SPARK_WEIGHTD_RANGE_MANIFEST_VERSION;
		for (j=0u; j<16u; j++)
			record[j] = (uint8_t)(values[j / 4u] >> ((j % 4u) * 8u));
		for (j=0u; j<8u; j++)
		{
			record[16u + j] = (uint8_t)(range->offset >> (j * 8u));
			record[24u + j] = (uint8_t)(range->bytes >> (j * 8u));
		}
		memcpy(record + 32u,range->digest,16u);
		SparkSha256Update(&hash,record,sizeof(record));
	}
	SparkSha256Finalize(&hash,digest);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdIdentityPrepare(SparkWeightdIdentity *identity)
{
    uint32_t index;
    size_t model_bytes;
    size_t revision_bytes;

    if (identity == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (identity->abi_version == 0u || identity->arena_bytes == 0ull)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (SparkWeightdStringBounded(identity->model, SPARK_WEIGHTD_ID_BYTES) !=
        SPARK_STATUS_OK)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (SparkWeightdStringBounded(identity->revision,
            SPARK_WEIGHTD_REVISION_BYTES) != SPARK_STATUS_OK)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (!SparkSha256HexIsValid(identity->pack_sha256))
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    model_bytes = strlen(identity->model) + 1u;
    revision_bytes = strlen(identity->revision) + 1u;
    identity->reserved0 = 0u;
    identity->reserved1 = 0u;
    memset(identity->reserved_tail, 0, sizeof(identity->reserved_tail));
    for (index = (uint32_t)model_bytes; index < SPARK_WEIGHTD_ID_BYTES; index++)
    {
        identity->model[index] = '\0';
    }
    for (index = (uint32_t)revision_bytes;
        index < SPARK_WEIGHTD_REVISION_BYTES; index++)
    {
        identity->revision[index] = '\0';
    }
    return SPARK_STATUS_OK;
}

bool SparkWeightdIdentityEqual(const SparkWeightdIdentity *left,
    const SparkWeightdIdentity *right)
{
    if (left == 0 || right == 0)
    {
        return false;
    }
    return memcmp(left, right, sizeof(*left)) == 0;
}


static uint32_t SparkWeightdKindBodyBytes(uint32_t kind)
{
    switch (kind)
    {
        case SPARK_WEIGHTD_IPC_KIND_MESH_MAP:
        case SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP:
            return 0u;
        case SPARK_WEIGHTD_IPC_KIND_MESH_MAP_RESULT:
            return sizeof(SparkWeightdIpcMeshMapResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP_RESULT:
            return sizeof(SparkWeightdIpcMeshStagingMapResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_MESH_STATUS:
            return sizeof(SparkWeightdIpcMeshStatus) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_MESH_STATUS_RESULT:
            return sizeof(SparkWeightdIpcMeshStatusResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_ATTACH:
            return sizeof(SparkWeightdIpcKvPoolAttach) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_ATTACH_RESULT:
            return sizeof(SparkWeightdIpcKvPoolAttachResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_RESIZE:
            return sizeof(SparkWeightdIpcKvPoolResize) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_RESIZE_RESULT:
            return sizeof(SparkWeightdIpcKvPoolResizeResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_EXPORT:
            return sizeof(SparkWeightdIpcKvPoolExport) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_EXPORT_RESULT:
            return sizeof(SparkWeightdIpcKvPoolExportResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_STATUS:
            return sizeof(SparkWeightdIpcKvPoolStatus) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_STATUS_RESULT:
            return sizeof(SparkWeightdIpcKvPoolStatusResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_SHARED_ATTACH:
            return sizeof(SparkWeightdIpcKvSharedAttach) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_SHARED_ATTACH_RESULT:
            return sizeof(SparkWeightdIpcKvSharedAttachResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY:
            return sizeof(SparkWeightdIpcMeshActivity) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY_RESULT:
            return sizeof(SparkWeightdIpcMeshActivityResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_MESH_WRITE:
            return sizeof(SparkWeightdIpcMeshWrite) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_MESH_WRITE_RESULT:
            return sizeof(SparkWeightdIpcMeshWriteResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST:
            return sizeof(SparkWeightdIpcMeshBroadcast) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST_RESULT:
            return sizeof(SparkWeightdIpcMeshBroadcastResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_SLOT_EXPORT:
            return sizeof(SparkWeightdIpcSlotExport) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_SLOT_EXPORT_RESULT:
            return sizeof(SparkWeightdIpcSlotExportResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_LEASE_SLOTS:
            return sizeof(SparkWeightdIpcLeaseSlots) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_LEASE_SLOTS_RESULT:
            return sizeof(SparkWeightdIpcLeaseSlotsResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE:
            return sizeof(SparkWeightdIpcExportLease) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE_RESULT:
            return sizeof(SparkWeightdIpcExportLeaseResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_EPOCH_EXPORT:
            return sizeof(SparkWeightdIpcEpochExport) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_LANE_ACQUIRE:
            return sizeof(SparkWeightdIpcLaneAcquire) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_LANE_ACQUIRE_RESULT:
            return sizeof(SparkWeightdIpcLaneAcquireResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_EVICT:
            return SPARK_WEIGHTD_IPC_EVICT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_RESIDENCY:
            return sizeof(SparkWeightdIpcResidency) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_DROP:
            return sizeof(SparkWeightdIpcKvPoolDrop) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_DROP_RESULT:
            return sizeof(SparkWeightdIpcKvPoolDropResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_RESIDENCY_RESULT:
            return sizeof(SparkWeightdIpcResidencyResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_HOLD:
            return SPARK_WEIGHTD_IPC_HOLD_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_HOLD_RESULT:
            return SPARK_WEIGHTD_IPC_HOLD_RESULT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_EVICT_RESULT:
            return SPARK_WEIGHTD_IPC_EVICT_RESULT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_EPOCH_EXPORT_RESULT:
            return sizeof(SparkWeightdIpcEpochExportResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_ACQUIRE:
            return sizeof(SparkWeightdIpcAcquire) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_ACQUIRE_RESULT:
        case SPARK_WEIGHTD_IPC_KIND_RELEASE_RESULT:
            return sizeof(SparkWeightdIpcAcquireResult) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_RELEASE:
            return sizeof(SparkWeightdIpcRelease) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_HELLO:
            return SPARK_WEIGHTD_IPC_HELLO_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_HELLO_ACK:
            return SPARK_WEIGHTD_IPC_HELLO_ACK_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_ATTACH:
            return SPARK_WEIGHTD_IPC_ATTACH_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_RESULT:
            return SPARK_WEIGHTD_IPC_ATTACH_RESULT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_DETACH:
            return SPARK_WEIGHTD_IPC_DETACH_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_DETACH_RESULT:
            return SPARK_WEIGHTD_IPC_DETACH_RESULT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM:
            return SPARK_WEIGHTD_IPC_RECLAIM_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM_RESULT:
            return SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM_PACK:
            return SPARK_WEIGHTD_IPC_RECLAIM_PACK_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM_PACK_RESULT:
            return SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_EXPORT:
            return SPARK_WEIGHTD_IPC_EXPORT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_EXPORT_RESULT:
            return SPARK_WEIGHTD_IPC_EXPORT_RESULT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY:
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED:
            return SPARK_WEIGHTD_IPC_ATTACH_LAZY_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_RESULT:
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED_RESULT:
            return SPARK_WEIGHTD_IPC_ATTACH_LAZY_RESULT_BYTES -
                SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_ENSURE:
            return SPARK_WEIGHTD_IPC_ENSURE_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        case SPARK_WEIGHTD_IPC_KIND_ENSURE_RESULT:
            return SPARK_WEIGHTD_IPC_ENSURE_RESULT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
        default:
            return 0u;
    }
}

static uint32_t SparkWeightdKindResultKind(uint32_t kind)
{
    switch (kind)
    {
        case SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE:
            return SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_EPOCH_EXPORT:
            return SPARK_WEIGHTD_IPC_KIND_EPOCH_EXPORT_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_LANE_ACQUIRE:
            return SPARK_WEIGHTD_IPC_KIND_LANE_ACQUIRE_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_EVICT:
            return SPARK_WEIGHTD_IPC_KIND_EVICT_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_RESIDENCY:
            return SPARK_WEIGHTD_IPC_KIND_RESIDENCY_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_DROP:
            return SPARK_WEIGHTD_IPC_KIND_KV_POOL_DROP_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_HOLD:
            return SPARK_WEIGHTD_IPC_KIND_HOLD_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_ACQUIRE:
            return SPARK_WEIGHTD_IPC_KIND_ACQUIRE_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_RELEASE:
            return SPARK_WEIGHTD_IPC_KIND_RELEASE_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_HELLO:
            return SPARK_WEIGHTD_IPC_KIND_HELLO_ACK;
        case SPARK_WEIGHTD_IPC_KIND_ATTACH:
            return SPARK_WEIGHTD_IPC_KIND_ATTACH_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_DETACH:
            return SPARK_WEIGHTD_IPC_KIND_DETACH_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM:
            return SPARK_WEIGHTD_IPC_KIND_RECLAIM_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM_PACK:
            return SPARK_WEIGHTD_IPC_KIND_RECLAIM_PACK_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_EXPORT:
            return SPARK_WEIGHTD_IPC_KIND_EXPORT_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_MESH_MAP:
            return SPARK_WEIGHTD_IPC_KIND_MESH_MAP_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP:
            return SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_MESH_STATUS:
            return SPARK_WEIGHTD_IPC_KIND_MESH_STATUS_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_ATTACH:
            return SPARK_WEIGHTD_IPC_KIND_KV_POOL_ATTACH_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_RESIZE:
            return SPARK_WEIGHTD_IPC_KIND_KV_POOL_RESIZE_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_EXPORT:
            return SPARK_WEIGHTD_IPC_KIND_KV_POOL_EXPORT_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_STATUS:
            return SPARK_WEIGHTD_IPC_KIND_KV_POOL_STATUS_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_KV_SHARED_ATTACH:
            return SPARK_WEIGHTD_IPC_KIND_KV_SHARED_ATTACH_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_SLOT_EXPORT:
            return SPARK_WEIGHTD_IPC_KIND_SLOT_EXPORT_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_LEASE_SLOTS:
            return SPARK_WEIGHTD_IPC_KIND_LEASE_SLOTS_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY:
            return SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_MESH_WRITE:
            return SPARK_WEIGHTD_IPC_KIND_MESH_WRITE_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST:
            return SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY:
            return SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED:
            return SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED_RESULT;
        case SPARK_WEIGHTD_IPC_KIND_ENSURE:
            return SPARK_WEIGHTD_IPC_KIND_ENSURE_RESULT;
        default:
            return 0u;
    }
}

static void SparkWeightdBuildHeader(uint8_t *response,
    uint32_t kind,
    uint64_t request_id)
{
    SparkWeightdIpcHeader *header = (SparkWeightdIpcHeader *)response;
    header->magic = SPARK_WEIGHTD_IPC_MAGIC;
    header->abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    header->kind = kind;
    header->body_bytes = SparkWeightdKindBodyBytes(kind);
    header->request_id = request_id;
}

uint32_t SparkWeightdIpcAbiServed(uint32_t abi_version)
{
    return abi_version == SPARK_WEIGHTD_IPC_ABI_VERSION ? 1u : 0u;
}

SparkStatus SparkWeightdIpcValidateHeader(const SparkWeightdIpcHeader *header,
    uint32_t message_bytes,
    uint32_t expected_kind)
{
    return SparkWeightdIpcValidateHeaderVersion(header,message_bytes,expected_kind,SPARK_WEIGHTD_IPC_ABI_VERSION);
}

SparkStatus SparkWeightdIpcValidateHeaderVersion(const SparkWeightdIpcHeader *header,
    uint32_t message_bytes,
    uint32_t expected_kind,
    uint32_t abi_version)
{
    if (header == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (message_bytes < SPARK_WEIGHTD_IPC_HEADER_BYTES)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (header->magic != SPARK_WEIGHTD_IPC_MAGIC)
    {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    if (header->abi_version != abi_version ||
        SparkWeightdIpcAbiServed(abi_version) == 0u)
    {
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if (header->kind != expected_kind)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (header->body_bytes != SparkWeightdKindBodyBytes(expected_kind))
    {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    if (message_bytes != SPARK_WEIGHTD_IPC_HEADER_BYTES + header->body_bytes)
    {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdStatusFromWire(uint32_t wire_status)
{
    if (wire_status > (uint32_t)SPARK_STATUS_MAXIMUM)
    {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return (SparkStatus)wire_status;
}

static uint32_t SparkWeightdConnectionLane(
    const SparkWeightdConnection *connection)
{
    uint32_t lane;
    if (connection->lane_mask == 0u ||
        (connection->lane_mask & (connection->lane_mask - 1u)) != 0u)
    {
        return SPARK_WEIGHTD_LANE_NONE;
    }
    for (lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++)
    {
        if ((connection->lane_mask & (uint16_t)(1u << lane)) != 0u)
        {
            return lane;
        }
    }
    return SPARK_WEIGHTD_LANE_NONE;
}



static uint64_t SparkWeightdVmmRoundUp(uint64_t value, uint64_t multiple)
{
    return (value + multiple - 1ull) / multiple * multiple;
}

static void SparkWeightdVmmRelease(SparkWeightdArena *arena)
{
    SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)arena->device_base;
    uint32_t index;
    if (base != 0)
    {
        if (arena->pool_export_handle != 0)
        {
            (void)SparkDeviceMemoryUnmap(base,
                arena->chunk_bytes * arena->chunk_count);
        }
        else
        {
            for (index = 0u; index < arena->chunk_count; index++)
            {
                if (arena->chunk_handles != 0 && arena->chunk_handles[index] != 0)
                {
                    (void)SparkDeviceMemoryUnmap(base + (SparkDeviceAddress)index * arena->chunk_bytes,
                        arena->chunk_bytes);
                }
            }
        }
    }
    if (base != 0 && arena->epoch_device != 0)
    {
        (void)SparkDeviceMemoryUnmap(
            (SparkDeviceAddress)(uintptr_t)arena->epoch_device,
            arena->chunk_bytes);
    }
    if (arena->epoch_handle != 0)
    {
        (void)SparkDeviceMemoryRelease(
            SparkWeightdMemoryOf(arena->epoch_handle));
        arena->epoch_handle = 0;
    }
    {
        void *pool = arena->pool_export_handle;
        if (pool != 0)
            (void)SparkDeviceMemoryRelease(SparkWeightdMemoryOf(pool));
        arena->pool_export_handle = 0;
        if (arena->slot_handles != 0)
        {
            for (index = 0u; index < arena->slot_count; index++)
                if (arena->slot_handles[index] != 0)
                    (void)SparkDeviceMemoryRelease(SparkWeightdMemoryOf(arena->slot_handles[index]));
            free(arena->slot_handles);
            free(arena->chunk_slots);
            free(arena->free_slots);
            arena->slot_handles = 0;
            arena->chunk_slots = 0;
            arena->free_slots = 0;
            arena->slot_count = 0u;
            arena->live_slot_count = 0u;
            arena->free_slot_count = 0u;
            free(arena->chunk_handles);
        }
        else if (arena->chunk_handles != 0)
        {
            for (index = 0u; index < arena->chunk_count; index++)
            {
                if (arena->chunk_handles[index] != 0 &&
                    arena->chunk_handles[index] != pool)
                {
                    (void)SparkDeviceMemoryRelease(
                        SparkWeightdMemoryOf(arena->chunk_handles[index]));
                }
            }
            free(arena->chunk_handles);
        }
    }
    free(arena->chunk_refs);
    free(arena->staging);
    for (uint32_t worker = 0u; worker < SPARK_WEIGHTD_LOAD_WORKERS; worker++)
    {
        SparkWeightdDirectDestroy(arena->direct[worker]);
        arena->direct[worker] = 0;
    }
    free(arena->recorded_keys);
    arena->recorded_keys = 0;
    free(arena->recorded_groups);
    arena->recorded_groups = 0;
    arena->recorded_count = 0u;
    arena->recorded_capacity = 0u;
    arena->staging = 0;
    if (base != 0)
    {
        (void)SparkDeviceAddressRelease(base, arena->virtual_bytes);
    }
    arena->chunk_handles = 0;
    arena->chunk_refs = 0;
    arena->chunk_count = 0u;
    arena->device_base = 0;
    arena->virtual_bytes = 0ull;
    arena->chunk_bytes = 0ull;
    arena->epoch_device = 0;
}

static SparkStatus SparkWeightdVmmReserveChunks(uint64_t arena_bytes,
    SparkWeightdArena *arena)
{
    SparkDeviceAddress base = 0;
    uint64_t granularity = 0;
    uint64_t chunk_bytes;
    uint32_t chunk_count;

    if (SparkWeightdDeviceOpen() != SPARK_STATUS_OK ||
        SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_RECOMMENDED,
            &granularity) != SPARK_STATUS_OK ||
        granularity == 0u)
    {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    chunk_bytes = SparkWeightdVmmRoundUp(
        (uint64_t)granularity < SPARK_WEIGHTD_VMM_CHUNK_BYTES
            ? SPARK_WEIGHTD_VMM_CHUNK_BYTES
            : (uint64_t)granularity,
        (uint64_t)granularity);
    chunk_count = (uint32_t)((arena_bytes + chunk_bytes - 1ull) / chunk_bytes);

    arena->chunk_handles = (void **)calloc(chunk_count, sizeof(void *));
    arena->chunk_refs = (uint32_t *)calloc(chunk_count, sizeof(uint32_t));
    if (arena->chunk_handles == 0 || arena->chunk_refs == 0)
    {
        free(arena->chunk_handles);
        free(arena->chunk_refs);
        arena->chunk_handles = 0;
        arena->chunk_refs = 0;
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (SparkDeviceAddressReserve(&base,
            chunk_count * chunk_bytes, "weightd arena") != SPARK_STATUS_OK)
    {
        free(arena->chunk_handles);
        free(arena->chunk_refs);
        arena->chunk_handles = 0;
        arena->chunk_refs = 0;
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    arena->device_base = (void *)(uintptr_t)base;
    arena->virtual_bytes = chunk_count * chunk_bytes;
    arena->chunk_bytes = chunk_bytes;
    arena->chunk_count = chunk_count;
    arena->staging = (uint8_t *)malloc(SPARK_WEIGHTD_ARENA_STAGING_BYTES);
    if (arena->staging == 0)
    {
        SparkWeightdVmmRelease(arena);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdVmmEnsureRange(SparkWeightdArena *arena,
    uint64_t offset, uint64_t bytes)
{
    SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)arena->device_base;
    uint32_t first, last, index;

    if (bytes == 0u)
        return SPARK_STATUS_OK;
    first = (uint32_t)(offset / arena->chunk_bytes);
    last = (uint32_t)((offset + bytes - 1ull) / arena->chunk_bytes);
    for (index = first; index <= last && index < arena->chunk_count; index++)
    {
        SparkDeviceMemoryHandle handle = 0u;
        if (arena->chunk_handles[index] != 0)
            continue;
        if (SparkDeviceMemoryCreate(&handle, arena->chunk_bytes, "weightd arena") !=
            SPARK_STATUS_OK)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        if (SparkDeviceMemoryMap(base + (SparkDeviceAddress)index * arena->chunk_bytes,
                arena->chunk_bytes, handle, 0u, SPARK_WEIGHTD_DEVICE_READ_WRITE) !=
            SPARK_STATUS_OK)
        {
            (void)SparkDeviceMemoryRelease(handle);
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        arena->chunk_handles[index] = (void *)(uintptr_t)handle;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdVmmReserve(uint64_t arena_bytes,
    SparkWeightdArena *arena)
{
    uint64_t granularity = 0;
    uint64_t chunk_bytes;
    uint32_t chunk_count;
    SparkDeviceAddress base = 0;

    if (SparkWeightdDeviceOpen() != SPARK_STATUS_OK ||
        SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_MINIMUM,
            &granularity) != SPARK_STATUS_OK ||
        granularity == 0u)
    {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    chunk_bytes = (uint64_t)granularity < SPARK_WEIGHTD_EXPERT_CHUNK_BYTES
        ? SPARK_WEIGHTD_EXPERT_CHUNK_BYTES
        : (uint64_t)granularity;
    chunk_count = (uint32_t)((arena_bytes + chunk_bytes - 1ull) / chunk_bytes);
    arena->chunk_handles = (void **)calloc(chunk_count, sizeof(void *));
    arena->chunk_refs = (uint32_t *)calloc(chunk_count, sizeof(uint32_t));
    if (arena->chunk_handles == 0 || arena->chunk_refs == 0)
    {
        free(arena->chunk_handles);
        free(arena->chunk_refs);
        arena->chunk_handles = 0;
        arena->chunk_refs = 0;
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    {
        SparkDeviceMemoryHandle epoch = 0u;
        SparkStatus reserved = SparkDeviceAddressReserve(&base,
            (chunk_count + 1ull) * chunk_bytes, "weightd arena");
        if (reserved == SPARK_STATUS_OK)
            reserved = SparkDeviceMemoryCreate(&epoch,chunk_bytes,"weightd epoch");
        arena->epoch_handle = (void *)(uintptr_t)epoch;
        if (reserved == SPARK_STATUS_OK)
            reserved = SparkDeviceMemoryMap(base + (SparkDeviceAddress)chunk_count * chunk_bytes,
                chunk_bytes,epoch,0u,SPARK_WEIGHTD_DEVICE_READ_WRITE);
        if (reserved != SPARK_STATUS_OK)
        {
            if ( base != 0 )
                (void)SparkDeviceAddressRelease(base,
                    (chunk_count + 1ull) * chunk_bytes);
            if ( arena->epoch_handle != 0 )
            {
                (void)SparkDeviceMemoryRelease(SparkWeightdMemoryOf(
                    arena->epoch_handle));
                arena->epoch_handle = 0;
            }
            free(arena->chunk_handles);
            free(arena->chunk_refs);
            arena->chunk_handles = 0;
            arena->chunk_refs = 0;
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        arena->epoch_device = (void *)(uintptr_t)
            (base + (SparkDeviceAddress)chunk_count * chunk_bytes);
        arena->epoch = 0ull;
    }
    arena->device_base = (void *)(uintptr_t)base;
    arena->virtual_bytes = chunk_count * chunk_bytes;
    arena->chunk_bytes = chunk_bytes;
    arena->chunk_count = chunk_count;
    arena->staging = (uint8_t *)malloc(SPARK_WEIGHTD_ARENA_STAGING_BYTES);
    if (arena->staging == 0)
    {
        SparkWeightdVmmRelease(arena);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}


static SparkWeightdArena *SparkWeightdServerFindArena(SparkWeightdServer *server,
    const SparkWeightdIdentity *identity)
{
    uint32_t index;
    for (index = 0u; index < server->arena_count; index++)
    {
        if (SparkWeightdIdentityEqual(&server->arenas[index].identity, identity))
        {
            return &server->arenas[index];
        }
    }
    return 0;
}

static uint32_t SparkWeightdArenaHasOwnerLeases(const SparkWeightdArena *arena,uint64_t owner)
{
	uint32_t i;
	if ( arena->leases == 0 )
		return(0u);
	for (i=0u; i<SPARK_WEIGHTD_LEASE_COUNT_MAX; i++)
		if ( arena->leases->leases[i].count != 0u && (owner == 0u || arena->leases->leases[i].owner == owner) )
			return(1u);
	return(0u);
}

static uint32_t SparkWeightdArenaHasLeases(const SparkWeightdArena *arena)
{
	return(SparkWeightdArenaHasOwnerLeases(arena,0u));
}

static uint64_t SparkWeightdArenaResidentBytes(const SparkWeightdArena *arena)
{
    return arena->lazy == 0u ? arena->identity.arena_bytes
        : (arena->slot_handles != 0 ? (uint64_t)arena->live_slot_count * arena->chunk_bytes : arena->pool_committed_bytes);
}

static void SparkWeightdServerFreeArenaSlot(SparkWeightdServer *server,
    uint32_t slot)
{
    uint64_t moved_generation;
    uint64_t resident_bytes = SparkWeightdArenaResidentBytes(&server->arenas[slot]);
    uint32_t moved_slot, index;
    if (server->arenas[slot].device_base != 0)
        SparkWeightdVmmRelease(&server->arenas[slot]);
    server->resident_bytes -= resident_bytes;
    free(server->arenas[slot].experts);
    if ( server->arenas[slot].leases != 0 )
    {
        free(server->arenas[slot].leases->pins);
        free(server->arenas[slot].leases);
    }
    SparkWeightdManifestDestroy(&server->arenas[slot].manifest);
    free(server->arenas[slot].needed_chunks);
    free(server->arenas[slot].created_chunks);
    server->arena_count--;
    if (slot == server->arena_count)
    {
        memset(&server->arenas[slot], 0, sizeof(server->arenas[slot]));
        return;
    }
    moved_generation = server->arenas[server->arena_count].generation;
    server->arenas[slot] = server->arenas[server->arena_count];
    if ( server->arenas[slot].leases != 0 )
        server->arenas[slot].leases->manifest = &server->arenas[slot].manifest;
    memset(&server->arenas[server->arena_count], 0,
        sizeof(server->arenas[server->arena_count]));
    moved_slot = slot;
    for (index = 0u; index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; index++)
    {
        SparkWeightdConnection *connection = &server->connections[index];
        uint32_t attach_index;
        for (attach_index = 0u; attach_index < connection->attach_count;
            attach_index++)
        {
            if (connection->attaches[attach_index].arena_generation ==
                    moved_generation &&
                connection->attaches[attach_index].arena_slot !=
                    moved_slot)
            {
                connection->attaches[attach_index].arena_slot = moved_slot;
            }
        }
    }
}

static uint64_t SparkWeightdKvFloor(const SparkWeightdServer *server)
{
    return(server->kv_committed_bytes > server->config.kv_reserve_bytes ? server->kv_committed_bytes : server->config.kv_reserve_bytes);
}

static uint64_t SparkWeightdArenaCeiling(const SparkWeightdServer *server)
{
    return server->config.device_bytes_max - SparkWeightdKvFloor(server);
}

static uint64_t SparkWeightdArenaFullBytes(const SparkWeightdArena *arena)
{
    if (arena->lazy == 0u)
        return(arena->identity.arena_bytes);
    if (arena->pool_export_handle != 0)
        return(arena->chunk_bytes * (uint64_t)arena->chunk_count);
    return(arena->preload_chunk_bytes + arena->expert_pool_bytes);
}

static uint32_t SparkWeightdAttachedArenaBudget(const SparkWeightdServer *server,uint64_t *budget)
{
    uint32_t index,attached = 0u;
    *budget = 0u;
    for (index = 0u; index < server->arena_count; index++)
        if (server->arenas[index].refcount != 0u)
        {
            *budget += SparkWeightdArenaFullBytes(&server->arenas[index]);
            attached++;
        }
    return(attached);
}

static uint64_t SparkWeightdKvLimit(const SparkWeightdServer *server)
{
    uint64_t budget;
    if (SparkWeightdAttachedArenaBudget(server,&budget) == 0u || server->config.kv_reserve_bytes == 0u)
        return(server->config.kv_reserve_bytes);
    uint64_t lent = budget < server->config.device_bytes_max ? server->config.device_bytes_max - budget : 0u;
    return(lent > server->config.kv_reserve_bytes ? lent : server->config.kv_reserve_bytes);
}

static uint32_t SparkWeightdKvPoolOldestDetached(const SparkWeightdServer *server,const SparkWeightdKvPool *keep);
static void SparkWeightdKvPoolRelease(SparkWeightdServer *server,uint32_t slot,const char *reason);

static uint32_t SparkWeightdServerShort(const SparkWeightdServer *server,
    uint64_t needed_bytes)
{
    return(server->resident_bytes > SparkWeightdArenaCeiling(server) ||
        needed_bytes > SparkWeightdArenaCeiling(server) - server->resident_bytes ? 1u : 0u);
}

static SparkStatus SparkWeightdEvictGroup(SparkWeightdServer *server,SparkWeightdArena *arena,uint32_t group_index);
static SparkStatus SparkWeightdSlotRelease(SparkWeightdServer *server,SparkWeightdArena *arena);

static void SparkWeightdServerEvictColdGroups(SparkWeightdServer *server,
    SparkWeightdArena *arena,
    uint64_t needed_bytes)
{
    uint32_t index,victim;
    if (arena->lazy == 0u || arena->pool_export_handle != 0 || arena->experts == 0 || arena->leases == 0)
    {
        return;
    }
    while (SparkWeightdServerShort(server, needed_bytes) != 0u)
    {
        if (arena->slot_handles != 0 && arena->free_slot_count != 0u)
        {
            if (SparkWeightdSlotRelease(server, arena) != SPARK_STATUS_OK)
                return;
            continue;
        }
        victim = arena->manifest.group_count;
        for (index = 0u; index < arena->manifest.group_count; index++)
        {
            if (arena->experts[index].present != 0u &&
                (victim == arena->manifest.group_count ||
                    arena->experts[index].last_use_ns < arena->experts[victim].last_use_ns))
            {
                victim = index;
            }
        }
        if (victim == arena->manifest.group_count ||
            SparkWeightdEvictGroup(server, arena, victim) != SPARK_STATUS_OK)
        {
            return;
        }
    }
}

static void SparkWeightdServerReclaimColdWeights(SparkWeightdServer *server,
    uint64_t needed_bytes)
{
    while (SparkWeightdServerShort(server, needed_bytes) != 0u)
    {
        uint32_t coldest_slot = server->arena_count;
        uint32_t index;
        for (index = 0u; index < server->arena_count; index++)
        {
            if (server->arenas[index].refcount == 0u && server->arenas[index].slot_handles != 0 &&
                server->arenas[index].free_slot_count != 0u && SparkWeightdArenaHasLeases(&server->arenas[index]) == 0u &&
                (coldest_slot == server->arena_count ||
                    server->arenas[index].last_use_ns < server->arenas[coldest_slot].last_use_ns))
            {
                coldest_slot = index;
            }
        }
        if (coldest_slot == server->arena_count ||
            SparkWeightdSlotRelease(server, &server->arenas[coldest_slot]) != SPARK_STATUS_OK)
        {
            break;
        }
    }
    while (SparkWeightdServerShort(server, needed_bytes) != 0u)
    {
        uint32_t coldest_slot = server->arena_count;
        uint32_t index;
        for (index = 0u; index < server->arena_count; index++)
        {
            if (server->arenas[index].refcount == 0u && SparkWeightdArenaHasLeases(&server->arenas[index]) == 0u &&
                (coldest_slot == server->arena_count ||
                    server->arenas[index].last_use_ns < server->arenas[coldest_slot].last_use_ns ||
                    (server->arenas[index].last_use_ns == server->arenas[coldest_slot].last_use_ns &&
                        server->arenas[index].generation < server->arenas[coldest_slot].generation)))
            {
                coldest_slot = index;
            }
        }
        if (coldest_slot == server->arena_count)
        {
            return;
        }
        SparkWeightdServerEvictColdGroups(server, &server->arenas[coldest_slot], needed_bytes);
        if (SparkWeightdServerShort(server, needed_bytes) == 0u)
        {
            return;
        }
        SparkWeightdServerFreeArenaSlot(server, coldest_slot);
    }
}

static void SparkWeightdServerReclaimCold(SparkWeightdServer *server,
    uint64_t needed_bytes)
{
    while (SparkWeightdServerShort(server, needed_bytes) != 0u && server->kv_committed_bytes > server->config.kv_reserve_bytes)
    {
        uint32_t victim = SparkWeightdKvPoolOldestDetached(server, 0);
        if (victim == SPARK_WEIGHTD_KV_POOL_COUNT_MAX)
            break;
        SparkWeightdKvPoolRelease(server, victim, "arena_needs_room");
    }
    SparkWeightdServerReclaimColdWeights(server, needed_bytes);
}

static void SparkWeightdServerReclaimArenaSlot(SparkWeightdServer *server)
{
    uint32_t coldest_slot = server->arena_count;
    uint32_t index;
    if (server->arena_count < SPARK_WEIGHTD_ARENA_COUNT_MAX)
    {
        return;
    }
    for (index = 0u; index < server->arena_count; index++)
    {
        if (server->arenas[index].refcount == 0u && SparkWeightdArenaHasLeases(&server->arenas[index]) == 0u &&
            (coldest_slot == server->arena_count ||
                server->arenas[index].last_use_ns < server->arenas[coldest_slot].last_use_ns ||
                (server->arenas[index].last_use_ns == server->arenas[coldest_slot].last_use_ns &&
                    server->arenas[index].generation < server->arenas[coldest_slot].generation)))
        {
            coldest_slot = index;
        }
    }
    if (coldest_slot != server->arena_count)
    {
        SparkWeightdServerFreeArenaSlot(server, coldest_slot);
    }
}

static SparkStatus SparkWeightdServerAttachRegister(SparkWeightdServer *server,
    SparkWeightdConnection *connection,
    uint32_t arena_slot)
{
    SparkWeightdArena *arena = &server->arenas[arena_slot];
    uint32_t index;
    for (index = 0u; index < connection->attach_count; index++)
    {
        if (connection->attaches[index].arena_generation == arena->generation)
        {
            SPARK_FAIL(SPARK_STATUS_DUPLICATE);
        }
    }
    if (connection->attach_count >= SPARK_WEIGHTD_ATTACHES_PER_CONNECTION_MAX)
    {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    arena->refcount++;
    arena->last_use_ns = SparkMonotonicNs();
    connection->attaches[connection->attach_count].arena_generation =
        arena->generation;
    connection->attaches[connection->attach_count].arena_slot = arena_slot;
    connection->attach_count++;
    return SPARK_STATUS_OK;
}

static void SparkWeightdServerDetachRelease(SparkWeightdServer *server,
    SparkWeightdConnection *connection,
    uint32_t attach_index)
{
    uint32_t arena_slot = connection->attaches[attach_index].arena_slot;
    uint64_t generation = connection->attaches[attach_index].arena_generation;
    uint32_t index;
    if (arena_slot < server->arena_count &&
        server->arenas[arena_slot].generation == generation &&
        server->arenas[arena_slot].refcount != 0u)
    {
        server->arenas[arena_slot].refcount--;
        server->arenas[arena_slot].last_use_ns = SparkMonotonicNs();
    }
    for (index = attach_index; index + 1u < connection->attach_count; index++)
    {
        connection->attaches[index] = connection->attaches[index + 1u];
    }
    connection->attach_count--;
}


static SparkStatus SparkWeightdSidecarCk128(const char *pack_path,
    char hex[SPARK_CK128_HEX_BYTES])
{
    char sidecar_path[SPARK_WEIGHTD_PATH_BYTES + 8];
    FILE *sidecar;
    int written;
    uint32_t index;

    written = snprintf(sidecar_path, sizeof(sidecar_path), "%s.ck128", pack_path);
    if (written <= 0 || (size_t)written >= sizeof(sidecar_path))
    {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    sidecar = fopen(sidecar_path, "rb");
    if (sidecar == 0)
    {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (fread(hex, 1u, 32u, sidecar) != 32u || hex[0] == '\0')
    {
        (void)fclose(sidecar);
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    hex[32] = '\0';
    (void)fclose(sidecar);
    for (index = 0u; index < 32u; index++)
    {
        char c = hex[index];
        if ((c < '0' || c > '9') && (c < 'a' || c > 'f'))
        {
            SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
        }
    }
    return SPARK_STATUS_OK;
}

typedef struct SparkWeightdVerifySink
{
    SparkWeightdServer *server;
    SparkWeightdArena *arena;
    const SparkWeightdManifest *spine_manifest;
    uint8_t *device;
    SparkSha256Context sha;
    SparkCk128Context ck;
    uint32_t hash;
    uint32_t spine_index;
} SparkWeightdVerifySink;

static SparkStatus SparkWeightdVerifySinkWrite(void *context,
    const uint8_t *data, uint64_t offset, uint64_t bytes)
{
    SparkWeightdVerifySink *sink = (SparkWeightdVerifySink *)context;
    SparkStatus paced = SparkWeightdServerPace(sink->server, bytes);
    if (paced != SPARK_STATUS_OK)
        return paced;
    if (sink->hash == 1u)
        SparkSha256Update(&sink->sha, data, (size_t)bytes);
    if (sink->hash == 2u)
        SparkCk128Update(&sink->ck, data, (size_t)bytes);
    if (sink->arena != 0)
    {
        SparkStatus ensured = SparkWeightdVmmEnsureRange(sink->arena, offset, bytes);
        if (ensured != SPARK_STATUS_OK)
            SPARK_RETURN(ensured);
    }
    if (sink->device != 0 && sink->spine_manifest != 0)
    {
        const uint64_t limit = offset + bytes;
        while (sink->spine_index < sink->spine_manifest->spine_count)
        {
            const SparkWeightdSpan *span = &sink->spine_manifest->spine[sink->spine_index];
            uint64_t start, end;
            if (span->offset >= limit)
                break;
            start = span->offset > offset ? span->offset : offset;
            end = span->offset + span->bytes;
            if (end > limit)
                end = limit;
            if (end > start)
            {
                SparkStatus written = SparkWeightdDeviceWrite(
                    (void *)(sink->device + start),
                    data + (start - offset),
                    end - start);
                if (written != SPARK_STATUS_OK)
                    SPARK_RETURN(written);
            }
            if (span->offset + span->bytes > limit)
                break;
            sink->spine_index++;
        }
        return SPARK_STATUS_OK;
    }
    if (sink->device != 0)
        SPARK_RETURN(SparkWeightdDeviceWrite((void *)(sink->device + offset), data, bytes));
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdPackVerifiedLoad(SparkWeightdServer *server,
    const char *pack_path,
    int32_t fd, const SparkWeightdIdentity *identity,
    SparkWeightdArena *arena, const SparkWeightdManifest *spine_manifest,
    uint8_t *device, const struct stat *before, uint32_t *streamed_out)
{
    SparkWeightdVerifySink sink;
    SparkWeightdStreamStats stats;
    struct stat after;
    char ck_hex[SPARK_SHA256_HEX_BYTES];
    char computed[SPARK_SHA256_HEX_BYTES];
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    const char *reason = "absent";
    const char *mode = "receipt";
    SparkStatus status;
    int32_t sidecar;
    if (streamed_out != 0)
        *streamed_out = 0u;
    memset(&sink, 0, sizeof(sink));
    memset(&stats, 0, sizeof(stats));
    sink.server = server;
    sink.arena = arena;
    sink.spine_manifest = spine_manifest;
    sidecar = SparkWeightdSidecarCk128(pack_path, ck_hex) == SPARK_STATUS_OK;
    status = SparkWeightdReceiptCheck(pack_path, fd, identity->pack_sha256,
        sidecar ? ck_hex : 0, &reason);
    if (status != SPARK_STATUS_OK)
    {
        mode = sidecar ? "ck128" : "sha256";
        sink.hash = sidecar ? 2u : 1u;
        fprintf(stderr, "weightd pack-verify path=%s receipt=%s status=%s: full %s verification\n",
            pack_path, reason, SparkStatusToString(status), mode);
        if (sidecar)
            SparkCk128Initialize(&sink.ck);
        else
            SparkSha256Initialize(&sink.sha);
    }
    sink.device = device;
    status = SPARK_STATUS_OK;
    if (sink.hash != 0u || (device != 0 && spine_manifest == 0))
    {
        status = SparkWeightdPackStream(pack_path, fd,
            identity->arena_bytes, SparkWeightdVerifySinkWrite, &sink, &stats);
        if (status == SPARK_STATUS_OK && streamed_out != 0)
            *streamed_out = 1u;
    }
    if (status != SPARK_STATUS_OK)
    {
        fprintf(stderr, "weightd pack-verify path=%s read failed status=%s\n",
            pack_path, SparkStatusToString(status));
        return status;
    }
    if (sink.hash == 2u)
    {
        SparkCk128Finalize(&sink.ck, digest);
        SparkCk128DigestToHex(digest, computed);
    }
    if (sink.hash == 1u)
    {
        SparkSha256Finalize(&sink.sha, digest);
        SparkSha256DigestToHex(digest, computed);
    }
    if (sink.hash != 0u && strcmp(computed, sidecar ? ck_hex : identity->pack_sha256) != 0)
    {
        fprintf(stderr, "weightd pack-verify HASH MISMATCH path=%s mode=%s expected=%s computed=%s\n",
            pack_path, mode, sidecar ? ck_hex : identity->pack_sha256, computed);
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (fstat(fd, &after) != 0 || SparkWeightdPackStatSame(before, &after) == 0)
    {
        fprintf(stderr, "weightd pack-verify path=%s changed while it was read\n", pack_path);
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (sink.hash != 0u)
    {
        status = SparkWeightdReceiptRecord(pack_path, fd, before,
            sink.hash == 1u ? identity->pack_sha256 : 0,
            sink.hash == 2u ? ck_hex : 0, "weightd");
        if (status != SPARK_STATUS_OK)
            fprintf(stderr, "weightd pack-verify path=%s receipt not written status=%s: the next cold load verifies again\n",
                pack_path, SparkStatusToString(status));
    }
    printf("weightd pack-verify path=%s mode=%s bytes=%llu seconds=%.3f gbps=%.2f io=%s read_wait_s=%.3f work_s=%.3f\n",
        pack_path, mode, (unsigned long long)stats.bytes,
        (double)stats.elapsed_ns / 1e9,
        stats.elapsed_ns != 0u ? (double)stats.bytes / (double)stats.elapsed_ns : 0.0,
        stats.direct != 0u ? "direct" : "buffered",
        (double)stats.wait_ns / 1e9, (double)stats.sink_ns / 1e9);
    fflush(stdout);
    return SPARK_STATUS_OK;
}

static void SparkWeightdServerAttachCold(SparkWeightdServer *server,
    SparkWeightdConnection *connection,
    const SparkWeightdIpcAttach *request,
    SparkWeightdIpcAttachResult *result)
{
    SparkWeightdIdentity identity = request->identity;
    SparkWeightdArena *arena;
    SparkWeightdArena pending;
    struct stat pack_stat_before;
    SparkStatus status;
    int32_t pack_fd;
    uint32_t slot;

    memset(&pending, 0, sizeof(pending));

    result->resident_bytes = server->resident_bytes;
    result->arena_count = server->arena_count;

    status = SparkWeightdIdentityPrepare(&identity);
    if (status != SPARK_STATUS_OK)
    {
        result->status = (uint32_t)status;
        return;
    }
    if (SparkWeightdStringBounded(request->pack_path,
            SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK)
    {
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return;
    }

    arena = SparkWeightdServerFindArena(server, &identity);
    if (arena != 0)
    {
        if (arena->lazy != 0u)
        {
            result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
            return;
        }
        slot = (uint32_t)(arena - server->arenas);
        status = SparkWeightdServerAttachRegister(server, connection, slot);
        result->status = (uint32_t)status;
        if (status == SPARK_STATUS_OK)
        {
            result->loaded_from_pack = 0u;
            result->refcount = server->arenas[slot].refcount;
            result->arena_generation = server->arenas[slot].generation;
            result->device_handle =
                (uint64_t)(uintptr_t)server->arenas[slot].device_base;
            result->arena_bytes = server->arenas[slot].identity.arena_bytes;
        }
        return;
    }

    pack_fd = open(request->pack_path, O_RDONLY | O_CLOEXEC);
    if (pack_fd < 0)
    {
        fprintf(stderr, "WDATTACH open-fail path=%s errno=%d\n",
            request->pack_path, errno);
        result->status = (uint32_t)SPARK_STATUS_IO_ERROR;
        return;
    }
    if (fstat(pack_fd, &pack_stat_before) != 0 ||
        S_ISREG(pack_stat_before.st_mode) == 0 ||
        pack_stat_before.st_size < 0 ||
        (uint64_t)pack_stat_before.st_size != identity.arena_bytes)
    {
        fprintf(stderr, "WDATTACH size-mismatch path=%s size=%lld arena=%llu\n",
            request->pack_path, (long long)pack_stat_before.st_size,
            (unsigned long long)identity.arena_bytes);
        (void)close(pack_fd);
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return;
    }

    SparkWeightdServerReclaimCold(server, identity.arena_bytes);
    SparkWeightdServerReclaimArenaSlot(server);
    if (server->resident_bytes + identity.arena_bytes >
            SparkWeightdArenaCeiling(server) ||
        server->arena_count >= SPARK_WEIGHTD_ARENA_COUNT_MAX)
    {
        fprintf(stderr,"weightd attach refused: model=%s needs %llu bytes beside %llu resident under the ceiling %llu, %u of %u arenas held by attached or leased packs, kv_committed=%llu kv_reserve=%llu held by KV pools\n",
            identity.model,(unsigned long long)identity.arena_bytes,(unsigned long long)server->resident_bytes,
            (unsigned long long)SparkWeightdArenaCeiling(server),server->arena_count,SPARK_WEIGHTD_ARENA_COUNT_MAX,
            (unsigned long long)server->kv_committed_bytes,(unsigned long long)server->config.kv_reserve_bytes);
        (void)close(pack_fd);
        result->status = (uint32_t)SPARK_STATUS_CAPACITY_EXCEEDED;
        result->resident_bytes = server->resident_bytes;
        result->arena_count = server->arena_count;
        return;
    }
    if (SparkWeightdNodeMemoryAdmit(server->meminfo_path, identity.arena_bytes,
            "weight arena", identity.model) != SPARK_STATUS_OK)
    {
        (void)close(pack_fd);
        result->status = (uint32_t)SPARK_STATUS_CAPACITY_EXCEEDED;
        result->resident_bytes = server->resident_bytes;
        result->arena_count = server->arena_count;
        return;
    }

    if (SparkWeightdVmmReserveChunks(identity.arena_bytes, &pending) !=
        SPARK_STATUS_OK)
    {
        (void)close(pack_fd);
        result->status = (uint32_t)SPARK_STATUS_CAPACITY_EXCEEDED;
        return;
    }
    status = SparkWeightdPackVerifiedLoad(server, request->pack_path, pack_fd,
        &identity, &pending, 0, (uint8_t *)pending.device_base,
        &pack_stat_before, 0);
    if (status == SPARK_STATUS_OK)
        status = SparkWeightdVmmEnsureRange(&pending, 0u, identity.arena_bytes);
    (void)close(pack_fd);
    if (status != SPARK_STATUS_OK)
    {
        SparkWeightdVmmRelease(&pending);
        result->status = (uint32_t)status;
        return;
    }

    slot = server->arena_count;
    memset(&server->arenas[slot], 0, sizeof(server->arenas[slot]));
    server->arenas[slot].identity = identity;
    server->arenas[slot].device_base = pending.device_base;
    server->arenas[slot].virtual_bytes = pending.virtual_bytes;
    server->arenas[slot].chunk_bytes = pending.chunk_bytes;
    server->arenas[slot].chunk_handles = pending.chunk_handles;
    server->arenas[slot].chunk_count = pending.chunk_count;
    server->next_arena_generation++;
    server->arenas[slot].generation = server->next_arena_generation;
    server->arena_count++;
    server->resident_bytes += identity.arena_bytes;

    status = SparkWeightdServerAttachRegister(server, connection, slot);
    if (status != SPARK_STATUS_OK)
    {
        SparkWeightdServerFreeArenaSlot(server, slot);
        result->status = (uint32_t)status;
        result->resident_bytes = server->resident_bytes;
        result->arena_count = server->arena_count;
        return;
    }
    result->status = (uint32_t)SPARK_STATUS_OK;
    result->loaded_from_pack = 1u;
    result->refcount = server->arenas[slot].refcount;
    result->arena_generation = server->arenas[slot].generation;
    result->device_handle = (uint64_t)(uintptr_t)server->arenas[slot].device_base;
    result->arena_bytes = identity.arena_bytes;
    result->resident_bytes = server->resident_bytes;
    result->arena_count = server->arena_count;
}


static SparkStatus SparkWeightdExpertManifestLoad(const char *pack_path,uint64_t arena_bytes,SparkWeightdManifest *manifest,SparkWeightdExpertEntry **entries_out,uint32_t *count_out)
{
	char path[SPARK_WEIGHTD_PATH_BYTES + 10];
	SparkWeightdExpertEntry *entries;
	SparkStatus status;
	uint32_t i;
	int32_t written;
	written = snprintf(path,sizeof(path),"%s.experts",pack_path);
	if ( written <= 0 || (uint32_t)written >= sizeof(path) )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkWeightdManifestLoad(path,arena_bytes,manifest);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	entries = calloc(manifest->group_count + 1u,sizeof(*entries));
	if ( entries == 0 )
	{
		SparkWeightdManifestDestroy(manifest);
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (i=0u; i<manifest->group_count; i++)
	{
		entries[i].layer = manifest->groups[i].layer;
		entries[i].expert = manifest->groups[i].expert;
	}
	*entries_out = entries;
	*count_out = manifest->group_count;
	return(SPARK_STATUS_OK);
}

static void SparkWeightdServerStageMeshFd(SparkWeightdConnection *connection)
{
    SparkWeightdIpcAttachLazyResult *result = (SparkWeightdIpcAttachLazyResult *)connection->response;
    int fd;
    if (result->status != (uint32_t)SPARK_STATUS_OK)
        return;
    result->mesh_ready = SparkWeightdMeshReady();
    result->mesh_send_buffer_bytes = SPARK_WEIGHTD_MESH_REGION_BYTES;
    if (result->mesh_ready != 0u)
        result->mesh_send_buffer_addr = SparkWeightdMeshBufferAddress();
    else
        result->mesh_send_buffer_addr = 0u;
    if (result->mesh_ready == 0u)
        return;
    fd = SparkWeightdMeshBufferFd();
    if (fd < 0 || fcntl(fd,F_SETFD,FD_CLOEXEC) != 0 ||
        connection->response_fd_count >= SPARK_WEIGHTD_EXPORT_BATCH_MAX)
    {
        if (fd >= 0)
            (void)close(fd);
        while (connection->response_fd_count != 0u)
            (void)close(connection->response_fds[--connection->response_fd_count]);
        result->mesh_ready = 0u;
        result->pool_fd_staged = 0u;
        result->status = (uint32_t)SPARK_STATUS_IO_ERROR;
        return;
    }
    memmove(connection->response_fds + 1u,connection->response_fds,
        connection->response_fd_count * sizeof(connection->response_fds[0]));
    connection->response_fds[0] = fd;
    connection->response_fd_count++;
}

static SparkStatus SparkWeightdArenaChunkEnsure(
    SparkWeightdServer *server,SparkWeightdArena *arena,
    uint32_t first_chunk,uint32_t last_chunk);
static SparkStatus SparkWeightdSlotsFill(SparkWeightdServer *server,
    SparkWeightdArena *arena)
{
	uint32_t index;
	if ( SparkWeightdDeviceOpen() != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	for ( index = 0u; index < arena->slot_count; index++ )
	{
		SparkDeviceMemoryHandle handle = 0u;
		if ( arena->slot_handles[index] != 0 )
			continue;
		if ( server->resident_bytes > SparkWeightdArenaCeiling(server) ||
		     arena->chunk_bytes > SparkWeightdArenaCeiling(server) - server->resident_bytes ||
		     SparkDeviceMemoryCreate(&handle,arena->chunk_bytes,"weightd expert slot") != SPARK_STATUS_OK )
		{
			fprintf(stderr,"weightd expert pool refused: slot %u of %u (%llu bytes) does not fit beside %llu resident bytes under the %llu-byte arena ceiling\n",
			    index,arena->slot_count,(unsigned long long)arena->chunk_bytes,
			    (unsigned long long)server->resident_bytes,(unsigned long long)SparkWeightdArenaCeiling(server));
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		arena->slot_handles[index] = (void *)(uintptr_t)handle;
		arena->free_slots[arena->free_slot_count++] = index;
		arena->live_slot_count++;
		server->resident_bytes += arena->chunk_bytes;
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkWeightdSlotRelease(SparkWeightdServer *server,
    SparkWeightdArena *arena)
{
	uint32_t index;
	if ( arena->free_slot_count == 0u )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	index = arena->free_slots[arena->free_slot_count - 1u];
	if ( SparkDeviceMemoryRelease(SparkWeightdMemoryOf(arena->slot_handles[index])) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	arena->free_slot_count--;
	arena->slot_handles[index] = 0;
	arena->live_slot_count--;
	server->resident_bytes -= arena->chunk_bytes;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkWeightdCreateSlots(SparkWeightdServer *server,
    SparkWeightdArena *arena)
{
	uint64_t slot_bytes;
	uint32_t index,count;
	SparkStatus status;
	count = (uint32_t)(arena->expert_pool_bytes / arena->chunk_bytes);
	if ( count == 0u || count > arena->chunk_count )
	{
		fprintf(stderr,"weightd lazy attach rejected: expert_pool_bytes %llu holds %u chunks of %llu bytes; the pool needs 1..%u chunks\n",
		    (unsigned long long)arena->expert_pool_bytes,count,
		    (unsigned long long)arena->chunk_bytes,arena->chunk_count);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	slot_bytes = (uint64_t)count * arena->chunk_bytes;
	if ( server->resident_bytes > SparkWeightdArenaCeiling(server) ||
	     slot_bytes > SparkWeightdArenaCeiling(server) - server->resident_bytes )
	{
		fprintf(stderr,"weightd lazy attach refused: model=%s needs a %llu-byte expert pool beside %llu resident under the ceiling %llu, kv_committed=%llu kv_reserve=%llu held by KV pools\n",
		    arena->identity.model,(unsigned long long)slot_bytes,(unsigned long long)server->resident_bytes,
		    (unsigned long long)SparkWeightdArenaCeiling(server),(unsigned long long)server->kv_committed_bytes,
		    (unsigned long long)server->config.kv_reserve_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	status = SparkWeightdNodeMemoryAdmit(server->meminfo_path,slot_bytes,"expert pool",arena->identity.model);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	arena->slot_handles = calloc(count,sizeof(*arena->slot_handles));
	arena->free_slots = calloc(count,sizeof(*arena->free_slots));
	arena->chunk_slots = calloc(arena->chunk_count,sizeof(*arena->chunk_slots));
	if ( arena->slot_handles == 0 || arena->free_slots == 0 || arena->chunk_slots == 0 )
	{
		free(arena->slot_handles);
		free(arena->free_slots);
		free(arena->chunk_slots);
		arena->slot_handles = 0;
		arena->free_slots = 0;
		arena->chunk_slots = 0;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	arena->slot_count = count;
	for ( index = 0u; index < arena->chunk_count; index++ )
		arena->chunk_slots[index] = SPARK_WEIGHTD_SLOT_NONE;
	status = SparkWeightdSlotsFill(server,arena);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	printf("pool slots=%u chunk_bytes=%llu bytes=%llu arena=%llu (fixed physical pool; an eviction reassigns a slot)\n",
	    count,(unsigned long long)arena->chunk_bytes,(unsigned long long)slot_bytes,
	    (unsigned long long)arena->identity.arena_bytes);
	fflush(stdout);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkWeightdPremapPool(SparkWeightdServer *server,
    SparkWeightdArena *arena)
{
	SparkDeviceMemoryHandle handle = 0u;
	SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)arena->device_base;
	uint64_t granularity = 0;
	uint64_t span_bytes,create_bytes,started_ns;
	uint32_t index;

	if ( arena->expert_pool_bytes <= arena->identity.arena_bytes )
		SPARK_RETURN(SparkWeightdCreateSlots(server,arena));
	if ( SparkWeightdDeviceOpen() != SPARK_STATUS_OK ||
	     SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_MINIMUM,
	        &granularity) != SPARK_STATUS_OK ||
	     granularity == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	span_bytes = arena->chunk_bytes * (uint64_t)arena->chunk_count;
	create_bytes = SparkWeightdVmmRoundUp(span_bytes,(uint64_t)granularity);
	if (server->resident_bytes > SparkWeightdArenaCeiling(server) ||
	    create_bytes > SparkWeightdArenaCeiling(server) - server->resident_bytes)
	{
		fprintf(stderr,"weightd lazy attach refused: model=%s needs a %llu-byte pool allocation beside %llu resident under the ceiling %llu, kv_committed=%llu kv_reserve=%llu held by KV pools\n",
		    arena->identity.model,(unsigned long long)create_bytes,(unsigned long long)server->resident_bytes,
		    (unsigned long long)SparkWeightdArenaCeiling(server),(unsigned long long)server->kv_committed_bytes,
		    (unsigned long long)server->config.kv_reserve_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( SparkWeightdNodeMemoryAdmit(server->meminfo_path,create_bytes,"expert pool",arena->identity.model) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	started_ns = SparkMonotonicNs();
	if ( SparkDeviceMemoryCreate(&handle,create_bytes,"weightd expert pool") != SPARK_STATUS_OK )
	{
		fprintf(stderr,"WD-POOL-PREMAP-FAIL single-alloc create span=%llu failed\n",
		    (unsigned long long)create_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( SparkDeviceMemoryMap(base,span_bytes,handle,0u,SPARK_WEIGHTD_DEVICE_READ_WRITE) != SPARK_STATUS_OK )
	{
		fprintf(stderr,"WD-POOL-PREMAP-FAIL map base=%llu span=%llu\n",
		    (unsigned long long)base,(unsigned long long)span_bytes);
		(void)SparkDeviceMemoryRelease(handle);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	arena->pool_export_handle = (void *)(uintptr_t)handle;
	for ( index = 0u; index < arena->chunk_count; index++ )
		arena->chunk_handles[index] = (void *)(uintptr_t)handle;
	arena->pool_committed_bytes += span_bytes;
	server->resident_bytes += span_bytes;
	printf("pool single-alloc chunks=%u span=%llu seconds=%.3f (one allocation for the whole arena; pooled chunks never evicted)\n",
	    arena->chunk_count,(unsigned long long)span_bytes,(double)(SparkMonotonicNs() - started_ns) / 1e9);
	fflush(stdout);
	return(SPARK_STATUS_OK);
}

static void SparkWeightdFillAttachLazyResult(const SparkWeightdServer *server,
    SparkWeightdConnection *connection,const SparkWeightdArena *arena,
    uint32_t loaded_from_pack,SparkWeightdIpcAttachLazyResult *result)
{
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
    if ( arena->pool_export_handle != 0 && connection->response_fd_count < SPARK_WEIGHTD_EXPORT_BATCH_MAX )
    {
        int pool_fd = -1;
        if ( SparkDeviceMemoryExport(SparkWeightdMemoryOf(arena->pool_export_handle),&pool_fd) == SPARK_STATUS_OK && pool_fd >= 0 )
        {
            (void)fcntl(pool_fd,F_SETFD,FD_CLOEXEC);
            connection->response_fds[connection->response_fd_count++] = pool_fd;
            result->pool_fd_staged = 1u;
        }
    }
    (void)SparkWeightdManifestIdentity(&arena->manifest,result->manifest_sha256);
}

static SparkStatus SparkWeightdPreloadSpine(SparkWeightdServer *server,
    SparkWeightdArena *arena,int32_t fd);
static SparkStatus SparkWeightdArenaChunkEnsure(SparkWeightdServer *server,
    SparkWeightdArena *arena,uint32_t first_chunk,uint32_t last_chunk);
static void SparkWeightdServerAttachLazy(SparkWeightdServer *server,
    SparkWeightdConnection *connection,
    const SparkWeightdIpcAttachLazy *request,
    SparkWeightdIpcAttachLazyResult *result,
    uint32_t share_only)
{
    SparkWeightdIdentity identity = request->identity;
    SparkWeightdArena *arena;
    SparkWeightdExpertEntry *entries = 0;
    SparkWeightdManifest manifest;
    struct stat pack_stat;
    uint32_t expert_count = 0u;
    uint32_t slot;
    int32_t pack_fd;
    SparkStatus status;

    result->resident_bytes = server->resident_bytes;
    result->arena_count = server->arena_count;

    status = SparkWeightdIdentityPrepare(&identity);
    if (status != SPARK_STATUS_OK)
    {
        result->status = (uint32_t)status;
        return;
    }
    if (SparkWeightdStringBounded(request->pack_path,
            SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK ||
        request->expert_pool_bytes == 0ull ||
        request->expert_pool_bytes == UINT64_MAX ||
        request->expert_pool_bytes > server->config.device_bytes_max - server->config.kv_reserve_bytes)
    {
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return;
    }

    if (stat(request->pack_path, &pack_stat) != 0 ||
        pack_stat.st_size < 0 ||
        (uint64_t)pack_stat.st_size != identity.arena_bytes)
    {
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return;
    }
    status = SparkWeightdExpertManifestLoad(request->pack_path,
        identity.arena_bytes, &manifest, &entries, &expert_count);
    if (status != SPARK_STATUS_OK)
    {
        fprintf(stderr,"weightd lazy attach rejected: %s.experts status=%s; generate the model-specific expert manifest before loading\n",
            request->pack_path,SparkStatusToString(status));
        result->status = (uint32_t)status;
        return;
    }

    arena = SparkWeightdServerFindArena(server, &identity);
    if (arena == 0 && share_only != 0u)
    {
        fprintf(stderr,"weightd shared attach refused: no resident arena for model=%s revision=%s pack_sha256=%s; a share-only lane never loads its own copy\n",
            identity.model,identity.revision,identity.pack_sha256);
        free(entries);
        SparkWeightdManifestDestroy(&manifest);
        result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return;
    }
    if (arena != 0 && share_only == 0u && arena->lazy != 0u &&
        request->expert_pool_bytes != arena->expert_pool_bytes &&
        arena->refcount == 0u && SparkWeightdArenaHasLeases(arena) == 0u)
    {
        fprintf(stderr,"weightd lazy attach replacing unreferenced arena: model=%s gen=%llu pool %llu -> %llu\n",
            identity.model,(unsigned long long)arena->generation,
            (unsigned long long)arena->expert_pool_bytes,(unsigned long long)request->expert_pool_bytes);
        SparkWeightdServerFreeArenaSlot(server,(uint32_t)(arena - server->arenas));
        arena = 0;
    }
    if (arena != 0)
    {
        free(entries);
        status = arena->lazy != 0u && arena->manifest.range_count == manifest.range_count && memcmp(arena->manifest.ranges,manifest.ranges,(manifest.range_count * sizeof(*manifest.ranges))) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_HASH_MISMATCH;
        SparkWeightdManifestDestroy(&manifest);
        if ( status != SPARK_STATUS_OK )
        {
            result->status = status;
            return;
        }
        if (request->expert_pool_bytes != arena->expert_pool_bytes)
        {
            fprintf(stderr,"weightd lazy attach rejected: model=%s pack_sha256=%s matches arena generation %llu but expert_pool_bytes %llu != the arena's %llu\n",
                identity.model,identity.pack_sha256,(unsigned long long)arena->generation,
                (unsigned long long)request->expert_pool_bytes,(unsigned long long)arena->expert_pool_bytes);
            result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
            return;
        }
        slot = (uint32_t)(arena - server->arenas);
        status = SparkWeightdServerAttachRegister(server, connection, slot);
        if (status == SPARK_STATUS_OK && arena->slot_handles != 0 &&
            arena->live_slot_count < arena->slot_count)
        {
            uint64_t generation = arena->generation;
            uint32_t index;
            SparkWeightdServerReclaimCold(server,
                (uint64_t)(arena->slot_count - arena->live_slot_count) * arena->chunk_bytes);
            for (index = 0u; index < server->arena_count; index++)
                if (server->arenas[index].generation == generation)
                    slot = index;
            arena = &server->arenas[slot];
            status = SparkWeightdSlotsFill(server, arena);
            if (status != SPARK_STATUS_OK)
                SparkWeightdServerDetachRelease(server, connection, connection->attach_count - 1u);
        }
        result->status = (uint32_t)status;
        if (status == SPARK_STATUS_OK && share_only != 0u)
            fprintf(stderr,"weightd shared attach model=%s pack_sha256=%s generation=%llu refcount=%u pool=%llu\n",
                identity.model,identity.pack_sha256,(unsigned long long)arena->generation,
                arena->refcount,(unsigned long long)arena->expert_pool_bytes);
        if (status == SPARK_STATUS_OK)
            SparkWeightdFillAttachLazyResult(server,connection,&server->arenas[slot],0u,result);
        return;
    }

    pack_fd = open(request->pack_path, O_RDONLY | O_CLOEXEC);
    status = pack_fd < 0 || fstat(pack_fd, &pack_stat) != 0 ||
        S_ISREG(pack_stat.st_mode) == 0 ||
        (uint64_t)pack_stat.st_size != identity.arena_bytes
        ? SPARK_STATUS_IO_ERROR
        : (request->expert_pool_bytes > identity.arena_bytes
            ? SPARK_STATUS_OK
            : SparkWeightdPackVerifiedLoad(server, request->pack_path, pack_fd,
                &identity, 0, 0, 0, &pack_stat, 0));
    if (status != SPARK_STATUS_OK)
    {
        if (pack_fd >= 0)
            (void)close(pack_fd);
        free(entries);
        SparkWeightdManifestDestroy(&manifest);
        result->status = (uint32_t)status;
        return;
    }

    SparkWeightdServerReclaimCold(server, request->expert_pool_bytes);
    SparkWeightdServerReclaimArenaSlot(server);
    if (server->arena_count >= SPARK_WEIGHTD_ARENA_COUNT_MAX)
    {
        fprintf(stderr,"weightd lazy attach refused: model=%s finds all %u arenas held by attached or leased packs\n",
            identity.model,SPARK_WEIGHTD_ARENA_COUNT_MAX);
        (void)close(pack_fd);
        free(entries);
        SparkWeightdManifestDestroy(&manifest);
        result->status = (uint32_t)SPARK_STATUS_CAPACITY_EXCEEDED;
        result->resident_bytes = server->resident_bytes;
        result->arena_count = server->arena_count;
        return;
    }

    slot = server->arena_count;
    memset(&server->arenas[slot], 0, sizeof(server->arenas[slot]));
    server->arenas[slot].identity = identity;
    if (SparkWeightdVmmReserve(identity.arena_bytes,
            &server->arenas[slot]) != SPARK_STATUS_OK)
    {
        (void)close(pack_fd);
        memset(&server->arenas[slot], 0, sizeof(server->arenas[slot]));
        free(entries);
        SparkWeightdManifestDestroy(&manifest);
        result->status = (uint32_t)SPARK_STATUS_CAPACITY_EXCEEDED;
        return;
    }
    server->arenas[slot].lazy = 1u;
    server->arenas[slot].expert_pool_bytes = request->expert_pool_bytes;
    server->arenas[slot].experts = entries;
    server->arenas[slot].manifest = manifest;
    server->arenas[slot].expert_count = expert_count;
    server->arenas[slot].pack_stat = pack_stat;
    memcpy(server->arenas[slot].pack_path, request->pack_path,
        strlen(request->pack_path) + 1u);
    server->next_arena_generation++;
    server->arenas[slot].generation = server->next_arena_generation;
    server->arena_count++;
    arena = &server->arenas[slot];
    status = SparkWeightdLoadRecordedWorkingSet(arena);
    if ( status != SPARK_STATUS_OK )
    {
        (void)close(pack_fd);
        SparkWeightdServerFreeArenaSlot(server,slot);
        result->status = (uint32_t)status;
        result->arena_count = server->arena_count;
        return;
    }
    arena->needed_chunks = calloc(arena->chunk_count,1u);
    arena->created_chunks = calloc(arena->chunk_count,1u);
    status = SparkWeightdLeaseTableCreate(&arena->manifest,&arena->leases);
    if ( status != SPARK_STATUS_OK || arena->needed_chunks == 0 || arena->created_chunks == 0 )
    {
        (void)close(pack_fd);
        SparkWeightdServerFreeArenaSlot(server,slot);
        result->status = SPARK_STATUS_CAPACITY_EXCEEDED;
        return;
    }

    {
        struct stat preloaded;
        uint32_t fused_spine = 0u;
        status = SparkWeightdPremapPool(server,arena);
        if (status == SPARK_STATUS_OK && arena->pool_export_handle != 0)
            status = SparkWeightdPackVerifiedLoad(server, request->pack_path, pack_fd,
                &identity, 0, &arena->manifest, (uint8_t *)arena->device_base,
                &pack_stat, &fused_spine);
        if (status == SPARK_STATUS_OK && arena->pool_export_handle != 0 && fused_spine == 0u)
            status = SparkWeightdPreloadSpine(server,arena,pack_fd);
        if (status == SPARK_STATUS_OK && (fstat(pack_fd,&preloaded) != 0 || SparkWeightdPackStatSame(&pack_stat,&preloaded) == 0))
            status = SPARK_STATUS_HASH_MISMATCH;
        (void)close(pack_fd);
        if (status != SPARK_STATUS_OK)
        {
            SparkWeightdServerFreeArenaSlot(server,slot);
            result->status = (uint32_t)status;
            result->resident_bytes = server->resident_bytes;
            result->arena_count = server->arena_count;
            return;
        }
    }
    arena->preload_chunk_bytes = arena->pool_committed_bytes;

    status = SparkWeightdServerAttachRegister(server, connection, slot);
    if (status != SPARK_STATUS_OK)
    {
        SparkWeightdServerFreeArenaSlot(server, slot);
        result->status = (uint32_t)status;
        result->resident_bytes = server->resident_bytes;
        result->arena_count = server->arena_count;
        return;
    }
    SparkWeightdFillAttachLazyResult(server,connection,&server->arenas[slot],1u,result);
    printf("weightd lazy-attach model=%s experts=%u arena=%llu pool=%llu\n",
        identity.model, expert_count,
        (unsigned long long)identity.arena_bytes,
        (unsigned long long)request->expert_pool_bytes);
    fflush(stdout);
}

static SparkStatus SparkWeightdSpinePaceServer(void *context,uint64_t bytes)
{
    return(SparkWeightdServerPace(context,bytes));
}

static SparkStatus SparkWeightdPreloadSpine(SparkWeightdServer *server,
    SparkWeightdArena *arena,int32_t fd)
{
    const SparkWeightdSpan *span;
    uint32_t first_chunk,last_chunk,chunk,index;
    uint64_t missing = 0u;
    if (arena->manifest.spine_count == 0u)
        return(SPARK_STATUS_OK);
    for ( index = 0u; arena->slot_handles == 0 && index < arena->manifest.spine_count; index++ )
    {
        span = &arena->manifest.spine[index];
        first_chunk = (uint32_t)(span->offset / arena->chunk_bytes);
        last_chunk = (uint32_t)((span->offset + span->bytes - 1u) / arena->chunk_bytes);
        for ( chunk = first_chunk; chunk <= last_chunk; chunk++ )
            if ( arena->chunk_handles[chunk] == 0 )
                missing += arena->chunk_bytes;
    }
    if ( missing != 0u )
    {
        SparkStatus admit = SparkWeightdNodeMemoryAdmit(server->meminfo_path,missing,"weight spine",arena->identity.model);
        if ( admit != SPARK_STATUS_OK )
            SPARK_RETURN(admit);
    }
    for ( index = 0u; index < arena->manifest.spine_count; index++ )
    {
        span = &arena->manifest.spine[index];
        first_chunk = (uint32_t)(span->offset / arena->chunk_bytes);
        last_chunk = (uint32_t)((span->offset + span->bytes - 1u) /
            arena->chunk_bytes);
        for ( chunk = first_chunk; chunk <= last_chunk; chunk++ )
        {
            if ( arena->chunk_handles[chunk] == 0 )
            {
                SparkStatus chunk_status;
                chunk_status = SparkWeightdArenaChunkEnsure(server,arena,
                    chunk,chunk);
                if ( chunk_status != SPARK_STATUS_OK )
                    SPARK_RETURN(chunk_status);
            }
        }
    }
    return(SparkWeightdSpinePreload(fd,&arena->manifest,arena->device_base,SparkWeightdSpinePaceServer,server));
}

static SparkStatus SparkWeightdArenaChunkEnsure(SparkWeightdServer *server,SparkWeightdArena *arena,
    uint32_t first_chunk,
    uint32_t last_chunk)
{
    SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)arena->device_base;
    uint32_t index;

    if (SparkWeightdDeviceOpen() != SPARK_STATUS_OK)
    {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    for (index = first_chunk; index <= last_chunk; index++)
    {
        if (arena->chunk_handles[index] == 0 && arena->slot_handles != 0)
        {
            uint32_t pool_slot;
            if (arena->free_slot_count == 0u)
            {
                fprintf(stderr,"WD-CHUNK-FAIL no free pool slot idx=%u slots=%u\n",
                    (unsigned)index,arena->slot_count);
                SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
            }
            pool_slot = arena->free_slots[arena->free_slot_count - 1u];
            if (SparkDeviceMemoryMap(base + (SparkDeviceAddress)index * arena->chunk_bytes,
                    arena->chunk_bytes,
                    SparkWeightdMemoryOf(arena->slot_handles[pool_slot]), 0u,
                    SPARK_WEIGHTD_DEVICE_READ_WRITE) != SPARK_STATUS_OK)
            {
                fprintf(stderr,"WD-CHUNK-FAIL map idx=%u slot=%u\n",(unsigned)index,pool_slot);
                SPARK_FAIL(SPARK_STATUS_IO_ERROR);
            }
            arena->free_slot_count--;
            arena->chunk_handles[index] = arena->slot_handles[pool_slot];
            arena->chunk_slots[index] = pool_slot;
            arena->pool_committed_bytes += arena->chunk_bytes;
            arena->created_chunks[index] = 1u;
        }
        else if (arena->chunk_handles[index] == 0)
        {
            SparkDeviceMemoryHandle handle = 0u;
            if (server->resident_bytes > SparkWeightdArenaCeiling(server) ||
                arena->chunk_bytes > SparkWeightdArenaCeiling(server) - server->resident_bytes)
                SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
            if (SparkDeviceMemoryCreate(&handle, arena->chunk_bytes,
                    "weightd arena chunk") != SPARK_STATUS_OK)
            {
                fprintf(stderr,"WD-CHUNK-FAIL create idx=%u bytes=%llu\n",
                    (unsigned)index,(unsigned long long)arena->chunk_bytes);
                SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
            }
            if (SparkDeviceMemoryMap(base + (SparkDeviceAddress)index * arena->chunk_bytes,
                    arena->chunk_bytes, handle, 0u, SPARK_WEIGHTD_DEVICE_READ_WRITE) != SPARK_STATUS_OK)
            {
                (void)SparkDeviceMemoryRelease(handle);
                fprintf(stderr,"WD-CHUNK-FAIL map idx=%u bytes=%llu\n",
                    (unsigned)index,(unsigned long long)arena->chunk_bytes);
                SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
            }
            arena->chunk_handles[index] = (void *)(uintptr_t)handle;
            arena->pool_committed_bytes += arena->chunk_bytes;
            server->resident_bytes += arena->chunk_bytes;
            arena->created_chunks[index] = 1u;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkWeightdArena *SparkWeightdAttachedArena(SparkWeightdServer *server,SparkWeightdConnection *connection,uint64_t generation)
{
	uint32_t i,slot;
	for (i=0u; i<connection->attach_count; i++)
	{
		slot = connection->attaches[i].arena_slot;
		if ( connection->attaches[i].arena_generation == generation && slot < server->arena_count && server->arenas[slot].generation == generation )
			return(&server->arenas[slot]);
	}
	return(0);
}

static void SparkWeightdMarkGroupChunks(SparkWeightdArena *arena,uint32_t group_index)
{
	const SparkWeightdRangeGroup *group = &arena->manifest.groups[group_index];
	const SparkWeightdRange *range;
	uint32_t i,first,last;
	for (i=0u; i<group->range_count; i++)
	{
		range = &arena->manifest.ranges[group->first_range + i];
		first = (uint32_t)(range->offset / arena->chunk_bytes);
		last = (uint32_t)((range->offset + range->bytes - 1u) / arena->chunk_bytes);
		memset(arena->needed_chunks + first,1u,(last - first + 1u));
	}
}

static SparkStatus SparkWeightdFreeChunk(SparkWeightdServer *server,SparkWeightdArena *arena,uint32_t index)
{
	if ( arena->pool_export_handle != 0 &&
	     arena->chunk_handles[index] == arena->pool_export_handle )
		return(SPARK_STATUS_OK);
	SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)arena->device_base;
	if ( arena->chunk_handles[index] == 0 )
		return(SPARK_STATUS_OK);
	if ( arena->slot_handles != 0 )
	{
		if ( arena->chunk_slots[index] >= arena->slot_count || SparkDeviceMemoryUnmap(base + ((SparkDeviceAddress)index * arena->chunk_bytes),arena->chunk_bytes) != SPARK_STATUS_OK )
		{
			arena->failure_status = SPARK_STATUS_IO_ERROR;
			return(SPARK_STATUS_IO_ERROR);
		}
		arena->free_slots[arena->free_slot_count++] = arena->chunk_slots[index];
		arena->chunk_slots[index] = SPARK_WEIGHTD_SLOT_NONE;
		arena->chunk_handles[index] = 0;
		arena->pool_committed_bytes -= arena->chunk_bytes;
		return(SPARK_STATUS_OK);
	}
	if ( SparkDeviceMemoryUnmap(base + ((SparkDeviceAddress)index * arena->chunk_bytes),arena->chunk_bytes) != SPARK_STATUS_OK || SparkDeviceMemoryRelease(SparkWeightdMemoryOf(arena->chunk_handles[index])) != SPARK_STATUS_OK )
	{
		arena->failure_status = SPARK_STATUS_IO_ERROR;
		return(SPARK_STATUS_IO_ERROR);
	}
	arena->chunk_handles[index] = 0;
	arena->pool_committed_bytes -= arena->chunk_bytes;
	server->resident_bytes -= arena->chunk_bytes;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkWeightdEvictGroup(SparkWeightdServer *server,SparkWeightdArena *arena,uint32_t group_index)
{
	const SparkWeightdRangeGroup *group = &arena->manifest.groups[group_index];
	const SparkWeightdRange *range;
	uint32_t i,j,first,last;
	SparkStatus status;
	if ( arena->pool_export_handle != 0 )
		return(SPARK_STATUS_BUSY);
	if ( arena->leases->pins[group_index] != 0u )
		return(SPARK_STATUS_BUSY);
	for (i=0u; i<group->range_count; i++)
	{
		range = &arena->manifest.ranges[group->first_range + i];
		first = (uint32_t)(range->offset / arena->chunk_bytes);
		last = (uint32_t)((range->offset + range->bytes - 1u) / arena->chunk_bytes);
		for (j=first; j<=last; j++)
		{
			arena->chunk_refs[j]--;
			if ( arena->chunk_refs[j] == 0u )
			{
				status = SparkWeightdFreeChunk(server,arena,j);
				if ( status != SPARK_STATUS_OK )
					SPARK_RETURN(status);
			}
		}
		arena->expert_present_bytes -= range->bytes;
	}
	arena->experts[group_index].present = 0u;
	arena->epoch++;
	if ( arena->epoch_device != 0 )
		SPARK_RETURN(SparkWeightdDeviceWrite(arena->epoch_device,&arena->epoch,sizeof(uint64_t)));
	return(SPARK_STATUS_OK);
}

static uint64_t SparkWeightdAcquisitionBytes(const SparkWeightdArena *arena)
{
	uint64_t bytes = arena->pool_committed_bytes;
	uint32_t i;
	for (i=0u; i<arena->chunk_count; i++)
		if ( arena->needed_chunks[i] != 0u && arena->chunk_handles[i] == 0 )
			bytes += arena->chunk_bytes;
	return(bytes);
}

static void SparkWeightdLogMemoryHolders(const SparkWeightdServer *server,const SparkWeightdArena *arena,const char *reason,uint64_t need)
{
	uint32_t i;
	fprintf(stderr,"weightd acquire refused (%s): model=%s gen=%llu need=%llu resident=%llu ceiling=%llu holders:",
	    reason,arena->identity.model,(unsigned long long)arena->generation,(unsigned long long)need,
	    (unsigned long long)server->resident_bytes,(unsigned long long)SparkWeightdArenaCeiling(server));
	for (i=0u; i<server->arena_count; i++)
		fprintf(stderr," [%s gen=%llu ref=%u bytes=%llu]",server->arenas[i].identity.model,
		    (unsigned long long)server->arenas[i].generation,server->arenas[i].refcount,
		    (unsigned long long)SparkWeightdArenaResidentBytes(&server->arenas[i]));
	fprintf(stderr,"\n");
}

static SparkStatus SparkWeightdAcquireBudget(SparkWeightdServer *server,SparkWeightdArena *arena)
{
	uint64_t retained = 0u,other = server->resident_bytes - SparkWeightdArenaResidentBytes(arena),bytes,oldest,budget;
	uint32_t i,victim;
	SparkStatus status;
	budget = arena->pool_export_handle != 0
	    ? (arena->chunk_bytes * (uint64_t)arena->chunk_count)
	    : arena->expert_pool_bytes;
	memset(arena->needed_chunks,0,arena->chunk_count);
	for (i=0u; i<arena->manifest.group_count; i++)
		if ( arena->leases->pins[i] != 0u )
			SparkWeightdMarkGroupChunks(arena,i);
	for (i=0u; i<arena->chunk_count; i++)
		if ( arena->needed_chunks[i] != 0u )
			retained += arena->chunk_bytes;
	if ( retained > budget || other > SparkWeightdArenaCeiling(server) || retained > (SparkWeightdArenaCeiling(server) - other) )
	{
		SparkWeightdLogMemoryHolders(server,arena,"budget",retained);
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (;;)
	{
		bytes = SparkWeightdAcquisitionBytes(arena);
		if ( (bytes <= arena->preload_chunk_bytes ||
		    bytes - arena->preload_chunk_bytes <= arena->expert_pool_bytes) && bytes <= (SparkWeightdArenaCeiling(server) - other) )
			return(SPARK_STATUS_OK);
		victim = arena->manifest.group_count;
		oldest = UINT64_MAX;
		for (i=0u; i<arena->manifest.group_count; i++)
			if ( arena->experts[i].present != 0u && arena->leases->pins[i] == 0u && (victim == arena->manifest.group_count || arena->experts[i].last_use_ns < oldest) )
			{
				victim = i;
				oldest = arena->experts[i].last_use_ns;
			}
		if ( victim == arena->manifest.group_count )
		{
			SparkWeightdLogMemoryHolders(server,arena,"no_victim",bytes);
			return(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		status = SparkWeightdEvictGroup(server,arena,victim);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
	}
}


static SparkStatus SparkWeightdLoadRangeFromStaging(SparkWeightdArena *arena,
	const SparkWeightdRange *range,const uint8_t *staging,uint64_t staging_base)
{
	SparkCk128Context context;
	uint8_t digest[16];
	const uint8_t *source;
	source = staging + (range->offset - staging_base);
	SparkCk128Initialize(&context);
	SparkCk128Update(&context,source,(size_t)range->bytes);
	SparkCk128Finalize(&context,digest);
	if ( memcmp(digest,range->digest,sizeof(digest)) != 0 )
		return(SPARK_STATUS_HASH_MISMATCH);
	if ( SparkWeightdDeviceWrite((uint8_t *)arena->device_base + range->offset,source,range->bytes) != SPARK_STATUS_OK )
	{
		fprintf(stderr,"WD-LOADRANGE-FAIL write dst_off=%llu bytes=%llu gpu=%s\n",
			(unsigned long long)range->offset,
			(unsigned long long)range->bytes,SparkGpuGetErrorString(SparkGpuGetLastError()));
		return(SPARK_STATUS_IO_ERROR);
	}
	return(SPARK_STATUS_OK);
}

typedef struct SparkWeightdLeaseSink
{
	SparkWeightdServer *server;
	SparkWeightdArena *arena;
	const SparkWeightdRange **ranges;
	pthread_mutex_t *pace;
	SparkCk128Context context;
} SparkWeightdLeaseSink;

typedef struct SparkWeightdLoadWork
{
	SparkWeightdServer *server;
	SparkWeightdArena *arena;
	SparkWeightdDirect *direct;
	pthread_mutex_t *pace;
	const SparkWeightdRange **ranges;
	uint32_t count;
	int32_t fd;
	uint32_t is_direct;
	SparkStatus status;
} SparkWeightdLoadWork;

static int SparkWeightdCompareRangeOffset(const void *left,const void *right)
{
	const SparkWeightdRange *a = *(const SparkWeightdRange *const *)left;
	const SparkWeightdRange *b = *(const SparkWeightdRange *const *)right;
	return(a->offset < b->offset ? -1 : a->offset > b->offset);
}

static SparkStatus SparkWeightdLeaseSinkRange(void *context,uint32_t span_index,uint64_t span_offset,const uint8_t *data,uint64_t bytes)
{
	SparkWeightdLeaseSink *sink = context;
	const SparkWeightdRange *range = sink->ranges[span_index];
	uint8_t digest[16];
	SparkStatus paced;
	pthread_mutex_lock(sink->pace);
	paced = SparkWeightdServerPace(sink->server,bytes);
	pthread_mutex_unlock(sink->pace);
	if ( paced != SPARK_STATUS_OK )
		SPARK_RETURN(paced);
	if ( span_offset == 0u && bytes == range->bytes )
		return(SparkWeightdLoadRangeFromStaging(sink->arena,range,data,range->offset));
	if ( span_offset == 0u )
		SparkCk128Initialize(&sink->context);
	SparkCk128Update(&sink->context,data,(size_t)bytes);
	if ( SparkWeightdDeviceWrite((uint8_t *)sink->arena->device_base + range->offset + span_offset,data,bytes) != SPARK_STATUS_OK )
	{
		fprintf(stderr,"WD-LOADRANGE-FAIL write dst_off=%llu bytes=%llu gpu=%s\n",
			(unsigned long long)(range->offset + span_offset),
			(unsigned long long)bytes,SparkGpuGetErrorString(SparkGpuGetLastError()));
		return(SPARK_STATUS_IO_ERROR);
	}
	if ( span_offset + bytes == range->bytes )
	{
		SparkCk128Finalize(&sink->context,digest);
		if ( memcmp(digest,range->digest,sizeof(digest)) != 0 )
			return(SPARK_STATUS_HASH_MISMATCH);
	}
	return(SPARK_STATUS_OK);
}

static void *SparkWeightdLoadWorker(void *context)
{
	SparkWeightdLoadWork *work = context;
	SparkWeightdDirectSpan *spans = calloc(work->count,sizeof(*spans));
	SparkWeightdLeaseSink sink;
	uint32_t i;
	if ( spans == 0 )
	{
		work->status = SPARK_STATUS_CAPACITY_EXCEEDED;
		return(0);
	}
	for (i=0u; i<work->count; i++)
	{
		spans[i].offset = work->ranges[i]->offset;
		spans[i].bytes = work->ranges[i]->bytes;
	}
	memset(&sink,0,sizeof(sink));
	sink.server = work->server;
	sink.arena = work->arena;
	sink.ranges = work->ranges;
	sink.pace = work->pace;
	work->status = SparkWeightdDirectStream(work->direct,work->fd,work->is_direct,spans,work->count,SparkWeightdLeaseSinkRange,&sink,0);
	free(spans);
	return(0);
}

static SparkStatus SparkWeightdLoadRanges(SparkWeightdServer *server,SparkWeightdArena *arena,int32_t fd,uint32_t is_direct,const SparkWeightdRange **ranges,uint32_t count)
{
	SparkWeightdLoadWork works[SPARK_WEIGHTD_LOAD_WORKERS];
	pthread_t threads[SPARK_WEIGHTD_LOAD_WORKERS];
	pthread_mutex_t pace = PTHREAD_MUTEX_INITIALIZER;
	uint64_t total = 0u,share,taken = 0u;
	uint32_t i,first = 0u,workers,used = 0u,launched = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	if ( count == 0u )
		return(SPARK_STATUS_OK);
	qsort(ranges,count,sizeof(*ranges),SparkWeightdCompareRangeOffset);
	for (i=0u; i<count; i++)
		total += ranges[i]->bytes;
	workers = total / SPARK_WEIGHTD_LOAD_WORKER_MIN_BYTES < SPARK_WEIGHTD_LOAD_WORKERS ? (uint32_t)(total / SPARK_WEIGHTD_LOAD_WORKER_MIN_BYTES) : SPARK_WEIGHTD_LOAD_WORKERS;
	workers = workers != 0u ? workers : 1u;
	share = total / workers + 1u;
	for (i=0u; i<workers && status == SPARK_STATUS_OK; i++)
		if ( arena->direct[i] == 0 )
			status = SparkWeightdDirectCreate(SPARK_WEIGHTD_DIRECT_BLOCK_BYTES,SPARK_WEIGHTD_DIRECT_READERS,&arena->direct[i]);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	for (i=0u; i<count && used < workers; i++)
	{
		taken += ranges[i]->bytes;
		if ( taken >= share * (used + 1u) || i + 1u == count )
		{
			works[used] = (SparkWeightdLoadWork){server,arena,arena->direct[used],&pace,&ranges[first],i + 1u - first,fd,is_direct,SPARK_STATUS_OK};
			first = i + 1u;
			used++;
		}
	}
	for (i=1u; i<used; i++)
	{
		if ( pthread_create(&threads[launched],0,SparkWeightdLoadWorker,&works[i]) != 0 )
			break;
		launched++;
	}
	(void)SparkWeightdLoadWorker(&works[0]);
	for (i=1u + launched; i<used; i++)
		(void)SparkWeightdLoadWorker(&works[i]);
	for (i=0u; i<launched; i++)
		pthread_join(threads[i],0);
	for (i=0u; i<used; i++)
		if ( status == SPARK_STATUS_OK )
			status = works[i].status;
	SPARK_RETURN(status);
}

static SparkStatus SparkWeightdLoadLease(SparkWeightdServer *server,SparkWeightdArena *arena,int32_t fd,uint32_t is_direct,const SparkWeightdLease *lease)
{
	const SparkWeightdRangeGroup *group;
	const SparkWeightdRange **ranges;
	struct stat info;
	uint32_t i,j,count = 0u;
	SparkStatus status;
	if ( fstat(fd,&info) != 0 || info.st_dev != arena->pack_stat.st_dev || info.st_ino != arena->pack_stat.st_ino || info.st_size != arena->pack_stat.st_size || SparkWeightdPackMtimeNs(&info) != SparkWeightdPackMtimeNs(&arena->pack_stat) )
		return(SPARK_STATUS_HASH_MISMATCH);
	for (i=0u; i<lease->count; i++)
		if ( arena->experts[lease->groups[i]].present == 0u )
			count += arena->manifest.groups[lease->groups[i]].range_count;
	if ( count == 0u )
		return(SPARK_STATUS_OK);
	ranges = calloc(count,sizeof(*ranges));
	if ( ranges == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	count = 0u;
	for (i=0u; i<lease->count; i++)
	{
		if ( arena->experts[lease->groups[i]].present != 0u )
			continue;
		group = &arena->manifest.groups[lease->groups[i]];
		for (j=0u; j<group->range_count; j++)
			ranges[count++] = &arena->manifest.ranges[group->first_range + j];
	}
	status = SparkWeightdLoadRanges(server,arena,fd,is_direct,ranges,count);
	free(ranges);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	if ( fstat(fd,&info) != 0 || info.st_size != arena->pack_stat.st_size || SparkWeightdPackMtimeNs(&info) != SparkWeightdPackMtimeNs(&arena->pack_stat) )
		return(SPARK_STATUS_HASH_MISMATCH);
	return(SPARK_STATUS_OK);
}

static void SparkWeightdCommitLease(SparkWeightdArena *arena,const SparkWeightdLease *lease)
{
	const SparkWeightdRangeGroup *group;
	const SparkWeightdRange *range;
	uint32_t i,j,k,first,last,index;
	uint64_t now = SparkMonotonicNs();
	arena->last_use_ns = now;
	for (i=0u; i<lease->count; i++)
	{
		index = lease->groups[i];
		arena->experts[index].last_use_ns = now;
		if ( arena->experts[index].present != 0u )
			continue;
		group = &arena->manifest.groups[index];
		for (j=0u; j<group->range_count; j++)
		{
			range = &arena->manifest.ranges[group->first_range + j];
			first = (uint32_t)(range->offset / arena->chunk_bytes);
			last = (uint32_t)((range->offset + range->bytes - 1u) / arena->chunk_bytes);
			for (k=first; k<=last; k++)
				arena->chunk_refs[k]++;
			arena->expert_present_bytes += range->bytes;
		}
		arena->experts[index].present = 1u;
	}
}

static uint32_t SparkWeightdLeasePresent(const SparkWeightdArena *arena,const SparkWeightdLease *lease)
{
	uint32_t i;
	for (i=0u; i<lease->count; i++)
		if ( arena->experts[lease->groups[i]].present == 0u )
			return(0u);
	return(1u);
}

static SparkStatus SparkWeightdAcquireLoad(SparkWeightdServer *server,SparkWeightdArena *arena,const SparkWeightdLease *lease)
{
	uint32_t i,is_direct = 0u;
	int32_t fd;
	SparkStatus status;
	memset(arena->created_chunks,0,arena->chunk_count);
	status = SparkWeightdAcquireBudget(server,arena);
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr,"ACQUIRE-LOAD-STAGE stage=budget status=%u\n",(unsigned)status);
		SPARK_RETURN(status);
	}
	if ( arena->slot_handles == 0 )
	{
		uint64_t missing = 0u;
		for (i=0u; i<arena->chunk_count; i++)
			if ( arena->needed_chunks[i] != 0u && arena->chunk_handles[i] == 0 )
				missing += arena->chunk_bytes;
		status = missing != 0u ? SparkWeightdNodeMemoryAdmit(server->meminfo_path,missing,"expert chunks",arena->identity.model) : SPARK_STATUS_OK;
		if ( status != SPARK_STATUS_OK )
		{
			fprintf(stderr,"ACQUIRE-LOAD-STAGE stage=node_memory status=%u\n",(unsigned)status);
			SPARK_RETURN(status);
		}
	}
	for (i=0u; i<arena->chunk_count; i++)
		if ( arena->needed_chunks[i] != 0u && arena->chunk_handles[i] == 0 )
		{
			status = SparkWeightdArenaChunkEnsure(server,arena,i,i);
			if ( status != SPARK_STATUS_OK )
			{
				fprintf(stderr,"ACQUIRE-LOAD-STAGE stage=chunk_ensure index=%u status=%u\n",i,(unsigned)status);
				SPARK_RETURN(status);
			}
		}
	fd = SparkWeightdDirectOpen(arena->pack_path,&is_direct);
	if ( fd < 0 )
	{
		fprintf(stderr,"ACQUIRE-LOAD-STAGE stage=open_pack path=%s errno=%d\n",arena->pack_path,errno);
		return(SPARK_STATUS_IO_ERROR);
	}
	status = SparkWeightdLoadLease(server,arena,fd,is_direct,lease);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"ACQUIRE-LOAD-STAGE stage=load_lease status=%u\n",(unsigned)status);
	else if ( SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr,"ACQUIRE-LOAD-STAGE stage=load_complete cuda=%d\n",(int)SparkGpuGetLastError());
		status = SPARK_STATUS_IO_ERROR;
	}
	(void)close(fd);
	if ( status == SPARK_STATUS_OK )
		SparkWeightdCommitLease(arena,lease);
	SPARK_RETURN(status);
}

static SparkStatus SparkWeightdRecordKey(SparkWeightdArena *arena,uint32_t layer,uint32_t expert)
{
	const SparkWeightdRangeGroup *group = SparkWeightdManifestFind(&arena->manifest,layer,expert);
	uint32_t index;
	if ( group == 0 )
		return SPARK_STATUS_SCHEMA_ERROR;
	if ( arena->recorded_groups == 0 )
	{
		arena->recorded_groups = (uint8_t *)calloc(arena->manifest.group_count,1u);
		if ( arena->recorded_groups == 0 )
			return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	index = (uint32_t)(group - arena->manifest.groups);
	if ( arena->recorded_groups[index] != 0u )
		return SPARK_STATUS_OK;
	if ( arena->recorded_count == arena->recorded_capacity )
	{
		uint32_t capacity = arena->recorded_capacity != 0u ?
			arena->recorded_capacity * 2u : 1024u;
		uint64_t *grown = (uint64_t *)realloc(arena->recorded_keys,
			(size_t)capacity * sizeof(*grown));
		if ( grown == 0 )
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		arena->recorded_keys = grown;
		arena->recorded_capacity = capacity;
	}
	arena->recorded_groups[index] = 1u;
	arena->recorded_keys[arena->recorded_count++] = ((uint64_t)layer << 32u) | expert;
	return SPARK_STATUS_OK;
}

static void SparkWeightdForgetKeys(SparkWeightdArena *arena,uint32_t original_count)
{
	while ( arena->recorded_count > original_count )
	{
		uint64_t key = arena->recorded_keys[--arena->recorded_count];
		const SparkWeightdRangeGroup *group = SparkWeightdManifestFind(&arena->manifest,
			(uint32_t)(key >> 32u),(uint32_t)key);
		if ( group != 0 && arena->recorded_groups != 0 )
			arena->recorded_groups[group - arena->manifest.groups] = 0u;
	}
}

static SparkStatus SparkWeightdRecordWorkingSet(SparkWeightdArena *arena,
	const SparkWeightdExpertKey *keys,uint32_t count)
{
	char path[SPARK_WEIGHTD_PATH_BYTES + 8u],temporary[SPARK_WEIGHTD_PATH_BYTES + 16u] = {0};
	uint32_t (*pairs)[2] = 0;
	uint32_t i,index,original_count = arena->recorded_count;
	SparkStatus status = SPARK_STATUS_IO_ERROR;
	int fd = -1;
	for (i=0u; i<count; i++)
	{
		status = SparkWeightdRecordKey(arena,keys[i].layer,keys[i].expert);
		if ( status != SPARK_STATUS_OK )
			goto failed;
	}
	status = SPARK_STATUS_IO_ERROR;
	if ( arena->recorded_count == original_count )
		return SPARK_STATUS_OK;
	if ( snprintf(path,sizeof(path),"%s.wset",arena->pack_path) >= (int)sizeof(path) ||
		snprintf(temporary,sizeof(temporary),"%s.XXXXXX",path) >= (int)sizeof(temporary) )
		goto failed;
	pairs = calloc((size_t)arena->recorded_count,sizeof(*pairs));
	if ( pairs == 0 )
	{
		status = SPARK_STATUS_CAPACITY_EXCEEDED;
		goto failed;
	}
	for (index=0u; index<arena->recorded_count; index++)
	{
		pairs[index][0] = (uint32_t)(arena->recorded_keys[index] >> 32u);
		pairs[index][1] = (uint32_t)arena->recorded_keys[index];
	}
	fd = mkstemp(temporary);
	if ( fd < 0 )
		goto failed;
	status = SparkIoWriteAll(fd,pairs,(size_t)arena->recorded_count * sizeof(*pairs));
	if ( close(fd) != 0 && status == SPARK_STATUS_OK )
		status = SPARK_STATUS_IO_ERROR;
	fd = -1;
	if ( status != SPARK_STATUS_OK || rename(temporary,path) != 0 )
	{
		(void)unlink(temporary);
		status = SPARK_STATUS_IO_ERROR;
		goto failed;
	}
	free(pairs);
	return SPARK_STATUS_OK;
failed:
	if ( fd >= 0 )
	{
		(void)close(fd);
		(void)unlink(temporary);
	}
	free(pairs);
	SparkWeightdForgetKeys(arena,original_count);
	fprintf(stderr,"weightd: recording failed pack=%s status=%d\n",arena->pack_path,(int)status);
	return status;
}

static SparkStatus SparkWeightdLoadRecordedWorkingSet(SparkWeightdArena *arena)
{
	char path[SPARK_WEIGHTD_PATH_BYTES + 8u];
	uint32_t pairs[512];
	int fd;
	ssize_t got;
	SparkStatus status = SPARK_STATUS_OK;
	if ( snprintf(path,sizeof(path),"%s.wset",arena->pack_path) >= (int)sizeof(path) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	fd = open(path,O_RDONLY | O_CLOEXEC);
	if ( fd < 0 )
		return errno == ENOENT ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	while ( status == SPARK_STATUS_OK )
	{
		size_t fill = 0u,index,count;
		while ( fill < sizeof(pairs) )
		{
			got = read(fd,(uint8_t *)pairs + fill,sizeof(pairs) - fill);
			if ( got < 0 && errno == EINTR )
				continue;
			if ( got < 0 )
			{
				status = SPARK_STATUS_IO_ERROR;
				break;
			}
			if ( got == 0 )
				break;
			fill += (size_t)got;
		}
		if ( status != SPARK_STATUS_OK || fill == 0u )
			break;
		if ( (fill % (2u * sizeof(uint32_t))) != 0u )
		{
			status = SPARK_STATUS_SCHEMA_ERROR;
			break;
		}
		count = fill / (2u * sizeof(uint32_t));
		for (index=0u; index<count; index++)
		{
			status = SparkWeightdRecordKey(arena,pairs[2u * index],pairs[2u * index + 1u]);
			if ( status != SPARK_STATUS_OK )
				break;
		}
	}
	if ( arena->recorded_count == 0u && status == SPARK_STATUS_OK )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( close(fd) != 0 && status == SPARK_STATUS_OK )
		status = SPARK_STATUS_IO_ERROR;
	fprintf(stderr,"WD-WSET loaded=%u status=%d path=%s\n",arena->recorded_count,(int)status,path);
	return status;
}

static SparkStatus SparkWeightdAcquireWorkingSet(SparkWeightdServer *server,SparkWeightdConnection *connection,SparkWeightdArena *arena,const SparkWeightdExpertKey *keys,uint32_t count,uint64_t *identifier)
{
	const SparkWeightdLease *lease;
	SparkStatus status;
	uint32_t i;
	if ( arena->lazy == 0u )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	if ( arena->failure_status != SPARK_STATUS_OK )
	{
		static uint64_t arena_fail_count_,arena_fail_shown_;
		arena_fail_count_++;
		if ( arena_fail_shown_ < 8u || (arena_fail_count_ % 100000u) == 0u )
			fprintf(stderr,
				"ACQUIRE-ARENA-FAILED count=%llu sticky_status=%u layer0=%u key_count=%u\n",
				(unsigned long long)arena_fail_count_,
				(unsigned)arena->failure_status,
				count != 0u ? (unsigned)keys[0].layer : 0u,count);
		arena_fail_shown_++;
		return(arena->failure_status);
	}
	{
		uint32_t lease_lane = SparkWeightdConnectionLane(connection);
		status = SparkWeightdLeaseAcquire(arena->leases,connection->owner,lease_lane,keys,count,identifier);
	}
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	lease = SparkWeightdLeaseFind(arena->leases,connection->owner,*identifier);
	if ( lease != 0 && SparkWeightdLeasePresent(arena,lease) != 0u )
	{
		SparkWeightdCommitLease(arena,lease);
		return(SPARK_STATUS_OK);
	}
	status = SparkWeightdAcquireLoad(server,arena,lease);
	if ( status == SPARK_STATUS_OK )
		SPARK_RETURN(status);
	{
		static uint64_t acquire_fail_count_,acquire_fail_shown_;
		uint64_t retained_bytes = 0u;
		for (i=0u; i<arena->chunk_count; i++)
			if ( arena->needed_chunks[i] != 0u )
				retained_bytes += arena->chunk_bytes;
		acquire_fail_count_++;
		if ( acquire_fail_shown_ < 8u || (acquire_fail_count_ % 100000u) == 0u )
			fprintf(stderr,"ACQUIRE-FAIL count=%llu layer0=%u expert0=%u key_count=%u status=%u budget: pool=%llu retained=%llu arena=%llu other_resident=%llu device_max=%llu chunk_count=%u\n",
				(unsigned long long)acquire_fail_count_,count != 0u ? (unsigned)keys[0].layer : 0u,count != 0u ? (unsigned)keys[0].expert : 0u,
				count,(unsigned)status,(unsigned long long)arena->expert_pool_bytes,(unsigned long long)retained_bytes,
				(unsigned long long)(arena->chunk_bytes * (uint64_t)arena->chunk_count),
				(unsigned long long)(server->resident_bytes - SparkWeightdArenaResidentBytes(arena)),
				(unsigned long long)SparkWeightdArenaCeiling(server),arena->chunk_count);
		acquire_fail_shown_++;
	}
	for (i=0u; i<arena->chunk_count; i++)
		if ( arena->created_chunks[i] != 0u && SparkWeightdFreeChunk(server,arena,i) != SPARK_STATUS_OK )
			status = SPARK_STATUS_IO_ERROR;
	(void)SparkWeightdLeaseRelease(arena->leases,connection->owner,*identifier);
	*identifier = 0u;
	SPARK_RETURN(status);
}

static void SparkWeightdServerCloseStagedFds(SparkWeightdConnection *connection)
{
    uint32_t index;
    for (index = 0u; index < connection->response_fd_count; index++)
    {
        (void)close(connection->response_fds[index]);
    }
    connection->response_fd_count = 0u;
}

static SparkStatus SparkWeightdServerExportOne(SparkWeightdConnection *connection,void *handle)
{
	int32_t fd = -1;
	if ( connection->response_fd_count >= SPARK_WEIGHTD_EXPORT_BATCH_MAX )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkDeviceMemoryExport(SparkWeightdMemoryOf(handle),&fd) != SPARK_STATUS_OK || fd < 0 )
		return(SPARK_STATUS_IO_ERROR);
	if ( fcntl(fd,F_SETFD,FD_CLOEXEC) != 0 )
	{
		(void)close(fd);
		return(SPARK_STATUS_IO_ERROR);
	}
	connection->response_fds[connection->response_fd_count++] = fd;
	return(SPARK_STATUS_OK);
}

static void SparkWeightdServerExportBatch(SparkWeightdServer *server,
    SparkWeightdConnection *connection,
    const SparkWeightdIpcExport *request,
    SparkWeightdIpcExportResult *result)
{
    const SparkWeightdArena *arena = 0;
    uint32_t index;
    uint32_t count;

    result->arena_generation = request->arena_generation;
    result->batch_offset = request->batch_offset;
    for (index = 0u; index < connection->attach_count; index++)
    {
        if (connection->attaches[index].arena_generation ==
                request->arena_generation &&
            connection->attaches[index].arena_slot < server->arena_count)
        {
            arena = &server->arenas[connection->attaches[index].arena_slot];
            break;
        }
    }
    if (arena == 0 || arena->generation != request->arena_generation)
    {
        result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return;
    }
    if (arena->lazy != 0u || request->batch_offset >= arena->chunk_count)
    {
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return;
    }
    count = arena->chunk_count - request->batch_offset;
    if (count > SPARK_WEIGHTD_EXPORT_BATCH_MAX)
    {
        count = SPARK_WEIGHTD_EXPORT_BATCH_MAX;
    }
    for (index = 0u; index < count; index++)
    {
        if (arena->chunk_handles[request->batch_offset + index] == 0)
        {
            result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
            return;
        }
    }
    for (index = 0u; index < count; index++)
    {
        if (SparkWeightdServerExportOne(connection,arena->chunk_handles[request->batch_offset + index]) != SPARK_STATUS_OK)
        {
            SparkWeightdServerCloseStagedFds(connection);
            result->status = SPARK_STATUS_IO_ERROR;
            return;
        }
    }
    result->chunk_bytes = arena->chunk_bytes;
    result->chunk_count = arena->chunk_count;
    result->batch_count = count;
    result->status = (uint32_t)SPARK_STATUS_OK;
}

static void SparkWeightdServerExportLease(SparkWeightdServer *server,SparkWeightdConnection *connection,const SparkWeightdIpcExportLease *request,SparkWeightdIpcExportLeaseResult *result)
{
	SparkWeightdArena *arena = SparkWeightdAttachedArena(server,connection,request->arena_generation);
	const SparkWeightdLease *lease;
	uint32_t i,ordinal = 0u,count = 0u;
	result->base.arena_generation = request->arena_generation;
	result->base.batch_offset = request->batch_offset;
	result->lease_identifier = request->lease_identifier;
	result->base.status = SPARK_STATUS_NOT_FOUND;
	if ( arena == 0 || arena->lazy == 0u )
		return;
	lease = SparkWeightdLeaseFind(arena->leases,connection->owner,request->lease_identifier);
	if ( lease == 0 )
		return;
	result->base.status = SPARK_STATUS_INVALID_ARGUMENT;
	if ( request->reserved0 != 0u || arena->failure_status != SPARK_STATUS_OK )
		return;
	if ( arena->pool_export_handle != 0 )
	{
		result->lease_chunk_count = 0u;
		result->base.chunk_bytes = arena->chunk_bytes;
		result->base.chunk_count = arena->chunk_count;
		result->base.batch_count = 0u;
		result->base.status = SPARK_STATUS_OK;
		return;
	}
	memset(arena->needed_chunks,0,arena->chunk_count);
	for (i=0u; i<lease->count; i++)
		SparkWeightdMarkGroupChunks(arena,lease->groups[i]);
	for (i=0u; i<arena->chunk_count; i++)
		count += arena->needed_chunks[i] != 0u;
	if ( request->batch_offset >= count )
		return;
	result->lease_chunk_count = count;
	for (i=0u; i<arena->chunk_count && connection->response_fd_count<SPARK_WEIGHTD_EXPORT_BATCH_MAX; i++)
	{
		if ( arena->needed_chunks[i] == 0u || ordinal++ < request->batch_offset )
			continue;
		result->chunk_indices[connection->response_fd_count] = i;
		if ( arena->chunk_handles[i] == 0 || SparkWeightdServerExportOne(connection,arena->chunk_handles[i]) != SPARK_STATUS_OK )
		{
			SparkWeightdServerCloseStagedFds(connection);
			result->base.status = SPARK_STATUS_IO_ERROR;
			return;
		}
	}
	result->base.chunk_bytes = arena->chunk_bytes;
	result->base.chunk_count = arena->chunk_count;
	result->base.batch_count = connection->response_fd_count;
	result->base.status = SPARK_STATUS_OK;
}


static uint32_t SparkWeightdServerOnSlotExport(SparkWeightdServer *server,SparkWeightdConnection *connection,const uint8_t *request_bytes,uint8_t *response,uint32_t result_kind,uint64_t request_id)
{
	const SparkWeightdIpcSlotExport *request = (const SparkWeightdIpcSlotExport *)request_bytes;
	SparkWeightdIpcSlotExportResult *result = (SparkWeightdIpcSlotExportResult *)response;
	SparkWeightdArena *arena;
	uint32_t index;
	memset(result,0,sizeof(*result));
	SparkWeightdBuildHeader(response,result_kind,request_id);
	result->arena_generation = request->arena_generation;
	result->slot_offset = request->slot_offset;
	result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
	arena = SparkWeightdAttachedArena(server,connection,request->arena_generation);
	if ( arena == 0 || arena->lazy == 0u )
		return(sizeof(*result));
	result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
	if ( request->reserved0 != 0u || arena->failure_status != SPARK_STATUS_OK || (arena->slot_count != 0u && request->slot_offset >= arena->slot_count) || (arena->slot_count == 0u && request->slot_offset != 0u) )
		return(sizeof(*result));
	result->chunk_bytes = arena->chunk_bytes;
	result->slot_count = arena->slot_count;
	for ( index = request->slot_offset; index < arena->slot_count && connection->response_fd_count < SPARK_WEIGHTD_EXPORT_BATCH_MAX; index++ )
		if ( SparkWeightdServerExportOne(connection,arena->slot_handles[index]) != SPARK_STATUS_OK )
		{
			SparkWeightdServerCloseStagedFds(connection);
			result->status = (uint32_t)SPARK_STATUS_IO_ERROR;
			return(sizeof(*result));
		}
	result->batch_count = connection->response_fd_count;
	result->status = (uint32_t)SPARK_STATUS_OK;
	return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnLeaseSlots(SparkWeightdServer *server,SparkWeightdConnection *connection,const uint8_t *request_bytes,uint8_t *response,uint32_t result_kind,uint64_t request_id)
{
	const SparkWeightdIpcLeaseSlots *request = (const SparkWeightdIpcLeaseSlots *)request_bytes;
	SparkWeightdIpcLeaseSlotsResult *result = (SparkWeightdIpcLeaseSlotsResult *)response;
	const SparkWeightdLease *lease;
	SparkWeightdArena *arena;
	uint32_t i,ordinal = 0u,count = 0u;
	memset(result,0,sizeof(*result));
	SparkWeightdBuildHeader(response,result_kind,request_id);
	result->arena_generation = request->arena_generation;
	result->lease_identifier = request->lease_identifier;
	result->batch_offset = request->batch_offset;
	result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
	arena = SparkWeightdAttachedArena(server,connection,request->arena_generation);
	if ( arena == 0 || arena->lazy == 0u )
		return(sizeof(*result));
	lease = SparkWeightdLeaseFind(arena->leases,connection->owner,request->lease_identifier);
	if ( lease == 0 )
		return(sizeof(*result));
	result->status = (uint32_t)SPARK_STATUS_UNSUPPORTED;
	if ( arena->slot_handles == 0 )
		return(sizeof(*result));
	result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
	if ( request->reserved0 != 0u || arena->failure_status != SPARK_STATUS_OK )
		return(sizeof(*result));
	memset(arena->needed_chunks,0,arena->chunk_count);
	for (i=0u; i<lease->count; i++)
		SparkWeightdMarkGroupChunks(arena,lease->groups[i]);
	for (i=0u; i<arena->chunk_count; i++)
		count += arena->needed_chunks[i] != 0u;
	if ( count == 0u || request->batch_offset >= count )
		return(sizeof(*result));
	result->lease_chunk_count = count;
	for (i=0u; i<arena->chunk_count && result->batch_count<SPARK_WEIGHTD_LEASE_SLOTS_BATCH_MAX; i++)
	{
		if ( arena->needed_chunks[i] == 0u || ordinal++ < request->batch_offset )
			continue;
		if ( arena->chunk_slots[i] >= arena->slot_count )
		{
			result->status = (uint32_t)SPARK_STATUS_IO_ERROR;
			result->batch_count = 0u;
			return(sizeof(*result));
		}
		result->chunk_indices[result->batch_count] = i;
		result->slot_indices[result->batch_count] = arena->chunk_slots[i];
		result->batch_count++;
	}
	result->status = (uint32_t)SPARK_STATUS_OK;
	return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnHello(SparkWeightdServer *server, SparkWeightdConnection *connection, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcHelloAck *ack = (SparkWeightdIpcHelloAck *)response;
    if (connection->hello_done != 0u)
    {
        return 0u;
    }
    if ( server->next_owner == UINT64_MAX )
        return(0u);
    connection->owner = ++server->next_owner;
    connection->hello_done = 1u;
    SparkWeightdBuildHeader(response, result_kind, request_id);
    ack->daemon_generation = server->daemon_generation;
    ack->resident_bytes = atomic_load_explicit(&server->published_resident_bytes,memory_order_acquire);
    ack->device_bytes_max = server->config.device_bytes_max;
    ack->status = (uint32_t)SPARK_STATUS_OK;
    ack->arena_count = atomic_load_explicit(&server->published_arena_count,memory_order_acquire);
    return SPARK_WEIGHTD_IPC_HELLO_ACK_BYTES;
}

static uint32_t SparkWeightdServerOnAttach(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcAttachResult *result =
        (SparkWeightdIpcAttachResult *)response;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    SparkWeightdServerAttachCold(server, connection,
        (const SparkWeightdIpcAttach *)request, result);
    return SPARK_WEIGHTD_IPC_ATTACH_RESULT_BYTES;
}

static uint32_t SparkWeightdServerOnExport(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcExportResult *result =
        (SparkWeightdIpcExportResult *)response;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    SparkWeightdServerExportBatch(server, connection,
        (const SparkWeightdIpcExport *)request, result);
    return SPARK_WEIGHTD_IPC_EXPORT_RESULT_BYTES;
}

static uint32_t SparkWeightdServerOnExportLease(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcExportLeaseResult *result = (SparkWeightdIpcExportLeaseResult *)response;
    memset(result,0,sizeof(*result));
    SparkWeightdBuildHeader(response,result_kind,request_id);
    SparkWeightdServerExportLease(server,connection,(const SparkWeightdIpcExportLease *)request,result);
    return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnAttachLazy(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcAttachLazyResult *result =
        (SparkWeightdIpcAttachLazyResult *)response;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    SparkWeightdServerAttachLazy(server, connection,
        (const SparkWeightdIpcAttachLazy *)request, result,
        ((const SparkWeightdIpcHeader *)request)->kind == SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED ? 1u : 0u);
    return SPARK_WEIGHTD_IPC_ATTACH_LAZY_RESULT_BYTES;
}

static uint32_t SparkWeightdServerOnEnsure(uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcEnsureResult *result =
        (SparkWeightdIpcEnsureResult *)response;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    result->status = SPARK_STATUS_UNSUPPORTED;
    return SPARK_WEIGHTD_IPC_ENSURE_RESULT_BYTES;
}

static uint32_t SparkWeightdServerOnAcquireOrRelease(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, const SparkWeightdIpcHeader *request_header, uint32_t result_kind, uint64_t request_id)
{
    const SparkWeightdIpcAcquire *acquire = (const SparkWeightdIpcAcquire *)request;
    const SparkWeightdIpcRelease *release = (const SparkWeightdIpcRelease *)request;
    SparkWeightdIpcAcquireResult *result = (SparkWeightdIpcAcquireResult *)response;
    uint64_t generation = request_header->kind == SPARK_WEIGHTD_IPC_KIND_ACQUIRE ? acquire->arena_generation : release->arena_generation;
    SparkWeightdArena *arena = SparkWeightdAttachedArena(server,connection,generation);
    memset(result,0,sizeof(*result));
    SparkWeightdBuildHeader(response,result_kind,request_id);
    result->arena_generation = generation;
    result->status = SPARK_STATUS_NOT_FOUND;
    if ( arena != 0 && arena->lazy != 0u )
    {
        if ( request_header->kind == SPARK_WEIGHTD_IPC_KIND_RELEASE )
        {
            result->lease_identifier = release->lease_identifier;
            result->status = SparkWeightdLeaseRelease(arena->leases,connection->owner,release->lease_identifier);
            arena->last_use_ns = SparkMonotonicNs();
        }
        else if ( acquire->reserved0 != 0u )
            result->status = SPARK_STATUS_INVALID_ARGUMENT;
        else
        {
            result->status = SparkWeightdAcquireWorkingSet(server,connection,arena,acquire->keys,acquire->count,&result->lease_identifier);
            if ( result->status == SPARK_STATUS_OK )
            {
                result->status = SparkWeightdRecordWorkingSet(arena,acquire->keys,acquire->count);
                if ( result->status != SPARK_STATUS_OK )
                {
                    SparkStatus released = SparkWeightdLeaseRelease(arena->leases,connection->owner,result->lease_identifier);
                    if ( released != SPARK_STATUS_OK )
                        arena->failure_status = released;
                    result->lease_identifier = 0u;
                }
            }
        }
    }
    result->resident_bytes = server->resident_bytes;
    return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnMeshActivity(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    const SparkWeightdIpcMeshActivity *activity =
        (const SparkWeightdIpcMeshActivity *)request;
    SparkWeightdIpcMeshActivityResult *result =
        (SparkWeightdIpcMeshActivityResult *)response;
    SparkStatus status;
    memset(result,0,sizeof(*result));
    SparkWeightdBuildHeader(response,result_kind,request_id);
    if ( activity->generation == 0u || activity->active > 1u ||
         activity->lane >= SPARK_WEIGHTD_MESH_MAX_LANES ||
         server->lane_owner[activity->lane] == 0u )
        status = SPARK_STATUS_INVALID_ARGUMENT;
    else if ( activity->active != 0u && (server->orphan_lanes & (1u << activity->lane)) != 0u )
        status = SPARK_STATUS_IO_ERROR;
    else if ( activity->active != 0u && connection->mesh_active != 0u )
        status = activity->generation == connection->mesh_generation ?
            SPARK_STATUS_DUPLICATE : SPARK_STATUS_BUSY;
    else if ( activity->active != 0u &&
              activity->generation <= connection->mesh_generation )
        status = SPARK_STATUS_INVALID_ARGUMENT;
    else if ( activity->active == 0u &&
             (connection->mesh_active == 0u ||
              activity->generation != connection->mesh_generation ||
              activity->lane != connection->mesh_lane) )
        status = SPARK_STATUS_INVALID_ARGUMENT;
    else
    {
        status = SparkWeightdMeshSetActivity(activity->lane,activity->active);
        if ( status == SPARK_STATUS_OK )
        {
            connection->mesh_generation = activity->generation;
            connection->mesh_active = activity->active;
            connection->mesh_lane = activity->lane;
            atomic_store_explicit(&connection->serving_until_ns,
                activity->active != 0u ? UINT64_MAX : SparkMonotonicNs() + SPARK_WEIGHTD_SERVING_LINGER_NS,
                memory_order_release);
        }
    }
    result->status = (uint32_t)status;
    return sizeof(*result);
}

static uint32_t SparkWeightdServerOnMeshStatus(SparkWeightdServer *server, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    const SparkWeightdIpcMeshStatus *query = (const SparkWeightdIpcMeshStatus *)request;
    SparkWeightdIpcMeshStatusResult *result = (SparkWeightdIpcMeshStatusResult *)response;
    uint32_t owned = atomic_load_explicit(&server->published_lane_owned,memory_order_acquire);
    uint32_t orphan = atomic_load_explicit(&server->published_lane_orphan,memory_order_acquire);
    uint32_t lane;
    memset(result,0,sizeof(*result));
    SparkWeightdBuildHeader(response,result_kind,request_id);
    result->layout = SPARK_WEIGHTD_MESH_STATUS_LAYOUT;
    result->layout_compat = SPARK_WEIGHTD_MESH_STATUS_LAYOUT_COMPAT;
    result->pid = (uint32_t)getpid();
    result->daemon_generation = server->daemon_generation;
    result->pair_rank = UINT32_MAX;
    if ( query->reserved != 0u || query->layout == 0u )
    {
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return sizeof(*result);
    }
    result->status = (uint32_t)SparkWeightdMeshStatusFill(result);
    for (lane=0u; lane<SPARK_WEIGHTD_MESH_MAX_LANES; lane++)
        result->lanes[lane].flags |= ((owned >> lane) & 1u) * SPARK_WEIGHTD_MESH_LANE_OWNED |
            ((orphan >> lane) & 1u) * SPARK_WEIGHTD_MESH_LANE_QUARANTINED;
    return sizeof(*result);
}

static uint32_t SparkWeightdMeshRangeInside(uint64_t offset,uint64_t length,uint64_t first,uint64_t end)
{
    return(offset >= first && length <= end - first && offset - first <= end - first - length ? 1u : 0u);
}

static uint32_t SparkWeightdMeshRangeInBand(uint64_t offset,uint64_t length,uint32_t band)
{
    uint64_t slots = (uint64_t)SPARK_WEIGHTD_MESH_SLOT_BYTES * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND;
    uint64_t cells = SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + (uint64_t)(SPARK_WEIGHTD_MESH_DOORBELL_CELL_BASE + 2u * band) * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
    return(SparkWeightdMeshRangeInside(offset,length,(uint64_t)band * slots,(uint64_t)(band + 1u) * slots) != 0u ||
        SparkWeightdMeshRangeInside(offset,length,SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band,0u),SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band,SPARK_WEIGHTD_MESH_RANKS_PER_BAND)) != 0u ||
        SparkWeightdMeshRangeInside(offset,length,cells,cells + 2u * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES) != 0u ||
        SparkWeightdMeshRangeInside(offset,length,SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band,0u),SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band,SPARK_WEIGHTD_MESH_RANKS_PER_BAND)) != 0u ||
        SparkWeightdMeshRangeInside(offset,length,SPARK_WEIGHTD_MESH_WAIT_ENTRY(band,0u),SPARK_WEIGHTD_MESH_WAIT_ENTRY(band,SPARK_WEIGHTD_MESH_RANKS_PER_BAND)) != 0u ? 1u : 0u);
}

static SparkStatus SparkWeightdMeshRangeAllowed(const SparkWeightdConnection *connection,const char *what,uint64_t offset,uint64_t length)
{
    uint32_t lane = SPARK_WEIGHTD_MESH_MAX_LANES;
    if (connection->mesh_active != 0u)
        lane = connection->mesh_lane;
    else if (connection->lane_mask != 0u && (connection->lane_mask & (connection->lane_mask - 1u)) == 0u)
        lane = (uint32_t)__builtin_ctz(connection->lane_mask);
    if (length == 0u || SparkWeightdMeshRangeInside(offset,length,0u,SPARK_WEIGHTD_MESH_REGION_BYTES) == 0u)
    {
        fprintf(stderr,"weightd mesh request refused: %s offset=%llu length=%llu lies outside the %llu-byte registered region\n",what,
            (unsigned long long)offset,(unsigned long long)length,(unsigned long long)SPARK_WEIGHTD_MESH_REGION_BYTES);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (lane >= SPARK_WEIGHTD_MESH_MAX_LANES)
    {
        fprintf(stderr,"weightd mesh request refused: %s from a connection that is neither mesh-active on a lane nor the owner of exactly one lane\n",what);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (SparkWeightdMeshRangeInBand(offset,length,2u * lane) == 0u &&
        SparkWeightdMeshRangeInBand(offset,length,2u * lane + 1u) == 0u)
    {
        fprintf(stderr,"weightd mesh request refused: %s offset=%llu length=%llu lies outside lane %u's bands\n",what,
            (unsigned long long)offset,(unsigned long long)length,lane);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return(SPARK_STATUS_OK);
}

static uint32_t SparkWeightdServerOnMeshWrite(const SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcMeshWriteResult *result =
        (SparkWeightdIpcMeshWriteResult *)response;
    const SparkWeightdIpcMeshWrite *write =
        (const SparkWeightdIpcMeshWrite *)request;
    SparkStatus status;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    status = SparkWeightdMeshRangeAllowed(connection,"write source",write->source_offset,write->length);
    if (status == SPARK_STATUS_OK)
        status = SparkWeightdMeshRangeAllowed(connection,"write destination",write->remote_offset,write->length);
    if (status != SPARK_STATUS_OK)
    {
        result->status = (uint32_t)status;
        return(sizeof(*result));
    }
    result->status = (uint32_t)SparkWeightdMeshPostWrite(
        write->peer_rank,
        SparkWeightdMeshBufferAddress() + write->source_offset,
        SparkWeightdMeshBufferLkey(),
        write->length,
        write->remote_offset);
    return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnMeshBroadcast(const SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcMeshBroadcastResult *result =
        (SparkWeightdIpcMeshBroadcastResult *)response;
    const SparkWeightdIpcMeshBroadcast *broadcast =
        (const SparkWeightdIpcMeshBroadcast *)request;
    SparkStatus status;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    status = SparkWeightdMeshRangeAllowed(connection,"broadcast source",broadcast->source_offset,broadcast->length);
    if (status == SPARK_STATUS_OK)
        status = SparkWeightdMeshRangeAllowed(connection,"broadcast destination",broadcast->remote_offset,broadcast->length);
    if (status == SPARK_STATUS_OK && broadcast->seq_remote_offset != 0u)
        status = SparkWeightdMeshRangeAllowed(connection,"broadcast sequence",broadcast->seq_remote_offset,sizeof(uint64_t));
    if (status != SPARK_STATUS_OK)
    {
        result->status = (uint32_t)status;
        return(sizeof(*result));
    }
    result->posted_count = SparkWeightdMeshBroadcast(
        broadcast->peer_mask,
        broadcast->source_offset,
        broadcast->length,
        broadcast->remote_offset,
        broadcast->seq_value,
        broadcast->seq_remote_offset);
    result->status = result->posted_count != 0u ?
        (uint32_t)SPARK_STATUS_OK :
        (uint32_t)SPARK_STATUS_BUSY;
    return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnDetach(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcDetachResult *result =
        (SparkWeightdIpcDetachResult *)response;
    const SparkWeightdIpcDetach *detach =
        (const SparkWeightdIpcDetach *)request;
    uint32_t index;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
    for (index = 0u; index < connection->attach_count; index++)
    {
        if (connection->attaches[index].arena_generation ==
            detach->arena_generation)
        {
            uint32_t arena_slot = connection->attaches[index].arena_slot;
            if ( arena_slot < server->arena_count && SparkWeightdArenaHasOwnerLeases(&server->arenas[arena_slot],connection->owner) != 0u )
            {
                result->status = SPARK_STATUS_BUSY;
                result->refcount = server->arenas[arena_slot].refcount;
                break;
            }
            SparkWeightdServerDetachRelease(server, connection, index);
            result->status = (uint32_t)SPARK_STATUS_OK;
            if (arena_slot < server->arena_count &&
                server->arenas[arena_slot].generation ==
                    detach->arena_generation)
            {
                result->refcount = server->arenas[arena_slot].refcount;
            }
            break;
        }
    }
    result->resident_bytes = server->resident_bytes;
    result->arena_count = server->arena_count;
    return SPARK_WEIGHTD_IPC_DETACH_RESULT_BYTES;
}

static void SparkWeightdKvPoolFree(SparkWeightdKvPool *pool)
{
	uint32_t index;
	for (index=0u; pool->chunk_handles != 0 && index<pool->chunk_count; index++)
		if ( pool->chunk_handles[index] != 0 )
			(void)SparkDeviceMemoryRelease(SparkWeightdMemoryOf(pool->chunk_handles[index]));
	free(pool->chunk_handles);
	if ( pool->metadata_map != 0 )
		(void)munmap(pool->metadata_map,(size_t)pool->metadata_bytes);
	if ( pool->metadata_fd >= 0 )
		(void)close(pool->metadata_fd);
	memset(pool,0,sizeof(*pool));
	pool->metadata_fd = -1;
}

static void SparkWeightdKvPoolRelease(SparkWeightdServer *server,uint32_t slot,const char *reason)
{
	SparkWeightdKvPool *pool = &server->kv_pools[slot];
	if ( pool->generation == 0u )
		return;
	server->kv_committed_bytes -= pool->chunk_bytes * pool->chunk_count;
	fprintf(stderr,"weightd kv pool released label=%s generation=%llu bytes=%llu reason=%s kv_committed=%llu kv_reserve=%llu\n",pool->label,
		(unsigned long long)pool->generation,(unsigned long long)(pool->chunk_bytes * pool->chunk_count),reason,
		(unsigned long long)server->kv_committed_bytes,(unsigned long long)server->config.kv_reserve_bytes);
	SparkWeightdKvPoolFree(pool);
	server->kv_pool_count--;
}

static uint32_t SparkWeightdKvPoolOldestDetached(const SparkWeightdServer *server,const SparkWeightdKvPool *keep)
{
	uint32_t index,oldest = SPARK_WEIGHTD_KV_POOL_COUNT_MAX;
	for (index=0u; index<SPARK_WEIGHTD_KV_POOL_COUNT_MAX; index++)
		if ( server->kv_pools[index].generation != 0u && &server->kv_pools[index] != keep && server->kv_pools[index].owner_connection == 0u &&
			(server->kv_pools[index].shared == 0u || server->kv_pools[index].holder_mask == 0u) &&
			(oldest == SPARK_WEIGHTD_KV_POOL_COUNT_MAX || server->kv_pools[index].detached_ns < server->kv_pools[oldest].detached_ns) )
			oldest = index;
	return(oldest);
}

uint64_t SparkWeightdServerKvMarginBytes(const SparkWeightdServer *server)
{
	return(server != 0 ? server->kv_margin_bytes : UINT64_MAX);
}

typedef struct SparkWeightdKvRoom
{
	uint64_t limit_free;
	uint64_t device_free;
	uint64_t memory_free;
	uint64_t memory_available;
} SparkWeightdKvRoom;

static uint64_t SparkWeightdKvRoomOf(const SparkWeightdServer *server,SparkWeightdKvRoom *room)
{
	uint64_t limit = SparkWeightdKvLimit(server),used = server->resident_bytes + server->kv_committed_bytes,total = 0u;
	room->limit_free = limit > server->kv_committed_bytes ? limit - server->kv_committed_bytes : 0u;
	room->device_free = used < server->config.device_bytes_max ? server->config.device_bytes_max - used : 0u;
	room->memory_available = 0u;
	if ( SparkWeightdMemInfoRead(server->meminfo_path,&total,&room->memory_available) != SPARK_STATUS_OK )
		room->memory_available = 0u;
	room->memory_free = room->memory_available > server->kv_margin_bytes ? room->memory_available - server->kv_margin_bytes : 0u;
	used = room->limit_free < room->device_free ? room->limit_free : room->device_free;
	return(used < room->memory_free ? used : room->memory_free);
}

static uint64_t SparkWeightdKvFreeBytes(const SparkWeightdServer *server)
{
	SparkWeightdKvRoom room;
	return(SparkWeightdKvRoomOf(server,&room));
}

static void SparkWeightdKvPoolLogGrow(SparkWeightdServer *server,SparkWeightdKvPool *pool,uint32_t before,uint32_t target,uint32_t created_failed)
{
	static const char *const reasons[] = {"","kv_limit","ceiling","memory_margin","allocation_failed"};
	SparkWeightdKvRoom room;
	uint32_t reason;
	(void)SparkWeightdKvRoomOf(server,&room);
	if ( pool->chunk_count >= target )
	{
		pool->short_reason = 0u;
		if ( pool->chunk_count > before )
			fprintf(stderr,"weightd kv capacity label=%s generation=%llu chunks=%u->%u of %u bytes=%llu kv_committed=%llu kv_limit=%llu mem_available=%llu margin_bytes=%llu\n",pool->label,
				(unsigned long long)pool->generation,before,pool->chunk_count,pool->chunk_capacity,(unsigned long long)(pool->chunk_bytes * pool->chunk_count),
				(unsigned long long)server->kv_committed_bytes,(unsigned long long)SparkWeightdKvLimit(server),(unsigned long long)room.memory_available,
				(unsigned long long)server->kv_margin_bytes);
		return;
	}
	reason = created_failed != 0u ? 4u : room.memory_free <= room.limit_free && room.memory_free <= room.device_free ? 3u : room.limit_free <= room.device_free ? 1u : 2u;
	if ( reason == pool->short_reason && pool->chunk_count == pool->short_chunks )
		return;
	pool->short_reason = reason;
	pool->short_chunks = pool->chunk_count;
	fprintf(stderr,"weightd kv capacity refused label=%s generation=%llu chunks=%u->%u of %u wanted=%u reason=%s kv_committed=%llu kv_limit=%llu device_free=%llu mem_available=%llu margin_bytes=%llu\n",
		pool->label,(unsigned long long)pool->generation,before,pool->chunk_count,pool->chunk_capacity,target - pool->chunk_count,reasons[reason],
		(unsigned long long)server->kv_committed_bytes,(unsigned long long)SparkWeightdKvLimit(server),(unsigned long long)room.device_free,
		(unsigned long long)room.memory_available,(unsigned long long)server->kv_margin_bytes);
}

static void SparkWeightdKvMakeRoom(SparkWeightdServer *server,const SparkWeightdKvPool *keep,uint64_t bytes)
{
	uint32_t victim;
	uint64_t floor;
	while ( SparkWeightdKvFreeBytes(server) < bytes )
	{
		victim = SparkWeightdKvPoolOldestDetached(server,keep);
		if ( victim == SPARK_WEIGHTD_KV_POOL_COUNT_MAX )
			break;
		SparkWeightdKvPoolRelease(server,victim,"evicted_detached");
	}
	floor = SparkWeightdKvFloor(server);
	if ( SparkWeightdKvFreeBytes(server) < bytes && server->kv_committed_bytes + bytes > floor )
		SparkWeightdServerReclaimColdWeights(server,server->kv_committed_bytes + bytes - floor);
}

static uint32_t SparkWeightdKvPoolGrow(SparkWeightdServer *server,SparkWeightdKvPool *pool,uint32_t target)
{
	uint64_t room;
	uint32_t grant,before = pool->chunk_count,created_failed = 0u;
	if ( target > pool->chunk_capacity )
		target = pool->chunk_capacity;
	if ( target <= pool->chunk_count )
	{
		pool->wanted_chunks = 0u;
		return(pool->chunk_count);
	}
	SparkWeightdKvMakeRoom(server,pool,(uint64_t)(target - pool->chunk_count) * pool->chunk_bytes);
	room = SparkWeightdKvFreeBytes(server) / pool->chunk_bytes;
	grant = target - pool->chunk_count < room ? target : pool->chunk_count + (uint32_t)room;
	if ( SparkWeightdDeviceOpen() != SPARK_STATUS_OK )
		return(pool->chunk_count);
	while ( pool->chunk_count < grant )
	{
		SparkDeviceMemoryHandle handle = 0u;
		if ( SparkDeviceMemoryCreate(&handle,pool->chunk_bytes,"weightd kv chunk") != SPARK_STATUS_OK )
		{
			created_failed = 1u;
			break;
		}
		pool->chunk_handles[pool->chunk_count++] = (void *)(uintptr_t)handle;
		server->kv_committed_bytes += pool->chunk_bytes;
	}
	SparkWeightdKvPoolLogGrow(server,pool,before,target,created_failed);
	pool->wanted_chunks = target > pool->chunk_count ? target - pool->chunk_count : 0u;
	return(pool->chunk_count);
}

static uint64_t SparkWeightdKvChunksFor(uint64_t bytes,uint64_t chunk_bytes)
{
	return(bytes / chunk_bytes + (bytes % chunk_bytes != 0u ? 1u : 0u));
}

static SparkStatus SparkWeightdKvPoolRequestValid(const SparkWeightdIpcKvPoolAttach *request)
{
	uint64_t granularity = 0u;
	uint32_t index,nonzero = 0u;
	for (index=0u; index<SPARK_WEIGHTD_KV_POOL_KEY_BYTES; index++)
		nonzero |= request->key[index];
	if ( nonzero == 0u || request->device_bytes == 0u || request->chunk_bytes == 0u || request->minimum_bytes > request->device_bytes ||
		request->metadata_bytes > SPARK_WEIGHTD_KV_POOL_METADATA_BYTES_MAX || SparkWeightdKvChunksFor(request->device_bytes,request->chunk_bytes) > SPARK_WEIGHTD_KV_POOL_CHUNKS_MAX ||
		memchr(request->label,'\0',sizeof(request->label)) == 0 || request->label[0] == '\0' )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkWeightdDeviceOpen() != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_MINIMUM,&granularity) != SPARK_STATUS_OK || granularity == 0u ||
		request->chunk_bytes % granularity != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static uint32_t SparkWeightdKvPoolFind(const SparkWeightdServer *server,const uint8_t key[SPARK_WEIGHTD_KV_POOL_KEY_BYTES])
{
	uint32_t index;
	for (index=0u; index<SPARK_WEIGHTD_KV_POOL_COUNT_MAX; index++)
		if ( server->kv_pools[index].generation != 0u && memcmp(server->kv_pools[index].key,key,SPARK_WEIGHTD_KV_POOL_KEY_BYTES) == 0 )
			return(index);
	return(SPARK_WEIGHTD_KV_POOL_COUNT_MAX);
}

static uint32_t SparkWeightdKvMinimumChunks(const SparkWeightdIpcKvPoolAttach *request)
{
	uint64_t chunks = SparkWeightdKvChunksFor(request->minimum_bytes,request->chunk_bytes);
	return(chunks == 0u ? 1u : (uint32_t)chunks);
}

static SparkStatus SparkWeightdKvPoolCreate(SparkWeightdServer *server,const SparkWeightdIpcKvPoolAttach *request,uint32_t *slot_out)
{
	SparkWeightdKvPool *pool;
	uint32_t slot,victim,attached;
	uint64_t budget;
	if ( (uint64_t)SparkWeightdKvMinimumChunks(request) * request->chunk_bytes > SparkWeightdKvLimit(server) )
	{
		attached = SparkWeightdAttachedArenaBudget(server,&budget);
		fprintf(stderr,"weightd kv pool refused label=%s: the minimum %llu bytes (%u chunks of %llu) exceed the KV limit %llu: kv_reserve=%llu, and %u attached arenas hold %llu of the %llu-byte ceiling%s\n",request->label,
			(unsigned long long)request->minimum_bytes,SparkWeightdKvMinimumChunks(request),(unsigned long long)request->chunk_bytes,(unsigned long long)SparkWeightdKvLimit(server),
			(unsigned long long)server->config.kv_reserve_bytes,attached,(unsigned long long)budget,(unsigned long long)server->config.device_bytes_max,
			server->config.kv_reserve_bytes == 0u ? "; weightd runs without --kv-reserve-bytes" : "");
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	while ( server->kv_pool_count >= SPARK_WEIGHTD_KV_POOL_COUNT_MAX )
	{
		victim = SparkWeightdKvPoolOldestDetached(server,0);
		if ( victim == SPARK_WEIGHTD_KV_POOL_COUNT_MAX )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		SparkWeightdKvPoolRelease(server,victim,"evicted_detached");
	}
	for (slot=0u; server->kv_pools[slot].generation != 0u; slot++)
		;
	server->kv_pool_count++;
	pool = &server->kv_pools[slot];
	memset(pool,0,sizeof(*pool));
	pool->metadata_fd = -1;
	memcpy(pool->key,request->key,sizeof(pool->key));
	memcpy(pool->label,request->label,sizeof(pool->label));
	pool->requested_bytes = request->device_bytes;
	pool->chunk_bytes = request->chunk_bytes;
	pool->metadata_bytes = request->metadata_bytes;
	pool->chunk_capacity = (uint32_t)((request->device_bytes + request->chunk_bytes - 1u) / request->chunk_bytes);
	pool->chunk_handles = (void **)calloc(pool->chunk_capacity,sizeof(void *));
	pool->generation = ++server->next_kv_pool_generation;
	if ( pool->chunk_handles != 0 && request->metadata_bytes != 0u )
	{
#if defined(__linux__)
		pool->metadata_fd = memfd_create("spark-kv-pool",MFD_CLOEXEC);
#else
		{
			char path[] = "/tmp/spark-kv-pool-XXXXXX";
			pool->metadata_fd = mkstemp(path);
			if ( pool->metadata_fd >= 0 )
			{
				(void)unlink(path);
				(void)fcntl(pool->metadata_fd,F_SETFD,FD_CLOEXEC);
			}
		}
#endif
	}
	if ( pool->chunk_handles == 0 || (request->metadata_bytes != 0u && (pool->metadata_fd < 0 || ftruncate(pool->metadata_fd,(off_t)request->metadata_bytes) != 0)) )
	{
		SparkWeightdKvPoolRelease(server,slot,"create_failed");
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	(void)SparkWeightdKvPoolGrow(server,pool,SparkWeightdKvMinimumChunks(request));
	pool->wanted_chunks = pool->chunk_count < SparkWeightdKvMinimumChunks(request) ? SparkWeightdKvMinimumChunks(request) - pool->chunk_count : 0u;
	*slot_out = slot;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkWeightdKvPoolAdmit(SparkWeightdServer *server,SparkWeightdConnection *connection,const SparkWeightdIpcKvPoolAttach *request,uint32_t *slot_out,uint32_t *reattached)
{
	SparkWeightdKvPool *pool;
	uint32_t slot;
	SparkStatus status;
	*reattached = 0u;
	status = SparkWeightdKvPoolRequestValid(request);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	slot = SparkWeightdKvPoolFind(server,request->key);
	if ( slot != SPARK_WEIGHTD_KV_POOL_COUNT_MAX && (server->kv_pools[slot].owner_connection != 0u || server->kv_pools[slot].shared != 0u) )
	{
		fprintf(stderr,"weightd kv pool refused label=%s: pool generation=%llu is attached by another connection\n",request->label,(unsigned long long)server->kv_pools[slot].generation);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if ( slot != SPARK_WEIGHTD_KV_POOL_COUNT_MAX && (server->kv_pools[slot].requested_bytes != request->device_bytes || server->kv_pools[slot].chunk_bytes != request->chunk_bytes ||
		server->kv_pools[slot].metadata_bytes != request->metadata_bytes || server->kv_pools[slot].chunk_count < SparkWeightdKvMinimumChunks(request)) )
	{
		SparkWeightdKvPoolRelease(server,slot,"resized");
		slot = SPARK_WEIGHTD_KV_POOL_COUNT_MAX;
	}
	if ( slot == SPARK_WEIGHTD_KV_POOL_COUNT_MAX )
	{
		status = SparkWeightdKvPoolCreate(server,request,&slot);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
	}
	else
		*reattached = 1u;
	pool = &server->kv_pools[slot];
	pool->owner_connection = (uint32_t)(connection - server->connections) + 1u;
	pool->detached_ns = 0u;
	connection->kv_pool_count++;
	*slot_out = slot;
	fprintf(stderr,"weightd kv pool attached label=%s generation=%llu reattached=%u bytes=%llu of %llu chunks=%u/%u chunk_bytes=%llu metadata_bytes=%llu kv_committed=%llu kv_reserve=%llu kv_limit=%llu margin_bytes=%llu\n",
		pool->label,(unsigned long long)pool->generation,*reattached,(unsigned long long)(pool->chunk_bytes * pool->chunk_count),(unsigned long long)pool->requested_bytes,
		pool->chunk_count,pool->chunk_capacity,(unsigned long long)pool->chunk_bytes,(unsigned long long)pool->metadata_bytes,(unsigned long long)server->kv_committed_bytes,
		(unsigned long long)server->config.kv_reserve_bytes,(unsigned long long)SparkWeightdKvLimit(server),(unsigned long long)server->kv_margin_bytes);
	return(SPARK_STATUS_OK);
}

static uint32_t SparkWeightdKvPoolHolder(const SparkWeightdKvPool *pool,uint32_t owner);

static void SparkWeightdKvPoolDetachConnection(SparkWeightdServer *server,uint32_t connection_index)
{
	SparkWeightdConnection *connection = &server->connections[connection_index];
	uint32_t index,holder,freed;
	for (index=0u; index<SPARK_WEIGHTD_KV_POOL_COUNT_MAX && connection->kv_pool_count != 0u; index++)
	{
		SparkWeightdKvPool *pool = &server->kv_pools[index];
		if ( pool->generation == 0u || pool->shared == 0u || (holder = SparkWeightdKvPoolHolder(pool,connection_index + 1u)) == SPARK_KV_SHARED_NO_HOLDER )
			continue;
		freed = SparkKvSharedIndexClearHolder(pool->metadata_map,pool->metadata_bytes,holder);
		pool->holder_mask &= ~(UINT64_C(1) << holder);
		pool->holder_connection[holder] = 0u;
		connection->kv_pool_count--;
		fprintf(stderr,"weightd kv shared pool holder left label=%s generation=%llu holder=%u writing_slots_freed=%u holders_left=%u\n",pool->label,
			(unsigned long long)pool->generation,holder,freed,(unsigned)__builtin_popcountll(pool->holder_mask));
		if ( pool->holder_mask == 0u )
		{
			pool->detached_ns = SparkMonotonicNs();
			fprintf(stderr,"weightd kv shared pool detached label=%s generation=%llu bytes=%llu; kept for reattach\n",pool->label,
				(unsigned long long)pool->generation,(unsigned long long)(pool->chunk_bytes * pool->chunk_count));
		}
	}
	for (index=0u; index<SPARK_WEIGHTD_KV_POOL_COUNT_MAX && connection->kv_pool_count != 0u; index++)
	{
		if ( server->kv_pools[index].generation == 0u || server->kv_pools[index].owner_connection != connection_index + 1u )
			continue;
		server->kv_pools[index].owner_connection = 0u;
		server->kv_pools[index].wanted_chunks = 0u;
		server->kv_pools[index].detached_ns = SparkMonotonicNs();
		connection->kv_pool_count--;
		fprintf(stderr,"weightd kv pool detached label=%s generation=%llu bytes=%llu; kept for reattach\n",server->kv_pools[index].label,
			(unsigned long long)server->kv_pools[index].generation,(unsigned long long)(server->kv_pools[index].chunk_bytes * server->kv_pools[index].chunk_count));
	}
	connection->kv_pool_count = 0u;
}

static uint32_t SparkWeightdKvPoolHolder(const SparkWeightdKvPool *pool,uint32_t owner)
{
	uint32_t holder;
	for (holder=0u; pool->shared != 0u && holder<SPARK_KV_SHARED_INDEX_HOLDERS_MAX; holder++)
		if ( (pool->holder_mask & (UINT64_C(1) << holder)) != 0u && pool->holder_connection[holder] == owner )
			return(holder);
	return(SPARK_KV_SHARED_NO_HOLDER);
}

static SparkWeightdKvPool *SparkWeightdKvPoolOwned(SparkWeightdServer *server,const SparkWeightdConnection *connection,uint64_t generation)
{
	uint32_t index,owner = (uint32_t)(connection - server->connections) + 1u;
	for (index=0u; generation != 0u && index<SPARK_WEIGHTD_KV_POOL_COUNT_MAX; index++)
		if ( server->kv_pools[index].generation == generation &&
			(server->kv_pools[index].owner_connection == owner || SparkWeightdKvPoolHolder(&server->kv_pools[index],owner) != SPARK_KV_SHARED_NO_HOLDER) )
			return(&server->kv_pools[index]);
	return(0);
}

static uint64_t SparkWeightdKvReclaimWanted(const SparkWeightdServer *server,const SparkWeightdKvPool *asking)
{
	uint64_t wanted = 0u;
	uint32_t index;
	for (index=0u; index<SPARK_WEIGHTD_KV_POOL_COUNT_MAX; index++)
		if ( server->kv_pools[index].generation != 0u && &server->kv_pools[index] != asking && server->kv_pools[index].owner_connection != 0u )
			wanted += (uint64_t)server->kv_pools[index].wanted_chunks * server->kv_pools[index].chunk_bytes;
	return(wanted);
}

static uint32_t SparkWeightdServerOnKvPoolAttach(SparkWeightdServer *server,SparkWeightdConnection *connection,const uint8_t *request_bytes,uint8_t *response,uint32_t result_kind,uint64_t request_id)
{
	const SparkWeightdIpcKvPoolAttach *request = (const SparkWeightdIpcKvPoolAttach *)request_bytes;
	SparkWeightdIpcKvPoolAttachResult *result = (SparkWeightdIpcKvPoolAttachResult *)response;
	SparkWeightdKvPool *pool;
	uint32_t slot = SPARK_WEIGHTD_KV_POOL_COUNT_MAX,reattached = 0u;
	SparkStatus status;
	int fd;
	memset(result,0,sizeof(*result));
	SparkWeightdBuildHeader(response,result_kind,request_id);
	status = SparkWeightdKvPoolAdmit(server,connection,request,&slot,&reattached);
	result->kv_reserve_bytes = server->config.kv_reserve_bytes;
	result->kv_committed_bytes = server->kv_committed_bytes;
	if ( status == SPARK_STATUS_OK && server->kv_pools[slot].metadata_fd >= 0 )
	{
		fd = fcntl(server->kv_pools[slot].metadata_fd,F_DUPFD_CLOEXEC,0);
		if ( fd < 0 )
		{
			fprintf(stderr,"weightd kv pool attach rolled back label=%s generation=%llu: the metadata fd could not be duplicated (errno %d)\n",
				server->kv_pools[slot].label,(unsigned long long)server->kv_pools[slot].generation,errno);
			server->kv_pools[slot].owner_connection = 0u;
			server->kv_pools[slot].wanted_chunks = 0u;
			server->kv_pools[slot].detached_ns = SparkMonotonicNs();
			connection->kv_pool_count--;
			status = SPARK_STATUS_IO_ERROR;
		}
		else
			connection->response_fds[connection->response_fd_count++] = fd;
	}
	if ( status != SPARK_STATUS_OK )
	{
		SparkWeightdServerCloseStagedFds(connection);
		result->status = (uint32_t)status;
		return(sizeof(*result));
	}
	pool = &server->kv_pools[slot];
	result->status = (uint32_t)SPARK_STATUS_OK;
	result->reattached = reattached;
	result->pool_generation = pool->generation;
	result->chunk_bytes = pool->chunk_bytes;
	result->chunk_capacity = pool->chunk_capacity;
	result->chunk_count = pool->chunk_count;
	result->metadata_fd_count = pool->metadata_fd >= 0 ? 1u : 0u;
	result->device_bytes = pool->chunk_bytes * pool->chunk_capacity;
	result->metadata_bytes = pool->metadata_bytes;
	return(sizeof(*result));
}

static SparkStatus SparkWeightdKvSharedAdmit(SparkWeightdServer *server,SparkWeightdConnection *connection,const SparkWeightdIpcKvSharedAttach *request,uint32_t *slot_out,uint32_t *holder_out,uint32_t *created)
{
	SparkWeightdIpcKvPoolAttach pool_request;
	SparkWeightdKvPool *pool;
	SparkKvSharedIndex index;
	uint64_t metadata_bytes;
	uint32_t slot,holder;
	SparkStatus status;
	*created = 0u;
	uint64_t window_pages,device_bytes;
	uint32_t slot_count;
	if ( request->page_bytes == 0u || request->alignment_pages == 0u || request->reserved0 != 0u || request->chunk_bytes == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( server->config.kv_shared_window_bytes == 0u )
	{
		fprintf(stderr,"weightd kv shared pool off label=%s: weightd runs without --kv-shared-window-bytes, so the engine keeps its prefixes private\n",request->label);
		return(SPARK_STATUS_UNSUPPORTED);
	}
	window_pages = server->config.kv_shared_window_bytes / request->page_bytes / request->alignment_pages * request->alignment_pages;
	if ( window_pages > SPARK_KV_SHARED_INDEX_SLOTS_MAX )
		window_pages = SPARK_KV_SHARED_INDEX_SLOTS_MAX / request->alignment_pages * request->alignment_pages;
	if ( window_pages == 0u )
	{
		fprintf(stderr,"weightd kv shared pool refused label=%s: a window of %llu bytes holds no aligned group of %u pages of %llu bytes\n",request->label,
			(unsigned long long)server->config.kv_shared_window_bytes,request->alignment_pages,(unsigned long long)request->page_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	slot_count = (uint32_t)window_pages;
	device_bytes = window_pages * request->page_bytes;
	if ( device_bytes % request->chunk_bytes != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	metadata_bytes = SparkKvSharedIndexBytes(slot_count);
	memset(&pool_request,0,sizeof(pool_request));
	memcpy(pool_request.key,request->key,sizeof(pool_request.key));
	pool_request.device_bytes = device_bytes;
	pool_request.minimum_bytes = device_bytes;
	pool_request.chunk_bytes = request->chunk_bytes;
	pool_request.metadata_bytes = metadata_bytes;
	memcpy(pool_request.label,request->label,sizeof(pool_request.label));
	status = SparkWeightdKvPoolRequestValid(&pool_request);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	slot = SparkWeightdKvPoolFind(server,request->key);
	if ( slot != SPARK_WEIGHTD_KV_POOL_COUNT_MAX && server->kv_pools[slot].shared == 0u )
	{
		fprintf(stderr,"weightd kv shared pool refused label=%s: its key names a private pool\n",request->label);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if ( slot != SPARK_WEIGHTD_KV_POOL_COUNT_MAX && (server->kv_pools[slot].requested_bytes != device_bytes || server->kv_pools[slot].chunk_bytes != request->chunk_bytes ||
		server->kv_pools[slot].metadata_bytes != metadata_bytes ||
		SparkKvSharedIndexAttach(&index,server->kv_pools[slot].metadata_map,metadata_bytes,0u,request->page_bytes,request->layout_sha256) != SPARK_STATUS_OK) )
	{
		fprintf(stderr,"weightd kv shared pool refused label=%s: the attached pool has another geometry or layout\n",request->label);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( slot == SPARK_WEIGHTD_KV_POOL_COUNT_MAX )
	{
		status = SparkWeightdKvPoolCreate(server,&pool_request,&slot);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
		pool = &server->kv_pools[slot];
		pool->shared = 1u;
		pool->metadata_map = mmap(0,(size_t)metadata_bytes,PROT_READ | PROT_WRITE,MAP_SHARED,pool->metadata_fd,0);
		if ( pool->metadata_map == MAP_FAILED )
			pool->metadata_map = 0;
		if ( pool->chunk_count != pool->chunk_capacity || pool->metadata_map == 0 ||
			SparkKvSharedIndexFormat(pool->metadata_map,metadata_bytes,slot_count,request->page_bytes,request->layout_sha256) != SPARK_STATUS_OK )
		{
			fprintf(stderr,"weightd kv shared pool refused label=%s: %u of %u chunks granted within the KV limit %llu (kv_reserve=%llu kv_committed=%llu)\n",request->label,pool->chunk_count,
				pool->chunk_capacity,(unsigned long long)SparkWeightdKvLimit(server),(unsigned long long)server->config.kv_reserve_bytes,(unsigned long long)server->kv_committed_bytes);
			SparkWeightdKvPoolRelease(server,slot,"shared_create_failed");
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		*created = 1u;
	}
	pool = &server->kv_pools[slot];
	for (holder=0u; holder<SPARK_KV_SHARED_INDEX_HOLDERS_MAX && (pool->holder_mask & (UINT64_C(1) << holder)) != 0u; holder++)
		;
	if ( holder == SPARK_KV_SHARED_INDEX_HOLDERS_MAX || SparkWeightdKvPoolHolder(pool,(uint32_t)(connection - server->connections) + 1u) != SPARK_KV_SHARED_NO_HOLDER )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	pool->holder_mask |= UINT64_C(1) << holder;
	pool->holder_connection[holder] = (uint32_t)(connection - server->connections) + 1u;
	pool->detached_ns = 0u;
	connection->kv_pool_count++;
	fprintf(stderr,"weightd kv shared pool attached label=%s generation=%llu holder=%u created=%u slots=%u bytes=%llu holders=%u kv_committed=%llu kv_reserve=%llu kv_limit=%llu\n",pool->label,
		(unsigned long long)pool->generation,holder,*created,slot_count,(unsigned long long)(pool->chunk_bytes * pool->chunk_count),(unsigned)__builtin_popcountll(pool->holder_mask),
		(unsigned long long)server->kv_committed_bytes,(unsigned long long)server->config.kv_reserve_bytes,(unsigned long long)SparkWeightdKvLimit(server));
	*slot_out = slot;
	*holder_out = holder;
	return(SPARK_STATUS_OK);
}

static uint32_t SparkWeightdServerOnKvSharedAttach(SparkWeightdServer *server,SparkWeightdConnection *connection,const uint8_t *request_bytes,uint8_t *response,uint32_t result_kind,uint64_t request_id)
{
	const SparkWeightdIpcKvSharedAttach *request = (const SparkWeightdIpcKvSharedAttach *)request_bytes;
	SparkWeightdIpcKvSharedAttachResult *result = (SparkWeightdIpcKvSharedAttachResult *)response;
	SparkWeightdKvPool *pool;
	uint32_t slot = SPARK_WEIGHTD_KV_POOL_COUNT_MAX,holder = 0u,created = 0u;
	SparkStatus status;
	int fd;
	memset(result,0,sizeof(*result));
	SparkWeightdBuildHeader(response,result_kind,request_id);
	status = SparkWeightdKvSharedAdmit(server,connection,request,&slot,&holder,&created);
	if ( status == SPARK_STATUS_OK )
	{
		fd = fcntl(server->kv_pools[slot].metadata_fd,F_DUPFD_CLOEXEC,0);
		if ( fd < 0 )
		{
			pool = &server->kv_pools[slot];
			fprintf(stderr,"weightd kv shared pool attach rolled back label=%s generation=%llu holder=%u: the metadata fd could not be duplicated (errno %d)\n",
				pool->label,(unsigned long long)pool->generation,holder,errno);
			(void)SparkKvSharedIndexClearHolder(pool->metadata_map,pool->metadata_bytes,holder);
			pool->holder_mask &= ~(UINT64_C(1) << holder);
			pool->holder_connection[holder] = 0u;
			connection->kv_pool_count--;
			if ( pool->holder_mask == 0u )
				pool->detached_ns = SparkMonotonicNs();
			status = SPARK_STATUS_IO_ERROR;
		}
		else
			connection->response_fds[connection->response_fd_count++] = fd;
	}
	if ( status != SPARK_STATUS_OK )
	{
		SparkWeightdServerCloseStagedFds(connection);
		result->status = (uint32_t)status;
		return(sizeof(*result));
	}
	pool = &server->kv_pools[slot];
	result->status = (uint32_t)SPARK_STATUS_OK;
	result->holder = holder;
	result->pool_generation = pool->generation;
	result->chunk_bytes = pool->chunk_bytes;
	result->device_bytes = pool->chunk_bytes * pool->chunk_capacity;
	result->metadata_bytes = pool->metadata_bytes;
	result->chunk_count = pool->chunk_count;
	result->metadata_fd_count = 1u;
	result->created = created;
	result->slot_count = ((const SparkKvSharedIndexHeader *)pool->metadata_map)->slot_count;
	return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnKvPoolResize(SparkWeightdServer *server,SparkWeightdConnection *connection,const uint8_t *request_bytes,uint8_t *response,uint32_t result_kind,uint64_t request_id)
{
	const SparkWeightdIpcKvPoolResize *request = (const SparkWeightdIpcKvPoolResize *)request_bytes;
	SparkWeightdIpcKvPoolResizeResult *result = (SparkWeightdIpcKvPoolResizeResult *)response;
	SparkWeightdKvPool *pool = SparkWeightdKvPoolOwned(server,connection,request->pool_generation);
	uint32_t before;
	memset(result,0,sizeof(*result));
	SparkWeightdBuildHeader(response,result_kind,request_id);
	if ( pool == 0 || request->reserved0 != 0u || request->target_chunks > pool->chunk_capacity || pool->shared != 0u )
	{
		result->status = (uint32_t)(pool == 0 ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_INVALID_ARGUMENT);
		return(sizeof(*result));
	}
	before = pool->chunk_count;
	if ( request->target_chunks >= pool->chunk_count )
		(void)SparkWeightdKvPoolGrow(server,pool,request->target_chunks);
	else
	{
		while ( pool->chunk_count > request->target_chunks )
		{
			pool->chunk_count--;
			(void)SparkDeviceMemoryRelease(SparkWeightdMemoryOf(pool->chunk_handles[pool->chunk_count]));
			pool->chunk_handles[pool->chunk_count] = 0;
			server->kv_committed_bytes -= pool->chunk_bytes;
		}
		pool->wanted_chunks = 0u;
	}
	if ( pool->chunk_count != before )
		fprintf(stderr,"weightd kv pool resized label=%s generation=%llu chunks=%u->%u of %u wanted=%u kv_committed=%llu kv_reserve=%llu kv_limit=%llu\n",pool->label,
			(unsigned long long)pool->generation,before,pool->chunk_count,pool->chunk_capacity,pool->wanted_chunks,
			(unsigned long long)server->kv_committed_bytes,(unsigned long long)server->config.kv_reserve_bytes,(unsigned long long)SparkWeightdKvLimit(server));
	result->status = (uint32_t)SPARK_STATUS_OK;
	result->chunk_count = pool->chunk_count;
	result->wanted_chunks = pool->wanted_chunks;
	result->kv_committed_bytes = server->kv_committed_bytes;
	return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnKvPoolExport(SparkWeightdServer *server,SparkWeightdConnection *connection,const uint8_t *request_bytes,uint8_t *response,uint32_t result_kind,uint64_t request_id)
{
	const SparkWeightdIpcKvPoolExport *request = (const SparkWeightdIpcKvPoolExport *)request_bytes;
	SparkWeightdIpcKvPoolExportResult *result = (SparkWeightdIpcKvPoolExportResult *)response;
	SparkWeightdKvPool *pool = SparkWeightdKvPoolOwned(server,connection,request->pool_generation);
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t index;
	memset(result,0,sizeof(*result));
	SparkWeightdBuildHeader(response,result_kind,request_id);
	if ( pool == 0 || request->chunk_count == 0u || request->chunk_count > SPARK_WEIGHTD_KV_POOL_EXPORT_MAX ||
		request->first_chunk >= pool->chunk_count || request->chunk_count > pool->chunk_count - request->first_chunk )
	{
		result->status = (uint32_t)(pool == 0 ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_INVALID_ARGUMENT);
		return(sizeof(*result));
	}
	for (index=0u; index<request->chunk_count && status == SPARK_STATUS_OK; index++)
		status = SparkWeightdServerExportOne(connection,pool->chunk_handles[request->first_chunk + index]);
	if ( status != SPARK_STATUS_OK )
	{
		SparkWeightdServerCloseStagedFds(connection);
		result->status = (uint32_t)status;
		return(sizeof(*result));
	}
	result->status = (uint32_t)SPARK_STATUS_OK;
	result->first_chunk = request->first_chunk;
	result->chunk_count = request->chunk_count;
	return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnKvPoolStatus(SparkWeightdServer *server,SparkWeightdConnection *connection,const uint8_t *request_bytes,uint8_t *response,uint32_t result_kind,uint64_t request_id)
{
	const SparkWeightdIpcKvPoolStatus *request = (const SparkWeightdIpcKvPoolStatus *)request_bytes;
	SparkWeightdIpcKvPoolStatusResult *result = (SparkWeightdIpcKvPoolStatusResult *)response;
	SparkWeightdKvPool *pool = SparkWeightdKvPoolOwned(server,connection,request->pool_generation);
	memset(result,0,sizeof(*result));
	SparkWeightdBuildHeader(response,result_kind,request_id);
	result->kv_reserve_bytes = server->config.kv_reserve_bytes;
	result->kv_committed_bytes = server->kv_committed_bytes;
	if ( pool == 0 )
	{
		result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
		return(sizeof(*result));
	}
	result->status = (uint32_t)SPARK_STATUS_OK;
	result->chunk_count = pool->chunk_count;
	result->chunk_capacity = pool->chunk_capacity;
	result->wanted_chunks = pool->wanted_chunks;
	result->reclaim_wanted_bytes = SparkWeightdKvReclaimWanted(server,pool);
	return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnMeshMap(SparkWeightdConnection *connection, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcMeshMapResult *result = (SparkWeightdIpcMeshMapResult *)response;
    int fd;
    memset(result,0,sizeof(*result));
    SparkWeightdBuildHeader(response,result_kind,request_id);
    if (connection->lane_mask == 0u)
        result->status = SPARK_STATUS_INVALID_ARGUMENT;
    else if (SparkWeightdMeshReady() == 0u)
        result->status = SPARK_STATUS_BUSY;
    else if ((fd = SparkWeightdMeshBufferFd()) < 0)
        result->status = SPARK_STATUS_IO_ERROR;
    else
    {
        connection->response_fds[connection->response_fd_count++] = fd;
        result->bytes = SPARK_WEIGHTD_MESH_REGION_BYTES;
    }
    return sizeof(*result);
}

static uint32_t SparkWeightdServerOnMeshStagingMap(SparkWeightdConnection *connection, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcMeshStagingMapResult *result = (SparkWeightdIpcMeshStagingMapResult *)response;
    int fd;
    memset(result,0,sizeof(*result));
    SparkWeightdBuildHeader(response,result_kind,request_id);
    if (connection->lane_mask == 0u)
        result->status = SPARK_STATUS_INVALID_ARGUMENT;
    else if (SparkWeightdMeshReady() == 0u)
        result->status = SPARK_STATUS_BUSY;
    else if ((fd = SparkWeightdMeshStagingFd()) < 0)
        result->status = SPARK_STATUS_UNSUPPORTED;
    else
    {
        connection->response_fds[connection->response_fd_count++] = fd;
        result->capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES;
        result->bytes = SPARK_WEIGHTD_MESH_STAGING_BYTES;
        result->slot_bytes = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES;
        result->band_bytes = SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES;
    }
    return sizeof(*result);
}

static uint32_t SparkWeightdServerOnLaneAcquire(SparkWeightdServer *server, SparkWeightdConnection *connection, uint8_t *response, const SparkWeightdIpcHeader *request_header, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcLaneAcquireResult *result =
        (SparkWeightdIpcLaneAcquireResult *)response;
    const SparkWeightdIpcLaneAcquire *acquire =
        (const SparkWeightdIpcLaneAcquire *)request_header;
    uint32_t lane;
    const SparkWeightdMeshTopology empty_topology = {0};
    memset(result,0,sizeof(*result));
    SparkWeightdBuildHeader(response,result_kind,request_id);
    result->lane = SPARK_WEIGHTD_LANE_NONE;
    if (acquire->reserved != 0u ||
        (acquire->topology.rank_count == 0u &&
         memcmp(&acquire->topology,&empty_topology,sizeof(empty_topology)) != 0) ||
        (acquire->requested_lane != SPARK_WEIGHTD_LANE_NONE &&
         acquire->requested_lane >= SPARK_WEIGHTD_MESH_MAX_LANES))
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
    else if (connection->lane_mask != 0u)
        result->status = (uint32_t)SPARK_STATUS_DUPLICATE;
    else
        result->status = (uint32_t)SPARK_STATUS_NO_LANE;
    if (result->status != (uint32_t)SPARK_STATUS_NO_LANE)
        return sizeof(*result);
    for (lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++)
        if (server->lane_owner[lane] == 0u &&
            (acquire->requested_lane == SPARK_WEIGHTD_LANE_NONE ||
             acquire->requested_lane == lane))
        {
            if ((server->orphan_lanes & (1u << lane)) != 0u &&
                acquire->topology.rank_count == 0u)
            {
                result->status = (uint32_t)SPARK_STATUS_BUSY;
                continue;
            }
            if (acquire->topology.rank_count != 0u)
            {
                result->status = (uint32_t)SparkWeightdMeshLaneConfigure(
                    lane,&acquire->topology);
                if (result->status != (uint32_t)SPARK_STATUS_OK)
                    break;
            }
            server->orphan_lanes &= (uint16_t)~(1u << lane);
            server->lane_owner[lane] =
                (uint16_t)(connection - server->connections) + 1u;
            connection->lane_mask |= (uint16_t)(1u << lane);
            result->status = (uint32_t)SPARK_STATUS_OK;
            result->lane = lane;
            break;
        }
    return(sizeof(*result));
}

static uint32_t SparkWeightdServerOnEvict(SparkWeightdServer *server, SparkWeightdConnection *connection, uint8_t *response, const SparkWeightdIpcHeader *request_header, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcEvictResult *result =
        (SparkWeightdIpcEvictResult *)response;
    const SparkWeightdIpcEvict *request =
        (const SparkWeightdIpcEvict *)request_header;
    uint32_t requester_lane;
    uint32_t released;
    uint32_t arena_slot;
    memset(result,0,sizeof(*result));
    SparkWeightdBuildHeader(response,result_kind,request_id);
    requester_lane = SparkWeightdConnectionLane(connection);
    if (request->target_lane >= SPARK_WEIGHTD_MESH_MAX_LANES ||
        requester_lane == SPARK_WEIGHTD_LANE_NONE)
    {
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return sizeof(*result);
    }
    if (requester_lane >= request->target_lane)
    {
        result->status = (uint32_t)SPARK_STATUS_EVICT_DENIED;
        fprintf(stderr,
            "weightd evict_denied requester_lane=%u target_lane=%u\n",
            requester_lane,request->target_lane);
        return sizeof(*result);
    }
    released = 0u;
    for (arena_slot = 0u; arena_slot < server->arena_count; arena_slot++)
    {
        SparkWeightdLeaseTable *leases =
            server->arenas[arena_slot].leases;
        uint32_t lane_released = 0u;
        if (leases == 0)
        {
            continue;
        }
        if (SparkWeightdLeaseReleaseForLane(leases,request->target_lane,
                &lane_released) == SPARK_STATUS_OK)
        {
            released += lane_released;
        }
    }
    if (released == 0u && server->lane_owner[request->target_lane] == 0u)
    {
        result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return sizeof(*result);
    }
    fprintf(stderr,"weightd evict requester_lane=%u target_lane=%u released=%u\n",
        requester_lane,request->target_lane,released);
    result->status = (uint32_t)SPARK_STATUS_OK;
    result->released_leases = released;
    return sizeof(*result);
}

static uint32_t SparkWeightdServerOnResidency(SparkWeightdServer *server, SparkWeightdConnection *connection, uint8_t *response, const SparkWeightdIpcHeader *request_header, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcResidencyResult *result =
        (SparkWeightdIpcResidencyResult *)response;
    const SparkWeightdIpcResidency *request =
        (const SparkWeightdIpcResidency *)request_header;
    SparkWeightdArena *arena;
    uint32_t index;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    arena = SparkWeightdAttachedArena(server, connection,
        request->arena_generation);
    if (arena == 0 || arena->lazy == 0u || arena->experts == 0)
    {
        result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return sizeof(*result);
    }
    for (index = 0u; index < arena->manifest.group_count; index++)
        if (arena->experts[index].present != 0u)
            result->present_count++;
    result->group_count = arena->manifest.group_count;
    result->present_bytes = arena->expert_present_bytes;
    result->epoch = arena->epoch;
    result->fixed_pool = arena->pool_export_handle != 0 ? 1u : 0u;
    result->status = (uint32_t)arena->failure_status;
    return sizeof(*result);
}

static uint32_t SparkWeightdServerOnEpochExport(SparkWeightdServer *server, SparkWeightdConnection *connection, uint8_t *response, const SparkWeightdIpcHeader *request_header, uint32_t result_kind, uint64_t request_id)
{
    SparkWeightdIpcEpochExportResult *result =
        (SparkWeightdIpcEpochExportResult *)response;
    const SparkWeightdIpcEpochExport *request =
        (const SparkWeightdIpcEpochExport *)request_header;
    SparkWeightdArena *arena;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    arena = SparkWeightdAttachedArena(server, connection,
        request->arena_generation);
    if (arena == 0 || arena->epoch_handle == 0 ||
        SparkWeightdServerExportOne(connection, arena->epoch_handle) !=
            SPARK_STATUS_OK)
    {
        if (arena != 0 && arena->epoch_handle != 0)
            SparkWeightdServerCloseStagedFds(connection);
        result->status = (uint32_t)SPARK_STATUS_NOT_FOUND;
        return SPARK_WEIGHTD_IPC_EPOCH_EXPORT_RESULT_BYTES;
    }
    result->status = (uint32_t)SPARK_STATUS_OK;
    return SPARK_WEIGHTD_IPC_EPOCH_EXPORT_RESULT_BYTES;
}

static uint32_t SparkWeightdServerReclaimMatching(SparkWeightdServer *server, uint8_t *response, uint32_t result_kind, uint64_t request_id, const char *pack_sha256)
{
    SparkWeightdIpcReclaimResult *result =
        (SparkWeightdIpcReclaimResult *)response;
    uint64_t resident_before = server->resident_bytes;
    uint32_t arenas_before = server->arena_count;
    uint32_t index;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    for (index = server->arena_count; index > 0u; index--)
    {
        SparkWeightdArena *arena = &server->arenas[index - 1u];
        if (pack_sha256 != 0 && strcmp(arena->identity.pack_sha256, pack_sha256) != 0)
            continue;
        if (arena->refcount == 0u && SparkWeightdArenaHasLeases(arena) == 0u)
            SparkWeightdServerFreeArenaSlot(server, index - 1u);
        else
            result->busy_arena_count++;
    }
    result->status = (uint32_t)SPARK_STATUS_OK;
    result->reclaimed_bytes = resident_before - server->resident_bytes;
    result->resident_bytes = server->resident_bytes;
    result->reclaimed_arena_count = arenas_before - server->arena_count;
    result->arena_count = server->arena_count;
    fprintf(stderr,"weightd reclaim scope=%s freed_arenas=%u freed_bytes=%llu busy=%u resident=%llu arenas=%u\n",
        pack_sha256 != 0 ? pack_sha256 : "all-cold",result->reclaimed_arena_count,
        (unsigned long long)result->reclaimed_bytes,result->busy_arena_count,
        (unsigned long long)result->resident_bytes,result->arena_count);
    return SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES;
}

typedef struct SparkWeightdHeldSink
{
    SparkWeightdServer *server;
    uint8_t *host;
    SparkSha256Context sha;
    SparkCk128Context ck;
    uint32_t hash;
} SparkWeightdHeldSink;

static SparkStatus SparkWeightdHeldSinkWrite(void *context,
    const uint8_t *data, uint64_t offset, uint64_t bytes)
{
    SparkWeightdHeldSink *sink = (SparkWeightdHeldSink *)context;
    SparkStatus paced = SparkWeightdServerPace(sink->server, bytes);
    if (paced != SPARK_STATUS_OK)
        return paced;
    if (sink->hash == 1u)
        SparkSha256Update(&sink->sha, data, (size_t)bytes);
    if (sink->hash == 2u)
        SparkCk128Update(&sink->ck, data, (size_t)bytes);
    memcpy(sink->host + offset, data, (size_t)bytes);
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdHeldCopy(SparkWeightdServer *server,
    const char *pack_path, int32_t fd, const SparkWeightdIdentity *identity,
    uint8_t *host, const struct stat *before)
{
    SparkWeightdHeldSink sink;
    SparkWeightdStreamStats stats;
    struct stat after;
    char ck_hex[SPARK_SHA256_HEX_BYTES];
    char computed[SPARK_SHA256_HEX_BYTES];
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    const char *reason = "absent";
    const char *mode = "receipt";
    SparkStatus status;
    int32_t sidecar;
    memset(&sink, 0, sizeof(sink));
    memset(&stats, 0, sizeof(stats));
    sink.server = server;
    sink.host = host;
    sidecar = SparkWeightdSidecarCk128(pack_path, ck_hex) == SPARK_STATUS_OK;
    if (SparkWeightdReceiptCheck(pack_path, fd, identity->pack_sha256,
            sidecar ? ck_hex : 0, &reason) != SPARK_STATUS_OK)
    {
        mode = sidecar ? "ck128" : "sha256";
        sink.hash = sidecar ? 2u : 1u;
        if (sidecar)
            SparkCk128Initialize(&sink.ck);
        else
            SparkSha256Initialize(&sink.sha);
    }
    status = SparkWeightdPackStream(pack_path, fd, identity->arena_bytes,
        SparkWeightdHeldSinkWrite, &sink, &stats);
    if (status != SPARK_STATUS_OK)
    {
        fprintf(stderr, "weightd hold path=%s read failed status=%s\n",
            pack_path, SparkStatusToString(status));
        return status;
    }
    if (sink.hash == 2u)
    {
        SparkCk128Finalize(&sink.ck, digest);
        SparkCk128DigestToHex(digest, computed);
    }
    if (sink.hash == 1u)
    {
        SparkSha256Finalize(&sink.sha, digest);
        SparkSha256DigestToHex(digest, computed);
    }
    if (sink.hash != 0u && strcmp(computed, sidecar ? ck_hex : identity->pack_sha256) != 0)
    {
        fprintf(stderr, "weightd hold HASH MISMATCH path=%s mode=%s expected=%s computed=%s\n",
            pack_path, mode, sidecar ? ck_hex : identity->pack_sha256, computed);
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (fstat(fd, &after) != 0 || SparkWeightdPackStatSame(before, &after) == 0)
    {
        fprintf(stderr, "weightd hold path=%s changed while it was read\n", pack_path);
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (sink.hash != 0u &&
        SparkWeightdReceiptRecord(pack_path, fd, before,
            sink.hash == 1u ? identity->pack_sha256 : 0,
            sink.hash == 2u ? ck_hex : 0, "weightd") != SPARK_STATUS_OK)
        fprintf(stderr, "weightd hold path=%s receipt not written: the next cold hold verifies again\n", pack_path);
    printf("weightd hold-verify path=%s mode=%s bytes=%llu seconds=%.3f\n",
        pack_path, mode, (unsigned long long)stats.bytes, (double)stats.elapsed_ns / 1e9);
    fflush(stdout);
    return SPARK_STATUS_OK;
}

static SparkWeightdHeldPack *SparkWeightdHeldFind(SparkWeightdServer *server,
    const SparkWeightdIdentity *identity)
{
    uint32_t index;
    for (index = 0u; index < server->held_pack_count; index++)
    {
        if (SparkWeightdIdentityEqual(&server->held_packs[index].identity, identity))
            return &server->held_packs[index];
    }
    return 0;
}

static SparkStatus SparkWeightdHeldCreate(SparkWeightdServer *server,
    const char *pack_path, const SparkWeightdIdentity *identity,
    SparkWeightdHeldPack **held_out)
{
    SparkWeightdHeldPack *held;
    SparkDeviceMemoryHandle memory = 0u;
    SparkDeviceAddress address = 0u;
    struct stat before;
    uint64_t started_ns = SparkMonotonicNs(), granularity = 0u, allocation_bytes = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t mapped = 0u;
    int32_t pack_fd;
    if (server->held_pack_count >= SPARK_WEIGHTD_HELD_PACK_COUNT_MAX)
    {
        fprintf(stderr, "weightd hold refused: model=%s finds all %u held packs taken; a held pack stays until weightd exits\n",
            identity->model, SPARK_WEIGHTD_HELD_PACK_COUNT_MAX);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    pack_fd = open(pack_path, O_RDONLY | O_CLOEXEC);
    if (pack_fd < 0)
        return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
    if (fstat(pack_fd, &before) != 0 || S_ISREG(before.st_mode) == 0 ||
        (uint64_t)before.st_size != identity->arena_bytes)
        status = SPARK_STATUS_INVALID_ARGUMENT;
    if (status == SPARK_STATUS_OK)
        status = SparkWeightdDeviceOpen();
    if (status == SPARK_STATUS_OK &&
        (SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_MINIMUM, &granularity) != SPARK_STATUS_OK || granularity == 0u))
        status = SPARK_STATUS_UNSUPPORTED;
    if (status == SPARK_STATUS_OK)
    {
        allocation_bytes = (identity->arena_bytes + granularity - 1u) / granularity * granularity;
        status = SparkWeightdNodeMemoryAdmit(server->meminfo_path, allocation_bytes, "held pack", identity->model);
    }
    if (status == SPARK_STATUS_OK)
        status = SparkDeviceMemoryCreateHost(&memory, allocation_bytes, "weightd held pack");
    if (status == SPARK_STATUS_OK)
        status = SparkDeviceAddressReserve(&address, allocation_bytes, "weightd held pack");
    if (status == SPARK_STATUS_OK)
    {
        status = SparkDeviceMemoryMap(address, allocation_bytes, memory, 0u,
            SPARK_DEVICE_ACCESS_HOST_READ | SPARK_DEVICE_ACCESS_HOST_WRITE);
        mapped = status == SPARK_STATUS_OK ? 1u : 0u;
    }
    if (status == SPARK_STATUS_UNSUPPORTED)
        fprintf(stderr, "weightd hold refused: model=%s: %s\n", identity->model, SparkDeviceLastError()->text);
    if (status == SPARK_STATUS_OK)
        status = SparkWeightdHeldCopy(server, pack_path, pack_fd, identity, (uint8_t *)(uintptr_t)address, &before);
    if (mapped != 0u && SparkDeviceMemoryUnmap(address, allocation_bytes) != SPARK_STATUS_OK && status == SPARK_STATUS_OK)
        status = SPARK_STATUS_IO_ERROR;
    if (address != 0u && SparkDeviceAddressRelease(address, allocation_bytes) != SPARK_STATUS_OK && status == SPARK_STATUS_OK)
        status = SPARK_STATUS_IO_ERROR;
    (void)close(pack_fd);
    if (status != SPARK_STATUS_OK)
    {
        if (memory != 0u)
            (void)SparkDeviceMemoryRelease(memory);
        SPARK_RETURN(status);
    }
    held = &server->held_packs[server->held_pack_count++];
    held->identity = *identity;
    held->generation = ++server->next_held_generation;
    held->load_ns = SparkMonotonicNs() - started_ns;
    held->allocation_bytes = allocation_bytes;
    held->memory = memory;
    server->held_pack_bytes += allocation_bytes;
    printf("weightd held model=%s revision=%s bytes=%llu pinned=%llu seconds=%.3f held=%u held_bytes=%llu\n",
        identity->model, identity->revision, (unsigned long long)identity->arena_bytes, (unsigned long long)allocation_bytes,
        (double)held->load_ns / 1e9, server->held_pack_count, (unsigned long long)server->held_pack_bytes);
    fflush(stdout);
    *held_out = held;
    return SPARK_STATUS_OK;
}

static uint32_t SparkWeightdServerOnHold(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    const SparkWeightdIpcHold *hold = (const SparkWeightdIpcHold *)request;
    SparkWeightdIpcHoldResult *result = (SparkWeightdIpcHoldResult *)response;
    SparkWeightdIdentity identity = hold->identity;
    SparkWeightdHeldPack *held = 0;
    SparkStatus status;
    int fd;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    status = SparkWeightdIdentityPrepare(&identity);
    if (status == SPARK_STATUS_OK &&
        SparkWeightdStringBounded(hold->pack_path, SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK)
        status = SPARK_STATUS_INVALID_ARGUMENT;
    if (status == SPARK_STATUS_OK)
        held = SparkWeightdHeldFind(server, &identity);
    if (status == SPARK_STATUS_OK && held == 0)
    {
        status = SparkWeightdHeldCreate(server, hold->pack_path, &identity, &held);
        result->first_hold = 1u;
    }
    if (status == SPARK_STATUS_OK && connection->response_fd_count >= SPARK_WEIGHTD_EXPORT_BATCH_MAX)
        status = SPARK_STATUS_CAPACITY_EXCEEDED;
    if (status == SPARK_STATUS_OK)
    {
        fd = -1;
        if (SparkDeviceMemoryExport(held->memory, &fd) != SPARK_STATUS_OK || fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0)
        {
            if (fd >= 0)
                (void)close(fd);
            status = SPARK_STATUS_IO_ERROR;
        }
        else
            connection->response_fds[connection->response_fd_count++] = fd;
    }
    if (status == SPARK_STATUS_OK)
    {
        result->held_bytes = held->identity.arena_bytes;
        result->allocation_bytes = held->allocation_bytes;
        result->generation = held->generation;
        result->load_ns = held->load_ns;
        result->fd_staged = 1u;
    }
    result->held_count = server->held_pack_count;
    result->status = (uint32_t)status;
    return SPARK_WEIGHTD_IPC_HOLD_RESULT_BYTES;
}

static uint32_t SparkWeightdServerOnKvPoolDrop(SparkWeightdServer *server, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    const SparkWeightdIpcKvPoolDrop *drop = (const SparkWeightdIpcKvPoolDrop *)request;
    SparkWeightdIpcKvPoolDropResult *result = (SparkWeightdIpcKvPoolDropResult *)response;
    char label[SPARK_WEIGHTD_KV_POOL_LABEL_BYTES];
    uint32_t index;
    memset(result, 0, sizeof(*result));
    SparkWeightdBuildHeader(response, result_kind, request_id);
    memcpy(label, drop->label, sizeof(label));
    label[sizeof(label) - 1u] = '\0';
    if ( label[0] == '\0' || memchr(drop->label, '\0', sizeof(drop->label)) == 0 )
    {
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        return SPARK_WEIGHTD_IPC_KV_POOL_DROP_RESULT_BYTES;
    }
    for (index = 0u; index < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; index++)
    {
        SparkWeightdKvPool *pool = &server->kv_pools[index];
        if ( pool->generation == 0u || strcmp(pool->label, label) != 0 )
            continue;
        if ( pool->owner_connection != 0u || (pool->shared != 0u && pool->holder_mask != 0u) )
        {
            result->busy_count++;
            continue;
        }
        result->released_bytes += pool->chunk_bytes * pool->chunk_count;
        result->released_count++;
        SparkWeightdKvPoolRelease(server, index, "dropped");
    }
    result->status = (uint32_t)SPARK_STATUS_OK;
    fprintf(stderr,"weightd kv pool drop label=%s released=%u bytes=%llu busy=%u kv_committed=%llu\n",label,result->released_count,
        (unsigned long long)result->released_bytes,result->busy_count,(unsigned long long)server->kv_committed_bytes);
    return SPARK_WEIGHTD_IPC_KV_POOL_DROP_RESULT_BYTES;
}

static uint32_t SparkWeightdServerOnReclaim(SparkWeightdServer *server, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    return(SparkWeightdServerReclaimMatching(server,response,result_kind,request_id,0));
}

static uint32_t SparkWeightdServerOnReclaimPack(SparkWeightdServer *server, const uint8_t *request, uint8_t *response, uint32_t result_kind, uint64_t request_id)
{
    const SparkWeightdIpcReclaimPack *reclaim = (const SparkWeightdIpcReclaimPack *)request;
    SparkWeightdIpcReclaimResult *result = (SparkWeightdIpcReclaimResult *)response;
    char pack_sha256[SPARK_WEIGHTD_SHA256_HEX_BYTES];
    uint32_t index;
    memcpy(pack_sha256,reclaim->pack_sha256,sizeof(pack_sha256));
    for (index = 0u; index < sizeof(reclaim->reserved); index++)
        if (reclaim->reserved[index] != 0)
            break;
    if (index != sizeof(reclaim->reserved) || pack_sha256[SPARK_WEIGHTD_SHA256_HEX_BYTES - 1u] != '\0' || !SparkSha256HexIsValid(pack_sha256))
    {
        memset(result, 0, sizeof(*result));
        SparkWeightdBuildHeader(response, result_kind, request_id);
        result->status = (uint32_t)SPARK_STATUS_INVALID_ARGUMENT;
        result->resident_bytes = server->resident_bytes;
        result->arena_count = server->arena_count;
        return SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES;
    }
    return(SparkWeightdServerReclaimMatching(server,response,result_kind,request_id,pack_sha256));
}

static uint32_t SparkWeightdServerDispatchKind(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response)
{
    const SparkWeightdIpcHeader *request_header = (const SparkWeightdIpcHeader *)request;
    uint32_t result_kind = SparkWeightdKindResultKind(request_header->kind);
    uint64_t request_id = request_header->request_id;
    if ( request_header->kind == SPARK_WEIGHTD_IPC_KIND_HELLO )
        return(SparkWeightdServerOnHello(server,connection,response,result_kind,request_id));
    if ( connection->hello_done == 0u )
        return(0u);
    switch ( request_header->kind )
    {
        case SPARK_WEIGHTD_IPC_KIND_ATTACH:
            return(SparkWeightdServerOnAttach(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_EXPORT:
            return(SparkWeightdServerOnExport(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE:
            return(SparkWeightdServerOnExportLease(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY:
        case SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED:
            return(SparkWeightdServerOnAttachLazy(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_ENSURE:
            return(SparkWeightdServerOnEnsure(response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_ACQUIRE:
        case SPARK_WEIGHTD_IPC_KIND_RELEASE:
            return(SparkWeightdServerOnAcquireOrRelease(server,connection,request,response,request_header,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY:
            return(SparkWeightdServerOnMeshActivity(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_MESH_STATUS:
            return(SparkWeightdServerOnMeshStatus(server,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_MESH_WRITE:
            return(SparkWeightdServerOnMeshWrite(connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST:
            return(SparkWeightdServerOnMeshBroadcast(connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_DETACH:
            return(SparkWeightdServerOnDetach(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_MESH_MAP:
            return(SparkWeightdServerOnMeshMap(connection,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP:
            return(SparkWeightdServerOnMeshStagingMap(connection,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_LANE_ACQUIRE:
            return(SparkWeightdServerOnLaneAcquire(server,connection,response,request_header,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_EVICT:
            return(SparkWeightdServerOnEvict(server,connection,response,request_header,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_RESIDENCY:
            return(SparkWeightdServerOnResidency(server,connection,response,request_header,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_EPOCH_EXPORT:
            return(SparkWeightdServerOnEpochExport(server,connection,response,request_header,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM:
            return(SparkWeightdServerOnReclaim(server,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_RECLAIM_PACK:
            return(SparkWeightdServerOnReclaimPack(server,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_DROP:
            return(SparkWeightdServerOnKvPoolDrop(server,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_HOLD:
            return(SparkWeightdServerOnHold(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_ATTACH:
            return(SparkWeightdServerOnKvPoolAttach(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_RESIZE:
            return(SparkWeightdServerOnKvPoolResize(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_EXPORT:
            return(SparkWeightdServerOnKvPoolExport(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_KV_POOL_STATUS:
            return(SparkWeightdServerOnKvPoolStatus(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_KV_SHARED_ATTACH:
            return(SparkWeightdServerOnKvSharedAttach(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_SLOT_EXPORT:
            return(SparkWeightdServerOnSlotExport(server,connection,request,response,result_kind,request_id));
        case SPARK_WEIGHTD_IPC_KIND_LEASE_SLOTS:
            return(SparkWeightdServerOnLeaseSlots(server,connection,request,response,result_kind,request_id));
        default:
            return(0u);
    }
}

static uint32_t SparkWeightdServerDispatch(SparkWeightdServer *server, SparkWeightdConnection *connection, const uint8_t *request, uint8_t *response)
{
    uint32_t bytes = SparkWeightdServerDispatchKind(server,connection,request,response);
    if (bytes >= SPARK_WEIGHTD_IPC_HEADER_BYTES)
        ((SparkWeightdIpcHeader *)response)->abi_version = connection->abi_version;
    return bytes;
}

static void SparkWeightdServerDispatchWork(void *context)
{
    SparkWeightdServer *server = context;
    SparkWeightdConnection *connection = &server->connections[server->dispatch_connection];
    uint8_t byte = 1u;
    connection->response_bytes = SparkWeightdServerDispatch(server,connection,
        connection->request,connection->response);
    atomic_store_explicit(&server->dispatch_state,2u,memory_order_release);
    while (write(server->dispatch_notify[1],&byte,1u) < 0 && errno == EINTR)
        ;
}

static void SparkWeightdServerPublish(SparkWeightdServer *server)
{
    uint32_t lane,owned = 0u;
    for (lane=0u; lane<SPARK_WEIGHTD_MESH_MAX_LANES; lane++)
        owned |= server->lane_owner[lane] != 0u ? 1u << lane : 0u;
    atomic_store_explicit(&server->published_resident_bytes,server->resident_bytes,memory_order_release);
    atomic_store_explicit(&server->published_arena_count,server->arena_count,memory_order_release);
    atomic_store_explicit(&server->published_lane_owned,owned,memory_order_release);
    atomic_store_explicit(&server->published_lane_orphan,server->orphan_lanes,memory_order_release);
    atomic_store_explicit(&server->published_kv_committed_bytes,server->kv_committed_bytes,memory_order_release);
    atomic_store_explicit(&server->published_kv_pool_count,server->kv_pool_count,memory_order_release);
}

uint32_t SparkWeightdServerExpireKv(SparkWeightdServer *server,uint64_t now_ns)
{
	const uint64_t limit_ns = SPARK_KV_DETACHED_POOL_SECONDS * UINT64_C(1000000000);
	uint32_t index,released = 0u;
	if ( server == 0 )
		return(0u);
	for (index=0u; index<SPARK_WEIGHTD_KV_POOL_COUNT_MAX; index++)
	{
		const SparkWeightdKvPool *pool = &server->kv_pools[index];
		if ( pool->generation == 0u || pool->detached_ns == 0u || pool->owner_connection != 0u || (pool->shared != 0u && pool->holder_mask != 0u) ||
			now_ns < pool->detached_ns + limit_ns )
			continue;
		SparkWeightdKvPoolRelease(server,index,"detached_retention");
		released++;
	}
	if ( released != 0u )
		SparkWeightdServerPublish(server);
	return(released);
}

static void SparkWeightdServerCompleteWork(SparkWeightdServer *server)
{
    if (atomic_load_explicit(&server->dispatch_state,memory_order_acquire) == 2u)
    {
        SparkWeightdConnection *connection = &server->connections[server->dispatch_connection];
        const SparkWeightdIpcHeader *request = (const SparkWeightdIpcHeader *)connection->request;
        if (connection->state == SPARK_WEIGHTD_CONNECTION_OPEN &&
            (request->kind == SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY ||
             request->kind == SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED) &&
            connection->response_bytes == SPARK_WEIGHTD_IPC_ATTACH_LAZY_RESULT_BYTES)
            SparkWeightdServerStageMeshFd(connection);
        connection->request_ready = 0u;
        connection->request_bytes = 0u;
        connection->response_written = 0u;
        if (connection->response_bytes == 0u)
            connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
        SparkWeightdServerPublish(server);
        atomic_store_explicit(&server->dispatch_state,0u,memory_order_release);
    }
}


static void SparkWeightdServerCloseConnection(SparkWeightdServer *server,
    uint32_t connection_index)
{
    SparkWeightdConnection *connection = &server->connections[connection_index];
    atomic_store_explicit(&connection->serving_until_ns, 0u, memory_order_release);
    if ( connection->mesh_active != 0u )
    {
        server->orphan_lanes |= (uint16_t)(1u << connection->mesh_lane);
        (void)SparkWeightdMeshSetActivity(connection->mesh_lane,0u);
        fprintf(stderr,"weightd mesh owner disconnected before GPU drain: owner=%llu generation=%llu lane=%u; lane quarantined until a verified reconfigure\n",
            (unsigned long long)connection->owner,
            (unsigned long long)connection->mesh_generation,
            connection->mesh_lane);
        connection->mesh_active = 0u;
    }
    connection->mesh_generation = 0u;
    if (connection->owner != 0u && connection->attach_count != 0u)
    {
        uint32_t arena_index;
        for (arena_index = 0u; arena_index < server->arena_count; arena_index++)
            if (server->arenas[arena_index].leases != 0)
                (void)SparkWeightdLeaseReleaseOwner(server->arenas[arena_index].leases,connection->owner);
    }
    while (connection->attach_count != 0u)
    {
        SparkWeightdServerDetachRelease(server, connection, 0u);
    }
    SparkWeightdKvPoolDetachConnection(server,connection_index);
    if (connection->fd >= 0)
    {
        (void)close(connection->fd);
    }
    if (connection->lane_mask != 0u)
    {
        uint32_t lane;
        for (lane = 0u; lane < SPARK_WEIGHTD_MESH_MAX_LANES; lane++)
            if ((connection->lane_mask & (uint16_t)(1u << lane)) != 0u &&
                server->lane_owner[lane] ==
                    (uint16_t)(connection - server->connections) + 1u)
                server->lane_owner[lane] = 0u;
        connection->lane_mask = 0u;
    }
    SparkWeightdServerCloseStagedFds(connection);
    connection->fd = -1;
    connection->peer_pid = 0u;
    connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
    connection->hello_done = 0u;
    connection->abi_version = 0u;
    connection->request_bytes = 0u;
    connection->request_ready = 0u;
    connection->response_bytes = 0u;
    connection->response_written = 0u;
}

static SparkStatus SparkWeightdServerFlushResponse(
    SparkWeightdConnection *connection)
{
    while (connection->response_written < connection->response_bytes)
    {
        ssize_t chunk;
        if (connection->response_fd_count != 0u)
        {
            struct msghdr message;
            struct iovec vector;
            struct cmsghdr *control_header;
            char control[CMSG_SPACE(SPARK_WEIGHTD_EXPORT_BATCH_MAX *
                sizeof(int))];
            memset(&message, 0, sizeof(message));
            vector.iov_base =
                connection->response + connection->response_written;
            vector.iov_len =
                connection->response_bytes - connection->response_written;
            message.msg_iov = &vector;
            message.msg_iovlen = 1u;
            message.msg_control = control;
            message.msg_controllen = CMSG_SPACE(
                connection->response_fd_count * sizeof(int));
            control_header = CMSG_FIRSTHDR(&message);
            control_header->cmsg_level = SOL_SOCKET;
            control_header->cmsg_type = SCM_RIGHTS;
            control_header->cmsg_len = CMSG_LEN(
                connection->response_fd_count * sizeof(int));
            memcpy(CMSG_DATA(control_header), connection->response_fds,
                connection->response_fd_count * sizeof(int));
            chunk = sendmsg(connection->fd, &message, 0);
            if (chunk >= 0)
            {
                SparkWeightdServerCloseStagedFds(connection);
            }
            else if (errno == EINTR)
            {
                continue;
            }
            else if (errno == EAGAIN || errno == EWOULDBLOCK)
            {
                SPARK_FAIL(SPARK_STATUS_PENDING);
            }
            else
            {
                return SPARK_STATUS_IO_ERROR;
            }
        }
        else
        {
            chunk = write(connection->fd,
                connection->response + connection->response_written,
                connection->response_bytes - connection->response_written);
            if (chunk < 0)
            {
                if (errno == EAGAIN || errno == EWOULDBLOCK)
                {
                    SPARK_FAIL(SPARK_STATUS_PENDING);
                }
                if (errno == EINTR)
                {
                    continue;
                }
                SPARK_FAIL(SPARK_STATUS_IO_ERROR);
            }
        }
        connection->response_written += (uint32_t)chunk;
    }
    connection->response_bytes = 0u;
    connection->response_written = 0u;
    return SPARK_STATUS_OK;
}

static void SparkWeightdServerHandleReadable(SparkWeightdServer *server,
    SparkWeightdConnection *connection)
{
    for (;;)
    {
        ssize_t chunk;
        if (connection->request_ready != 0u || connection->response_bytes != 0u)
        {
            return;
        }
        chunk = recv(connection->fd,
            connection->request + connection->request_bytes,
            sizeof(connection->request) - connection->request_bytes, 0);
        if (chunk < 0)
        {
            if (errno == EAGAIN || errno == EWOULDBLOCK)
            {
                return;
            }
            if (errno == EINTR)
            {
                continue;
            }
            connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
            return;
        }
        if (chunk == 0)
        {
            connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
            return;
        }
        connection->request_bytes += (uint32_t)chunk;
        if (connection->request_bytes < SPARK_WEIGHTD_IPC_HEADER_BYTES)
        {
            continue;
        }
        {
            const SparkWeightdIpcHeader *header =
                (const SparkWeightdIpcHeader *)connection->request;
            uint32_t expected_bytes;
            if (header->magic != SPARK_WEIGHTD_IPC_MAGIC ||
                SparkWeightdIpcAbiServed(header->abi_version) == 0u ||
                (connection->abi_version != 0u && connection->abi_version != header->abi_version) ||
                SparkWeightdKindResultKind(header->kind) == 0u ||
                header->body_bytes >
                    SPARK_WEIGHTD_IPC_MESSAGE_BYTES_MAX -
                        SPARK_WEIGHTD_IPC_HEADER_BYTES)
            {
                connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
                return;
            }
            expected_bytes =
                SPARK_WEIGHTD_IPC_HEADER_BYTES + header->body_bytes;
            if (connection->request_bytes < expected_bytes)
            {
                continue;
            }
            if (connection->request_bytes > expected_bytes)
            {
                fprintf(stderr, "weightd connection closed: %u bytes arrived for a %u-byte kind %u request; requests are one at a time\n",
                    connection->request_bytes, expected_bytes, header->kind);
                connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
                return;
            }
            if (SparkWeightdIpcValidateHeaderVersion(header, expected_bytes,
                    header->kind, header->abi_version) != SPARK_STATUS_OK)
            {
                connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
                return;
            }
            connection->abi_version = header->abi_version;
            if (header->kind != SPARK_WEIGHTD_IPC_KIND_HELLO &&
                header->kind != SPARK_WEIGHTD_IPC_KIND_MESH_WRITE &&
                header->kind != SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST &&
                header->kind != SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY &&
                header->kind != SPARK_WEIGHTD_IPC_KIND_MESH_STATUS)
            {
                connection->request_ready = 1u;
                return;
            }
            connection->response_bytes = SparkWeightdServerDispatch(server,
                connection, connection->request, connection->response);
            connection->response_written = 0u;
            connection->request_bytes = 0u;
            if (connection->response_bytes == 0u)
            {
                connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
                return;
            }
        }
    }
}

static uint32_t SparkWeightdServerClosable(SparkWeightdServer *server, uint32_t connection_index)
{
    const SparkWeightdConnection *connection = &server->connections[connection_index];
    if (connection->state != SPARK_WEIGHTD_CONNECTION_CLOSED || connection->fd < 0)
        return 0u;
    if (atomic_load_explicit(&server->dispatch_state,memory_order_acquire) == 0u)
        return 1u;
    return server->dispatch_connection != connection_index &&
        connection->attach_count == 0u &&
        connection->kv_pool_count == 0u &&
        connection->lane_mask == 0u &&
        connection->mesh_active == 0u ? 1u : 0u;
}

static SparkStatus SparkWeightdServerFlushAndDispatch(SparkWeightdServer *server)
{
    uint32_t connection_index;
    uint32_t dispatched = atomic_load_explicit(&server->dispatch_state,memory_order_acquire) != 0u ? 1u : 0u;
    for (connection_index = 0u;
        connection_index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX;
        connection_index++)
    {
        SparkWeightdConnection *connection = &server->connections[connection_index];
        if (connection->state == SPARK_WEIGHTD_CONNECTION_OPEN &&
            !(dispatched != 0u && server->dispatch_connection == connection_index) &&
            connection->response_bytes != 0u &&
            SparkWeightdServerFlushResponse(connection) == SPARK_STATUS_IO_ERROR)
        {
            connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
        }
    }
    for (connection_index = 0u;
        connection_index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX;
        connection_index++)
    {
        if (SparkWeightdServerClosable(server, connection_index) != 0u)
        {
            SparkWeightdServerCloseConnection(server, connection_index);
        }
    }
    if (atomic_load_explicit(&server->dispatch_state,memory_order_acquire) == 0u)
    {
        SparkWeightdServerPublish(server);
        for (uint32_t offset = 0u; offset < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; offset++)
        {
            uint32_t index = (server->dispatch_next + offset) % SPARK_WEIGHTD_CONNECTION_COUNT_MAX;
            SparkWeightdConnection *connection = &server->connections[index];
            if (connection->state != SPARK_WEIGHTD_CONNECTION_OPEN || connection->request_ready == 0u)
                continue;
            server->dispatch_connection = index;
            server->dispatch_next = (index + 1u) % SPARK_WEIGHTD_CONNECTION_COUNT_MAX;
            atomic_store_explicit(&server->dispatch_state,1u,memory_order_release);
            SparkStatus status = SparkWeightdWorkerSubmit(server->worker,SparkWeightdServerDispatchWork,server);
            if (status != SPARK_STATUS_OK)
            {
                atomic_store_explicit(&server->dispatch_state,0u,memory_order_release);
                SPARK_RETURN(status);
            }
            break;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdServerStep(SparkWeightdServer *server)
{
    struct pollfd poll_fds[SPARK_WEIGHTD_CONNECTION_COUNT_MAX + 2u];
    uint32_t poll_count = 0u;
    uint32_t connection_index;
    uint32_t poll_index;
    uint32_t dispatched;
    SparkStatus status;
    int poll_result;

    if (server == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }

    SparkWeightdServerCompleteWork(server);
    status = SparkWeightdServerFlushAndDispatch(server);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    SparkWeightdMeshPoll();
    if (atomic_load_explicit(&server->dispatch_state,memory_order_acquire) == 0u)
        (void)SparkWeightdServerExpireKv(server,SparkMonotonicNs());

    if (server->listen_fd >= 0)
    {
        poll_fds[poll_count].fd = server->listen_fd;
        poll_fds[poll_count].events = POLLIN;
        poll_fds[poll_count].revents = 0;
        poll_count++;
    }
    poll_fds[poll_count].fd = server->dispatch_notify[0];
    poll_fds[poll_count].events = POLLIN;
    poll_fds[poll_count].revents = 0;
    poll_count++;
    dispatched = atomic_load_explicit(&server->dispatch_state,memory_order_acquire) != 0u ? 1u : 0u;
    for (connection_index = 0u;
        connection_index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX;
        connection_index++)
    {
        SparkWeightdConnection *connection = &server->connections[connection_index];
        if (connection->state == SPARK_WEIGHTD_CONNECTION_OPEN)
        {
            short events = connection->request_ready != 0u ? 0 : POLLIN;
            if (connection->response_bytes != 0u &&
                !(dispatched != 0u && server->dispatch_connection == connection_index))
                events |= POLLOUT;
            poll_fds[poll_count].fd = connection->fd;
            poll_fds[poll_count].events = events;
            poll_fds[poll_count].revents = 0;
            poll_count++;
        }
    }
    poll_result = poll(poll_fds, (nfds_t)poll_count,
        (int)SPARK_WEIGHTD_SERVER_POLL_TIMEOUT_MS);
    if (poll_result < 0)
    {
        if (errno == EINTR)
        {
            return SPARK_STATUS_OK;
        }
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }

    poll_index = 0u;
    if (server->listen_fd >= 0)
    {
        if ((poll_fds[0].revents & POLLIN) != 0)
        {
            for (connection_index = 0u;
                connection_index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX;
                connection_index++)
            {
                SparkWeightdConnection *connection =
                    &server->connections[connection_index];
                if (connection->fd < 0)
                {
                    int fd = accept(server->listen_fd, 0, 0);
                    if (fd < 0)
                    {
                        break;
                    }
                    (void)fcntl(fd, F_SETFL, O_NONBLOCK);
                    connection->fd = fd;
                    connection->peer_pid = SparkWeightdConnectionPeerPid(fd);
                    connection->state = SPARK_WEIGHTD_CONNECTION_OPEN;
                    connection->hello_done = 0u;
                    connection->abi_version = 0u;
                    connection->request_bytes = 0u;
                    connection->request_ready = 0u;
                    connection->response_bytes = 0u;
                    connection->response_written = 0u;
                    connection->response_fd_count = 0u;
                }
            }
        }
        poll_index = 1u;
    }

    if ((poll_fds[poll_index].revents & POLLIN) != 0)
    {
        uint8_t bytes[64];
        while (read(server->dispatch_notify[0],bytes,sizeof(bytes)) > 0)
            ;
        SparkWeightdServerCompleteWork(server);
    }
    poll_index++;

    for (connection_index = 0u;
        connection_index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX;
        connection_index++)
    {
        SparkWeightdConnection *connection =
            &server->connections[connection_index];
        if (connection->state != SPARK_WEIGHTD_CONNECTION_OPEN)
        {
            continue;
        }
        if (poll_index < poll_count &&
            poll_fds[poll_index].fd == connection->fd)
        {
            short revents = poll_fds[poll_index].revents;
            poll_index++;
            if ((revents & (POLLHUP | POLLERR | POLLNVAL)) != 0)
            {
                connection->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
            }
            else if ((revents & POLLIN) != 0)
            {
                SparkWeightdServerHandleReadable(server, connection);
            }
        }
    }

    return SparkWeightdServerFlushAndDispatch(server);
}

SparkStatus SparkWeightdServerRun(SparkWeightdServer *server,
    const volatile sig_atomic_t *stop)
{
    if (server == 0 || stop == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    while (__atomic_load_n(stop, __ATOMIC_SEQ_CST) == 0)
    {
        SparkStatus status = SparkWeightdServerStep(server);
        if (status != SPARK_STATUS_OK)
        {
            SPARK_RETURN(status);
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdServerCreateUnbound(const SparkWeightdServerConfig *config,
    SparkWeightdServer **server)
{
    struct sockaddr_un address;
    SparkWeightdServer *instance;
    uint32_t index;

    if (config == 0 || config->socket_path == 0 ||
        config->socket_path[0] == '\0' ||
        strlen(config->socket_path) >= sizeof(address.sun_path) ||
        config->device_bytes_max == 0ull ||
        config->kv_reserve_bytes >= config->device_bytes_max || server == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    instance = (SparkWeightdServer *)calloc(1u, sizeof(*instance));
    if (instance == 0)
    {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    instance->config = *config;
    instance->config.socket_path = instance->socket_path;
    memset(instance->socket_path, 0, sizeof(instance->socket_path));
    memcpy(instance->socket_path, config->socket_path,
        strlen(config->socket_path) + 1u);
    {
        const char *meminfo = config->meminfo_path != 0 ? config->meminfo_path : SPARK_WEIGHTD_MEMINFO_PATH;
        uint64_t total = 0u,available = 0u;
        if (strlen(meminfo) >= sizeof(instance->meminfo_path))
        {
            free(instance);
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        memcpy(instance->meminfo_path, meminfo, strlen(meminfo) + 1u);
        instance->config.meminfo_path = instance->meminfo_path;
        instance->kv_margin_bytes = SparkWeightdMemInfoRead(meminfo,&total,&available) == SPARK_STATUS_OK ? SparkWeightdKvMemoryMargin(total) : UINT64_MAX;
        if (instance->kv_margin_bytes == UINT64_MAX)
            fprintf(stderr,"weightd kv memory margin unknown: %s gives no MemTotal and MemAvailable, so every KV pool grow is refused\n",meminfo);
        else
            fprintf(stderr,"weightd kv memory margin_bytes=%llu: earlyoom's %u%% of MemTotal %llu plus %llu runtime headroom\n",(unsigned long long)instance->kv_margin_bytes,
                SPARK_WEIGHTD_KV_EARLYOOM_PERCENT,(unsigned long long)total,(unsigned long long)SPARK_WEIGHTD_KV_RUNTIME_HEADROOM_BYTES);
    }
    instance->listen_fd = -1;
    instance->dispatch_notify[0] = -1;
    instance->dispatch_notify[1] = -1;
    atomic_init(&instance->dispatch_state,0u);
    atomic_init(&instance->published_arena_count,0u);
    atomic_init(&instance->published_resident_bytes,0u);
    atomic_init(&instance->published_lane_owned,0u);
    atomic_init(&instance->published_lane_orphan,0u);
    atomic_init(&instance->published_kv_committed_bytes,0u);
    atomic_init(&instance->published_kv_pool_count,0u);
    for (index = 0u; index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; index++)
    {
        instance->connections[index].fd = -1;
        instance->connections[index].state = SPARK_WEIGHTD_CONNECTION_CLOSED;
    }
    for (index = 0u; index < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; index++)
        instance->kv_pools[index].metadata_fd = -1;
    (void)SparkWeightdPacerInitialize(&instance->pacer, config->load_pace_bytes_per_second,
        SparkWeightdPacerNow, SparkWeightdPacerSleepNs, 0);
    (void)signal(SIGPIPE, SIG_IGN);
    if (pipe(instance->dispatch_notify) != 0 ||
        fcntl(instance->dispatch_notify[0],F_SETFL,O_NONBLOCK) != 0 ||
        fcntl(instance->dispatch_notify[1],F_SETFL,O_NONBLOCK) != 0 ||
        SparkGpuFree(0) != SPARK_GPU_SUCCESS ||
        SparkWeightdWorkerCreate(&instance->worker) != SPARK_STATUS_OK)
    {
        SparkWeightdServerDestroy(instance);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    *server = instance;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdServerListen(SparkWeightdServer *server)
{
    struct sockaddr_un address;
    if (server == 0 || server->listen_fd >= 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    (void)unlink(server->socket_path);
    server->listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (server->listen_fd < 0)
    {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, server->socket_path,
        strlen(server->socket_path) + 1u);
    if (bind(server->listen_fd, (const struct sockaddr *)&address,
            sizeof(address)) != 0 ||
        listen(server->listen_fd,
            (int)SPARK_WEIGHTD_CONNECTION_COUNT_MAX) != 0 ||
        fcntl(server->listen_fd,F_SETFL,O_NONBLOCK) != 0)
    {
        (void)close(server->listen_fd);
        server->listen_fd = -1;
        (void)unlink(server->socket_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    server->bound = 1u;
    (void)chmod(server->socket_path, 0600);
    server->daemon_generation = SparkMonotonicNs();
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdServerCreate(const SparkWeightdServerConfig *config,
    SparkWeightdServer **server)
{
    SparkWeightdServer *instance = 0;
    SparkStatus status = SparkWeightdServerCreateUnbound(config,&instance);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    status = SparkWeightdServerListen(instance);
    if (status != SPARK_STATUS_OK)
    {
        SparkWeightdServerDestroy(instance);
        SPARK_RETURN(status);
    }
    *server = instance;
    return SPARK_STATUS_OK;
}

void SparkWeightdServerDestroy(SparkWeightdServer *server)
{
    uint32_t index;
    if (server == 0)
    {
        return;
    }
    if (server->worker != 0)
    {
        while (SparkWeightdWorkerWaitIdle(server->worker,UINT64_C(1000000000)) == SPARK_STATUS_BUSY)
            ;
        if (SparkWeightdWorkerDestroy(server->worker) != SPARK_STATUS_OK)
            return;
        server->worker = 0;
    }
    for (index = 0u; index < SPARK_WEIGHTD_CONNECTION_COUNT_MAX; index++)
    {
        if (server->connections[index].state == SPARK_WEIGHTD_CONNECTION_OPEN)
        {
            server->connections[index].state = SPARK_WEIGHTD_CONNECTION_CLOSED;
        }
        if (server->connections[index].fd >= 0)
        {
            SparkWeightdServerCloseConnection(server, index);
        }
    }
    while (server->arena_count != 0u)
    {
        SparkWeightdServerFreeArenaSlot(server, server->arena_count - 1u);
    }
    for (index = 0u; index < SPARK_WEIGHTD_KV_POOL_COUNT_MAX; index++)
    {
        SparkWeightdKvPoolRelease(server, index, "daemon_exit");
    }
    for (index = 0u; index < server->held_pack_count; index++)
    {
        (void)SparkDeviceMemoryRelease(server->held_packs[index].memory);
    }
    server->held_pack_count = 0u;
    if (server->listen_fd >= 0)
    {
        (void)close(server->listen_fd);
    }
    if (server->dispatch_notify[0] >= 0)
        (void)close(server->dispatch_notify[0]);
    if (server->dispatch_notify[1] >= 0)
        (void)close(server->dispatch_notify[1]);
    if (server->bound != 0u)
        (void)unlink(server->config.socket_path);
    free(server);
}

uint32_t SparkWeightdServerArenaCount(const SparkWeightdServer *server)
{
    return server != 0 ? atomic_load_explicit(&server->published_arena_count,memory_order_acquire) : 0u;
}

uint64_t SparkWeightdServerResidentBytes(const SparkWeightdServer *server)
{
    return server != 0 ? atomic_load_explicit(&server->published_resident_bytes,memory_order_acquire) : 0ull;
}

uint64_t SparkWeightdServerKvCommittedBytes(const SparkWeightdServer *server)
{
    return server != 0 ? atomic_load_explicit(&server->published_kv_committed_bytes,memory_order_acquire) : 0ull;
}

uint32_t SparkWeightdServerKvPoolCount(const SparkWeightdServer *server)
{
    return server != 0 ? atomic_load_explicit(&server->published_kv_pool_count,memory_order_acquire) : 0u;
}


static SparkStatus SparkWeightdDeadlineRemaining(uint64_t deadline_ns,
    int *timeout_ms)
{
    uint64_t now = SparkMonotonicNs();
    if (now == 0ull)
    {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (now >= deadline_ns)
    {
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    *timeout_ms = (int)((deadline_ns - now) / 1000000ull) + 1;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdClientExchange(SparkWeightdClient *client,
    const void *request,
    uint32_t request_bytes,
    void *response,
    uint32_t response_bytes,
    uint64_t timeout_nanoseconds)
{
    const SparkWeightdIpcHeader *request_header = request;
    SparkWeightdIpcHeader *response_header = response;
    uint64_t now = SparkMonotonicNs();
    uint64_t timeout = timeout_nanoseconds != 0ull
        ? timeout_nanoseconds : SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS;
    uint64_t deadline;
    SparkStatus status;
    if (client == 0 || client->fd < 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (now == 0ull || timeout > UINT64_MAX - now)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    deadline = now + timeout;
    status = SparkIoSendAllBefore(client->fd,request,request_bytes,deadline);
    if (status == SPARK_STATUS_OK)
        status = SparkIoRecvAllBefore(client->fd,response,response_bytes,deadline);
    if (status == SPARK_STATUS_OK)
        status = SparkWeightdIpcValidateHeader(response_header,response_bytes,
            SparkWeightdKindResultKind(request_header->kind));
    if (status == SPARK_STATUS_OK && response_header->request_id != request_header->request_id)
        status = SPARK_STATUS_SCHEMA_ERROR;
    if (status != SPARK_STATUS_OK)
    {
        (void)close(client->fd);
        client->fd = -1;
    }
    SPARK_RETURN(status);
}

static int SparkWeightdClientConnectSocket(int fd,
    const struct sockaddr_un *address,
    uint64_t deadline_ns)
{
    struct timespec pause = {0, 10000000L};
    struct pollfd poll_fd;
    socklen_t bytes = sizeof(int);
    int error,timeout_ms;
    for (;;)
    {
        if (connect(fd, (const struct sockaddr *)address, sizeof(*address)) == 0)
            return 0;
        error = errno;
        if (error == EINTR)
            continue;
        if (error != EAGAIN && error != EINPROGRESS)
            return error;
        if (SparkWeightdDeadlineRemaining(deadline_ns, &timeout_ms) != SPARK_STATUS_OK)
            return error == EAGAIN ? EAGAIN : ETIMEDOUT;
        if (error == EAGAIN)
        {
            (void)nanosleep(&pause, 0);
            continue;
        }
        poll_fd.fd = fd;
        poll_fd.events = POLLOUT;
        poll_fd.revents = 0;
        if (poll(&poll_fd, 1u, timeout_ms) <= 0)
            return ETIMEDOUT;
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &bytes) != 0)
            return errno;
        return error;
    }
}

static SparkStatus SparkWeightdClientOpen(const char *socket_path,
    uint64_t timeout_nanoseconds,
    SparkWeightdClient **client,
    SparkWeightdHelloResult *hello_out,
    int *connect_errno)
{
    struct sockaddr_un address;
    SparkWeightdClient *instance;
    SparkWeightdIpcHello wire_hello;
    SparkWeightdIpcHelloAck wire_ack;
    SparkStatus status;
    uint64_t now = SparkMonotonicNs();
    uint64_t timeout = timeout_nanoseconds != 0ull
        ? timeout_nanoseconds : SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS;
    uint64_t deadline;
    int flags,error;

    if (connect_errno != 0)
    {
        *connect_errno = 0;
    }
    if (socket_path == 0 || socket_path[0] == '\0' ||
        strlen(socket_path) >= sizeof(address.sun_path) ||
        client == 0 || now == 0ull || timeout > UINT64_MAX - now)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    deadline = now + timeout;
    if (hello_out != 0)
    {
        memset(hello_out, 0, sizeof(*hello_out));
    }
    instance = (SparkWeightdClient *)calloc(1u, sizeof(*instance));
    if (instance == 0)
    {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    instance->lane = SPARK_WEIGHTD_LANE_NONE;
    instance->fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (instance->fd < 0)
    {
        free(instance);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
#if defined(SO_NOSIGPIPE)
    {
        int enable = 1;
        if (setsockopt(instance->fd, SOL_SOCKET, SO_NOSIGPIPE, &enable,
                sizeof(enable)) != 0)
        {
            (void)close(instance->fd);
            free(instance);
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
    }
#endif
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, socket_path, strlen(socket_path) + 1u);
    flags = fcntl(instance->fd, F_GETFL);
    error = flags < 0 || fcntl(instance->fd, F_SETFL, flags | O_NONBLOCK) != 0 ? errno :
        SparkWeightdClientConnectSocket(instance->fd, &address, deadline);
    if (error == 0 && fcntl(instance->fd, F_SETFL, flags) != 0)
        error = errno;
    if (error != 0)
    {
        (void)close(instance->fd);
        free(instance);
        if (connect_errno != 0)
        {
            *connect_errno = error;
        }
        if (error == EAGAIN || error == ETIMEDOUT)
        {
            SPARK_FAIL(SPARK_STATUS_BUSY);
        }
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    now = SparkMonotonicNs();
    if (now >= deadline)
    {
        (void)close(instance->fd);
        free(instance);
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }

    memset(&wire_hello, 0, sizeof(wire_hello));
    wire_hello.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire_hello.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire_hello.header.kind = SPARK_WEIGHTD_IPC_KIND_HELLO;
    wire_hello.header.body_bytes =
        SPARK_WEIGHTD_IPC_HELLO_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire_hello.header.request_id = ++instance->next_request_id;
    memset(&wire_ack, 0, sizeof(wire_ack));
    status = SparkWeightdClientExchange(instance, &wire_hello,
        SPARK_WEIGHTD_IPC_HELLO_BYTES, &wire_ack,
        SPARK_WEIGHTD_IPC_HELLO_ACK_BYTES, deadline - now);
    if (status != SPARK_STATUS_OK)
    {
        (void)close(instance->fd);
        free(instance);
        SPARK_RETURN(status);
    }
    if (wire_ack.status != (uint32_t)SPARK_STATUS_OK)
    {
        (void)close(instance->fd);
        free(instance);
        return SparkWeightdStatusFromWire(wire_ack.status);
    }
    if (hello_out != 0)
    {
        hello_out->status = SPARK_STATUS_OK;
        hello_out->daemon_generation = wire_ack.daemon_generation;
        hello_out->resident_bytes = wire_ack.resident_bytes;
        hello_out->device_bytes_max = wire_ack.device_bytes_max;
        hello_out->arena_count = wire_ack.arena_count;
    }
    instance->daemon_generation = wire_ack.daemon_generation;
    *client = instance;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientConnect(const char *socket_path,
    SparkWeightdClient **client,
    SparkWeightdHelloResult *hello_out)
{
    return SparkWeightdClientOpen(socket_path, 0ull, client, hello_out, 0);
}

SparkStatus SparkWeightdClientConnectWithin(const char *socket_path,
    uint64_t timeout_nanoseconds,
    SparkWeightdClient **client,
    SparkWeightdHelloResult *hello_out)
{
    if (timeout_nanoseconds == 0ull)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SparkWeightdClientOpen(socket_path, timeout_nanoseconds, client, hello_out, 0);
}

SparkStatus SparkWeightdClientMeshStatus(SparkWeightdClient *client,
    SparkWeightdIpcMeshStatusResult *result,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcMeshStatus wire;
    SparkStatus status;
    if (client == 0 || result == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(&wire, 0, sizeof(wire));
    SparkWeightdBuildHeader((uint8_t *)&wire, SPARK_WEIGHTD_IPC_KIND_MESH_STATUS,
        ++client->next_request_id);
    wire.layout = SPARK_WEIGHTD_MESH_STATUS_LAYOUT;
    memset(result, 0, sizeof(*result));
    status = SparkWeightdClientExchange(client, &wire, sizeof(wire), result,
        sizeof(*result), timeout_nanoseconds);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    if (result->layout == 0u || result->layout_compat == 0u ||
        result->layout_compat > result->layout ||
        result->daemon_generation != client->daemon_generation)
    {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    if (result->layout_compat > SPARK_WEIGHTD_MESH_STATUS_LAYOUT)
    {
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if (result->status > (uint32_t)SPARK_STATUS_MAXIMUM)
    {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static uint64_t SparkWeightdQueryRemaining(uint64_t started_ns,
    uint64_t timeout_nanoseconds,
    uint64_t floor_nanoseconds)
{
    uint64_t now = SparkMonotonicNs();
    uint64_t elapsed = now > started_ns ? now - started_ns : 0ull;
    uint64_t remaining = elapsed < timeout_nanoseconds ? timeout_nanoseconds - elapsed : 0ull;
    return remaining > floor_nanoseconds ? remaining : floor_nanoseconds;
}

SparkStatus SparkWeightdMeshStatusQuery(const char *socket_path,
    uint64_t timeout_nanoseconds,
    SparkWeightdIpcMeshStatusResult *result,
    uint32_t *outcome)
{
    SparkWeightdClient *client = 0;
    SparkWeightdHelloResult hello;
    SparkWeightdHelloResult again;
    uint64_t started = SparkMonotonicNs();
    int connect_error = 0;
    SparkStatus status;
    if (socket_path == 0 || result == 0 || outcome == 0 ||
        timeout_nanoseconds == 0ull)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *outcome = SPARK_WEIGHTD_MESH_QUERY_FAULT;
    status = SparkWeightdClientOpen(socket_path, timeout_nanoseconds, &client,
        &hello, &connect_error);
    if (status == SPARK_STATUS_OK)
    {
        status = SparkWeightdClientMeshStatus(client, result,
            SparkWeightdQueryRemaining(started, timeout_nanoseconds, UINT64_C(1000000)));
        SparkWeightdClientClose(client);
        client = 0;
        if (status == SPARK_STATUS_OK)
        {
            *outcome = SPARK_WEIGHTD_MESH_QUERY_ANSWERED;
            return SPARK_STATUS_OK;
        }
        if (status == SPARK_STATUS_IO_ERROR)
        {
            status = SparkWeightdClientOpen(socket_path,
                SparkWeightdQueryRemaining(started, timeout_nanoseconds, UINT64_C(1000000000)),
                &client, &again, &connect_error);
            SparkWeightdClientClose(client);
            if (status == SPARK_STATUS_OK && again.daemon_generation == hello.daemon_generation)
            {
                fprintf(stderr, "WD-STATUS-UNSERVED socket=%s daemon_generation=%llu: weightd closed the connection on MESH_STATUS (kind 41); it predates the readiness surface\n",
                    socket_path, (unsigned long long)hello.daemon_generation);
                *outcome = SPARK_WEIGHTD_MESH_QUERY_UNSERVED;
                return SPARK_STATUS_UNSUPPORTED;
            }
            fprintf(stderr, "WD-STATUS-RESTARTED socket=%s\n", socket_path);
            *outcome = SPARK_WEIGHTD_MESH_QUERY_ABSENT;
            return SPARK_STATUS_IO_ERROR;
        }
    }
    else if (connect_error == ENOENT || connect_error == ECONNREFUSED)
    {
        *outcome = SPARK_WEIGHTD_MESH_QUERY_ABSENT;
        return status;
    }
    if (status == SPARK_STATUS_BUSY)
    {
        *outcome = SPARK_WEIGHTD_MESH_QUERY_UNRESPONSIVE;
        return status;
    }
    if (status == SPARK_STATUS_ABI_MISMATCH)
    {
        *outcome = SPARK_WEIGHTD_MESH_QUERY_INCOMPATIBLE;
        return status;
    }
    SPARK_RETURN(status);
}

SparkStatus SparkWeightdClientAttach(SparkWeightdClient *client,
    const SparkWeightdAttachRequest *request,
    SparkWeightdAttachResult *result,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcAttach wire;
    SparkWeightdIpcAttachResult wire_result;
    SparkWeightdIdentity identity;
    SparkStatus status;

    if (client == 0 || request == 0 || result == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(result, 0, sizeof(*result));
    identity = request->identity;
    status = SparkWeightdIdentityPrepare(&identity);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    if (SparkWeightdStringBounded(request->pack_path,
            SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_ATTACH;
    wire.header.body_bytes =
        SPARK_WEIGHTD_IPC_ATTACH_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.identity = identity;
    memcpy(wire.pack_path, request->pack_path,
        strlen(request->pack_path) + 1u);
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        SPARK_WEIGHTD_IPC_ATTACH_BYTES, &wire_result,
        SPARK_WEIGHTD_IPC_ATTACH_RESULT_BYTES, timeout_nanoseconds);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    result->status = SparkWeightdStatusFromWire(wire_result.status);
    result->arena_generation = wire_result.arena_generation;
    result->device_handle = wire_result.device_handle;
    result->arena_bytes = wire_result.arena_bytes;
    result->resident_bytes = wire_result.resident_bytes;
    result->refcount = wire_result.refcount;
    result->arena_count = wire_result.arena_count;
    result->loaded_from_pack = wire_result.loaded_from_pack;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdClientReadFrameWithFds(SparkWeightdClient *client,
    uint8_t *buffer,
    uint32_t bytes,
    uint64_t deadline_ns,
    int *fds_out,
    uint32_t fds_capacity,
    uint32_t *fds_received);

static SparkStatus SparkWeightdMapSharedFd(int fd,uint64_t bytes,uint64_t expected_bytes,void **out)
{
    const size_t alignment = SPARK_WEIGHTD_MESH_HOST_PAGE_BYTES;
    struct stat info;
    uint8_t *raw;
    void *mapped;
    size_t reserved,prefix,suffix;
    uintptr_t aligned;
    *out = 0;
    if (bytes != expected_bytes || bytes > SIZE_MAX - alignment ||
        fstat(fd,&info) != 0 || info.st_size < 0 || (uint64_t)info.st_size < bytes)
        return SPARK_STATUS_SCHEMA_ERROR;
    reserved = (size_t)bytes + alignment;
    raw = mmap(0,reserved,PROT_NONE,MAP_PRIVATE | MAP_ANONYMOUS,-1,0);
    if (raw == MAP_FAILED) return SPARK_STATUS_IO_ERROR;
    aligned = ((uintptr_t)raw + alignment - 1u) & ~(uintptr_t)(alignment - 1u);
    prefix = aligned - (uintptr_t)raw;
    suffix = reserved - prefix - (size_t)bytes;
    mapped = mmap((void *)aligned,(size_t)bytes,PROT_READ | PROT_WRITE,MAP_SHARED | MAP_FIXED,fd,0);
    if (mapped == MAP_FAILED)
    { (void)munmap(raw,reserved); return SPARK_STATUS_IO_ERROR; }
    if (prefix != 0u && munmap(raw,prefix) != 0)
    { (void)munmap(raw,reserved); return SPARK_STATUS_IO_ERROR; }
    if (suffix != 0u && munmap((uint8_t *)mapped + bytes,suffix) != 0)
    { (void)munmap(mapped,(size_t)bytes + suffix); return SPARK_STATUS_IO_ERROR; }
    *out = mapped;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWeightdMapMeshFd(int fd,uint64_t bytes,void **out)
{
    return SparkWeightdMapSharedFd(fd,bytes,SPARK_WEIGHTD_MESH_REGION_BYTES,out);
}

static SparkStatus SparkWeightdClientAttachLazyKind(SparkWeightdClient *client,
    const SparkWeightdLazyAttachRequest *request,
    SparkWeightdLazyAttachResult *result,
    uint64_t timeout_nanoseconds,
    uint32_t kind)
{
    SparkWeightdIpcAttachLazy wire;
    SparkWeightdIpcAttachLazyResult wire_result;
    SparkWeightdIdentity identity;
    SparkStatus status;

    if (client == 0 || request == 0 || result == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(result, 0, sizeof(*result));
    identity = request->identity;
    status = SparkWeightdIdentityPrepare(&identity);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    if (SparkWeightdStringBounded(request->pack_path,
            SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = kind;
    wire.header.body_bytes =
        SPARK_WEIGHTD_IPC_ATTACH_LAZY_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.identity = identity;
    memcpy(wire.pack_path, request->pack_path,
        strlen(request->pack_path) + 1u);
    wire.expert_pool_bytes = request->expert_pool_bytes;
    memset(&wire_result, 0, sizeof(wire_result));
    {
        uint64_t now = SparkMonotonicNs();
        uint64_t deadline;
        int fds[2];
        uint32_t fds_received = 0u;
        if (now == 0ull)
        {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        deadline = now + (timeout_nanoseconds != 0ull
            ? timeout_nanoseconds
            : SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS);
        status = SparkIoSendAllBefore(client->fd,
            (const uint8_t *)&wire, SPARK_WEIGHTD_IPC_ATTACH_LAZY_BYTES,
            deadline);
        if (status == SPARK_STATUS_OK)
        {
            status = SparkWeightdClientReadFrameWithFds(client,
                (uint8_t *)&wire_result,
                SPARK_WEIGHTD_IPC_ATTACH_LAZY_RESULT_BYTES, deadline,
                fds, 2u, &fds_received);
        }
        if (status != SPARK_STATUS_OK)
        {
            (void)close(client->fd);
            client->fd = -1;
            SPARK_RETURN(status);
        }
        {
            const SparkWeightdIpcHeader *response_header =
                (const SparkWeightdIpcHeader *)&wire_result;
            if (SparkWeightdIpcValidateHeader(response_header,
                    sizeof(wire_result),
                    SparkWeightdKindResultKind(wire.header.kind)) !=
                    SPARK_STATUS_OK ||
                response_header->request_id != wire.header.request_id)
            {
                uint32_t close_index;
                for ( close_index = 0u; close_index < fds_received;
                    close_index++ )
                    (void)close(fds[close_index]);
                (void)close(client->fd);
                client->fd = -1;
                SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
            }
        }
        {
            uint32_t expected = (wire_result.mesh_ready != 0u ? 1u : 0u) +
                (wire_result.pool_fd_staged != 0u ? 1u : 0u);
            int32_t mesh_fd = -1,pool_fd = -1;
            if ( fds_received != expected )
            {
                uint32_t close_index;
                for ( close_index = 0u; close_index < fds_received;
                    close_index++ )
                    (void)close(fds[close_index]);
                (void)close(client->fd);
                client->fd = -1;
                SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
            }
            if ( wire_result.mesh_ready != 0u )
                mesh_fd = fds[0];
            if ( wire_result.pool_fd_staged != 0u )
                pool_fd = fds[wire_result.mesh_ready != 0u ? 1u : 0u];
            if ( wire_result.mesh_ready == 0u )
                wire_result.mesh_send_buffer_addr = 0u;
            if ( mesh_fd >= 0 )
            {
                void *mapped = 0;
                status = SparkWeightdMapMeshFd(mesh_fd,wire_result.mesh_send_buffer_bytes,&mapped);
                (void)close(mesh_fd);
                if (status != SPARK_STATUS_OK)
                {
                    if (pool_fd >= 0) (void)close(pool_fd);
                    return status;
                }
                wire_result.mesh_send_buffer_addr = (uint64_t)(uintptr_t)mapped;
                result->mesh_mapping = mapped;
            }
            wire_result.pool_fd = pool_fd;
        }
    }
    if (wire_result.status != (uint32_t)SPARK_STATUS_OK)
    {
        result->status = SparkWeightdStatusFromWire(wire_result.status);
        result->resident_bytes = wire_result.resident_bytes;
        result->arena_count = wire_result.arena_count;
        return result->status;
    }
    result->status = SPARK_STATUS_OK;
    result->arena_generation = wire_result.arena_generation;
    result->device_handle = wire_result.device_handle;
    result->arena_bytes = wire_result.arena_bytes;
    result->resident_bytes = wire_result.resident_bytes;
    result->expert_pool_bytes = wire_result.expert_pool_bytes;
    result->refcount = wire_result.refcount;
    result->arena_count = wire_result.arena_count;
    result->expert_count = wire_result.expert_count;
    memcpy(result->manifest_sha256,wire_result.manifest_sha256,sizeof(result->manifest_sha256));
    result->chunk_bytes = wire_result.chunk_bytes;
    result->chunk_count = wire_result.chunk_count;
    result->loaded_from_pack = wire_result.loaded_from_pack;
    result->mesh_ready = wire_result.mesh_ready;
    result->mesh_send_buffer_addr = wire_result.mesh_send_buffer_addr;
    result->mesh_send_buffer_bytes = wire_result.mesh_send_buffer_bytes;
    result->pool_fd = wire_result.pool_fd;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientAttachLazy(SparkWeightdClient *client,
    const SparkWeightdLazyAttachRequest *request,
    SparkWeightdLazyAttachResult *result,
    uint64_t timeout_nanoseconds)
{
    return(SparkWeightdClientAttachLazyKind(client,request,result,
        timeout_nanoseconds,SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY));
}

SparkStatus SparkWeightdClientAttachLazyShared(SparkWeightdClient *client,
    const SparkWeightdLazyAttachRequest *request,
    SparkWeightdLazyAttachResult *result,
    uint64_t timeout_nanoseconds)
{
    return(SparkWeightdClientAttachLazyKind(client,request,result,
        timeout_nanoseconds,SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED));
}


SparkStatus SparkWeightdClientHold(SparkWeightdClient *client,
    const SparkWeightdIdentity *identity,
    const char *pack_path,
    SparkWeightdHoldResult *result,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcHold wire;
    SparkWeightdIpcHoldResult wire_result;
    const SparkWeightdIpcHeader *response_header = (const SparkWeightdIpcHeader *)&wire_result;
    SparkStatus status;
    uint64_t now, deadline;
    uint32_t fds_received = 0u, index;
    int fds[2];
    if (client == 0 || identity == 0 || pack_path == 0 || result == 0 || client->fd < 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(result, 0, sizeof(*result));
    result->fd = -1;
    memset(&wire, 0, sizeof(wire));
    wire.identity = *identity;
    status = SparkWeightdIdentityPrepare(&wire.identity);
    if (status != SPARK_STATUS_OK)
        SPARK_RETURN(status);
    if (SparkWeightdStringBounded(pack_path, SPARK_WEIGHTD_PATH_BYTES) != SPARK_STATUS_OK)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkWeightdBuildHeader((uint8_t *)&wire, SPARK_WEIGHTD_IPC_KIND_HOLD, ++client->next_request_id);
    memcpy(wire.pack_path, pack_path, strlen(pack_path) + 1u);
    memset(&wire_result, 0, sizeof(wire_result));
    now = SparkMonotonicNs();
    if (now == 0ull)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    deadline = now + (timeout_nanoseconds != 0ull ? timeout_nanoseconds : SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS);
    status = SparkIoSendAllBefore(client->fd, (const uint8_t *)&wire, SPARK_WEIGHTD_IPC_HOLD_BYTES, deadline);
    if (status == SPARK_STATUS_OK)
        status = SparkWeightdClientReadFrameWithFds(client, (uint8_t *)&wire_result,
            SPARK_WEIGHTD_IPC_HOLD_RESULT_BYTES, deadline, fds, 2u, &fds_received);
    if (status != SPARK_STATUS_OK)
    {
        fprintf(stderr, "weightd hold: no reply to kind %u (HOLD), status=%s; a weightd without held packs closes the connection on that kind, and a device without unified memory binds packs only through it\n",
            SPARK_WEIGHTD_IPC_KIND_HOLD, SparkStatusToString(status));
        (void)close(client->fd);
        client->fd = -1;
        SPARK_RETURN(status);
    }
    status = SparkWeightdIpcValidateHeader(response_header, sizeof(wire_result), SPARK_WEIGHTD_IPC_KIND_HOLD_RESULT);
    if (status == SPARK_STATUS_OK && response_header->request_id != wire.header.request_id)
        status = SPARK_STATUS_SCHEMA_ERROR;
    if (status == SPARK_STATUS_OK)
        status = SparkWeightdStatusFromWire(wire_result.status);
    if (status == SPARK_STATUS_OK && (wire_result.fd_staged != 1u || fds_received != 1u))
        status = SPARK_STATUS_IO_ERROR;
    if (status != SPARK_STATUS_OK)
    {
        for (index = 0u; index < fds_received; index++)
            (void)close(fds[index]);
        result->status = status;
        SPARK_RETURN(status);
    }
    result->status = SPARK_STATUS_OK;
    result->held_bytes = wire_result.held_bytes;
    result->allocation_bytes = wire_result.allocation_bytes;
    result->generation = wire_result.generation;
    result->load_ns = wire_result.load_ns;
    result->first_hold = wire_result.first_hold;
    result->held_count = wire_result.held_count;
    result->fd = fds[0];
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientMeshActivity(SparkWeightdClient *client,
    uint64_t generation, uint32_t active, uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcMeshActivity wire;
    SparkWeightdIpcMeshActivityResult wire_result;
    SparkStatus status;
    if ( client == 0 || generation == 0u || active > 1u ||
         client->lane >= SPARK_WEIGHTD_MESH_MAX_LANES ||
         client->topology.rank_count == 0u )
        return SPARK_STATUS_INVALID_ARGUMENT;
    memset(&wire,0,sizeof(wire));
    SparkWeightdBuildHeader((uint8_t *)&wire,SPARK_WEIGHTD_IPC_KIND_MESH_ACTIVITY,
        ++client->next_request_id);
    wire.generation = generation;
    wire.active = active;
    wire.lane = client->lane;
    memset(&wire_result,0,sizeof(wire_result));
    status = SparkWeightdClientExchange(client,&wire,sizeof(wire),&wire_result,
        sizeof(wire_result),timeout_nanoseconds);
    return status == SPARK_STATUS_OK ?
        SparkWeightdStatusFromWire(wire_result.status) : status;
}

SparkStatus SparkWeightdClientMeshWrite(
    SparkWeightdClient *client,
    uint32_t peer_rank,
    uint64_t source_offset,
    uint64_t remote_offset,
    uint32_t length,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcMeshWrite wire;
    SparkWeightdIpcMeshWriteResult wire_result;
    SparkStatus status;

    if ( client == 0 )
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_MESH_WRITE;
    wire.header.body_bytes =
        sizeof(wire) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.peer_rank = peer_rank;
    wire.source_offset = source_offset;
    wire.remote_offset = remote_offset;
    wire.length = length;
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        (uint32_t)sizeof(wire), &wire_result,
        (uint32_t)sizeof(wire_result), timeout_nanoseconds);
    if ( status != SPARK_STATUS_OK )
        SPARK_RETURN(status);
    if ( wire_result.status != (uint32_t)SPARK_STATUS_OK )
        return SparkWeightdStatusFromWire(wire_result.status);
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientMeshBroadcast(
    SparkWeightdClient *client,
    uint32_t peer_mask,
    uint64_t source_offset,
    uint64_t remote_offset,
    uint32_t length,
    uint64_t seq_value,
    uint64_t seq_remote_offset,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcMeshBroadcast wire;
    SparkWeightdIpcMeshBroadcastResult wire_result;
    SparkStatus status;

    if ( client == 0 )
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_MESH_BROADCAST;
    wire.header.body_bytes =
        sizeof(wire) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.peer_mask = peer_mask;
    wire.source_offset = source_offset;
    wire.remote_offset = remote_offset;
    wire.length = length;
    wire.seq_value = seq_value;
    wire.seq_remote_offset = seq_remote_offset;
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        (uint32_t)sizeof(wire), &wire_result,
        (uint32_t)sizeof(wire_result), timeout_nanoseconds);
    if ( status != SPARK_STATUS_OK )
        SPARK_RETURN(status);
    if ( wire_result.status != (uint32_t)SPARK_STATUS_OK )
        return SparkWeightdStatusFromWire(wire_result.status);
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientLaneAcquire(SparkWeightdClient *client,
    uint32_t requested_lane,const SparkWeightdMeshTopology *topology,
    uint32_t *lane_out,uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcLaneAcquire wire;
    SparkWeightdIpcLaneAcquireResult wire_result;
    SparkStatus status;

    if ( client == 0 || lane_out == 0 ||
         (requested_lane != SPARK_WEIGHTD_LANE_NONE &&
          requested_lane >= SPARK_WEIGHTD_MESH_MAX_LANES) )
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_LANE_ACQUIRE;
    wire.header.body_bytes =
        sizeof(wire) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.requested_lane = requested_lane;
    if (topology != 0) wire.topology = *topology;
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        (uint32_t)sizeof(wire), &wire_result,
        (uint32_t)sizeof(wire_result), timeout_nanoseconds);
    if ( status != SPARK_STATUS_OK )
        SPARK_RETURN(status);
    if ( wire_result.status != (uint32_t)SPARK_STATUS_OK )
        return SparkWeightdStatusFromWire(wire_result.status);
    if ( wire_result.lane >= SPARK_WEIGHTD_MESH_MAX_LANES ||
         (requested_lane != SPARK_WEIGHTD_LANE_NONE &&
          wire_result.lane != requested_lane) )
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    client->lane = wire_result.lane;
    client->topology = wire.topology;
    *lane_out = wire_result.lane;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientLaneBind(SparkWeightdClient *owner,
    SparkWeightdClient *peer,uint32_t band,
    const SparkWeightdMeshTopology *topology,uint32_t *lane_out)
{
    uint32_t prior;
    if ( owner == 0 || peer == 0 || topology == 0 || lane_out == 0 || band >= 2u ||
         topology->rank_count == 0u ||
         memcmp(&owner->topology,topology,sizeof(*topology)) != 0 ||
         owner->lane >= SPARK_WEIGHTD_MESH_MAX_LANES ||
         owner->daemon_generation != peer->daemon_generation )
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ( SparkWeightdClientAlive(owner) == 0u || SparkWeightdClientAlive(peer) == 0u )
        return SPARK_STATUS_IO_ERROR;
    prior = atomic_fetch_or_explicit(&owner->lane_bands,1u << band,memory_order_acq_rel);
    if ( (prior & (1u << band)) != 0u )
        return SPARK_STATUS_DUPLICATE;
    peer->lane = owner->lane;
    peer->topology = owner->topology;
    *lane_out = owner->lane;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientLaneUnbind(SparkWeightdClient *owner,uint32_t band)
{
    if ( owner == 0 || band >= 2u )
        return SPARK_STATUS_INVALID_ARGUMENT;
    return (atomic_fetch_and_explicit(&owner->lane_bands,~(1u << band),
        memory_order_acq_rel) & (1u << band)) != 0u ?
        SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

SparkStatus SparkWeightdClientEvict(SparkWeightdClient *client,
    uint32_t target_lane,
    uint32_t *released_leases_out,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcEvict wire;
    SparkWeightdIpcEvictResult wire_result;
    SparkStatus status;

    if ( client == 0 || released_leases_out == 0 ||
        target_lane >= SPARK_WEIGHTD_MESH_MAX_LANES )
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_EVICT;
    wire.header.body_bytes =
        sizeof(wire) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.target_lane = target_lane;
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        (uint32_t)sizeof(wire), &wire_result,
        (uint32_t)sizeof(wire_result), timeout_nanoseconds);
    if ( status != SPARK_STATUS_OK )
        SPARK_RETURN(status);
    *released_leases_out = wire_result.released_leases;
    if ( wire_result.status != (uint32_t)SPARK_STATUS_OK )
        return SparkWeightdStatusFromWire(wire_result.status);
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientKvPoolDrop(SparkWeightdClient *client,
    const char *label,
    SparkWeightdKvPoolDropResult *result,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcKvPoolDrop wire;
    SparkWeightdIpcKvPoolDropResult wire_result;
    SparkStatus status;
    size_t length;

    if ( client == 0 || label == 0 || result == 0 )
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    length = strlen(label);
    if ( length == 0u || length >= sizeof(wire.label) )
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(result, 0, sizeof(*result));
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_KV_POOL_DROP;
    wire.header.body_bytes = sizeof(wire) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    memcpy(wire.label, label, length);
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        (uint32_t)sizeof(wire), &wire_result,
        (uint32_t)sizeof(wire_result), timeout_nanoseconds);
    if ( status != SPARK_STATUS_OK )
        SPARK_RETURN(status);
    if ( wire_result.status != (uint32_t)SPARK_STATUS_OK )
        return SparkWeightdStatusFromWire(wire_result.status);
    result->released_bytes = wire_result.released_bytes;
    result->released_count = wire_result.released_count;
    result->busy_count = wire_result.busy_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientResidency(SparkWeightdClient *client,
    uint64_t arena_generation,
    SparkWeightdResidency *residency,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcResidency wire;
    SparkWeightdIpcResidencyResult wire_result;
    SparkStatus status;

    if ( client == 0 || residency == 0 )
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(residency, 0, sizeof(*residency));
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_RESIDENCY;
    wire.header.body_bytes =
        sizeof(wire) - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.arena_generation = arena_generation;
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        (uint32_t)sizeof(wire), &wire_result,
        (uint32_t)sizeof(wire_result), timeout_nanoseconds);
    if ( status != SPARK_STATUS_OK )
        SPARK_RETURN(status);
    if ( wire_result.status != (uint32_t)SPARK_STATUS_OK )
        return SparkWeightdStatusFromWire(wire_result.status);
    if ( wire_result.present_count > wire_result.group_count ||
        wire_result.fixed_pool > 1u )
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    residency->present_bytes = wire_result.present_bytes;
    residency->epoch = wire_result.epoch;
    residency->group_count = wire_result.group_count;
    residency->present_count = wire_result.present_count;
    residency->fixed_pool = wire_result.fixed_pool;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientEnsure(SparkWeightdClient *client,
    uint64_t arena_generation,
    uint32_t layer,
    uint32_t expert,
    SparkWeightdEnsureResult *result,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcEnsure wire;
    SparkWeightdIpcEnsureResult wire_result;
    SparkStatus status;

    if (client == 0 || result == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(result, 0, sizeof(*result));
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_ENSURE;
    wire.header.body_bytes =
        SPARK_WEIGHTD_IPC_ENSURE_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.arena_generation = arena_generation;
    wire.layer = layer;
    wire.expert = expert;
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        SPARK_WEIGHTD_IPC_ENSURE_BYTES, &wire_result,
        SPARK_WEIGHTD_IPC_ENSURE_RESULT_BYTES, timeout_nanoseconds);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    result->status = SparkWeightdStatusFromWire(wire_result.status);
    result->arena_generation = wire_result.arena_generation;
    result->device_offset = wire_result.device_offset;
    result->expert_bytes = wire_result.expert_bytes;
    result->resident_bytes = wire_result.resident_bytes;
    result->load_ns = wire_result.load_ns;
    result->loaded = wire_result.loaded;
    return result->status;
}


static SparkStatus SparkWeightdReceiveFds(struct msghdr *message,int *fds,uint32_t capacity,uint32_t *count)
{
	struct cmsghdr *header;
	int32_t fd;
	uint32_t i,bytes,n,bad = ((message->msg_flags & MSG_CTRUNC) != 0);
	for (header=CMSG_FIRSTHDR(message); header!=0; header=CMSG_NXTHDR(message,header))
	{
		if ( header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS )
			continue;
		if ( header->cmsg_len < CMSG_LEN(0) )
			return(SPARK_STATUS_IO_ERROR);
		bytes = (uint32_t)(header->cmsg_len - CMSG_LEN(0));
		n = (bytes / sizeof(int));
		if ( (bytes % sizeof(int)) != 0u )
			bad = 1u;
		for (i=0u; i<n; i++)
		{
			memcpy(&fd,(uint8_t *)CMSG_DATA(header) + (i * sizeof(int)),sizeof(fd));
			if ( *count >= capacity || fcntl(fd,F_SETFD,FD_CLOEXEC) != 0 )
			{
				(void)close(fd);
				bad = 1u;
			}
			else
				fds[(*count)++] = fd;
		}
	}
	return(bad != 0u ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK);
}

static SparkStatus SparkWeightdClientReadFrameWithFds(
    SparkWeightdClient *client,
    uint8_t *buffer,
    uint32_t bytes,
    uint64_t deadline_ns,
    int *fds_out,
    uint32_t fds_capacity,
    uint32_t *fds_received)
{
    char control[253u * CMSG_SPACE(sizeof(int))];
    uint32_t received = 0u;
    uint32_t fd_count = 0u;

    *fds_received = 0u;
    while (received < bytes)
    {
        ssize_t chunk;
        struct pollfd poll_fd;
        int timeout_ms;
        SparkStatus deadline_status = SparkWeightdDeadlineRemaining(
            deadline_ns, &timeout_ms);
        if (deadline_status != SPARK_STATUS_OK)
        {
            goto fail;
        }
        poll_fd.fd = client->fd;
        poll_fd.events = POLLIN;
        poll_fd.revents = 0;
        if (poll(&poll_fd, 1u, timeout_ms) <= 0)
        {
            goto fail;
        }
        if (received == 0u)
        {
            struct msghdr message;
            struct iovec vector;
            memset(&message, 0, sizeof(message));
            vector.iov_base = buffer;
            vector.iov_len = bytes;
            message.msg_iov = &vector;
            message.msg_iovlen = 1u;
            message.msg_control = control;
            message.msg_controllen = sizeof(control);
#ifdef MSG_CMSG_CLOEXEC
            chunk = recvmsg(client->fd, &message, MSG_CMSG_CLOEXEC);
#else
            chunk = recvmsg(client->fd, &message, 0);
#endif
            if (chunk < 0 && errno == EINTR)
            {
                continue;
            }
            if (chunk <= 0)
            {
                goto fail;
            }
            if (SparkWeightdReceiveFds(&message,fds_out,fds_capacity,&fd_count) != SPARK_STATUS_OK)
                goto fail;

        }
        else
        {
            chunk = recv(client->fd, buffer + received, bytes - received, 0);
            if (chunk < 0 && errno == EINTR)
            {
                continue;
            }
            if (chunk <= 0)
            {
                goto fail;
            }
        }
        received += (uint32_t)chunk;
    }

    *fds_received = fd_count;
    return SPARK_STATUS_OK;
fail:
    while (fd_count != 0u)
    {
        (void)close(fds_out[--fd_count]);
    }
    *fds_received = 0u;
    SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus SparkWeightdClientExportExchange(SparkWeightdClient *client,const void *request,uint32_t request_bytes,void *response,uint32_t response_bytes,int *fds,uint32_t *received,uint64_t timeout)
{
	uint64_t now = SparkMonotonicNs(),deadline;
	SparkStatus status;
	*received = 0u;
	if ( timeout == 0u )
		timeout = SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS;
	if ( now == 0u || timeout > (UINT64_MAX - now) )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	deadline = (now + timeout);
	status = SparkIoSendAllBefore(client->fd,request,request_bytes,deadline);
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdClientReadFrameWithFds(client,response,response_bytes,deadline,fds,SPARK_WEIGHTD_EXPORT_BATCH_MAX,received);
	if ( status != SPARK_STATUS_OK )
	{
		(void)close(client->fd);
		client->fd = -1;
	}
	SPARK_RETURN(status);
}

SparkStatus SparkWeightdClientMeshMap(SparkWeightdClient *client,
    void **mapping,uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcHeader request;
    SparkWeightdIpcMeshMapResult response;
    int fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
    uint32_t received = 0u;
    SparkStatus status;
    if (client == 0 || mapping == 0) return SPARK_STATUS_INVALID_ARGUMENT;
    *mapping = 0;
    if (client->next_request_id == UINT64_MAX) return SPARK_STATUS_CAPACITY_EXCEEDED;
    memset(&response,0,sizeof(response));
    SparkWeightdBuildHeader((uint8_t *)&request,SPARK_WEIGHTD_IPC_KIND_MESH_MAP,++client->next_request_id);
    status = SparkWeightdClientExportExchange(client,&request,sizeof(request),&response,sizeof(response),fds,&received,timeout_nanoseconds);
    if (status != SPARK_STATUS_OK) return status;
    status = SparkWeightdIpcValidateHeader(&response.header,sizeof(response),SPARK_WEIGHTD_IPC_KIND_MESH_MAP_RESULT);
    if (status == SPARK_STATUS_OK && (response.header.request_id != request.request_id || response.reserved != 0u ||
        received != (response.status == SPARK_STATUS_OK ? 1u : 0u)))
        status = SPARK_STATUS_SCHEMA_ERROR;
    if (status == SPARK_STATUS_OK) status = SparkWeightdStatusFromWire(response.status);
    if (status == SPARK_STATUS_OK) status = SparkWeightdMapMeshFd(fds[0],response.bytes,mapping);
    while (received != 0u) (void)close(fds[--received]);
    return status;
}

SparkStatus SparkWeightdClientMeshStagingMap(SparkWeightdClient *client,
    void **mapping,uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcHeader request;
    SparkWeightdIpcMeshStagingMapResult response;
    int fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
    uint32_t received = 0u;
    SparkStatus status;
    if (client == 0 || mapping == 0) return SPARK_STATUS_INVALID_ARGUMENT;
    *mapping = 0;
    if (client->next_request_id == UINT64_MAX) return SPARK_STATUS_CAPACITY_EXCEEDED;
    memset(&response,0,sizeof(response));
    SparkWeightdBuildHeader((uint8_t *)&request,SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP,++client->next_request_id);
    status = SparkWeightdClientExportExchange(client,&request,sizeof(request),&response,sizeof(response),fds,&received,timeout_nanoseconds);
    if (status != SPARK_STATUS_OK) return status;
    status = SparkWeightdIpcValidateHeader(&response.header,sizeof(response),SPARK_WEIGHTD_IPC_KIND_MESH_STAGING_MAP_RESULT);
    if (status == SPARK_STATUS_OK && (response.header.request_id != request.request_id ||
        received != (response.status == SPARK_STATUS_OK ? 1u : 0u)))
        status = SPARK_STATUS_SCHEMA_ERROR;
    if (status == SPARK_STATUS_OK) status = SparkWeightdStatusFromWire(response.status);
    if (status == SPARK_STATUS_OK && ((response.capabilities & SPARK_WEIGHTD_MESH_CAPABILITY_PEER_ROUTES) == 0u ||
        response.slot_bytes != SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES ||
        response.band_bytes != SPARK_WEIGHTD_MESH_STAGING_BAND_BYTES))
        status = SPARK_STATUS_SCHEMA_ERROR;
    if (status == SPARK_STATUS_OK) status = SparkWeightdMapSharedFd(fds[0],response.bytes,SPARK_WEIGHTD_MESH_STAGING_BYTES,mapping);
    while (received != 0u) (void)close(fds[--received]);
    return status;
}

SparkStatus SparkWeightdClientKvPoolAttach(SparkWeightdClient *client,const SparkWeightdKvPoolRequest *request,SparkWeightdKvPoolGrant *grant,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcKvPoolAttach wire;
	SparkWeightdIpcKvPoolAttachResult response;
	int fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
	uint32_t received = 0u,expected;
	SparkStatus status;
	if ( client == 0 || request == 0 || grant == 0 || request->label == 0 || request->label[0] == '\0' || strlen(request->label) >= sizeof(wire.label) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(grant,0,sizeof(*grant));
	grant->metadata_fd = -1;
	if ( client->next_request_id == UINT64_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&wire,0,sizeof(wire));
	memset(&response,0,sizeof(response));
	SparkWeightdBuildHeader((uint8_t *)&wire,SPARK_WEIGHTD_IPC_KIND_KV_POOL_ATTACH,++client->next_request_id);
	memcpy(wire.key,request->key,sizeof(wire.key));
	wire.device_bytes = request->device_bytes;
	wire.minimum_bytes = request->minimum_bytes;
	wire.chunk_bytes = request->chunk_bytes;
	wire.metadata_bytes = request->metadata_bytes;
	memcpy(wire.label,request->label,strlen(request->label));
	status = SparkWeightdClientExportExchange(client,&wire,sizeof(wire),&response,sizeof(response),fds,&received,timeout_nanoseconds);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkWeightdIpcValidateHeader(&response.header,sizeof(response),SPARK_WEIGHTD_IPC_KIND_KV_POOL_ATTACH_RESULT);
	grant->kv_reserve_bytes = response.kv_reserve_bytes;
	grant->kv_committed_bytes = response.kv_committed_bytes;
	expected = response.status == SPARK_STATUS_OK ? response.metadata_fd_count : 0u;
	if ( status == SPARK_STATUS_OK && (response.header.request_id != wire.header.request_id || received != expected ||
		(response.status == SPARK_STATUS_OK && (response.chunk_bytes != request->chunk_bytes || response.chunk_capacity == 0u || response.chunk_capacity > SPARK_WEIGHTD_KV_POOL_CHUNKS_MAX ||
		response.chunk_count > response.chunk_capacity || response.metadata_fd_count != (request->metadata_bytes != 0u ? 1u : 0u) || response.metadata_bytes != request->metadata_bytes ||
		response.device_bytes != response.chunk_bytes * response.chunk_capacity || response.device_bytes < request->device_bytes))) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdStatusFromWire(response.status);
	if ( status != SPARK_STATUS_OK )
	{
		while ( received != 0u )
			(void)close(fds[--received]);
		SPARK_RETURN(status);
	}
	grant->pool_generation = response.pool_generation;
	grant->chunk_bytes = response.chunk_bytes;
	grant->chunk_capacity = response.chunk_capacity;
	grant->chunk_count = response.chunk_count;
	grant->device_bytes = response.device_bytes;
	grant->metadata_bytes = response.metadata_bytes;
	grant->reattached = response.reattached;
	grant->metadata_fd = response.metadata_fd_count != 0u ? fds[0] : -1;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientKvSharedAttach(SparkWeightdClient *client,const SparkWeightdKvSharedRequest *request,SparkWeightdKvSharedGrant *grant,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcKvSharedAttach wire;
	SparkWeightdIpcKvSharedAttachResult response;
	int fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
	uint32_t received = 0u,expected;
	SparkStatus status;
	if ( client == 0 || request == 0 || grant == 0 || request->label == 0 || request->label[0] == '\0' || strlen(request->label) >= sizeof(wire.label) || request->alignment_pages == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(grant,0,sizeof(*grant));
	grant->metadata_fd = -1;
	if ( client->next_request_id == UINT64_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&wire,0,sizeof(wire));
	memset(&response,0,sizeof(response));
	SparkWeightdBuildHeader((uint8_t *)&wire,SPARK_WEIGHTD_IPC_KIND_KV_SHARED_ATTACH,++client->next_request_id);
	memcpy(wire.key,request->key,sizeof(wire.key));
	memcpy(wire.layout_sha256,request->layout_sha256,sizeof(wire.layout_sha256));
	wire.chunk_bytes = request->chunk_bytes;
	wire.page_bytes = request->page_bytes;
	wire.alignment_pages = request->alignment_pages;
	memcpy(wire.label,request->label,strlen(request->label));
	status = SparkWeightdClientExportExchange(client,&wire,sizeof(wire),&response,sizeof(response),fds,&received,timeout_nanoseconds);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkWeightdIpcValidateHeader(&response.header,sizeof(response),SPARK_WEIGHTD_IPC_KIND_KV_SHARED_ATTACH_RESULT);
	expected = response.status == SPARK_STATUS_OK ? 1u : 0u;
	if ( status == SPARK_STATUS_OK && (response.header.request_id != wire.header.request_id || received != expected ||
		(response.status == SPARK_STATUS_OK && (response.chunk_bytes != request->chunk_bytes || response.slot_count == 0u || response.slot_count % request->alignment_pages != 0u ||
		response.device_bytes != (uint64_t)response.slot_count * request->page_bytes || response.chunk_count != response.device_bytes / response.chunk_bytes ||
		response.metadata_fd_count != 1u || response.metadata_bytes != SparkKvSharedIndexBytes(response.slot_count) || response.holder >= SPARK_KV_SHARED_INDEX_HOLDERS_MAX))) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdStatusFromWire(response.status);
	if ( status != SPARK_STATUS_OK )
	{
		while ( received != 0u )
			(void)close(fds[--received]);
		if ( status == SPARK_STATUS_UNSUPPORTED )
			return(status);
		SPARK_RETURN(status);
	}
	grant->pool_generation = response.pool_generation;
	grant->chunk_bytes = response.chunk_bytes;
	grant->device_bytes = response.device_bytes;
	grant->metadata_bytes = response.metadata_bytes;
	grant->chunk_count = response.chunk_count;
	grant->holder = response.holder;
	grant->created = response.created;
	grant->slot_count = response.slot_count;
	grant->metadata_fd = fds[0];
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientKvPoolExport(SparkWeightdClient *client,uint64_t pool_generation,uint32_t first_chunk,uint32_t chunk_count,int *fds,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcKvPoolExport wire;
	SparkWeightdIpcKvPoolExportResult response;
	int received_fds[SPARK_WEIGHTD_EXPORT_BATCH_MAX];
	uint32_t received = 0u,index;
	SparkStatus status;
	if ( client == 0 || fds == 0 || chunk_count == 0u || chunk_count > SPARK_WEIGHTD_KV_POOL_EXPORT_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( client->next_request_id == UINT64_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&wire,0,sizeof(wire));
	memset(&response,0,sizeof(response));
	SparkWeightdBuildHeader((uint8_t *)&wire,SPARK_WEIGHTD_IPC_KIND_KV_POOL_EXPORT,++client->next_request_id);
	wire.pool_generation = pool_generation;
	wire.first_chunk = first_chunk;
	wire.chunk_count = chunk_count;
	status = SparkWeightdClientExportExchange(client,&wire,sizeof(wire),&response,sizeof(response),received_fds,&received,timeout_nanoseconds);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkWeightdIpcValidateHeader(&response.header,sizeof(response),SPARK_WEIGHTD_IPC_KIND_KV_POOL_EXPORT_RESULT);
	if ( status == SPARK_STATUS_OK && (response.header.request_id != wire.header.request_id ||
		received != (response.status == SPARK_STATUS_OK ? chunk_count : 0u) ||
		(response.status == SPARK_STATUS_OK && (response.first_chunk != first_chunk || response.chunk_count != chunk_count))) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdStatusFromWire(response.status);
	if ( status != SPARK_STATUS_OK )
	{
		while ( received != 0u )
			(void)close(received_fds[--received]);
		SPARK_RETURN(status);
	}
	for (index=0u; index<chunk_count; index++)
		fds[index] = received_fds[index];
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientKvPoolResize(SparkWeightdClient *client,uint64_t pool_generation,uint32_t target_chunks,SparkWeightdKvPoolState *state,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcKvPoolResize wire;
	SparkWeightdIpcKvPoolResizeResult response;
	SparkStatus status;
	if ( client == 0 || state == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( client->next_request_id == UINT64_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&wire,0,sizeof(wire));
	memset(&response,0,sizeof(response));
	SparkWeightdBuildHeader((uint8_t *)&wire,SPARK_WEIGHTD_IPC_KIND_KV_POOL_RESIZE,++client->next_request_id);
	wire.pool_generation = pool_generation;
	wire.target_chunks = target_chunks;
	status = SparkWeightdClientExchange(client,&wire,sizeof(wire),&response,sizeof(response),timeout_nanoseconds);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkWeightdIpcValidateHeader(&response.header,sizeof(response),SPARK_WEIGHTD_IPC_KIND_KV_POOL_RESIZE_RESULT);
	if ( status == SPARK_STATUS_OK && response.header.request_id != wire.header.request_id )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdStatusFromWire(response.status);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	state->chunk_count = response.chunk_count;
	state->wanted_chunks = response.wanted_chunks;
	state->kv_committed_bytes = response.kv_committed_bytes;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientKvPoolStatus(SparkWeightdClient *client,uint64_t pool_generation,SparkWeightdKvPoolState *state,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcKvPoolStatus wire;
	SparkWeightdIpcKvPoolStatusResult response;
	SparkStatus status;
	if ( client == 0 || state == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( client->next_request_id == UINT64_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&wire,0,sizeof(wire));
	memset(&response,0,sizeof(response));
	SparkWeightdBuildHeader((uint8_t *)&wire,SPARK_WEIGHTD_IPC_KIND_KV_POOL_STATUS,++client->next_request_id);
	wire.pool_generation = pool_generation;
	status = SparkWeightdClientExchange(client,&wire,sizeof(wire),&response,sizeof(response),timeout_nanoseconds);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkWeightdIpcValidateHeader(&response.header,sizeof(response),SPARK_WEIGHTD_IPC_KIND_KV_POOL_STATUS_RESULT);
	if ( status == SPARK_STATUS_OK && response.header.request_id != wire.header.request_id )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdStatusFromWire(response.status);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	state->chunk_count = response.chunk_count;
	state->chunk_capacity = response.chunk_capacity;
	state->wanted_chunks = response.wanted_chunks;
	state->reclaim_wanted_bytes = response.reclaim_wanted_bytes;
	state->kv_reserve_bytes = response.kv_reserve_bytes;
	state->kv_committed_bytes = response.kv_committed_bytes;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientExportBatch(SparkWeightdClient *client,
    uint64_t arena_generation,
    uint32_t batch_offset,
    SparkWeightdExportBatch *batch,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcExport wire;
    SparkWeightdIpcExportResult wire_result;
    uint32_t fds_received = 0u;
    SparkStatus status;

    if (client == 0 || batch == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (client->next_request_id == UINT64_MAX)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    memset(batch, 0, sizeof(*batch));
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_EXPORT;
    wire.header.body_bytes =
        SPARK_WEIGHTD_IPC_EXPORT_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.arena_generation = arena_generation;
    wire.batch_offset = batch_offset;
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExportExchange(client,&wire,sizeof(wire),&wire_result,sizeof(wire_result),batch->fds,&fds_received,timeout_nanoseconds);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    status = SparkWeightdIpcValidateHeader(&wire_result.header,
        SPARK_WEIGHTD_IPC_EXPORT_RESULT_BYTES,
        SPARK_WEIGHTD_IPC_KIND_EXPORT_RESULT);
    if (status != SPARK_STATUS_OK ||
        wire_result.header.request_id != wire.header.request_id ||
        wire_result.batch_offset != batch_offset ||
        wire_result.batch_count > SPARK_WEIGHTD_EXPORT_BATCH_MAX ||
        wire_result.batch_count != fds_received)
    {
        while (fds_received != 0u)
        {
            (void)close(batch->fds[--fds_received]);
        }
        (void)close(client->fd);
        client->fd = -1;
        return status != SPARK_STATUS_OK ? status : SPARK_STATUS_SCHEMA_ERROR;
    }
    batch->status = SparkWeightdStatusFromWire(wire_result.status);
    batch->arena_generation = wire_result.arena_generation;
    batch->chunk_bytes = wire_result.chunk_bytes;
    batch->chunk_count = wire_result.chunk_count;
    batch->batch_offset = wire_result.batch_offset;
    batch->batch_count = wire_result.batch_count;
    return SPARK_STATUS_OK;
}


static SparkStatus SparkWeightdValidateLeaseExport(const SparkWeightdIpcExportLease *request,const SparkWeightdIpcExportLeaseResult *response,uint32_t fds_received)
{
	const SparkWeightdIpcExportResult *base = &response->base;
	uint32_t i,count;
	SparkStatus status;
	status = SparkWeightdIpcValidateHeader(&base->header,sizeof(*response),SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE_RESULT);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	if ( base->header.request_id != request->header.request_id || base->arena_generation != request->arena_generation || response->lease_identifier != request->lease_identifier || base->batch_offset != request->batch_offset || base->batch_count != fds_received || base->batch_count > SPARK_WEIGHTD_EXPORT_BATCH_MAX || base->reserved0 != 0u || response->reserved1 != 0u || base->status > SPARK_STATUS_UNSUPPORTED )
		return(SPARK_STATUS_SCHEMA_ERROR);
	if ( base->status != SPARK_STATUS_OK )
		return(base->batch_count == 0u ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR);
	if ( base->chunk_bytes == 0u || base->chunk_count == 0u || base->chunk_count > SPARK_WEIGHTD_MAP_CHUNK_COUNT_MAX || base->chunk_bytes > (UINT64_MAX / base->chunk_count) || response->lease_chunk_count > base->chunk_count || (response->lease_chunk_count != 0u && base->batch_offset >= response->lease_chunk_count) )
		return(SPARK_STATUS_SCHEMA_ERROR);
	count = (response->lease_chunk_count - base->batch_offset);
	if ( count > SPARK_WEIGHTD_EXPORT_BATCH_MAX )
		count = SPARK_WEIGHTD_EXPORT_BATCH_MAX;
	if ( base->batch_count != count )
		return(SPARK_STATUS_SCHEMA_ERROR);
	for (i=0u; i<count; i++)
		if ( response->chunk_indices[i] >= base->chunk_count || (i != 0u && response->chunk_indices[i] <= response->chunk_indices[i - 1u]) )
			return(SPARK_STATUS_SCHEMA_ERROR);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientExportLeaseBatch(SparkWeightdClient *client,uint64_t arena_generation,uint64_t lease_identifier,uint32_t batch_offset,SparkWeightdExportBatch *batch,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcExportLease request;
	SparkWeightdIpcExportLeaseResult response;
	uint32_t received = 0u;
	SparkStatus status;
	if ( client == 0 || batch == 0 || lease_identifier == 0u )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	memset(batch,0,sizeof(*batch));
	if ( client->next_request_id == UINT64_MAX )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&request,0,sizeof(request));
	memset(&response,0,sizeof(response));
	SparkWeightdBuildHeader((uint8_t *)&request,SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE,++client->next_request_id);
	request.arena_generation = arena_generation;
	request.lease_identifier = lease_identifier;
	request.batch_offset = batch_offset;
	status = SparkWeightdClientExportExchange(client,&request,sizeof(request),&response,sizeof(response),batch->fds,&received,timeout_nanoseconds);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkWeightdValidateLeaseExport(&request,&response,received);
	if ( status != SPARK_STATUS_OK )
	{
		while ( received != 0u )
			(void)close(batch->fds[--received]);
		(void)close(client->fd);
		client->fd = -1;
		SPARK_RETURN(status);
	}
	batch->status = SparkWeightdStatusFromWire(response.base.status);
	batch->arena_generation = response.base.arena_generation;
	batch->lease_identifier = response.lease_identifier;
	batch->chunk_bytes = response.base.chunk_bytes;
	batch->chunk_count = response.base.chunk_count;
	batch->lease_chunk_count = response.lease_chunk_count;
	batch->batch_offset = response.base.batch_offset;
	batch->batch_count = response.base.batch_count;
	memcpy(batch->chunk_indices,response.chunk_indices,sizeof(batch->chunk_indices));
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientSlotExportBatch(SparkWeightdClient *client,uint64_t arena_generation,uint32_t slot_offset,SparkWeightdSlotBatch *batch,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcSlotExport request;
	SparkWeightdIpcSlotExportResult response;
	uint32_t received = 0u,expected;
	SparkStatus status;
	if ( client == 0 || batch == 0 )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	memset(batch,0,sizeof(*batch));
	if ( client->next_request_id == UINT64_MAX )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&request,0,sizeof(request));
	memset(&response,0,sizeof(response));
	SparkWeightdBuildHeader((uint8_t *)&request,SPARK_WEIGHTD_IPC_KIND_SLOT_EXPORT,++client->next_request_id);
	request.arena_generation = arena_generation;
	request.slot_offset = slot_offset;
	status = SparkWeightdClientExportExchange(client,&request,sizeof(request),&response,sizeof(response),batch->fds,&received,timeout_nanoseconds);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkWeightdIpcValidateHeader(&response.header,sizeof(response),SPARK_WEIGHTD_IPC_KIND_SLOT_EXPORT_RESULT);
	expected = response.slot_count > slot_offset ? response.slot_count - slot_offset : 0u;
	if ( expected > SPARK_WEIGHTD_EXPORT_BATCH_MAX )
		expected = SPARK_WEIGHTD_EXPORT_BATCH_MAX;
	if ( status == SPARK_STATUS_OK &&
	     (response.header.request_id != request.header.request_id || response.arena_generation != arena_generation ||
	      response.slot_offset != slot_offset || response.batch_count != received || response.status > (uint32_t)SPARK_STATUS_MAXIMUM ||
	      response.slot_count > SPARK_WEIGHTD_MAP_CHUNK_COUNT_MAX ||
	      (response.status == (uint32_t)SPARK_STATUS_OK ? response.batch_count != expected : response.batch_count != 0u)) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status != SPARK_STATUS_OK )
	{
		while ( received != 0u )
			(void)close(batch->fds[--received]);
		(void)close(client->fd);
		client->fd = -1;
		SPARK_RETURN(status);
	}
	batch->status = (SparkStatus)response.status;
	batch->chunk_bytes = response.chunk_bytes;
	batch->slot_count = response.slot_count;
	batch->slot_offset = response.slot_offset;
	batch->batch_count = response.batch_count;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientLeaseSlotsBatch(SparkWeightdClient *client,uint64_t arena_generation,uint64_t lease_identifier,uint32_t batch_offset,SparkWeightdLeaseSlotBatch *batch,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcLeaseSlots request;
	SparkWeightdIpcLeaseSlotsResult response;
	SparkStatus status;
	uint32_t i,expected;
	if ( client == 0 || batch == 0 || lease_identifier == 0u )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	memset(batch,0,sizeof(*batch));
	if ( client->next_request_id == UINT64_MAX )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&request,0,sizeof(request));
	memset(&response,0,sizeof(response));
	SparkWeightdBuildHeader((uint8_t *)&request,SPARK_WEIGHTD_IPC_KIND_LEASE_SLOTS,++client->next_request_id);
	request.arena_generation = arena_generation;
	request.lease_identifier = lease_identifier;
	request.batch_offset = batch_offset;
	status = SparkWeightdClientExchange(client,&request,sizeof(request),&response,sizeof(response),timeout_nanoseconds);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkWeightdIpcValidateHeader(&response.header,sizeof(response),SPARK_WEIGHTD_IPC_KIND_LEASE_SLOTS_RESULT);
	expected = response.lease_chunk_count > batch_offset ? response.lease_chunk_count - batch_offset : 0u;
	if ( expected > SPARK_WEIGHTD_LEASE_SLOTS_BATCH_MAX )
		expected = SPARK_WEIGHTD_LEASE_SLOTS_BATCH_MAX;
	if ( status == SPARK_STATUS_OK &&
	     (response.header.request_id != request.header.request_id || response.arena_generation != arena_generation ||
	      response.lease_identifier != lease_identifier || response.batch_offset != batch_offset ||
	      response.status > (uint32_t)SPARK_STATUS_MAXIMUM || response.lease_chunk_count > SPARK_WEIGHTD_MAP_CHUNK_COUNT_MAX ||
	      (response.status == (uint32_t)SPARK_STATUS_OK ? response.batch_count != expected || expected == 0u : response.batch_count != 0u)) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	for (i=1u; status == SPARK_STATUS_OK && i<response.batch_count; i++)
		if ( response.chunk_indices[i] <= response.chunk_indices[i - 1u] )
			status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status != SPARK_STATUS_OK )
	{
		(void)close(client->fd);
		client->fd = -1;
		SPARK_RETURN(status);
	}
	batch->status = (SparkStatus)response.status;
	batch->lease_chunk_count = response.lease_chunk_count;
	batch->batch_offset = response.batch_offset;
	batch->batch_count = response.batch_count;
	memcpy(batch->chunk_indices,response.chunk_indices,sizeof(batch->chunk_indices));
	memcpy(batch->slot_indices,response.slot_indices,sizeof(batch->slot_indices));
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientEpochExport(SparkWeightdClient *client,
    uint64_t arena_generation,
    int *fd_out,
    uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcEpochExport request;
	SparkWeightdIpcEpochExportResult response;
	int fds[1];
	uint32_t received = 0u;
	SparkStatus status;
	if (client == 0 || fd_out == 0)
		return(SPARK_STATUS_INVALID_ARGUMENT);
	*fd_out = -1;
	if (client->next_request_id == UINT64_MAX)
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&request,0,sizeof(request));
	memset(&response,0,sizeof(response));
	fds[0] = -1;
	SparkWeightdBuildHeader((uint8_t *)&request,
	    SPARK_WEIGHTD_IPC_KIND_EPOCH_EXPORT,++client->next_request_id);
	request.arena_generation = arena_generation;
	status = SparkWeightdClientExportExchange(client,&request,
	    sizeof(request),&response,sizeof(response),fds,&received,
	    timeout_nanoseconds);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (response.status != (uint32_t)SPARK_STATUS_OK || received != 1u)
	{
		while (received != 0u)
			(void)close(fds[--received]);
		return(SPARK_STATUS_IO_ERROR);
	}
	*fd_out = fds[0];
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdClientDetach(SparkWeightdClient *client,
    uint64_t arena_generation,
    SparkWeightdDetachResult *result,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcDetach wire;
    SparkWeightdIpcDetachResult wire_result;
    SparkStatus status;

    if (client == 0 || result == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(result, 0, sizeof(*result));
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_DETACH;
    wire.header.body_bytes =
        SPARK_WEIGHTD_IPC_DETACH_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    wire.arena_generation = arena_generation;
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        SPARK_WEIGHTD_IPC_DETACH_BYTES, &wire_result,
        SPARK_WEIGHTD_IPC_DETACH_RESULT_BYTES, timeout_nanoseconds);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    result->status = SparkWeightdStatusFromWire(wire_result.status);
    result->resident_bytes = wire_result.resident_bytes;
    result->refcount = wire_result.refcount;
    result->arena_count = wire_result.arena_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientReclaim(SparkWeightdClient *client,
    SparkWeightdReclaimResult *result,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcReclaim wire;
    SparkWeightdIpcReclaimResult wire_result;
    SparkStatus status;

    if (client == 0 || result == 0)
    {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(result, 0, sizeof(*result));
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_RECLAIM;
    wire.header.body_bytes =
        SPARK_WEIGHTD_IPC_RECLAIM_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        SPARK_WEIGHTD_IPC_RECLAIM_BYTES, &wire_result,
        SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES, timeout_nanoseconds);
    if (status != SPARK_STATUS_OK)
    {
        SPARK_RETURN(status);
    }
    result->status = SparkWeightdStatusFromWire(wire_result.status);
    result->reclaimed_bytes = wire_result.reclaimed_bytes;
    result->resident_bytes = wire_result.resident_bytes;
    result->reclaimed_arena_count = wire_result.reclaimed_arena_count;
    result->arena_count = wire_result.arena_count;
    result->busy_arena_count = wire_result.busy_arena_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientReclaimPack(SparkWeightdClient *client,
    const char *pack_sha256,
    SparkWeightdReclaimResult *result,
    uint64_t timeout_nanoseconds)
{
    SparkWeightdIpcReclaimPack wire;
    SparkWeightdIpcReclaimResult wire_result;
    SparkStatus status;

    if (client == 0 || result == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(result, 0, sizeof(*result));
    if (pack_sha256 == 0 || !SparkSha256HexIsValid(pack_sha256))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(&wire, 0, sizeof(wire));
    wire.header.magic = SPARK_WEIGHTD_IPC_MAGIC;
    wire.header.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    wire.header.kind = SPARK_WEIGHTD_IPC_KIND_RECLAIM_PACK;
    wire.header.body_bytes =
        SPARK_WEIGHTD_IPC_RECLAIM_PACK_BYTES - SPARK_WEIGHTD_IPC_HEADER_BYTES;
    wire.header.request_id = ++client->next_request_id;
    memcpy(wire.pack_sha256, pack_sha256, SPARK_WEIGHTD_SHA256_HEX_BYTES);
    memset(&wire_result, 0, sizeof(wire_result));
    status = SparkWeightdClientExchange(client, &wire,
        SPARK_WEIGHTD_IPC_RECLAIM_PACK_BYTES, &wire_result,
        SPARK_WEIGHTD_IPC_RECLAIM_RESULT_BYTES, timeout_nanoseconds);
    if (status != SPARK_STATUS_OK)
        SPARK_RETURN(status);
    result->status = SparkWeightdStatusFromWire(wire_result.status);
    result->reclaimed_bytes = wire_result.reclaimed_bytes;
    result->resident_bytes = wire_result.resident_bytes;
    result->reclaimed_arena_count = wire_result.reclaimed_arena_count;
    result->arena_count = wire_result.arena_count;
    result->busy_arena_count = wire_result.busy_arena_count;
    return SPARK_STATUS_OK;
}

void SparkWeightdClientClose(SparkWeightdClient *client)
{
    if (client == 0)
    {
        return;
    }
    if (client->fd >= 0)
    {
        (void)close(client->fd);
    }
    free(client);
}

static SparkStatus SparkWeightdWorkingSetExchange(SparkWeightdClient *client,void *wire,uint32_t bytes,SparkWeightdWorkingSetResult *result,uint64_t generation,uint64_t timeout)
{
	SparkWeightdIpcAcquireResult response;
	SparkWeightdIpcHeader *header = wire;
	SparkStatus status;
	memset(result,0,sizeof(*result));
	memset(&response,0,sizeof(response));
	status = SparkWeightdClientExchange(client,wire,bytes,&response,sizeof(response),timeout);
	result->status = status;
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	if ( response.arena_generation != generation || (response.status == SPARK_STATUS_OK && header->kind == SPARK_WEIGHTD_IPC_KIND_ACQUIRE && response.lease_identifier == 0u) )
	{
		result->status = SPARK_STATUS_SCHEMA_ERROR;
		return(result->status);
	}
	result->status = SparkWeightdStatusFromWire(response.status);
	result->arena_generation = response.arena_generation;
	result->lease_identifier = response.lease_identifier;
	result->resident_bytes = response.resident_bytes;
	return(result->status);
}

SparkStatus SparkWeightdClientAcquire(SparkWeightdClient *client,uint64_t arena_generation,const SparkWeightdExpertKey *keys,uint32_t count,SparkWeightdWorkingSetResult *result,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcAcquire wire;
	if ( client == 0 || result == 0 || keys == 0 || count == 0u || count > SPARK_WEIGHTD_LEASE_GROUPS_MAX )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	if ( client->next_request_id == UINT64_MAX )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&wire,0,sizeof(wire));
	SparkWeightdBuildHeader((uint8_t *)&wire,SPARK_WEIGHTD_IPC_KIND_ACQUIRE,++client->next_request_id);
	wire.arena_generation = arena_generation;
	wire.count = count;
	memcpy(wire.keys,keys,(count * sizeof(*keys)));
	return(SparkWeightdWorkingSetExchange(client,&wire,sizeof(wire),result,arena_generation,timeout_nanoseconds));
}

SparkStatus SparkWeightdClientRelease(SparkWeightdClient *client,uint64_t arena_generation,uint64_t lease_identifier,SparkWeightdWorkingSetResult *result,uint64_t timeout_nanoseconds)
{
	SparkWeightdIpcRelease wire;
	if ( client == 0 || result == 0 || lease_identifier == 0u )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	if ( client->next_request_id == UINT64_MAX )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&wire,0,sizeof(wire));
	SparkWeightdBuildHeader((uint8_t *)&wire,SPARK_WEIGHTD_IPC_KIND_RELEASE,++client->next_request_id);
	wire.arena_generation = arena_generation;
	wire.lease_identifier = lease_identifier;
	return(SparkWeightdWorkingSetExchange(client,&wire,sizeof(wire),result,arena_generation,timeout_nanoseconds));
}
