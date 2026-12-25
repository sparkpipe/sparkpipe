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
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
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
#include "sparkpipe/spark_weightd_device.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_ck128.h"

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef POLLRDHUP
#define POLLRDHUP 0
#endif

extern uint32_t SparkWeightdMeshReady(void);
extern uint64_t SparkWeightdMeshBufferAddress(void);
extern uint32_t SparkWeightdMeshBufferLkey(void);
extern int32_t SparkWeightdMeshBufferFd(void);
extern int32_t SparkWeightdMeshStagingFd(void);
extern void SparkWeightdMeshPoll(void);
extern SparkStatus SparkWeightdMeshPostWrite(uint32_t peer, uint64_t local_addr,
    uint32_t lkey, uint32_t length, uint64_t remote_offset);
extern uint32_t SparkWeightdMeshBroadcast(uint32_t peer_mask, uint64_t source_offset,
    uint32_t length, uint64_t remote_offset, uint64_t seq_value, uint64_t seq_remote_offset);

__attribute__((weak)) uint32_t SparkWeightdMeshReady(void) { return 0u; }
__attribute__((weak)) uint64_t SparkWeightdMeshBufferAddress(void) { return 0ull; }
__attribute__((weak)) uint32_t SparkWeightdMeshBufferLkey(void) { return 0u; }
__attribute__((weak)) int32_t SparkWeightdMeshBufferFd(void) { return -1; }
__attribute__((weak)) int32_t SparkWeightdMeshStagingFd(void) { return -1; }
__attribute__((weak)) void SparkWeightdMeshPoll(void) { }
__attribute__((weak)) SparkStatus SparkWeightdMeshStatusFill(SparkWeightdIpcMeshStatusResult *r) {
    (void)r;
    return SPARK_STATUS_UNSUPPORTED;
}
__attribute__((weak)) SparkStatus SparkWeightdMeshLaneConfigure(uint32_t lane,
    const SparkWeightdMeshTopology *topology) {
    (void)lane;
    (void)topology;
    return SPARK_STATUS_UNSUPPORTED;
}
__attribute__((weak)) SparkStatus SparkWeightdMeshSetActivity(uint32_t lane, uint32_t active) {
    (void)lane;
    (void)active;
    return SPARK_STATUS_UNSUPPORTED;
}
__attribute__((weak)) SparkStatus SparkWeightdMeshPostWrite(uint32_t peer, uint64_t local_addr,
    uint32_t lkey, uint32_t length, uint64_t remote_offset) {
    (void)peer;
    (void)local_addr;
    (void)lkey;
    (void)length;
    (void)remote_offset;
    return SPARK_STATUS_UNSUPPORTED;
}
__attribute__((weak)) uint32_t SparkWeightdMeshBroadcast(uint32_t peer_mask,
    uint64_t source_offset, uint32_t length, uint64_t remote_offset,
    uint64_t seq_value, uint64_t seq_remote_offset) {
    (void)peer_mask;
    (void)source_offset;
    (void)length;
    (void)remote_offset;
    (void)seq_value;
    (void)seq_remote_offset;
    return 0u;
}

#define SPARK_WD_HAS_HOLD 1
#define SPARK_WD_HAS_MULTI_DIRECT 1
#define SPARK_WD_HAS_SPINE_LIB 1

static uint64_t wd_now_ns(void) { return SparkMonotonicNs(); }
static uint32_t wd_epoch_writable(void) { return 1u; }
static uint32_t wd_strict_epoch_write(void) { return 1u; }
static uint32_t wd_max_load_workers(void) { return 4u; }
static uint32_t wd_skip_lazy_preverify(uint64_t pool_bytes, uint64_t arena_bytes) {
    return pool_bytes > arena_bytes ? 1u : 0u;
}
static uint32_t wd_always_preload_spine(void) { return 0u; }
static void wd_mesh_device_probe(const char *tag, void *ptr, uint64_t bytes) {
    (void)tag;
    (void)ptr;
    (void)bytes;
}

static SparkStatus wd_dev_open(void) { return SparkWeightdDeviceOpen(); }
static SparkStatus wd_dev_probe_ready(void) {
    return SparkGpuFree(0) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}
static SparkStatus wd_dev_sync(void) {
    return SparkGpuDeviceSynchronize() == SPARK_GPU_SUCCESS
        ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}
static int32_t wd_dev_last_err_code(void) { return (int32_t)SparkGpuGetLastError(); }
static const char *wd_dev_last_err_str(void) {
    return SparkGpuGetErrorString(SparkGpuGetLastError());
}
static SparkStatus wd_dev_write(void *dst, const void *src, uint64_t bytes) {
    return SparkWeightdDeviceWrite(dst, src, bytes);
}
static SparkStatus wd_dev_granularity(uint32_t minimum_flag, uint64_t *out_gran) {
    return SparkDeviceMemoryGranularity(
        minimum_flag != 0u ? SPARK_DEVICE_GRANULARITY_MINIMUM : SPARK_DEVICE_GRANULARITY_RECOMMENDED,
        out_gran);
}
static SparkStatus wd_dev_va_reserve(uint64_t bytes, const char *label, uintptr_t *out_base) {
    SparkDeviceAddress base = 0u;
    SparkStatus st = SparkDeviceAddressReserve(&base, bytes, label);
    *out_base = (uintptr_t)base;
    return st;
}
static void wd_dev_va_free(uintptr_t base, uint64_t bytes) {
    (void)SparkDeviceAddressRelease((SparkDeviceAddress)base, bytes);
}
static SparkStatus wd_dev_alloc(uint64_t bytes, const char *label, void **out_handle) {
    SparkDeviceMemoryHandle h = 0u;
    SparkStatus st = SparkDeviceMemoryCreate(&h, bytes, label);
    *out_handle = (void *)(uintptr_t)h;
    return st;
}
static SparkStatus wd_dev_release(void *handle) {
    return SparkDeviceMemoryRelease(SparkWeightdMemoryOf(handle));
}
static SparkStatus wd_dev_map(uintptr_t addr, uint64_t bytes, void *handle, uint32_t writable) {
    uint32_t flags = writable != 0u ? SPARK_WEIGHTD_DEVICE_READ_WRITE : SPARK_WEIGHTD_DEVICE_READ;
    return SparkDeviceMemoryMap((SparkDeviceAddress)addr, bytes,
        SparkWeightdMemoryOf(handle), 0u, flags);
}
static SparkStatus wd_dev_unmap(uintptr_t addr, uint64_t bytes) {
    return SparkDeviceMemoryUnmap((SparkDeviceAddress)addr, bytes);
}
static SparkStatus wd_dev_export_fd(void *handle, int32_t *out_fd) {
    return SparkDeviceMemoryExport(SparkWeightdMemoryOf(handle), out_fd);
}

static SparkStatus wd_fd_write_all(int32_t fd, const void *buf, size_t bytes) {
    return SparkIoWriteAll(fd, buf, bytes);
}
static SparkStatus wd_sock_send_before(int32_t fd, const void *buf, uint32_t bytes,
    uint64_t deadline) {
    return SparkIoSendAllBefore(fd, buf, bytes, deadline);
}
static SparkStatus wd_sock_recv_before(int32_t fd, void *buf, uint32_t bytes, uint64_t deadline) {
    return SparkIoRecvAllBefore(fd, buf, bytes, deadline);
}

#include "spark_weightd_types.h"

static void wd_lane_lock(SparkWeightdServer *server) {
    (void)pthread_mutex_lock(&server->lane_lock);
}
static void wd_lane_unlock(SparkWeightdServer *server) {
    (void)pthread_mutex_unlock(&server->lane_lock);
}
static SparkStatus wd_node_mem_admit(const SparkWeightdServer *server, uint64_t bytes,
    const char *what, const char *model) {
    return SparkWeightdNodeMemoryAdmit(server->meminfo_path, bytes, what, model);
}

#include "spark_weightd_vmm_arena.h"
#include "spark_weightd_attach_helpers.h"
#include "spark_weightd_working_set.h"
#include "spark_weightd_kv_srv.h"
#include "spark_weightd_ipc_export.h"
#include "spark_weightd_ipc_dispatch.h"
#include "spark_weightd_srv_loop.h"
#include "spark_weightd_client_core.h"
#include "spark_weightd_client_ops.h"
#include "spark_weightd_client_rpc.h"

uint32_t SparkWeightdClientAlive(const SparkWeightdClient *client) {
    struct pollfd pfd;
    char probe;
    if (client == 0 || client->fd < 0) {
        return 0u;
    }
    memset(&pfd, 0, sizeof(pfd));
    pfd.fd = client->fd;
    pfd.events = POLLIN | POLLHUP | POLLERR | POLLRDHUP;
    if (poll(&pfd, 1, 0) < 0 || (pfd.revents & (POLLHUP | POLLERR | POLLRDHUP)) != 0) {
        return 0u;
    }
    if ((pfd.revents & POLLIN) != 0 &&
        recv(client->fd, &probe, 1u, MSG_PEEK | MSG_DONTWAIT) == 0) {
        return 0u;
    }
    return 1u;
}

SparkStatus SparkWeightdManifestIdentity(const SparkWeightdManifest *manifest, uint8_t digest[32]) {
    return wd_manifest_identity(manifest, digest);
}
SparkStatus SparkWeightdIdentityPrepare(SparkWeightdIdentity *identity) {
    return wd_identity_prepare(identity);
}
bool SparkWeightdIdentityEqual(const SparkWeightdIdentity *left, const SparkWeightdIdentity *right) {
    return left != 0 && right != 0 && memcmp(left, right, sizeof(*left)) == 0;
}
uint32_t SparkWeightdIpcAbiServed(uint32_t abi_version) {
    return abi_version == SPARK_WEIGHTD_IPC_ABI_VERSION ? 1u : 0u;
}

SparkStatus SparkWeightdIpcValidateHeaderVersion(const SparkWeightdIpcHeader *header,
    uint32_t message_bytes, uint32_t expected_kind, uint32_t abi_version) {
    if (header == 0 || message_bytes < SPARK_WEIGHTD_IPC_HEADER_BYTES) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (header->magic != SPARK_WEIGHTD_IPC_MAGIC) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    if (header->abi_version != abi_version || SparkWeightdIpcAbiServed(abi_version) == 0u) {
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if (header->kind != expected_kind) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (header->body_bytes != wd_kind_body_bytes(expected_kind) ||
        message_bytes != SPARK_WEIGHTD_IPC_HEADER_BYTES + header->body_bytes) {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdIpcValidateHeader(const SparkWeightdIpcHeader *header,
    uint32_t message_bytes, uint32_t expected_kind) {
    return SparkWeightdIpcValidateHeaderVersion(header, message_bytes,
        expected_kind, SPARK_WEIGHTD_IPC_ABI_VERSION);
}

uint64_t SparkWeightdServerKvMarginBytes(const SparkWeightdServer *server) {
    return server != 0 ? server->kv_margin_bytes : UINT64_MAX;
}
uint32_t SparkWeightdServerExpireKv(SparkWeightdServer *server, uint64_t now_ns) {
    return wd_srv_expire_kv(server, now_ns);
}
SparkStatus SparkWeightdServerStep(SparkWeightdServer *server) { return wd_srv_step(server); }

SparkStatus SparkWeightdServerRun(SparkWeightdServer *server, const volatile sig_atomic_t *stop) {
    if (server == 0 || stop == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    while (__atomic_load_n(stop, __ATOMIC_SEQ_CST) == 0) {
        SparkStatus status = wd_srv_step(server);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdServerCreateUnbound(const SparkWeightdServerConfig *config,
    SparkWeightdServer **server) { return wd_srv_create_init(config, server); }
SparkStatus SparkWeightdServerListen(SparkWeightdServer *server) { return wd_srv_listen(server); }

SparkStatus SparkWeightdServerCreate(const SparkWeightdServerConfig *config,
    SparkWeightdServer **server) {
    SparkWeightdServer *instance = 0;
    SparkStatus status = wd_srv_create_init(config, &instance);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    status = wd_srv_listen(instance);
    if (status != SPARK_STATUS_OK) {
        wd_srv_destroy_free(instance);
        SPARK_RETURN(status);
    }
    *server = instance;
    return SPARK_STATUS_OK;
}

void SparkWeightdServerDestroy(SparkWeightdServer *server) { wd_srv_destroy_free(server); }
uint32_t SparkWeightdServerArenaCount(const SparkWeightdServer *server) {
    return server != 0 ? atomic_load_explicit(&server->published_arena_count, memory_order_acquire) : 0u;
}
uint64_t SparkWeightdServerResidentBytes(const SparkWeightdServer *server) {
    return server != 0
        ? atomic_load_explicit(&server->published_resident_bytes, memory_order_acquire) : 0ull;
}
uint64_t SparkWeightdServerKvCommittedBytes(const SparkWeightdServer *server) {
    return server != 0
        ? atomic_load_explicit(&server->published_kv_committed_bytes, memory_order_acquire) : 0ull;
}
uint32_t SparkWeightdServerKvPoolCount(const SparkWeightdServer *server) {
    return server != 0
        ? atomic_load_explicit(&server->published_kv_pool_count, memory_order_acquire) : 0u;
}

static SparkStatus __attribute__((unused)) SparkWeightdLoadRanges(SparkWeightdServer *server,
    SparkWeightdArena *arena, int32_t fd, uint32_t is_direct,
    const SparkWeightdRange **ranges, uint32_t count) {
    WdLoadRangesReq req = { server, arena, fd, is_direct, ranges, count };
    return wd_load_ranges_run(&req);
}

static SparkStatus __attribute__((unused)) SparkWeightdClientExchange(SparkWeightdClient *client,
    const void *request, uint32_t request_bytes, void *response, uint32_t response_bytes,
    uint64_t timeout_nanoseconds) {
    WdCliFrame frame = { 0u, (void *)(uintptr_t)request, request_bytes,
        response, response_bytes, timeout_nanoseconds };
    return wd_cli_exchange_frame(client, &frame);
}

#define SparkWeightdClientReadFrameWithFds wd_client_read_fds
static SparkStatus __attribute__((unused)) wd_client_read_fds(
    SparkWeightdClient *client, uint8_t *buffer, uint32_t bytes, uint64_t deadline_ns,
    int32_t *fds_out, uint32_t fds_capacity, uint32_t *fds_received) {
    WdCliFdFrame ff = { { 0u, 0, 0u, buffer, bytes, 0u }, fds_out, fds_capacity, 0u, 0u };
    SparkStatus st = wd_cli_read_fd_frame(client, &ff, deadline_ns);
    *fds_received = ff.received;
    return st;
}

SparkStatus SparkWeightdClientConnect(const char *socket_path, SparkWeightdClient **client,
    SparkWeightdHelloResult *hello_out) {
    return wd_cli_open(socket_path, 0ull, client, hello_out, 0);
}
SparkStatus SparkWeightdClientConnectWithin(const char *socket_path, uint64_t timeout_nanoseconds,
    SparkWeightdClient **client, SparkWeightdHelloResult *hello_out) {
    if (timeout_nanoseconds == 0ull) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return wd_cli_open(socket_path, timeout_nanoseconds, client, hello_out, 0);
}
SparkStatus SparkWeightdClientMeshStatus(SparkWeightdClient *client,
    SparkWeightdIpcMeshStatusResult *result, uint64_t timeout_nanoseconds) {
    return wd_cli_mesh_status(client, result, timeout_nanoseconds);
}
SparkStatus SparkWeightdMeshStatusQuery(const char *socket_path, uint64_t timeout_nanoseconds,
    SparkWeightdIpcMeshStatusResult *result, uint32_t *outcome) {
    return wd_mesh_status_query(socket_path, timeout_nanoseconds, result, outcome);
}
SparkStatus SparkWeightdClientAttach(SparkWeightdClient *client,
    const SparkWeightdAttachRequest *request, SparkWeightdAttachResult *result,
    uint64_t timeout_nanoseconds) {
    return wd_cli_attach(client, request, result, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientAttachLazy(SparkWeightdClient *client,
    const SparkWeightdLazyAttachRequest *request, SparkWeightdLazyAttachResult *result,
    uint64_t timeout_nanoseconds) {
    return wd_cli_attach_lazy_kind(client, request, result,
        timeout_nanoseconds, SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY);
}
SparkStatus SparkWeightdClientAttachLazyShared(SparkWeightdClient *client,
    const SparkWeightdLazyAttachRequest *request, SparkWeightdLazyAttachResult *result,
    uint64_t timeout_nanoseconds) {
    return wd_cli_attach_lazy_kind(client, request, result,
        timeout_nanoseconds, SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED);
}
#ifdef SPARK_WD_HAS_HOLD
SparkStatus SparkWeightdClientHold(SparkWeightdClient *client, const SparkWeightdIdentity *identity,
    const char *pack_path, SparkWeightdHoldResult *result, uint64_t timeout_nanoseconds) {
    return wd_cli_hold(client, identity, pack_path, result, timeout_nanoseconds);
}
#endif
SparkStatus SparkWeightdClientMeshActivity(SparkWeightdClient *client, uint64_t generation,
    uint32_t active, uint64_t timeout_nanoseconds) {
    return wd_cli_mesh_activity(client, generation, active, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientMeshWrite(SparkWeightdClient *client, uint32_t peer_rank,
    uint64_t source_offset, uint64_t remote_offset, uint32_t length,
    uint64_t timeout_nanoseconds) {
    SparkWeightdIpcMeshWrite w;
    memset(&w, 0, sizeof(w));
    w.peer_rank = peer_rank;
    w.source_offset = source_offset;
    w.remote_offset = remote_offset;
    w.length = length;
    return wd_cli_mesh_write(client, &w, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientMeshBroadcast(SparkWeightdClient *client, uint32_t peer_mask,
    uint64_t source_offset, uint64_t remote_offset, uint32_t length,
    uint64_t seq_value, uint64_t seq_remote_offset, uint64_t timeout_nanoseconds) {
    SparkWeightdIpcMeshBroadcast w;
    memset(&w, 0, sizeof(w));
    w.peer_mask = peer_mask;
    w.source_offset = source_offset;
    w.remote_offset = remote_offset;
    w.length = length;
    w.seq_value = seq_value;
    w.seq_remote_offset = seq_remote_offset;
    return wd_cli_mesh_broadcast(client, &w, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientLaneAcquire(SparkWeightdClient *client, uint32_t requested_lane,
    const SparkWeightdMeshTopology *topology, uint32_t *lane_out, uint64_t timeout_nanoseconds) {
    return wd_cli_lane_acquire(client, requested_lane, topology, lane_out, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientLaneBind(SparkWeightdClient *owner, SparkWeightdClient *peer,
    uint32_t band, const SparkWeightdMeshTopology *topology, uint32_t *lane_out) {
    return wd_cli_lane_bind(owner, peer, band, topology, lane_out);
}
SparkStatus SparkWeightdClientLaneUnbind(SparkWeightdClient *owner, uint32_t band) {
    if (owner == 0 || band >= 2u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return (atomic_fetch_and_explicit(&owner->lane_bands, ~(1u << band),
                memory_order_acq_rel) & (1u << band)) != 0u
        ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}
SparkStatus SparkWeightdClientEvict(SparkWeightdClient *client, uint32_t target_lane,
    uint32_t *released_leases_out, uint64_t timeout_nanoseconds) {
    return wd_cli_evict(client, target_lane, released_leases_out, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientKvPoolDrop(SparkWeightdClient *client, const char *label,
    SparkWeightdKvPoolDropResult *result, uint64_t timeout_nanoseconds) {
    return wd_cli_kv_drop(client, label, result, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientResidency(SparkWeightdClient *client, uint64_t arena_generation,
    SparkWeightdResidency *residency, uint64_t timeout_nanoseconds) {
    return wd_cli_residency(client, arena_generation, residency, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientEnsure(SparkWeightdClient *client, uint64_t arena_generation,
    uint32_t layer, uint32_t expert, SparkWeightdEnsureResult *result,
    uint64_t timeout_nanoseconds) {
    SparkWeightdIpcEnsure w;
    memset(&w, 0, sizeof(w));
    w.arena_generation = arena_generation;
    w.layer = layer;
    w.expert = expert;
    return wd_cli_ensure(client, &w, result, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientMeshMap(SparkWeightdClient *client, void **mapping,
    uint64_t timeout_nanoseconds) {
    return wd_cli_mesh_map_kind(client, 0u, mapping, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientMeshStagingMap(SparkWeightdClient *client, void **mapping,
    uint64_t timeout_nanoseconds) {
    return wd_cli_mesh_map_kind(client, 1u, mapping, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientKvPoolAttach(SparkWeightdClient *client,
    const SparkWeightdKvPoolRequest *request, SparkWeightdKvPoolGrant *grant,
    uint64_t timeout_nanoseconds) {
    return wd_cli_kv_attach(client, request, grant, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientKvSharedAttach(SparkWeightdClient *client,
    const SparkWeightdKvSharedRequest *request, SparkWeightdKvSharedGrant *grant,
    uint64_t timeout_nanoseconds) {
    return wd_cli_kv_shared_attach(client, request, grant, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientKvPoolExport(SparkWeightdClient *client, uint64_t pool_generation,
    uint32_t first_chunk, uint32_t chunk_count, int32_t *fds, uint64_t timeout_nanoseconds) {
    SparkWeightdIpcKvPoolExport range;
    memset(&range, 0, sizeof(range));
    range.first_chunk = first_chunk;
    range.chunk_count = chunk_count;
    return wd_cli_kv_export(client, pool_generation, &range, fds, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientKvPoolResize(SparkWeightdClient *client, uint64_t pool_generation,
    uint32_t target_chunks, SparkWeightdKvPoolState *state, uint64_t timeout_nanoseconds) {
    return wd_cli_kv_resize(client, pool_generation, target_chunks, state, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientKvPoolStatus(SparkWeightdClient *client, uint64_t pool_generation,
    SparkWeightdKvPoolState *state, uint64_t timeout_nanoseconds) {
    return wd_cli_kv_status(client, pool_generation, state, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientExportBatch(SparkWeightdClient *client, uint64_t arena_generation,
    uint32_t batch_offset, SparkWeightdExportBatch *batch, uint64_t timeout_nanoseconds) {
    return wd_cli_export_batch(client, arena_generation, batch_offset, batch, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientExportLeaseBatch(SparkWeightdClient *client,
    uint64_t arena_generation, uint64_t lease_identifier, uint32_t batch_offset,
    SparkWeightdExportBatch *batch, uint64_t timeout_nanoseconds) {
    if (batch != 0) {
        batch->batch_offset = batch_offset;
    }
    return wd_cli_export_lease(client, arena_generation, lease_identifier, batch, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientSlotExportBatch(SparkWeightdClient *client, uint64_t arena_generation,
    uint32_t slot_offset, SparkWeightdSlotBatch *batch, uint64_t timeout_nanoseconds) {
    return wd_cli_slot_export(client, arena_generation, slot_offset, batch, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientLeaseSlotsBatch(SparkWeightdClient *client, uint64_t arena_generation,
    uint64_t lease_identifier, uint32_t batch_offset, SparkWeightdLeaseSlotBatch *batch,
    uint64_t timeout_nanoseconds) {
    if (batch != 0) {
        batch->batch_offset = batch_offset;
    }
    return wd_cli_lease_slots(client, arena_generation, lease_identifier, batch, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientEpochExport(SparkWeightdClient *client, uint64_t arena_generation,
    int32_t *fd_out, uint64_t timeout_nanoseconds) {
    return wd_cli_epoch_export(client, arena_generation, fd_out, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientDetach(SparkWeightdClient *client, uint64_t arena_generation,
    SparkWeightdDetachResult *result, uint64_t timeout_nanoseconds) {
    return wd_cli_detach(client, arena_generation, result, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientReclaim(SparkWeightdClient *client, SparkWeightdReclaimResult *result,
    uint64_t timeout_nanoseconds) {
    SparkWeightdIpcReclaim wire;
    if (client == 0 || result == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(result, 0, sizeof(*result));
    result->resident_bytes = timeout_nanoseconds;
    memset(&wire, 0, sizeof(wire));
    return wd_cli_reclaim_common(client, SPARK_WEIGHTD_IPC_KIND_RECLAIM,
        &wire, SPARK_WEIGHTD_IPC_RECLAIM_BYTES, result);
}
SparkStatus SparkWeightdClientReclaimPack(SparkWeightdClient *client, const char *pack_sha256,
    SparkWeightdReclaimResult *result, uint64_t timeout_nanoseconds) {
    SparkWeightdIpcReclaimPack wire;
    if (client == 0 || result == 0 || pack_sha256 == 0 || !SparkSha256HexIsValid(pack_sha256)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(result, 0, sizeof(*result));
    result->resident_bytes = timeout_nanoseconds;
    memset(&wire, 0, sizeof(wire));
    memcpy(wire.pack_sha256, pack_sha256, SPARK_WEIGHTD_SHA256_HEX_BYTES);
    return wd_cli_reclaim_common(client, SPARK_WEIGHTD_IPC_KIND_RECLAIM_PACK,
        &wire, SPARK_WEIGHTD_IPC_RECLAIM_PACK_BYTES, result);
}
void SparkWeightdClientClose(SparkWeightdClient *client) { wd_cli_close(client); }
SparkStatus SparkWeightdClientAcquire(SparkWeightdClient *client, uint64_t arena_generation,
    const SparkWeightdExpertKey *keys, uint32_t count, SparkWeightdWorkingSetResult *result,
    uint64_t timeout_nanoseconds) {
    if (result != 0) {
        result->resident_bytes = timeout_nanoseconds;
    }
    return wd_cli_acquire(client, arena_generation, keys, count, result);
}
SparkStatus SparkWeightdClientRelease(SparkWeightdClient *client, uint64_t arena_generation,
    uint64_t lease_identifier, SparkWeightdWorkingSetResult *result,
    uint64_t timeout_nanoseconds) {
    return wd_cli_release(client, arena_generation, lease_identifier, result, timeout_nanoseconds);
}
