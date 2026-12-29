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
    return (void)peer, (void)local_addr, (void)lkey, (void)length, (void)remote_offset, SPARK_STATUS_UNSUPPORTED;
}
#define WD_ABI(ret, sym, sig, ...) ret sym sig { __VA_ARGS__ }

WD_ABI(__attribute__((weak)) uint32_t, SparkWeightdMeshBroadcast,
    (uint32_t pm, uint64_t so, uint32_t ln, uint64_t ro, uint64_t sv, uint64_t sro),
    return (void)pm, (void)so, (void)ln, (void)ro, (void)sv, (void)sro, 0u;
    )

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

static SparkStatus wd_ipc_check_ver(const SparkWeightdIpcHeader *h,
    uint32_t mb, uint32_t ek, uint32_t av) {
    if (!h || mb < SPARK_WEIGHTD_IPC_HEADER_BYTES) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (h->magic != SPARK_WEIGHTD_IPC_MAGIC) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    if (h->abi_version != av || !SparkWeightdIpcAbiServed(av)) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if (h->kind != ek) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (h->body_bytes != wd_kind_body_bytes(ek) || mb != SPARK_WEIGHTD_IPC_HEADER_BYTES + h->body_bytes)
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    return SPARK_STATUS_OK;
}

WD_ABI(SparkStatus, SparkWeightdIpcValidateHeaderVersion,
    (const SparkWeightdIpcHeader *h, uint32_t mb, uint32_t ek, uint32_t av),
    return wd_ipc_check_ver(h, mb, ek, av);)

SparkStatus SparkWeightdIpcValidateHeader(const SparkWeightdIpcHeader *header,
    uint32_t message_bytes, uint32_t expected_kind) {
    return SparkWeightdIpcValidateHeaderVersion(header, message_bytes,
        expected_kind, SPARK_WEIGHTD_IPC_ABI_VERSION);
}

WD_ABI(uint64_t, SparkWeightdServerKvMarginBytes, (const SparkWeightdServer *s),
    return s != 0 ? s->kv_margin_bytes : UINT64_MAX;)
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
#define WD_PUB(s, f) ((s) ? atomic_load_explicit(&(s)->f, memory_order_acquire) : 0u)
uint32_t SparkWeightdServerArenaCount(const SparkWeightdServer *s) { return WD_PUB(s, published_arena_count); }
uint64_t SparkWeightdServerResidentBytes(const SparkWeightdServer *s) { return WD_PUB(s, published_resident_bytes); }
WD_ABI(uint64_t, SparkWeightdServerKvCommittedBytes, (const SparkWeightdServer *s),
    return WD_PUB(s, published_kv_committed_bytes);)
WD_ABI(uint32_t, SparkWeightdServerKvPoolCount, (const SparkWeightdServer *s),
    return WD_PUB(s, published_kv_pool_count);)

WD_ABI(static SparkStatus __attribute__((unused)), SparkWeightdLoadRanges,
    (SparkWeightdServer *sv, SparkWeightdArena *ar, int32_t fd, uint32_t d, const SparkWeightdRange **rg, uint32_t c),
    WdLoadRangesReq r = { sv, ar, fd, d, rg, c };
    return wd_load_ranges_run(&r);
    )

WD_ABI(static SparkStatus __attribute__((unused)), SparkWeightdClientExchange,
    (SparkWeightdClient *c, const void *rq, uint32_t rqb, void *rs, uint32_t rsb, uint64_t ns),
    WdCliFrame f = { 0u, (void *)(uintptr_t)rq, rqb, rs, rsb, ns };
    return wd_cli_exchange_frame(c, &f);
    )

#define SparkWeightdClientReadFrameWithFds wd_client_read_fds
WD_ABI(static SparkStatus __attribute__((unused)), wd_client_read_fds,
    (SparkWeightdClient *c, uint8_t *b, uint32_t nb, uint64_t dl, int32_t *fo, uint32_t fc, uint32_t *fr),
    WdCliFdFrame ff = { { 0u, 0, 0u, b, nb, 0u }, fo, fc, 0u, 0u };
    SparkStatus st = wd_cli_read_fd_frame(c, &ff, dl);
    *fr = ff.received;
    return st;
    )

SparkStatus SparkWeightdClientConnect(const char *socket_path, SparkWeightdClient **client,
    SparkWeightdHelloResult *hello_out) {
    return wd_cli_open(socket_path, 0ull, client, hello_out, 0);
}
SparkStatus SparkWeightdClientConnectWithin(const char *socket_path, uint64_t timeout_nanoseconds,
    SparkWeightdClient **client, SparkWeightdHelloResult *hello_out) {
    if (timeout_nanoseconds == 0ull) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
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
    const SparkWeightdAttachRequest *request, SparkWeightdAttachResult *result, uint64_t timeout_nanoseconds) {
    return wd_cli_attach(client, request, result, timeout_nanoseconds);
}
SparkStatus SparkWeightdClientAttachLazy(SparkWeightdClient *client,
    const SparkWeightdLazyAttachRequest *request, SparkWeightdLazyAttachResult *result, uint64_t timeout_nanoseconds) {
    return wd_cli_attach_lazy_kind(client, request, result, timeout_nanoseconds, SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY);
}
WD_ABI(SparkStatus, SparkWeightdClientAttachLazyShared,
    (SparkWeightdClient *c, const SparkWeightdLazyAttachRequest *rq, SparkWeightdLazyAttachResult *rs, uint64_t ns),
    return wd_cli_attach_lazy_kind(c, rq, rs, ns, SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_SHARED);)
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
WD_ABI(SparkStatus, SparkWeightdClientMeshWrite,
    (SparkWeightdClient *c, uint32_t pr, uint64_t so, uint64_t ro, uint32_t ln, uint64_t ns),
    SparkWeightdIpcMeshWrite w = { .peer_rank = pr, .source_offset = so, .remote_offset = ro, .length = ln };
    return wd_cli_mesh_write(c, &w, ns);)
WD_ABI(SparkStatus, SparkWeightdClientMeshBroadcast,
    (SparkWeightdClient *c, uint32_t pm, uint64_t so, uint64_t ro, uint32_t ln, uint64_t sv, uint64_t sro, uint64_t ns),
    SparkWeightdIpcMeshBroadcast w = { .peer_mask = pm, .source_offset = so, .remote_offset = ro,
        .length = ln, .seq_value = sv, .seq_remote_offset = sro };
    return wd_cli_mesh_broadcast(c, &w, ns);)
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
WD_ABI(SparkStatus, SparkWeightdClientKvPoolDrop,
    (SparkWeightdClient *c, const char *lb, SparkWeightdKvPoolDropResult *rs, uint64_t ns),
    return wd_cli_kv_drop(c, lb, rs, ns);)
SparkStatus SparkWeightdClientResidency(SparkWeightdClient *client, uint64_t arena_generation,
    SparkWeightdResidency *residency, uint64_t timeout_nanoseconds) {
    return wd_cli_residency(client, arena_generation, residency, timeout_nanoseconds);
}
WD_ABI(SparkStatus, SparkWeightdClientEnsure,
    (SparkWeightdClient *c, uint64_t ag, uint32_t ly, uint32_t ex, SparkWeightdEnsureResult *rs, uint64_t ns),
    SparkWeightdIpcEnsure w = { .arena_generation = ag, .layer = ly, .expert = ex };
    return wd_cli_ensure(c, &w, rs, ns);)
SparkStatus SparkWeightdClientMeshMap(SparkWeightdClient *client, void **mapping, uint64_t timeout_nanoseconds) {
    return wd_cli_mesh_map_kind(client, 0u, mapping, timeout_nanoseconds);
}
WD_ABI(SparkStatus, SparkWeightdClientMeshStagingMap, (SparkWeightdClient *c, void **m, uint64_t ns),
    return wd_cli_mesh_map_kind(c, 1u, m, ns);)
WD_ABI(SparkStatus, SparkWeightdClientKvPoolAttach,
    (SparkWeightdClient *c, const SparkWeightdKvPoolRequest *rq, SparkWeightdKvPoolGrant *g, uint64_t ns),
    return wd_cli_kv_attach(c, rq, g, ns);)
WD_ABI(SparkStatus, SparkWeightdClientKvSharedAttach,
    (SparkWeightdClient *c, const SparkWeightdKvSharedRequest *rq, SparkWeightdKvSharedGrant *g, uint64_t ns),
    return wd_cli_kv_shared_attach(c, rq, g, ns);)
WD_ABI(SparkStatus, SparkWeightdClientKvPoolExport,
    (SparkWeightdClient *c, uint64_t pg, uint32_t fc, uint32_t cc, int32_t *fds, uint64_t ns),
    SparkWeightdIpcKvPoolExport r = { .first_chunk = fc, .chunk_count = cc };
    return wd_cli_kv_export(c, pg, &r, fds, ns);)
WD_ABI(SparkStatus, SparkWeightdClientKvPoolResize,
    (SparkWeightdClient *c, uint64_t pg, uint32_t tc, SparkWeightdKvPoolState *st, uint64_t ns),
    return wd_cli_kv_resize(c, pg, tc, st, ns);)
WD_ABI(SparkStatus, SparkWeightdClientKvPoolStatus,
    (SparkWeightdClient *c, uint64_t pg, SparkWeightdKvPoolState *st, uint64_t ns),
    return wd_cli_kv_status(c, pg, st, ns);)
SparkStatus SparkWeightdClientExportBatch(SparkWeightdClient *client, uint64_t arena_generation,
    uint32_t batch_offset, SparkWeightdExportBatch *batch, uint64_t timeout_nanoseconds) {
    return wd_cli_export_batch(client, arena_generation, batch_offset, batch, timeout_nanoseconds);
}
WD_ABI(SparkStatus, SparkWeightdClientExportLeaseBatch,
    (SparkWeightdClient *c, uint64_t ag, uint64_t lid, uint32_t bo, SparkWeightdExportBatch *b, uint64_t ns),
    if (b != 0) b->batch_offset = bo;
    return wd_cli_export_lease(c, ag, lid, b, ns);
    )
WD_ABI(SparkStatus, SparkWeightdClientSlotExportBatch,
    (SparkWeightdClient *c, uint64_t ag, uint32_t so, SparkWeightdSlotBatch *b, uint64_t ns),
    return wd_cli_slot_export(c, ag, so, b, ns);)
WD_ABI(SparkStatus, SparkWeightdClientLeaseSlotsBatch,
    (SparkWeightdClient *c, uint64_t ag, uint64_t lid, uint32_t bo, SparkWeightdLeaseSlotBatch *b, uint64_t ns),
    if (b != 0) b->batch_offset = bo;
    return wd_cli_lease_slots(c, ag, lid, b, ns);
    )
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
    if (result != 0) memset(result, 0, sizeof(*result));
    if (client == 0 || result == 0 || pack_sha256 == 0 || !SparkSha256HexIsValid(pack_sha256)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    result->resident_bytes = timeout_nanoseconds;
    memset(&wire, 0, sizeof(wire));
    memcpy(wire.pack_sha256, pack_sha256, SPARK_WEIGHTD_SHA256_HEX_BYTES);
    return wd_cli_reclaim_common(client, SPARK_WEIGHTD_IPC_KIND_RECLAIM_PACK,
        &wire, SPARK_WEIGHTD_IPC_RECLAIM_PACK_BYTES, result);
}
void SparkWeightdClientClose(SparkWeightdClient *client) { wd_cli_close(client); }
WD_ABI(SparkStatus, SparkWeightdClientAcquire,
    (SparkWeightdClient *c, uint64_t ag, const SparkWeightdExpertKey *k,
        uint32_t n, SparkWeightdWorkingSetResult *r, uint64_t ns),
    if (r != 0) r->resident_bytes = ns;
    return wd_cli_acquire(c, ag, k, n, r);
    )
SparkStatus SparkWeightdClientRelease(SparkWeightdClient *client, uint64_t arena_generation,
    uint64_t lease_identifier, SparkWeightdWorkingSetResult *result,
    uint64_t timeout_nanoseconds) {
    return wd_cli_release(client, arena_generation, lease_identifier, result, timeout_nanoseconds);
}
