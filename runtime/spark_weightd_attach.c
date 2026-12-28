#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weightd_device.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static void AttachSetReason(char *reason, const char *text)
{
    if (reason != 0) {
        size_t len = strlen(text) + 1u;
        size_t copy = len <= SPARK_WEIGHTD_ATTACH_REASON_BYTES
            ? len : SPARK_WEIGHTD_ATTACH_REASON_BYTES;
        memset(reason, 0, SPARK_WEIGHTD_ATTACH_REASON_BYTES);
        memcpy(reason, text, copy);
    }
}

static const char *AttachEnvText(const char *name)
{
    const char *text = getenv(name);
    return text != 0 && text[0] != '\0' ? text : 0;
}

static void AttachCopyBounded(char *dst, size_t cap, const char *src)
{
    size_t len = strlen(src) + 1u;
    memcpy(dst, src, len <= cap ? len : cap);
}

static SparkStatus AttachBuildIdentity(const SparkWeightdPackSlice *slice,
    SparkWeightdIdentity *identity, char *reason)
{
    const char *digest = slice->pack_sha256 != 0
        ? slice->pack_sha256 : AttachEnvText(SPARK_WEIGHTD_ATTACH_ENV_SHA256);
    if (digest == 0) {
        AttachSetReason(reason, "no_identity");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    const char *model = AttachEnvText(SPARK_WEIGHTD_ATTACH_ENV_MODEL);
    const char *rev = AttachEnvText(SPARK_WEIGHTD_ATTACH_ENV_REVISION);
    model = model != 0 ? model : slice->model;
    rev = rev != 0 ? rev : slice->revision;
    rev = rev != 0 ? rev : "";
    if (model == 0) {
        AttachSetReason(reason, "no_identity");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(identity, 0, sizeof(*identity));
    AttachCopyBounded(identity->model, SPARK_WEIGHTD_ID_BYTES, model);
    AttachCopyBounded(identity->revision, SPARK_WEIGHTD_REVISION_BYTES, rev);
    AttachCopyBounded(identity->pack_sha256, SPARK_WEIGHTD_SHA256_HEX_BYTES, digest);
    identity->topology = slice->topology;
    identity->geometry_fingerprint = slice->geometry_fingerprint;
    identity->arena_bytes = slice->pack_bytes;
    identity->abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    if (SparkWeightdIdentityPrepare(identity) != SPARK_STATUS_OK) {
        AttachSetReason(reason, "identity");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

typedef struct AttachCallCtx {
    const char *socket;
    const char *pack_path;
    const SparkWeightdIdentity *identity;
    uint64_t timeout_ns;
    char *reason;
} AttachCallCtx;

static SparkStatus AttachPackLazy(const AttachCallCtx *ctx, SparkWeightdAttachOutcome *outcome)
{
    SparkWeightdLazyAttachRequest req;
    SparkWeightdLazyAttachResult res;
    SparkWeightdPoolPlan pool;
    SparkStatus status = SparkWeightdPackPoolPlan(ctx->pack_path, ctx->identity->arena_bytes,
        0u, &pool);
    if (status != SPARK_STATUS_OK) {
        AttachSetReason(ctx->reason, SparkStatusToString(status));
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    status = SparkWeightdClientConnect(ctx->socket, &outcome->client, 0);
    if (status != SPARK_STATUS_OK) {
        outcome->client = 0;
        AttachSetReason(ctx->reason, "no_daemon");
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(&req, 0, sizeof(req));
    req.identity = *ctx->identity;
    AttachCopyBounded(req.pack_path, SPARK_WEIGHTD_PATH_BYTES, ctx->pack_path);
    req.expert_pool_bytes = pool.request_bytes;
    memset(&res, 0, sizeof(res));
    res.pool_fd = -1;
    status = SparkWeightdClientAttachLazy(outcome->client, &req, &res, ctx->timeout_ns);
    if (res.pool_fd >= 0) {
        (void)close(res.pool_fd);
        res.pool_fd = -1;
    }
    if (res.mesh_mapping != 0) {
        (void)munmap(res.mesh_mapping, res.mesh_send_buffer_bytes);
        res.mesh_mapping = 0;
    }
    if (status != SPARK_STATUS_OK || res.status != SPARK_STATUS_OK) {
        SparkStatus err = status != SPARK_STATUS_OK ? status : (SparkStatus)res.status;
        AttachSetReason(ctx->reason, SparkStatusToString(err));
        SparkWeightdAttachRelease(outcome);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    outcome->device_handle = res.device_handle;
    outcome->arena_bytes = res.arena_bytes;
    outcome->arena_generation = res.arena_generation;
    outcome->refcount = res.refcount;
    outcome->loaded_from_pack = 0u;
    return SPARK_STATUS_OK;
}

static SparkStatus AttachPackEager(const AttachCallCtx *ctx, SparkWeightdAttachOutcome *outcome)
{
    SparkWeightdAttachRequest req;
    SparkWeightdAttachResult res;
    SparkStatus status = SparkWeightdClientConnect(ctx->socket, &outcome->client, 0);
    if (status != SPARK_STATUS_OK) {
        outcome->client = 0;
        AttachSetReason(ctx->reason, "no_daemon");
        SPARK_RETURN(status);
    }
    memset(&req, 0, sizeof(req));
    req.identity = *ctx->identity;
    AttachCopyBounded(req.pack_path, SPARK_WEIGHTD_PATH_BYTES, ctx->pack_path);
    memset(&res, 0, sizeof(res));
    status = SparkWeightdClientAttach(outcome->client, &req, &res, ctx->timeout_ns);
    if (status != SPARK_STATUS_OK) {
        SparkWeightdAttachRelease(outcome);
        AttachSetReason(ctx->reason, SparkStatusToString(status));
        SPARK_RETURN(status);
    }
    if (res.status != SPARK_STATUS_OK) {
        SparkWeightdAttachRelease(outcome);
        AttachSetReason(ctx->reason, SparkStatusToString(res.status));
        return res.status;
    }
    outcome->device_handle = res.device_handle;
    outcome->arena_bytes = res.arena_bytes;
    outcome->arena_generation = res.arena_generation;
    outcome->loaded_from_pack = res.loaded_from_pack;
    outcome->refcount = res.refcount;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdAttachPack(const SparkWeightdPackSlice *slice, const char *pack_path,
    uint64_t timeout_nanoseconds, SparkWeightdAttachOutcome *outcome,
    char reason[SPARK_WEIGHTD_ATTACH_REASON_BYTES])
{
    if (outcome == 0 || slice == 0 || pack_path == 0 || pack_path[0] == '\0') {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(outcome, 0, sizeof(*outcome));
    if (reason != 0) {
        reason[0] = '\0';
    }
    const char *socket = AttachEnvText(SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
    if (socket == 0) {
        AttachSetReason(reason, "no_socket");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    SparkWeightdIdentity identity;
    SparkStatus status = AttachBuildIdentity(slice, &identity, reason);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    AttachCallCtx ctx = { socket, pack_path, &identity, timeout_nanoseconds, reason };
    if (AttachEnvText("SPARK_WEIGHTD_ATTACH_LAZY") != 0) {
        return AttachPackLazy(&ctx, outcome);
    }
    return AttachPackEager(&ctx, outcome);
}

static void AttachCloseBatchFds(SparkWeightdExportBatch *batch)
{
    for (uint32_t index = 0u; index < batch->batch_count; index++) {
        if (batch->fds[index] >= 0) {
            (void)close(batch->fds[index]);
        }
    }
    batch->batch_count = 0u;
}

static int32_t AttachDeviceId(void)
{
    int32_t device = 0;
    (void)SparkGpuFree(0);
    (void)SparkGpuGetDevice(&device);
    return device;
}

static void **attach_open_handles(uint32_t count)
{
    return (void **)calloc(count, sizeof(void *));
}

static void attach_free_handles(void **handles)
{
    free(handles);
}

static void AttachMapUndo(SparkWeightdAttachOutcome *outcome)
{
    if (outcome->map_base != 0) {
        SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)outcome->map_base;
        for (uint32_t index = 0u; index < outcome->map_mapped_count; index++) {
            SparkDeviceAddress at = base + (SparkDeviceAddress)index * outcome->map_chunk_bytes;
            (void)SparkDeviceMemoryUnmap(at, outcome->map_chunk_bytes);
        }
        (void)SparkDeviceAddressRelease(base, outcome->map_span_bytes);
    }
    if (outcome->map_handles != 0) {
        for (uint32_t index = 0u; index < outcome->map_handle_count; index++) {
            (void)SparkDeviceMemoryRelease(SparkWeightdMemoryOf(outcome->map_handles[index]));
        }
    }
    attach_free_handles(outcome->map_handles);
    outcome->map_handles = 0;
    outcome->map_base = 0;
    outcome->map_span_bytes = 0ull;
    outcome->map_chunk_bytes = 0ull;
    outcome->map_chunk_count = 0u;
    outcome->map_handle_count = 0u;
    outcome->map_mapped_count = 0u;
}

static SparkStatus AttachFailImport(SparkWeightdAttachOutcome *outcome,
    SparkWeightdExportBatch *batch, char *reason, const char *code)
{
    if (batch != 0) {
        AttachCloseBatchFds(batch);
    }
    AttachMapUndo(outcome);
    SparkWeightdAttachRelease(outcome);
    AttachSetReason(reason, code);
    SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static int32_t AttachBatchValid(const SparkWeightdExportBatch *batch, uint32_t offset,
    uint64_t chunk_bytes, uint32_t chunk_count)
{
    if (batch->status != SPARK_STATUS_OK || batch->batch_offset != offset) {
        return 0;
    }
    if (batch->chunk_bytes != chunk_bytes || batch->chunk_count != chunk_count) {
        return 0;
    }
    return (batch->batch_count != 0u && offset <= chunk_count - batch->batch_count) ? 1 : 0;
}

static SparkStatus AttachImportBatchHandles(SparkWeightdAttachOutcome *outcome,
    SparkWeightdExportBatch *batch, char *reason)
{
    for (uint32_t index = 0u; index < batch->batch_count; index++) {
        SparkDeviceMemoryHandle handle = 0u;
        SparkStatus st = SparkDeviceMemoryImport(&handle, batch->fds[index], "weightd attach");
        if (st != SPARK_STATUS_OK) {
            fprintf(stderr, "weightd import failed: fd=%" PRId32 " status=%s\n",
                (int32_t)batch->fds[index], SparkStatusToString(st));
            return AttachFailImport(outcome, batch, reason, "import_handle");
        }
        (void)close(batch->fds[index]);
        batch->fds[index] = -1;
        outcome->map_handles[outcome->map_handle_count] = (void *)(uintptr_t)handle;
        outcome->map_handle_count++;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus AttachFetchAndImportAll(SparkWeightdAttachOutcome *outcome,
    SparkWeightdExportBatch *batch, uint64_t timeout_ns, char *reason)
{
    const uint64_t chunk_bytes = outcome->map_chunk_bytes;
    const uint32_t chunk_count = outcome->map_chunk_count;
    uint32_t offset = 0u;
    while (offset < chunk_count) {
        if (batch->batch_count == 0u) {
            memset(batch, 0, sizeof(*batch));
            if (SparkWeightdClientExportBatch(outcome->client, outcome->arena_generation,
                    offset, batch, timeout_ns) != SPARK_STATUS_OK) {
                return AttachFailImport(outcome, 0, reason, "import_exchange");
            }
        }
        if (!AttachBatchValid(batch, offset, chunk_bytes, chunk_count)) {
            return AttachFailImport(outcome, batch, reason, "import_shape");
        }
        SparkStatus st = AttachImportBatchHandles(outcome, batch, reason);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        offset += batch->batch_count;
        memset(batch, 0, sizeof(*batch));
    }
    return SPARK_STATUS_OK;
}

static SparkStatus AttachReserveAndMap(SparkWeightdAttachOutcome *outcome, uint64_t covered_bytes,
    char *reason)
{
    SparkDeviceAddress base = 0;
    outcome->map_span_bytes = covered_bytes;
    if (SparkDeviceAddressReserve(&base, covered_bytes, "weightd attach") != SPARK_STATUS_OK) {
        return AttachFailImport(outcome, 0, reason, "import_map");
    }
    outcome->map_base = (void *)(uintptr_t)base;
    for (uint32_t index = 0u; index < outcome->map_chunk_count; index++) {
        SparkDeviceAddress at = base + (SparkDeviceAddress)index * outcome->map_chunk_bytes;
        if (SparkDeviceMemoryMap(at, outcome->map_chunk_bytes,
                SparkWeightdMemoryOf(outcome->map_handles[index]),
                0u, SPARK_WEIGHTD_DEVICE_READ_WRITE) != SPARK_STATUS_OK) {
            return AttachFailImport(outcome, 0, reason, "import_map");
        }
        outcome->map_mapped_count++;
    }
    outcome->device_handle = (uint64_t)(uintptr_t)base;
    AttachSetReason(reason, "");
    return SPARK_STATUS_OK;
}

static int32_t AttachShapeValid(uint64_t chunk_bytes, uint32_t chunk_count)
{
    if (chunk_bytes == 0ull || chunk_count == 0u) {
        return 0;
    }
    if (chunk_count > SPARK_WEIGHTD_MAP_CHUNK_COUNT_MAX) {
        return 0;
    }
    return chunk_bytes <= UINT64_MAX / (uint64_t)chunk_count ? 1 : 0;
}

SparkStatus SparkWeightdAttachImportMap(SparkWeightdAttachOutcome *outcome,
    uint64_t expected_arena_bytes, uint64_t timeout_nanoseconds,
    char reason[SPARK_WEIGHTD_ATTACH_REASON_BYTES])
{
    if (outcome == 0 || reason == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    SparkStatus dev_st = SparkWeightdDeviceOpen();
    if (dev_st != SPARK_STATUS_OK) {
        AttachSetReason(reason, "device_open");
        SPARK_FAIL(dev_st);
    }
    (void)AttachDeviceId();
    if (outcome->client == 0 || outcome->map_base != 0) {
        AttachSetReason(reason, outcome->client == 0 ? "not_attached" : "already_mapped");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    SparkWeightdExportBatch batch;
    memset(&batch, 0, sizeof(batch));
    if (SparkWeightdClientExportBatch(outcome->client, outcome->arena_generation, 0u,
            &batch, timeout_nanoseconds) != SPARK_STATUS_OK) {
        return AttachFailImport(outcome, 0, reason, "import_exchange");
    }
    if (batch.status != SPARK_STATUS_OK) {
        return AttachFailImport(outcome, &batch, reason, SparkStatusToString(batch.status));
    }
    if (!AttachShapeValid(batch.chunk_bytes, batch.chunk_count)) {
        return AttachFailImport(outcome, &batch, reason, "import_shape");
    }
    uint64_t covered = batch.chunk_bytes * (uint64_t)batch.chunk_count;
    if (covered < expected_arena_bytes) {
        return AttachFailImport(outcome, &batch, reason, "import_short");
    }
    outcome->map_handles = attach_open_handles(batch.chunk_count);
    if (outcome->map_handles == 0) {
        return AttachFailImport(outcome, &batch, reason, "import_shape");
    }
    outcome->map_chunk_bytes = batch.chunk_bytes;
    outcome->map_chunk_count = batch.chunk_count;
    SparkStatus st = AttachFetchAndImportAll(outcome, &batch, timeout_nanoseconds, reason);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return AttachReserveAndMap(outcome, covered, reason);
}

void SparkWeightdAttachRelease(SparkWeightdAttachOutcome *outcome)
{
    if (outcome == 0) {
        return;
    }
    AttachMapUndo(outcome);
    if (outcome->client != 0) {
        SparkWeightdClientClose(outcome->client);
        outcome->client = 0;
    }
    outcome->device_handle = 0ull;
    outcome->arena_bytes = 0ull;
    outcome->arena_generation = 0ull;
    outcome->loaded_from_pack = 0u;
    outcome->refcount = 0u;
}
