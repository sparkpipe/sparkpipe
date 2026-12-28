#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_weightd_kv_pool.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_weightd_device.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct KvChunkMapCtx {
	SparkWeightdClient *client;
	uint64_t generation;
	uintptr_t device_base;
	const uint64_t *offsets;
	void **handles;
	uint64_t chunk_bytes;
	uint32_t *mapped_count;
} KvChunkMapCtx;

static uint64_t *kv_pool_open_offsets(uint32_t count)
{
	return (uint64_t *)calloc(count, sizeof(uint64_t));
}

static void **kv_pool_open_handles(uint32_t count)
{
	return (void **)calloc(count, sizeof(void *));
}

static void kv_pool_free_tables(uint64_t *offsets, void **handles)
{
	free(offsets);
	free(handles);
}

SparkStatus SparkWeightdKvGranularity(uint64_t *bytes)
{
	uint64_t granularity = 0u;
	if (bytes == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*bytes = 0u;
	if (SparkWeightdDeviceOpen() != SPARK_STATUS_OK ||
		SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_MINIMUM, &granularity) !=
			SPARK_STATUS_OK ||
		granularity == 0u) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	*bytes = granularity;
	return SPARK_STATUS_OK;
}

static void KvPoolUnmapFrom(SparkWeightdKvPoolMapping *mapping, uint32_t first)
{
	SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)mapping->device_base;
	while (mapping->mapped_count > first) {
		mapping->mapped_count--;
		uint32_t idx = mapping->mapped_count;
		(void)SparkDeviceMemoryUnmap(base + mapping->chunk_offsets[idx], mapping->chunk_bytes);
		(void)SparkDeviceMemoryRelease(SparkWeightdMemoryOf(mapping->chunk_handles[idx]));
		mapping->chunk_handles[idx] = 0;
	}
}

void SparkWeightdKvPoolUnmap(SparkWeightdKvPoolMapping *mapping)
{
	if (mapping == 0) {
		return;
	}
	if (mapping->chunk_handles != 0 && mapping->chunk_offsets != 0) {
		KvPoolUnmapFrom(mapping, 0u);
	}
	if (mapping->device_base != 0 && mapping->external_reservation == 0u) {
		(void)SparkDeviceAddressRelease((SparkDeviceAddress)(uintptr_t)mapping->device_base,
			mapping->device_bytes);
	}
	if (mapping->metadata != 0) {
		(void)munmap(mapping->metadata, (size_t)mapping->metadata_bytes);
	}
	if (mapping->client != 0) {
		SparkWeightdClientClose(mapping->client);
	}
	kv_pool_free_tables(mapping->chunk_offsets, mapping->chunk_handles);
	memset(mapping, 0, sizeof(*mapping));
}

static SparkStatus KvImportOneChunk(const KvChunkMapCtx *ctx, int32_t fd)
{
	SparkDeviceMemoryHandle handle = 0u;
	SparkStatus st = SparkDeviceMemoryImport(&handle, fd, "weightd kv pool");
	(void)close(fd);
	if (st != SPARK_STATUS_OK) {
		return SPARK_STATUS_IO_ERROR;
	}
	SparkDeviceAddress at = (SparkDeviceAddress)ctx->device_base +
		ctx->offsets[*ctx->mapped_count];
	if (SparkDeviceMemoryMap(at, ctx->chunk_bytes, handle, 0u,
			SPARK_WEIGHTD_DEVICE_READ_WRITE) != SPARK_STATUS_OK) {
		(void)SparkDeviceMemoryRelease(handle);
		return SPARK_STATUS_IO_ERROR;
	}
	ctx->handles[*ctx->mapped_count] = (void *)(uintptr_t)handle;
	(*ctx->mapped_count)++;
	return SPARK_STATUS_OK;
}

static SparkStatus KvMapChunks(const KvChunkMapCtx *ctx, uint32_t end, uint64_t timeout_ns)
{
	int32_t fds[SPARK_WEIGHTD_KV_POOL_EXPORT_MAX];
	SparkStatus status = SparkWeightdDeviceOpen();
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	while (status == SPARK_STATUS_OK && *ctx->mapped_count < end) {
		uint32_t rem = end - *ctx->mapped_count;
		uint32_t batch = rem < SPARK_WEIGHTD_KV_POOL_EXPORT_MAX
			? rem : SPARK_WEIGHTD_KV_POOL_EXPORT_MAX;
		status = SparkWeightdClientKvPoolExport(ctx->client, ctx->generation,
			*ctx->mapped_count, batch, fds, timeout_ns);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		for (uint32_t index = 0u; index < batch; index++) {
			if (status != SPARK_STATUS_OK) {
				(void)close(fds[index]);
				continue;
			}
			status = KvImportOneChunk(ctx, fds[index]);
		}
	}
	SPARK_RETURN(status);
}

static SparkStatus KvPoolMapRange(SparkWeightdKvPoolMapping *mapping, uint32_t end,
	uint64_t timeout_nanoseconds)
{
	KvChunkMapCtx ctx = {
		mapping->client,
		mapping->pool_generation,
		(uintptr_t)mapping->device_base,
		mapping->chunk_offsets,
		mapping->chunk_handles,
		mapping->chunk_bytes,
		&mapping->mapped_count
	};
	return KvMapChunks(&ctx, end, timeout_nanoseconds);
}

static SparkStatus KvAwaitMinimum(const SparkWeightdKvPoolRequest *request,
	SparkWeightdKvPoolMapping *mapping, uint64_t timeout_nanoseconds)
{
	SparkWeightdKvPoolState state;
	uint64_t minimum = (request->minimum_bytes + request->chunk_bytes - 1u) / request->chunk_bytes;
	uint64_t deadline = SparkMonotonicNs() + timeout_nanoseconds;
	if (minimum == 0u) {
		minimum = 1u;
	}
	memset(&state, 0, sizeof(state));
	if (mapping->chunk_count < minimum) {
		fprintf(stderr, "%s kv pool waits for its minimum: %" PRIu32 " of %" PRIu64
			" chunks granted; kv_reserve=%" PRIu64 " kv_committed=%" PRIu64
			"; other pools are asked to shrink\n",
			request->label, mapping->chunk_count, minimum,
			mapping->kv_reserve_bytes, mapping->kv_committed_bytes);
	}
	while (mapping->chunk_count < minimum) {
		if (SparkMonotonicNs() >= deadline) {
			fprintf(stderr, "%s kv pool refused: weightd granted %" PRIu32
				" of the minimum %" PRIu64 " chunks of %" PRIu64
				" bytes within %" PRIu64 " ms; kv_reserve=%" PRIu64
				" kv_committed=%" PRIu64 "\n",
				request->label, mapping->chunk_count, minimum,
				request->chunk_bytes, (uint64_t)(timeout_nanoseconds / 1000000ull),
				mapping->kv_reserve_bytes, state.kv_committed_bytes);
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		struct timespec pause;
		pause.tv_sec = 0;
		pause.tv_nsec = SPARK_WEIGHTD_KV_POOL_MINIMUM_POLL_NS < 5000000ull
			? SPARK_WEIGHTD_KV_POOL_MINIMUM_POLL_NS : 5000000ull;
		(void)nanosleep(&pause, 0);
		SparkStatus status = SparkWeightdClientKvPoolResize(mapping->client,
			mapping->pool_generation, (uint32_t)minimum, &state, timeout_nanoseconds);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		mapping->chunk_count = state.chunk_count;
		mapping->server_chunk_count = state.chunk_count;
		mapping->kv_committed_bytes = state.kv_committed_bytes;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus KvCopyChunkOffsets(SparkWeightdKvPoolMapping *mapping,
	const SparkWeightdKvPoolGrant *grant, const uint64_t *chunk_offsets,
	const SparkWeightdKvPoolRequest *request)
{
	uint64_t granularity = grant->chunk_bytes;
	uint64_t limit = grant->device_bytes;
	if (request->device_base != 0) {
		limit = request->reservation_bytes;
		if (SparkWeightdKvGranularity(&granularity) != SPARK_STATUS_OK ||
			limit < grant->chunk_bytes) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	}
	for (uint32_t index = 0u; index < grant->chunk_capacity; index++) {
		if (chunk_offsets[index] % granularity != 0u ||
			chunk_offsets[index] > limit - grant->chunk_bytes) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		mapping->chunk_offsets[index] = chunk_offsets[index];
	}
	return SPARK_STATUS_OK;
}

static SparkStatus KvPoolPlace(SparkWeightdKvPoolMapping *mapping,
	const SparkWeightdKvPoolGrant *grant, const uint64_t *chunk_offsets,
	const SparkWeightdKvPoolRequest *request)
{
	mapping->chunk_offsets = kv_pool_open_offsets(grant->chunk_capacity);
	mapping->chunk_handles = kv_pool_open_handles(grant->chunk_capacity);
	if (mapping->chunk_offsets == 0 || mapping->chunk_handles == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	SparkStatus st = KvCopyChunkOffsets(mapping, grant, chunk_offsets, request);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (SparkGpuGetDevice(&mapping->device) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	if (request->device_base != 0) {
		mapping->device_base = request->device_base;
		mapping->external_reservation = 1u;
	} else {
		SparkDeviceAddress base = 0u;
		if (SparkWeightdDeviceOpen() != SPARK_STATUS_OK ||
			SparkDeviceAddressReserve(&base, grant->device_bytes,
				"weightd kv pool") != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		mapping->device_base = (void *)(uintptr_t)base;
	}
	if (grant->metadata_fd >= 0) {
		void *metadata = mmap(0, (size_t)grant->metadata_bytes,
			PROT_READ | PROT_WRITE, MAP_SHARED, grant->metadata_fd, 0);
		if (metadata == MAP_FAILED) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		mapping->metadata = (uint8_t *)metadata;
		mapping->metadata_bytes = grant->metadata_bytes;
	}
	return SPARK_STATUS_OK;
}

static int32_t KvMapRequestValid(const SparkWeightdKvPoolRequest *request,
	const uint64_t *chunk_offsets, const SparkWeightdKvPoolMapping *mapping)
{
	if (request == 0 || chunk_offsets == 0 || mapping == 0) {
		return 0;
	}
	return (request->label != 0 && request->chunk_bytes != 0u) ? 1 : 0;
}

static SparkStatus KvSaveAttachMeta(SparkWeightdKvPoolMapping *mapping,
	const char *socket, const SparkWeightdKvPoolRequest *request)
{
	const size_t sock_len = strlen(socket);
	const size_t label_len = strlen(request->label);
	if (sock_len == 0u || sock_len >= sizeof(mapping->socket_path)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (label_len == 0u || label_len >= sizeof(mapping->label)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memcpy(mapping->socket_path, socket, sock_len + 1u);
	memcpy(mapping->label, request->label, label_len + 1u);
	memcpy(mapping->key, request->key, sizeof(mapping->key));
	mapping->requested_bytes = request->device_bytes;
	mapping->minimum_bytes = request->minimum_bytes;
	return SPARK_STATUS_OK;
}

static uint64_t KvRemainingBudgetNs(uint64_t deadline)
{
	const uint64_t now = SparkMonotonicNs();
	return now < deadline ? deadline - now : 1000000ull;
}

static SparkStatus KvAttachReconnected(SparkWeightdKvPoolMapping *mapping,
	SparkWeightdClient *next, SparkWeightdKvPoolGrant *grant, uint64_t deadline)
{
	SparkWeightdKvPoolRequest req;
	memset(&req, 0, sizeof(req));
	memcpy(req.key, mapping->key, sizeof(req.key));
	req.device_bytes = mapping->requested_bytes;
	req.minimum_bytes = mapping->minimum_bytes;
	req.chunk_bytes = mapping->chunk_bytes;
	req.metadata_bytes = mapping->metadata_bytes;
	req.label = mapping->label;
	for (;;) {
		memset(grant, 0, sizeof(*grant));
		grant->metadata_fd = -1;
		SparkStatus st = SparkWeightdClientKvPoolAttach(
			next, &req, grant, KvRemainingBudgetNs(deadline));
		if (grant->metadata_fd >= 0) {
			(void)close(grant->metadata_fd);
			grant->metadata_fd = -1;
		}
		if (st != SPARK_STATUS_BUSY || SparkMonotonicNs() >= deadline) {
			return st;
		}
		struct timespec pause = { 0, INT64_C(2000000) };
		(void)nanosleep(&pause, 0);
	}
}

static SparkStatus KvPoolReconnect(SparkWeightdKvPoolMapping *mapping, uint64_t timeout_ns)
{
	if (mapping->socket_path[0] == '\0') {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	const uint64_t budget = timeout_ns != 0ull
		? timeout_ns : SPARK_WEIGHTD_KV_POOL_TIMEOUT_DEFAULT_NS;
	const uint64_t deadline = SparkMonotonicNs() + budget;
	SparkWeightdClient *next = 0;
	SparkWeightdKvPoolGrant grant;
	SparkStatus st = SparkWeightdClientConnectWithin(
		mapping->socket_path, budget, &next, 0);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	st = KvAttachReconnected(mapping, next, &grant, deadline);
	if (st != SPARK_STATUS_OK) {
		SparkWeightdClientClose(next);
		SPARK_RETURN(st);
	}
	if (grant.reattached == 0u || grant.pool_generation != mapping->pool_generation) {
		SparkWeightdClientClose(next);
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	if (grant.chunk_bytes != mapping->chunk_bytes ||
		grant.chunk_capacity != mapping->chunk_capacity) {
		SparkWeightdClientClose(next);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	SparkWeightdClientClose(mapping->client);
	mapping->client = next;
	mapping->reattached = grant.reattached;
	mapping->server_chunk_count = grant.chunk_count;
	mapping->chunk_count = grant.chunk_count;
	mapping->kv_reserve_bytes = grant.kv_reserve_bytes;
	mapping->kv_committed_bytes = grant.kv_committed_bytes;
	return SPARK_STATUS_OK;
}

static SparkStatus KvResizeWithRetry(SparkWeightdKvPoolMapping *mapping,
	uint32_t target_chunks, SparkWeightdKvPoolState *state, uint64_t timeout_ns)
{
	SparkStatus status = SPARK_STATUS_IO_ERROR;
	if (SparkWeightdClientAlive(mapping->client) != 0u) {
		status = SparkWeightdClientKvPoolResize(mapping->client,
			mapping->pool_generation, target_chunks, state, timeout_ns);
		if (status == SPARK_STATUS_OK || SparkWeightdClientAlive(mapping->client) != 0u) {
			return status;
		}
	}
	status = KvPoolReconnect(mapping, timeout_ns);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	memset(state, 0, sizeof(*state));
	return SparkWeightdClientKvPoolResize(mapping->client,
		mapping->pool_generation, target_chunks, state, timeout_ns);
}

static SparkStatus KvSyncPendingShrink(SparkWeightdKvPoolMapping *mapping, uint64_t timeout_ns)
{
	SparkWeightdKvPoolState sync_state;
	if (mapping->server_chunk_count <= mapping->mapped_count) {
		return SPARK_STATUS_OK;
	}
	memset(&sync_state, 0, sizeof(sync_state));
	SparkStatus st = KvResizeWithRetry(
		mapping, mapping->mapped_count, &sync_state, timeout_ns);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	if (sync_state.chunk_count != mapping->mapped_count) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	mapping->server_chunk_count = sync_state.chunk_count;
	mapping->chunk_count = sync_state.chunk_count;
	mapping->kv_committed_bytes = sync_state.kv_committed_bytes;
	return SPARK_STATUS_OK;
}

static void KvStoreGrant(SparkWeightdKvPoolMapping *mapping,
	const SparkWeightdKvPoolGrant *grant)
{
	mapping->device_bytes = grant->device_bytes;
	mapping->chunk_bytes = grant->chunk_bytes;
	mapping->chunk_capacity = grant->chunk_capacity;
	mapping->chunk_count = grant->chunk_count;
	mapping->server_chunk_count = grant->chunk_count;
	mapping->pool_generation = grant->pool_generation;
	mapping->reattached = grant->reattached;
}

static SparkStatus KvDialAndAttach(const char *socket,
	const SparkWeightdKvPoolRequest *request, uint64_t timeout_ns,
	SparkWeightdKvPoolMapping *mapping, SparkWeightdKvPoolGrant *grant)
{
	SparkStatus status = SparkWeightdClientConnect(socket, &mapping->client, 0);
	if (status != SPARK_STATUS_OK) {
		mapping->client = 0;
		fprintf(stderr, "%s kv pool refused: cannot connect to weightd at %s status=%s\n",
			request->label, socket, SparkStatusToString(status));
		SPARK_RETURN(status);
	}
	status = SparkWeightdClientKvPoolAttach(mapping->client, request, grant, timeout_ns);
	mapping->kv_reserve_bytes = grant->kv_reserve_bytes;
	mapping->kv_committed_bytes = grant->kv_committed_bytes;
	if (status != SPARK_STATUS_OK) {
		fprintf(stderr, "%s kv pool refused: weightd attach status=%s bytes=%" PRIu64
			" minimum=%" PRIu64 " kv_reserve=%" PRIu64 " kv_committed=%" PRIu64 "\n",
			request->label, SparkStatusToString(status), request->device_bytes,
			request->minimum_bytes, grant->kv_reserve_bytes, grant->kv_committed_bytes);
		SparkWeightdKvPoolUnmap(mapping);
		SPARK_RETURN(status);
	}
	KvStoreGrant(mapping, grant);
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdKvPoolMap(const char *socket,
	const SparkWeightdKvPoolRequest *request, const uint64_t *chunk_offsets,
	uint64_t timeout_nanoseconds, SparkWeightdKvPoolMapping *mapping)
{
	if (!KvMapRequestValid(request, chunk_offsets, mapping)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkWeightdKvPoolGrant grant;
	memset(mapping, 0, sizeof(*mapping));
	memset(&grant, 0, sizeof(grant));
	grant.metadata_fd = -1;
	if (socket == 0 || socket[0] == '\0') {
		fprintf(stderr, "%s kv pool refused: weightd owns node KV memory "
			"and the binding names no weightd socket\n", request->label);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkStatus status = KvSaveAttachMeta(mapping, socket, request);
	if (status == SPARK_STATUS_OK) {
		status = KvDialAndAttach(socket, request, timeout_nanoseconds, mapping, &grant);
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = KvPoolPlace(mapping, &grant, chunk_offsets, request);
	if (grant.metadata_fd >= 0) {
		(void)close(grant.metadata_fd);
	}
	if (status == SPARK_STATUS_OK) {
		status = KvAwaitMinimum(request, mapping, timeout_nanoseconds);
	}
	if (status == SPARK_STATUS_OK) {
		status = KvPoolMapRange(mapping, mapping->chunk_count, timeout_nanoseconds);
	}
	if (status != SPARK_STATUS_OK) {
		fprintf(stderr, "%s kv pool refused: mapping the weightd pool failed status=%s "
			"mapped=%" PRIu32 " of %" PRIu32 " chunks\n",
			request->label, SparkStatusToString(status),
			mapping->mapped_count, mapping->chunk_count);
		SparkWeightdKvPoolUnmap(mapping);
		SPARK_RETURN(status);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdKvPoolGrow(SparkWeightdKvPoolMapping *mapping, uint32_t target_chunks,
	SparkWeightdKvPoolState *state, uint64_t timeout_nanoseconds)
{
	if (mapping == 0 || state == 0 || mapping->client == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (target_chunks > mapping->chunk_capacity || target_chunks < mapping->mapped_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(state, 0, sizeof(*state));
	SparkStatus status = KvResizeWithRetry(mapping, target_chunks, state, timeout_nanoseconds);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (state->chunk_count < mapping->mapped_count ||
		state->chunk_count > mapping->chunk_capacity) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	mapping->server_chunk_count = state->chunk_count;
	mapping->chunk_count = state->chunk_count;
	mapping->kv_committed_bytes = state->kv_committed_bytes;
	return KvPoolMapRange(mapping, mapping->chunk_count, timeout_nanoseconds);
}

SparkStatus SparkWeightdKvPoolShrink(SparkWeightdKvPoolMapping *mapping, uint32_t target_chunks,
	SparkWeightdKvPoolState *state, uint64_t timeout_nanoseconds)
{
	if (mapping == 0 || state == 0 || mapping->client == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (target_chunks > mapping->mapped_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (target_chunks == mapping->mapped_count &&
		target_chunks >= mapping->server_chunk_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(state, 0, sizeof(*state));
	if (mapping->mapped_count > target_chunks) {
		KvPoolUnmapFrom(mapping, target_chunks);
	}
	SparkStatus status = KvResizeWithRetry(mapping, target_chunks, state, timeout_nanoseconds);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (state->chunk_count != target_chunks) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	mapping->server_chunk_count = state->chunk_count;
	mapping->chunk_count = state->chunk_count;
	mapping->kv_committed_bytes = state->kv_committed_bytes;
	return SPARK_STATUS_OK;
}

static SparkStatus KvQueryStatusWithRetry(SparkWeightdKvPoolMapping *mapping,
	SparkWeightdKvPoolState *state, uint64_t timeout_ns)
{
	SparkStatus st = SPARK_STATUS_IO_ERROR;
	if (SparkWeightdClientAlive(mapping->client) != 0u) {
		st = SparkWeightdClientKvPoolStatus(mapping->client,
			mapping->pool_generation, state, timeout_ns);
		if (st == SPARK_STATUS_OK || SparkWeightdClientAlive(mapping->client) != 0u) {
			return st;
		}
	}
	st = KvPoolReconnect(mapping, timeout_ns);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	st = KvSyncPendingShrink(mapping, timeout_ns);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	memset(state, 0, sizeof(*state));
	return SparkWeightdClientKvPoolStatus(mapping->client,
		mapping->pool_generation, state, timeout_ns);
}

SparkStatus SparkWeightdKvPoolStatus(SparkWeightdKvPoolMapping *mapping,
	SparkWeightdKvPoolState *state, uint64_t timeout_nanoseconds)
{
	if (mapping == 0 || state == 0 || mapping->client == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(state, 0, sizeof(*state));
	SparkStatus status = KvSyncPendingShrink(mapping, timeout_nanoseconds);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = KvQueryStatusWithRetry(mapping, state, timeout_nanoseconds);
	if (status == SPARK_STATUS_OK) {
		mapping->server_chunk_count = state->chunk_count;
		mapping->chunk_count = state->chunk_count;
		mapping->kv_committed_bytes = state->kv_committed_bytes;
	}
	SPARK_RETURN(status);
}

void SparkWeightdKvSharedUnmap(SparkWeightdKvSharedMapping *mapping)
{
	if (mapping == 0) {
		return;
	}
	SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)mapping->device_base;
	while (mapping->chunk_handles != 0 && mapping->chunk_offsets != 0 &&
		mapping->mapped_count != 0u) {
		mapping->mapped_count--;
		uint32_t idx = mapping->mapped_count;
		(void)SparkDeviceMemoryUnmap(base + mapping->chunk_offsets[idx], mapping->chunk_bytes);
		(void)SparkDeviceMemoryRelease(SparkWeightdMemoryOf(mapping->chunk_handles[idx]));
	}
	if (mapping->metadata != 0) {
		(void)munmap(mapping->metadata, (size_t)mapping->metadata_bytes);
	}
	if (mapping->client != 0) {
		SparkWeightdClientClose(mapping->client);
	}
	kv_pool_free_tables(mapping->chunk_offsets, mapping->chunk_handles);
	memset(mapping, 0, sizeof(*mapping));
}

SparkStatus SparkWeightdKvSharedAttach(const char *socket,
	const SparkWeightdKvSharedRequest *request, uint64_t timeout_nanoseconds,
	SparkWeightdKvSharedMapping *mapping)
{
	if (socket == 0 || socket[0] == '\0' || request == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (mapping == 0 || request->label == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(mapping, 0, sizeof(*mapping));
	SparkStatus status = SparkWeightdClientConnect(socket, &mapping->client, 0);
	if (status != SPARK_STATUS_OK) {
		mapping->client = 0;
		SPARK_RETURN(status);
	}
	SparkWeightdKvSharedGrant grant;
	status = SparkWeightdClientKvSharedAttach(mapping->client, request, &grant,
		timeout_nanoseconds);
	if (status != SPARK_STATUS_OK) {
		SparkWeightdKvSharedUnmap(mapping);
		return status;
	}
	if (grant.metadata_fd < 0 || grant.metadata_bytes == 0u) {
		if (grant.metadata_fd >= 0) {
			(void)close(grant.metadata_fd);
		}
		SparkWeightdKvSharedUnmap(mapping);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	void *metadata = mmap(0, (size_t)grant.metadata_bytes,
		PROT_READ | PROT_WRITE, MAP_SHARED, grant.metadata_fd, 0);
	(void)close(grant.metadata_fd);
	if (metadata == MAP_FAILED) {
		SparkWeightdKvSharedUnmap(mapping);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	mapping->metadata = (uint8_t *)metadata;
	mapping->metadata_bytes = grant.metadata_bytes;
	mapping->pool_generation = grant.pool_generation;
	mapping->chunk_bytes = grant.chunk_bytes;
	mapping->device_bytes = grant.device_bytes;
	mapping->chunk_count = grant.chunk_count;
	mapping->slot_count = grant.slot_count;
	mapping->holder = grant.holder;
	mapping->created = grant.created;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdKvMapChunks(SparkWeightdKvSharedMapping *mapping,
	void *device_base, const uint64_t *chunk_offsets, uint64_t timeout_nanoseconds)
{
	if (mapping == 0 || mapping->client == 0 || device_base == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (chunk_offsets == 0 || mapping->chunk_handles != 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	mapping->chunk_offsets = kv_pool_open_offsets(mapping->chunk_count);
	mapping->chunk_handles = kv_pool_open_handles(mapping->chunk_count);
	if (mapping->chunk_offsets == 0 || mapping->chunk_handles == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	uint64_t granularity = 0u;
	const uintptr_t base_addr = (uintptr_t)device_base;
	if (SparkWeightdKvGranularity(&granularity) != SPARK_STATUS_OK ||
		mapping->device_bytes < mapping->chunk_bytes ||
		base_addr > UINTPTR_MAX - mapping->chunk_bytes) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const uint64_t max_offset = (uint64_t)(UINTPTR_MAX - base_addr) - mapping->chunk_bytes;
	for (uint32_t idx = 0u; idx < mapping->chunk_count; idx++) {
		if (chunk_offsets[idx] % granularity != 0u || chunk_offsets[idx] > max_offset) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		mapping->chunk_offsets[idx] = chunk_offsets[idx];
	}
	if (SparkGpuGetDevice(&mapping->device) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	mapping->device_base = device_base;
	KvChunkMapCtx ctx = {
		mapping->client,
		mapping->pool_generation,
		(uintptr_t)device_base,
		mapping->chunk_offsets,
		mapping->chunk_handles,
		mapping->chunk_bytes,
		&mapping->mapped_count
	};
	return KvMapChunks(&ctx, mapping->chunk_count, timeout_nanoseconds);
}

SparkStatus SparkWeightdKvReserveAddress(uint64_t bytes, void **base_out)
{
	SparkDeviceAddress base = 0u;
	if (base_out == 0 || bytes == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*base_out = 0;
	if (SparkWeightdDeviceOpen() != SPARK_STATUS_OK ||
		SparkDeviceAddressReserve(&base, bytes, "weightd kv reservation") != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	*base_out = (void *)(uintptr_t)base;
	return SPARK_STATUS_OK;
}

void SparkWeightdKvFreeAddress(void *base, uint64_t bytes)
{
	if (base != 0) {
		(void)SparkDeviceAddressRelease((SparkDeviceAddress)(uintptr_t)base, bytes);
	}
}
