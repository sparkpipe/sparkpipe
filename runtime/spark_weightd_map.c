#include "sparkpipe/spark_weightd_map.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weightd_device.h"
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
	MAP_EMPTY,
	MAP_ACQUIRED,
	MAP_INFLIGHT,
	MAP_RECORDED,
	MAP_RETIRING,
	MAP_LEASE_COUNT = 64,
	MAP_COMPLETION_POLL_NS = 20000
};

typedef struct SparkWeightdMapSlot {
	uint64_t identifier;
	SparkGpuEvent event;
	uint32_t state;
} SparkWeightdMapSlot;

struct SparkWeightdMap {
	SparkWeightdClient *client;
	pthread_mutex_t client_lock;
	uint32_t client_lock_initialized;
	SparkDeviceInstance instance;
	SparkDeviceAddress base;
	uint64_t generation;
	uint64_t span_bytes;
	uint64_t chunk_bytes;
	void *epoch_device;
	void *epoch_handle;
	uint32_t chunk_count;
	uint32_t pool_mapped;
	uint32_t read_only;
	int32_t device;
	SparkStatus failure;
	SparkDeviceMemoryHandle *handles;
	SparkDeviceMemoryHandle *slot_handles;
	uint32_t *chunk_slots;
	uint32_t slot_count;
	uint64_t *owners;
	uint8_t *mapped;
	SparkWeightdMapSlot slots[MAP_LEASE_COUNT];
};

static SparkStatus map_remaining(uint64_t deadline, uint64_t *remaining)
{
	uint64_t now = SparkMonotonicNs();
	*remaining = 0u;
	if (now == 0u)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (now >= deadline)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	*remaining = deadline - now;
	return SPARK_STATUS_OK;
}

static SparkStatus map_context(const SparkWeightdMap *map)
{
	SparkDeviceInstance instance = 0u;
	int32_t device;
	if (map == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkGpuGetDevice(&device) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if (SparkDeviceThreadInstance(&instance) != SPARK_STATUS_OK)
		return SPARK_STATUS_TARGET_MISMATCH;
	if (device == map->device && instance == map->instance)
		return SPARK_STATUS_OK;
	return SPARK_STATUS_TARGET_MISMATCH;
}

static SparkWeightdMapSlot *map_slot(SparkWeightdMap *map, uint64_t identifier)
{
	uint32_t i;
	if (identifier == 0u)
		return 0;
	for (i = 0u; i < MAP_LEASE_COUNT; i++) {
		if (map->slots[i].state != MAP_EMPTY &&
			map->slots[i].identifier == identifier)
			return &map->slots[i];
	}
	return 0;
}

static SparkStatus map_unmap_regions(SparkWeightdMap *map)
{
	uint32_t i;
	if (map->epoch_device != 0) {
		if (SparkDeviceMemoryUnmap(map->base + map->span_bytes,
			map->chunk_bytes) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		map->epoch_device = 0;
	}
	if (map->pool_mapped != 0u) {
		if (SparkDeviceMemoryUnmap(map->base, map->span_bytes) !=
			SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		map->pool_mapped = 0u;
		memset(map->mapped, 0, map->chunk_count * sizeof(*map->mapped));
	}
	for (i = 0u; map->mapped != 0 && i < map->chunk_count; i++) {
		if (map->mapped[i] == 0u)
			continue;
		if (SparkDeviceMemoryUnmap(map->base + i * map->chunk_bytes,
			map->chunk_bytes) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		map->mapped[i] = 0u;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus map_free_chunks(SparkWeightdMap *map)
{
	for (uint32_t i = 0u; map->handles != 0 && i < map->chunk_count; i++) {
		SparkDeviceMemoryHandle h = map->handles[i];
		if (h == 0u) continue;
		if (SparkDeviceMemoryRelease(h) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		for (uint32_t j = i; j < map->chunk_count; j++) {
			if (map->handles[j] == h) map->handles[j] = 0;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus map_release_handles(SparkWeightdMap *map)
{
	if (map->epoch_handle != 0) {
		if (SparkDeviceMemoryRelease(SparkWeightdMemoryOf(map->epoch_handle)) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		map->epoch_handle = 0;
	}
	SparkStatus st = map_free_chunks(map);
	if (st != SPARK_STATUS_OK) return st;
	for (uint32_t i = 0u; map->slot_handles != 0 && i < map->slot_count; i++) {
		if (map->slot_handles[i] == 0) continue;
		if (SparkDeviceMemoryRelease(map->slot_handles[i]) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		map->slot_handles[i] = 0;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus map_free_initial(SparkWeightdMap *map)
{
	uint32_t i;
	SparkStatus status = map_unmap_regions(map);
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	status = map_release_handles(map);
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	if (map->base != 0u) {
		if (SparkDeviceAddressRelease(map->base,
			map->span_bytes + map->chunk_bytes) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		map->base = 0u;
	}
	for (i = 0u; i < MAP_LEASE_COUNT; i++) {
		if (map->slots[i].event == 0)
			continue;
		if (SparkGpuEventDestroy(map->slots[i].event) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		map->slots[i].event = 0;
	}
	free(map->handles);
	free(map->slot_handles);
	free(map->chunk_slots);
	free(map->owners);
	free(map->mapped);
	if (map->client_lock_initialized != 0u)
		(void)pthread_mutex_destroy(&map->client_lock);
	free(map);
	return SPARK_STATUS_OK;
}

static SparkStatus map_init_device(SparkWeightdMap *map)
{
	uint64_t granularity = 0u;
	uint32_t i;
	if (SparkWeightdDeviceOpen() != SPARK_STATUS_OK ||
		SparkGpuGetDevice(&map->device) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if (SparkDeviceThreadInstance(&map->instance) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for (i = 0u; i < MAP_LEASE_COUNT; i++) {
		if (SparkGpuEventCreateWithFlags(&map->slots[i].event,
			SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_MINIMUM,
		&granularity) != SPARK_STATUS_OK || granularity == 0u ||
		(map->chunk_bytes % granularity) != 0u)
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	map->epoch_device = 0;
	map->epoch_handle = 0;
	if (SparkDeviceAddressReserve(&map->base,
		map->span_bytes + map->chunk_bytes, "weightd map") != SPARK_STATUS_OK)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	return SPARK_STATUS_OK;
}

static SparkStatus map_alloc_slots(SparkWeightdMap *map, const SparkWeightdSlotBatch *b)
{
	if (b->chunk_bytes != map->chunk_bytes || b->slot_count > map->chunk_count)
		return SPARK_STATUS_SCHEMA_ERROR;
	if (map->slot_handles != 0)
		return b->slot_count == map->slot_count ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
	map->slot_handles = calloc(b->slot_count, sizeof(*map->slot_handles));
	map->chunk_slots = malloc(map->chunk_count * sizeof(*map->chunk_slots));
	if (map->slot_handles == 0 || map->chunk_slots == 0)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	map->slot_count = b->slot_count;
	for (uint32_t i = 0u; i < map->chunk_count; i++)
		map->chunk_slots[i] = SPARK_WEIGHTD_SLOT_NONE;
	return SPARK_STATUS_OK;
}

static SparkStatus map_import_fds(SparkWeightdMap *map, const SparkWeightdSlotBatch *b,
	uint32_t offset, SparkStatus status)
{
	for (uint32_t i = 0u; i < b->batch_count; i++) {
		if (status == SPARK_STATUS_OK &&
			SparkDeviceMemoryImport(&map->slot_handles[offset + i], b->fds[i], "weightd map slot") != SPARK_STATUS_OK)
			status = SPARK_STATUS_IO_ERROR;
		(void)close(b->fds[i]);
	}
	return status;
}

static SparkStatus map_import_slots(SparkWeightdMap *map)
{
	SparkWeightdSlotBatch batch;
	uint32_t offset = 0u;
	do {
		SparkStatus status = SparkWeightdClientSlotExportBatch(map->client, map->generation,
			offset, &batch, SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS);
		if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
		if (batch.status != SPARK_STATUS_OK) return batch.status;
		if (batch.slot_count == 0u && offset == 0u) return SPARK_STATUS_OK;
		status = map_import_fds(map, &batch, offset, map_alloc_slots(map, &batch));
		if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
		offset += batch.batch_count;
	} while (offset < map->slot_count);
	fprintf(stderr,
		"WD-MAP-SLOTS slots=%u chunk_bytes=%" PRIu64 " — chunk mappings "
		"persist across leases and change only when weightd moves a chunk\n",
		map->slot_count, map->chunk_bytes);
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMapCreate(SparkWeightdClient *client,
	const SparkWeightdLazyAttachResult *attached, int32_t epoch_fd, int32_t pool_fd,
	SparkWeightdMap **out)
{
	return SparkWeightdMapCreateAccess(client, attached, epoch_fd, pool_fd,
		0u, out);
}

uint32_t SparkWeightdMapReadOnly(const SparkWeightdMap *map)
{
	return map != 0 ? map->read_only : 0u;
}

static void map_close_fds(int32_t epoch_fd, int32_t pool_fd)
{
	if (epoch_fd >= 0)
		(void)close(epoch_fd);
	if (pool_fd >= 0)
		(void)close(pool_fd);
}

static int32_t map_attach_valid(const SparkWeightdClient *client,
	const SparkWeightdLazyAttachResult *a)
{
	if (client == 0 || a == 0 || a->status != SPARK_STATUS_OK)
		return 0;
	if (a->arena_generation == 0u || a->arena_bytes == 0u ||
		a->chunk_bytes == 0u)
		return 0;
	if (a->chunk_count == 0u ||
		a->chunk_count > SPARK_WEIGHTD_MAP_CHUNK_COUNT_MAX)
		return 0;
	if (a->chunk_bytes > (SIZE_MAX / a->chunk_count))
		return 0;
	return (((a->arena_bytes - 1u) / a->chunk_bytes) + 1u) == a->chunk_count;
}

static SparkWeightdMap *map_alloc_struct(uint32_t chunk_count)
{
	SparkWeightdMap *map = calloc(1u, sizeof(*map));
	if (map == 0)
		return 0;
	if (pthread_mutex_init(&map->client_lock, 0) != 0) {
		free(map);
		return 0;
	}
	map->client_lock_initialized = 1u;
	map->handles = calloc(chunk_count, sizeof(*map->handles));
	map->owners = calloc(chunk_count, sizeof(*map->owners));
	map->mapped = calloc(chunk_count, sizeof(*map->mapped));
	return map;
}

static SparkStatus map_import_epoch(SparkWeightdMap *map, int32_t epoch_fd)
{
	SparkDeviceMemoryHandle epoch = 0u;
	if (epoch_fd < 0)
		return SPARK_STATUS_OK;
	if (SparkDeviceMemoryImport(&epoch, epoch_fd, "weightd map epoch") !=
		SPARK_STATUS_OK)
		return SPARK_STATUS_IO_ERROR;
	map->epoch_handle = (void *)(uintptr_t)epoch;
	if (SparkDeviceMemoryMap(map->base + map->span_bytes, map->chunk_bytes,
		epoch, 0u, SPARK_WEIGHTD_DEVICE_READ) != SPARK_STATUS_OK)
		return SPARK_STATUS_IO_ERROR;
	map->epoch_device = (void *)(uintptr_t)(map->base + map->span_bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus map_import_pool(SparkWeightdMap *map, int32_t pool_fd)
{
	uint32_t i, access;
	if (pool_fd < 0)
		return SPARK_STATUS_OK;
	access = map->read_only != 0u ?
		SPARK_WEIGHTD_DEVICE_READ : SPARK_WEIGHTD_DEVICE_READ_WRITE;
	if (SparkDeviceMemoryImport(&map->handles[0], pool_fd,
		"weightd map pool") != SPARK_STATUS_OK ||
		SparkDeviceMemoryMap(map->base, map->span_bytes, map->handles[0], 0u,
			access) != SPARK_STATUS_OK) {
		fprintf(stderr, "WD-MAP-POOL-IMPORT-FAIL chunk_count=%u span=%" PRIu64
			"\n", map->chunk_count, map->span_bytes);
		return SPARK_STATUS_IO_ERROR;
	}
	map->pool_mapped = 1u;
	for (i = 0u; i < map->chunk_count; i++) {
		map->handles[i] = map->handles[0];
		map->mapped[i] = 1u;
	}
	fprintf(stderr,
		"WD-MAP-POOL-BULK chunks=%u span=%" PRIu64 " access=%s — all chunks "
		"mapped in ONE import\n",
		map->chunk_count, map->span_bytes,
		map->read_only != 0u ? "read-only" : "read-write");
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMapCreateAccess(SparkWeightdClient *client,
	const SparkWeightdLazyAttachResult *attached, int32_t epoch_fd, int32_t pool_fd,
	uint32_t read_only, SparkWeightdMap **out)
{
	SparkWeightdMap *map;
	SparkStatus status = SPARK_STATUS_CAPACITY_EXCEEDED;
	if (out == 0) {
		map_close_fds(epoch_fd, pool_fd);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*out = 0;
	if (map_attach_valid(client, attached) == 0) {
		map_close_fds(epoch_fd, pool_fd);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	map = map_alloc_struct(attached->chunk_count);
	if (map == 0) {
		map_close_fds(epoch_fd, pool_fd);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	map->read_only = read_only != 0u ? 1u : 0u;
	map->client = client;
	map->generation = attached->arena_generation;
	map->chunk_bytes = attached->chunk_bytes;
	map->chunk_count = attached->chunk_count;
	map->span_bytes = map->chunk_bytes * map->chunk_count;
	if (map->handles != 0 && map->owners != 0 && map->mapped != 0)
		status = map_init_device(map);
	if (status == SPARK_STATUS_OK)
		status = map_import_epoch(map, epoch_fd);
	if (status == SPARK_STATUS_OK)
		status = map_import_pool(map, pool_fd);
	map_close_fds(epoch_fd, pool_fd);
	if (status == SPARK_STATUS_OK && map->pool_mapped == 0u)
		status = map_import_slots(map);
	if (status == SPARK_STATUS_OK && map->pool_mapped == 0u &&
		map->slot_count == 0u) {
		fprintf(stderr,
			"WD-MAP-UNSUPPORTED generation=%" PRIu64 ": weightd exported "
			"neither the whole pool nor its slots\n", map->generation);
		status = SPARK_STATUS_UNSUPPORTED;
	}
	if (status != SPARK_STATUS_OK) {
		map->failure = status;
		if (map_free_initial(map) != SPARK_STATUS_OK)
			*out = map;
		SPARK_RETURN(status);
	}
	*out = map;
	return SPARK_STATUS_OK;
}

const void *SparkWeightdMapEpochDevice(const SparkWeightdMap *map)
{
	if (map == 0)
		return 0;
	return map->epoch_device;
}

SparkStatus SparkWeightdMapDestroy(SparkWeightdMap *map)
{
	uint32_t i;
	SparkStatus status = map_context(map);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (map->client_lock_initialized != 0u &&
		pthread_mutex_lock(&map->client_lock) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (i = 0u; i < MAP_LEASE_COUNT; i++) {
		if (map->slots[i].state != MAP_EMPTY) {
			if (map->client_lock_initialized != 0u)
				(void)pthread_mutex_unlock(&map->client_lock);
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
	}
	map->failure = SPARK_STATUS_IO_ERROR;
	if (map->client_lock_initialized != 0u)
		(void)pthread_mutex_unlock(&map->client_lock);
	status = map_free_initial(map);
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus map_drop_slot(SparkWeightdMap *map, uint32_t slot)
{
	uint64_t bit = UINT64_C(1) << slot;
	uint32_t i;
	for (i = 0u; i < map->chunk_count; i++)
		map->owners[i] &= ~bit;
	return SPARK_STATUS_OK;
}

static SparkStatus map_release_locked(SparkWeightdMap *map,
	uint64_t identifier, uint64_t timeout)
{
	SparkWeightdMapSlot *slot;
	SparkWeightdWorkingSetResult result;
	SparkGpuError ready;
	SparkStatus status = map_context(map);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	slot = map_slot(map, identifier);
	if (slot == 0)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if (slot->state == MAP_INFLIGHT)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (slot->state == MAP_RECORDED) {
		ready = SparkGpuEventQuery(slot->event);
		if (ready != SPARK_GPU_SUCCESS) {
			return ready == SPARK_GPU_ERROR_NOT_READY ?
				SPARK_STATUS_BUSY : SPARK_STATUS_IO_ERROR;
		}
	}
	slot->state = MAP_RETIRING;
	status = map_drop_slot(map, (uint32_t)(slot - map->slots));
	if (status != SPARK_STATUS_OK) {
		fprintf(stderr,
			"MAP-RELEASE-SLOT-ERROR id=%" PRIu64 " status=%" PRId32
			" — scoped, map stays usable\n", identifier, (int32_t)status);
		SPARK_RETURN(status);
	}
	status = SparkWeightdClientRelease(map->client, map->generation,
		identifier, &result, timeout);
	if (status != SPARK_STATUS_OK && status != SPARK_STATUS_NOT_FOUND)
		SPARK_RETURN(status);
	slot->identifier = 0u;
	slot->state = MAP_EMPTY;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMapRelease(SparkWeightdMap *map, uint64_t identifier,
	uint64_t timeout)
{
	SparkStatus status;
	if (map == 0 || map->client_lock_initialized == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (pthread_mutex_lock(&map->client_lock) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = map_release_locked(map, identifier, timeout);
	(void)pthread_mutex_unlock(&map->client_lock);
	return status;
}

static SparkStatus map_check_recorded(SparkWeightdMap *map, uint64_t id)
{
	if (pthread_mutex_lock(&map->client_lock) != 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkWeightdMapSlot *slot = map_slot(map, id);
	SparkStatus st = (slot == 0) ? SPARK_STATUS_NOT_FOUND :
		(slot->state != MAP_RECORDED ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_OK);
	(void)pthread_mutex_unlock(&map->client_lock);
	return st;
}

SparkStatus SparkWeightdMapReleaseCompleted(SparkWeightdMap *map,
	uint64_t identifier, uint64_t timeout)
{
	const struct timespec pause = { 0, MAP_COMPLETION_POLL_NS };
	uint64_t started = SparkMonotonicNs(), remaining;
	SparkStatus status = map_context(map);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	if (started == 0u || timeout == 0u || timeout > (UINT64_MAX - started) ||
		map->client_lock_initialized == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = map_check_recorded(map, identifier);
	if (status != SPARK_STATUS_OK) SPARK_FAIL(status);
	uint64_t deadline = started + timeout;
	for (;;) {
		if (map_remaining(deadline, &remaining) != SPARK_STATUS_OK) {
			fprintf(stderr,
				"MAP-RELEASE-WAIT-EXPIRED id=%" PRIu64 " waited_ns=%" PRIu64
				": the GPU work recorded for this lease did not complete; "
				"the lease stays held\n", identifier, SparkMonotonicNs() - started);
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
		if (pthread_mutex_lock(&map->client_lock) != 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = map_release_locked(map, identifier, remaining);
		SparkWeightdMapSlot *slot = map_slot(map, identifier);
		uint32_t held = (slot != 0 && slot->state == MAP_RECORDED) ? 1u : 0u;
		(void)pthread_mutex_unlock(&map->client_lock);
		if (status != SPARK_STATUS_BUSY || held == 0u) SPARK_RETURN(status);
		(void)nanosleep(&pause, 0);
	}
}

static SparkStatus map_bind_chunk(SparkWeightdMap *map, uint32_t slot,
	uint32_t chunk, uint32_t pool_slot)
{
	SparkDeviceAddress address;
	uint64_t bit = UINT64_C(1) << slot;
	if (chunk >= map->chunk_count || pool_slot >= map->slot_count)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (map->mapped[chunk] != 0u && map->chunk_slots[chunk] == pool_slot) {
		map->owners[chunk] |= bit;
		return SPARK_STATUS_OK;
	}
	if (map->owners[chunk] != 0u)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	address = map->base + chunk * map->chunk_bytes;
	if (map->mapped[chunk] != 0u) {
		if (SparkDeviceMemoryUnmap(address, map->chunk_bytes) !=
			SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		map->mapped[chunk] = 0u;
		map->chunk_slots[chunk] = SPARK_WEIGHTD_SLOT_NONE;
	}
	if (SparkDeviceMemoryMap(address, map->chunk_bytes,
		map->slot_handles[pool_slot], 0u, SPARK_WEIGHTD_DEVICE_READ) !=
		SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	map->mapped[chunk] = 1u;
	map->chunk_slots[chunk] = pool_slot;
	map->owners[chunk] = bit;
	return SPARK_STATUS_OK;
}

static SparkStatus map_bind_lease(SparkWeightdMap *map, uint32_t slot,
	uint64_t deadline)
{
	SparkWeightdLeaseSlotBatch batch;
	SparkStatus status;
	uint32_t offset = 0u, total = 0u, i;
	uint64_t timeout;
	do {
		status = map_remaining(deadline, &timeout);
		if (status != SPARK_STATUS_OK)
			SPARK_RETURN(status);
		status = SparkWeightdClientLeaseSlotsBatch(map->client, map->generation,
			map->slots[slot].identifier, offset, &batch, timeout);
		if (status != SPARK_STATUS_OK)
			SPARK_RETURN(status);
		if (batch.status != SPARK_STATUS_OK)
			return batch.status;
		if (offset != 0u && batch.lease_chunk_count != total)
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		for (i = 0u; i < batch.batch_count; i++) {
			status = map_bind_chunk(map, slot, batch.chunk_indices[i],
				batch.slot_indices[i]);
			if (status != SPARK_STATUS_OK)
				SPARK_RETURN(status);
		}
		total = batch.lease_chunk_count;
		offset += batch.batch_count;
	} while (offset < total);
	return map_remaining(deadline, &timeout);
}

static SparkStatus map_import_lease(SparkWeightdMap *map, uint32_t slot,
	uint64_t deadline)
{
	uint64_t timeout;
	if (map->slot_count != 0u)
		return map_bind_lease(map, slot, deadline);
	if (map->pool_mapped == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return map_remaining(deadline, &timeout);
}

static SparkStatus map_lock_client(SparkWeightdMap *map)
{
	uint64_t wait_start = SparkMonotonicNs();
	uint64_t waited;
	if (map->client_lock_initialized == 0u ||
		pthread_mutex_lock(&map->client_lock) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	waited = SparkMonotonicNs() - wait_start;
	if (waited >= UINT64_C(10000000000)) {
		fprintf(stderr,
			"ACQUIRE-STALL mutex-wait %" PRIu64 " ms — another acquire holds "
			"the client; ITS exchange is the hang\n",
			waited / UINT64_C(1000000));
	}
	return SPARK_STATUS_OK;
}

static SparkStatus map_reserve_slot(const SparkWeightdMap *map,
	uint32_t *slot_out)
{
	uint32_t slot;
	if (map->failure != SPARK_STATUS_OK)
		return map->failure;
	for (slot = 0u; slot < MAP_LEASE_COUNT; slot++) {
		if (map->slots[slot].state == MAP_RETIRING)
			SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	for (slot = 0u; slot < MAP_LEASE_COUNT; slot++) {
		if (map->slots[slot].state == MAP_EMPTY) {
			*slot_out = slot;
			return SPARK_STATUS_OK;
		}
	}
	SPARK_FAIL(SPARK_STATUS_BUSY);
}

static SparkStatus map_acquire_exchange(SparkWeightdMap *map,
	const SparkWeightdExpertKey *keys, uint32_t count,
	SparkWeightdWorkingSetResult *result, uint64_t timeout)
{
	uint64_t start = SparkMonotonicNs();
	SparkStatus status = SparkWeightdClientAcquire(map->client,
		map->generation, keys, count, result, timeout);
	uint64_t elapsed = SparkMonotonicNs() - start;
	if (elapsed >= UINT64_C(10000000000)) {
		fprintf(stderr,
			"ACQUIRE-STALL exchange %" PRIu64 " ms — the weightd round-trip "
			"itself hung (server-side lease/load)\n",
			elapsed / UINT64_C(1000000));
	}
	return status;
}

SparkStatus SparkWeightdMapAcquire(SparkWeightdMap *map,
	const SparkWeightdExpertKey *keys, uint32_t count, uint64_t *identifier,
	uint64_t timeout)
{
	SparkWeightdWorkingSetResult result;
	SparkStatus status;
	uint32_t slot = 0u;
	uint64_t now, deadline, remaining;
	if (identifier == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*identifier = 0u;
	status = map_context(map);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (map->failure != SPARK_STATUS_OK) {
		static uint32_t sticky_reported;
		if (sticky_reported == 0u) {
			sticky_reported = 1u;
			fprintf(stderr,
				"MAP-STICKY-FAILURE cached=%" PRId32 " — every acquire "
				"fast-fails until process restart\n", (int32_t)map->failure);
		}
		return map->failure;
	}
	now = SparkMonotonicNs();
	if (now == 0u)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (timeout == 0u)
		timeout = SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS;
	if (timeout > (UINT64_MAX - now))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	deadline = now + timeout;
	status = map_lock_client(map);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	status = map_reserve_slot(map, &slot);
	if (status == SPARK_STATUS_OK)
		status = map_acquire_exchange(map, keys, count, &result, timeout);
	if (status != SPARK_STATUS_OK) {
		(void)pthread_mutex_unlock(&map->client_lock);
		SPARK_RETURN(status);
	}
	map->slots[slot].identifier = result.lease_identifier;
	map->slots[slot].state = MAP_ACQUIRED;
	*identifier = result.lease_identifier;
	status = map_import_lease(map, slot, deadline);
	if (status != SPARK_STATUS_OK) {
		map->slots[slot].state = MAP_RETIRING;
		if (map_remaining(deadline, &remaining) == SPARK_STATUS_OK &&
			map_release_locked(map, *identifier, remaining) == SPARK_STATUS_OK)
			*identifier = 0u;
	}
	(void)pthread_mutex_unlock(&map->client_lock);
	SPARK_RETURN(status);
}

SparkStatus SparkWeightdMapBeginUse(SparkWeightdMap *map, uint64_t identifier,
	void **address)
{
	SparkWeightdMapSlot *slot;
	SparkStatus status;
	if (address == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*address = 0;
	status = map_context(map);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (map->client_lock_initialized == 0u ||
		pthread_mutex_lock(&map->client_lock) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	slot = map_slot(map, identifier);
	if (map->failure != SPARK_STATUS_OK)
		status = map->failure;
	else if (slot == 0)
		status = SPARK_STATUS_NOT_FOUND;
	else if (slot->state != MAP_ACQUIRED)
		status = SPARK_STATUS_BUSY;
	else {
		slot->state = MAP_INFLIGHT;
		*address = (void *)(uintptr_t)map->base;
	}
	(void)pthread_mutex_unlock(&map->client_lock);
	SPARK_RETURN(status);
}

SparkStatus SparkWeightdMapBase(const SparkWeightdMap *map, void **address)
{
	if (map == 0 || address == 0)
		return SPARK_STATUS_INVALID_ARGUMENT;
	*address = 0;
	if (map->base == 0u)
		return SPARK_STATUS_NOT_FOUND;
	*address = (void *)(uintptr_t)map->base;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMapRecordCompletion(SparkWeightdMap *map,
	uint64_t identifier, SparkGpuStream stream)
{
	SparkWeightdMapSlot *slot;
	SparkStatus status = map_context(map);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (map->client_lock_initialized == 0u ||
		pthread_mutex_lock(&map->client_lock) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	slot = map_slot(map, identifier);
	if (slot == 0)
		status = SPARK_STATUS_NOT_FOUND;
	else if (slot->state != MAP_INFLIGHT)
		status = SPARK_STATUS_INVALID_ARGUMENT;
	else if (SparkGpuEventRecord(slot->event, stream) != SPARK_GPU_SUCCESS)
		status = SPARK_STATUS_IO_ERROR;
	else
		slot->state = MAP_RECORDED;
	(void)pthread_mutex_unlock(&map->client_lock);
	SPARK_RETURN(status);
}

SparkStatus SparkWeightdMapResident(SparkWeightdMap *map, uint64_t timeout,
	uint32_t *resident)
{
	SparkWeightdResidency res;
	SparkStatus status;
	if (resident == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*resident = 0u;
	status = map_context(map);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (map->client_lock_initialized == 0u ||
		pthread_mutex_lock(&map->client_lock) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SparkWeightdClientResidency(map->client, map->generation, &res,
		timeout);
	(void)pthread_mutex_unlock(&map->client_lock);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (map->pool_mapped != 0u && map->base != 0u && res.fixed_pool != 0u)
		*resident = (res.group_count != 0u && res.present_count == res.group_count) ? 1u : 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMapPool(const SparkWeightdMap *map,
	const void **address)
{
	if (address == 0)
		return SPARK_STATUS_INVALID_ARGUMENT;
	*address = 0;
	if (map == 0)
		return SPARK_STATUS_INVALID_ARGUMENT;
	if (map->pool_mapped == 0u || map->base == 0u)
		return SPARK_STATUS_UNSUPPORTED;
	*address = (const void *)(uintptr_t)map->base;
	return SPARK_STATUS_OK;
}
