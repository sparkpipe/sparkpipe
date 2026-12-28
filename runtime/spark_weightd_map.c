#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "sparkpipe/spark_weightd_map.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weightd_device.h"
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum {
	MAP_EMPTY,
	MAP_ACQUIRED,
	MAP_INFLIGHT,
	MAP_RECORDED,
	MAP_RETIRING,
	MAP_LEASE_COUNT = 64,
	MAP_INLINE_SLOTS = 8,
	MAP_COMPLETION_POLL_NS = 20000
};

typedef struct {
	uint64_t identifier;
	SparkGpuEvent event;
	uint32_t state;
} SparkWeightdMapSlot;

struct SparkWeightdMap {
	size_t slab_bytes;
	SparkWeightdClient *client;
	pthread_mutex_t client_lock;
	SparkDeviceInstance instance;
	SparkDeviceAddress base;
	uint64_t generation;
	uint64_t span_bytes;
	uint64_t chunk_bytes;
	void *epoch_device;
	void *epoch_handle;
	SparkDeviceMemoryHandle *handles;
	SparkDeviceMemoryHandle *slot_pool;
	SparkDeviceMemoryHandle *slot_handles;
	uint64_t *owners;
	uint32_t *chunk_slot_pool;
	uint32_t *chunk_slots;
	uint8_t *mapped;
	uint32_t chunk_count;
	uint32_t pool_mapped;
	uint32_t read_only;
	uint32_t slot_count;
	int32_t device;
	SparkStatus failure;
	SparkDeviceMemoryHandle inline_slot_handles[MAP_INLINE_SLOTS];
	uint32_t inline_chunk_slots[MAP_INLINE_SLOTS];
	SparkWeightdMapSlot slots[MAP_LEASE_COUNT];
};

static int32_t lock_ok(SparkWeightdMap *m)
{
	return pthread_mutex_lock(&m->client_lock) == 0;
}

static SparkStatus map_remaining(uint64_t deadline, uint64_t *rem)
{
	uint64_t now = SparkMonotonicNs();
	*rem = 0u;
	if (!now)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (now >= deadline)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	*rem = deadline - now;
	return SPARK_STATUS_OK;
}

static SparkStatus map_context(const SparkWeightdMap *m)
{
	SparkDeviceInstance inst = 0u;
	int32_t dev;
	if (!m)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkGpuGetDevice(&dev) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if (SparkDeviceThreadInstance(&inst) != SPARK_STATUS_OK)
		return SPARK_STATUS_TARGET_MISMATCH;
	return dev == m->device && inst == m->instance ?
		SPARK_STATUS_OK : SPARK_STATUS_TARGET_MISMATCH;
}

static SparkWeightdMapSlot *map_slot(SparkWeightdMap *m, uint64_t id)
{
	uint32_t i;
	for (i = 0u; id && i < MAP_LEASE_COUNT; i++)
		if (m->slots[i].state != MAP_EMPTY && m->slots[i].identifier == id)
			return &m->slots[i];
	return 0;
}

static SparkStatus map_unmap_regions(SparkWeightdMap *m)
{
	uint32_t i;
	if (m->epoch_device) {
		if (SparkDeviceMemoryUnmap(m->base + m->span_bytes, m->chunk_bytes) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		m->epoch_device = 0;
	}
	if (m->pool_mapped) {
		if (SparkDeviceMemoryUnmap(m->base, m->span_bytes) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		m->pool_mapped = 0u;
		memset(m->mapped, 0, m->chunk_count);
	}
	for (i = 0u; m->mapped && i < m->chunk_count; i++) {
		if (!m->mapped[i])
			continue;
		if (SparkDeviceMemoryUnmap(m->base + i * m->chunk_bytes, m->chunk_bytes) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		m->mapped[i] = 0u;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus release_handles(SparkDeviceMemoryHandle *h, uint32_t n, uint32_t dedup)
{
	uint32_t i, j;
	for (i = 0u; h && i < n; i++) {
		SparkDeviceMemoryHandle cur = h[i];
		if (!cur)
			continue;
		if (SparkDeviceMemoryRelease(cur) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		for (j = i; dedup && j < n; j++)
			if (h[j] == cur)
				h[j] = 0u;
		h[i] = 0u;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus map_release_handles(SparkWeightdMap *m)
{
	SparkStatus st;
	if (m->epoch_handle) {
		if (SparkDeviceMemoryRelease(SparkWeightdMemoryOf(m->epoch_handle)) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		m->epoch_handle = 0;
	}
	st = release_handles(m->handles, m->chunk_count, 1u);
	return st != SPARK_STATUS_OK ? st : release_handles(m->slot_handles, m->slot_count, 0u);
}

static SparkStatus map_free_initial(SparkWeightdMap *m)
{
	uint32_t i;
	SparkStatus st = map_unmap_regions(m);
	if (st != SPARK_STATUS_OK)
		SPARK_FAIL(st);
	st = map_release_handles(m);
	if (st != SPARK_STATUS_OK)
		SPARK_FAIL(st);
	if (m->base) {
		if (SparkDeviceAddressRelease(m->base, m->span_bytes + m->chunk_bytes) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		m->base = 0u;
	}
	for (i = 0u; i < MAP_LEASE_COUNT; i++) {
		if (!m->slots[i].event)
			continue;
		if (SparkGpuEventDestroy(m->slots[i].event) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		m->slots[i].event = 0;
	}
	pthread_mutex_destroy(&m->client_lock);
	munmap(m, m->slab_bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus map_init_device(SparkWeightdMap *m)
{
	uint64_t gran = 0u;
	uint32_t i;
	if (SparkWeightdDeviceOpen() != SPARK_STATUS_OK ||
		SparkGpuGetDevice(&m->device) != SPARK_GPU_SUCCESS ||
		SparkDeviceThreadInstance(&m->instance) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for (i = 0u; i < MAP_LEASE_COUNT; i++)
		if (SparkGpuEventCreateWithFlags(&m->slots[i].event,
			SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_MINIMUM, &gran) != SPARK_STATUS_OK ||
		!gran || m->chunk_bytes % gran)
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if (m->chunk_bytes > UINT64_MAX - m->span_bytes)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SparkDeviceAddressReserve(&m->base, m->span_bytes + m->chunk_bytes, "weightd map") ==
		SPARK_STATUS_OK ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
}

static SparkStatus map_alloc_slots(SparkWeightdMap *m, uint32_t slot_count)
{
	uint32_t i;
	if (m->slot_handles)
		return SPARK_STATUS_OK;
	if (m->slot_pool && slot_count <= m->chunk_count) {
		m->slot_handles = m->slot_pool;
		m->chunk_slots = m->chunk_slot_pool;
	} else if (slot_count <= MAP_INLINE_SLOTS && m->chunk_count <= MAP_INLINE_SLOTS) {
		m->slot_handles = m->inline_slot_handles;
		m->chunk_slots = m->inline_chunk_slots;
	} else
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	m->slot_count = slot_count;
	for (i = 0u; i < m->chunk_count; i++)
		m->chunk_slots[i] = SPARK_WEIGHTD_SLOT_NONE;
	return SPARK_STATUS_OK;
}

static int32_t slot_batch_header_ok(const SparkWeightdMap *m,
	const SparkWeightdSlotBatch *b)
{
	if (b->chunk_bytes != m->chunk_bytes || b->slot_count > m->chunk_count)
		return 0;
	return !m->slot_count || b->slot_count == m->slot_count;
}

static SparkStatus slot_batch_prepare(SparkWeightdMap *m,
	const SparkWeightdSlotBatch *b, uint32_t off)
{
	SparkStatus st;
	if (b->status != SPARK_STATUS_OK)
		return b->status;
	if (!b->slot_count && !off)
		return b->batch_count ? SPARK_STATUS_SCHEMA_ERROR : SPARK_STATUS_OK;
	st = slot_batch_header_ok(m, b) ?
		map_alloc_slots(m, b->slot_count) : SPARK_STATUS_SCHEMA_ERROR;
	if (st != SPARK_STATUS_OK)
		return st;
	if (!b->batch_count || b->batch_count > SPARK_WEIGHTD_EXPORT_BATCH_MAX)
		return SPARK_STATUS_SCHEMA_ERROR;
	return off < m->slot_count && b->batch_count <= m->slot_count - off ?
		SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}

static SparkStatus import_slot_fds(SparkWeightdMap *m, const SparkWeightdSlotBatch *b,
	uint32_t off, SparkStatus st)
{
	uint32_t n = b->batch_count <= SPARK_WEIGHTD_EXPORT_BATCH_MAX ?
		b->batch_count : SPARK_WEIGHTD_EXPORT_BATCH_MAX;
	for (uint32_t i = 0u; i < n; i++) {
		if (st == SPARK_STATUS_OK && m->slot_handles && SparkDeviceMemoryImport(
			&m->slot_handles[off + i], b->fds[i], "weightd map slot") != SPARK_STATUS_OK)
			st = SPARK_STATUS_IO_ERROR;
		if (b->fds[i] >= 0)
			close(b->fds[i]);
	}
	return st;
}

static SparkStatus map_import_slots(SparkWeightdMap *m)
{
	SparkWeightdSlotBatch b;
	SparkStatus st;
	uint32_t off = 0u;
	do {
		st = SparkWeightdClientSlotExportBatch(m->client, m->generation, off, &b,
			SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		st = import_slot_fds(m, &b, off, slot_batch_prepare(m, &b, off));
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		if (!m->slot_count)
			return SPARK_STATUS_OK;
		off += b.batch_count;
	} while (off < m->slot_count);
	fprintf(stderr, "WD-MAP-SLOTS slots=%u chunk_bytes=%" PRIu64
		" — chunk mappings persist across leases and change only when weightd moves a chunk\n",
		m->slot_count, m->chunk_bytes);
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMapCreate(SparkWeightdClient *client,
	const SparkWeightdLazyAttachResult *attached, int32_t epoch_fd, int32_t pool_fd,
	SparkWeightdMap **out)
{
	return SparkWeightdMapCreateAccess(client, attached, epoch_fd, pool_fd, 0u, out);
}

uint32_t SparkWeightdMapReadOnly(const SparkWeightdMap *m)
{
	return m ? m->read_only : 0u;
}

static void map_close_fds(int32_t epoch_fd, int32_t pool_fd)
{
	if (epoch_fd >= 0)
		close(epoch_fd);
	if (pool_fd >= 0)
		close(pool_fd);
}

static int32_t map_attach_ok(const SparkWeightdClient *c, const SparkWeightdLazyAttachResult *a)
{
	if (!c || !a || a->status != SPARK_STATUS_OK || !a->arena_generation)
		return 0;
	if (!a->arena_bytes || !a->chunk_bytes || !a->chunk_count ||
		a->chunk_count > SPARK_WEIGHTD_MAP_CHUNK_COUNT_MAX)
		return 0;
	return a->chunk_bytes <= (UINT64_MAX - a->chunk_bytes) / a->chunk_count &&
		a->chunk_bytes <= (SIZE_MAX - a->chunk_bytes) / a->chunk_count &&
		(a->arena_bytes - 1u) / a->chunk_bytes + 1u == a->chunk_count;
}

static SparkWeightdMap *map_alloc_struct(uint32_t n)
{
	SparkWeightdMap *m;
	size_t stride = sizeof(*m->owners) + 2u * sizeof(*m->handles) + sizeof(*m->chunk_slots) + 1u;
	size_t bytes = (sizeof(*m) + (size_t)n * stride + 4095u) & ~(size_t)4095u;
	m = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (m == MAP_FAILED)
		return 0;
	if (pthread_mutex_init(&m->client_lock, 0) != 0) {
		munmap(m, bytes);
		return 0;
	}
	m->slab_bytes = bytes;
	m->owners = (uint64_t *)(m + 1);
	m->handles = (SparkDeviceMemoryHandle *)(m->owners + n);
	m->slot_pool = m->handles + n;
	m->chunk_slot_pool = (uint32_t *)(m->slot_pool + n);
	m->mapped = (uint8_t *)(m->chunk_slot_pool + n);
	return m;
}

static SparkStatus map_import_epoch(SparkWeightdMap *m, int32_t fd)
{
	SparkDeviceMemoryHandle ep = 0u;
	if (fd < 0)
		return SPARK_STATUS_OK;
	if (SparkDeviceMemoryImport(&ep, fd, "weightd map epoch") != SPARK_STATUS_OK)
		return SPARK_STATUS_IO_ERROR;
	m->epoch_handle = (void *)(uintptr_t)ep;
	if (SparkDeviceMemoryMap(m->base + m->span_bytes, m->chunk_bytes, ep, 0u,
		SPARK_WEIGHTD_DEVICE_READ) != SPARK_STATUS_OK)
		return SPARK_STATUS_IO_ERROR;
	m->epoch_device = (void *)(uintptr_t)(m->base + m->span_bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus map_import_pool(SparkWeightdMap *m, int32_t fd)
{
	uint32_t i, acc = m->read_only ? SPARK_WEIGHTD_DEVICE_READ : SPARK_WEIGHTD_DEVICE_READ_WRITE;
	if (fd < 0)
		return SPARK_STATUS_OK;
	if (SparkDeviceMemoryImport(&m->handles[0], fd, "weightd map pool") != SPARK_STATUS_OK ||
		SparkDeviceMemoryMap(m->base, m->span_bytes, m->handles[0], 0u, acc) != SPARK_STATUS_OK) {
		fprintf(stderr, "WD-MAP-POOL-IMPORT-FAIL chunk_count=%u span=%" PRIu64 "\n",
			m->chunk_count, m->span_bytes);
		return SPARK_STATUS_IO_ERROR;
	}
	m->pool_mapped = 1u;
	for (i = 0u; i < m->chunk_count; i++) {
		m->handles[i] = m->handles[0];
		m->mapped[i] = 1u;
	}
	fprintf(stderr, "WD-MAP-POOL-BULK chunks=%u span=%" PRIu64
		" access=%s — all chunks mapped in ONE import\n",
		m->chunk_count, m->span_bytes, m->read_only ? "read-only" : "read-write");
	return SPARK_STATUS_OK;
}

static SparkStatus map_populate(SparkWeightdMap *m, const SparkWeightdMapConfig *c)
{
	SparkStatus st = map_init_device(m);
	if (st == SPARK_STATUS_OK)
		st = map_import_epoch(m, c->epoch_fd);
	if (st == SPARK_STATUS_OK)
		st = map_import_pool(m, c->pool_fd);
	map_close_fds(c->epoch_fd, c->pool_fd);
	if (st == SPARK_STATUS_OK && !m->pool_mapped)
		st = map_import_slots(m);
	if (st == SPARK_STATUS_OK && !m->pool_mapped && !m->slot_count) {
		fprintf(stderr, "WD-MAP-UNSUPPORTED generation=%" PRIu64
			": weightd exported neither the whole pool nor its slots\n", m->generation);
		st = SPARK_STATUS_UNSUPPORTED;
	}
	return st;
}

SparkStatus SparkWeightdMapOpen(SparkWeightdClient *client,
	const SparkWeightdMapConfig *c, SparkWeightdMap **out)
{
	SparkWeightdMap *m;
	SparkStatus st;
	if (!c || !out || !map_attach_ok(client, c->attached)) {
		if (c)
			map_close_fds(c->epoch_fd, c->pool_fd);
		if (out)
			*out = 0;
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*out = 0;
	m = map_alloc_struct(c->attached->chunk_count);
	if (!m) {
		map_close_fds(c->epoch_fd, c->pool_fd);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	m->read_only = c->read_only != 0u;
	m->client = client;
	m->generation = c->attached->arena_generation;
	m->chunk_bytes = c->attached->chunk_bytes;
	m->chunk_count = c->attached->chunk_count;
	m->span_bytes = m->chunk_bytes * m->chunk_count;
	st = map_populate(m, c);
	if (st != SPARK_STATUS_OK) {
		m->failure = st;
		(void)map_free_initial(m);
		SPARK_RETURN(st);
	}
	*out = m;
	return SPARK_STATUS_OK;
}

const void *SparkWeightdMapEpochDevice(const SparkWeightdMap *m)
{
	return m ? m->epoch_device : 0;
}

SparkStatus SparkWeightdMapDestroy(SparkWeightdMap *m)
{
	uint32_t i;
	SparkStatus st = map_context(m);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (!lock_ok(m))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (i = 0u; i < MAP_LEASE_COUNT; i++)
		if (m->slots[i].state != MAP_EMPTY) {
			pthread_mutex_unlock(&m->client_lock);
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
	m->failure = SPARK_STATUS_IO_ERROR;
	pthread_mutex_unlock(&m->client_lock);
	if (map_free_initial(m) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static void map_drop_slot(SparkWeightdMap *m, uint32_t slot)
{
	uint64_t mask = ~(UINT64_C(1) << slot);
	uint32_t i;
	for (i = 0u; i < m->chunk_count; i++)
		m->owners[i] &= mask;
}

static SparkStatus map_release_locked(SparkWeightdMap *m, uint64_t id, uint64_t timeout)
{
	SparkWeightdMapSlot *s;
	SparkWeightdWorkingSetResult res;
	SparkGpuError ready;
	SparkStatus st = map_context(m);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	s = map_slot(m, id);
	if (!s)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if (s->state == MAP_INFLIGHT)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (s->state == MAP_RECORDED) {
		ready = SparkGpuEventQuery(s->event);
		if (ready != SPARK_GPU_SUCCESS)
			return ready == SPARK_GPU_ERROR_NOT_READY ? SPARK_STATUS_BUSY : SPARK_STATUS_IO_ERROR;
	}
	st = SparkWeightdClientRelease(m->client, m->generation, id, &res, timeout);
	if (st != SPARK_STATUS_OK && st != SPARK_STATUS_NOT_FOUND)
		SPARK_RETURN(st);
	s->state = MAP_RETIRING;
	map_drop_slot(m, (uint32_t)(s - m->slots));
	s->identifier = 0u;
	s->state = MAP_EMPTY;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMapRelease(SparkWeightdMap *m, uint64_t id, uint64_t timeout)
{
	SparkStatus st;
	if (!m)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!lock_ok(m))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = map_release_locked(m, id, timeout);
	pthread_mutex_unlock(&m->client_lock);
	return st;
}

static SparkStatus check_recorded(SparkWeightdMap *m, uint64_t id)
{
	SparkWeightdMapSlot *s;
	SparkStatus st = SPARK_STATUS_OK;
	if (!lock_ok(m))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s = map_slot(m, id);
	st = !s ? SPARK_STATUS_NOT_FOUND :
		s->state != MAP_RECORDED ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_OK;
	pthread_mutex_unlock(&m->client_lock);
	return st;
}

static SparkStatus poll_recorded(SparkWeightdMap *m, uint64_t id, uint64_t rem, uint32_t *retry)
{
	SparkWeightdMapSlot *s;
	SparkStatus st;
	*retry = 0u;
	if (!lock_ok(m))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = map_release_locked(m, id, rem);
	s = map_slot(m, id);
	*retry = st == SPARK_STATUS_BUSY && s && s->state == MAP_RECORDED;
	pthread_mutex_unlock(&m->client_lock);
	return st;
}

SparkStatus SparkWeightdMapReleaseCompleted(SparkWeightdMap *m, uint64_t id, uint64_t timeout)
{
	const struct timespec pause = { 0, MAP_COMPLETION_POLL_NS };
	uint64_t start = SparkMonotonicNs(), deadline, rem;
	SparkStatus st = map_context(m);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (!start || !timeout || timeout > UINT64_MAX - start)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = check_recorded(m, id);
	if (st != SPARK_STATUS_OK)
		SPARK_FAIL(st);
	deadline = start + timeout;
	for (;;) {
		uint32_t retry = 0u;
		if (map_remaining(deadline, &rem) != SPARK_STATUS_OK) {
			fprintf(stderr, "MAP-RELEASE-WAIT-EXPIRED id=%" PRIu64 " waited_ns=%" PRIu64
				": the GPU work recorded for this lease did not complete; the lease stays held\n",
				id, SparkMonotonicNs() - start);
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
		st = poll_recorded(m, id, rem, &retry);
		if (!retry)
			SPARK_RETURN(st);
		nanosleep(&pause, 0);
	}
}

static SparkStatus map_bind_chunk(SparkWeightdMap *m, uint32_t slot, uint32_t ch, uint32_t ps)
{
	SparkDeviceAddress addr;
	uint64_t bit = UINT64_C(1) << slot;
	if (ch >= m->chunk_count || ps >= m->slot_count)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (m->mapped[ch] && m->chunk_slots[ch] == ps) {
		m->owners[ch] |= bit;
		return SPARK_STATUS_OK;
	}
	if (m->owners[ch])
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	addr = m->base + ch * m->chunk_bytes;
	if (m->mapped[ch]) {
		if (SparkDeviceMemoryUnmap(addr, m->chunk_bytes) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		m->mapped[ch] = 0u;
		m->chunk_slots[ch] = SPARK_WEIGHTD_SLOT_NONE;
	}
	if (SparkDeviceMemoryMap(addr, m->chunk_bytes, m->slot_handles[ps], 0u,
		SPARK_WEIGHTD_DEVICE_READ) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	m->mapped[ch] = 1u;
	m->chunk_slots[ch] = ps;
	m->owners[ch] = bit;
	return SPARK_STATUS_OK;
}

static SparkStatus map_bind_lease(SparkWeightdMap *m, uint32_t slot, uint64_t deadline)
{
	SparkWeightdLeaseSlotBatch b;
	SparkStatus st;
	uint32_t off = 0u, total = 0u, i;
	uint64_t rem;
	do {
		st = map_remaining(deadline, &rem);
		if (st == SPARK_STATUS_OK)
			st = SparkWeightdClientLeaseSlotsBatch(m->client, m->generation,
				m->slots[slot].identifier, off, &b, rem);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		if (b.status != SPARK_STATUS_OK)
			return b.status;
		if (off && b.lease_chunk_count != total)
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		for (i = 0u; i < b.batch_count; i++) {
			st = map_bind_chunk(m, slot, b.chunk_indices[i], b.slot_indices[i]);
			if (st != SPARK_STATUS_OK)
				SPARK_RETURN(st);
		}
		total = b.lease_chunk_count;
		off += b.batch_count;
	} while (off < total);
	return map_remaining(deadline, &rem);
}

static SparkStatus map_import_lease(SparkWeightdMap *m, uint32_t slot, uint64_t deadline)
{
	uint64_t rem;
	if (m->slot_count)
		return map_bind_lease(m, slot, deadline);
	if (!m->pool_mapped)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return map_remaining(deadline, &rem);
}

static SparkStatus map_lock_client(SparkWeightdMap *m)
{
	uint64_t t0 = SparkMonotonicNs(), w;
	if (!lock_ok(m))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	w = SparkMonotonicNs() - t0;
	if (w >= UINT64_C(10000000000))
		fprintf(stderr, "ACQUIRE-STALL mutex-wait %" PRIu64
			" ms — another acquire holds the client; ITS exchange is the hang\n",
			w / UINT64_C(1000000));
	return SPARK_STATUS_OK;
}

static SparkStatus map_reserve_slot(const SparkWeightdMap *m, uint32_t *out)
{
	uint32_t i;
	if (m->failure != SPARK_STATUS_OK)
		return m->failure;
	for (i = 0u; i < MAP_LEASE_COUNT; i++)
		if (m->slots[i].state == MAP_RETIRING)
			SPARK_FAIL(SPARK_STATUS_BUSY);
	for (i = 0u; i < MAP_LEASE_COUNT; i++)
		if (m->slots[i].state == MAP_EMPTY) {
			*out = i;
			return SPARK_STATUS_OK;
		}
	SPARK_FAIL(SPARK_STATUS_BUSY);
}

static SparkStatus map_exchange(SparkWeightdMap *m, const SparkWeightdExpertKey *keys,
	uint32_t count, SparkWeightdWorkingSetResult *res, uint64_t timeout)
{
	uint64_t t0 = SparkMonotonicNs(), dt;
	SparkStatus st = SparkWeightdClientAcquire(m->client, m->generation, keys, count, res, timeout);
	dt = SparkMonotonicNs() - t0;
	if (dt >= UINT64_C(10000000000))
		fprintf(stderr, "ACQUIRE-STALL exchange %" PRIu64
			" ms — the weightd round-trip itself hung (server-side lease/load)\n",
			dt / UINT64_C(1000000));
	return st;
}

static SparkStatus sticky_fail(SparkStatus failure)
{
	static uint32_t reported;
	if (!reported) {
		reported = 1u;
		fprintf(stderr, "MAP-STICKY-FAILURE cached=%" PRId32
			" — every acquire fast-fails until process restart\n", (int32_t)failure);
	}
	return failure;
}

static SparkStatus acquire_deadline(uint64_t *timeout, uint64_t *deadline)
{
	uint64_t now = SparkMonotonicNs();
	if (!now)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (!*timeout)
		*timeout = SPARK_WEIGHTD_CLIENT_TIMEOUT_DEFAULT_NS;
	if (*timeout > UINT64_MAX - now)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*deadline = now + *timeout;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMapAcquire(SparkWeightdMap *m,
	const SparkWeightdExpertKey *keys, uint32_t count, uint64_t *id, uint64_t timeout)
{
	SparkWeightdWorkingSetResult res;
	SparkStatus st;
	uint32_t slot = 0u;
	uint64_t dl = 0u, rem;
	if (!id)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*id = 0u;
	st = map_context(m);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (m->failure != SPARK_STATUS_OK)
		return sticky_fail(m->failure);
	st = acquire_deadline(&timeout, &dl);
	if (st == SPARK_STATUS_OK)
		st = map_lock_client(m);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	st = map_reserve_slot(m, &slot);
	if (st == SPARK_STATUS_OK)
		st = map_exchange(m, keys, count, &res, timeout);
	if (st == SPARK_STATUS_OK) {
		m->slots[slot].identifier = *id = res.lease_identifier;
		m->slots[slot].state = MAP_ACQUIRED;
		st = map_import_lease(m, slot, dl);
		if (st != SPARK_STATUS_OK) {
			m->slots[slot].state = MAP_RETIRING;
			if (map_remaining(dl, &rem) == SPARK_STATUS_OK &&
				map_release_locked(m, *id, rem) == SPARK_STATUS_OK)
				*id = 0u;
		}
	}
	pthread_mutex_unlock(&m->client_lock);
	SPARK_RETURN(st);
}

SparkStatus SparkWeightdMapBeginUse(SparkWeightdMap *m, uint64_t id, void **addr)
{
	SparkWeightdMapSlot *s;
	SparkStatus st;
	if (!addr)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*addr = 0;
	st = map_context(m);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (!lock_ok(m))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s = map_slot(m, id);
	if (m->failure != SPARK_STATUS_OK)
		st = m->failure;
	else if (!s)
		st = SPARK_STATUS_NOT_FOUND;
	else if (s->state != MAP_ACQUIRED)
		st = SPARK_STATUS_BUSY;
	else {
		s->state = MAP_INFLIGHT;
		*addr = (void *)(uintptr_t)m->base;
	}
	pthread_mutex_unlock(&m->client_lock);
	SPARK_RETURN(st);
}

SparkStatus SparkWeightdMapBase(const SparkWeightdMap *m, void **addr)
{
	if (!m || !addr)
		return SPARK_STATUS_INVALID_ARGUMENT;
	*addr = (void *)(uintptr_t)m->base;
	return m->base ? SPARK_STATUS_OK : SPARK_STATUS_NOT_FOUND;
}

SparkStatus SparkWeightdMapRecordCompletion(SparkWeightdMap *m, uint64_t id, SparkGpuStream stream)
{
	SparkWeightdMapSlot *s;
	SparkStatus st = map_context(m);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (!lock_ok(m))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s = map_slot(m, id);
	if (!s)
		st = SPARK_STATUS_NOT_FOUND;
	else if (s->state != MAP_INFLIGHT)
		st = SPARK_STATUS_INVALID_ARGUMENT;
	else if (SparkGpuEventRecord(s->event, stream) != SPARK_GPU_SUCCESS)
		st = SPARK_STATUS_IO_ERROR;
	else
		s->state = MAP_RECORDED;
	pthread_mutex_unlock(&m->client_lock);
	SPARK_RETURN(st);
}

SparkStatus SparkWeightdMapResident(SparkWeightdMap *m, uint64_t timeout, uint32_t *res_out)
{
	SparkWeightdResidency r;
	SparkStatus st;
	if (!res_out)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*res_out = 0u;
	st = map_context(m);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (!lock_ok(m))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = SparkWeightdClientResidency(m->client, m->generation, &r, timeout);
	pthread_mutex_unlock(&m->client_lock);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (m->pool_mapped && m->base && r.fixed_pool)
		*res_out = r.group_count && r.present_count == r.group_count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdMapPool(const SparkWeightdMap *m, const void **addr)
{
	if (!addr)
		return SPARK_STATUS_INVALID_ARGUMENT;
	*addr = 0;
	if (!m)
		return SPARK_STATUS_INVALID_ARGUMENT;
	if (!m->pool_mapped || !m->base)
		return SPARK_STATUS_UNSUPPORTED;
	*addr = (const void *)(uintptr_t)m->base;
	return SPARK_STATUS_OK;
}
