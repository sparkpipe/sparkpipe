#include <errno.h>
#include <fcntl.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#endif
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_clock.h"
#include "runtime/device/device_backend.h"


#define HOST_CONSTANT_BYTES 4096u
#define HOST_INSTANCE 1u
#define HOST_REC_GRAN (2ull << 20)
#define HOST_MEM_SLOTS 16384u
#define HOST_RANGE_CAP 8192u
#define HOST_ALLOC_SLOTS 16384u
#define HOST_OP_SLOTS 32768u
#define HOST_QUEUE_SLOTS 512u
#define HOST_EVENT_SLOTS 4096u
#define HOST_MEM_LIVE (1ull << 31u)
#define HOST_MEM_BUSY (1ull << 30u)
#define HOST_MEM_PINS ((1ull << 30u) - 1ull)
#define HOST_WAIT_CAP_NS 3153600000000000000ull
#define HOST_NS_PER_SEC 1000000000ull

typedef struct HostAllocation {
	_Atomic uint32_t used;
	uint8_t *data;
	void *mapping, *reservation;
	uint64_t mapping_bytes, reservation_bytes;
} HostAllocation;

typedef enum HostOperationKind {
	HOST_OP_COPY = 1,
	HOST_OP_FILL = 2,
	HOST_OP_CALLBACK = 3,
	HOST_OP_RECORD = 4,
	HOST_OP_WAIT = 5
} HostOperationKind;

typedef struct HostEvent {
	_Atomic uint32_t used;
	_Atomic uint32_t inflight;
	_Atomic uint32_t wake_seq;
	_Atomic uint64_t recorded;
	_Atomic uint64_t completed;
	_Atomic uint64_t timestamp_ns;
} HostEvent;

typedef struct HostOperation {
	_Atomic uint32_t used;
	HostOperationKind kind;
	uint8_t value;
	uint64_t sequence;
	uint64_t bytes;
	uint64_t generation;
	uint8_t *destination;
	const uint8_t *source;
	SparkDeviceHostFunction function;
	void *context;
	HostEvent *event;
	_Atomic(struct HostOperation *) next;
} HostOperation;

typedef struct HostQueue {
	_Atomic uint32_t used;
	_Atomic uint32_t stop;
	_Atomic uint32_t wake_seq;
	_Atomic uint32_t done_seq;
	_Atomic uint64_t completed;
	pthread_t thread;
	HostOperation stub;
	HostOperation *head;
	_Atomic(HostOperation *) tail;
} HostQueue;

typedef struct HostRange {
	uint64_t base, bytes;
	uint32_t writable;
} HostRange;

typedef struct HostRanges {
	HostRange *ranges;
	uint32_t count, capacity;
} HostRanges;

typedef struct HostMemSlot {
	_Atomic uint64_t state;
	int32_t fd;
	uint64_t bytes;
} HostMemSlot;

static _Atomic uint64_t host_page_bytes = 4096u;
static _Atomic uint32_t host_va_gate;
static _Atomic uint32_t host_shared_serial;
static _Atomic uint32_t host_mem_cursor;
static _Atomic uint32_t host_alloc_cursor;
static _Atomic uint32_t host_op_cursor;
static _Atomic uint32_t host_queue_cursor;
static _Atomic uint32_t host_event_cursor;

static HostRange host_res_storage[HOST_RANGE_CAP];
static HostRange host_map_storage[HOST_RANGE_CAP];
static HostRanges host_reservations = {host_res_storage, 0u, HOST_RANGE_CAP};
static HostRanges host_mappings = {host_map_storage, 0u, HOST_RANGE_CAP};
static HostMemSlot host_mem[HOST_MEM_SLOTS];
static HostAllocation host_alloc_pool[HOST_ALLOC_SLOTS];
static HostOperation host_op_pool[HOST_OP_SLOTS];
static HostQueue host_queue_pool[HOST_QUEUE_SLOTS];
static HostEvent host_event_pool[HOST_EVENT_SLOTS];

static SparkStatus HostBad(const char *op, const char *own, int32_t err, const char *msg)
{
	return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, op, own, err, msg);
}

static SparkStatus HostOom(const char *op, const char *own)
{
	return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, op, own, ENOMEM, "out of host memory");
}

static SparkStatus HostUnsup(const char *op, const char *own, const char *msg)
{
	return SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED, op, own, 0, msg);
}

static void HostFutexWake(_Atomic uint32_t *word)
{
#ifdef __linux__
	(void)syscall(SYS_futex, (uint32_t *)word, FUTEX_WAKE_PRIVATE, INT32_MAX, 0, 0, 0);
#else
	(void)word;
#endif
}

static void HostFutexWait(_Atomic uint32_t *word, uint32_t expected, uint64_t remain_ns)
{
#ifdef __linux__
	struct timespec ts;
	const struct timespec *tp = 0;
	if (remain_ns != SPARK_DEVICE_WAIT_FOREVER) {
		const uint64_t capped = remain_ns > HOST_WAIT_CAP_NS ? HOST_WAIT_CAP_NS : remain_ns;
		const int64_t nsec = (int64_t)(capped % HOST_NS_PER_SEC);
		ts.tv_sec = (time_t)(capped / HOST_NS_PER_SEC);
		ts.tv_nsec = nsec;
		tp = &ts;
	}
	(void)syscall(SYS_futex, (uint32_t *)word, FUTEX_WAIT_PRIVATE, expected, tp, 0, 0);
#else
	if (atomic_load_explicit(word, memory_order_acquire) == expected) {
		const uint64_t slp = remain_ns < 50000ull ? remain_ns : 50000ull;
		struct timespec ts = {0, (int64_t)(slp != 0u ? slp : 1000ull)};
		(void)nanosleep(&ts, 0);
	}
#endif
}

static void HostVaLock(void)
{
	uint32_t expect = 0u;
	if (atomic_compare_exchange_strong_explicit(
			&host_va_gate, &expect, 1u, memory_order_acquire, memory_order_relaxed))
		return;
	for (;;) {
		if (expect == 2u || atomic_compare_exchange_strong_explicit(
				&host_va_gate, &expect, 2u, memory_order_relaxed, memory_order_relaxed))
			HostFutexWait(&host_va_gate, 2u, SPARK_DEVICE_WAIT_FOREVER);
		expect = 0u;
		if (atomic_compare_exchange_strong_explicit(
				&host_va_gate, &expect, 2u, memory_order_acquire, memory_order_relaxed))
			return;
	}
}

static void HostVaUnlock(void)
{
	if (atomic_exchange_explicit(&host_va_gate, 0u, memory_order_release) == 2u)
		HostFutexWake(&host_va_gate);
}

static SparkStatus HostWaitCounter(
	const _Atomic uint64_t *counter, _Atomic uint32_t *wake_seq,
	const _Atomic uint64_t *goal_ptr, uint64_t timeout_ns)
{
	if (atomic_load_explicit(counter, memory_order_acquire) >=
			atomic_load_explicit(goal_ptr, memory_order_acquire))
		return SPARK_STATUS_OK;
	if (timeout_ns == 0u)
		return SPARK_STATUS_PENDING;
	const uint64_t start = SparkMonotonicNs();
	const uint64_t dl = timeout_ns <= UINT64_MAX - start ? start + timeout_ns : UINT64_MAX;
	for (;;) {
		const uint32_t seq = atomic_load_explicit(wake_seq, memory_order_acquire);
		if (atomic_load_explicit(counter, memory_order_acquire) >=
				atomic_load_explicit(goal_ptr, memory_order_acquire))
			return SPARK_STATUS_OK;
		uint64_t rem = SPARK_DEVICE_WAIT_FOREVER;
		if (timeout_ns != SPARK_DEVICE_WAIT_FOREVER) {
			const uint64_t now = SparkMonotonicNs();
			if (now >= dl)
				return SPARK_STATUS_PENDING;
			rem = dl - now;
		}
		HostFutexWait(wake_seq, seq, rem);
	}
}

static uint64_t HostPageBytes(void)
{
	const uint64_t p = atomic_load_explicit(&host_page_bytes, memory_order_relaxed);
	return p != 0u ? p : 4096u;
}

static uint64_t HostRound(uint64_t bytes)
{
	const uint64_t p = HostPageBytes();
	return bytes == 0u || bytes > (uint64_t)SIZE_MAX - (p - 1u) ? 0u : (bytes + p - 1u) / p * p;
}

static uint32_t HostAligned(uint64_t value)
{
	return value % HostPageBytes() == 0u ? 1u : 0u;
}

SparkStatus SparkDeviceBackendInitialize(
	const SparkDeviceConfiguration *cfg, SparkDeviceProperties *props)
{
	const int64_t page = (int64_t)sysconf(_SC_PAGESIZE);
	const int64_t cpus = (int64_t)sysconf(_SC_NPROCESSORS_ONLN);
	const int64_t pages = (int64_t)sysconf(_SC_PHYS_PAGES);
	const uint64_t p = page > 0 ? (uint64_t)page : 4096u;
	const uint64_t phys_bytes = pages > 0 ? (uint64_t)pages * p : 0u;
	if (cfg->ordinal != 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_NOT_FOUND, "initialize", "", 0, "the host backend has one device, ordinal 0");
	atomic_store_explicit(&host_page_bytes, p, memory_order_relaxed);
	snprintf(props->backend, sizeof(props->backend), "%s", "host");
	snprintf(props->target, sizeof(props->target), "%s", "host");
	snprintf(props->name, sizeof(props->name), "%s", "host queues");
	props->page_bytes = (uint32_t)p;
	props->compute_units = cpus > 0 ? (uint32_t)cpus : 1u;
	props->simd_width = 32u;
	props->memory_budget_bytes = cfg->memory_budget_bytes != 0u ? cfg->memory_budget_bytes : phys_bytes;
	props->max_buffer_bytes = 1ull << 44;
	props->properties = SPARK_DEVICE_PROPERTY_PROGRAMS;
	props->max_constant_bytes = HOST_CONSTANT_BYTES;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendShutdown(void)
{
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendThreadInstance(SparkDeviceInstance *instance)
{
	*instance = HOST_INSTANCE;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendThreadBind(SparkDeviceInstance instance)
{
	return instance == HOST_INSTANCE ? SPARK_STATUS_OK
		: HostBad("thread_bind", "", 0, "not the instance this device layer returned");
}

static uint32_t HostRangeContains(const HostRange *r, uint64_t base, uint64_t bytes)
{
	return base >= r->base && bytes <= r->bytes && base - r->base <= r->bytes - bytes ? 1u : 0u;
}

static int32_t HostRangeAt(const HostRanges *ranges, uint64_t base, uint64_t bytes, uint32_t exact)
{
	for (uint32_t i = 0u; i < ranges->count; i++) {
		const HostRange *r = &ranges->ranges[i];
		const uint32_t hit = exact != 0u
			? (uint32_t)(r->base == base && r->bytes == bytes)
			: HostRangeContains(r, base, bytes);
		if (hit != 0u)
			return (int32_t)i;
	}
	return -1;
}

static uint32_t HostPairOverlaps(uint64_t a, uint64_t an, uint64_t b, uint64_t bn)
{
	if (an == 0u || bn == 0u)
		return 0u;
	return (uint32_t)(a <= b ? b - a < an : a - b < bn);
}

static uint32_t HostRangeOverlaps(const HostRanges *ranges, uint64_t base, uint64_t bytes)
{
	if (bytes == 0u)
		return 0u;
	for (uint32_t i = 0u; i < ranges->count; i++) {
		if (HostPairOverlaps(base, bytes, ranges->ranges[i].base, ranges->ranges[i].bytes) != 0u)
			return 1u;
	}
	return 0u;
}

static uint32_t HostRangeAdd(HostRanges *ranges, uint64_t base, uint64_t bytes)
{
	if (ranges->ranges == 0 || ranges->count >= ranges->capacity)
		return 0u;
	ranges->ranges[ranges->count] = (HostRange){base, bytes, 0u};
	ranges->count++;
	return 1u;
}

static void HostRangeRemove(HostRanges *ranges, uint32_t index)
{
	ranges->ranges[index] = ranges->ranges[ranges->count - 1u];
	ranges->count--;
}

static uint32_t HostMappingsCover(uint64_t base, uint64_t bytes)
{
	if (bytes == 0u || base > UINT64_MAX - bytes)
		return 0u;
	uint64_t covered = 0u;
	for (uint32_t i = 0u; i < host_mappings.count; i++) {
		const HostRange *r = &host_mappings.ranges[i];
		if (HostPairOverlaps(base, bytes, r->base, r->bytes) != 0u) {
			if (r->base < base || r->bytes > bytes - (r->base - base))
				return 0u;
			covered += r->bytes;
		}
	}
	return (uint32_t)(covered == bytes);
}

static uint32_t HostMappingsSpan(uint64_t base, uint64_t bytes)
{
	if (bytes == 0u || base > UINT64_MAX - bytes)
		return 0u;
	uint64_t covered = 0u;
	const uint64_t limit = base + bytes;
	for (uint32_t i = 0u; i < host_mappings.count; i++) {
		const HostRange *r = &host_mappings.ranges[i];
		const uint64_t r_end = r->bytes <= UINT64_MAX - r->base ? r->base + r->bytes : UINT64_MAX;
		const uint64_t start = r->base > base ? r->base : base;
		const uint64_t end = r_end < limit ? r_end : limit;
		if (end > start)
			covered += end - start;
	}
	return (uint32_t)(covered == bytes);
}

static uint32_t HostRangeCoversAt(const HostRange *r, uint64_t at, uint32_t write)
{
	if (write != 0u && r->writable == 0u)
		return 0u;
	return (uint32_t)(r->base <= at && at - r->base < r->bytes);
}

static uint32_t HostSpanned(const HostRanges *ranges, uint64_t base, uint64_t bytes, uint32_t write)
{
	if (bytes == 0u || base > UINT64_MAX - bytes)
		return 0u;
	uint64_t reached = base;
	const uint64_t limit = base + bytes;
	while (reached < limit) {
		uint32_t moved = 0u;
		for (uint32_t i = 0u; i < ranges->count && moved == 0u; i++) {
			const HostRange *r = &ranges->ranges[i];
			if (HostRangeCoversAt(r, reached, write) != 0u) {
				reached = r->bytes <= UINT64_MAX - r->base ? r->base + r->bytes : UINT64_MAX;
				moved = 1u;
			}
		}
		if (moved == 0u)
			return 0u;
	}
	return 1u;
}

static uint32_t HostMemDecode(SparkDeviceMemoryHandle h, uint32_t *idx_out, uint32_t *gen_out)
{
	const uint32_t raw = (uint32_t)h;
	const uint32_t gen = (uint32_t)(h >> 32u);
	if (raw == 0u || gen == 0u || raw > HOST_MEM_SLOTS)
		return 0u;
	*idx_out = raw - 1u;
	*gen_out = gen;
	return 1u;
}

static SparkDeviceMemoryHandle HostMemStore(int32_t fd, uint64_t bytes)
{
	const uint32_t start = atomic_fetch_add_explicit(&host_mem_cursor, 1u, memory_order_relaxed);
	for (uint32_t k = 0u; k < HOST_MEM_SLOTS; k++) {
		const uint32_t idx = (start + k) % HOST_MEM_SLOTS;
		HostMemSlot *s = &host_mem[idx];
		uint64_t st = atomic_load_explicit(&s->state, memory_order_acquire);
		if ((st & 0xffffffffull) != 0ull)
			continue;
		const uint32_t prev_gen = (uint32_t)(st >> 32u);
		const uint32_t next_gen = prev_gen + 1u != 0u ? prev_gen + 1u : 1u;
		const uint64_t claim = ((uint64_t)next_gen << 32u) | HOST_MEM_BUSY;
		if (!atomic_compare_exchange_strong_explicit(
				&s->state, &st, claim, memory_order_acq_rel, memory_order_relaxed))
			continue;
		s->fd = fd;
		s->bytes = bytes;
		atomic_store_explicit(&s->state, ((uint64_t)next_gen << 32u) | HOST_MEM_LIVE, memory_order_release);
		return ((uint64_t)next_gen << 32u) | (uint64_t)(idx + 1u);
	}
	return 0u;
}

static uint32_t HostMemPin(SparkDeviceMemoryHandle h, HostMemSlot **slot_out)
{
	uint32_t idx = 0u;
	uint32_t gen = 0u;
	if (HostMemDecode(h, &idx, &gen) == 0u)
		return 0u;
	HostMemSlot *s = &host_mem[idx];
	uint64_t st = atomic_load_explicit(&s->state, memory_order_acquire);
	for (;;) {
		if ((uint32_t)(st >> 32u) != gen || (st & HOST_MEM_LIVE) == 0ull || (st & HOST_MEM_PINS) == HOST_MEM_PINS)
			return 0u;
		if (atomic_compare_exchange_weak_explicit(
				&s->state, &st, st + 1ull, memory_order_acq_rel, memory_order_acquire)) {
			*slot_out = s;
			return 1u;
		}
	}
}

static void HostMemUnpin(HostMemSlot *s)
{
	const uint64_t prev = atomic_fetch_sub_explicit(&s->state, 1ull, memory_order_acq_rel);
	if (((prev - 1ull) & (HOST_MEM_LIVE | HOST_MEM_PINS)) == 0ull) {
		const int32_t fd = s->fd;
		s->fd = -1;
		s->bytes = 0u;
		(void)close(fd);
		atomic_fetch_and_explicit(&s->state, ~HOST_MEM_BUSY, memory_order_release);
	}
}

static uint32_t HostImportStatOk(const struct stat *st)
{
	if (st->st_size <= 0 || HostAligned((uint64_t)st->st_size) == 0u)
		return 0u;
	if (S_ISDIR(st->st_mode) || S_ISFIFO(st->st_mode) || S_ISSOCK(st->st_mode))
		return 0u;
	return (uint32_t)(!S_ISCHR(st->st_mode) && !S_ISBLK(st->st_mode));
}

SparkStatus SparkDeviceBackendMemoryGranularity(uint32_t granularity, uint64_t *bytes)
{
	const uint64_t p = HostPageBytes();
	*bytes = granularity == SPARK_DEVICE_GRANULARITY_RECOMMENDED && HOST_REC_GRAN > p ? HOST_REC_GRAN : p;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryCreate(
	SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	char name[32];
	if (bytes == 0u || HostAligned(bytes) == 0u)
		return HostBad("memory_create", owner, 0, "the size is not a multiple of the minimum granularity");
	const uint32_t seq = atomic_fetch_add_explicit(&host_shared_serial, 1u, memory_order_relaxed) + 1u;
	snprintf(name, sizeof(name), "/spk%jd.%u", (intmax_t)getpid(), seq);
	const int32_t fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
	if (fd < 0)
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, "memory_create", owner, errno, "shm_open failed");
	(void)shm_unlink(name);
	(void)fcntl(fd, F_SETFD, FD_CLOEXEC);
	if (ftruncate(fd, (off_t)bytes) != 0) {
		const int32_t err = errno;
		(void)close(fd);
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "memory_create", owner, err, "ftruncate of the shared memory failed");
	}
	const SparkDeviceMemoryHandle h = HostMemStore(fd, bytes);
	if (h == 0u) {
		(void)close(fd);
		return HostOom("memory_create", owner);
	}
	*memory = h;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryRelease(SparkDeviceMemoryHandle memory)
{
	uint32_t idx = 0u;
	uint32_t gen = 0u;
	if (HostMemDecode(memory, &idx, &gen) == 0u)
		return HostBad("memory_release", "", 0, "not a memory handle");
	HostMemSlot *s = &host_mem[idx];
	uint64_t st = atomic_load_explicit(&s->state, memory_order_acquire);
	for (;;) {
		if ((uint32_t)(st >> 32u) != gen || (st & HOST_MEM_LIVE) == 0ull)
			return HostBad("memory_release", "", 0, "not a memory handle");
		const uint64_t next = (st & ~HOST_MEM_LIVE) | HOST_MEM_BUSY;
		if (atomic_compare_exchange_weak_explicit(
				&s->state, &st, next, memory_order_acq_rel, memory_order_acquire))
			break;
	}
	if ((st & HOST_MEM_PINS) == 0ull) {
		const int32_t fd = s->fd;
		s->fd = -1;
		s->bytes = 0u;
		const int32_t rc = close(fd);
		const int32_t err = rc != 0 ? errno : 0;
		atomic_fetch_and_explicit(&s->state, ~HOST_MEM_BUSY, memory_order_release);
		if (rc != 0)
			return HostBad("memory_release", "", err, "not a memory handle");
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryExport(SparkDeviceMemoryHandle memory, int32_t *fd)
{
	HostMemSlot *s = 0;
	if (HostMemPin(memory, &s) == 0u)
		return HostBad("memory_export", "", 0, "not a memory handle");
	const int32_t exported = fcntl(s->fd, F_DUPFD_CLOEXEC, 0);
	const int32_t err = exported < 0 ? errno : 0;
	HostMemUnpin(s);
	if (exported < 0)
		return HostBad("memory_export", "", err, "not a memory handle");
	*fd = exported;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryImport(
	SparkDeviceMemoryHandle *memory, int32_t fd, const char *owner)
{
	struct stat st;
	if (fd < 0 || fstat(fd, &st) != 0 || HostImportStatOk(&st) == 0u)
		return HostBad("memory_import", owner, errno, "not an exported memory file descriptor");
	const int32_t imported = fcntl(fd, F_DUPFD_CLOEXEC, 0);
	if (imported < 0)
		return HostBad("memory_import", owner, errno, "not an exported memory file descriptor");
	const SparkDeviceMemoryHandle h = HostMemStore(imported, (uint64_t)st.st_size);
	if (h == 0u) {
		(void)close(imported);
		return HostOom("memory_import", owner);
	}
	*memory = h;
	return SPARK_STATUS_OK;
}

SparkStatus SparkBackendMemCreateHost(
	SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	(void)memory;
	(void)bytes;
	return HostUnsup("memory_create_host", owner, "the host backend has no exportable host memory");
}

SparkStatus SparkDeviceBackendAddressReserve(
	SparkDeviceAddress *address, uint64_t bytes, const char *owner)
{
	if (bytes == 0u || (uint64_t)(size_t)bytes != bytes || HostAligned(bytes) == 0u)
		return HostBad("address_reserve", owner, 0, "the size is not a multiple of the minimum granularity");
	void *base = mmap(0, (size_t)bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
	if (base == MAP_FAILED)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "address_reserve", owner, errno, "mmap of the reservation failed");
	HostVaLock();
	const uint32_t recorded = HostRangeAdd(&host_reservations, (uint64_t)(uintptr_t)base, bytes);
	HostVaUnlock();
	if (recorded == 0u) {
		(void)munmap(base, (size_t)bytes);
		return HostOom("address_reserve", owner);
	}
	*address = (SparkDeviceAddress)(uintptr_t)base;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendAddressRelease(SparkDeviceAddress address, uint64_t bytes)
{
	SparkStatus status = SPARK_STATUS_OK;
	HostVaLock();
	const int32_t index = HostRangeAt(&host_reservations, address, bytes, 1u);
	if (index < 0)
		status = HostBad("address_release", "", 0, "not a reserved range");
	else if (HostRangeOverlaps(&host_mappings, address, bytes) != 0u)
		status = HostBad("address_release", "", 0, "the range still has mappings");
	else if (munmap((void *)(uintptr_t)address, (size_t)bytes) != 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_IO_ERROR, "address_release", "", errno, "munmap of the reservation failed");
	else
		HostRangeRemove(&host_reservations, (uint32_t)index);
	HostVaUnlock();
	return status;
}

static uint32_t HostMapSpanOk(uint64_t addr, uint64_t bytes, uint64_t off, uint64_t total)
{
	if (bytes == 0u || (uint64_t)(size_t)bytes != bytes)
		return 0u;
	if (HostAligned(addr) == 0u || HostAligned(bytes) == 0u || HostAligned(off) == 0u)
		return 0u;
	return (uint32_t)(off <= total && bytes <= total - off);
}

SparkStatus SparkDeviceBackendMemoryMap(
	SparkDeviceAddress address, uint64_t bytes, SparkDeviceMemoryHandle memory,
	uint64_t offset, uint32_t access)
{
	HostMemSlot *s = 0;
	if (HostMemPin(memory, &s) == 0u)
		return HostBad("memory_map", "", 0, "not a memory handle");
	if (HostMapSpanOk(address, bytes, offset, s->bytes) == 0u) {
		HostMemUnpin(s);
		return HostBad("memory_map", "", 0, "the range is unaligned or runs past the memory");
	}
	const int32_t wr = (access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) != 0u ? 1 : 0;
	const int32_t prot = wr != 0 ? (PROT_READ | PROT_WRITE) : PROT_READ;
	SparkStatus status = SPARK_STATUS_OK;
	HostVaLock();
	if (HostRangeAt(&host_reservations, address, bytes, 0u) < 0)
		status = HostBad("memory_map", "", 0, "the range is not inside one reservation");
	else if (HostRangeOverlaps(&host_mappings, address, bytes) != 0u)
		status = HostBad("memory_map", "", 0, "the range is already mapped");
	else if (mmap((void *)(uintptr_t)address, (size_t)bytes, prot,
			MAP_SHARED | MAP_FIXED, s->fd, (off_t)offset) == MAP_FAILED)
		status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "memory_map", "", errno, "mmap of the memory failed");
	else if (HostRangeAdd(&host_mappings, address, bytes) == 0u) {
		(void)mmap((void *)(uintptr_t)address, (size_t)bytes, PROT_NONE,
			MAP_PRIVATE | MAP_ANON | MAP_FIXED | MAP_NORESERVE, -1, 0);
		status = HostOom("memory_map", "");
	} else
		host_mappings.ranges[host_mappings.count - 1u].writable = (uint32_t)wr;
	HostVaUnlock();
	HostMemUnpin(s);
	return status;
}

SparkStatus SparkDeviceBackendMemoryUnmap(SparkDeviceAddress address, uint64_t bytes)
{
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t index = 0u;
	HostVaLock();
	if (HostMappingsCover(address, bytes) == 0u)
		status = HostBad("memory_unmap", "", 0, "the range is not exactly a set of whole mappings");
	else if (mmap((void *)(uintptr_t)address, (size_t)bytes, PROT_NONE,
			MAP_PRIVATE | MAP_ANON | MAP_FIXED | MAP_NORESERVE, -1, 0) == MAP_FAILED)
		status = SparkDeviceRecordError(
			SPARK_STATUS_IO_ERROR, "memory_unmap", "", errno, "restoring the reservation failed");
	while (status == SPARK_STATUS_OK && index < host_mappings.count) {
		const HostRange *r = &host_mappings.ranges[index];
		if (r->base >= address && r->base < address + bytes)
			HostRangeRemove(&host_mappings, index);
		else
			index++;
	}
	HostVaUnlock();
	return status;
}

uint32_t SparkDeviceBackendAddressMapped(SparkDeviceAddress address, uint64_t bytes, uint32_t write)
{
	HostVaLock();
	const uint32_t mapped = HostSpanned(&host_mappings, address, bytes, write);
	HostVaUnlock();
	return mapped;
}

uint32_t SparkDeviceBackendAddressOwned(SparkDeviceAddress address, uint64_t bytes)
{
	HostVaLock();
	const uint32_t owned = HostRangeOverlaps(&host_reservations, address, bytes);
	HostVaUnlock();
	return owned;
}

static int32_t HostClaimSlot(
	_Atomic uint32_t *cursor, uint32_t count, uint8_t *base, size_t stride)
{
	const uint32_t start = atomic_fetch_add_explicit(cursor, 1u, memory_order_relaxed);
	for (uint32_t k = 0u; k < count; k++) {
		const uint32_t idx = (start + k) % count;
		_Atomic uint32_t *used = (_Atomic uint32_t *)(void *)(base + (size_t)idx * stride);
		uint32_t zero = 0u;
		if (atomic_compare_exchange_strong_explicit(
				used, &zero, 1u, memory_order_acquire, memory_order_relaxed))
			return (int32_t)idx;
	}
	return -1;
}

static HostAllocation *HostAllocTake(void)
{
	const int32_t idx = HostClaimSlot(
		&host_alloc_cursor, HOST_ALLOC_SLOTS, (uint8_t *)host_alloc_pool, sizeof(host_alloc_pool[0]));
	if (idx < 0)
		return 0;
	HostAllocation *h = &host_alloc_pool[idx];
	h->data = 0;
	h->mapping = 0;
	h->mapping_bytes = 0u;
	h->reservation = 0;
	h->reservation_bytes = 0u;
	return h;
}

static void HostReleaseRecord(HostAllocation *host)
{
	if (host->reservation != 0)
		(void)munmap(host->reservation, (size_t)host->reservation_bytes);
	if (host->mapping != 0)
		(void)munmap(host->mapping, (size_t)host->mapping_bytes);
	host->data = 0;
	host->mapping = 0;
	host->mapping_bytes = 0u;
	host->reservation = 0;
	host->reservation_bytes = 0u;
	atomic_store_explicit(&host->used, 0u, memory_order_release);
}

static SparkStatus HostReserve(
	SparkDeviceAllocation *allocation, HostAllocation *host, const char *operation)
{
	host->reservation_bytes = HostRound(allocation->bytes);
	host->reservation = host->reservation_bytes != 0u
		? mmap(0, (size_t)host->reservation_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0)
		: MAP_FAILED;
	if (host->reservation == MAP_FAILED) {
		const int32_t err = host->reservation_bytes != 0u ? errno : ENOMEM;
		host->reservation = 0;
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, operation, allocation->owner, err,
			"cannot reserve the device address range");
	}
	allocation->device = (SparkDeviceAddress)(uintptr_t)host->reservation;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendAllocate(SparkDeviceAllocation *allocation)
{
	HostAllocation *host = HostAllocTake();
	if (host == 0)
		return HostOom("allocate", allocation->owner);
	host->mapping_bytes = HostRound(allocation->bytes);
	host->mapping = host->mapping_bytes != 0u
		? mmap(0, (size_t)host->mapping_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
		: MAP_FAILED;
	if (host->mapping == MAP_FAILED) {
		const int32_t err = host->mapping_bytes != 0u ? errno : ENOMEM;
		host->mapping = 0;
		HostReleaseRecord(host);
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "allocate", allocation->owner, err, "out of host memory");
	}
	host->data = (uint8_t *)host->mapping;
	if (allocation->space == SPARK_DEVICE_SPACE_HOST_PAGEABLE) {
		allocation->host = host->data;
		allocation->device = 0u;
		allocation->backend = host;
		return SPARK_STATUS_OK;
	}
	const SparkStatus status = HostReserve(allocation, host, "allocate");
	if (status != SPARK_STATUS_OK) {
		HostReleaseRecord(host);
		return status;
	}
	allocation->host = allocation->space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE ? 0 : host->data;
	allocation->backend = host;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendRegister(SparkDeviceAllocation *allocation, void *memory)
{
	HostAllocation *host = HostAllocTake();
	if (host == 0)
		return HostOom("register", allocation->owner);
	host->data = (uint8_t *)memory;
	const SparkStatus status = HostReserve(allocation, host, "register");
	if (status != SPARK_STATUS_OK) {
		HostReleaseRecord(host);
		return status;
	}
	allocation->host = memory;
	allocation->backend = host;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendAdopt(SparkDeviceAllocation *allocation)
{
	uint32_t mapped = 0u;
	if (allocation->host == 0 && allocation->space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE) {
		HostVaLock();
		if (HostMappingsSpan(allocation->device, allocation->bytes) != 0u ||
				HostRangeAt(&host_reservations, allocation->device, allocation->bytes, 0u) >= 0)
			mapped = 1u;
		HostVaUnlock();
	}
	if (mapped == 0u)
		return HostUnsup("adopt", allocation->owner,
			"the host backend adopts only device-private ranges inside one of its reservations or across its mappings");
	HostAllocation *host = HostAllocTake();
	if (host == 0)
		return HostOom("adopt", allocation->owner);
	host->data = (uint8_t *)(uintptr_t)allocation->device;
	allocation->backend = host;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMapFile(SparkDeviceAllocation *allocation, int32_t fd, uint64_t offset)
{
	HostAllocation *host = HostAllocTake();
	if (host == 0)
		return HostOom("map_file", allocation->owner);
	const uint64_t p = HostPageBytes();
	const uint64_t aligned = offset / p * p;
	const uint64_t delta = offset - aligned;
	host->mapping_bytes = delta <= UINT64_MAX - allocation->bytes ? HostRound(delta + allocation->bytes) : 0u;
	host->mapping = host->mapping_bytes != 0u
		? mmap(0, (size_t)host->mapping_bytes, PROT_READ, MAP_SHARED, fd, (off_t)aligned)
		: MAP_FAILED;
	if (host->mapping == MAP_FAILED) {
		const int32_t err = host->mapping_bytes != 0u ? errno : ENOMEM;
		const SparkStatus code = err == ENOMEM ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_INVALID_ARGUMENT;
		host->mapping = 0;
		HostReleaseRecord(host);
		return SparkDeviceRecordError(code, "map_file", allocation->owner, err, "cannot map the file range");
	}
	host->data = (uint8_t *)host->mapping + delta;
	const SparkStatus status = HostReserve(allocation, host, "map_file");
	if (status != SPARK_STATUS_OK) {
		HostReleaseRecord(host);
		return status;
	}
	allocation->host = host->data;
	allocation->backend = host;
	return SPARK_STATUS_OK;
}

void SparkDeviceBackendRelease(SparkDeviceAllocation *allocation)
{
	if (allocation->backend != 0)
		HostReleaseRecord((HostAllocation *)allocation->backend);
	allocation->backend = 0;
}

#include "device_host_queue.h"
