#include <errno.h>
#include <fcntl.h>
#include "sparkpipe/spark_clock.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "runtime/device/device_backend.h"

#define HOST_CONSTANT_BYTES 4096u
#define HOST_INSTANCE 1u
#define HOST_REC_GRAN (2ull << 20)
#define HOST_MEM_SLOTS 16384u

typedef struct HostAllocation {
	uint8_t *data;
	void *mapping, *reservation;
	uint64_t mapping_bytes, reservation_bytes;
} HostAllocation;

typedef enum HostOperationKind {
	HOST_OP_COPY = 1, HOST_OP_FILL = 2, HOST_OP_CALLBACK = 3, HOST_OP_RECORD = 4, HOST_OP_WAIT = 5
} HostOperationKind;

typedef struct HostEvent {
	pthread_mutex_t mutex;
	pthread_cond_t done;
	uint64_t recorded, completed, timestamp_ns;
} HostEvent;

typedef struct HostOperation {
	HostOperationKind kind;
	uint64_t sequence, bytes, generation;
	uint8_t *destination, value;
	const uint8_t *source;
	SparkDeviceHostFunction function;
	void *context;
	HostEvent *event;
	struct HostOperation *next;
} HostOperation;

typedef struct HostQueue {
	pthread_t thread;
	pthread_mutex_t mutex;
	pthread_cond_t wake, progress;
	HostOperation *head, *tail, *free_ops;
	uint64_t completed;
	uint32_t stop;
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
	int32_t fd_plus1;
	uint32_t gen;
	uint64_t bytes;
} HostMemSlot;

static _Atomic uint64_t host_page_bytes = 4096u;
static pthread_mutex_t host_shared_mutex = PTHREAD_MUTEX_INITIALIZER;
static HostRanges host_reservations, host_mappings;
static HostMemSlot host_mem[HOST_MEM_SLOTS];
static uint32_t host_shared_serial;

static SparkStatus HostBad(const char *op, const char *own, int32_t err, const char *msg) {
	return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, op, own, err, msg);
}

static SparkStatus HostOom(const char *op, const char *own) {
	return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, op, own, ENOMEM, "out of host memory");
}

static SparkStatus HostUnsup(const char *op, const char *own, const char *msg) {
	return SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED, op, own, 0, msg);
}

static void *HostAnonMap(size_t bytes) {
	void *p = bytes ? mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) : MAP_FAILED;
	return p == MAP_FAILED ? 0 : p;
}

static uint64_t HostPageBytes(void) {
	uint64_t p = atomic_load_explicit(&host_page_bytes, memory_order_relaxed);
	return p ? p : 4096u;
}

static void HostDeadline(uint64_t timeout_ns, struct timespec *dl) {
	clock_gettime(CLOCK_REALTIME, dl);
	if (timeout_ns > 3153600000000000000ull)
		timeout_ns = 3153600000000000000ull;
	uint64_t ns = (uint64_t)dl->tv_nsec + timeout_ns % 1000000000ull;
	dl->tv_sec += (time_t)(timeout_ns / 1000000000ull + ns / 1000000000ull);
	dl->tv_nsec = (int64_t)(ns % 1000000000ull);
}

static uint64_t HostRound(uint64_t bytes) {
	uint64_t p = HostPageBytes();
	return !bytes || bytes > (uint64_t)SIZE_MAX - (p - 1u) ? 0u : (bytes + p - 1u) / p * p;
}

SparkStatus SparkDeviceBackendInitialize(const SparkDeviceConfiguration *cfg, SparkDeviceProperties *props) {
	int64_t page = (int64_t)sysconf(_SC_PAGESIZE), cpus = (int64_t)sysconf(_SC_NPROCESSORS_ONLN);
	int64_t pages = (int64_t)sysconf(_SC_PHYS_PAGES);
	uint64_t p = page > 0 ? (uint64_t)page : 4096u;
	if (cfg->ordinal)
		return SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND, "initialize", "", 0,
			"the host backend has one device, ordinal 0");
	atomic_store_explicit(&host_page_bytes, p, memory_order_relaxed);
	snprintf(props->backend, sizeof(props->backend), "%s", "host");
	snprintf(props->target, sizeof(props->target), "%s", "host");
	snprintf(props->name, sizeof(props->name), "%s", "host queues");
	props->page_bytes = (uint32_t)p;
	props->compute_units = cpus > 0 ? (uint32_t)cpus : 1u;
	props->simd_width = 32u;
	props->memory_budget_bytes = cfg->memory_budget_bytes
		? cfg->memory_budget_bytes : (pages > 0 ? (uint64_t)pages * p : 0u);
	props->max_buffer_bytes = 1ull << 44;
	props->properties = SPARK_DEVICE_PROPERTY_PROGRAMS;
	props->max_constant_bytes = HOST_CONSTANT_BYTES;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendShutdown(void) {
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendThreadInstance(SparkDeviceInstance *instance) {
	*instance = HOST_INSTANCE;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendThreadBind(SparkDeviceInstance instance) {
	return instance == HOST_INSTANCE ? SPARK_STATUS_OK
		: HostBad("thread_bind", "", 0, "not the instance this device layer returned");
}

static uint32_t HostAligned(uint64_t value) {
	return value % HostPageBytes() == 0u;
}

static uint32_t HostRangeContains(const HostRange *r, uint64_t base, uint64_t bytes) {
	return base >= r->base && bytes <= r->bytes && base - r->base <= r->bytes - bytes;
}

static int32_t HostRangeAt(const HostRanges *ranges, uint64_t base, uint64_t bytes, uint32_t exact) {
	for (uint32_t i = 0u; i < ranges->count; i++) {
		const HostRange *r = &ranges->ranges[i];
		if (exact ? (r->base == base && r->bytes == bytes) : HostRangeContains(r, base, bytes))
			return (int32_t)i;
	}
	return -1;
}

static uint32_t HostPairOverlaps(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
	return an && bn && (a <= b ? b - a < an : a - b < bn);
}

static uint32_t HostRangeOverlaps(const HostRanges *ranges, uint64_t base, uint64_t bytes) {
	for (uint32_t i = 0u; bytes && i < ranges->count; i++)
		if (HostPairOverlaps(base, bytes, ranges->ranges[i].base, ranges->ranges[i].bytes))
			return 1u;
	return 0u;
}

static uint32_t HostRangeAdd(HostRanges *ranges, uint64_t base, uint64_t bytes) {
	if (ranges->count == ranges->capacity) {
		size_t cur = ranges->capacity;
		if (ranges->capacity > UINT32_MAX / 2u || cur > SIZE_MAX / (2u * sizeof(HostRange)))
			return 0u;
		uint32_t cap = ranges->capacity ? ranges->capacity * 2u : 16u;
		HostRange *grown = HostAnonMap((size_t)cap * sizeof(*grown));
		if (!grown)
			return 0u;
		if (ranges->ranges) {
			memcpy(grown, ranges->ranges, cur * sizeof(*grown));
			munmap(ranges->ranges, cur * sizeof(*grown));
		}
		ranges->ranges = grown;
		ranges->capacity = cap;
	}
	ranges->ranges[ranges->count++] = (HostRange){base, bytes, 0u};
	return 1u;
}

static void HostRangeRemove(HostRanges *ranges, uint32_t index) {
	ranges->ranges[index] = ranges->ranges[--ranges->count];
}

static uint32_t HostMappingsCover(uint64_t base, uint64_t bytes) {
	uint64_t covered = 0u;
	if (!bytes || base > UINT64_MAX - bytes)
		return 0u;
	for (uint32_t i = 0u; i < host_mappings.count; i++) {
		const HostRange *r = &host_mappings.ranges[i];
		if (HostPairOverlaps(base, bytes, r->base, r->bytes)) {
			if (r->base < base || r->bytes > bytes - (r->base - base))
				return 0u;
			covered += r->bytes;
		}
	}
	return covered == bytes;
}

static uint32_t HostMappingsSpan(uint64_t base, uint64_t bytes) {
	if (!bytes || base > UINT64_MAX - bytes)
		return 0u;
	uint64_t covered = 0u, limit = base + bytes;
	for (uint32_t i = 0u; i < host_mappings.count; i++) {
		const HostRange *r = &host_mappings.ranges[i];
		uint64_t r_end = r->bytes <= UINT64_MAX - r->base ? r->base + r->bytes : UINT64_MAX;
		uint64_t start = r->base > base ? r->base : base, end = r_end < limit ? r_end : limit;
		if (end > start)
			covered += end - start;
	}
	return covered == bytes;
}

static SparkDeviceMemoryHandle HostMemInsert(int32_t fd, uint64_t bytes) {
	for (uint32_t i = 0u; i < HOST_MEM_SLOTS; i++) {
		HostMemSlot *s = &host_mem[i];
		if (!s->fd_plus1) {
			s->gen = s->gen + 1u ? s->gen + 1u : 1u;
			s->fd_plus1 = fd + 1;
			s->bytes = bytes;
			return ((uint64_t)s->gen << 32) | (i + 1u);
		}
	}
	return 0u;
}

static HostMemSlot *HostMemLookup(SparkDeviceMemoryHandle h) {
	uint32_t raw = (uint32_t)h, gen = (uint32_t)(h >> 32);
	if (!raw || !gen || raw - 1u >= HOST_MEM_SLOTS)
		return 0;
	HostMemSlot *s = &host_mem[raw - 1u];
	return s->fd_plus1 > 0 && s->gen == gen && s->bytes ? s : 0;
}

static uint32_t HostImportStatValid(const struct stat *st) {
	if (st->st_size <= 0 || !HostAligned((uint64_t)st->st_size))
		return 0u;
	if (S_ISDIR(st->st_mode) || S_ISFIFO(st->st_mode) || S_ISSOCK(st->st_mode))
		return 0u;
	return !S_ISCHR(st->st_mode) && !S_ISBLK(st->st_mode);
}

SparkStatus SparkDeviceBackendMemoryGranularity(uint32_t granularity, uint64_t *bytes) {
	uint64_t p = HostPageBytes();
	*bytes = granularity == SPARK_DEVICE_GRANULARITY_RECOMMENDED && HOST_REC_GRAN > p ? HOST_REC_GRAN : p;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryCreate(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner) {
	char name[32];
	if (!bytes || !HostAligned(bytes))
		return HostBad("memory_create", owner, 0, "the size is not a multiple of the minimum granularity");
	snprintf(name, sizeof(name), "/spk%jd.%u", (intmax_t)getpid(),
		__atomic_add_fetch(&host_shared_serial, 1u, __ATOMIC_RELAXED));
	int32_t fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
	if (fd < 0)
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, "memory_create", owner, errno, "shm_open failed");
	shm_unlink(name);
	if (ftruncate(fd, (off_t)bytes)) {
		int32_t err = errno;
		close(fd);
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, "memory_create", owner, err,
			"ftruncate of the shared memory failed");
	}
	pthread_mutex_lock(&host_shared_mutex);
	SparkDeviceMemoryHandle h = HostMemInsert(fd, bytes);
	pthread_mutex_unlock(&host_shared_mutex);
	if (!h) {
		close(fd);
		return HostOom("memory_create", owner);
	}
	*memory = h;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryRelease(SparkDeviceMemoryHandle memory) {
	int32_t fd = -1;
	pthread_mutex_lock(&host_shared_mutex);
	HostMemSlot *s = HostMemLookup(memory);
	if (s) {
		fd = s->fd_plus1 - 1;
		s->fd_plus1 = 0;
		s->bytes = 0u;
		s->gen = s->gen + 1u ? s->gen + 1u : 1u;
	}
	pthread_mutex_unlock(&host_shared_mutex);
	if (fd < 0 || close(fd))
		return HostBad("memory_release", "", fd < 0 ? EBADF : errno, "not a memory handle");
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryExport(SparkDeviceMemoryHandle memory, int32_t *fd) {
	int32_t out = -1, err = EBADF;
	pthread_mutex_lock(&host_shared_mutex);
	HostMemSlot *s = HostMemLookup(memory);
	if (s) {
		out = dup(s->fd_plus1 - 1);
		if (out < 0)
			err = errno;
	}
	pthread_mutex_unlock(&host_shared_mutex);
	if (out < 0)
		return HostBad("memory_export", "", err, "not a memory handle");
	*fd = out;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryImport(SparkDeviceMemoryHandle *memory, int32_t fd, const char *owner) {
	struct stat st;
	if (fd < 0 || fstat(fd, &st) || !HostImportStatValid(&st))
		return HostBad("memory_import", owner, EBADF, "not an exported memory file descriptor");
	int32_t imp = dup(fd);
	if (imp < 0)
		return HostBad("memory_import", owner, errno, "not an exported memory file descriptor");
	pthread_mutex_lock(&host_shared_mutex);
	SparkDeviceMemoryHandle h = HostMemInsert(imp, (uint64_t)st.st_size);
	pthread_mutex_unlock(&host_shared_mutex);
	if (!h) {
		close(imp);
		return HostOom("memory_import", owner);
	}
	*memory = h;
	return SPARK_STATUS_OK;
}

SparkStatus SparkBackendMemCreateHost(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner) {
	(void)memory;
	(void)bytes;
	return HostUnsup("memory_create_host", owner, "the host backend has no exportable host memory");
}

SparkStatus SparkDeviceBackendAddressReserve(SparkDeviceAddress *address, uint64_t bytes, const char *owner) {
	if (!bytes || (uint64_t)(size_t)bytes != bytes || !HostAligned(bytes))
		return HostBad("address_reserve", owner, 0, "the size is not a multiple of the minimum granularity");
	void *base = mmap(0, (size_t)bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
	if (base == MAP_FAILED)
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, "address_reserve", owner, errno,
			"mmap of the reservation failed");
	pthread_mutex_lock(&host_shared_mutex);
	uint32_t ok = HostRangeAdd(&host_reservations, (uint64_t)(uintptr_t)base, bytes);
	pthread_mutex_unlock(&host_shared_mutex);
	if (!ok) {
		munmap(base, (size_t)bytes);
		return HostOom("address_reserve", owner);
	}
	*address = (SparkDeviceAddress)(uintptr_t)base;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendAddressRelease(SparkDeviceAddress address, uint64_t bytes) {
	SparkStatus st = SPARK_STATUS_OK;
	pthread_mutex_lock(&host_shared_mutex);
	int32_t idx = HostRangeAt(&host_reservations, address, bytes, 1u);
	if (idx < 0)
		st = HostBad("address_release", "", 0, "not a reserved range");
	else if (HostRangeOverlaps(&host_mappings, address, bytes))
		st = HostBad("address_release", "", 0, "the range still has mappings");
	else if (munmap((void *)(uintptr_t)address, (size_t)bytes))
		st = SparkDeviceRecordError(SPARK_STATUS_IO_ERROR, "address_release", "", errno, "munmap failed");
	else
		HostRangeRemove(&host_reservations, (uint32_t)idx);
	pthread_mutex_unlock(&host_shared_mutex);
	return st;
}

static uint32_t HostMapRangeValid(SparkDeviceAddress a, uint64_t n, uint64_t off, uint64_t total) {
	if (!n || (uint64_t)(size_t)n != n)
		return 0u;
	if (!HostAligned(a) || !HostAligned(n) || !HostAligned(off))
		return 0u;
	return off <= total && n <= total - off;
}

SparkStatus SparkDeviceBackendMemoryMap(SparkDeviceAddress address, uint64_t bytes,
	SparkDeviceMemoryHandle memory, uint64_t offset, uint32_t access) {
	uint32_t wr = (access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) != 0u;
	SparkStatus st = SPARK_STATUS_OK;
	pthread_mutex_lock(&host_shared_mutex);
	HostMemSlot *s = HostMemLookup(memory);
	if (!s)
		st = HostBad("memory_map", "", 0, "not a memory handle");
	else if (!HostMapRangeValid(address, bytes, offset, s->bytes))
		st = HostBad("memory_map", "", 0, "the range is unaligned or runs past the memory");
	else if (HostRangeAt(&host_reservations, address, bytes, 0u) < 0)
		st = HostBad("memory_map", "", 0, "the range is not inside one reservation");
	else if (HostRangeOverlaps(&host_mappings, address, bytes))
		st = HostBad("memory_map", "", 0, "the range is already mapped");
	else if (mmap((void *)(uintptr_t)address, (size_t)bytes, wr ? (PROT_READ | PROT_WRITE) : PROT_READ,
		MAP_SHARED | MAP_FIXED, s->fd_plus1 - 1, (off_t)offset) == MAP_FAILED)
		st = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, "memory_map", "", errno, "mmap failed");
	else if (!HostRangeAdd(&host_mappings, address, bytes)) {
		mmap((void *)(uintptr_t)address, (size_t)bytes, PROT_NONE,
			MAP_PRIVATE | MAP_ANON | MAP_FIXED | MAP_NORESERVE, -1, 0);
		st = HostOom("memory_map", "");
	} else
		host_mappings.ranges[host_mappings.count - 1u].writable = wr;
	pthread_mutex_unlock(&host_shared_mutex);
	return st;
}

SparkStatus SparkDeviceBackendMemoryUnmap(SparkDeviceAddress address, uint64_t bytes) {
	SparkStatus st = SPARK_STATUS_OK;
	uint32_t i = 0u;
	pthread_mutex_lock(&host_shared_mutex);
	if (!HostMappingsCover(address, bytes))
		st = HostBad("memory_unmap", "", 0, "the range is not exactly a set of whole mappings");
	else if (mmap((void *)(uintptr_t)address, (size_t)bytes, PROT_NONE,
		MAP_PRIVATE | MAP_ANON | MAP_FIXED | MAP_NORESERVE, -1, 0) == MAP_FAILED)
		st = SparkDeviceRecordError(SPARK_STATUS_IO_ERROR, "memory_unmap", "", errno, "restore failed");
	while (st == SPARK_STATUS_OK && i < host_mappings.count) {
		if (host_mappings.ranges[i].base >= address && host_mappings.ranges[i].base < address + bytes)
			HostRangeRemove(&host_mappings, i);
		else
			i++;
	}
	pthread_mutex_unlock(&host_shared_mutex);
	return st;
}

static void HostReleaseRecord(HostAllocation *h) {
	if (h->reservation)
		munmap(h->reservation, (size_t)h->reservation_bytes);
	if (h->mapping)
		munmap(h->mapping, (size_t)h->mapping_bytes);
	munmap(h, sizeof(*h));
}

static SparkStatus HostReserve(SparkDeviceAllocation *a, HostAllocation *h, const char *op) {
	h->reservation_bytes = HostRound(a->bytes);
	h->reservation = h->reservation_bytes
		? mmap(0, (size_t)h->reservation_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0) : MAP_FAILED;
	if (h->reservation == MAP_FAILED) {
		int32_t err = h->reservation_bytes ? errno : ENOMEM;
		h->reservation = 0;
		HostReleaseRecord(h);
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, op, a->owner, err, "reserve failed");
	}
	a->device = (SparkDeviceAddress)(uintptr_t)h->reservation;
	a->host = a->space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE ? 0 : h->data;
	a->backend = h;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendAllocate(SparkDeviceAllocation *a) {
	HostAllocation *h = HostAnonMap(sizeof(*h));
	if (!h)
		return HostOom("allocate", a->owner);
	if (a->space == SPARK_DEVICE_SPACE_HOST_PAGEABLE) {
		uint64_t nb = a->bytes ? a->bytes : 1u;
		h->mapping_bytes = (uint64_t)(size_t)nb == nb ? nb : 0u;
		h->mapping = HostAnonMap((size_t)h->mapping_bytes);
		if (!h->mapping) {
			HostReleaseRecord(h);
			return HostOom("allocate", a->owner);
		}
		a->host = h->data = h->mapping;
		a->device = 0u;
		a->backend = h;
		return SPARK_STATUS_OK;
	}
	h->mapping_bytes = HostRound(a->bytes);
	h->mapping = HostAnonMap((size_t)h->mapping_bytes);
	if (!h->mapping) {
		int32_t err = h->mapping_bytes ? errno : ENOMEM;
		HostReleaseRecord(h);
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, "allocate", a->owner, err, "out of host memory");
	}
	h->data = h->mapping;
	return HostReserve(a, h, "allocate");
}

SparkStatus SparkDeviceBackendRegister(SparkDeviceAllocation *a, void *memory) {
	HostAllocation *h = HostAnonMap(sizeof(*h));
	if (!h)
		return HostOom("register", a->owner);
	h->data = memory;
	return HostReserve(a, h, "register");
}

static uint32_t HostCanAdopt(const SparkDeviceAllocation *a) {
	if (a->host || a->space != SPARK_DEVICE_SPACE_DEVICE_PRIVATE)
		return 0u;
	return HostMappingsSpan(a->device, a->bytes) || HostRangeAt(&host_reservations, a->device, a->bytes, 0u) >= 0;
}

SparkStatus SparkDeviceBackendAdopt(SparkDeviceAllocation *a) {
	pthread_mutex_lock(&host_shared_mutex);
	uint32_t ok = HostCanAdopt(a);
	pthread_mutex_unlock(&host_shared_mutex);
	if (!ok)
		return HostUnsup("adopt", a->owner, "range outside host reservations and mappings");
	HostAllocation *h = HostAnonMap(sizeof(*h));
	if (!h)
		return HostOom("adopt", a->owner);
	h->data = (uint8_t *)(uintptr_t)a->device;
	a->backend = h;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMapFile(SparkDeviceAllocation *a, int32_t fd, uint64_t offset) {
	HostAllocation *h = HostAnonMap(sizeof(*h));
	uint64_t p = HostPageBytes(), aligned = offset / p * p;
	if (!h)
		return HostOom("map_file", a->owner);
	h->mapping_bytes = offset - aligned <= UINT64_MAX - a->bytes ? HostRound(offset - aligned + a->bytes) : 0u;
	h->mapping = h->mapping_bytes
		? mmap(0, (size_t)h->mapping_bytes, PROT_READ, MAP_SHARED, fd, (off_t)aligned) : MAP_FAILED;
	if (h->mapping == MAP_FAILED) {
		int32_t err = h->mapping_bytes ? errno : ENOMEM;
		h->mapping = 0;
		HostReleaseRecord(h);
		return SparkDeviceRecordError(err == ENOMEM ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_INVALID_ARGUMENT,
			"map_file", a->owner, err, "cannot map the file range");
	}
	h->data = (uint8_t *)h->mapping + (offset - aligned);
	return HostReserve(a, h, "map_file");
}

void SparkDeviceBackendRelease(SparkDeviceAllocation *a) {
	if (a->backend)
		HostReleaseRecord(a->backend);
	a->backend = 0;
}

static void HostRun(HostQueue *q, HostOperation *op) {
	if (op->kind == HOST_OP_COPY)
		memcpy(op->destination, op->source, (size_t)op->bytes);
	else if (op->kind == HOST_OP_FILL)
		memset(op->destination, op->value, (size_t)op->bytes);
	else if (op->kind == HOST_OP_CALLBACK)
		op->function(op->context);
	else if (op->kind == HOST_OP_RECORD) {
		pthread_mutex_lock(&q->mutex);
		q->completed = op->sequence;
		pthread_cond_broadcast(&q->progress);
		pthread_mutex_unlock(&q->mutex);
		pthread_mutex_lock(&op->event->mutex);
		if (op->event->completed < op->generation) {
			op->event->completed = op->generation;
			op->event->timestamp_ns = SparkMonotonicNs();
		}
		pthread_cond_broadcast(&op->event->done);
		pthread_mutex_unlock(&op->event->mutex);
	} else if (op->kind == HOST_OP_WAIT) {
		pthread_mutex_lock(&op->event->mutex);
		while (op->event->completed < op->generation)
			pthread_cond_wait(&op->event->done, &op->event->mutex);
		pthread_mutex_unlock(&op->event->mutex);
	}
}

static void *HostWorker(void *arg) {
	HostQueue *q = arg;
	pthread_mutex_lock(&q->mutex);
	for (;;) {
		while (!q->head && !q->stop)
			pthread_cond_wait(&q->wake, &q->mutex);
		if (!q->head)
			break;
		HostOperation *op = q->head;
		q->head = op->next;
		if (!q->head)
			q->tail = 0;
		pthread_mutex_unlock(&q->mutex);
		HostRun(q, op);
		pthread_mutex_lock(&q->mutex);
		q->completed = op->sequence;
		op->next = q->free_ops;
		q->free_ops = op;
		pthread_cond_broadcast(&q->progress);
	}
	pthread_mutex_unlock(&q->mutex);
	return 0;
}

static void HostUnmapOps(HostOperation *op) {
	while (op) {
		HostOperation *next = op->next;
		munmap(op, sizeof(*op));
		op = next;
	}
}

SparkStatus SparkDeviceBackendQueueCreate(SparkDeviceQueue *queue) {
	HostQueue *h = HostAnonMap(sizeof(*h));
	if (!h)
		return HostOom("queue_create", queue->owner);
	pthread_mutex_init(&h->mutex, 0);
	pthread_cond_init(&h->wake, 0);
	pthread_cond_init(&h->progress, 0);
	int32_t err = pthread_create(&h->thread, 0, HostWorker, h);
	if (err) {
		pthread_cond_destroy(&h->progress);
		pthread_cond_destroy(&h->wake);
		pthread_mutex_destroy(&h->mutex);
		munmap(h, sizeof(*h));
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, "queue_create", queue->owner, err,
			"cannot start the queue worker");
	}
	queue->backend = h;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendQueueAdopt(SparkDeviceQueue *queue, void *native) {
	(void)native;
	return HostUnsup("queue_adopt", queue->owner, "the host backend runs only the queues it created");
}

void SparkDeviceBackendQueueDestroy(SparkDeviceQueue *queue) {
	HostQueue *h = queue->backend;
	if (!h)
		return;
	pthread_mutex_lock(&h->mutex);
	h->stop = 1u;
	pthread_cond_broadcast(&h->wake);
	pthread_mutex_unlock(&h->mutex);
	pthread_join(h->thread, 0);
	HostUnmapOps(h->head);
	HostUnmapOps(h->free_ops);
	pthread_cond_destroy(&h->progress);
	pthread_cond_destroy(&h->wake);
	pthread_mutex_destroy(&h->mutex);
	munmap(h, sizeof(*h));
	queue->backend = 0;
}

static SparkStatus HostEnqueue(SparkDeviceQueue *queue, const HostOperation *op, const char *name) {
	HostQueue *h = queue->backend;
	pthread_mutex_lock(&h->mutex);
	HostOperation *c = h->free_ops;
	if (c)
		h->free_ops = c->next;
	else
		c = HostAnonMap(sizeof(*c));
	if (!c) {
		pthread_mutex_unlock(&h->mutex);
		return HostOom(name, queue->owner);
	}
	*c = *op;
	c->sequence = queue->submitted;
	c->next = 0;
	if (h->tail)
		h->tail->next = c;
	else
		h->head = c;
	h->tail = c;
	pthread_cond_signal(&h->wake);
	pthread_mutex_unlock(&h->mutex);
	return SPARK_STATUS_OK;
}

static uint8_t *HostPtr(const SparkDeviceAllocation *a, uint64_t off) {
	HostAllocation *h = a ? a->backend : 0;
	return h ? h->data + off : (uint8_t *)(uintptr_t)off;
}

SparkStatus SparkBackendCopy(SparkDeviceQueue *queue, const SparkBackendCopySpec *s) {
	HostOperation op = {
		.kind = HOST_OP_COPY, .destination = HostPtr(s->destination, s->destination_offset),
		.source = HostPtr(s->source, s->source_offset), .bytes = s->bytes
	};
	return HostEnqueue(queue, &op, "copy");
}

static uint32_t HostSpanStep(const HostRanges *ranges, uint64_t *reached, uint32_t write) {
	for (uint32_t i = 0u; i < ranges->count; i++) {
		const HostRange *r = &ranges->ranges[i];
		if ((!write || r->writable) && r->base <= *reached && *reached - r->base < r->bytes) {
			*reached = r->bytes <= UINT64_MAX - r->base ? r->base + r->bytes : UINT64_MAX;
			return 1u;
		}
	}
	return 0u;
}

static uint32_t HostSpanned(const HostRanges *ranges, uint64_t base, uint64_t bytes, uint32_t write) {
	uint64_t reached = base;
	if (!bytes || base > UINT64_MAX - bytes)
		return 0u;
	while (reached < base + bytes && HostSpanStep(ranges, &reached, write)) {
	}
	return reached >= base + bytes;
}

uint32_t SparkDeviceBackendAddressMapped(SparkDeviceAddress address, uint64_t bytes, uint32_t write) {
	pthread_mutex_lock(&host_shared_mutex);
	uint32_t m = HostSpanned(&host_mappings, address, bytes, write);
	pthread_mutex_unlock(&host_shared_mutex);
	return m;
}

uint32_t SparkDeviceBackendAddressOwned(SparkDeviceAddress address, uint64_t bytes) {
	pthread_mutex_lock(&host_shared_mutex);
	uint32_t owned = HostRangeOverlaps(&host_reservations, address, bytes);
	pthread_mutex_unlock(&host_shared_mutex);
	return owned;
}

SparkStatus SparkBackendCopyMap(SparkDeviceQueue *queue, const SparkBackendCopySpec *s) {
	HostOperation op = {
		.kind = HOST_OP_COPY, .destination = HostPtr(s->destination, s->destination_offset),
		.source = HostPtr(s->source, s->source_offset), .bytes = s->bytes
	};
	return HostEnqueue(queue, &op, "copy_addresses");
}

SparkStatus SparkDeviceBackendFill(SparkDeviceQueue *q, const SparkDeviceAllocation *dst,
	uint64_t off, uint8_t val, uint64_t bytes) {
	HostOperation op = {
		.kind = HOST_OP_FILL, .destination = HostPtr(dst, off), .value = val, .bytes = bytes
	};
	return HostEnqueue(q, &op, "fill");
}

SparkStatus SparkBackendQueueCallback(SparkDeviceQueue *q, SparkDeviceHostFunction fn, void *ctx) {
	HostOperation op = { .kind = HOST_OP_CALLBACK, .function = fn, .context = ctx };
	return HostEnqueue(q, &op, "host_callback");
}

static SparkStatus HostWaitCond(pthread_cond_t *c, pthread_mutex_t *m,
	const uint64_t *done, uint64_t target, uint64_t timeout_ns) {
	struct timespec dl;
	if (timeout_ns && timeout_ns != SPARK_DEVICE_WAIT_FOREVER)
		HostDeadline(timeout_ns, &dl);
	while (*done < target) {
		if (!timeout_ns)
			return SPARK_STATUS_PENDING;
		if (timeout_ns == SPARK_DEVICE_WAIT_FOREVER)
			pthread_cond_wait(c, m);
		else if (pthread_cond_timedwait(c, m, &dl) == ETIMEDOUT && *done < target)
			return SPARK_STATUS_PENDING;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendQueueWait(SparkDeviceQueue *q, uint64_t seq, uint64_t timeout_ns) {
	HostQueue *h = q->backend;
	pthread_mutex_lock(&h->mutex);
	SparkStatus st = HostWaitCond(&h->progress, &h->mutex, &h->completed, seq, timeout_ns);
	pthread_mutex_unlock(&h->mutex);
	return st;
}

SparkStatus SparkDeviceBackendQueueCapture(SparkDeviceQueue *q, uint32_t capturing) {
	(void)capturing;
	return HostUnsup("queue_capture", q->owner, "the host backend records no queue into a graph");
}

uint32_t SparkBackendQueueDrain(SparkDeviceQueue *q, uint64_t *seq) {
	(void)q;
	(void)seq;
	return 0u;
}

uint64_t SparkDeviceBackendQueueCompleted(SparkDeviceQueue *q) {
	HostQueue *h = q->backend;
	pthread_mutex_lock(&h->mutex);
	uint64_t c = h->completed;
	pthread_mutex_unlock(&h->mutex);
	return c;
}

SparkStatus SparkDeviceBackendEventCreate(SparkDeviceEvent *event) {
	HostEvent *h = HostAnonMap(sizeof(*h));
	if (!h)
		return HostOom("event_create", "");
	pthread_mutex_init(&h->mutex, 0);
	pthread_cond_init(&h->done, 0);
	event->backend = h;
	return SPARK_STATUS_OK;
}

void SparkDeviceBackendEventDestroy(SparkDeviceEvent *event) {
	HostEvent *h = event->backend;
	if (!h)
		return;
	pthread_cond_destroy(&h->done);
	pthread_mutex_destroy(&h->mutex);
	munmap(h, sizeof(*h));
	event->backend = 0;
}

SparkStatus SparkDeviceBackendEventRecord(SparkDeviceEvent *event, SparkDeviceQueue *q) {
	HostEvent *h = event->backend;
	pthread_mutex_lock(&h->mutex);
	uint64_t gen = ++h->recorded;
	pthread_mutex_unlock(&h->mutex);
	HostOperation op = { .kind = HOST_OP_RECORD, .event = h, .generation = gen };
	SparkStatus st = HostEnqueue(q, &op, "event_record");
	if (st != SPARK_STATUS_OK) {
		pthread_mutex_lock(&h->mutex);
		h->recorded--;
		pthread_mutex_unlock(&h->mutex);
	}
	return st;
}

SparkStatus SparkBackendQueueWaitEvt(SparkDeviceQueue *q, SparkDeviceEvent *event) {
	HostEvent *h = event->backend;
	pthread_mutex_lock(&h->mutex);
	uint64_t gen = h->recorded;
	pthread_mutex_unlock(&h->mutex);
	HostOperation op = { .kind = HOST_OP_WAIT, .event = h, .generation = gen };
	return HostEnqueue(q, &op, "queue_wait_event");
}

SparkStatus SparkDeviceBackendEventWait(SparkDeviceEvent *event, uint64_t timeout_ns) {
	HostEvent *h = event->backend;
	pthread_mutex_lock(&h->mutex);
	SparkStatus st = HostWaitCond(&h->done, &h->mutex, &h->completed, h->recorded, timeout_ns);
	pthread_mutex_unlock(&h->mutex);
	return st;
}

SparkStatus SparkDeviceBackendEventElapsed(SparkDeviceEvent *start, SparkDeviceEvent *stop, uint64_t *ns) {
	HostEvent *a = start->backend, *b = stop->backend;
	pthread_mutex_lock(&a->mutex);
	uint64_t t0 = a->timestamp_ns;
	pthread_mutex_unlock(&a->mutex);
	pthread_mutex_lock(&b->mutex);
	uint64_t t1 = b->timestamp_ns;
	pthread_mutex_unlock(&b->mutex);
	if (t1 < t0)
		return HostBad("event_elapsed", "", 0, "the stop event completed before the start event");
	*ns = t1 - t0;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendLibraryLoad(SparkDeviceLibrary *lib, const char *path) {
	(void)path;
	return HostUnsup("library_load", lib->owner, "the host backend loads no device kernel libraries");
}

void SparkDeviceBackendLibraryUnload(SparkDeviceLibrary *lib) {
	lib->backend = 0;
}

SparkStatus SparkBackendKernelShort(SparkDeviceLibrary *lib, const char *name,
	char out[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u]) {
	(void)lib;
	(void)name;
	(void)out;
	return HostUnsup("kernel_create", 0, "the host backend takes kernel names of at most 64 bytes");
}

SparkStatus SparkDeviceBackendKernelCreate(SparkDeviceKernel *k, const char *name) {
	(void)k;
	return HostUnsup("kernel_create", name, "the host backend creates no device kernels");
}

void SparkDeviceBackendKernelDestroy(SparkDeviceKernel *k) {
	k->backend = 0;
}

SparkStatus SparkDeviceBackendKernelLaunch(SparkDeviceQueue *q, const SparkDeviceKernel *k,
	const SparkDeviceLaunch *l, SparkDeviceAllocation *const *a) {
	(void)q;
	(void)l;
	(void)a;
	return HostUnsup("kernel_launch", k->name, "the host backend launches no device kernels");
}

uint32_t SparkDeviceBackendProgramNative(void) {
	return 0u;
}

SparkStatus SparkDeviceBackendProgramReplay(SparkDeviceQueue *q) {
	(void)q;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendProgramBegin(SparkDeviceQueue *q, SparkDeviceProgram *p) {
	(void)q;
	(void)p;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendProgramPatch(SparkDeviceQueue *q, SparkDeviceProgram *p, SparkDevicePlace *pl) {
	(void)q;
	(void)pl;
	return SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR, "program_patch", p->name, 0,
		"this backend records programs in the device layer");
}

SparkStatus SparkDeviceBackendProgramEnd(SparkDeviceQueue *q, SparkDeviceProgram *p) {
	(void)q;
	return SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR, "program_finish", p->name, 0,
		"this backend records programs in the device layer");
}

SparkStatus SparkDeviceBackendProgramRun(SparkDeviceProgram *p, SparkDeviceQueue *q, const uint64_t *v) {
	(void)q;
	(void)v;
	return SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR, "program_run", p->name, 0,
		"this backend replays programs in the device layer");
}

uint32_t SparkBackendProgCopies(void) {
	return 0u;
}

SparkStatus SparkDeviceBackendProgramCompile(SparkDeviceQueue *q, SparkDeviceProgram *p) {
	(void)q;
	(void)p;
	return SPARK_STATUS_OK;
}

void SparkDeviceBackendProgramRelease(SparkDeviceProgram *p) {
	(void)p;
}

uint32_t SparkBackendTmapOnDev(void) {
	return 0u;
}

SparkStatus SparkBackendTmapEncode(const SparkDeviceTensorMapRequest *r, uint32_t n,
	SparkDeviceTensorMap *m, const char *owner) {
	(void)r;
	(void)n;
	(void)m;
	return HostUnsup("tensor_map", owner, "the host backend has no tensor maps");
}
