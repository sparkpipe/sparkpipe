#include <errno.h>
#include <fcntl.h>
#include "sparkpipe/spark_clock.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "runtime/device/device_backend.h"

#define HOST_CONSTANT_BYTES 4096u

typedef enum HostMemoryKind {
	HOST_MEMORY_ANONYMOUS = 1, HOST_MEMORY_HEAP = 2, HOST_MEMORY_BORROWED = 3, HOST_MEMORY_FILE = 4
} HostMemoryKind;

typedef struct HostAllocation {
	HostMemoryKind kind;
	uint8_t *data;
	void *mapping;
	uint64_t mapping_bytes;
	void *reservation;
	uint64_t reservation_bytes;
} HostAllocation;

typedef enum HostOperationKind {
	HOST_OPERATION_COPY = 1, HOST_OPERATION_FILL = 2, HOST_OPERATION_CALLBACK = 3, HOST_OPERATION_RECORD = 4,
	HOST_OPERATION_WAIT = 5
} HostOperationKind;

typedef struct HostEvent {
	pthread_mutex_t mutex;
	pthread_cond_t done;
	uint64_t recorded;
	uint64_t completed;
	uint64_t timestamp_ns;
} HostEvent;

typedef struct HostOperation {
	HostOperationKind kind;
	uint64_t sequence;
	uint8_t *destination;
	const uint8_t *source;
	uint64_t bytes;
	uint8_t value;
	SparkDeviceHostFunction function;
	void *context;
	HostEvent *event;
	uint64_t generation;
	struct HostOperation *next;
} HostOperation;

typedef struct HostQueue {
	pthread_t thread;
	pthread_mutex_t mutex;
	pthread_cond_t wake;
	pthread_cond_t progress;
	HostOperation *head;
	HostOperation *tail;
	uint64_t completed;
	uint32_t stop;
} HostQueue;

static _Atomic uint64_t host_page_bytes = 4096u;
static uint64_t HostPageBytes(void) {
	uint64_t p = atomic_load_explicit(&host_page_bytes,memory_order_relaxed);
	return(p != 0u ? p : 4096u);
}

static void HostDeadline(uint64_t timeout_ns, struct timespec *deadline) {
	uint64_t nanoseconds;
	clock_gettime(CLOCK_REALTIME,deadline);
	if ( timeout_ns > 3153600000000000000ull )
		timeout_ns = 3153600000000000000ull;
	nanoseconds = (uint64_t)deadline->tv_nsec + timeout_ns % 1000000000ull;
	deadline->tv_sec += (time_t)(timeout_ns / 1000000000ull + nanoseconds / 1000000000ull);
	deadline->tv_nsec = (int64_t)(nanoseconds % 1000000000ull);
}

static uint64_t HostRound(uint64_t bytes) {
	uint64_t p = HostPageBytes();
	return(bytes == 0u || bytes > (uint64_t)SIZE_MAX - (p - 1u) ? 0u : (bytes + p - 1u) / p * p);
}

SparkStatus SparkDeviceBackendInitialize(const SparkDeviceConfiguration *configuration,
	SparkDeviceProperties *properties)
{
	int64_t page = sysconf(_SC_PAGESIZE);
	int64_t processors = sysconf(_SC_NPROCESSORS_ONLN);
	int64_t pages = sysconf(_SC_PHYS_PAGES);
	uint64_t p = page > 0 ? (uint64_t)page : 4096u;
	if ( configuration->ordinal != 0u )
		return(SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND,"initialize","",0,"the host backend has one device, ordinal 0"));
	atomic_store_explicit(&host_page_bytes,p,memory_order_relaxed);
	snprintf(properties->backend,sizeof(properties->backend),"%s","host");
	snprintf(properties->target,sizeof(properties->target),"%s","host");
	snprintf(properties->name,sizeof(properties->name),"%s","host queues");
	properties->page_bytes = (uint32_t)p;
	properties->compute_units = processors > 0 ? (uint32_t)processors : 1u;
	properties->simd_width = 32u;
	properties->memory_budget_bytes = configuration->memory_budget_bytes != 0u ? configuration->memory_budget_bytes :
		(pages > 0 ? (uint64_t)pages * p : 0u);
	properties->max_buffer_bytes = 1ull << 44;
	properties->properties = SPARK_DEVICE_PROPERTY_PROGRAMS;
	properties->max_constant_bytes = HOST_CONSTANT_BYTES;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendShutdown(void) { return(SPARK_STATUS_OK); }

#define HOST_INSTANCE 1u
#define HOST_RECOMMENDED_GRANULARITY (2ull << 20)

typedef struct HostRange {
	uint64_t base, bytes;
	uint32_t writable;
} HostRange;
typedef struct HostRanges {
	HostRange *ranges;
	uint32_t count, capacity;
} HostRanges;

static pthread_mutex_t host_shared_mutex = PTHREAD_MUTEX_INITIALIZER;
static HostRanges host_reservations;
static HostRanges host_mappings;
static uint32_t host_shared_serial;

SparkStatus SparkDeviceBackendThreadInstance(SparkDeviceInstance *instance) {
	*instance = HOST_INSTANCE;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendThreadBind(SparkDeviceInstance instance) {
	if ( instance != HOST_INSTANCE )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"thread_bind","",0,
			"not the instance this device layer returned"));
	return(SPARK_STATUS_OK);
}

static uint32_t HostAligned(uint64_t value) { return(value % HostPageBytes() == 0u ? 1u : 0u); }

static int32_t HostRangeAt(const HostRanges *ranges, uint64_t base, uint64_t bytes, uint32_t exact) {
	uint32_t index;
	for (index=0u; index<ranges->count; index++) {
		const HostRange *range = &ranges->ranges[index];
		if ( exact != 0u && range->base == base && range->bytes == bytes ) return((int32_t)index);
		if ( exact == 0u && base >= range->base && bytes <= range->bytes &&
			base - range->base <= range->bytes - bytes )
			return((int32_t)index);
	}
	return(-1);
}

static uint32_t HostRangeOverlaps(const HostRanges *ranges, uint64_t base, uint64_t bytes) {
	uint32_t index;
	if ( bytes == 0u ) return(0u);
	for (index=0u; index<ranges->count; index++) {
		const HostRange *r = &ranges->ranges[index];
		if ( r->bytes != 0u && (base <= r->base ? r->base - base < bytes : base - r->base < r->bytes) ) return(1u);
	}
	return(0u);
}

static uint32_t HostRangeAdd(HostRanges *ranges, uint64_t base, uint64_t bytes) {
	if ( ranges->count == ranges->capacity ) {
		const size_t cur_cap = ranges->capacity;
		if ( ranges->capacity > UINT32_MAX / 2u || cur_cap > SIZE_MAX / (2u * sizeof(HostRange)) ) { return(0u); }
		const uint32_t capacity = ranges->capacity != 0u ? ranges->capacity * 2u : 16u;
		HostRange *grown = (HostRange *)realloc(ranges->ranges,(size_t)capacity * sizeof(*grown));
		if ( grown == 0 ) return(0u);
		ranges->ranges = grown;
		ranges->capacity = capacity;
	}
	ranges->ranges[ranges->count].base = base;
	ranges->ranges[ranges->count].bytes = bytes;
	ranges->ranges[ranges->count].writable = 0u;
	ranges->count++;
	return(1u);
}

static void HostRangeRemove(HostRanges *ranges, uint32_t index) {
	ranges->ranges[index] = ranges->ranges[ranges->count - 1u];
	ranges->count--;
}

static uint32_t HostMappingsCover(uint64_t base, uint64_t bytes) {
	uint64_t covered = 0u;
	uint32_t index;
	if ( bytes == 0u || base > UINT64_MAX - bytes ) return(0u);
	for (index=0u; index<host_mappings.count; index++) {
		const HostRange *range = &host_mappings.ranges[index];
		if ( range->bytes != 0u && (base <= range->base ? range->base - base < bytes : base - range->base < range->bytes) ) {
			if ( range->base < base || range->bytes > bytes - (range->base - base) ) return(0u);
			covered += range->bytes;
		}
	}
	return(covered == bytes ? 1u : 0u);
}

static uint32_t HostMappingsSpan(uint64_t base, uint64_t bytes) {
	uint64_t covered = 0u, limit;
	uint32_t index;
	if ( bytes == 0u || base > UINT64_MAX - bytes ) return(0u);
	limit = base + bytes;
	for (index=0u; index<host_mappings.count; index++) {
		const HostRange *range = &host_mappings.ranges[index];
		const uint64_t r_end = range->bytes <= UINT64_MAX - range->base ? range->base + range->bytes : UINT64_MAX;
		const uint64_t start = range->base > base ? range->base : base, end = r_end < limit ? r_end : limit;
		if ( end > start ) covered += end - start;
	}
	return(covered == bytes ? 1u : 0u);
}

static int32_t HostMemoryFd(SparkDeviceMemoryHandle memory) {
	return(memory > 0u && memory <= (SparkDeviceMemoryHandle)INT32_MAX + 1u ? (int32_t)(memory - 1u) : -1);
}

static uint64_t HostMemoryBytes(int32_t fd) {
	struct stat status;
	return(fd >= 0 && fstat(fd,&status) == 0 && status.st_size > 0 ? (uint64_t)status.st_size : 0u);
}

SparkStatus SparkDeviceBackendMemoryGranularity(uint32_t granularity, uint64_t *bytes) {
	uint64_t p = HostPageBytes();
	*bytes = granularity == SPARK_DEVICE_GRANULARITY_RECOMMENDED &&
		HOST_RECOMMENDED_GRANULARITY > p ? HOST_RECOMMENDED_GRANULARITY : p;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryCreate(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner) {
	char name[32];
	int32_t fd;
	if ( bytes == 0u || HostAligned(bytes) == 0u )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_create",owner,0,
			"the size is not a multiple of the minimum granularity"));
	snprintf(name,sizeof(name),"/spk%u.%u",(uint32_t)getpid(),__atomic_add_fetch(&host_shared_serial,1u,__ATOMIC_RELAXED));
	fd = shm_open(name,O_RDWR | O_CREAT | O_EXCL,0600);
	if ( fd < 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"memory_create",owner,errno,"shm_open failed"));
	(void)shm_unlink(name);
	if ( ftruncate(fd,(off_t)bytes) != 0 ) {
		const int32_t error = errno;
		(void)close(fd);
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"memory_create",owner,error,
			"ftruncate of the shared memory failed"));
	}
	*memory = (SparkDeviceMemoryHandle)fd + 1u;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryRelease(SparkDeviceMemoryHandle memory) {
	const int32_t fd = HostMemoryFd(memory);
	if ( HostMemoryBytes(fd) == 0u || close(fd) != 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_release","",errno,"not a memory handle"));
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryExport(SparkDeviceMemoryHandle memory, int32_t *fd) {
	const int32_t own = HostMemoryFd(memory);
	const int32_t exported = HostMemoryBytes(own) != 0u ? dup(own) : -1;
	if ( exported < 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_export","",errno,"not a memory handle"));
	*fd = exported;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryImport(SparkDeviceMemoryHandle *memory, int32_t fd, const char *owner) {
	const int32_t imported = HostMemoryBytes(fd) != 0u ? dup(fd) : -1;
	if ( imported < 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_import",owner,errno,
			"not an exported memory file descriptor"));
	*memory = (SparkDeviceMemoryHandle)imported + 1u;
	return(SPARK_STATUS_OK);
}

SparkStatus DeviceMemoryCreateHost(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner) {
	(void)memory;
	(void)bytes;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_create_host",owner,0,
		"the host backend has no exportable host memory"));
}

SparkStatus SparkDeviceBackendAddressReserve(SparkDeviceAddress *address, uint64_t bytes, const char *owner) {
	void *base;
	uint32_t recorded;
	if ( bytes == 0u || (uint64_t)(size_t)bytes != bytes || HostAligned(bytes) == 0u ) {
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"address_reserve",owner,0,
			"the size is not a multiple of the minimum granularity")); }
	base = mmap(0,(size_t)bytes,PROT_NONE,MAP_PRIVATE | MAP_ANON | MAP_NORESERVE,-1,0);
	if ( base == MAP_FAILED )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"address_reserve",owner,errno,
			"mmap of the reservation failed"));
	pthread_mutex_lock(&host_shared_mutex);
	recorded = HostRangeAdd(&host_reservations,(uint64_t)(uintptr_t)base,bytes);
	pthread_mutex_unlock(&host_shared_mutex);
	if ( recorded == 0u ) {
		(void)munmap(base,(size_t)bytes);
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"address_reserve",owner,ENOMEM,
			"out of host memory for the reservation record"));
	}
	*address = (SparkDeviceAddress)(uintptr_t)base;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendAddressRelease(SparkDeviceAddress address, uint64_t bytes) {
	SparkStatus status = SPARK_STATUS_OK;
	int32_t index;
	pthread_mutex_lock(&host_shared_mutex);
	index = HostRangeAt(&host_reservations,address,bytes,1u);
	if ( index < 0 )
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"address_release","",0,"not a reserved range");
	else if ( HostRangeOverlaps(&host_mappings,address,bytes) != 0u )
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"address_release","",0,"the range still has mappings");
	else if ( munmap((void *)(uintptr_t)address,(size_t)bytes) != 0 )
		status = SparkDeviceRecordError(SPARK_STATUS_IO_ERROR,"address_release","",errno,"munmap of the reservation failed");
	else
		HostRangeRemove(&host_reservations,(uint32_t)index);
	pthread_mutex_unlock(&host_shared_mutex);
	return(status);
}

SparkStatus SparkDeviceBackendMemoryMap(SparkDeviceAddress address, uint64_t bytes, SparkDeviceMemoryHandle memory,
	uint64_t offset, uint32_t access)
{
	const int32_t fd = HostMemoryFd(memory);
	const uint64_t object_bytes = HostMemoryBytes(fd);
	const int32_t protection = (access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) != 0u ? PROT_READ | PROT_WRITE : PROT_READ;
	SparkStatus status = SPARK_STATUS_OK;
	pthread_mutex_lock(&host_shared_mutex);
	if ( object_bytes == 0u ) {
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,"not a memory handle");
	} else if ( bytes == 0u || (uint64_t)(size_t)bytes != bytes || HostAligned(address) == 0u ) {
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,
			"the range is unaligned or runs past the memory");
	} else if ( HostAligned(bytes) == 0u || HostAligned(offset) == 0u || offset > object_bytes ||
		bytes > object_bytes - offset ) {
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,
			"the range is unaligned or runs past the memory");
	} else if ( HostRangeAt(&host_reservations,address,bytes,0u) < 0 ) {
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,
			"the range is not inside one reservation");
	} else if ( HostRangeOverlaps(&host_mappings,address,bytes) != 0u ) {
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,"the range is already mapped");
	} else if ( mmap((void *)(uintptr_t)address,(size_t)bytes,protection,MAP_SHARED | MAP_FIXED,fd,
		(off_t)offset) == MAP_FAILED ) {
		status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"memory_map","",errno,"mmap of the memory failed");
	} else if ( HostRangeAdd(&host_mappings,address,bytes) == 0u ) {
		(void)mmap((void *)(uintptr_t)address,(size_t)bytes,PROT_NONE,MAP_PRIVATE | MAP_ANON | MAP_FIXED | MAP_NORESERVE,-1,
			0);
		status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"memory_map","",ENOMEM,
			"out of host memory for the mapping record");
	} else {
		host_mappings.ranges[host_mappings.count - 1u].writable = (access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) != 0u ?
			1u : 0u; }
	pthread_mutex_unlock(&host_shared_mutex);
	return(status);
}

SparkStatus SparkDeviceBackendMemoryUnmap(SparkDeviceAddress address, uint64_t bytes) {
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t index = 0u;
	pthread_mutex_lock(&host_shared_mutex);
	if ( HostMappingsCover(address,bytes) == 0u )
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_unmap","",0,
			"the range is not exactly a set of whole mappings");
	else if ( mmap((void *)(uintptr_t)address,(size_t)bytes,PROT_NONE,MAP_PRIVATE | MAP_ANON | MAP_FIXED | MAP_NORESERVE,
		-1,0) == MAP_FAILED )
		status = SparkDeviceRecordError(SPARK_STATUS_IO_ERROR,"memory_unmap","",errno,"restoring the reservation failed");
	while ( status == SPARK_STATUS_OK && index < host_mappings.count ) {
		const HostRange *range = &host_mappings.ranges[index];
		if ( range->base >= address && range->base < address + bytes )
			HostRangeRemove(&host_mappings,index);
		else
			index++;
	}
	pthread_mutex_unlock(&host_shared_mutex);
	return(status);
}

static SparkStatus HostReserve(SparkDeviceAllocation *allocation, HostAllocation *host, const char *operation) {
	host->reservation_bytes = HostRound(allocation->bytes);
	host->reservation = host->reservation_bytes != 0u ?
		mmap(0,(size_t)host->reservation_bytes,PROT_NONE,MAP_PRIVATE | MAP_ANON,-1,0) : MAP_FAILED;
	if ( host->reservation == MAP_FAILED ) {
		host->reservation = 0;
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,operation,allocation->owner,
			host->reservation_bytes != 0u ? errno : ENOMEM,"cannot reserve the device address range"));
	}
	allocation->device = (SparkDeviceAddress)(uintptr_t)host->reservation;
	return(SPARK_STATUS_OK);
}

static void HostReleaseRecord(HostAllocation *host) {
	if ( host->reservation != 0 )
		munmap(host->reservation,(size_t)host->reservation_bytes);
	if ( host->kind == HOST_MEMORY_ANONYMOUS || host->kind == HOST_MEMORY_FILE ) {
		if ( host->mapping != 0 )
			munmap(host->mapping,(size_t)host->mapping_bytes);
	} else if ( host->kind == HOST_MEMORY_HEAP )
		free(host->data);
	free(host);
}

SparkStatus SparkDeviceBackendAllocate(SparkDeviceAllocation *allocation) {
	HostAllocation *host = (HostAllocation *)calloc(1u,sizeof(*host));
	SparkStatus status;
	if ( host == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",allocation->owner,ENOMEM,
			"out of host memory"));
	if ( allocation->space == SPARK_DEVICE_SPACE_HOST_PAGEABLE ) {
		host->kind = HOST_MEMORY_HEAP;
		host->data = (uint8_t *)calloc(1u,(size_t)allocation->bytes);
		if ( host->data == 0 ) {
			HostReleaseRecord(host);
			return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",allocation->owner,ENOMEM,
				"out of host memory"));
		}
		allocation->host = host->data;
		allocation->device = 0u;
		allocation->backend = host;
		return(SPARK_STATUS_OK);
	}
	host->kind = HOST_MEMORY_ANONYMOUS;
	host->mapping_bytes = HostRound(allocation->bytes);
	host->mapping = host->mapping_bytes != 0u ?
		mmap(0,(size_t)host->mapping_bytes,PROT_READ | PROT_WRITE,MAP_PRIVATE | MAP_ANON,-1,0) : MAP_FAILED;
	if ( host->mapping == MAP_FAILED ) {
		int32_t err = host->mapping_bytes != 0u ? errno : ENOMEM;
		host->mapping = 0;
		HostReleaseRecord(host);
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",allocation->owner,err,"out of host memory"));
	}
	host->data = (uint8_t *)host->mapping;
	status = HostReserve(allocation,host,"allocate");
	if ( status != SPARK_STATUS_OK ) {
		HostReleaseRecord(host);
		return(status);
	}
	allocation->host = allocation->space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE ? 0 : host->data;
	allocation->backend = host;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendRegister(SparkDeviceAllocation *allocation, void *memory) {
	HostAllocation *host = (HostAllocation *)calloc(1u,sizeof(*host));
	SparkStatus status;
	if ( host == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"register",allocation->owner,ENOMEM,
			"out of host memory"));
	host->kind = HOST_MEMORY_BORROWED;
	host->data = (uint8_t *)memory;
	status = HostReserve(allocation,host,"register");
	if ( status != SPARK_STATUS_OK ) {
		HostReleaseRecord(host);
		return(status);
	}
	allocation->host = memory;
	allocation->backend = host;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendAdopt(SparkDeviceAllocation *allocation) {
	HostAllocation *host;
	uint32_t mapped;
	pthread_mutex_lock(&host_shared_mutex);
	mapped = allocation->host == 0 && allocation->space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE &&
		(HostMappingsSpan(allocation->device,allocation->bytes) != 0u ||
			HostRangeAt(&host_reservations,allocation->device,allocation->bytes,0u) >= 0) ? 1u : 0u;
	pthread_mutex_unlock(&host_shared_mutex);
	if ( mapped == 0u )
		return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"adopt",allocation->owner,0,
			"the host backend adopts only device-private ranges inside one of its reservations or across its mappings"));
	host = (HostAllocation *)calloc(1u,sizeof(*host));
	if ( host == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"adopt",allocation->owner,ENOMEM,"out of host memory"));
	host->kind = HOST_MEMORY_BORROWED;
	host->data = (uint8_t *)(uintptr_t)allocation->device;
	allocation->backend = host;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMapFile(SparkDeviceAllocation *allocation, int32_t fd, uint64_t offset) {
	HostAllocation *host = (HostAllocation *)calloc(1u,sizeof(*host));
	uint64_t p = HostPageBytes(), aligned = offset / p * p;
	SparkStatus status;
	if ( host == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"map_file",allocation->owner,ENOMEM,
			"out of host memory"));
	host->kind = HOST_MEMORY_FILE;
	host->mapping_bytes = offset - aligned <= UINT64_MAX - allocation->bytes ?
		HostRound(offset - aligned + allocation->bytes) : 0u;
	host->mapping = host->mapping_bytes != 0u ?
		mmap(0,(size_t)host->mapping_bytes,PROT_READ,MAP_SHARED,fd,(off_t)aligned) : MAP_FAILED;
	if ( host->mapping == MAP_FAILED ) {
		int32_t error = host->mapping_bytes != 0u ? errno : ENOMEM;
		host->mapping = 0;
		HostReleaseRecord(host);
		return(SparkDeviceRecordError(error == ENOMEM ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_INVALID_ARGUMENT,
			"map_file",allocation->owner,error,"cannot map the file range"));
	}
	host->data = (uint8_t *)host->mapping + (offset - aligned);
	status = HostReserve(allocation,host,"map_file");
	if ( status != SPARK_STATUS_OK ) {
		HostReleaseRecord(host);
		return(status);
	}
	allocation->host = host->data;
	allocation->backend = host;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendRelease(SparkDeviceAllocation *allocation) {
	if ( allocation->backend != 0 )
		HostReleaseRecord((HostAllocation *)allocation->backend);
	allocation->backend = 0;
}

static void HostRun(HostQueue *queue, HostOperation *operation) {
	if ( operation->kind == HOST_OPERATION_COPY )
		memcpy(operation->destination,operation->source,(size_t)operation->bytes);
	else if ( operation->kind == HOST_OPERATION_FILL )
		memset(operation->destination,operation->value,(size_t)operation->bytes);
	else if ( operation->kind == HOST_OPERATION_CALLBACK )
		operation->function(operation->context);
	else if ( operation->kind == HOST_OPERATION_RECORD ) {
		pthread_mutex_lock(&queue->mutex);
		queue->completed = operation->sequence;
		pthread_cond_broadcast(&queue->progress);
		pthread_mutex_unlock(&queue->mutex);
		pthread_mutex_lock(&operation->event->mutex);
		if ( operation->event->completed < operation->generation ) {
			operation->event->completed = operation->generation;
			operation->event->timestamp_ns = SparkMonotonicNs();
		}
		pthread_cond_broadcast(&operation->event->done);
		pthread_mutex_unlock(&operation->event->mutex);
	} else if ( operation->kind == HOST_OPERATION_WAIT ) {
		pthread_mutex_lock(&operation->event->mutex);
		while ( operation->event->completed < operation->generation )
			pthread_cond_wait(&operation->event->done,&operation->event->mutex);
		pthread_mutex_unlock(&operation->event->mutex);
	}
}

static void *HostWorker(void *argument) {
	HostQueue *queue = (HostQueue *)argument;
	pthread_mutex_lock(&queue->mutex);
	for ( ;; ) {
		HostOperation *operation;
		while ( queue->head == 0 && queue->stop == 0u )
			pthread_cond_wait(&queue->wake,&queue->mutex);
		if ( queue->head == 0 ) break;
		operation = queue->head;
		queue->head = operation->next;
		if ( queue->head == 0 )
			queue->tail = 0;
		pthread_mutex_unlock(&queue->mutex);
		HostRun(queue,operation);
		pthread_mutex_lock(&queue->mutex);
		queue->completed = operation->sequence;
		pthread_cond_broadcast(&queue->progress);
		free(operation);
	}
	pthread_mutex_unlock(&queue->mutex);
	return(0);
}

SparkStatus SparkDeviceBackendQueueCreate(SparkDeviceQueue *queue) {
	HostQueue *host = (HostQueue *)calloc(1u,sizeof(*host));
	int32_t error;
	if ( host == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"queue_create",queue->owner,ENOMEM,
			"out of host memory"));
	pthread_mutex_init(&host->mutex,0);
	pthread_cond_init(&host->wake,0);
	pthread_cond_init(&host->progress,0);
	error = pthread_create(&host->thread,0,HostWorker,host);
	if ( error != 0 ) {
		pthread_cond_destroy(&host->progress);
		pthread_cond_destroy(&host->wake);
		pthread_mutex_destroy(&host->mutex);
		free(host);
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"queue_create",queue->owner,error,
			"cannot start the queue worker"));
	}
	queue->backend = host;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendQueueAdopt(SparkDeviceQueue *queue, void *native) {
	(void)native;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"queue_adopt",queue->owner,0,
		"the host backend runs only the queues it created"));
}

void SparkDeviceBackendQueueDestroy(SparkDeviceQueue *queue) {
	HostQueue *host = (HostQueue *)queue->backend;
	if ( host == 0 ) return;
	pthread_mutex_lock(&host->mutex);
	host->stop = 1u;
	pthread_cond_broadcast(&host->wake);
	pthread_mutex_unlock(&host->mutex);
	pthread_join(host->thread,0);
	pthread_cond_destroy(&host->progress);
	pthread_cond_destroy(&host->wake);
	pthread_mutex_destroy(&host->mutex);
	free(host);
	queue->backend = 0;
}

static SparkStatus HostEnqueue(SparkDeviceQueue *queue, HostOperation *operation, const char *name) {
	HostQueue *host = (HostQueue *)queue->backend;
	HostOperation *copy = (HostOperation *)malloc(sizeof(*copy));
	if ( copy == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,name,queue->owner,ENOMEM,"out of host memory"));
	*copy = *operation;
	copy->sequence = queue->submitted;
	copy->next = 0;
	pthread_mutex_lock(&host->mutex);
	if ( host->tail != 0 )
		host->tail->next = copy;
	else
		host->head = copy;
	host->tail = copy;
	pthread_cond_signal(&host->wake);
	pthread_mutex_unlock(&host->mutex);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendCopy(SparkDeviceQueue *queue, SparkDeviceDirection direction,
	const SparkDeviceAllocation *destination, uint64_t destination_offset,
	const SparkDeviceAllocation *source, uint64_t source_offset, uint64_t bytes) {
	HostOperation operation;
	(void)direction;
	memset(&operation,0,sizeof(operation));
	operation.kind = HOST_OPERATION_COPY;
	operation.destination = ((HostAllocation *)destination->backend)->data + destination_offset;
	operation.source = ((HostAllocation *)source->backend)->data + source_offset;
	operation.bytes = bytes;
	return(HostEnqueue(queue,&operation,"copy"));
}

static uint32_t HostSpanStep(const HostRanges *ranges, uint64_t *reached, uint32_t write) {
	for (uint32_t index = 0u; index < ranges->count; index++) {
		const HostRange *range = &ranges->ranges[index];
		if ( range->base > *reached || *reached - range->base >= range->bytes ) continue;
		if ( write != 0u && range->writable == 0u ) continue;
		*reached = range->bytes <= UINT64_MAX - range->base ? range->base + range->bytes : UINT64_MAX;
		return(1u);
	}
	return(0u);
}

static uint32_t HostSpanned(const HostRanges *ranges, uint64_t base, uint64_t bytes, uint32_t write) {
	uint64_t reached = base;
	if ( bytes == 0u || base > UINT64_MAX - bytes ) return(0u);
	while ( reached < base + bytes && HostSpanStep(ranges,&reached,write) != 0u ) {
	}
	return(reached >= base + bytes ? 1u : 0u);
}

uint32_t SparkDeviceBackendAddressMapped(SparkDeviceAddress address, uint64_t bytes, uint32_t write) {
	uint32_t mapped;
	pthread_mutex_lock(&host_shared_mutex);
	mapped = HostSpanned(&host_mappings,address,bytes,write);
	pthread_mutex_unlock(&host_shared_mutex);
	return(mapped);
}

uint32_t SparkDeviceBackendAddressOwned(SparkDeviceAddress address, uint64_t bytes) {
	uint32_t owned;
	pthread_mutex_lock(&host_shared_mutex);
	owned = HostRangeOverlaps(&host_reservations,address,bytes);
	pthread_mutex_unlock(&host_shared_mutex);
	return(owned);
}

SparkStatus SparkDeviceBackendCopyMapped(SparkDeviceQueue *queue, const SparkDeviceAllocation *destination,
	uint64_t destination_at,
	const SparkDeviceAllocation *source, uint64_t source_at, uint64_t bytes) {
	HostOperation operation;
	memset(&operation,0,sizeof(operation));
	operation.kind = HOST_OPERATION_COPY;
	operation.destination = destination != 0 ?
		((HostAllocation *)destination->backend)->data + destination_at : (uint8_t *)(uintptr_t)destination_at;
	operation.source = source != 0 ?
		((HostAllocation *)source->backend)->data + source_at : (const uint8_t *)(uintptr_t)source_at;
	operation.bytes = bytes;
	return(HostEnqueue(queue,&operation,"copy_addresses"));
}

SparkStatus SparkDeviceBackendFill(SparkDeviceQueue *queue, const SparkDeviceAllocation *destination,
	uint64_t offset, uint8_t value, uint64_t bytes)
{
	HostOperation operation;
	memset(&operation,0,sizeof(operation));
	operation.kind = HOST_OPERATION_FILL;
	operation.destination = ((HostAllocation *)destination->backend)->data + offset;
	operation.value = value;
	operation.bytes = bytes;
	return(HostEnqueue(queue,&operation,"fill"));
}

SparkStatus DeviceQueueHostCallback(SparkDeviceQueue *queue, SparkDeviceHostFunction function, void *context) {
	HostOperation operation;
	memset(&operation,0,sizeof(operation));
	operation.kind = HOST_OPERATION_CALLBACK;
	operation.function = function;
	operation.context = context;
	return(HostEnqueue(queue,&operation,"host_callback"));
}

SparkStatus SparkDeviceBackendQueueWait(SparkDeviceQueue *queue, uint64_t sequence, uint64_t timeout_ns) {
	HostQueue *host = (HostQueue *)queue->backend;
	struct timespec deadline;
	SparkStatus status = SPARK_STATUS_OK;
	if ( timeout_ns != 0u && timeout_ns != SPARK_DEVICE_WAIT_FOREVER )
		HostDeadline(timeout_ns,&deadline);
	pthread_mutex_lock(&host->mutex);
	while ( host->completed < sequence ) {
		if ( timeout_ns == 0u ) {
			status = SPARK_STATUS_PENDING;
			break;
		}
		if ( timeout_ns == SPARK_DEVICE_WAIT_FOREVER )
			pthread_cond_wait(&host->progress,&host->mutex);
		else if ( pthread_cond_timedwait(&host->progress,&host->mutex,&deadline) == ETIMEDOUT &&
			host->completed < sequence ) {
			status = SPARK_STATUS_PENDING;
			break;
		}
	}
	pthread_mutex_unlock(&host->mutex);
	return(status);
}

SparkStatus SparkDeviceBackendQueueCapture(SparkDeviceQueue *queue, uint32_t capturing) {
	(void)capturing;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"queue_capture",queue->owner,0,
		"the host backend records no queue into a graph"));
}

uint32_t SparkDeviceQueueNeedsDrain(SparkDeviceQueue *queue, uint64_t *target_sequence) {
	(void)queue;
	(void)target_sequence;
	return(0u);
}

uint64_t SparkDeviceBackendQueueCompleted(SparkDeviceQueue *queue) {
	HostQueue *host = (HostQueue *)queue->backend;
	uint64_t completed;
	pthread_mutex_lock(&host->mutex);
	completed = host->completed;
	pthread_mutex_unlock(&host->mutex);
	return(completed);
}

SparkStatus SparkDeviceBackendEventCreate(SparkDeviceEvent *event) {
	HostEvent *host = (HostEvent *)calloc(1u,sizeof(*host));
	if ( host == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"event_create","",ENOMEM,"out of host memory"));
	pthread_mutex_init(&host->mutex,0);
	pthread_cond_init(&host->done,0);
	event->backend = host;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendEventDestroy(SparkDeviceEvent *event) {
	HostEvent *host = (HostEvent *)event->backend;
	if ( host == 0 ) return;
	pthread_cond_destroy(&host->done);
	pthread_mutex_destroy(&host->mutex);
	free(host);
	event->backend = 0;
}

SparkStatus SparkDeviceBackendEventRecord(SparkDeviceEvent *event, SparkDeviceQueue *queue) {
	HostEvent *host = (HostEvent *)event->backend;
	HostOperation operation;
	SparkStatus status;
	memset(&operation,0,sizeof(operation));
	operation.kind = HOST_OPERATION_RECORD;
	operation.event = host;
	pthread_mutex_lock(&host->mutex);
	operation.generation = ++host->recorded;
	pthread_mutex_unlock(&host->mutex);
	status = HostEnqueue(queue,&operation,"event_record");
	if ( status != SPARK_STATUS_OK ) {
		pthread_mutex_lock(&host->mutex);
		host->recorded--;
		pthread_mutex_unlock(&host->mutex);
	}
	return(status);
}

SparkStatus DeviceQueueWaitEvent(SparkDeviceQueue *queue, SparkDeviceEvent *event) {
	HostEvent *host = (HostEvent *)event->backend;
	HostOperation operation;
	memset(&operation,0,sizeof(operation));
	operation.kind = HOST_OPERATION_WAIT;
	operation.event = host;
	pthread_mutex_lock(&host->mutex);
	operation.generation = host->recorded;
	pthread_mutex_unlock(&host->mutex);
	return(HostEnqueue(queue,&operation,"queue_wait_event"));
}

SparkStatus SparkDeviceBackendEventWait(SparkDeviceEvent *event, uint64_t timeout_ns) {
	HostEvent *host = (HostEvent *)event->backend;
	struct timespec deadline;
	SparkStatus status = SPARK_STATUS_OK;
	if ( timeout_ns != 0u && timeout_ns != SPARK_DEVICE_WAIT_FOREVER )
		HostDeadline(timeout_ns,&deadline);
	pthread_mutex_lock(&host->mutex);
	while ( host->completed < host->recorded ) {
		if ( timeout_ns == 0u ) {
			status = SPARK_STATUS_PENDING;
			break;
		}
		if ( timeout_ns == SPARK_DEVICE_WAIT_FOREVER )
			pthread_cond_wait(&host->done,&host->mutex);
		else if ( pthread_cond_timedwait(&host->done,&host->mutex,&deadline) == ETIMEDOUT &&
			host->completed < host->recorded ) {
			status = SPARK_STATUS_PENDING;
			break;
		}
	}
	pthread_mutex_unlock(&host->mutex);
	return(status);
}

SparkStatus SparkDeviceBackendEventElapsed(SparkDeviceEvent *start, SparkDeviceEvent *stop, uint64_t *nanoseconds) {
	HostEvent *first = (HostEvent *)start->backend, *second = (HostEvent *)stop->backend;
	uint64_t begin, end;
	pthread_mutex_lock(&first->mutex);
	begin = first->timestamp_ns;
	pthread_mutex_unlock(&first->mutex);
	pthread_mutex_lock(&second->mutex);
	end = second->timestamp_ns;
	pthread_mutex_unlock(&second->mutex);
	if ( end < begin )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"event_elapsed","",0,
			"the stop event completed before the start event"));
	*nanoseconds = end - begin;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendLibraryLoad(SparkDeviceLibrary *library, const char *path) {
	(void)path;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"library_load",library->owner,0,
		"the host backend loads no device kernel libraries"));
}

void SparkDeviceBackendLibraryUnload(SparkDeviceLibrary *library) { library->backend = 0; }

SparkStatus SparkDeviceKernelShortName(SparkDeviceLibrary *library, const char *name,
	char short_name[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u])
{
	(void)library;
	(void)name;
	(void)short_name;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"kernel_create",0,0,
		"the host backend takes kernel names of at most 64 bytes"));
}

SparkStatus SparkDeviceBackendKernelCreate(SparkDeviceKernel *kernel, const char *name) {
	(void)kernel;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"kernel_create",name,0,
		"the host backend creates no device kernels"));
}

void SparkDeviceBackendKernelDestroy(SparkDeviceKernel *kernel) { kernel->backend = 0; }

SparkStatus SparkDeviceBackendKernelLaunch(SparkDeviceQueue *queue, const SparkDeviceKernel *kernel,
	const SparkDeviceLaunch *launch,
	SparkDeviceAllocation *const *allocations) {
	(void)queue;
	(void)launch;
	(void)allocations;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"kernel_launch",kernel->name,0,
		"the host backend launches no device kernels"));
}

uint32_t SparkDeviceBackendProgramNative(void) { return(0u); }

SparkStatus SparkDeviceBackendProgramReplay(SparkDeviceQueue *queue) {
	(void)queue;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendProgramBegin(SparkDeviceQueue *queue, SparkDeviceProgram *program) {
	(void)queue;
	(void)program;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendProgramPatch(SparkDeviceQueue *queue, SparkDeviceProgram *program,
	SparkDevicePlace *place)
{
	(void)queue;
	(void)place;
	return(SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR,"program_patch",program->name,0,
		"this backend records programs in the device layer"));
}

SparkStatus SparkDeviceBackendProgramEnd(SparkDeviceQueue *queue, SparkDeviceProgram *program) {
	(void)queue;
	return(SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR,"program_finish",program->name,0,
		"this backend records programs in the device layer"));
}

SparkStatus SparkDeviceBackendProgramRun(SparkDeviceProgram *program, SparkDeviceQueue *queue, const uint64_t *values) {
	(void)queue;
	(void)values;
	return(SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR,"program_run",program->name,0,
		"this backend replays programs in the device layer"));
}

uint32_t SparkDeviceProgramLowersCopies(void) { return(0u); }

SparkStatus SparkDeviceBackendProgramCompile(SparkDeviceQueue *queue, SparkDeviceProgram *program) {
	(void)queue;
	(void)program;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendProgramRelease(SparkDeviceProgram *program) { (void)program; }

uint32_t SparkDeviceMapOnDevice(void) { return(0u); }

SparkStatus DeviceTensorMapEncode(const SparkDeviceTensorMapRequest *requests, uint32_t count,
	SparkDeviceTensorMap *maps, const char *owner)
{
	(void)requests;
	(void)count;
	(void)maps;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"tensor_map",owner,0,"the host backend has no tensor maps"));
}
