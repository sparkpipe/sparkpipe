#pragma once
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_gpu.h"
#include "runtime/device/nvrm/nvrm_host.h"
#include "runtime/device/nvrm/nvrm_image.h"
#include "runtime/device/nvrm/nvrm_launch.h"
#include "runtime/device/nvrm/nvrm_register_util.h"
#include "runtime/device/nvrm/nvrm_resources.h"
#include "runtime/device/nvrm/nvrm_occupancy.h"
#include "runtime/device/nvrm/nvrm_wait.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"

#define NVRM_ALLOC_POOL_MAX 16384u
#define NVRM_QUEUE_POOL_MAX 256u
#define NVRM_EVENT_POOL_MAX 4096u
#define NVRM_LIBRARY_POOL_MAX 256u
#define NVRM_KERNEL_POOL_MAX 16384u
#define NVRM_IMAGE_POOL_MAX 512u
#define NVRM_PAGEABLE_SMALL_BYTES 4096u

typedef struct NvrmFreeLink {
	struct NvrmFreeLink *next;
} NvrmFreeLink;

typedef struct NvrmPool {
	NvrmFreeLink *free_head;
	uint8_t *storage;
	uint32_t used;
} NvrmPool;
#define NVRM_INSTANCE UINT64_C(0x6e76726d00000001)
#define NVRM_SHARED_GRANULARITY SPARK_NVRM_HUGE_PAGE_BYTES
#define NvrmMemCreateHost SparkDeviceBackendMemoryCreateHost

#define NVRM_WARP_THREADS 32u
#define NVRM_GROUP_THREADS 1024u
#define NVRM_GROUP_SHARED_BYTES 101376u
#define NVRM_PARAMETER_BYTES 32764u
#define NVRM_SEQUENCES 8192u
#define NVRM_SLOT_RING_BYTES (16ull << 20)
#define NVRM_SLOT_RECORDS 8192u
#define NVRM_DRAIN_HEADROOM 8u
#define NVRM_DRAIN_STEP 64u
#define NVRM_DRAIN_SLOT_RESERVE 65536u
#define NVRM_DRAIN_PUSH_RESERVE 16384u
#define NVRM_IMAGE_RINGS_MAX 2u
#define NVRM_IMAGE_DOUBLE_LIMIT (128ull << 20)
#define NVRM_DEFAULT_THREADS 1024u
#define NVRM_BOUNCE_BYTES (16ull << 20)
#define NVRM_EVENT_CHUNK_BYTES (64u << 10)
#define NVRM_EVENT_CHUNKS 64u
#define NVRM_EVENT_SLOTS_PER_CHUNK (NVRM_EVENT_CHUNK_BYTES / SPARK_NVRM_MARK_BYTES)
#define NVRM_END_COPY (UINT64_C(1) << 63)
#define NVRM_REPORT_HEAD_BYTES 112u
#define NVRM_REPORT_WHERE_BYTES 160u
#define NVRM_OP_THREADS 256u
#define NVRM_OP_BLOCK_BYTES (NVRM_OP_THREADS * 16u)
#define NVRM_OP_GROUPS_MAX 1024u
#define NVRM_OP_PARAMETER_BYTES 64u

typedef enum NvrmOperation {
	NVRM_OPERATION_NONE = 0, NVRM_OPERATION_COPY = 1, NVRM_OPERATION_FILL = 2, NVRM_OPERATION_HOST = 3,
	NVRM_OPERATION_RECORD = 4, NVRM_OPERATION_AWAIT = 5, NVRM_OPERATION_LAUNCH = 6, NVRM_OPERATION_PROGRAM = 7
} NvrmOperation;

typedef struct NvrmAllocation {
	NvrmFreeLink free_link;
	RegArena heap_arena;
	SparkNvrmMemory memory;
	void *heap;
	void *mapping;
	uint64_t mapping_bytes;
} NvrmAllocation;

typedef struct NvrmPatchedNode {
	uint32_t node;
	uint32_t place_begin;
	uint32_t place_count;
	uint8_t has_grid;
} NvrmPatchedNode;

typedef struct NvrmOverlayCount {
	uint32_t index;
	uint32_t count;
} NvrmOverlayCount;

typedef struct NvrmImage {
	NvrmFreeLink free_link;
	RegArena arena;
	uint32_t overlay_cap;
	SparkNvrmMemory memory;
	SparkNvrmStep *steps;
	uint32_t step_count;
	NvrmPatchedNode *patched;
	uint32_t patched_count;
	uint32_t *place_order;
	uint8_t *scratch;
	uint32_t per_run;
	uint32_t has_events;
	uint32_t has_hosts;
	uint32_t words;
	uint64_t slots;
	uint64_t segment;
	uint64_t ring_stride;
	uint32_t ring_count;
	uint32_t ring_next;
	uint64_t last_queue[NVRM_IMAGE_RINGS_MAX];
	uint64_t last_sequence[NVRM_IMAGE_RINGS_MAX];
	SparkDeviceKernel *ops[2];
	const SparkDeviceKernel **kernels;
	NvrmOverlayCount *overlay_counts;
	uint32_t overlay_count;
	uint32_t latch;
	uint32_t latch_count;
	const char *name;
} NvrmImage;

typedef struct NvrmQueue {
	NvrmFreeLink free_link;
	pthread_mutex_t history_lock;
	SparkNvrmWaitHistory history;
	SparkNvrmChannel channel;
	SparkNvrmChannel copy;
	SparkNvrmChannel *last;
	SparkNvrmHostWorker worker;
	SparkNvrmMemory bounce;
	uint64_t ends[NVRM_SEQUENCES];
	const SparkDeviceKernel *kernels[NVRM_SEQUENCES];
	const NvrmImage *images[NVRM_SEQUENCES];
	uint8_t image_rings[NVRM_SEQUENCES];
	uint8_t operations[NVRM_SEQUENCES];
	uint64_t recorded;
	uint64_t completed;
	SparkNvrmMemory slots;
	uint64_t slot_head;
	SparkNvrmSegment slot_records[NVRM_SLOT_RECORDS];
	uint32_t slot_first;
	uint32_t slot_count;
	uint64_t kernel_sequence;
	char kernel[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u];
	SparkDeviceQueue *queue;
	struct NvrmQueue *next;
} NvrmQueue;

typedef struct NvrmLibrary {
	NvrmFreeLink free_link;
	RegArena arena;
	SparkNvrmProgram program;
	uint64_t parameter_bytes;
} NvrmLibrary;

typedef struct NvrmKernel {
	NvrmFreeLink free_link;
	const NvrmLibrary *library;
	const SparkNvrmCubinKernel *kernel;
	SparkDeviceParameter *parameters;
	int32_t overlay_index;
	SparkNvrmQmdCache qmd_cache;
} NvrmKernel;

typedef struct NvrmEvent {
	NvrmFreeLink free_link;
	pthread_mutex_t lock;
	uint32_t slot;
	uint64_t address;
	uint8_t *cpu;
	uint64_t generation;
	uint64_t queue_id;
} NvrmEvent;

typedef struct NvrmEventPool {
	SparkNvrmMemory chunks[NVRM_EVENT_CHUNKS];
	uint32_t chunk_count;
	uint32_t free_slots[NVRM_EVENT_CHUNKS * NVRM_EVENT_SLOTS_PER_CHUNK];
	uint32_t free_count;
} NvrmEventPool;

typedef struct NvrmShared {
	SparkDeviceMemoryHandle id;
	uint64_t bytes;
	uint64_t maps;
	uint32_t handle;
	uint32_t held;
	uint32_t host;
} NvrmShared;

typedef struct NvrmSpan {
	uint64_t address;
	uint64_t bytes;
	SparkDeviceMemoryHandle memory;
	int32_t cpu_fd;
	uint32_t device;
	uint32_t writable;
} NvrmSpan;

typedef struct NvrmSpans {
	NvrmSpan *items;
	uint32_t count;
	uint32_t capacity;
} NvrmSpans;

static SparkNvrmGpu nvrm_gpu;
static NvrmEventPool nvrm_events;
static pthread_mutex_t nvrm_shared_lock = PTHREAD_MUTEX_INITIALIZER;
static NvrmShared *nvrm_shared;
static uint32_t nvrm_shared_count;
static uint32_t nvrm_shared_capacity;
static SparkDeviceMemoryHandle nvrm_shared_serial;
static NvrmSpans nvrm_reservations;
static NvrmSpans nvrm_mappings;
static pthread_mutex_t nvrm_queues_lock = PTHREAD_MUTEX_INITIALIZER;
static NvrmQueue *nvrm_queues;
static RegArena nvrm_shared_arena;
static pthread_mutex_t nvrm_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static NvrmAllocation nvrm_alloc_storage[NVRM_ALLOC_POOL_MAX];
static NvrmQueue nvrm_queue_storage[NVRM_QUEUE_POOL_MAX];
static NvrmEvent nvrm_event_storage[NVRM_EVENT_POOL_MAX];
static NvrmLibrary nvrm_library_storage[NVRM_LIBRARY_POOL_MAX];
static NvrmKernel nvrm_kernel_storage[NVRM_KERNEL_POOL_MAX];
static NvrmImage nvrm_image_storage[NVRM_IMAGE_POOL_MAX];
static NvrmPool nvrm_alloc_pool = {0, (uint8_t *)nvrm_alloc_storage, 0u};
static NvrmPool nvrm_queue_pool = {0, (uint8_t *)nvrm_queue_storage, 0u};
static NvrmPool nvrm_event_pool = {0, (uint8_t *)nvrm_event_storage, 0u};
static NvrmPool nvrm_library_pool = {0, (uint8_t *)nvrm_library_storage, 0u};
static NvrmPool nvrm_kernel_pool = {0, (uint8_t *)nvrm_kernel_storage, 0u};
static NvrmPool nvrm_image_pool = {0, (uint8_t *)nvrm_image_storage, 0u};
static RegArena nvrm_heap_arena;
static NvrmFreeLink *nvrm_heap_free;

static inline void *NvrmPoolAcquire(NvrmPool *pool, uint32_t capacity, size_t item_bytes)
{
	void *slot = 0;
	pthread_mutex_lock(&nvrm_pool_lock);
	if ( pool->free_head != 0 ) {
		slot = pool->free_head;
		pool->free_head = pool->free_head->next;
	} else if ( pool->used < capacity ) {
		slot = pool->storage + (size_t)pool->used * item_bytes;
		pool->used++;
	}
	pthread_mutex_unlock(&nvrm_pool_lock);
	if ( slot != 0 )
		memset(slot, 0, item_bytes);
	return slot;
}

static inline void NvrmPoolRecycle(NvrmPool *pool, NvrmFreeLink *link)
{
	if ( link == 0 ) return;
	pthread_mutex_lock(&nvrm_pool_lock);
	link->next = pool->free_head;
	pool->free_head = link;
	pthread_mutex_unlock(&nvrm_pool_lock);
}

static inline void *NvrmPageableAlloc(NvrmAllocation *nvrm, uint64_t bytes)
{
	void *block = 0;
	if ( bytes == 0u || bytes > (uint64_t)SIZE_MAX ) return 0;
	if ( bytes > NVRM_PAGEABLE_SMALL_BYTES )
		return RegArenaAlloc(&nvrm->heap_arena, (size_t)bytes);
	pthread_mutex_lock(&nvrm_pool_lock);
	if ( nvrm_heap_free != 0 ) {
		block = nvrm_heap_free;
		nvrm_heap_free = nvrm_heap_free->next;
	} else {
		block = RegArenaAlloc(&nvrm_heap_arena, NVRM_PAGEABLE_SMALL_BYTES);
	}
	pthread_mutex_unlock(&nvrm_pool_lock);
	if ( block != 0 )
		memset(block, 0, (size_t)bytes);
	return block;
}

static inline void NvrmPageableFree(NvrmAllocation *nvrm)
{
	NvrmFreeLink *link;
	if ( nvrm->heap_arena.head != 0 ) {
		RegArenaClear(&nvrm->heap_arena);
		nvrm->heap = 0;
		return;
	}
	if ( nvrm->heap == 0 ) return;
	link = (NvrmFreeLink *)nvrm->heap;
	pthread_mutex_lock(&nvrm_pool_lock);
	link->next = nvrm_heap_free;
	nvrm_heap_free = link;
	pthread_mutex_unlock(&nvrm_pool_lock);
	nvrm->heap = 0;
}

static inline void NvrmPoolsReset(void)
{
	NvrmPool *const all[6] = {
		&nvrm_alloc_pool, &nvrm_queue_pool, &nvrm_event_pool,
		&nvrm_library_pool, &nvrm_kernel_pool, &nvrm_image_pool
	};
	pthread_mutex_lock(&nvrm_pool_lock);
	for ( uint32_t i = 0u; i < 6u; i++ ) {
		all[i]->free_head = 0;
		all[i]->used = 0u;
	}
	RegArenaClear(&nvrm_heap_arena);
	nvrm_heap_free = 0;
	pthread_mutex_unlock(&nvrm_pool_lock);
}

static uint32_t NvrmMappingsSpan(uint64_t address, uint64_t bytes, uint32_t write);
static uint32_t NvrmReservationHolds(uint64_t address, uint64_t bytes);
static void NvrmSharedClose(void);

static SparkStatus NvrmBadArg(const char *op, const char *own, const char *msg)
{
	return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, op, own, 0, msg);
}

#define NVRM_TRY(call) \
	do { \
		const SparkStatus nvrm_status = (call); \
		if ( nvrm_status != SPARK_STATUS_OK ) \
			SPARK_FAIL(nvrm_status); \
	} while (0)

static uint32_t NvrmSharedAligned(uint64_t value)
{
	return (value & (NVRM_SHARED_GRANULARITY - 1u)) == 0u ? 1u : 0u;
}

static SparkStatus NvrmSpansRoom(NvrmSpans *spans, uint32_t more, const char *operation)
{
	if ( more > UINT32_MAX - spans->count )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, operation, "", ENOMEM,
			"out of host memory for the shared memory table");
	while ( spans->count + more > spans->capacity )
		if ( !RegArenaGrow(&nvrm_shared_arena, &spans->items, &spans->capacity,
			spans->capacity, sizeof(*spans->items)) )
			return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, operation, "", ENOMEM,
				"out of host memory for the shared memory table");
	return SPARK_STATUS_OK;
}

static uint32_t NvrmSpansFirstEnding(const NvrmSpans *spans, uint64_t address)
{
	uint32_t index = 0u;
	while ( index < spans->count && spans->items[index].address + spans->items[index].bytes <= address )
		index++;
	return index;
}

static void NvrmSpansInsert(NvrmSpans *spans, uint32_t index, uint64_t address, uint64_t bytes,
		SparkDeviceMemoryHandle memory)
{
	memmove(spans->items + index + 1u,spans->items + index,
		(size_t)(spans->count - index) * sizeof(spans->items[0]));
	spans->items[index].address = address;
	spans->items[index].bytes = bytes;
	spans->items[index].memory = memory;
	spans->items[index].cpu_fd = -1;
	spans->items[index].device = 0u;
	spans->items[index].writable = 0u;
	spans->count++;
}

static void NvrmSpansRemove(NvrmSpans *spans, uint32_t index, uint32_t count)
{
	memmove(spans->items + index,spans->items + index + count,
		(size_t)(spans->count - index - count) * sizeof(spans->items[0]));
	spans->count -= count;
}

static NvrmShared *NvrmSharedFind(SparkDeviceMemoryHandle memory)
{
	uint32_t index;
	for (index = 0u; index < nvrm_shared_count; index++)
		if ( nvrm_shared[index].id == memory ) return &nvrm_shared[index];
	return 0;
}

static SparkStatus NvrmSharedAdd(uint32_t handle, uint64_t bytes, uint32_t host,
		SparkDeviceMemoryHandle *memory, const char *operation)
{
	SparkStatus status = SPARK_STATUS_OK;
	pthread_mutex_lock(&nvrm_shared_lock);
	if ( !RegArenaGrow(&nvrm_shared_arena, &nvrm_shared, &nvrm_shared_capacity,
		nvrm_shared_count, sizeof(*nvrm_shared)) )
		status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, operation, "", ENOMEM,
			"out of host memory for the shared memory table");
	if ( status == SPARK_STATUS_OK ) {
		NvrmShared *shared = &nvrm_shared[nvrm_shared_count++];
		memset(shared, 0, sizeof(*shared));
		shared->id = ++nvrm_shared_serial;
		shared->handle = handle;
		shared->bytes = bytes;
		shared->held = 1u;
		shared->host = host;
		*memory = shared->id;
	}
	pthread_mutex_unlock(&nvrm_shared_lock);
	return status;
}

static void NvrmSharedSettle(NvrmShared *shared)
{
	if ( shared->held != 0u || shared->maps != 0u ) return;
	(void)SparkNvrmRmFree(&nvrm_gpu.rm,nvrm_gpu.device,shared->handle,"free");
	*shared = nvrm_shared[--nvrm_shared_count];
}

static void NvrmSharedClose(void)
{
	uint32_t index;
	pthread_mutex_lock(&nvrm_shared_lock);
	for (index = 0u; index < nvrm_mappings.count; index++)
		if ( nvrm_mappings.items[index].cpu_fd >= 0 )
			close(nvrm_mappings.items[index].cpu_fd);
	RegArenaClear(&nvrm_shared_arena);
	nvrm_shared = 0;
	nvrm_shared_count = 0u;
	nvrm_shared_capacity = 0u;
	memset(&nvrm_reservations,0,sizeof(nvrm_reservations));
	memset(&nvrm_mappings,0,sizeof(nvrm_mappings));
	pthread_mutex_unlock(&nvrm_shared_lock);
}

static uint32_t NvrmReservationHolds(uint64_t address, uint64_t bytes)
{
	uint32_t index,held;
	pthread_mutex_lock(&nvrm_shared_lock);
	index = NvrmSpansFirstEnding(&nvrm_reservations,address);
	held = bytes != 0u && address + bytes > address && index < nvrm_reservations.count &&
		nvrm_reservations.items[index].address <= address &&
		address + bytes <= nvrm_reservations.items[index].address + nvrm_reservations.items[index].bytes ? 1u : 0u;
	pthread_mutex_unlock(&nvrm_shared_lock);
	return held;
}

static uint32_t NvrmMappingsSpan(uint64_t address, uint64_t bytes, uint32_t write)
{
	uint32_t index,spanned = 0u;
	uint64_t reached = address;
	pthread_mutex_lock(&nvrm_shared_lock);
	index = NvrmSpansFirstEnding(&nvrm_mappings,address);
	while ( index < nvrm_mappings.count && nvrm_mappings.items[index].address <= reached ) {
		if ( reached >= address + bytes || (write != 0u && !nvrm_mappings.items[index].writable) ) break;
		reached = nvrm_mappings.items[index].address + nvrm_mappings.items[index].bytes;
		index++;
	}
	spanned = bytes != 0u && address + bytes > address && reached >= address + bytes ? 1u : 0u;
	pthread_mutex_unlock(&nvrm_shared_lock);
	return spanned;
}

SparkStatus SparkNvrmResourceCountsRead(SparkNvrmResourceCounts *counts)
{
	if ( counts == 0 )
		return NvrmBadArg("resource_counts", "","needs an output");
	memset(counts,0,sizeof(*counts));
	pthread_mutex_lock(&nvrm_shared_lock);
	counts->shared_memory = nvrm_shared_count;
	counts->reservations = nvrm_reservations.count;
	counts->mappings = nvrm_mappings.count;
	pthread_mutex_unlock(&nvrm_shared_lock);
	counts->rm_objects = __atomic_load_n(&nvrm_gpu.rm.objects,__ATOMIC_ACQUIRE);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryGranularity(uint32_t granularity, uint64_t *bytes)
{
	(void)granularity;
	*bytes = NVRM_SHARED_GRANULARITY;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryCreate(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	uint32_t handle = 0u;
	SparkStatus status;
	if ( NvrmSharedAligned(bytes) == 0u )
		return NvrmBadArg("memory_create", owner,
		"a shared allocation is a multiple of 2 MiB");
	NVRM_TRY(nvrm_gpu.integrated != 0u ? SparkNvrmSystemAllocate(&nvrm_gpu,bytes,
		SparkNvrmSystemPageBytes(bytes),SPARK_NVRM_MEMORY_SYSTEM,&handle,owner) :
		SparkNvrmVideoAllocate(&nvrm_gpu,bytes,SPARK_NVRM_HUGE_PAGE_BYTES,&handle,owner));
	status = NvrmSharedAdd(handle,bytes,0u,memory,"memory_create");
	if ( status != SPARK_STATUS_OK ) {
		(void)SparkNvrmRmFree(&nvrm_gpu.rm,nvrm_gpu.device,handle,"free");
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryRelease(SparkDeviceMemoryHandle memory)
{
	NvrmShared *shared;
	pthread_mutex_lock(&nvrm_shared_lock);
	shared = NvrmSharedFind(memory);
	if ( shared == 0 || shared->held == 0u ) {
		pthread_mutex_unlock(&nvrm_shared_lock);
		return NvrmBadArg("memory_release", "",
		"not a live shared memory handle of this process");
	}
	shared->held = 0u;
	NvrmSharedSettle(shared);
	pthread_mutex_unlock(&nvrm_shared_lock);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMemoryExport(SparkDeviceMemoryHandle memory, int32_t *fd)
{
	NvrmShared *shared;
	SparkStatus status;
	pthread_mutex_lock(&nvrm_shared_lock);
	shared = NvrmSharedFind(memory);
	status = shared != 0 && shared->held != 0u ? SparkNvrmShareExport(&nvrm_gpu,shared->handle,fd,"") :
		NvrmBadArg("memory_export", "",
		"not a live shared memory handle of this process");
	pthread_mutex_unlock(&nvrm_shared_lock);
	return status;
}

SparkStatus SparkDeviceBackendMemoryImport(SparkDeviceMemoryHandle *memory, int32_t fd, const char *owner)
{
	uint32_t handle = 0u;
	uint64_t bytes = 0u;
	SparkStatus status;
	NVRM_TRY(SparkNvrmShareImport(&nvrm_gpu,fd,&handle,&bytes,owner));
	status = NvrmSharedAligned(bytes) != 0u && bytes != 0u ? NvrmSharedAdd(handle,bytes,0u,memory,
		"memory_import") :
		NvrmBadArg("memory_import", owner,
		"the descriptor's memory is not a whole number of 2 MiB pages");
	if ( status != SPARK_STATUS_OK ) {
		(void)SparkNvrmRmFree(&nvrm_gpu.rm,nvrm_gpu.device,handle,"free");
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

SparkStatus NvrmMemCreateHost(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	uint32_t handle = 0u;
	SparkStatus status;
	if ( NvrmSharedAligned(bytes) == 0u )
		return NvrmBadArg("memory_create_host", owner,
		"host memory is created in whole 2 MiB granules");
	NVRM_TRY(SparkNvrmSystemAllocate(&nvrm_gpu,bytes,SparkNvrmWriteBackPageBytes(bytes),
		SPARK_NVRM_MEMORY_SYSTEM_WRITE_BACK,&handle,owner));
	status = NvrmSharedAdd(handle,bytes,1u,memory,"memory_create_host");
	if ( status != SPARK_STATUS_OK ) {
		(void)SparkNvrmRmFree(&nvrm_gpu.rm,nvrm_gpu.device,handle,"free");
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendAddressReserve(SparkDeviceAddress *address, uint64_t bytes, const char *owner)
{
	uint64_t reserved = 0u;
	SparkStatus status;
	uint32_t index;
	if ( NvrmSharedAligned(bytes) == 0u )
		return NvrmBadArg("address_reserve", owner,
		"a reservation is a multiple of 2 MiB");
	NVRM_TRY(SparkNvrmVirtual(&nvrm_gpu,bytes,NVRM_SHARED_GRANULARITY,&reserved,owner));
	pthread_mutex_lock(&nvrm_shared_lock);
	status = NvrmSpansRoom(&nvrm_reservations,1u,"address_reserve");
	if ( status == SPARK_STATUS_OK ) {
		index = NvrmSpansFirstEnding(&nvrm_reservations,reserved);
		NvrmSpansInsert(&nvrm_reservations,index,reserved,bytes,0u);
	}
	pthread_mutex_unlock(&nvrm_shared_lock);
	if ( status != SPARK_STATUS_OK ) {
		SparkNvrmVirtualRelease(&nvrm_gpu,reserved,bytes);
		SPARK_FAIL(status);
	}
	*address = reserved;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendAddressRelease(SparkDeviceAddress address, uint64_t bytes)
{
	uint32_t index,mapping;
	pthread_mutex_lock(&nvrm_shared_lock);
	index = NvrmSpansFirstEnding(&nvrm_reservations,address);
	mapping = NvrmSpansFirstEnding(&nvrm_mappings,address);
	if ( index >= nvrm_reservations.count || nvrm_reservations.items[index].address != address ||
		nvrm_reservations.items[index].bytes != bytes ) {
		pthread_mutex_unlock(&nvrm_shared_lock);
		return NvrmBadArg("address_release", "",
		"not a whole reservation of this process");
	}
	if ( mapping < nvrm_mappings.count && nvrm_mappings.items[mapping].address < address + bytes ) {
		pthread_mutex_unlock(&nvrm_shared_lock);
		return SparkDeviceRecordError(SPARK_STATUS_BUSY,"address_release","",0,
		"the reservation still holds a mapping");
	}
	NvrmSpansRemove(&nvrm_reservations,index,1u);
	pthread_mutex_unlock(&nvrm_shared_lock);
	SparkNvrmVirtualRelease(&nvrm_gpu,address,bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus NvrmMapCheck(SparkDeviceAddress address, uint64_t bytes,
		const NvrmShared *shared, uint64_t offset)
{
	const uint32_t reservation = NvrmSpansFirstEnding(&nvrm_reservations,address);
	const uint32_t mapping = NvrmSpansFirstEnding(&nvrm_mappings,address);
	if ( NvrmSharedAligned(address) == 0u || NvrmSharedAligned(bytes) == 0u ||
		NvrmSharedAligned(offset) == 0u || address + bytes < address )
		return NvrmBadArg("memory_map", "",
		"a mapping's address, size and offset are multiples of 2 MiB");
	if ( reservation >= nvrm_reservations.count || nvrm_reservations.items[reservation].address > address ||
		nvrm_reservations.items[reservation].address +
		nvrm_reservations.items[reservation].bytes < address + bytes )
		return NvrmBadArg("memory_map", "",
		"a mapping lies inside one reservation of this process");
	if ( mapping < nvrm_mappings.count && nvrm_mappings.items[mapping].address < address + bytes )
		return NvrmBadArg("memory_map", "",
		"the range already holds a mapping");
	if ( shared == 0 || shared->held == 0u )
		return NvrmBadArg("memory_map", "",
		"not a live shared memory handle of this process");
	if ( offset > shared->bytes || bytes > shared->bytes - offset )
		return NvrmBadArg("memory_map", "",
		"the mapping runs past the end of the memory");
	return NvrmSpansRoom(&nvrm_mappings,1u,"memory_map");
}

static void NvrmCpuUnmap(uint64_t address, uint64_t bytes, int32_t fd)
{
	SparkNvrmReserveCpu(&nvrm_gpu,address,bytes);
	close(fd);
}

static void NvrmMapRecord(uint64_t address, uint64_t bytes, SparkDeviceMemoryHandle mem, int32_t fd,
		uint32_t access)
{
	const uint32_t idx = NvrmSpansFirstEnding(&nvrm_mappings, address);
	NvrmSpansInsert(&nvrm_mappings, idx, address, bytes, mem);
	nvrm_mappings.items[idx].cpu_fd = fd;
	nvrm_mappings.items[idx].device = (access & SPARK_DEVICE_ACCESS_DEVICE_READ) != 0u ? 1u : 0u;
	nvrm_mappings.items[idx].writable = (access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) != 0u ? 1u : 0u;
}

SparkStatus SparkDeviceBackendMemoryMap(SparkDeviceAddress address, uint64_t bytes,
		SparkDeviceMemoryHandle memory, uint64_t offset, uint32_t access)
{
	const uint32_t host = (access & (SPARK_DEVICE_ACCESS_HOST_READ |
		SPARK_DEVICE_ACCESS_HOST_WRITE)) != 0u ? 1u : 0u;
	const uint32_t device = (access & SPARK_DEVICE_ACCESS_DEVICE_READ) != 0u ? 1u : 0u;
	NvrmShared *shared;
	SparkStatus status;
	int32_t cpu_fd = -1;
	pthread_mutex_lock(&nvrm_shared_lock);
	shared = NvrmSharedFind(memory);
	status = NvrmMapCheck(address,bytes,shared,offset);
	if ( status == SPARK_STATUS_OK && host != 0u && shared->host == 0u )
		status = NvrmBadArg("memory_map", "",
		"host access maps only host memory");
	if ( status == SPARK_STATUS_OK && host != 0u )
		status = SparkNvrmSystemMapToCpu(&nvrm_gpu,shared->handle,offset,bytes,
		(access & SPARK_DEVICE_ACCESS_HOST_WRITE) == 0u ? 1u : 0u,
			(void *)(uintptr_t)address,&cpu_fd,"memory_map");
	if ( status == SPARK_STATUS_OK && device != 0u ) {
		status = SparkNvrmGpuMap(&nvrm_gpu,address,bytes,shared->handle,offset,
		(access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) == 0u ? 1u : 0u,"memory_map");
		if ( status != SPARK_STATUS_OK && cpu_fd >= 0 )
			NvrmCpuUnmap(address,bytes,cpu_fd);
	}
	if ( status == SPARK_STATUS_OK ) {
		NvrmMapRecord(address, bytes, memory, cpu_fd, access);
		shared->maps++;
	}
	pthread_mutex_unlock(&nvrm_shared_lock);
	return status;
}

SparkStatus SparkDeviceBackendMemoryUnmap(SparkDeviceAddress address, uint64_t bytes)
{
	const uint64_t end = address + bytes;
	uint32_t first,last;
	uint64_t reached = address;
	pthread_mutex_lock(&nvrm_shared_lock);
	first = NvrmSpansFirstEnding(&nvrm_mappings,address);
	last = first;
	while ( last < nvrm_mappings.count && nvrm_mappings.items[last].address == reached && reached < end )
		reached += nvrm_mappings.items[last++].bytes;
	if ( end < address || first >= nvrm_mappings.count ||
		nvrm_mappings.items[first].address != address || reached != end ) {
		pthread_mutex_unlock(&nvrm_shared_lock);
		return NvrmBadArg("memory_unmap", "",
		"an unmap takes one or more whole, adjacent mappings");
	}
	for (uint32_t index = first; index < last; index++) {
		const NvrmSpan *span = &nvrm_mappings.items[index];
		NvrmShared *shared = NvrmSharedFind(span->memory);
		if ( shared == 0 ) continue;
		if ( span->device != 0u )
			SparkNvrmGpuUnmap(&nvrm_gpu,span->address,span->bytes,shared->handle);
		if ( span->cpu_fd >= 0 )
			NvrmCpuUnmap(span->address,span->bytes,span->cpu_fd);
		shared->maps--;
		NvrmSharedSettle(shared);
	}
	NvrmSpansRemove(&nvrm_mappings,first,last - first);
	pthread_mutex_unlock(&nvrm_shared_lock);
	return SPARK_STATUS_OK;
}

