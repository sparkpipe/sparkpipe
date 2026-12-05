#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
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
#include "runtime/device/nvrm/nvrm_register.h"
#include "runtime/device/nvrm/nvrm_resources.h"
#include "runtime/device/nvrm/nvrm_occupancy.h"
#include "runtime/device/nvrm/nvrm_wait.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"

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
	SparkNvrmMemory memory;
	void *heap;
	void *mapping;
	uint64_t mapping_bytes;
} NvrmAllocation;

typedef struct NvrmPatchedNode {
	uint32_t node;
	uint32_t place_begin;
	uint32_t place_count;
	uint32_t has_grid;
} NvrmPatchedNode;

typedef struct NvrmOverlayCount {
	uint32_t index;
	uint32_t count;
} NvrmOverlayCount;

typedef struct NvrmImage {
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
	SparkNvrmProgram program;
} NvrmLibrary;

typedef struct NvrmKernel {
	const NvrmLibrary *library;
	const SparkNvrmCubinKernel *kernel;
	SparkDeviceParameter *parameters;
	int32_t overlay_index;
	SparkNvrmQmdCache qmd_cache;
} NvrmKernel;

typedef struct NvrmEvent {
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
	int cpu_fd;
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

static uint32_t NvrmMappingsSpan(uint64_t address, uint64_t bytes, uint32_t write);
static uint32_t NvrmReservationHolds(uint64_t address, uint64_t bytes);
static void NvrmSharedClose(void);

#define NVRM_TRY(call) \
	do { \
		const SparkStatus nvrm_status = (call); \
		if ( nvrm_status != SPARK_STATUS_OK ) \
			SPARK_FAIL(nvrm_status); \
	} while (0)

static void NvrmName(SparkDeviceProperties *properties)
{
	NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS name;
	memset(&name,0,sizeof(name));
	name.gpuNameStringFlags = NV2080_CTRL_GPU_GET_NAME_STRING_FLAGS_TYPE_ASCII;
	if ( SparkNvrmRmControl(&nvrm_gpu.rm,nvrm_gpu.subdevice,NV2080_CTRL_CMD_GPU_GET_NAME_STRING,&name,(uint32_t)sizeof(name),"initialize") == SPARK_STATUS_OK )
		snprintf(properties->name,sizeof(properties->name),"%s",(const char *)name.gpuNameString.ascii);
}

SparkStatus SparkDeviceBackendInitialize(const SparkDeviceConfiguration *configuration, SparkDeviceProperties *properties)
{
	const long pages = sysconf(_SC_PHYS_PAGES),page = sysconf(_SC_PAGESIZE);
	uint64_t memory = pages > 0 && page > 0 ? (uint64_t)pages * (uint64_t)page : 0u,video_free = 0u;
	uint32_t copy_engine = 0u;
	NVRM_TRY(SparkNvrmGpuOpen(&nvrm_gpu,configuration->ordinal,SPARK_NVRM_MEMORY_HOST,"initialize"));
	if ( SparkNvrmModuleZeroesMemory(SPARK_NVRM_MODULE_PARAMETERS) == 0 ) {
		SparkNvrmGpuClose(&nvrm_gpu);
		return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"initialize","",0,
			"the open kernel module does not zero the system memory it allocates (InitializeSystemMemoryAllocations is not 1 in "
			SPARK_NVRM_MODULE_PARAMETERS "); load it with NVreg_InitializeSystemMemoryAllocations=1"));
	}
	{
		SparkStatus copies = SparkNvrmCopyEngineAsync(&nvrm_gpu,&copy_engine,"initialize");
		if ( copies == SPARK_STATUS_OK )
			copies = SparkNvrmCopyGroupOpen(&nvrm_gpu,copy_engine,"initialize");
		if ( copies == SPARK_STATUS_OK && nvrm_gpu.integrated == 0u )
			copies = SparkNvrmVideoBytes(&nvrm_gpu,&memory,&video_free,"initialize");
		if ( copies != SPARK_STATUS_OK ) {
			SparkNvrmCopyGroupClose(&nvrm_gpu);
			SparkNvrmGpuClose(&nvrm_gpu);
			SPARK_FAIL(copies);
		}
	}
	snprintf(properties->backend,sizeof(properties->backend),"%s","nvrm");
	snprintf(properties->target,sizeof(properties->target),"nvrm.arch%03x.impl%x.sm%03x",nvrm_gpu.architecture,nvrm_gpu.implementation,nvrm_gpu.sm_version);
	NvrmName(properties);
	properties->page_bytes = page > 0 ? (uint32_t)page : SPARK_NVRM_PAGE_BYTES;
	properties->compute_units = nvrm_gpu.sm_count;
	properties->simd_width = NVRM_WARP_THREADS;
	properties->memory_budget_bytes = configuration->memory_budget_bytes != 0u ? configuration->memory_budget_bytes : memory;
	properties->max_buffer_bytes = memory;
	properties->max_group_threads = NVRM_GROUP_THREADS;
	properties->max_shared_bytes = NVRM_GROUP_SHARED_BYTES;
	properties->max_constant_bytes = NVRM_PARAMETER_BYTES;
	properties->properties = SPARK_DEVICE_PROPERTY_SHARED_ADDRESS | SPARK_DEVICE_PROPERTY_KERNEL_LIBRARIES | SPARK_DEVICE_PROPERTY_PARAMETER_BLOCKS |
		SPARK_DEVICE_PROPERTY_HOST_MEMORY_SHARE | SPARK_DEVICE_PROPERTY_CLUSTERS | SPARK_DEVICE_PROPERTY_PROGRAMS |
		SPARK_DEVICE_PROPERTY_TENSOR_MAPS | (nvrm_gpu.integrated != 0u ? SPARK_DEVICE_PROPERTY_UNIFIED_MEMORY : 0u);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendShutdown(void)
{
	uint32_t chunk;
	for (chunk = 0u; chunk < nvrm_events.chunk_count; chunk++)
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm_events.chunks[chunk]);
	memset(&nvrm_events,0,sizeof(nvrm_events));
	SparkNvrmCopyGroupClose(&nvrm_gpu);
	SparkNvrmGpuClose(&nvrm_gpu);
	NvrmSharedClose();
	return(SPARK_STATUS_OK);
}

static NvrmAllocation *NvrmNew(SparkDeviceAllocation *allocation, const char *operation)
{
	NvrmAllocation *nvrm = (NvrmAllocation *)calloc(1u,sizeof(*nvrm));
	if ( nvrm == 0 ) {
		SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,operation,allocation->owner,ENOMEM,"out of host memory");
		return(0);
	}
	nvrm->memory.map_fd = -1;
	return(nvrm);
}

static SparkNvrmMemoryKind NvrmSpaceKind(SparkDeviceSpace space)
{
	if ( space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE )
		return(nvrm_gpu.integrated != 0u ? SPARK_NVRM_MEMORY_SYSTEM : SPARK_NVRM_MEMORY_VIDEO);
	return(nvrm_gpu.integrated != 0u ? SPARK_NVRM_MEMORY_HOST : SPARK_NVRM_MEMORY_SYSTEM_WRITE_BACK);
}

SparkStatus SparkDeviceBackendAllocate(SparkDeviceAllocation *allocation)
{
	NvrmAllocation *nvrm = NvrmNew(allocation,"allocate");
	const uint32_t private_space = allocation->space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE;
	SparkStatus status;
	if ( nvrm == 0 ) return(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( allocation->space == SPARK_DEVICE_SPACE_HOST_PAGEABLE ) {
		nvrm->heap = calloc(1u,(size_t)allocation->bytes);
		if ( nvrm->heap == 0 ) {
			free(nvrm);
			return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",allocation->owner,ENOMEM,"out of host memory"));
		}
		allocation->host = nvrm->heap;
		allocation->device = 0u;
		allocation->backend = nvrm;
		return(SPARK_STATUS_OK);
	}
	status = SparkNvrmMemoryAllocate(&nvrm_gpu,allocation->bytes,NvrmSpaceKind(allocation->space),&nvrm->memory,allocation->owner);
	if ( status != SPARK_STATUS_OK ) {
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm->memory);
		free(nvrm);
		SPARK_FAIL(status);
	}
	allocation->host = private_space != 0u ? 0 : nvrm->memory.cpu;
	allocation->device = nvrm->memory.address;
	allocation->backend = nvrm;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendRegister(SparkDeviceAllocation *allocation, void *host)
{
	NvrmAllocation *nvrm = NvrmNew(allocation,"register");
	const SparkNvrmMemoryKind kind = (allocation->access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) == 0u ?
		SPARK_NVRM_MEMORY_USER_READ_ONLY : SPARK_NVRM_MEMORY_USER;
	SparkStatus status;
	if ( nvrm == 0 ) return(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = SparkNvrmMemoryAttach(&nvrm_gpu,host,allocation->bytes,kind,&nvrm->memory,allocation->owner);
	if ( status != SPARK_STATUS_OK ) {
		free(nvrm);
		SPARK_FAIL(status);
	}
	allocation->host = host;
	allocation->device = nvrm->memory.address + (uint64_t)((uint8_t *)host - nvrm->memory.cpu);
	allocation->backend = nvrm;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendAdopt(SparkDeviceAllocation *allocation)
{
	NvrmAllocation *nvrm;
	if ( allocation->host != 0 || allocation->space != SPARK_DEVICE_SPACE_DEVICE_PRIVATE ||
		(NvrmMappingsSpan(allocation->device,allocation->bytes,0u) == 0u && NvrmReservationHolds(allocation->device,allocation->bytes) == 0u) )
		return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"adopt",allocation->owner,0,
			"the nvrm backend adopts only device-private ranges inside one of its reservations or across its mappings"));
	nvrm = NvrmNew(allocation,"adopt");
	if ( nvrm == 0 ) return(SPARK_STATUS_CAPACITY_EXCEEDED);
	allocation->backend = nvrm;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMapFile(SparkDeviceAllocation *allocation, int fd, uint64_t offset)
{
	NvrmAllocation *nvrm = NvrmNew(allocation,"map_file");
	const uint64_t aligned = offset / SPARK_NVRM_PAGE_BYTES * SPARK_NVRM_PAGE_BYTES,lead = offset - aligned;
	SparkStatus status;
	if ( nvrm == 0 ) return(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( allocation->bytes > UINT64_MAX - lead || lead + allocation->bytes > UINT64_MAX - (SPARK_NVRM_PAGE_BYTES - 1u) ) {
		free(nvrm);
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"map_file",allocation->owner,0,"the mapped file range overflows"));
	}
	nvrm->mapping_bytes = (lead + allocation->bytes + SPARK_NVRM_PAGE_BYTES - 1u) / SPARK_NVRM_PAGE_BYTES * SPARK_NVRM_PAGE_BYTES;
	nvrm->mapping = mmap(0,(size_t)nvrm->mapping_bytes,PROT_READ,MAP_SHARED,fd,(off_t)aligned);
	if ( nvrm->mapping == MAP_FAILED ) {
		const int error = errno;
		free(nvrm);
		return(SparkDeviceRecordError(error == ENOMEM ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_INVALID_ARGUMENT,"map_file",allocation->owner,error,
			"cannot map the file range"));
	}
	status = SparkNvrmMemoryAttach(&nvrm_gpu,nvrm->mapping,nvrm->mapping_bytes,SPARK_NVRM_MEMORY_USER_READ_ONLY,&nvrm->memory,allocation->owner);
	if ( status != SPARK_STATUS_OK ) {
		munmap(nvrm->mapping,(size_t)nvrm->mapping_bytes);
		free(nvrm);
		SPARK_FAIL(status);
	}
	allocation->host = (uint8_t *)nvrm->mapping + (offset - aligned);
	allocation->device = nvrm->memory.address + (offset - aligned);
	allocation->backend = nvrm;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendRelease(SparkDeviceAllocation *allocation)
{
	NvrmAllocation *nvrm = (NvrmAllocation *)allocation->backend;
	if ( nvrm == 0 ) return;
	if ( nvrm->memory.bytes != 0u )
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm->memory);
	if ( nvrm->mapping != 0 )
		munmap(nvrm->mapping,(size_t)nvrm->mapping_bytes);
	free(nvrm->heap);
	free(nvrm);
	allocation->backend = 0;
}

static SparkNvrmChannel *NvrmOn(NvrmQueue *nvrm, SparkNvrmChannel *target)
{
	if ( nvrm->last != 0 && nvrm->last != target ) {
		(void)SparkNvrmChannelFlushCompute(&nvrm_gpu,nvrm->last,"queue_order");
		SparkNvrmChannelAfter(target,nvrm->last);
	}
	nvrm->last = target;
	return(target);
}

static SparkNvrmChannel *NvrmEndChannel(NvrmQueue *nvrm, uint64_t end)
{
	return((end & NVRM_END_COPY) != 0u ? &nvrm->copy : &nvrm->channel);
}

static uint64_t NvrmCompletedSequence(NvrmQueue *nvrm)
{
	const uint64_t reached = SparkNvrmChannelCompleted(&nvrm->channel),copied = SparkNvrmChannelCompleted(&nvrm->copy);
	const uint64_t recorded = __atomic_load_n(&nvrm->recorded,__ATOMIC_ACQUIRE);
	uint64_t done = __atomic_load_n(&nvrm->completed,__ATOMIC_ACQUIRE),known = done;
	while ( done < recorded ) {
		const uint64_t end = __atomic_load_n(&nvrm->ends[(done + 1u) % NVRM_SEQUENCES],__ATOMIC_RELAXED);
		if ( (end & ~NVRM_END_COPY) > ((end & NVRM_END_COPY) != 0u ? copied : reached) ) break;
		done++;
	}
	while ( known < done && !__atomic_compare_exchange_n(&nvrm->completed,&known,done,0,__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE) ) {
	}
	return(done);
}

static const char *NvrmOperationName(uint8_t operation)
{
	switch ( operation ) {
	case NVRM_OPERATION_COPY: return "a copy";
	case NVRM_OPERATION_FILL: return "a fill";
	case NVRM_OPERATION_HOST: return "host work";
	case NVRM_OPERATION_RECORD: return "an event record";
	case NVRM_OPERATION_AWAIT: return "an event wait";
	case NVRM_OPERATION_PROGRAM: return "a program";
	default: return "an operation";
	}
}

static uint64_t NvrmProgressLocked(void)
{
	uint64_t progress = SparkNvrmChannelCompleted(&nvrm_gpu.compute) + SparkNvrmChannelCompleted(&nvrm_gpu.copy);
	const NvrmQueue *queue;
	for (queue = nvrm_queues; queue != 0; queue = queue->next)
		progress += SparkNvrmChannelCompleted(&queue->channel) + SparkNvrmChannelCompleted(&queue->copy);
	return(progress);
}

static const SparkNvrmChannel *NvrmFaulted(const NvrmQueue *nvrm, SparkNvrmFault *fault)
{
	const SparkNvrmChannel *channels[4];
	uint32_t count = 0u,index;
	if ( nvrm != 0 ) {
		channels[count++] = &nvrm->channel;
		channels[count++] = &nvrm->copy;
	}
	channels[count++] = &nvrm_gpu.compute;
	channels[count++] = &nvrm_gpu.copy;
	for (index = 0u; index < count; index++)
		if ( SparkNvrmChannelFault(channels[index],fault) != 0u ) return(channels[index]);
	return(0);
}

static void NvrmLocateLocked(const NvrmQueue *nvrm, const SparkNvrmChannel *faulted, SparkNvrmFault *fault)
{
	const NvrmQueue *other;
	if ( nvrm != 0 ) {
		SparkNvrmFaultLocate(&nvrm_gpu,&nvrm->channel,fault);
		SparkNvrmFaultLocate(&nvrm_gpu,&nvrm->copy,fault);
	}
	SparkNvrmFaultLocate(&nvrm_gpu,faulted,fault);
	for (other = nvrm_queues; other != 0; other = other->next) {
		SparkNvrmFaultLocate(&nvrm_gpu,&other->channel,fault);
		SparkNvrmFaultLocate(&nvrm_gpu,&other->copy,fault);
	}
}

static void NvrmPosition(NvrmQueue *nvrm, char *text, size_t capacity)
{
	const uint64_t done = NvrmCompletedSequence(nvrm),recorded = __atomic_load_n(&nvrm->recorded,__ATOMIC_ACQUIRE);
	const uint32_t at = (uint32_t)((done + 1u) % NVRM_SEQUENCES);
	const char *last = nvrm->kernel[0] != '\0' ? nvrm->kernel : "none";
	if ( done >= recorded )
		snprintf(text,capacity,"; nothing pending; last kernel launched %s",last);
	else if ( nvrm->operations[at] == NVRM_OPERATION_PROGRAM && nvrm->images[at] != 0 ) {
		const NvrmImage *image = nvrm->images[at];
		const uint64_t offset = (uint64_t)nvrm->image_rings[at] * image->ring_stride;
		const uint64_t reached = __atomic_load_n((const volatile uint64_t *)(const void *)(image->memory.cpu + offset),__ATOMIC_ACQUIRE);
		if ( reached < image->step_count )
			snprintf(text,capacity,"; in program %s at step %llu of %u, %s",image->name,(unsigned long long)reached + 1u,image->step_count,
				image->steps[reached].name);
		else
			snprintf(text,capacity,"; in program %s after its %u steps",image->name,image->step_count);
	} else if ( nvrm->operations[at] != NVRM_OPERATION_LAUNCH || nvrm->kernels[at] == 0 )
		snprintf(text,capacity,"; at %s; last kernel launched %s",NvrmOperationName(nvrm->operations[at]),last);
	else if ( done + 1u == nvrm->kernel_sequence )
		snprintf(text,capacity,"; at kernel %s, the last one launched",nvrm->kernels[at]->name);
	else
		snprintf(text,capacity,"; at kernel %s; last launched %s",nvrm->kernels[at]->name,last);
}

static NvrmQueue *NvrmListedLocked(uint64_t queue_id)
{
	NvrmQueue *listed;
	for (listed = nvrm_queues; listed != 0 && queue_id != 0u; listed = listed->next)
		if ( listed->queue->id == queue_id ) return(listed);
	return(0);
}

static SparkStatus NvrmReportLocked(NvrmQueue *nvrm, const SparkNvrmFault *fault, const char *operation)
{
	char head[NVRM_REPORT_HEAD_BYTES],where[NVRM_REPORT_WHERE_BYTES],text[SPARK_DEVICE_ERROR_TEXT_BYTES],name[SPARK_DEVICE_OWNER_BYTES];
	if ( fault != 0 )
		SparkNvrmFaultText(fault,head,sizeof(head));
	else
		snprintf(head,sizeof(head),"no GPU progress for %llu s",(unsigned long long)(SPARK_NVRM_WAIT_STALL_NS / 1000000000ull));
	where[0] = '\0';
	name[0] = '\0';
	if ( nvrm != 0 ) {
		NvrmPosition(nvrm,where,sizeof(where));
		snprintf(name,sizeof(name),"%.26s %llu",nvrm->queue->owner,(unsigned long long)nvrm->queue->id);
	}
	snprintf(text,sizeof(text),"%.96s%.159s",head,where);
	{
		const SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_IO_ERROR,operation,name,fault != 0 ? (int32_t)fault->code : 0,text);
		fprintf(stderr,"NVRM-ERROR op=%s owner=%s code=%d %s\n",operation,name,fault != 0 ? (int32_t)fault->code : 0,text);
		SPARK_FAIL(status);
	}
}

static SparkStatus NvrmWatch(uint64_t queue_id, SparkNvrmWait *wait, const char *operation)
{
	SparkNvrmFault fault;
	const SparkNvrmChannel *faulted;
	NvrmQueue *nvrm;
	SparkStatus status = SPARK_STATUS_OK;
	pthread_mutex_lock(&nvrm_queues_lock);
	nvrm = NvrmListedLocked(queue_id);
	faulted = NvrmFaulted(nvrm,&fault);
	if ( faulted != 0 ) {
		NvrmLocateLocked(nvrm,faulted,&fault);
		status = NvrmReportLocked(nvrm,&fault,operation);
	} else if ( wait != 0 && SparkNvrmWaitStalled(wait,NvrmProgressLocked(),SPARK_NVRM_WAIT_STALL_NS) != 0 )
		status = NvrmReportLocked(nvrm,0,operation);
	pthread_mutex_unlock(&nvrm_queues_lock);
	return(status);
}

static SparkStatus NvrmWaitChannel(uint64_t queue_id, const SparkNvrmChannel *channel, uint64_t value, const char *operation)
{
	SparkNvrmWait wait;
	SparkStatus status = SPARK_STATUS_OK;
	SparkNvrmWaitBegin(&wait);
	while ( SparkNvrmChannelCompleted(channel) < value && SparkNvrmWaitPace(&wait,SPARK_DEVICE_WAIT_FOREVER) == 0 )
		if ( SparkNvrmWaitDue(&wait,SPARK_NVRM_WAIT_WATCH_NS) != 0 && (status = NvrmWatch(queue_id,&wait,operation)) != SPARK_STATUS_OK )
			break;
	SparkNvrmWaitEnd(&wait);
	return(status);
}

static SparkStatus NvrmRoom(SparkDeviceQueue *queue, const char *operation)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	while ( queue->submitted - NvrmCompletedSequence(nvrm) >= NVRM_SEQUENCES ) {
		const uint64_t oldest = __atomic_load_n(&nvrm->completed,__ATOMIC_ACQUIRE) + 1u;
		const uint64_t end = nvrm->ends[oldest % NVRM_SEQUENCES];
		NVRM_TRY(NvrmWaitChannel(queue->id,NvrmEndChannel(nvrm,end),end & ~NVRM_END_COPY,operation));
	}
	return(SPARK_STATUS_OK);
}

static void NvrmEnd(SparkDeviceQueue *queue, NvrmOperation operation, const SparkDeviceKernel *kernel)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	const uint32_t at = (uint32_t)(queue->submitted % NVRM_SEQUENCES);
	const uint64_t end = nvrm->last == &nvrm->copy ? nvrm->copy.fence_value | NVRM_END_COPY : nvrm->channel.fence_value + (nvrm->channel.unfenced_compute != 0u ? 1u : 0u);
	nvrm->operations[at] = (uint8_t)operation;
	nvrm->kernels[at] = kernel;
	__atomic_store_n(&nvrm->ends[at],end,__ATOMIC_RELAXED);
	__atomic_store_n(&nvrm->recorded,queue->submitted,__ATOMIC_RELEASE);
}

static SparkStatus NvrmHost(SparkDeviceQueue *queue, SparkNvrmHostKind kind, uint8_t *destination, const uint8_t *source, uint64_t bytes, uint8_t byte, const char *operation)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	SparkNvrmHostItem item = { .kind = kind, .destination = destination, .source = source, .bytes = bytes, .byte = byte };
	(void)operation;
	return(SparkNvrmHostWork(&nvrm_gpu,NvrmOn(nvrm,&nvrm->channel),&nvrm->worker,&item,0,queue->owner));
}
static SparkStatus NvrmBounce(NvrmQueue *nvrm, const char *owner) { return(nvrm->bounce.bytes != 0u ? SPARK_STATUS_OK : SparkNvrmMemoryAllocate(&nvrm_gpu,NVRM_BOUNCE_BYTES,SPARK_NVRM_MEMORY_HOST,&nvrm->bounce,owner)); }

static SparkStatus NvrmStaged(SparkDeviceQueue *queue, const SparkDeviceAllocation *destination, uint64_t destination_offset,
	const SparkDeviceAllocation *source, uint64_t source_offset, uint64_t bytes)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	const uint32_t upload = source->device == 0u;
	uint64_t done;
	NVRM_TRY(NvrmBounce(nvrm,queue->owner));
	for (done = 0u; done < bytes; done += NVRM_BOUNCE_BYTES) {
		const uint64_t chunk = bytes - done < NVRM_BOUNCE_BYTES ? bytes - done : NVRM_BOUNCE_BYTES;
		if ( upload != 0u ) {
			NVRM_TRY(NvrmHost(queue,SPARK_NVRM_HOST_COPY,nvrm->bounce.cpu,(const uint8_t *)source->host + source_offset + done,chunk,0u,"copy"));
			NVRM_TRY(SparkNvrmCopy(&nvrm_gpu,NvrmOn(nvrm,&nvrm->copy),destination->device + destination_offset + done,nvrm->bounce.address,chunk,0,queue->owner));
		} else {
			NVRM_TRY(SparkNvrmCopy(&nvrm_gpu,NvrmOn(nvrm,&nvrm->copy),nvrm->bounce.address,source->device + source_offset + done,chunk,0,queue->owner));
			NVRM_TRY(NvrmHost(queue,SPARK_NVRM_HOST_COPY,(uint8_t *)destination->host + destination_offset + done,nvrm->bounce.cpu,chunk,0u,"copy"));
		}
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus NvrmDeviceMemOp(SparkDeviceQueue *queue, uint32_t op, uint64_t dst, uint64_t src_or_val, uint64_t bytes);

SparkStatus SparkDeviceBackendCopy(SparkDeviceQueue *queue, SparkDeviceDirection direction,
	const SparkDeviceAllocation *destination, uint64_t destination_offset,
	const SparkDeviceAllocation *source, uint64_t source_offset, uint64_t bytes)
{
	SparkStatus status;
	(void)direction;
	NVRM_TRY(NvrmRoom(queue,"copy"));
	if ( destination->device != 0u && source->device != 0u )
		return(NvrmDeviceMemOp(queue,SPARK_DEVICE_PROGRAM_OP_COPY,destination->device + destination_offset,source->device + source_offset,bytes));
	if ( destination->host != 0 && source->host != 0 )
		status = NvrmHost(queue,SPARK_NVRM_HOST_COPY,(uint8_t *)destination->host + destination_offset,(const uint8_t *)source->host + source_offset,bytes,0u,"copy");
	else
		status = NvrmStaged(queue,destination,destination_offset,source,source_offset,bytes);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	NvrmEnd(queue,NVRM_OPERATION_COPY,0);
	return(SPARK_STATUS_OK);
}
uint32_t SparkDeviceBackendAddressMapped(SparkDeviceAddress address, uint64_t bytes, uint32_t write) { return(NvrmMappingsSpan(address,bytes,write)); }
uint32_t SparkDeviceBackendAddressOwned(SparkDeviceAddress address, uint64_t bytes)
{
	return(nvrm_gpu.reserved_bytes != 0u && address < nvrm_gpu.reserved_base + nvrm_gpu.reserved_bytes && nvrm_gpu.reserved_base < address + bytes ? 1u : 0u);
}
SparkStatus SparkDeviceBackendCopyMapped(SparkDeviceQueue *queue, const SparkDeviceAllocation *destination, uint64_t destination_at,
	const SparkDeviceAllocation *source, uint64_t source_at, uint64_t bytes)
{
	NVRM_TRY(NvrmRoom(queue,"copy_addresses"));
	return(NvrmDeviceMemOp(queue,SPARK_DEVICE_PROGRAM_OP_COPY,destination != 0 ? destination->device + destination_at : destination_at,source != 0 ? source->device + source_at : source_at,bytes));
}
SparkStatus SparkDeviceBackendFill(SparkDeviceQueue *queue, const SparkDeviceAllocation *destination, uint64_t offset, uint8_t value, uint64_t bytes)
{
	SparkStatus status;
	NVRM_TRY(NvrmRoom(queue,"fill"));
	if ( destination->device != 0u ) return(NvrmDeviceMemOp(queue,SPARK_DEVICE_PROGRAM_OP_FILL,destination->device + offset,value,bytes));
	status = NvrmHost(queue,SPARK_NVRM_HOST_FILL,(uint8_t *)destination->host + offset,0,bytes,value,"fill");
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	NvrmEnd(queue,NVRM_OPERATION_FILL,0);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendQueueCreate(SparkDeviceQueue *queue)
{
	NvrmQueue *nvrm = (NvrmQueue *)calloc(1u,sizeof(*nvrm));
	SparkStatus status;
	if ( nvrm == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"queue_create",queue->owner,ENOMEM,"out of host memory"));
	nvrm->bounce.map_fd = -1;
	nvrm->slots.map_fd = -1;
	status = SparkNvrmChannelCreate(&nvrm_gpu,&nvrm->channel,SPARK_NVRM_MEMORY_HOST,queue->owner);
	if ( status == SPARK_STATUS_OK ) {
		status = SparkNvrmCopyChannelCreate(&nvrm_gpu,&nvrm->copy,queue->owner);
		if ( status != SPARK_STATUS_OK )
			SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->channel);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = SparkNvrmHostOpen(&nvrm_gpu,&nvrm->worker,queue->owner);
		if ( status != SPARK_STATUS_OK ) {
			SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->copy);
			SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->channel);
		}
	}
	if ( status != SPARK_STATUS_OK ) {
		free(nvrm);
		SPARK_FAIL(status);
	}
	nvrm->ends[0] = nvrm->channel.fence_value;
	nvrm->queue = queue;
	pthread_mutex_init(&nvrm->history_lock,0);
	queue->backend = nvrm;
	pthread_mutex_lock(&nvrm_queues_lock);
	nvrm->next = nvrm_queues;
	nvrm_queues = nvrm;
	pthread_mutex_unlock(&nvrm_queues_lock);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendQueueAdopt(SparkDeviceQueue *queue, void *native)
{
	(void)native;
	{
		const SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"queue_adopt",queue->owner,0,
			"the nvrm backend adopts only its own live queues, and this handle is not one");
		SPARK_FAIL(status);
	}
}

void SparkDeviceBackendQueueDestroy(SparkDeviceQueue *queue)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	NvrmQueue **link;
	if ( nvrm == 0 ) return;
	pthread_mutex_lock(&nvrm_queues_lock);
	for (link = &nvrm_queues; *link != 0; link = &(*link)->next)
		if ( *link == nvrm ) {
			*link = nvrm->next;
			break;
		}
	pthread_mutex_unlock(&nvrm_queues_lock);
	SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->copy);
	SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->channel);
	SparkNvrmHostClose(&nvrm_gpu,&nvrm->worker);
	if ( nvrm->bounce.bytes != 0u )
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm->bounce);
	if ( nvrm->slots.bytes != 0u )
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm->slots);
	pthread_mutex_destroy(&nvrm->history_lock);
	free(nvrm);
	queue->backend = 0;
}

SparkStatus SparkDeviceBackendQueueWait(SparkDeviceQueue *queue, uint64_t sequence, uint64_t timeout_ns)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	SparkNvrmWait wait;
	SparkStatus status = SPARK_STATUS_OK;
	int expired = 0;
	SparkNvrmWaitBegin(&wait);
	if ( nvrm->channel.unfenced_compute != 0u ) NVRM_TRY(SparkNvrmChannelFlushCompute(&nvrm_gpu,&nvrm->channel,queue->owner));
	if ( NvrmCompletedSequence(nvrm) >= sequence ) return(SPARK_STATUS_OK);
	wait.start = SparkMonotonicNs();
	pthread_mutex_lock(&nvrm->history_lock);
	wait.predicted_ns = SparkNvrmWaitPredict(&nvrm->history);
	pthread_mutex_unlock(&nvrm->history_lock);
	while ( NvrmCompletedSequence(nvrm) < sequence && (expired = SparkNvrmWaitPace(&wait,timeout_ns)) == 0 )
		if ( SparkNvrmWaitDue(&wait,SPARK_NVRM_WAIT_WATCH_NS) != 0 && (status = NvrmWatch(queue->id,&wait,"queue_wait")) != SPARK_STATUS_OK )
			break;
	if ( status == SPARK_STATUS_OK && expired == 0 ) {
		pthread_mutex_lock(&nvrm->history_lock);
		SparkNvrmWaitLearn(&nvrm->history,&wait);
		pthread_mutex_unlock(&nvrm->history_lock);
	}
	SparkNvrmWaitEnd(&wait);
	if ( status == SPARK_STATUS_OK && expired != 0 )
		status = NvrmWatch(queue->id,0,"queue_wait");
	if ( status != SPARK_STATUS_OK ) return(status);
	return(expired != 0 ? SPARK_STATUS_PENDING : SPARK_STATUS_OK);
}

static uint32_t NvrmSlotFree(const NvrmQueue *nvrm, uint64_t start, uint64_t end);

static void NvrmRetireChannelSegments(SparkNvrmChannel *channel)
{
	const uint64_t completed = SparkNvrmChannelCompleted(channel);
	while ( channel->segment_count != 0u && channel->segments[channel->segment_head].value <= completed ) {
		channel->segment_head = (channel->segment_head + 1u) % SPARK_NVRM_CHANNEL_ENTRIES;
		channel->segment_count--;
	}
}

static uint32_t NvrmChannelPushFits(const SparkNvrmChannel *channel, uint64_t start, uint64_t end)
{
	uint64_t tail;
	if ( channel->segment_count == 0u ) return(1u);
	tail = channel->segments[channel->segment_head].start;
	if ( tail < channel->push_submitted ) return(start >= channel->push_submitted || end <= tail ? 1u : 0u);
	if ( tail > channel->push_submitted ) return(start >= channel->push_submitted && end <= tail ? 1u : 0u);
	return(0u);
}

static uint32_t NvrmChannelLowRoom(SparkNvrmChannel *channel)
{
	uint64_t start,end;
	if ( channel->entries == 0u || channel->push.bytes == 0u ) return(0u);
	if ( channel->segment_count + NVRM_DRAIN_HEADROOM >= channel->entries || channel->segment_count + NVRM_DRAIN_HEADROOM >= SPARK_NVRM_CHANNEL_ENTRIES ) {
		NvrmRetireChannelSegments(channel);
		if ( channel->segment_count + NVRM_DRAIN_HEADROOM >= channel->entries || channel->segment_count + NVRM_DRAIN_HEADROOM >= SPARK_NVRM_CHANNEL_ENTRIES )
			return(1u);
	}
	start = channel->push_used + NVRM_DRAIN_PUSH_RESERVE <= channel->push.bytes ? channel->push_used : 0u;
	end = start + NVRM_DRAIN_PUSH_RESERVE;
	if ( NvrmChannelPushFits(channel,start,end) != 0u ) return(0u);
	NvrmRetireChannelSegments(channel);
	return(NvrmChannelPushFits(channel,start,end) == 0u ? 1u : 0u);
}

static uint32_t NvrmSlotsLowRoom(NvrmQueue *nvrm)
{
	uint64_t start,completed;
	if ( nvrm->slots.bytes == 0u ) return(0u);
	start = nvrm->slot_head + NVRM_DRAIN_SLOT_RESERVE <= nvrm->slots.bytes ? nvrm->slot_head : 0u;
	if ( nvrm->slot_count + NVRM_DRAIN_HEADROOM < NVRM_SLOT_RECORDS && NvrmSlotFree(nvrm,start,start + NVRM_DRAIN_SLOT_RESERVE) != 0u )
		return(0u);
	completed = SparkNvrmChannelCompleted(&nvrm->channel);
	while ( nvrm->slot_count != 0u && nvrm->slot_records[nvrm->slot_first].value <= completed ) {
		nvrm->slot_first = (nvrm->slot_first + 1u) % NVRM_SLOT_RECORDS;
		nvrm->slot_count--;
	}
	if ( nvrm->slot_count + NVRM_DRAIN_HEADROOM >= NVRM_SLOT_RECORDS ) return(1u);
	return(NvrmSlotFree(nvrm,start,start + NVRM_DRAIN_SLOT_RESERVE) == 0u ? 1u : 0u);
}

uint32_t SparkDeviceBackendQueueNeedsDrain(SparkDeviceQueue *queue, uint64_t *target_sequence)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	const uint64_t done = NvrmCompletedSequence(nvrm);
	uint32_t need = 0u;
	if ( done >= queue->submitted ) return(0u);
	if ( queue->submitted - done >= NVRM_SEQUENCES - NVRM_DRAIN_HEADROOM ) need = 1u;
	else if ( NvrmSlotsLowRoom(nvrm) != 0u ) need = 1u;
	else if ( NvrmChannelLowRoom(&nvrm->channel) != 0u || NvrmChannelLowRoom(&nvrm->copy) != 0u ) need = 1u;
	if ( need == 0u ) return(0u);
	*target_sequence = queue->submitted - done > NVRM_DRAIN_STEP ? done + NVRM_DRAIN_STEP : queue->submitted;
	return(1u);
}

uint64_t SparkDeviceBackendQueueCompleted(SparkDeviceQueue *queue)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	if ( nvrm->channel.unfenced_compute != 0u ) (void)SparkNvrmChannelFlushCompute(&nvrm_gpu,&nvrm->channel,queue->owner);
	return(NvrmCompletedSequence(nvrm));
}

SparkStatus SparkDeviceBackendQueueCapture(SparkDeviceQueue *queue, uint32_t capturing)
{
	(void)capturing;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"queue_capture",queue->owner,0,"only the owner of an adopted queue records it into a graph"));
}

SparkStatus SparkDeviceBackendQueueHostCallback(SparkDeviceQueue *queue, SparkDeviceHostFunction function, void *context)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	SparkNvrmHostItem item;
	NVRM_TRY(NvrmRoom(queue,"host_callback"));
	memset(&item,0,sizeof(item));
	item.kind = SPARK_NVRM_HOST_CALL;
	item.function = function;
	item.context = context;
	NVRM_TRY(SparkNvrmHostWork(&nvrm_gpu,NvrmOn(nvrm,&nvrm->channel),&nvrm->worker,&item,0,queue->owner));
	NvrmEnd(queue,NVRM_OPERATION_HOST,0);
	return(SPARK_STATUS_OK);
}

static SparkStatus NvrmEventGrow(void)
{
	SparkNvrmMemory *chunk;
	uint32_t slot;
	if ( nvrm_events.chunk_count == NVRM_EVENT_CHUNKS )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"event_create","",0,"every event slot the backend keeps is in use"));
	chunk = &nvrm_events.chunks[nvrm_events.chunk_count];
	NVRM_TRY(SparkNvrmMemoryAllocate(&nvrm_gpu,NVRM_EVENT_CHUNK_BYTES,SPARK_NVRM_MEMORY_HOST,chunk,"event"));
	for (slot = NVRM_EVENT_SLOTS_PER_CHUNK; slot > 0u; slot--)
		nvrm_events.free_slots[nvrm_events.free_count++] = nvrm_events.chunk_count * NVRM_EVENT_SLOTS_PER_CHUNK + slot - 1u;
	nvrm_events.chunk_count++;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendEventCreate(SparkDeviceEvent *event)
{
	NvrmEvent *nvrm = (NvrmEvent *)calloc(1u,sizeof(*nvrm));
	const SparkNvrmMemory *chunk;
	SparkStatus status = SPARK_STATUS_OK;
	if ( nvrm == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"event_create","",ENOMEM,"out of host memory"));
	if ( nvrm_events.free_count == 0u )
		status = NvrmEventGrow();
	if ( status != SPARK_STATUS_OK ) {
		free(nvrm);
		SPARK_FAIL(status);
	}
	nvrm->slot = nvrm_events.free_slots[--nvrm_events.free_count];
	chunk = &nvrm_events.chunks[nvrm->slot / NVRM_EVENT_SLOTS_PER_CHUNK];
	nvrm->address = chunk->address + (uint64_t)(nvrm->slot % NVRM_EVENT_SLOTS_PER_CHUNK) * SPARK_NVRM_MARK_BYTES;
	nvrm->cpu = chunk->cpu + (uint64_t)(nvrm->slot % NVRM_EVENT_SLOTS_PER_CHUNK) * SPARK_NVRM_MARK_BYTES;
	memset(nvrm->cpu,0,SPARK_NVRM_MARK_BYTES);
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	pthread_mutex_init(&nvrm->lock,0);
	event->backend = nvrm;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendEventDestroy(SparkDeviceEvent *event)
{
	NvrmEvent *nvrm = (NvrmEvent *)event->backend;
	if ( nvrm != 0 ) {
		nvrm_events.free_slots[nvrm_events.free_count++] = nvrm->slot;
		pthread_mutex_destroy(&nvrm->lock);
		free(nvrm);
	}
	event->backend = 0;
}

SparkStatus SparkDeviceBackendEventRecord(SparkDeviceEvent *event, SparkDeviceQueue *queue)
{
	NvrmEvent *nvrm = (NvrmEvent *)event->backend;
	NvrmQueue *owner = (NvrmQueue *)queue->backend;
	NVRM_TRY(NvrmRoom(queue,"event_record"));
	NVRM_TRY(SparkNvrmMark(&nvrm_gpu,NvrmOn(owner,&owner->channel),nvrm->address,nvrm->generation + 1u,0,queue->owner));
	pthread_mutex_lock(&nvrm->lock);
	nvrm->generation++;
	nvrm->queue_id = queue->id;
	pthread_mutex_unlock(&nvrm->lock);
	NvrmEnd(queue,NVRM_OPERATION_RECORD,0);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendQueueWaitEvent(SparkDeviceQueue *queue, SparkDeviceEvent *event)
{
	const NvrmEvent *nvrm = (const NvrmEvent *)event->backend;
	NvrmQueue *waiter = (NvrmQueue *)queue->backend;
	NVRM_TRY(NvrmRoom(queue,"queue_wait_event"));
	NVRM_TRY(SparkNvrmAwait(&nvrm_gpu,NvrmOn(waiter,&waiter->channel),nvrm->address,nvrm->generation,0,queue->owner));
	NvrmEnd(queue,NVRM_OPERATION_AWAIT,0);
	return(SPARK_STATUS_OK);
}

static uint64_t NvrmEventReached(const NvrmEvent *nvrm)
{
	return(__atomic_load_n((const volatile uint64_t *)(const void *)nvrm->cpu,__ATOMIC_ACQUIRE));
}

SparkStatus SparkDeviceBackendEventWait(SparkDeviceEvent *event, uint64_t timeout_ns)
{
	NvrmEvent *nvrm = (NvrmEvent *)event->backend;
	uint64_t generation,queue_id;
	SparkNvrmWait wait;
	SparkStatus status = SPARK_STATUS_OK;
	int expired = 0;
	pthread_mutex_lock(&nvrm->lock);
	generation = nvrm->generation;
	queue_id = nvrm->queue_id;
	pthread_mutex_unlock(&nvrm->lock);
	SparkNvrmWaitBegin(&wait);
	while ( NvrmEventReached(nvrm) < generation && (expired = SparkNvrmWaitPace(&wait,timeout_ns)) == 0 )
		if ( SparkNvrmWaitDue(&wait,SPARK_NVRM_WAIT_WATCH_NS) != 0 && (status = NvrmWatch(queue_id,&wait,"event_wait")) != SPARK_STATUS_OK )
			break;
	SparkNvrmWaitEnd(&wait);
	if ( status == SPARK_STATUS_OK && expired != 0 )
		status = NvrmWatch(queue_id,0,"event_wait");
	if ( status != SPARK_STATUS_OK ) return(status);
	return(expired != 0 ? SPARK_STATUS_PENDING : SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendEventElapsed(SparkDeviceEvent *start, SparkDeviceEvent *stop, uint64_t *nanoseconds)
{
	const NvrmEvent *first = (const NvrmEvent *)start->backend,*last = (const NvrmEvent *)stop->backend;
	const uint64_t begun = __atomic_load_n((const volatile uint64_t *)(const void *)(first->cpu + SPARK_NVRM_MARK_TIME_OFFSET + sizeof(uint64_t)),__ATOMIC_ACQUIRE);
	const uint64_t ended = __atomic_load_n((const volatile uint64_t *)(const void *)(last->cpu + SPARK_NVRM_MARK_TIME_OFFSET + sizeof(uint64_t)),__ATOMIC_ACQUIRE);
	if ( ended < begun )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"event_elapsed","",0,"the stop event's GPU time is before the start event's"));
	*nanoseconds = ended - begun;
	return(SPARK_STATUS_OK);
}

static _Thread_local const SparkNvrmMemoryImage *nvrm_memory_image;

void SparkNvrmMemoryLibrarySet(const SparkNvrmMemoryImage *image)
{
	nvrm_memory_image = image;
}

SparkStatus SparkDeviceBackendLibraryLoad(SparkDeviceLibrary *library, const char *path)
{
	NvrmLibrary *nvrm = (NvrmLibrary *)calloc(1u,sizeof(*nvrm));
	SparkStatus status;
	if ( nvrm == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"library_load",library->owner,ENOMEM,"out of host memory"));
	status = nvrm_memory_image != 0 ?
		SparkNvrmProgramLoad(&nvrm_gpu,nvrm_memory_image->cubin,nvrm_memory_image->cubin_bytes,
			nvrm_memory_image->manifest,nvrm_memory_image->manifest_bytes,&nvrm->program,library->owner) :
		SparkNvrmProgramLoadFile(&nvrm_gpu,path,&nvrm->program,library->owner);
	if ( status != SPARK_STATUS_OK ) {
		free(nvrm);
		SPARK_FAIL(status);
	}
	library->backend = nvrm;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendLibraryUnload(SparkDeviceLibrary *library)
{
	NvrmLibrary *nvrm = (NvrmLibrary *)library->backend;
	if ( nvrm != 0 ) {
		SparkNvrmProgramRelease(&nvrm_gpu,&nvrm->program);
		free(nvrm);
	}
	library->backend = 0;
}

static SparkStatus NvrmKernelLayout(NvrmKernel *nvrm, SparkDeviceKernel *kernel, const SparkNvrmManifestKernel *reported)
{
	uint32_t index;
	nvrm->parameters = (SparkDeviceParameter *)calloc(reported->parameter_count != 0u ? reported->parameter_count : 1u,sizeof(*nvrm->parameters));
	if ( nvrm->parameters == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"kernel_create",kernel->name,ENOMEM,"out of host memory for the parameter table"));
	for (index = 0u; index < reported->parameter_count; index++) {
		nvrm->parameters[index].offset = reported->parameters[index].offset;
		nvrm->parameters[index].bytes = reported->parameters[index].bytes;
		nvrm->parameters[index].align = reported->parameters[index].align;
	}
	kernel->info.parameter_count = reported->parameter_count;
	kernel->info.parameter_bytes = nvrm->kernel->parameter_bytes;
	kernel->info.parameters = nvrm->parameters;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendKernelShortName(SparkDeviceLibrary *library, const char *name, char short_name[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u])
{
	const NvrmLibrary *nvrm = (const NvrmLibrary *)library->backend;
	SparkNvrmShortName(name,short_name);
	if ( nvrm == 0 || SparkNvrmCubinKernelNamed(&nvrm->program.cubin,short_name) == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND,"kernel_create",short_name,0,"the kernel library has no kernel with that symbol"));
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendKernelCreate(SparkDeviceKernel *kernel, const char *name)
{
	const NvrmLibrary *library = (const NvrmLibrary *)kernel->library->backend;
	const SparkNvrmCubinKernel *found = SparkNvrmCubinKernelNamed(&library->program.cubin,name);
	const SparkNvrmManifestKernel *reported = SparkNvrmManifestKernelNamed(&library->program.manifest,name);
	NvrmKernel *nvrm;
	SparkStatus status;
	if ( found == 0 || reported == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND,"kernel_create",name,0,"the kernel library has no kernel by that name"));
	if ( SparkNvrmKernelRunnable(found,name) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	nvrm = (NvrmKernel *)calloc(1u,sizeof(*nvrm));
	if ( nvrm == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"kernel_create",name,ENOMEM,"out of host memory"));
	nvrm->library = library;
	nvrm->kernel = found;
	nvrm->overlay_index = -1;
	status = NvrmKernelLayout(nvrm,kernel,reported);
	if ( status != SPARK_STATUS_OK ) {
		free(nvrm);
		SPARK_FAIL(status);
	}
	kernel->info.max_threads = reported->max_threads != 0u ? reported->max_threads : NVRM_DEFAULT_THREADS;
	kernel->info.simd_width = NVRM_WARP_THREADS;
	kernel->info.static_shared_bytes = reported->shared_bytes;
	kernel->backend = nvrm;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkNvrmKernelResources(const SparkDeviceKernel *kernel, uint32_t *registers, uint32_t *stack_bytes, uint32_t *shared_bytes)
{
	const NvrmKernel *nvrm = kernel != 0 ? (const NvrmKernel *)kernel->backend : 0;
	if ( nvrm == 0 || registers == 0 || stack_bytes == 0 || shared_bytes == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"kernel_info",0,0,"needs a live nvrm kernel and every output"));
	*registers = nvrm->kernel->registers;
	*stack_bytes = nvrm->kernel->stack_bytes;
	*shared_bytes = nvrm->kernel->shared_bytes;
	return(SPARK_STATUS_OK);
}

void SparkNvrmKernelSetOverlayIndex(SparkDeviceKernel *kernel, int32_t overlay_index)
{
	NvrmKernel *nvrm = kernel != 0 ? (NvrmKernel *)kernel->backend : 0;
	if ( nvrm != 0 )
		nvrm->overlay_index = overlay_index;
}

int32_t SparkNvrmKernelOverlayIndex(const SparkDeviceKernel *kernel)
{
	const NvrmKernel *nvrm = kernel != 0 ? (const NvrmKernel *)kernel->backend : 0;
	return(nvrm != 0 ? nvrm->overlay_index : -1);
}

int SparkNvrmOccupancyLimitsOf(SparkNvrmOccupancyLimits *limits)
{
	if ( limits == 0 || nvrm_gpu.warps_per_sm == 0u ) return(0);
	limits->warps_per_sm = nvrm_gpu.warps_per_sm;
	limits->registers_per_sm = SPARK_NVRM_OCCUPANCY_REGISTERS_PER_SM;
	limits->blocks_per_sm = SPARK_NVRM_OCCUPANCY_BLOCKS_PER_SM;
	limits->shared_per_sm = SPARK_NVRM_OCCUPANCY_SHARED_PER_SM;
	limits->register_unit = SPARK_NVRM_OCCUPANCY_REGISTER_UNIT;
	limits->shared_unit = SPARK_NVRM_OCCUPANCY_SHARED_UNIT;
	return(1);
}

SparkStatus SparkNvrmVideoMemoryInfo(uint64_t *free_bytes, uint64_t *total_bytes)
{
	if ( nvrm_gpu.integrated != 0u )
		return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_info",0,0,"an integrated GPU has no video memory"));
	return(SparkNvrmVideoBytes(&nvrm_gpu,total_bytes,free_bytes,"memory_info"));
}

void SparkDeviceBackendKernelDestroy(SparkDeviceKernel *kernel)
{
	NvrmKernel *nvrm = (NvrmKernel *)kernel->backend;
	if ( nvrm != 0 ) {
		free(nvrm->parameters);
		free(nvrm);
	}
	kernel->info.parameters = 0;
	kernel->backend = 0;
}

static uint32_t NvrmSlotFree(const NvrmQueue *nvrm, uint64_t start, uint64_t end)
{
	uint64_t tail;
	if ( nvrm->slot_count == 0u ) return(1u);
	if ( nvrm->slot_count == NVRM_SLOT_RECORDS ) return(0u);
	tail = nvrm->slot_records[nvrm->slot_first].start;
	if ( tail < nvrm->slot_head ) return(start >= nvrm->slot_head || end <= tail ? 1u : 0u);
	if ( tail > nvrm->slot_head ) return(start >= nvrm->slot_head && end <= tail ? 1u : 0u);
	return(0u);
}

static SparkStatus NvrmSlot(NvrmQueue *nvrm, uint32_t bytes, const char *owner, uint64_t *start)
{
	uint64_t completed;
	if ( nvrm->slots.bytes == 0u )
		NVRM_TRY(SparkNvrmMemoryAllocate(&nvrm_gpu,NVRM_SLOT_RING_BYTES,SparkNvrmLaunchControlKind(&nvrm_gpu),&nvrm->slots,owner));
	*start = nvrm->slot_head + bytes <= nvrm->slots.bytes ? nvrm->slot_head : 0u;
	if ( NvrmSlotFree(nvrm,*start,*start + bytes) != 0u ) return(SPARK_STATUS_OK);
	completed = SparkNvrmChannelCompleted(&nvrm->channel);
	while ( nvrm->slot_count != 0u && nvrm->slot_records[nvrm->slot_first].value <= completed ) {
		nvrm->slot_first = (nvrm->slot_first + 1u) % NVRM_SLOT_RECORDS;
		nvrm->slot_count--;
	}
	while ( NvrmSlotFree(nvrm,*start,*start + bytes) == 0u ) {
		if ( nvrm->channel.unfenced_compute != 0u && nvrm->slot_records[nvrm->slot_first].value > nvrm->channel.fence_value )
			NVRM_TRY(SparkNvrmChannelFlushCompute(&nvrm_gpu,&nvrm->channel,owner));
		NVRM_TRY(NvrmWaitChannel(nvrm->queue->id,&nvrm->channel,nvrm->slot_records[nvrm->slot_first].value,"kernel_launch"));
		nvrm->slot_first = (nvrm->slot_first + 1u) % NVRM_SLOT_RECORDS;
		nvrm->slot_count--;
	}
	return(SPARK_STATUS_OK);
}

static void NvrmSlotTaken(NvrmQueue *nvrm, uint64_t start, uint32_t bytes, uint64_t value)
{
	SparkNvrmSegment *record = &nvrm->slot_records[(nvrm->slot_first + nvrm->slot_count) % NVRM_SLOT_RECORDS];
	record->start = start;
	record->end = start + bytes;
	record->value = value;
	nvrm->slot_count++;
	nvrm->slot_head = start + bytes;
}

static void NvrmLaunchRequestFill(const SparkDeviceKernel *kernel, const SparkDeviceLaunch *launch, SparkNvrmLaunchRequest *request)
{
	NvrmKernel *compiled = (NvrmKernel *)kernel->backend;
	request->kernel = compiled->kernel;
	request->grid[0] = launch->groups.x;
	request->grid[1] = launch->groups.y;
	request->grid[2] = launch->groups.z;
	request->block[0] = launch->threads.x;
	request->block[1] = launch->threads.y;
	request->block[2] = launch->threads.z;
	request->dynamic_shared_bytes = launch->shared_bytes;
	request->arguments = launch->constants;
	request->argument_bytes = launch->constant_bytes;
	request->cluster[0] = launch->cluster.x;
	request->cluster[1] = launch->cluster.y;
	request->cluster[2] = launch->cluster.z;
	request->dependent = launch->dependent;
	request->qmd_cache = &compiled->qmd_cache;
}

static SparkStatus NvrmBindingsRefused(const SparkDeviceKernel *kernel, const char *operation)
{
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,operation,kernel->name,0,
		"nvrm kernels take every argument in their parameter block; pass it as the launch's constants"));
}

static SparkStatus NvrmLaunchSubmit(SparkDeviceQueue *queue, const SparkDeviceKernel *kernel, const SparkDeviceLaunch *launch, NvrmOperation op)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	const NvrmKernel *compiled = (const NvrmKernel *)kernel->backend;
	SparkNvrmLaunchRequest request;
	const uint32_t bytes = SparkNvrmLaunchSlotBytes(compiled->kernel);
	uint64_t value = 0u,start = 0u;
	memset(&request,0,sizeof(request));
	NVRM_TRY(NvrmSlot(nvrm,bytes,queue->owner,&start));
	request.slot = nvrm->slots.cpu + start; request.slot_address = nvrm->slots.address + start; request.slot_bytes = bytes;
	NvrmLaunchRequestFill(kernel,launch,&request);
	NVRM_TRY(SparkNvrmLaunch(&nvrm_gpu,NvrmOn(nvrm,&nvrm->channel),&compiled->library->program,&request,&value,queue->owner));
	if ( SparkNvrmOverlayStatsEnabled() != 0u && compiled->overlay_index >= 0 ) SparkNvrmOverlayRecord((uint32_t)compiled->overlay_index,1u,0u);
	NvrmSlotTaken(nvrm,start,bytes,value);
	memcpy(nvrm->kernel,kernel->name,sizeof(nvrm->kernel)); nvrm->kernel_sequence = queue->submitted;
	NvrmEnd(queue,op,kernel);
	return(SPARK_STATUS_OK);
}
SparkStatus SparkDeviceBackendKernelLaunch(SparkDeviceQueue *queue, const SparkDeviceKernel *kernel, const SparkDeviceLaunch *launch, SparkDeviceAllocation *const *allocations)
{
	(void)allocations;
	if ( launch->binding_count != 0u ) return(NvrmBindingsRefused(kernel,"kernel_launch"));
	NVRM_TRY(NvrmRoom(queue,"kernel_launch"));
	return(NvrmLaunchSubmit(queue,kernel,launch,NVRM_OPERATION_LAUNCH));
}

#define NVRM_INSTANCE UINT64_C(0x6e76726d00000001)
#define NVRM_SHARED_GRANULARITY SPARK_NVRM_HUGE_PAGE_BYTES

SparkStatus SparkDeviceBackendThreadInstance(SparkDeviceInstance *instance)
{
	*instance = NVRM_INSTANCE;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendThreadBind(SparkDeviceInstance instance)
{
	if ( instance != NVRM_INSTANCE )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"thread_bind","",0,"not the instance this device layer returned"));
	return(SPARK_STATUS_OK);
}

static uint32_t NvrmSharedAligned(uint64_t value)
{
	return((value & (NVRM_SHARED_GRANULARITY - 1u)) == 0u ? 1u : 0u);
}

static SparkStatus NvrmSpansRoom(NvrmSpans *spans, uint32_t more, const char *operation)
{
	NvrmSpan *grown;
	uint32_t capacity = spans->capacity != 0u ? spans->capacity : 64u;
	if ( spans->count + more <= spans->capacity ) return(SPARK_STATUS_OK);
	while ( capacity < spans->count + more )
		capacity *= 2u;
	grown = (NvrmSpan *)realloc(spans->items,(size_t)capacity * sizeof(*grown));
	if ( grown == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,operation,"",ENOMEM,"out of host memory for the shared memory table"));
	spans->items = grown;
	spans->capacity = capacity;
	return(SPARK_STATUS_OK);
}

static uint32_t NvrmSpansFirstEnding(const NvrmSpans *spans, uint64_t address)
{
	uint32_t index = 0u;
	while ( index < spans->count && spans->items[index].address + spans->items[index].bytes <= address )
		index++;
	return(index);
}

static void NvrmSpansInsert(NvrmSpans *spans, uint32_t index, uint64_t address, uint64_t bytes, SparkDeviceMemoryHandle memory)
{
	memmove(spans->items + index + 1u,spans->items + index,(size_t)(spans->count - index) * sizeof(spans->items[0]));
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
	memmove(spans->items + index,spans->items + index + count,(size_t)(spans->count - index - count) * sizeof(spans->items[0]));
	spans->count -= count;
}

static NvrmShared *NvrmSharedFind(SparkDeviceMemoryHandle memory)
{
	uint32_t index;
	for (index = 0u; index < nvrm_shared_count; index++)
		if ( nvrm_shared[index].id == memory ) return(&nvrm_shared[index]);
	return(0);
}

static SparkStatus NvrmSharedAdd(uint32_t handle, uint64_t bytes, uint32_t host, SparkDeviceMemoryHandle *memory, const char *operation)
{
	SparkStatus status = SPARK_STATUS_OK;
	pthread_mutex_lock(&nvrm_shared_lock);
	if ( nvrm_shared_count == nvrm_shared_capacity ) {
		const uint32_t capacity = nvrm_shared_capacity != 0u ? nvrm_shared_capacity * 2u : 64u;
		NvrmShared *grown = (NvrmShared *)realloc(nvrm_shared,(size_t)capacity * sizeof(*grown));
		if ( grown == 0 )
			status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,operation,"",ENOMEM,"out of host memory for the shared memory table");
		else {
			nvrm_shared = grown;
			nvrm_shared_capacity = capacity;
		}
	}
	if ( status == SPARK_STATUS_OK ) {
		NvrmShared *shared = &nvrm_shared[nvrm_shared_count++];
		memset(shared,0,sizeof(*shared));
		shared->id = ++nvrm_shared_serial;
		shared->handle = handle;
		shared->bytes = bytes;
		shared->held = 1u;
		shared->host = host;
		*memory = shared->id;
	}
	pthread_mutex_unlock(&nvrm_shared_lock);
	return(status);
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
	free(nvrm_shared);
	free(nvrm_reservations.items);
	free(nvrm_mappings.items);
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
	held = bytes != 0u && address + bytes > address && index < nvrm_reservations.count && nvrm_reservations.items[index].address <= address &&
		address + bytes <= nvrm_reservations.items[index].address + nvrm_reservations.items[index].bytes ? 1u : 0u;
	pthread_mutex_unlock(&nvrm_shared_lock);
	return(held);
}

static uint32_t NvrmMappingsSpan(uint64_t address, uint64_t bytes, uint32_t write)
{
	uint32_t index,spanned = 0u;
	uint64_t reached = address;
	pthread_mutex_lock(&nvrm_shared_lock);
	index = NvrmSpansFirstEnding(&nvrm_mappings,address);
	while ( index < nvrm_mappings.count && nvrm_mappings.items[index].address <= reached && reached < address + bytes &&
		(write == 0u || nvrm_mappings.items[index].writable != 0u) ) {
		reached = nvrm_mappings.items[index].address + nvrm_mappings.items[index].bytes;
		index++;
	}
	spanned = bytes != 0u && address + bytes > address && reached >= address + bytes ? 1u : 0u;
	pthread_mutex_unlock(&nvrm_shared_lock);
	return(spanned);
}

SparkStatus SparkNvrmResourceCountsRead(SparkNvrmResourceCounts *counts)
{
	if ( counts == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"resource_counts","",0,"needs an output"));
	memset(counts,0,sizeof(*counts));
	pthread_mutex_lock(&nvrm_shared_lock);
	counts->shared_memory = nvrm_shared_count;
	counts->reservations = nvrm_reservations.count;
	counts->mappings = nvrm_mappings.count;
	pthread_mutex_unlock(&nvrm_shared_lock);
	counts->rm_objects = __atomic_load_n(&nvrm_gpu.rm.objects,__ATOMIC_ACQUIRE);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryGranularity(uint32_t granularity, uint64_t *bytes)
{
	(void)granularity;
	*bytes = NVRM_SHARED_GRANULARITY;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryCreate(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	uint32_t handle = 0u;
	SparkStatus status;
	if ( NvrmSharedAligned(bytes) == 0u )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_create",owner,0,"a shared allocation is a multiple of 2 MiB"));
	NVRM_TRY(nvrm_gpu.integrated != 0u ? SparkNvrmSystemAllocate(&nvrm_gpu,bytes,SparkNvrmSystemPageBytes(bytes),SPARK_NVRM_MEMORY_SYSTEM,&handle,owner) :
		SparkNvrmVideoAllocate(&nvrm_gpu,bytes,SPARK_NVRM_HUGE_PAGE_BYTES,&handle,owner));
	status = NvrmSharedAdd(handle,bytes,0u,memory,"memory_create");
	if ( status != SPARK_STATUS_OK ) {
		(void)SparkNvrmRmFree(&nvrm_gpu.rm,nvrm_gpu.device,handle,"free");
		SPARK_FAIL(status);
	}
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryRelease(SparkDeviceMemoryHandle memory)
{
	NvrmShared *shared;
	pthread_mutex_lock(&nvrm_shared_lock);
	shared = NvrmSharedFind(memory);
	if ( shared == 0 || shared->held == 0u ) {
		pthread_mutex_unlock(&nvrm_shared_lock);
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_release","",0,"not a live shared memory handle of this process"));
	}
	shared->held = 0u;
	NvrmSharedSettle(shared);
	pthread_mutex_unlock(&nvrm_shared_lock);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryExport(SparkDeviceMemoryHandle memory, int *fd)
{
	NvrmShared *shared;
	SparkStatus status;
	pthread_mutex_lock(&nvrm_shared_lock);
	shared = NvrmSharedFind(memory);
	status = shared != 0 && shared->held != 0u ? SparkNvrmShareExport(&nvrm_gpu,shared->handle,fd,"") :
		SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_export","",0,"not a live shared memory handle of this process");
	pthread_mutex_unlock(&nvrm_shared_lock);
	return(status);
}

SparkStatus SparkDeviceBackendMemoryImport(SparkDeviceMemoryHandle *memory, int fd, const char *owner)
{
	uint32_t handle = 0u;
	uint64_t bytes = 0u;
	SparkStatus status;
	NVRM_TRY(SparkNvrmShareImport(&nvrm_gpu,fd,&handle,&bytes,owner));
	status = NvrmSharedAligned(bytes) != 0u && bytes != 0u ? NvrmSharedAdd(handle,bytes,0u,memory,"memory_import") :
		SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_import",owner,0,"the descriptor's memory is not a whole number of 2 MiB pages");
	if ( status != SPARK_STATUS_OK ) {
		(void)SparkNvrmRmFree(&nvrm_gpu.rm,nvrm_gpu.device,handle,"free");
		SPARK_FAIL(status);
	}
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryCreateHost(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	uint32_t handle = 0u;
	SparkStatus status;
	if ( NvrmSharedAligned(bytes) == 0u )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_create_host",owner,0,"host memory is created in whole 2 MiB granules"));
	NVRM_TRY(SparkNvrmSystemAllocate(&nvrm_gpu,bytes,SparkNvrmWriteBackPageBytes(bytes),SPARK_NVRM_MEMORY_SYSTEM_WRITE_BACK,&handle,owner));
	status = NvrmSharedAdd(handle,bytes,1u,memory,"memory_create_host");
	if ( status != SPARK_STATUS_OK ) {
		(void)SparkNvrmRmFree(&nvrm_gpu.rm,nvrm_gpu.device,handle,"free");
		SPARK_FAIL(status);
	}
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendAddressReserve(SparkDeviceAddress *address, uint64_t bytes, const char *owner)
{
	uint64_t reserved = 0u;
	SparkStatus status;
	uint32_t index;
	if ( NvrmSharedAligned(bytes) == 0u )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"address_reserve",owner,0,"a reservation is a multiple of 2 MiB"));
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
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendAddressRelease(SparkDeviceAddress address, uint64_t bytes)
{
	uint32_t index,mapping;
	pthread_mutex_lock(&nvrm_shared_lock);
	index = NvrmSpansFirstEnding(&nvrm_reservations,address);
	mapping = NvrmSpansFirstEnding(&nvrm_mappings,address);
	if ( index >= nvrm_reservations.count || nvrm_reservations.items[index].address != address || nvrm_reservations.items[index].bytes != bytes ) {
		pthread_mutex_unlock(&nvrm_shared_lock);
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"address_release","",0,"not a whole reservation of this process"));
	}
	if ( mapping < nvrm_mappings.count && nvrm_mappings.items[mapping].address < address + bytes ) {
		pthread_mutex_unlock(&nvrm_shared_lock);
		return(SparkDeviceRecordError(SPARK_STATUS_BUSY,"address_release","",0,"the reservation still holds a mapping"));
	}
	NvrmSpansRemove(&nvrm_reservations,index,1u);
	pthread_mutex_unlock(&nvrm_shared_lock);
	SparkNvrmVirtualRelease(&nvrm_gpu,address,bytes);
	return(SPARK_STATUS_OK);
}

static SparkStatus NvrmMapCheck(SparkDeviceAddress address, uint64_t bytes, const NvrmShared *shared, uint64_t offset)
{
	const uint32_t reservation = NvrmSpansFirstEnding(&nvrm_reservations,address);
	const uint32_t mapping = NvrmSpansFirstEnding(&nvrm_mappings,address);
	if ( NvrmSharedAligned(address) == 0u || NvrmSharedAligned(bytes) == 0u || NvrmSharedAligned(offset) == 0u || address + bytes < address )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,"a mapping's address, size and offset are multiples of 2 MiB"));
	if ( reservation >= nvrm_reservations.count || nvrm_reservations.items[reservation].address > address ||
		nvrm_reservations.items[reservation].address + nvrm_reservations.items[reservation].bytes < address + bytes )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,"a mapping lies inside one reservation of this process"));
	if ( mapping < nvrm_mappings.count && nvrm_mappings.items[mapping].address < address + bytes )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,"the range already holds a mapping"));
	if ( shared == 0 || shared->held == 0u )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,"not a live shared memory handle of this process"));
	if ( offset > shared->bytes || bytes > shared->bytes - offset )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,"the mapping runs past the end of the memory"));
	return(NvrmSpansRoom(&nvrm_mappings,1u,"memory_map"));
}

static void NvrmCpuUnmap(uint64_t address, uint64_t bytes, int fd)
{
	SparkNvrmReserveCpu(&nvrm_gpu,address,bytes);
	close(fd);
}

SparkStatus SparkDeviceBackendMemoryMap(SparkDeviceAddress address, uint64_t bytes, SparkDeviceMemoryHandle memory, uint64_t offset, uint32_t access)
{
	const uint32_t host = (access & (SPARK_DEVICE_ACCESS_HOST_READ | SPARK_DEVICE_ACCESS_HOST_WRITE)) != 0u ? 1u : 0u;
	const uint32_t device = (access & SPARK_DEVICE_ACCESS_DEVICE_READ) != 0u ? 1u : 0u;
	NvrmShared *shared;
	SparkStatus status;
	int cpu_fd = -1;
	pthread_mutex_lock(&nvrm_shared_lock);
	shared = NvrmSharedFind(memory);
	status = NvrmMapCheck(address,bytes,shared,offset);
	if ( status == SPARK_STATUS_OK && host != 0u && shared->host == 0u )
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_map","",0,"host access maps only host memory");
	if ( status == SPARK_STATUS_OK && host != 0u )
		status = SparkNvrmSystemMapToCpu(&nvrm_gpu,shared->handle,offset,bytes,(access & SPARK_DEVICE_ACCESS_HOST_WRITE) == 0u ? 1u : 0u,
			(void *)(uintptr_t)address,&cpu_fd,"memory_map");
	if ( status == SPARK_STATUS_OK && device != 0u ) {
		status = SparkNvrmGpuMap(&nvrm_gpu,address,bytes,shared->handle,offset,(access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) == 0u ? 1u : 0u,"memory_map");
		if ( status != SPARK_STATUS_OK && cpu_fd >= 0 )
			NvrmCpuUnmap(address,bytes,cpu_fd);
	}
	if ( status == SPARK_STATUS_OK ) {
		const uint32_t index = NvrmSpansFirstEnding(&nvrm_mappings,address);
		NvrmSpansInsert(&nvrm_mappings,index,address,bytes,memory);
		nvrm_mappings.items[index].cpu_fd = cpu_fd;
		nvrm_mappings.items[index].device = device;
		nvrm_mappings.items[index].writable = (access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) != 0u ? 1u : 0u;
		shared->maps++;
	}
	pthread_mutex_unlock(&nvrm_shared_lock);
	return(status);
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
	if ( end < address || first >= nvrm_mappings.count || nvrm_mappings.items[first].address != address || reached != end ) {
		pthread_mutex_unlock(&nvrm_shared_lock);
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"memory_unmap","",0,"an unmap takes one or more whole, adjacent mappings"));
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
	return(SPARK_STATUS_OK);
}

uint32_t SparkDeviceBackendProgramLowersCopies(void)
{
	return(1u);
}

uint32_t SparkDeviceBackendProgramNative(void)
{
	return(0u);
}

SparkStatus SparkDeviceBackendProgramReplay(SparkDeviceQueue *queue)
{
	const SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"program_run",queue->owner,0,
		"the nvrm backend runs programs from their prebuilt segments, never by replaying their operations one by one");
	SPARK_FAIL(status);
}

SparkStatus SparkDeviceBackendProgramBegin(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	(void)queue;
	(void)program;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendProgramPatch(SparkDeviceQueue *queue, SparkDeviceProgram *program, SparkDevicePlace *place)
{
	(void)queue;
	(void)place;
	return(SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR,"program_patch",program->name,0,"the nvrm backend records programs in the device layer"));
}

SparkStatus SparkDeviceBackendProgramEnd(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	(void)queue;
	return(SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR,"program_finish",program->name,0,"the nvrm backend records programs in the device layer"));
}

static void NvrmImageFree(NvrmImage *image)
{
	SparkDeviceProgramOpRelease(image->ops[0]);
	SparkDeviceProgramOpRelease(image->ops[1]);
	free(image->kernels);
	free(image->overlay_counts);
	SparkNvrmLatchRangeGive(image->latch,image->latch_count);
	if ( image->memory.bytes != 0u )
		SparkNvrmMemoryRelease(&nvrm_gpu,&image->memory);
	free(image->steps);
	free(image->patched);
	free(image->place_order);
	free(image->scratch);
	free(image);
}

static SparkStatus NvrmImageDescribe(NvrmImage *image, uint32_t ring, const SparkDeviceProgram *program, uint32_t node, const SparkDeviceLaunch *launch)
{
	const SparkDeviceKernel *kernel = image->kernels[node];
	const NvrmKernel *compiled = (const NvrmKernel *)kernel->backend;
	const SparkNvrmStep *step = &image->steps[node];
	const uint64_t base = (uint64_t)ring * image->ring_stride;
	const uint32_t latch_base = image->latch + ring * image->step_count;
	SparkNvrmLaunchRequest request;
	memset(&request,0,sizeof(request));
	NvrmLaunchRequestFill(kernel,launch,&request);
	request.dependent = 0u;
	request.slot = image->memory.cpu + base + image->slots + step->slot;
	request.slot_address = image->memory.address + base + image->slots + step->slot;
	request.slot_bytes = step->slot_bytes;
	const uint32_t need_release = (node + 1u == image->step_count || image->steps[node + 1u].kind != SPARK_NVRM_STEP_LAUNCH) ? 1u : 0u;
	const uint32_t next_latched = (node + 1u < image->step_count && image->steps[node + 1u].chained == SPARK_NVRM_CHAIN_LATCH) ? 1u : 0u;
	if ( need_release != 0u ) {
		request.release_address = image->memory.address + base;
		request.release_payload = (uint64_t)node + 1u;
	}
	request.latch_arrive = next_latched != 0u ? latch_base + node : 0u;
	request.latch_wait = step->chained == SPARK_NVRM_CHAIN_LATCH ? latch_base + node - 1u : 0u;
	if ( node + 1u < image->step_count && image->steps[node + 1u].chained == SPARK_NVRM_CHAIN_QMD )
		request.next_qmd_address = image->memory.address + base + image->slots + image->steps[node + 1u].slot;
	return(SparkNvrmLaunchDescribe(&nvrm_gpu,&compiled->library->program,&request,program->name));
}

static SparkStatus NvrmImageRefuse(const SparkDeviceProgram *program, const char *text)
{
	const SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"program_finish",program->name,0,text);
	SPARK_FAIL(status);
}

static uint32_t NvrmOpAddressable(const SparkDeviceBuffer *buffer)
{
	return(buffer->device != 0u && buffer->space != SPARK_DEVICE_SPACE_HOST_PAGEABLE ? 1u : 0u);
}

static SparkStatus NvrmOpRefuse(const SparkDeviceProgram *program, uint32_t index, const char *problem)
{
	const SparkDeviceNode *node = &program->nodes[index];
	char text[SPARK_DEVICE_ERROR_TEXT_BYTES];
	const char *after = "no kernel";
	uint32_t back;
	for ( back = index; back > 0u; back-- )
		if ( program->nodes[back - 1u].kind == SPARK_DEVICE_NODE_LAUNCH ) {
			after = program->nodes[back - 1u].kernel->name;
			break;
		}
	snprintf(text,sizeof(text),"node %u of %u, a %s of %llu bytes after kernel %.60s: %s",index,program->node_count,
		node->kind == SPARK_DEVICE_NODE_COPY ? "copy" : "fill",(unsigned long long)node->bytes,after,problem);
	return(NvrmImageRefuse(program,text));
}

static SparkStatus NvrmOpLaunchValues(uint64_t destination, uint64_t second, uint64_t bytes, const SparkDeviceKernel *kernel, SparkDeviceLaunch *launch, uint8_t *block, uint32_t room)
{
	const uint64_t values[3] = {destination,second,bytes}, groups = (bytes + NVRM_OP_BLOCK_BYTES - 1u) / NVRM_OP_BLOCK_BYTES;
	uint32_t index;
	if ( kernel->info.parameters == 0 || kernel->info.parameter_count != 3u || kernel->info.parameter_bytes > room )
		return(SparkDeviceRecordError(SPARK_STATUS_TARGET_MISMATCH,"program_finish",kernel->name,0,"the program copy kernel takes other parameters"));
	memset(block,0,room);
	for ( index = 0u; index < 3u; index++ ) {
		const SparkDeviceParameter *p = &kernel->info.parameters[index];
		if ( p->bytes > sizeof(values[index]) || p->offset + p->bytes > kernel->info.parameter_bytes )
			return(SparkDeviceRecordError(SPARK_STATUS_TARGET_MISMATCH,"program_finish",kernel->name,0,"the program copy kernel takes other parameters"));
		memcpy(block + p->offset,&values[index],p->bytes);
	}
	memset(launch,0,sizeof(*launch));
	launch->groups.x = (uint32_t)(groups == 0u ? 1u : groups < NVRM_OP_GROUPS_MAX ? groups : NVRM_OP_GROUPS_MAX);
	launch->groups.y = launch->groups.z = launch->threads.y = launch->threads.z = launch->dependent = 1u;
	launch->threads.x = NVRM_OP_THREADS; launch->constants = block; launch->constant_bytes = kernel->info.parameter_bytes;
	return(SPARK_STATUS_OK);
}
static SparkStatus NvrmOpLaunch(const SparkDeviceNode *node, const SparkDeviceKernel *kernel, SparkDeviceLaunch *launch, uint8_t *block, uint32_t room)
{
	return(NvrmOpLaunchValues(node->buffers[0].device + node->offsets[0],node->kind == SPARK_DEVICE_NODE_COPY ? node->buffers[1].device + node->offsets[1] : node->value,node->bytes,kernel,launch,block,room));
}
static SparkStatus NvrmDeviceMemOp(SparkDeviceQueue *queue, uint32_t op, uint64_t dst, uint64_t src_or_val, uint64_t bytes)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	SparkDeviceKernel *kernel;
	SparkStatus status = SPARK_STATUS_UNSUPPORTED;
	if ( nvrm_gpu.integrated != 0u && bytes != 0u && (kernel = SparkDeviceProgramOpHold(op,0)) != 0 ) {
		SparkDeviceLaunch launch; uint8_t block[NVRM_OP_PARAMETER_BYTES];
		status = NvrmOpLaunchValues(dst,src_or_val,bytes,kernel,&launch,block,sizeof(block));
		if ( status == SPARK_STATUS_OK ) status = NvrmLaunchSubmit(queue,kernel,&launch,op == SPARK_DEVICE_PROGRAM_OP_COPY ? NVRM_OPERATION_COPY : NVRM_OPERATION_FILL);
		SparkDeviceProgramOpRelease(kernel);
		if ( status == SPARK_STATUS_OK ) return(SPARK_STATUS_OK);
		if ( status != SPARK_STATUS_UNSUPPORTED ) SPARK_FAIL(status);
	}
	status = op == SPARK_DEVICE_PROGRAM_OP_COPY
		? SparkNvrmCopy(&nvrm_gpu,NvrmOn(nvrm,&nvrm->copy),dst,src_or_val,bytes,0,queue->owner)
		: SparkNvrmFill(&nvrm_gpu,NvrmOn(nvrm,&nvrm->copy),dst,(uint8_t)src_or_val,bytes,0,queue->owner);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	NvrmEnd(queue,op == SPARK_DEVICE_PROGRAM_OP_COPY ? NVRM_OPERATION_COPY : NVRM_OPERATION_FILL,0);
	return(SPARK_STATUS_OK);
}

static void NvrmImageOverlayAdd(NvrmImage *image, uint32_t overlay_index)
{
	uint32_t i;
	NvrmOverlayCount *grown;
	for ( i = 0u; i < image->overlay_count; i++ )
		if ( image->overlay_counts[i].index == overlay_index ) { image->overlay_counts[i].count++; return; }
	grown = (NvrmOverlayCount *)realloc(image->overlay_counts,(size_t)(image->overlay_count + 1u) * sizeof(*grown));
	if ( grown == 0 ) return;
	image->overlay_counts = grown;
	image->overlay_counts[image->overlay_count++] = (NvrmOverlayCount){ overlay_index, 1u };
}
static SparkStatus NvrmImageLayout(NvrmImage *image, const SparkDeviceProgram *program)
{
	uint64_t slots = 0u;
	uint32_t index,place;
	for ( index = 0u; index < program->node_count; index++ ) {
		const SparkDeviceNode *node = &program->nodes[index];
		SparkNvrmStep *step = &image->steps[index];
		step->node = index;
		if ( node->kind == SPARK_DEVICE_NODE_COPY || node->kind == SPARK_DEVICE_NODE_FILL ) {
			const uint32_t op = node->kind == SPARK_DEVICE_NODE_COPY ? SPARK_DEVICE_PROGRAM_OP_COPY : SPARK_DEVICE_PROGRAM_OP_FILL;
			const char *failure = 0; char problem[SPARK_DEVICE_ERROR_TEXT_BYTES];
			if ( NvrmOpAddressable(&node->buffers[0]) == 0u || (op == SPARK_DEVICE_PROGRAM_OP_COPY && NvrmOpAddressable(&node->buffers[1]) == 0u) )
				return(NvrmOpRefuse(program,index,"a program on nvrm copies and fills only memory the GPU addresses, not pageable host memory"));
			if ( image->ops[op] == 0 && (image->ops[op] = SparkDeviceProgramOpHold(op,&failure)) == 0 ) {
				snprintf(problem,sizeof(problem),"a program on nvrm runs its copies and fills with the program copy kernels: %.120s",failure);
				return(NvrmOpRefuse(program,index,problem));
			}
			image->kernels[index] = image->ops[op];
			step->kind = SPARK_NVRM_STEP_LAUNCH; step->dependent = 1u; step->slot = slots;
			step->slot_bytes = SparkNvrmLaunchSlotBytes(((const NvrmKernel *)image->ops[op]->backend)->kernel);
			step->name = image->ops[op]->name; slots += step->slot_bytes;
			continue;
		}
		if ( node->kind == SPARK_DEVICE_NODE_LAUNCH ) {
			const NvrmKernel *compiled = (const NvrmKernel *)node->kernel->backend;
			if ( node->launch.binding_count != 0u ) return(NvrmBindingsRefused(node->kernel,"program_finish"));
			image->kernels[index] = node->kernel;
			if ( SparkNvrmOverlayStatsEnabled() != 0u && compiled->overlay_index >= 0 ) NvrmImageOverlayAdd(image,(uint32_t)compiled->overlay_index);
			step->kind = SPARK_NVRM_STEP_LAUNCH; step->dependent = node->launch.dependent != 0u ? 1u : 0u;
			step->slot = slots; step->slot_bytes = SparkNvrmLaunchSlotBytes(compiled->kernel);
			step->name = node->kernel->name; slots += step->slot_bytes;
		} else if ( node->kind == SPARK_DEVICE_NODE_RECORD || node->kind == SPARK_DEVICE_NODE_AWAIT ) {
			const NvrmEvent *event = (const NvrmEvent *)node->event->backend;
			step->kind = node->kind == SPARK_DEVICE_NODE_RECORD ? SPARK_NVRM_STEP_RECORD : SPARK_NVRM_STEP_AWAIT;
			step->address = node->kind == SPARK_DEVICE_NODE_RECORD ? event->address + SPARK_NVRM_MARK_TIME_OFFSET : event->address;
			step->second_address = event->address;
			step->name = node->kind == SPARK_DEVICE_NODE_RECORD ? "an event record" : "an event wait";
			image->per_run = 1u;
			image->has_events = 1u;
		} else {
			step->kind = SPARK_NVRM_STEP_HOST;
			step->name = "a host callback";
			image->per_run = 1u;
			image->has_hosts = 1u;
		}
	}
	SparkNvrmImageChain(image->steps,program->node_count,SparkNvrmLatchSegment());
	for ( place = 0u; place < program->place_count; place++ ) {
		const SparkDevicePlace *item = &program->places[place];
		const uint32_t is_grid = item->target >= SPARK_DEVICE_PROGRAM_TARGET_GRID_X && item->target <= SPARK_DEVICE_PROGRAM_TARGET_GRID_Z ? 1u : 0u;
		if ( image->patched_count == 0u || image->patched[image->patched_count - 1u].node != item->node ) {
			NvrmPatchedNode *pn = &image->patched[image->patched_count++];
			pn->node = item->node;
			pn->place_begin = place;
			pn->place_count = 1u;
			pn->has_grid = is_grid;
		} else {
			NvrmPatchedNode *pn = &image->patched[image->patched_count - 1u];
			pn->place_count++;
			pn->has_grid |= is_grid;
		}
		image->place_order[place] = place;
	}
	if ( image->patched_count != 0u )
		image->per_run = 1u;
	image->slots = SPARK_NVRM_IMAGE_SEMAPHORE_BYTES;
	image->segment = (image->slots + slots + SPARK_NVRM_QMD_ALIGN - 1u) / SPARK_NVRM_QMD_ALIGN * SPARK_NVRM_QMD_ALIGN;
	image->words = SparkNvrmImageWords(image->steps,image->step_count);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendProgramCompile(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	NvrmImage *image = (NvrmImage *)calloc(1u,sizeof(*image));
	SparkStatus status = SPARK_STATUS_OK;
	uint64_t single_bytes = 0u;
	uint32_t index,ring;
	(void)queue;
	if ( image == 0 || (program->node_count != 0u && (image->steps = (SparkNvrmStep *)calloc(program->node_count,sizeof(*image->steps))) == 0) ||
		(program->node_count != 0u && (image->kernels = (const SparkDeviceKernel **)calloc(program->node_count,sizeof(*image->kernels))) == 0) ||
		(program->place_count != 0u && (image->patched = (NvrmPatchedNode *)calloc(program->place_count,sizeof(*image->patched))) == 0) ||
		(program->place_count != 0u && (image->place_order = (uint32_t *)calloc(program->place_count,sizeof(*image->place_order))) == 0) ||
		(program->scratch_bytes != 0u && (image->scratch = (uint8_t *)malloc(program->scratch_bytes)) == 0) ) {
		if ( image != 0 )
			NvrmImageFree(image);
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"program_finish",program->name,0,"out of host memory for the program's image"));
	}
	image->step_count = program->node_count;
	image->name = program->name;
	status = NvrmImageLayout(image,program);
	single_bytes = image->segment + (uint64_t)image->words * sizeof(uint32_t);
	image->ring_stride = (single_bytes + SPARK_NVRM_QMD_ALIGN - 1u) / SPARK_NVRM_QMD_ALIGN * SPARK_NVRM_QMD_ALIGN;
	image->ring_count = image->per_run != 0u && image->ring_stride <= NVRM_IMAGE_DOUBLE_LIMIT ? NVRM_IMAGE_RINGS_MAX : 1u;
	if ( status == SPARK_STATUS_OK && image->words > SPARK_NVRM_SEGMENT_WORDS_MAX )
		status = NvrmImageRefuse(program,"the program's segment is over the 2^21 - 1 words one submission holds");
	if ( status == SPARK_STATUS_OK ) {
		status = SparkNvrmMemoryAllocate(&nvrm_gpu,(uint64_t)image->ring_count * image->ring_stride,SparkNvrmLaunchControlKind(&nvrm_gpu),&image->memory,
			program->name);
		if ( status != SPARK_STATUS_OK && image->ring_count > 1u ) {
			image->ring_count = 1u;
			status = SparkNvrmMemoryAllocate(&nvrm_gpu,image->ring_stride,SparkNvrmLaunchControlKind(&nvrm_gpu),&image->memory,program->name);
		}
	}
	if ( status == SPARK_STATUS_OK && (status = SparkNvrmLatchRangeTake(image->ring_count * image->step_count,&image->latch,program->name)) == SPARK_STATUS_OK )
		image->latch_count = image->ring_count * image->step_count;
	for ( ring = 0u; status == SPARK_STATUS_OK && ring < image->ring_count; ring++ ) {
		const uint64_t base = (uint64_t)ring * image->ring_stride;
		for ( index = 0u; status == SPARK_STATUS_OK && index < image->step_count; index++ ) {
			uint8_t block[NVRM_OP_PARAMETER_BYTES];
			SparkDeviceLaunch launch;
			if ( image->steps[index].kind != SPARK_NVRM_STEP_LAUNCH ) continue;
			if ( program->nodes[index].kind == SPARK_DEVICE_NODE_LAUNCH )
				status = NvrmImageDescribe(image,ring,program,index,&program->nodes[index].launch);
			else if ( (status = NvrmOpLaunch(&program->nodes[index],image->kernels[index],&launch,block,sizeof(block))) == SPARK_STATUS_OK )
				status = NvrmImageDescribe(image,ring,program,index,&launch);
		}
		if ( status == SPARK_STATUS_OK ) {
			__atomic_store_n((volatile uint64_t *)(void *)(image->memory.cpu + base),0u,__ATOMIC_RELEASE);
			SparkNvrmImageWrite((uint32_t *)(void *)(image->memory.cpu + base + image->segment),image->memory.address + base,
				image->memory.address + base + image->slots,image->steps,image->step_count);
		}
	}
	if ( status != SPARK_STATUS_OK ) {
		NvrmImageFree(image);
		SPARK_FAIL(status);
	}
	program->backend = image;
	program->compiled = 1u;
	return(SPARK_STATUS_OK);
}

static SparkStatus NvrmImageSettle(const NvrmImage *image, uint32_t ring, SparkDeviceQueue *current)
{
	NvrmQueue *last;
	if ( image->last_queue[ring] == 0u ) return(SPARK_STATUS_OK);
	if ( current != 0 && image->last_queue[ring] == current->id ) {
		last = (NvrmQueue *)current->backend;
		if ( NvrmCompletedSequence(last) >= image->last_sequence[ring] ) return(SPARK_STATUS_OK);
		return(SparkDeviceBackendQueueWait(current,image->last_sequence[ring],SPARK_DEVICE_WAIT_FOREVER));
	}
	pthread_mutex_lock(&nvrm_queues_lock);
	last = NvrmListedLocked(image->last_queue[ring]);
	pthread_mutex_unlock(&nvrm_queues_lock);
	if ( last == 0 || NvrmCompletedSequence(last) >= image->last_sequence[ring] ) return(SPARK_STATUS_OK);
	return(SparkDeviceBackendQueueWait(last->queue,image->last_sequence[ring],SPARK_DEVICE_WAIT_FOREVER));
}

static void NvrmImagePatchConstants(NvrmImage *image, uint32_t ring, const SparkDeviceProgram *program, const NvrmPatchedNode *patched, const uint64_t *values)
{
	const SparkNvrmStep *step = &image->steps[patched->node];
	const NvrmKernel *compiled = (const NvrmKernel *)image->kernels[patched->node]->backend;
	uint8_t *params = image->memory.cpu + (uint64_t)ring * image->ring_stride + image->slots + step->slot + SPARK_NVRM_LAUNCH_QMD_BYTES +
		compiled->kernel->parameter_offset;
	uint32_t index;
	for ( index = 0u; index < patched->place_count; index++ ) {
		const uint32_t place_index = image->place_order[patched->place_begin + index];
		const SparkDevicePlace *place = &program->places[place_index];
		memcpy(params + place->offset,&values[place_index],place->bytes);
	}
}

static void NvrmImageEvents(const SparkDeviceProgram *program, NvrmImage *image, uint32_t ring)
{
	uint32_t *words = (uint32_t *)(void *)(image->memory.cpu + (uint64_t)ring * image->ring_stride + image->segment);
	uint32_t index;
	for ( index = 0u; index < image->step_count; index++ )
		if ( image->steps[index].kind == SPARK_NVRM_STEP_RECORD ) {
			NvrmEvent *event = (NvrmEvent *)program->nodes[index].event->backend;
			pthread_mutex_lock(&event->lock);
			event->generation++;
			SparkNvrmImagePatch(words,image->steps[index].payload,event->generation);
			SparkNvrmImagePatch(words,image->steps[index].second,event->generation);
			pthread_mutex_unlock(&event->lock);
		} else if ( image->steps[index].kind == SPARK_NVRM_STEP_AWAIT )
			SparkNvrmImagePatch(words,image->steps[index].payload,((const NvrmEvent *)program->nodes[index].event->backend)->generation);
}

static void NvrmImageEventsUndo(const SparkDeviceProgram *program, const NvrmImage *image)
{
	uint32_t index;
	for ( index = 0u; index < image->step_count; index++ )
		if ( image->steps[index].kind == SPARK_NVRM_STEP_RECORD ) {
			NvrmEvent *event = (NvrmEvent *)program->nodes[index].event->backend;
			pthread_mutex_lock(&event->lock);
			event->generation--;
			pthread_mutex_unlock(&event->lock);
		}
}

static void NvrmImageHosts(NvrmImage *image, uint32_t ring, const SparkNvrmHostWorker *worker)
{
	uint32_t *words = (uint32_t *)(void *)(image->memory.cpu + (uint64_t)ring * image->ring_stride + image->segment);
	uint64_t ticket = worker->ticket;
	uint32_t index;
	for ( index = 0u; index < image->step_count; index++ )
		if ( image->steps[index].kind == SPARK_NVRM_STEP_HOST ) {
			ticket++;
			SparkNvrmImagePatchAddress(words,image->steps[index].payload,SparkNvrmHostGate(worker,0u));
			SparkNvrmImagePatch(words,image->steps[index].payload,ticket);
			SparkNvrmImagePatchAddress(words,image->steps[index].second,SparkNvrmHostGate(worker,1u));
			SparkNvrmImagePatch(words,image->steps[index].second,ticket);
		}
}

SparkStatus SparkDeviceBackendProgramRun(SparkDeviceProgram *program, SparkDeviceQueue *queue, const uint64_t *values)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	NvrmImage *image = (NvrmImage *)program->backend;
	const uint32_t ring = image->ring_next;
	const uint64_t base = (uint64_t)ring * image->ring_stride;
	SparkNvrmChannel *channel;
	SparkStatus status = SPARK_STATUS_OK;
	uint64_t bound;
	uint32_t index;
	NVRM_TRY(NvrmRoom(queue,"program_run"));
	if ( image->per_run != 0u || image->last_queue[ring] != queue->id )
		NVRM_TRY(NvrmImageSettle(image,ring,queue));
	for ( index = 0u; status == SPARK_STATUS_OK && index < image->patched_count; index++ ) {
		const NvrmPatchedNode *patched = &image->patched[index];
		if ( patched->has_grid == 0u )
			NvrmImagePatchConstants(image,ring,program,patched,values);
		else {
			SparkDeviceLaunch launch = program->nodes[patched->node].launch;
			SparkDeviceProgramPatchLaunch(program,patched->node,values,&launch,image->scratch);
			status = NvrmImageDescribe(image,ring,program,patched->node,&launch);
		}
	}
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	if ( image->has_events != 0u )
		NvrmImageEvents(program,image,ring);
	if ( image->has_hosts != 0u )
		NvrmImageHosts(image,ring,&nvrm->worker);
	channel = NvrmOn(nvrm,&nvrm->channel);
	bound = channel->local_address;
	status = SparkNvrmOpBegin(channel,SPARK_NVRM_ENGINE_COMPUTE,queue->owner);
	if ( status == SPARK_STATUS_OK )
		status = SparkNvrmBindLocalMemory(&nvrm_gpu,channel,queue->owner);
	if ( status == SPARK_STATUS_OK )
		status = SparkNvrmSubmitSegment(&nvrm_gpu,channel,image->memory.address + base + image->segment,image->words,image->memory.address + base,
			image->step_count,queue->owner);
	if ( status != SPARK_STATUS_OK ) {
		SparkNvrmOpAbandon(channel);
		channel->local_address = bound;
		if ( image->has_events != 0u )
			NvrmImageEventsUndo(program,image);
		SPARK_FAIL(status);
	}
	if ( image->has_hosts != 0u || image->has_events != 0u ) {
		for ( index = 0u; index < image->step_count; index++ )
			if ( image->steps[index].kind == SPARK_NVRM_STEP_HOST ) {
				SparkNvrmHostItem item;
				memset(&item,0,sizeof(item));
				item.kind = SPARK_NVRM_HOST_CALL;
				item.function = program->nodes[index].function;
				item.context = program->nodes[index].context;
				SparkNvrmHostQueue(&nvrm->worker,&item);
			} else if ( image->steps[index].kind == SPARK_NVRM_STEP_RECORD ) {
				NvrmEvent *event = (NvrmEvent *)program->nodes[index].event->backend;
				pthread_mutex_lock(&event->lock);
				event->queue_id = queue->id;
				pthread_mutex_unlock(&event->lock);
			}
	}
	if ( image->overlay_count != 0u )
		for ( index = 0u; index < image->overlay_count; index++ )
			SparkNvrmOverlayRecord(image->overlay_counts[index].index,image->overlay_counts[index].count,1u);
	image->last_queue[ring] = queue->id;
	image->last_sequence[ring] = queue->submitted;
	image->ring_next = (ring + 1u) % image->ring_count;
	nvrm->images[queue->submitted % NVRM_SEQUENCES] = image;
	nvrm->image_rings[queue->submitted % NVRM_SEQUENCES] = (uint8_t)ring;
	NvrmEnd(queue,NVRM_OPERATION_PROGRAM,0);
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendProgramRelease(SparkDeviceProgram *program)
{
	if ( program->backend != 0 )
		NvrmImageFree((NvrmImage *)program->backend);
	program->backend = 0;
	program->compiled = 0u;
}

uint32_t SparkDeviceBackendTensorMapOnDevice(void)
{
	return(1u);
}

SparkStatus SparkDeviceBackendTensorMapEncode(const SparkDeviceTensorMapRequest *requests, uint32_t count, SparkDeviceTensorMap *maps, const char *owner)
{
	(void)requests;
	(void)count;
	(void)maps;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"tensor_map",owner,0,"the nvrm backend builds tensor maps on the device"));
}
