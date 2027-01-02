#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "runtime/device/device_backend.h"
#include "sparkpipe/spark_skl2_bundle.h"

typedef enum MetalMemoryKind
{
	METAL_MEMORY_PRIVATE = 1,
	METAL_MEMORY_SHARED = 2,
	METAL_MEMORY_HEAP = 3,
	METAL_MEMORY_BORROWED = 4,
	METAL_MEMORY_FILE = 5
} MetalMemoryKind;

typedef struct MetalSpanEntry
{
	uint64_t first;
	uint64_t last;
	void *buffer;
} MetalSpanEntry;

typedef struct MetalAllocation
{
	MetalMemoryKind kind;
	void *buffer;
	uint64_t offset;
	void *memory;
	uint64_t memory_bytes;
	uint64_t segment_stride;
	void **chunks;
	uint32_t chunk_count;
	uint64_t chunk_bytes;
	MetalSpanEntry straddlers[16];
	uint32_t straddler_count;
	uint32_t read_only;
	struct MetalAllocation *prev_live;
	struct MetalAllocation *next_live;
} MetalAllocation;

typedef struct MetalManifestKernel
{
	char *full_name;
	char short_name[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u];
	SparkDeviceParameter *params;
	uint32_t param_count;
	uint32_t param_cap;
	uint32_t param_bytes;
	uint32_t smem_bytes;
} MetalManifestKernel;

typedef struct MetalLibraryRecord
{
	void *library;
	MetalManifestKernel *kernels;
	uint32_t kernel_count;
	uint32_t kernel_cap;
} MetalLibraryRecord;

typedef struct MetalKernelRecord
{
	void *pipeline;
	SparkDeviceParameter *params;
	uint32_t is_skl2;
	uint32_t spill_bytes;
} MetalKernelRecord;

#define METAL_SEGMENTED_ADDRESS_BASE 0x6000000000000000ull

#define METAL_COMMIT_OPERATIONS 64u
#define METAL_ERROR_BYTES 128u
#define METAL_CONSTANT_BYTES 4096u

typedef struct MetalEvent
{
	pthread_mutex_t mutex;
	pthread_cond_t done;
	uint64_t recorded;
	uint64_t completed;
	uint64_t timestamp_ns;
} MetalEvent;

typedef enum MetalMarkKind
{
	METAL_MARK_NONE = 0,
	METAL_MARK_EVENT = 1,
	METAL_MARK_CALLBACK = 2
} MetalMarkKind;

typedef struct MetalMark
{
	MetalMarkKind kind;
	MetalEvent *event;
	uint64_t generation;
	SparkDeviceHostFunction function;
	void *context;
} MetalMark;

typedef struct MetalBatch
{
	uint64_t sequence;
	MetalMark mark;
	uint32_t done;
	int32_t code;
	uint64_t end_ns;
	char error[METAL_ERROR_BYTES];
	void *spans;
	void *buffer;
	MetalEvent *wait_event;
	uint64_t wait_generation;
	uint64_t wait_callback;
	struct MetalBatch *next;
} MetalBatch;

typedef struct MetalQueue
{
	pthread_t thread;
	pthread_mutex_t mutex;
	pthread_cond_t wake;
	pthread_cond_t progress;
	pthread_mutex_t encode;
	pthread_mutex_t drain;
	MetalBatch *head;
	MetalBatch *tail;
	MetalBatch *held;
	uint64_t completed;
	uint32_t stop;
	int32_t error_code;
	char error[METAL_ERROR_BYTES];
	void *commands;
	void *open;
	void *compute;
	void *last_pipeline;
	void *spans;
	void *spill_buffer;
	uint64_t spill_capacity;
	uint32_t used_live;
	uint32_t open_operations;
	uint64_t open_sequence;
	uint64_t callbacks_queued;
	uint64_t callbacks_run;
	struct MetalQueue *next_queue;
	char owner[SPARK_DEVICE_OWNER_BYTES];
} MetalQueue;

static id<MTLDevice> metal_device;
static id<MTLCommandQueue> metal_setup_queue;
static uint64_t metal_page_bytes;
static uint64_t metal_segmented_next = METAL_SEGMENTED_ADDRESS_BASE;
static pthread_mutex_t metal_queues_mutex = PTHREAD_MUTEX_INITIALIZER;
static MetalQueue *metal_queues;
static pthread_mutex_t metal_allocs_mutex = PTHREAD_MUTEX_INITIALIZER;
static MetalAllocation *metal_allocs_head;

static void MetalTrackAllocation(MetalAllocation *metal, uint32_t read_only)
{
	if ( metal->buffer == 0 )
		return;
	metal->read_only = read_only;
	pthread_mutex_lock(&metal_allocs_mutex);
	metal->prev_live = 0;
	metal->next_live = metal_allocs_head;
	if ( metal_allocs_head != 0 )
		metal_allocs_head->prev_live = metal;
	metal_allocs_head = metal;
	pthread_mutex_unlock(&metal_allocs_mutex);
}

static void MetalUntrackAllocation(MetalAllocation *metal)
{
	pthread_mutex_lock(&metal_allocs_mutex);
	if ( metal->prev_live != 0 )
		metal->prev_live->next_live = metal->next_live;
	else if ( metal_allocs_head == metal )
		metal_allocs_head = metal->next_live;
	if ( metal->next_live != 0 )
		metal->next_live->prev_live = metal->prev_live;
	metal->prev_live = metal->next_live = 0;
	pthread_mutex_unlock(&metal_allocs_mutex);
}

static void MetalUseLiveAllocations(id<MTLComputeCommandEncoder> encoder)
{
	MetalAllocation *cur;
	pthread_mutex_lock(&metal_allocs_mutex);
	for ( cur = metal_allocs_head; cur != 0; cur = cur->next_live )
		if ( cur->buffer != 0 )
			[encoder useResource:(__bridge id<MTLBuffer>)cur->buffer
				usage:cur->read_only != 0u ? MTLResourceUsageRead : (MTLResourceUsageRead | MTLResourceUsageWrite)];
	pthread_mutex_unlock(&metal_allocs_mutex);
}

static uint64_t MetalNowNs(void)
{
	return(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
}

static void MetalDeadline(uint64_t timeout_ns, struct timespec *deadline)
{
	uint64_t nanoseconds;
	clock_gettime(CLOCK_REALTIME,deadline);
	if ( timeout_ns > 3153600000000000000ull )
		timeout_ns = 3153600000000000000ull;
	nanoseconds = (uint64_t)deadline->tv_nsec + timeout_ns % 1000000000ull;
	deadline->tv_sec += (time_t)(timeout_ns / 1000000000ull + nanoseconds / 1000000000ull);
	deadline->tv_nsec = (long)(nanoseconds % 1000000000ull);
}

static int MetalRoundChecked(uint64_t bytes, uint64_t *out)
{
	if ( metal_page_bytes == 0u || bytes > UINT64_MAX - (metal_page_bytes - 1u) )
		return(0);
	*out = (bytes + metal_page_bytes - 1u) / metal_page_bytes * metal_page_bytes;
	return(1);
}

static uint32_t MetalGpuCores(void)
{
	io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault,IOServiceMatching("AGXAccelerator"));
	CFTypeRef property;
	uint32_t cores = 0u;
	if ( service == IO_OBJECT_NULL )
		return(0u);
	property = IORegistryEntrySearchCFProperty(service,kIOServicePlane,CFSTR("gpu-core-count"),kCFAllocatorDefault,kIORegistryIterateRecursively);
	if ( property != 0 && CFGetTypeID(property) == CFNumberGetTypeID() )
		CFNumberGetValue((CFNumberRef)property,kCFNumberSInt32Type,&cores);
	if ( property != 0 )
		CFRelease(property);
	IOObjectRelease(service);
	return(cores);
}

SparkStatus SparkDeviceBackendInitialize(const SparkDeviceConfiguration *configuration, SparkDeviceProperties *properties)
{
	long page = sysconf(_SC_PAGESIZE);
	@autoreleasepool
	{
		if ( configuration->ordinal != 0u )
			return(SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND,"initialize","",0,"the Metal backend drives the system default GPU, ordinal 0"));
		metal_device = MTLCreateSystemDefaultDevice();
		if ( metal_device == nil )
			return(SparkDeviceRecordError(SPARK_STATUS_TARGET_MISMATCH,"initialize","",0,"no Metal device"));
		metal_setup_queue = [metal_device newCommandQueue];
		if ( metal_setup_queue == nil )
		{
			metal_device = nil;
			return(SparkDeviceRecordError(SPARK_STATUS_IO_ERROR,"initialize","",0,"cannot create a Metal command queue"));
		}
		metal_page_bytes = page > 0 ? (uint64_t)page : 16384u;
		snprintf(properties->backend,sizeof(properties->backend),"%s","metal");
		snprintf(properties->target,sizeof(properties->target),"metal.%s",[metal_device supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple9 + 1)] ? "apple10" :
			[metal_device supportsFamily:MTLGPUFamilyApple9] ? "apple9" : "apple");
		snprintf(properties->name,sizeof(properties->name),"%s",metal_device.name.UTF8String);
		properties->page_bytes = (uint32_t)metal_page_bytes;
		properties->compute_units = MetalGpuCores();
		properties->simd_width = 32u;
		properties->memory_budget_bytes = configuration->memory_budget_bytes != 0u ? configuration->memory_budget_bytes :
			(uint64_t)metal_device.recommendedMaxWorkingSetSize;
		properties->max_buffer_bytes = (uint64_t)metal_device.maxBufferLength;
		properties->properties = SPARK_DEVICE_PROPERTY_KERNEL_LIBRARIES | (metal_device.hasUnifiedMemory ? SPARK_DEVICE_PROPERTY_UNIFIED_MEMORY : 0u);
		properties->max_group_threads = (uint32_t)metal_device.maxThreadsPerThreadgroup.width;
		properties->max_shared_bytes = (uint32_t)metal_device.maxThreadgroupMemoryLength;
		properties->max_constant_bytes = METAL_CONSTANT_BYTES;
	}
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendShutdown(void)
{
	metal_setup_queue = nil;
	metal_device = nil;
	return(SPARK_STATUS_OK);
}

static id<MTLBuffer> MetalBuffer(const MetalAllocation *metal)
{
	return((__bridge id<MTLBuffer>)metal->buffer);
}

static void MetalReleaseSegments(MetalAllocation *metal)
{
	for ( uint32_t i = 0u; i < metal->chunk_count; i++ )
		if ( metal->chunks[i] != 0 )
			CFRelease(metal->chunks[i]);
	free(metal->chunks);
	metal->chunks = 0;
	metal->chunk_count = 0u;
	metal->chunk_bytes = 0u;
	for ( uint32_t i = 0u; i < metal->straddler_count; i++ )
		if ( metal->straddlers[i].buffer != 0 )
			CFRelease(metal->straddlers[i].buffer);
	metal->straddler_count = 0u;
}

static void MetalReleaseRecord(MetalAllocation *metal)
{
	MetalUntrackAllocation(metal);
	MetalReleaseSegments(metal);
	if ( metal->buffer != 0 )
		CFRelease(metal->buffer);
	if ( metal->kind == METAL_MEMORY_HEAP )
		free(metal->memory);
	else if ( metal->kind == METAL_MEMORY_FILE && metal->memory != 0 )
		munmap(metal->memory,(size_t)metal->memory_bytes);
	free(metal);
}

static SparkStatus MetalWrap(SparkDeviceAllocation *allocation, MetalAllocation *metal, void *base, uint64_t bytes, const char *operation)
{
	id<MTLBuffer> buffer = [metal_device newBufferWithBytesNoCopy:base length:(NSUInteger)bytes options:MTLResourceStorageModeShared deallocator:nil];
	if ( buffer == nil )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,operation,allocation->owner,0,"Metal cannot wrap the host pages"));
	metal->buffer = (__bridge_retained void *)buffer;
	return(SPARK_STATUS_OK);
}

static SparkStatus MetalWrapSegments(SparkDeviceAllocation *allocation, MetalAllocation *metal, uint64_t stride)
{
	if ( stride % metal_page_bytes != 0u )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"map_file",allocation->owner,0,"a segment stride is a whole number of pages"));
	metal->segment_stride = stride;
	const uint64_t rec = (uint64_t)metal_device.recommendedMaxWorkingSetSize;
	const uint64_t max_buf = (uint64_t)metal_device.maxBufferLength;
	if ( metal->memory_bytes == 0u || metal->memory_bytes > rec || max_buf < metal_page_bytes )
		return(SPARK_STATUS_OK);
	uint64_t cbytes = 64ull << 30;
	if ( cbytes > max_buf )
		cbytes = max_buf / metal_page_bytes * metal_page_bytes;
	const uint32_t count = (uint32_t)((metal->memory_bytes + cbytes - 1u) / cbytes);
	metal->chunks = (void **)calloc(count,sizeof(void *));
	if ( metal->chunks == 0 )
		return(SPARK_STATUS_OK);
	metal->chunk_count = count;
	metal->chunk_bytes = cbytes;
	for ( uint32_t i = 0u; i < count; i++ )
	{
		const uint64_t off = (uint64_t)i * cbytes;
		const uint64_t len = metal->memory_bytes - off < cbytes ? metal->memory_bytes - off : cbytes;
		id<MTLBuffer> buf = [metal_device newBufferWithBytesNoCopy:(uint8_t *)metal->memory + off length:(NSUInteger)len
			options:MTLResourceStorageModeShared deallocator:nil];
		if ( buf == nil )
		{
			MetalReleaseSegments(metal);
			return(SPARK_STATUS_OK);
		}
		metal->chunks[i] = (__bridge_retained void *)buf;
	}
	return(SPARK_STATUS_OK);
}

static id<MTLBuffer> MetalStraddlerSpan(MetalAllocation *metal, uint64_t first, uint64_t last)
{
	id<MTLBuffer> hit = nil;
	pthread_mutex_lock(&metal_allocs_mutex);
	for ( uint32_t i = 0u; i < metal->straddler_count; i++ )
		if ( metal->straddlers[i].first == first && metal->straddlers[i].last == last )
		{
			hit = (__bridge id<MTLBuffer>)metal->straddlers[i].buffer;
			break;
		}
	pthread_mutex_unlock(&metal_allocs_mutex);
	if ( hit != nil )
		return(hit);
	id<MTLBuffer> span = [metal_device newBufferWithBytesNoCopy:(uint8_t *)metal->memory + first length:(NSUInteger)(last - first)
		options:MTLResourceStorageModeShared deallocator:nil];
	if ( span == nil )
		return(nil);
	pthread_mutex_lock(&metal_allocs_mutex);
	if ( metal->straddler_count < 16u )
	{
		metal->straddlers[metal->straddler_count].first = first;
		metal->straddlers[metal->straddler_count].last = last;
		metal->straddlers[metal->straddler_count].buffer = (__bridge_retained void *)span;
		metal->straddler_count++;
	}
	pthread_mutex_unlock(&metal_allocs_mutex);
	return(span);
}

static id<MTLBuffer> MetalRange(MetalQueue *queue, MetalAllocation *metal, uint64_t offset, uint64_t bytes, NSUInteger *at)
{
	const uint64_t span_bytes = bytes != 0u ? bytes : 1u;
	uint64_t position, first, last = 0u;
	id<MTLBuffer> span;
	if ( offset > UINT64_MAX - metal->offset )
		return(nil);
	position = metal->offset + offset;
	if ( metal->segment_stride == 0u )
	{
		*at = (NSUInteger)position;
		return((__bridge id<MTLBuffer>)metal->buffer);
	}
	if ( span_bytes > UINT64_MAX - position || !MetalRoundChecked(position + span_bytes,&last) || last > metal->memory_bytes )
		return(nil);
	if ( metal->chunk_count != 0u )
	{
		const uint64_t c0 = position / metal->chunk_bytes;
		const uint64_t c1 = (position + span_bytes - 1u) / metal->chunk_bytes;
		if ( c0 == c1 && c0 < metal->chunk_count )
		{
			*at = (NSUInteger)(position - c0 * metal->chunk_bytes);
			return((__bridge id<MTLBuffer>)metal->chunks[c0]);
		}
		first = position / metal_page_bytes * metal_page_bytes;
		span = MetalStraddlerSpan(metal,first,last);
		if ( span != nil )
		{
			*at = (NSUInteger)(position - first);
			return(span);
		}
	}
	first = position / metal_page_bytes * metal_page_bytes;
	span = [metal_device newBufferWithBytesNoCopy:(uint8_t *)metal->memory + first length:(NSUInteger)(last - first) options:MTLResourceStorageModeShared
		deallocator:nil];
	if ( span == nil )
		return(nil);
	if ( queue->spans == 0 )
		queue->spans = (__bridge_retained void *)[NSMutableArray array];
	[(__bridge NSMutableArray *)queue->spans addObject:span];
	*at = (NSUInteger)(position - first);
	return(span);
}

static SparkStatus MetalZero(SparkDeviceAllocation *allocation, id<MTLBuffer> buffer)
{
	@autoreleasepool
	{
		id<MTLCommandBuffer> commands = [metal_setup_queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
		[blit fillBuffer:buffer range:NSMakeRange(0u,(NSUInteger)buffer.length) value:0u];
		[blit endEncoding];
		[commands commit];
		[commands waitUntilCompleted];
		if ( commands.status != MTLCommandBufferStatusCompleted )
			return(SparkDeviceRecordError(SPARK_STATUS_IO_ERROR,"allocate",allocation->owner,(int32_t)commands.status,"the Metal zero fill failed"));
	}
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendAllocate(SparkDeviceAllocation *allocation)
{
	MetalAllocation *metal = (MetalAllocation *)calloc(1u,sizeof(*metal));
	SparkStatus status = SPARK_STATUS_OK;
	if ( metal == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",allocation->owner,ENOMEM,"out of host memory"));
	@autoreleasepool
	{
		if ( allocation->space == SPARK_DEVICE_SPACE_HOST_PAGEABLE )
		{
			metal->kind = METAL_MEMORY_HEAP;
			if ( !MetalRoundChecked(allocation->bytes,&metal->memory_bytes) ||
				posix_memalign(&metal->memory,(size_t)metal_page_bytes,(size_t)metal->memory_bytes) != 0 )
			{
				metal->memory = 0;
				MetalReleaseRecord(metal);
				return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",allocation->owner,ENOMEM,"out of host memory"));
			}
			memset(metal->memory,0,(size_t)metal->memory_bytes);
			status = MetalWrap(allocation,metal,metal->memory,metal->memory_bytes,"allocate");
			if ( status != SPARK_STATUS_OK )
			{
				MetalReleaseRecord(metal);
				return(status);
			}
			allocation->host = metal->memory;
			allocation->device = 0u;
			allocation->backend = metal;
			return(SPARK_STATUS_OK);
		}
		{
			const uint32_t private_space = allocation->space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE ? 1u : 0u;
			id<MTLBuffer> buffer = [metal_device newBufferWithLength:(NSUInteger)allocation->bytes
				options:private_space != 0u ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared];
			if ( buffer == nil )
			{
				MetalReleaseRecord(metal);
				return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",allocation->owner,0,"Metal cannot allocate the buffer"));
			}
			metal->kind = private_space != 0u ? METAL_MEMORY_PRIVATE : METAL_MEMORY_SHARED;
			metal->buffer = (__bridge_retained void *)buffer;
			if ( private_space != 0u )
				status = MetalZero(allocation,buffer);
			else
				memset(buffer.contents,0,(size_t)allocation->bytes);
			if ( status != SPARK_STATUS_OK )
			{
				MetalReleaseRecord(metal);
				return(status);
			}
			MetalTrackAllocation(metal,0u);
			allocation->host = private_space != 0u ? 0 : buffer.contents;
			allocation->device = (SparkDeviceAddress)buffer.gpuAddress;
			allocation->backend = metal;
		}
	}
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendAdopt(SparkDeviceAllocation *allocation)
{
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"adopt",allocation->owner,0,"a Metal address belongs to a buffer; allocate, register or map it"));
}

SparkStatus SparkDeviceBackendRegister(SparkDeviceAllocation *allocation, void *host)
{
	MetalAllocation *metal = (MetalAllocation *)calloc(1u,sizeof(*metal));
	uintptr_t base = (uintptr_t)host / metal_page_bytes * metal_page_bytes;
	SparkStatus status;
	if ( metal == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"register",allocation->owner,ENOMEM,"out of host memory"));
	metal->kind = METAL_MEMORY_BORROWED;
	metal->offset = (uint64_t)((uintptr_t)host - base);
	{
		uint64_t wrapped = 0u;
		if ( allocation->bytes > UINT64_MAX - metal->offset || !MetalRoundChecked(metal->offset + allocation->bytes,&wrapped) )
		{
			MetalReleaseRecord(metal);
			return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"register",allocation->owner,0,"the registered range overflows"));
		}
		@autoreleasepool
		{
			status = MetalWrap(allocation,metal,(void *)base,wrapped,"register");
		}
	}
	if ( status != SPARK_STATUS_OK )
	{
		MetalReleaseRecord(metal);
		return(status);
	}
	MetalTrackAllocation(metal,(allocation->access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) == 0u ? 1u : 0u);
	allocation->host = host;
	allocation->device = (SparkDeviceAddress)MetalBuffer(metal).gpuAddress + metal->offset;
	allocation->backend = metal;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMapFile(SparkDeviceAllocation *allocation, int fd, uint64_t offset)
{
	MetalAllocation *metal = (MetalAllocation *)calloc(1u,sizeof(*metal));
	uint64_t aligned = offset / metal_page_bytes * metal_page_bytes;
	SparkStatus status;
	if ( metal == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"map_file",allocation->owner,ENOMEM,"out of host memory"));
	metal->kind = METAL_MEMORY_FILE;
	metal->offset = offset - aligned;
	if ( allocation->bytes > UINT64_MAX - metal->offset || !MetalRoundChecked(metal->offset + allocation->bytes,&metal->memory_bytes) )
	{
		MetalReleaseRecord(metal);
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"map_file",allocation->owner,0,"the mapped file range overflows"));
	}
	metal->memory = mmap(0,(size_t)metal->memory_bytes,PROT_READ,MAP_SHARED,fd,(off_t)aligned);
	if ( metal->memory == MAP_FAILED )
	{
		int error = errno;
		metal->memory = 0;
		MetalReleaseRecord(metal);
		return(SparkDeviceRecordError(error == ENOMEM ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_INVALID_ARGUMENT,
			"map_file",allocation->owner,error,"cannot map the file range"));
	}
	@autoreleasepool
	{
		const uint64_t auto_stride = allocation->segment_stride != 0u ? allocation->segment_stride :
			(metal->memory_bytes > (uint64_t)[metal_device maxBufferLength] ? (1ull << 30) : 0u);
		status = auto_stride != 0u ? MetalWrapSegments(allocation,metal,auto_stride) :
			MetalWrap(allocation,metal,metal->memory,metal->memory_bytes,"map_file");
	}
	if ( status != SPARK_STATUS_OK )
	{
		MetalReleaseRecord(metal);
		return(status);
	}
	MetalTrackAllocation(metal,1u);
	allocation->host = (uint8_t *)metal->memory + metal->offset;
	if ( metal->segment_stride != 0u )
	{
		allocation->device = (SparkDeviceAddress)metal_segmented_next + metal->offset;
		metal_segmented_next += (metal->memory_bytes + (1ull << 30) - 1u) / (1ull << 30) * (1ull << 30) + (1ull << 30);
	}
	else
		allocation->device = (SparkDeviceAddress)MetalBuffer(metal).gpuAddress + metal->offset;
	allocation->backend = metal;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendRelease(SparkDeviceAllocation *allocation)
{
	if ( allocation->backend != 0 )
		MetalReleaseRecord((MetalAllocation *)allocation->backend);
	allocation->backend = 0;
}

static void MetalReleaseObject(void **object)
{
	if ( *object != 0 )
		CFRelease(*object);
	*object = 0;
}

static void MetalBatchDone(MetalQueue *queue, MetalBatch *batch, id<MTLCommandBuffer> buffer)
{
	pthread_mutex_lock(&queue->mutex);
	batch->end_ns = buffer.GPUEndTime > 0.0 ? (uint64_t)(buffer.GPUEndTime * 1e9) : MetalNowNs();
	if ( buffer.status != MTLCommandBufferStatusCompleted )
	{
		batch->code = buffer.error != nil ? (int32_t)buffer.error.code : -1;
		snprintf(batch->error,sizeof(batch->error),"%s",buffer.error != nil ? buffer.error.localizedDescription.UTF8String : "the Metal command buffer failed");
	}
	batch->done = 1u;
	pthread_cond_broadcast(&queue->wake);
	pthread_mutex_unlock(&queue->mutex);
}

static void MetalFinishMark(MetalQueue *queue, const MetalBatch *batch)
{
	const MetalMark *mark = &batch->mark;
	if ( mark->kind == METAL_MARK_EVENT )
	{
		pthread_mutex_lock(&mark->event->mutex);
		if ( mark->event->completed < mark->generation )
		{
			mark->event->completed = mark->generation;
			mark->event->timestamp_ns = batch->end_ns;
		}
		pthread_cond_broadcast(&mark->event->done);
		pthread_mutex_unlock(&mark->event->mutex);
	}
	else if ( mark->kind == METAL_MARK_CALLBACK )
	{
		mark->function(mark->context);
		pthread_mutex_lock(&queue->mutex);
		queue->callbacks_run = mark->generation;
		pthread_mutex_unlock(&queue->mutex);
	}
}

static uint32_t MetalHoldPassed(const MetalQueue *queue, const MetalBatch *batch)
{
	uint32_t passed;
	if ( batch->wait_event == 0 )
		return(queue->callbacks_run >= batch->wait_callback ? 1u : 0u);
	pthread_mutex_lock(&batch->wait_event->mutex);
	passed = batch->wait_event->completed >= batch->wait_generation ? 1u : 0u;
	pthread_mutex_unlock(&batch->wait_event->mutex);
	return(passed);
}

static void MetalDrain(MetalQueue *queue)
{
	uint32_t moved = 1u;
	pthread_mutex_lock(&queue->drain);
	while ( moved != 0u )
	{
		MetalBatch *batch;
		void *buffer = 0;
		moved = 0u;
		pthread_mutex_lock(&queue->mutex);
		batch = queue->held;
		if ( batch != 0 && batch->buffer != 0 )
		{
			buffer = batch->buffer;
			batch->buffer = 0;
			queue->held = batch->next;
			moved = 1u;
		}
		else if ( batch != 0 && MetalHoldPassed(queue,batch) != 0u )
		{
			queue->held = batch->next;
			batch->done = 1u;
			pthread_cond_broadcast(&queue->wake);
			moved = 1u;
		}
		pthread_mutex_unlock(&queue->mutex);
		if ( buffer != 0 )
		{
			@autoreleasepool
			{
				[(__bridge id<MTLCommandBuffer>)buffer commit];
			}
			CFRelease(buffer);
		}
	}
	pthread_mutex_unlock(&queue->drain);
}

static void MetalDrainAll(void)
{
	MetalQueue *queue;
	pthread_mutex_lock(&metal_queues_mutex);
	for ( queue = metal_queues; queue != 0; queue = queue->next_queue )
		MetalDrain(queue);
	pthread_mutex_unlock(&metal_queues_mutex);
}

static void MetalAppend(MetalQueue *queue, MetalBatch *batch)
{
	pthread_mutex_lock(&queue->mutex);
	if ( queue->tail != 0 )
		queue->tail->next = batch;
	else
		queue->head = batch;
	queue->tail = batch;
	if ( queue->held == 0 )
		queue->held = batch;
	pthread_mutex_unlock(&queue->mutex);
	MetalDrain(queue);
}

static void MetalHold(MetalQueue *queue, MetalBatch *batch, uint64_t sequence, MetalEvent *event, uint64_t generation, uint64_t callback)
{
	batch->sequence = sequence;
	batch->wait_event = event;
	batch->wait_generation = generation;
	batch->wait_callback = callback;
	MetalAppend(queue,batch);
}

static void *MetalWorker(void *argument)
{
	MetalQueue *queue = (MetalQueue *)argument;
	pthread_mutex_lock(&queue->mutex);
	for ( ;; )
	{
		MetalBatch *batch;
		while ( (queue->head == 0 && queue->stop == 0u) || (queue->head != 0 && queue->head->done == 0u) )
			pthread_cond_wait(&queue->wake,&queue->mutex);
		if ( queue->head == 0 )
			break;
		batch = queue->head;
		queue->head = batch->next;
		if ( queue->head == 0 )
			queue->tail = 0;
		if ( batch->code != 0 && queue->error_code == 0 )
		{
			queue->error_code = batch->code;
			memcpy(queue->error,batch->error,sizeof(queue->error));
		}
		pthread_mutex_unlock(&queue->mutex);
		if ( batch->code != 0 )
			SparkDeviceRecordError(SPARK_STATUS_IO_ERROR,"queue_worker",queue->owner,batch->code,batch->error);
		@autoreleasepool
		{
			MetalFinishMark(queue,batch);
			MetalReleaseObject(&batch->spans);
		}
		if ( batch->mark.kind != METAL_MARK_NONE )
			MetalDrainAll();
		pthread_mutex_lock(&queue->mutex);
		queue->completed = batch->sequence;
		pthread_cond_broadcast(&queue->progress);
		free(batch);
	}
	pthread_mutex_unlock(&queue->mutex);
	return(0);
}

static id<MTLCommandBuffer> MetalOpen(MetalQueue *queue)
{
	if ( queue->open == 0 )
	{
		id<MTLCommandBuffer> buffer = [(__bridge id<MTLCommandQueue>)queue->commands commandBufferWithUnretainedReferences];
		if ( buffer == nil )
			return(nil);
		queue->open = (__bridge_retained void *)buffer;
	}
	return((__bridge id<MTLCommandBuffer>)queue->open);
}

static void MetalEndCompute(MetalQueue *queue)
{
	if ( queue->compute != 0 )
	{
		[(__bridge id<MTLComputeCommandEncoder>)queue->compute endEncoding];
		MetalReleaseObject(&queue->compute);
	}
	queue->last_pipeline = 0;
	queue->used_live = 0u;
}

static SparkStatus MetalCommit(MetalQueue *queue, const MetalMark *mark, const char *operation)
{
	MetalBatch *batch;
	id<MTLCommandBuffer> buffer;
	if ( queue->open == 0 && mark == 0 )
		return(SPARK_STATUS_OK);
	buffer = MetalOpen(queue);
	batch = (MetalBatch *)calloc(1u,sizeof(*batch));
	if ( buffer == nil || batch == 0 )
	{
		free(batch);
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,operation,queue->owner,0,"cannot create a Metal command buffer"));
	}
	MetalEndCompute(queue);
	batch->sequence = queue->open_sequence;
	batch->spans = queue->spans;
	queue->spans = 0;
	if ( mark != 0 )
		batch->mark = *mark;
	[buffer addCompletedHandler:^(id<MTLCommandBuffer> done) { MetalBatchDone(queue,batch,done); }];
	batch->buffer = queue->open;
	queue->open = 0;
	queue->open_operations = 0u;
	MetalAppend(queue,batch);
	return(SPARK_STATUS_OK);
}

static SparkStatus MetalCounted(MetalQueue *queue, uint64_t sequence, const char *operation)
{
	queue->open_sequence = sequence;
	if ( ++queue->open_operations < METAL_COMMIT_OPERATIONS )
		return(SPARK_STATUS_OK);
	return(MetalCommit(queue,0,operation));
}

SparkStatus SparkDeviceBackendQueueCreate(SparkDeviceQueue *queue)
{
	MetalQueue *metal = (MetalQueue *)calloc(1u,sizeof(*metal));
	int error;
	if ( metal == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"queue_create",queue->owner,ENOMEM,"out of host memory"));
	@autoreleasepool
	{
		id<MTLCommandQueue> commands = [metal_device newCommandQueue];
		if ( commands == nil )
		{
			free(metal);
			return(SparkDeviceRecordError(SPARK_STATUS_IO_ERROR,"queue_create",queue->owner,0,"cannot create a Metal command queue"));
		}
		metal->commands = (__bridge_retained void *)commands;
	}
	memcpy(metal->owner,queue->owner,sizeof(metal->owner));
	pthread_mutex_init(&metal->mutex,0);
	pthread_mutex_init(&metal->encode,0);
	pthread_mutex_init(&metal->drain,0);
	pthread_cond_init(&metal->wake,0);
	pthread_cond_init(&metal->progress,0);
	error = pthread_create(&metal->thread,0,MetalWorker,metal);
	if ( error != 0 )
	{
		pthread_cond_destroy(&metal->progress);
		pthread_cond_destroy(&metal->wake);
		pthread_mutex_destroy(&metal->drain);
		pthread_mutex_destroy(&metal->encode);
		pthread_mutex_destroy(&metal->mutex);
		MetalReleaseObject(&metal->commands);
		free(metal);
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"queue_create",queue->owner,error,"cannot start the queue worker"));
	}
	pthread_mutex_lock(&metal_queues_mutex);
	metal->next_queue = metal_queues;
	metal_queues = metal;
	pthread_mutex_unlock(&metal_queues_mutex);
	queue->backend = metal;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendQueueAdopt(SparkDeviceQueue *queue, void *native)
{
	(void)native;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"queue_adopt",queue->owner,0,"the Metal backend runs only the queues it created"));
}

void SparkDeviceBackendQueueDestroy(SparkDeviceQueue *queue)
{
	MetalQueue *metal = (MetalQueue *)queue->backend, **link;
	if ( metal == 0 )
		return;
	pthread_mutex_lock(&metal_queues_mutex);
	for ( link = &metal_queues; *link != 0; link = &(*link)->next_queue )
		if ( *link == metal )
		{
			*link = metal->next_queue;
			break;
		}
	pthread_mutex_unlock(&metal_queues_mutex);
	pthread_mutex_lock(&metal->mutex);
	metal->stop = 1u;
	pthread_cond_broadcast(&metal->wake);
	pthread_mutex_unlock(&metal->mutex);
	pthread_join(metal->thread,0);
	MetalEndCompute(metal);
	MetalReleaseObject(&metal->open);
	MetalReleaseObject(&metal->spans);
	MetalReleaseObject(&metal->spill_buffer);
	pthread_cond_destroy(&metal->progress);
	pthread_cond_destroy(&metal->wake);
	pthread_mutex_destroy(&metal->drain);
	pthread_mutex_destroy(&metal->encode);
	pthread_mutex_destroy(&metal->mutex);
	MetalReleaseObject(&metal->commands);
	free(metal);
	queue->backend = 0;
}

SparkStatus SparkBackendCopy(SparkDeviceQueue *queue, const SparkBackendCopySpec *spec)
{
	const SparkDeviceDirection direction = spec->direction;
	const SparkDeviceAllocation *destination = spec->destination, *source = spec->source;
	const uint64_t destination_offset = spec->destination_offset, source_offset = spec->source_offset, bytes = spec->bytes;
	MetalQueue *metal = (MetalQueue *)queue->backend;
	const MetalAllocation *target = (const MetalAllocation *)destination->backend, *origin = (const MetalAllocation *)source->backend;
	SparkStatus status = SPARK_STATUS_OK;
	(void)direction;
	pthread_mutex_lock(&metal->encode);
	@autoreleasepool
	{
		id<MTLCommandBuffer> buffer = MetalOpen(metal);
		id<MTLBlitCommandEncoder> blit;
		MetalEndCompute(metal);
		blit = buffer != nil ? [buffer blitCommandEncoder] : nil;
		if ( blit == nil )
			status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"copy",queue->owner,0,"cannot create a Metal blit encoder");
		else
		{
			NSUInteger from = 0u, to = 0u;
			id<MTLBuffer> source_buffer = MetalRange(metal,(MetalAllocation *)origin,source_offset,bytes,&from);
			id<MTLBuffer> target_buffer = MetalRange(metal,(MetalAllocation *)target,destination_offset,bytes,&to);
			if ( source_buffer == nil || target_buffer == nil )
				status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"copy",queue->owner,0,"Metal cannot wrap the pages of a mapped file the copy touches");
			else
				[blit copyFromBuffer:source_buffer sourceOffset:from toBuffer:target_buffer destinationOffset:to size:(NSUInteger)bytes];
			[blit endEncoding];
			if ( status == SPARK_STATUS_OK )
				status = MetalCounted(metal,queue->submitted,"copy");
		}
	}
	pthread_mutex_unlock(&metal->encode);
	return(status);
}

SparkStatus SparkDeviceBackendFill(SparkDeviceQueue *queue, const SparkDeviceAllocation *destination, uint64_t offset, uint8_t value, uint64_t bytes)
{
	MetalQueue *metal = (MetalQueue *)queue->backend;
	const MetalAllocation *target = (const MetalAllocation *)destination->backend;
	SparkStatus status = SPARK_STATUS_OK;
	pthread_mutex_lock(&metal->encode);
	@autoreleasepool
	{
		id<MTLCommandBuffer> buffer = MetalOpen(metal);
		id<MTLBlitCommandEncoder> blit;
		MetalEndCompute(metal);
		blit = buffer != nil ? [buffer blitCommandEncoder] : nil;
		if ( blit == nil )
			status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"fill",queue->owner,0,"cannot create a Metal blit encoder");
		else
		{
			NSUInteger at = 0u;
			id<MTLBuffer> target_buffer = MetalRange(metal,(MetalAllocation *)target,offset,bytes,&at);
			if ( target_buffer == nil )
				status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"fill",queue->owner,0,"Metal cannot wrap the pages of a mapped file the fill touches");
			else
				[blit fillBuffer:target_buffer range:NSMakeRange(at,(NSUInteger)bytes) value:value];
			[blit endEncoding];
			if ( status == SPARK_STATUS_OK )
				status = MetalCounted(metal,queue->submitted,"fill");
		}
	}
	pthread_mutex_unlock(&metal->encode);
	return(status);
}

SparkStatus SparkDeviceBackendQueueHostCallback(SparkDeviceQueue *queue, SparkDeviceHostFunction function, void *context)
{
	MetalQueue *metal = (MetalQueue *)queue->backend;
	MetalBatch *hold = (MetalBatch *)calloc(1u,sizeof(*hold));
	MetalMark mark;
	SparkStatus status;
	memset(&mark,0,sizeof(mark));
	mark.kind = METAL_MARK_CALLBACK;
	mark.function = function;
	mark.context = context;
	pthread_mutex_lock(&metal->encode);
	@autoreleasepool
	{
		if ( hold == 0 )
			status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"host_callback",queue->owner,ENOMEM,"out of host memory");
		else if ( MetalOpen(metal) == nil )
			status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"host_callback",queue->owner,0,"cannot create a Metal command buffer");
		else
		{
			mark.generation = ++metal->callbacks_queued;
			metal->open_sequence = queue->submitted;
			status = MetalCommit(metal,&mark,"host_callback");
		}
		if ( status == SPARK_STATUS_OK )
			MetalHold(metal,hold,queue->submitted,0,0u,mark.generation);
		else
			free(hold);
	}
	pthread_mutex_unlock(&metal->encode);
	return(status);
}

SparkStatus SparkDeviceBackendQueueWait(SparkDeviceQueue *queue, uint64_t sequence, uint64_t timeout_ns)
{
	MetalQueue *metal = (MetalQueue *)queue->backend;
	struct timespec deadline;
	SparkStatus status;
	int32_t code;
	pthread_mutex_lock(&metal->encode);
	@autoreleasepool
	{
		status = MetalCommit(metal,0,"queue_wait");
	}
	pthread_mutex_unlock(&metal->encode);
	if ( status != SPARK_STATUS_OK )
		return(status);
	if ( timeout_ns != 0u && timeout_ns != SPARK_DEVICE_WAIT_FOREVER )
		MetalDeadline(timeout_ns,&deadline);
	pthread_mutex_lock(&metal->mutex);
	while ( metal->completed < sequence && metal->error_code == 0 )
	{
		if ( timeout_ns == 0u )
		{
			status = SPARK_STATUS_PENDING;
			break;
		}
		if ( timeout_ns == SPARK_DEVICE_WAIT_FOREVER )
			pthread_cond_wait(&metal->progress,&metal->mutex);
		else if ( pthread_cond_timedwait(&metal->progress,&metal->mutex,&deadline) == ETIMEDOUT && metal->completed < sequence )
		{
			status = SPARK_STATUS_PENDING;
			break;
		}
	}
	code = metal->error_code;
	pthread_mutex_unlock(&metal->mutex);
	if ( code != 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_IO_ERROR,"queue_wait",queue->owner,code,metal->error));
	return(status);
}

SparkStatus SparkDeviceBackendQueueCapture(SparkDeviceQueue *queue, uint32_t capturing)
{
	(void)capturing;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"queue_capture",queue->owner,0,"the Metal backend records no queue into a graph"));
}

uint32_t SparkDeviceBackendQueueNeedsDrain(SparkDeviceQueue *queue, uint64_t *target_sequence)
{
	(void)queue;
	(void)target_sequence;
	return(0u);
}

uint64_t SparkDeviceBackendQueueCompleted(SparkDeviceQueue *queue)
{
	MetalQueue *metal = (MetalQueue *)queue->backend;
	uint64_t completed;
	pthread_mutex_lock(&metal->mutex);
	completed = metal->completed;
	pthread_mutex_unlock(&metal->mutex);
	return(completed);
}

SparkStatus SparkDeviceBackendEventCreate(SparkDeviceEvent *event)
{
	MetalEvent *metal = (MetalEvent *)calloc(1u,sizeof(*metal));
	if ( metal == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"event_create","",ENOMEM,"out of host memory"));
	pthread_mutex_init(&metal->mutex,0);
	pthread_cond_init(&metal->done,0);
	event->backend = metal;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendEventDestroy(SparkDeviceEvent *event)
{
	MetalEvent *metal = (MetalEvent *)event->backend;
	if ( metal == 0 )
		return;
	pthread_cond_destroy(&metal->done);
	pthread_mutex_destroy(&metal->mutex);
	free(metal);
	event->backend = 0;
}

SparkStatus SparkDeviceBackendEventRecord(SparkDeviceEvent *event, SparkDeviceQueue *queue)
{
	MetalEvent *metal_event = (MetalEvent *)event->backend;
	MetalQueue *metal = (MetalQueue *)queue->backend;
	MetalMark mark;
	SparkStatus status;
	memset(&mark,0,sizeof(mark));
	mark.kind = METAL_MARK_EVENT;
	mark.event = metal_event;
	pthread_mutex_lock(&metal->encode);
	pthread_mutex_lock(&metal_event->mutex);
	mark.generation = ++metal_event->recorded;
	pthread_mutex_unlock(&metal_event->mutex);
	metal->open_sequence = queue->submitted;
	@autoreleasepool
	{
		status = MetalCommit(metal,&mark,"event_record");
	}
	if ( status != SPARK_STATUS_OK )
	{
		pthread_mutex_lock(&metal_event->mutex);
		metal_event->recorded--;
		pthread_mutex_unlock(&metal_event->mutex);
	}
	pthread_mutex_unlock(&metal->encode);
	return(status);
}

SparkStatus SparkDeviceBackendQueueWaitEvent(SparkDeviceQueue *queue, SparkDeviceEvent *event)
{
	MetalEvent *metal_event = (MetalEvent *)event->backend;
	MetalQueue *metal = (MetalQueue *)queue->backend;
	MetalBatch *hold = 0;
	SparkStatus status = SPARK_STATUS_OK;
	uint64_t generation;
	uint32_t pending;
	pthread_mutex_lock(&metal_event->mutex);
	generation = metal_event->recorded;
	pending = metal_event->completed < generation ? 1u : 0u;
	pthread_mutex_unlock(&metal_event->mutex);
	if ( pending != 0u )
		hold = (MetalBatch *)calloc(1u,sizeof(*hold));
	pthread_mutex_lock(&metal->encode);
	@autoreleasepool
	{
		if ( pending != 0u && hold == 0 )
			status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"queue_wait_event",queue->owner,ENOMEM,"out of host memory");
		else if ( pending != 0u )
		{
			status = MetalCommit(metal,0,"queue_wait_event");
			if ( status == SPARK_STATUS_OK )
				MetalHold(metal,hold,queue->submitted,metal_event,generation,0u);
			else
				free(hold);
		}
		else if ( MetalOpen(metal) == nil )
			status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"queue_wait_event",queue->owner,0,"cannot create a Metal command buffer");
		else
			status = MetalCounted(metal,queue->submitted,"queue_wait_event");
	}
	pthread_mutex_unlock(&metal->encode);
	return(status);
}

SparkStatus SparkDeviceBackendEventWait(SparkDeviceEvent *event, uint64_t timeout_ns)
{
	MetalEvent *metal = (MetalEvent *)event->backend;
	struct timespec deadline;
	SparkStatus status = SPARK_STATUS_OK;
	if ( timeout_ns != 0u && timeout_ns != SPARK_DEVICE_WAIT_FOREVER )
		MetalDeadline(timeout_ns,&deadline);
	pthread_mutex_lock(&metal->mutex);
	while ( metal->completed < metal->recorded )
	{
		if ( timeout_ns == 0u )
		{
			status = SPARK_STATUS_PENDING;
			break;
		}
		if ( timeout_ns == SPARK_DEVICE_WAIT_FOREVER )
			pthread_cond_wait(&metal->done,&metal->mutex);
		else if ( pthread_cond_timedwait(&metal->done,&metal->mutex,&deadline) == ETIMEDOUT && metal->completed < metal->recorded )
		{
			status = SPARK_STATUS_PENDING;
			break;
		}
	}
	pthread_mutex_unlock(&metal->mutex);
	return(status);
}

static void MetalFreeLibraryRecord(MetalLibraryRecord *rec)
{
	uint32_t i;
	if ( rec == 0 )
		return;
	MetalReleaseObject(&rec->library);
	for ( i = 0u; i < rec->kernel_count; i++ )
	{
		free(rec->kernels[i].full_name);
		free(rec->kernels[i].params);
	}
	free(rec->kernels);
	free(rec);
}

static MetalManifestKernel *MetalFindOrAddManifestKernel(MetalLibraryRecord *rec, const char *full_name, int create)
{
	uint32_t i;
	MetalManifestKernel *mk;
	for ( i = 0u; i < rec->kernel_count; i++ )
		if ( strcmp(rec->kernels[i].full_name,full_name) == 0 )
			return(&rec->kernels[i]);
	if ( !create )
		return(0);
	if ( rec->kernel_count == rec->kernel_cap )
	{
		uint32_t ncap = rec->kernel_cap != 0u ? rec->kernel_cap * 2u : 16u;
		MetalManifestKernel *grown = (MetalManifestKernel *)realloc(rec->kernels,(size_t)ncap * sizeof(*grown));
		if ( grown == 0 )
			return(0);
		memset(grown + rec->kernel_cap,0,(size_t)(ncap - rec->kernel_cap) * sizeof(*grown));
		rec->kernels = grown;
		rec->kernel_cap = ncap;
	}
	mk = &rec->kernels[rec->kernel_count];
	mk->full_name = strdup(full_name);
	if ( mk->full_name == 0 )
		return(0);
	rec->kernel_count++;
	return(mk);
}

static int MetalNextTok(const char **p, const char *end, char *buf, size_t cap)
{
	const char *s = *p;
	size_t n;
	while ( s < end && (*s == ' ' || *s == '\t' || *s == '\r') )
		s++;
	if ( s >= end )
	{
		*p = s;
		return(0);
	}
	*p = s;
	while ( *p < end && **p != ' ' && **p != '\t' && **p != '\r' )
		(*p)++;
	n = (size_t)(*p - s);
	if ( n >= cap )
		n = cap - 1u;
	memcpy(buf,s,n);
	buf[n] = '\0';
	return(1);
}

static int MetalParseKernelLine(MetalLibraryRecord *rec, const char *p, const char *end)
{
	char fname[512], tok[128], val[128];
	MetalManifestKernel *mk;
	if ( !MetalNextTok(&p,end,fname,sizeof(fname)) )
		return(1);
	mk = MetalFindOrAddManifestKernel(rec,fname,1);
	if ( mk == 0 )
		return(0);
	snprintf(mk->short_name,sizeof(mk->short_name),"%s",fname);
	while ( MetalNextTok(&p,end,tok,sizeof(tok)) )
	{
		if ( strcmp(tok,"short") == 0 && MetalNextTok(&p,end,val,sizeof(val)) )
			snprintf(mk->short_name,sizeof(mk->short_name),"%s",val);
		else if ( strcmp(tok,"smem") == 0 && MetalNextTok(&p,end,val,sizeof(val)) )
			mk->smem_bytes = (uint32_t)strtoul(val,0,10);
	}
	return(1);
}

static int MetalParseParamLine(MetalLibraryRecord *rec, const char *p, const char *end)
{
	char fname[512], ord_s[32], kind[32], tok[64], val[64];
	uint32_t ord, align_v = 1u, bytes_v = 0u, offset_v = 0u;
	MetalManifestKernel *mk;
	if ( !MetalNextTok(&p,end,fname,sizeof(fname)) || !MetalNextTok(&p,end,ord_s,sizeof(ord_s)) || !MetalNextTok(&p,end,kind,sizeof(kind)) )
		return(1);
	mk = MetalFindOrAddManifestKernel(rec,fname,1);
	if ( mk == 0 )
		return(0);
	ord = (uint32_t)strtoul(ord_s,0,10);
	while ( MetalNextTok(&p,end,tok,sizeof(tok)) && MetalNextTok(&p,end,val,sizeof(val)) )
	{
		if ( strcmp(tok,"align") == 0 ) align_v = (uint32_t)strtoul(val,0,10);
		else if ( strcmp(tok,"bytes") == 0 ) bytes_v = (uint32_t)strtoul(val,0,10);
		else if ( strcmp(tok,"offset") == 0 ) offset_v = (uint32_t)strtoul(val,0,10);
	}
	if ( ord >= mk->param_cap )
	{
		uint32_t ncap = ord + 8u;
		SparkDeviceParameter *grown = (SparkDeviceParameter *)realloc(mk->params,(size_t)ncap * sizeof(*grown));
		if ( grown == 0 )
			return(0);
		memset(grown + mk->param_cap,0,(size_t)(ncap - mk->param_cap) * sizeof(*grown));
		mk->params = grown;
		mk->param_cap = ncap;
	}
	mk->params[ord].offset = offset_v;
	mk->params[ord].bytes = bytes_v;
	mk->params[ord].align = align_v;
	if ( ord + 1u > mk->param_count )
		mk->param_count = ord + 1u;
	if ( offset_v + bytes_v > mk->param_bytes )
		mk->param_bytes = (offset_v + bytes_v + 3u) & ~3u;
	return(1);
}

static int MetalParseManifest(MetalLibraryRecord *rec, const char *text, size_t bytes)
{
	const char *cur = text, *end = text + bytes;
	while ( cur < end )
	{
		const char *nl = (const char *)memchr(cur,'\n',(size_t)(end - cur));
		const char *le = nl != 0 ? nl : end;
		const char *p = cur;
		char tag[64];
		if ( MetalNextTok(&p,le,tag,sizeof(tag)) )
		{
			if ( strcmp(tag,"kernel") == 0 && !MetalParseKernelLine(rec,p,le) )
				return(0);
			if ( strcmp(tag,"param") == 0 && !MetalParseParamLine(rec,p,le) )
				return(0);
		}
		cur = nl != 0 ? nl + 1 : end;
	}
	return(1);
}

static void MetalLoadSidecarManifest(MetalLibraryRecord *rec, const char *path)
{
	char cand[4096];
	FILE *f = 0;
	const char *dot = strrchr(path,'.');
	if ( snprintf(cand,sizeof(cand),"%s.manifest",path) < (int)sizeof(cand) )
		f = fopen(cand,"rb");
	if ( f == 0 && dot != 0 && snprintf(cand,sizeof(cand),"%.*s.manifest",(int)(dot - path),path) < (int)sizeof(cand) )
		f = fopen(cand,"rb");
	if ( f != 0 )
	{
		long sz;
		if ( fseek(f,0,SEEK_END) == 0 && (sz = ftell(f)) > 0 && fseek(f,0,SEEK_SET) == 0 )
		{
			char *buf = (char *)malloc((size_t)sz);
			if ( buf != 0 && fread(buf,1u,(size_t)sz,f) == (size_t)sz )
				(void)MetalParseManifest(rec,buf,(size_t)sz);
			free(buf);
		}
		fclose(f);
	}
}

static SparkStatus MetalCompileSource(const char *src, size_t len, const char *owner, void **out_lib)
{
	NSError *error = nil;
	NSString *ns = [[NSString alloc] initWithBytes:src length:(NSUInteger)len encoding:NSUTF8StringEncoding];
	MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
	id<MTLLibrary> loaded;
	if ( ns == nil )
		return(SparkDeviceRecordError(SPARK_STATUS_PARSE_ERROR,"library_load",owner,0,"invalid UTF-8 in Metal shader source"));
	opts.mathMode = MTLMathModeSafe;
	if ( [metal_device supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple9 + 1)] )
		opts.languageVersion = (MTLLanguageVersion)(4u << 16);
	loaded = [metal_device newLibraryWithSource:ns options:opts error:&error];
	if ( loaded == nil )
		return(SparkDeviceRecordError(SPARK_STATUS_TARGET_MISMATCH,"library_load",owner,error != nil ? (int32_t)error.code : 0,
			error != nil ? error.localizedDescription.UTF8String : "cannot compile Metal shader source"));
	*out_lib = (__bridge_retained void *)loaded;
	return(SPARK_STATUS_OK);
}

static SparkStatus MetalLoadBundlePayload(const SparkSkl2Bundle *bundle, const char *owner, MetalLibraryRecord *rec)
{
	if ( strcmp(bundle->header.arch,"metal4.0") != 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_TARGET_MISMATCH,"library_load",owner,0,"SKL2 bundle arch is not metal4.0"));
	if ( !MetalParseManifest(rec,bundle->manifest,(size_t)bundle->manifest_bytes) )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"library_load",owner,ENOMEM,"out of host memory"));
	if ( bundle->cubin_bytes >= 4u && memcmp(bundle->cubin,"MTLB",4u) == 0 )
	{
		NSError *error = nil;
		dispatch_data_t d = dispatch_data_create(bundle->cubin,(size_t)bundle->cubin_bytes,0,DISPATCH_DATA_DESTRUCTOR_DEFAULT);
		id<MTLLibrary> loaded = [metal_device newLibraryWithData:d error:&error];
		if ( loaded == nil )
			return(SparkDeviceRecordError(SPARK_STATUS_TARGET_MISMATCH,"library_load",owner,error != nil ? (int32_t)error.code : 0,
				error != nil ? error.localizedDescription.UTF8String : "cannot load bundled metallib"));
		rec->library = (__bridge_retained void *)loaded;
		return(SPARK_STATUS_OK);
	}
	return(MetalCompileSource((const char *)bundle->cubin,(size_t)bundle->cubin_bytes,owner,&rec->library));
}

SparkStatus SparkDeviceBackendLibraryLoad(SparkDeviceLibrary *library, const char *path)
{
	MetalLibraryRecord *rec = (MetalLibraryRecord *)calloc(1u,sizeof(*rec));
	SparkSkl2Bundle bundle;
	SparkStatus status;
	if ( rec == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"library_load",library->owner,ENOMEM,"out of host memory"));
	@autoreleasepool
	{
		status = SparkSkl2BundleOpen(path,&bundle);
		if ( status == SPARK_STATUS_OK )
		{
			status = MetalLoadBundlePayload(&bundle,library->owner,rec);
			SparkSkl2BundleClose(&bundle);
		}
		else
		{
			NSData *raw = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path]];
			if ( raw == nil )
				status = SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND,"library_load",library->owner,ENOENT,"cannot read the Metal library");
			else if ( raw.length >= 4u && memcmp(raw.bytes,"MTLB",4u) == 0 )
			{
				NSError *error = nil;
				NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
				id<MTLLibrary> loaded = url != nil ? [metal_device newLibraryWithURL:url error:&error] : nil;
				if ( loaded == nil )
					status = SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND,"library_load",library->owner,error != nil ? (int32_t)error.code : 0,
						error != nil ? error.localizedDescription.UTF8String : "cannot read the Metal library");
				else
				{
					rec->library = (__bridge_retained void *)loaded;
					MetalLoadSidecarManifest(rec,path);
					status = SPARK_STATUS_OK;
				}
			}
			else
			{
				status = MetalCompileSource((const char *)raw.bytes,raw.length,library->owner,&rec->library);
				if ( status == SPARK_STATUS_OK )
					MetalLoadSidecarManifest(rec,path);
			}
		}
	}
	if ( status != SPARK_STATUS_OK )
	{
		MetalFreeLibraryRecord(rec);
		return(status);
	}
	library->backend = rec;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendLibraryUnload(SparkDeviceLibrary *library)
{
	MetalFreeLibraryRecord((MetalLibraryRecord *)library->backend);
	library->backend = 0;
}

SparkStatus SparkDeviceBackendKernelShortName(SparkDeviceLibrary *library, const char *name, char short_name[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u])
{
	MetalLibraryRecord *rec = (MetalLibraryRecord *)library->backend;
	uint32_t i;
	if ( rec != 0 )
		for ( i = 0u; i < rec->kernel_count; i++ )
			if ( strcmp(rec->kernels[i].full_name,name) == 0 )
			{
				snprintf(short_name,SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u,"%s",rec->kernels[i].short_name);
				return(SPARK_STATUS_OK);
			}
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"kernel_create",0,0,"the Metal backend takes kernel names of at most 64 bytes"));
}

static SparkStatus MetalAttachSkl2Manifest(SparkDeviceKernel *kernel, MetalKernelRecord *krec,
	const MetalManifestKernel *mk, const char *name)
{
	uint32_t dyn_base = (mk->smem_bytes + 15u) & ~15u;
	uint32_t smem_cap = kernel->info.static_shared_bytes == 0u
		? SPARK_SKL2_METAL_DYN_SMEM_SPILL : SPARK_SKL2_METAL_STATIC_SMEM_MAX;
	krec->is_skl2 = 1u;
	krec->spill_bytes = dyn_base > smem_cap ? dyn_base : 0u;
	if ( mk->param_count != 0u )
	{
		krec->params = (SparkDeviceParameter *)calloc(mk->param_count,sizeof(*krec->params));
		if ( krec->params == 0 )
		{
			MetalReleaseObject(&krec->pipeline);
			free(krec);
			return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"kernel_create",name,ENOMEM,"out of host memory"));
		}
		memcpy(krec->params,mk->params,(size_t)mk->param_count * sizeof(*krec->params));
	}
	kernel->info.parameter_count = mk->param_count;
	kernel->info.parameter_bytes = mk->param_bytes;
	kernel->info.parameters = krec->params;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendKernelCreate(SparkDeviceKernel *kernel, const char *name)
{
	MetalLibraryRecord *lib_rec = (MetalLibraryRecord *)kernel->library->backend;
	MetalKernelRecord *krec = (MetalKernelRecord *)calloc(1u,sizeof(*krec));
	const MetalManifestKernel *mk = 0;
	uint32_t i;
	if ( krec == 0 )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"kernel_create",name,ENOMEM,"out of host memory"));
	for ( i = 0u; i < lib_rec->kernel_count; i++ )
		if ( strcmp(lib_rec->kernels[i].short_name,name) == 0 || strcmp(lib_rec->kernels[i].full_name,name) == 0 )
		{
			mk = &lib_rec->kernels[i];
			break;
		}
	@autoreleasepool
	{
		NSError *error = nil;
		id<MTLLibrary> library = (__bridge id<MTLLibrary>)lib_rec->library;
		const char *fn_name = mk != 0 ? mk->short_name : name;
		id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
		id<MTLComputePipelineState> pipeline;
		if ( function == nil )
		{
			free(krec);
			return(SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND,"kernel_create",name,0,"the Metal library has no function of that name"));
		}
		pipeline = [metal_device newComputePipelineStateWithFunction:function error:&error];
		if ( pipeline == nil )
		{
			free(krec);
			return(SparkDeviceRecordError(SPARK_STATUS_TARGET_MISMATCH,"kernel_create",name,error != nil ? (int32_t)error.code : 0,
				error != nil ? error.localizedDescription.UTF8String : "Metal cannot build the compute pipeline"));
		}
		kernel->info.max_threads = (uint32_t)pipeline.maxTotalThreadsPerThreadgroup;
		kernel->info.simd_width = (uint32_t)pipeline.threadExecutionWidth;
		kernel->info.static_shared_bytes = (uint32_t)pipeline.staticThreadgroupMemoryLength;
		krec->pipeline = (__bridge_retained void *)pipeline;
	}
	if ( mk != 0 )
	{
		SparkStatus mst = MetalAttachSkl2Manifest(kernel,krec,mk,name);
		if ( mst != SPARK_STATUS_OK )
			return(mst);
	}
	kernel->backend = krec;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendKernelDestroy(SparkDeviceKernel *kernel)
{
	MetalKernelRecord *krec = (MetalKernelRecord *)kernel->backend;
	if ( krec == 0 )
		return;
	MetalReleaseObject(&krec->pipeline);
	free(krec->params);
	free(krec);
	kernel->backend = 0;
}

static SparkStatus MetalEnsureSpill(MetalQueue *metal, uint64_t need, const char *kname)
{
	uint64_t cap;
	id<MTLBuffer> grown;
	if ( need <= metal->spill_capacity && metal->spill_buffer != 0 )
		return(SPARK_STATUS_OK);
	cap = metal->spill_capacity != 0u ? metal->spill_capacity : 1048576ull;
	while ( cap < need )
		cap *= 2u;
	grown = [metal_device newBufferWithLength:(NSUInteger)cap options:MTLResourceStorageModePrivate];
	if ( grown == nil )
		return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"kernel_launch",kname,0,"cannot allocate Metal threadgroup spill buffer"));
	if ( metal->spill_buffer != 0 )
	{
		if ( metal->spans == 0 )
			metal->spans = (__bridge_retained void *)[NSMutableArray array];
		[(__bridge NSMutableArray *)metal->spans addObject:(__bridge id<MTLBuffer>)metal->spill_buffer];
		MetalReleaseObject(&metal->spill_buffer);
	}
	metal->spill_buffer = (__bridge_retained void *)grown;
	metal->spill_capacity = cap;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendKernelLaunch(SparkDeviceQueue *queue, const SparkDeviceKernel *kernel, const SparkDeviceLaunch *launch,
	SparkDeviceAllocation *const *allocations)
{
	MetalQueue *metal = (MetalQueue *)queue->backend;
	const MetalKernelRecord *krec = (const MetalKernelRecord *)kernel->backend;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t index;
	if ( krec->is_skl2 != 0u )
	{
		if ( launch->binding_count != 0u )
			return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"kernel_launch",kernel->name,0,"SKL2 kernels bind device addresses in constants"));
		if ( launch->constant_bytes != kernel->info.parameter_bytes )
			return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"kernel_launch",kernel->name,0,"constant_bytes must match kernel parameter_bytes"));
	}
	pthread_mutex_lock(&metal->encode);
	@autoreleasepool
	{
		id<MTLCommandBuffer> buffer = MetalOpen(metal);
		id<MTLComputeCommandEncoder> encoder = nil;
		if ( buffer != nil && metal->compute == 0 )
		{
			encoder = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
			if ( encoder != nil )
				metal->compute = (__bridge_retained void *)encoder;
		}
		else if ( buffer != nil )
			encoder = (__bridge id<MTLComputeCommandEncoder>)metal->compute;
		if ( encoder == nil )
			status = SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"kernel_launch",kernel->name,0,"cannot create a Metal compute encoder");
		else
		{
			if ( metal->last_pipeline != krec->pipeline )
			{
				[encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)krec->pipeline];
				metal->last_pipeline = krec->pipeline;
			}
			if ( krec->is_skl2 != 0u && metal->used_live == 0u )
			{
				MetalUseLiveAllocations(encoder);
				metal->used_live = 1u;
			}
			if ( launch->constant_bytes != 0u )
				[encoder setBytes:launch->constants length:launch->constant_bytes atIndex:0];
			if ( krec->is_skl2 != 0u && krec->spill_bytes != 0u )
			{
				uint64_t need = (uint64_t)launch->groups.x * launch->groups.y * launch->groups.z * krec->spill_bytes;
				status = MetalEnsureSpill(metal,need,kernel->name);
				if ( status == SPARK_STATUS_OK )
					[encoder setBuffer:(__bridge id<MTLBuffer>)metal->spill_buffer offset:0 atIndex:1];
			}
			for ( index = 0u; status == SPARK_STATUS_OK && index < launch->binding_count; index++ )
			{
				NSUInteger at = 0u;
				id<MTLBuffer> bound = MetalRange(metal,(MetalAllocation *)allocations[index]->backend,launch->bindings[index].range.offset,
					launch->bindings[index].bytes,&at);
				if ( bound == nil )
					status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"kernel_launch",kernel->name,(int32_t)index,
						"Metal cannot wrap the pages of a mapped file the binding touches");
				else
					[encoder setBuffer:bound offset:at atIndex:index + 1u];
			}
		}
		if ( status == SPARK_STATUS_OK && encoder != nil )
		{
			if ( launch->shared_bytes != 0u )
				[encoder setThreadgroupMemoryLength:(launch->shared_bytes + 15u) / 16u * 16u atIndex:0];
			else if ( krec->is_skl2 != 0u && kernel->info.static_shared_bytes < SPARK_SKL2_METAL_STATIC_SMEM_MAX )
				[encoder setThreadgroupMemoryLength:16u atIndex:0];
			[encoder dispatchThreadgroups:MTLSizeMake(launch->groups.x,launch->groups.y,launch->groups.z)
				threadsPerThreadgroup:MTLSizeMake(launch->threads.x,launch->threads.y,launch->threads.z)];
			status = MetalCounted(metal,queue->submitted,"kernel_launch");
		}
	}
	pthread_mutex_unlock(&metal->encode);
	return(status);
}

SparkStatus SparkDeviceBackendEventElapsed(SparkDeviceEvent *start, SparkDeviceEvent *stop, uint64_t *nanoseconds)
{
	MetalEvent *first = (MetalEvent *)start->backend, *second = (MetalEvent *)stop->backend;
	uint64_t begin, end;
	pthread_mutex_lock(&first->mutex);
	begin = first->timestamp_ns;
	pthread_mutex_unlock(&first->mutex);
	pthread_mutex_lock(&second->mutex);
	end = second->timestamp_ns;
	pthread_mutex_unlock(&second->mutex);
	if ( end < begin )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"event_elapsed","",0,"the stop event completed before the start event"));
	*nanoseconds = end - begin;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendThreadInstance(SparkDeviceInstance *instance)
{
	*instance = 1u;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendThreadBind(SparkDeviceInstance instance)
{
	if ( instance != 1u )
		return(SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT,"thread_bind","",0,"not the instance this device layer returned"));
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryGranularity(uint32_t granularity, uint64_t *bytes)
{
	*bytes = granularity == SPARK_DEVICE_GRANULARITY_RECOMMENDED && (2ull << 20) > metal_page_bytes ? (2ull << 20) : metal_page_bytes;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendMemoryCreate(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	(void)memory;
	(void)bytes;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_create",owner,0,"the Metal backend has no shared device memory yet"));
}

SparkStatus SparkDeviceBackendMemoryRelease(SparkDeviceMemoryHandle memory)
{
	(void)memory;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_release","",0,"the Metal backend has no shared device memory yet"));
}

SparkStatus SparkDeviceBackendMemoryExport(SparkDeviceMemoryHandle memory, int *fd)
{
	(void)memory;
	(void)fd;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_export","",0,"the Metal backend has no shared device memory yet"));
}

SparkStatus SparkDeviceBackendMemoryImport(SparkDeviceMemoryHandle *memory, int fd, const char *owner)
{
	(void)memory;
	(void)fd;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_import",owner,0,"the Metal backend has no shared device memory yet"));
}

SparkStatus SparkDeviceBackendMemoryCreateHost(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	(void)memory;
	(void)bytes;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_create_host",owner,0,"the metal backend has no exportable host memory"));
}

SparkStatus SparkDeviceBackendAddressReserve(SparkDeviceAddress *address, uint64_t bytes, const char *owner)
{
	(void)address;
	(void)bytes;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"address_reserve",owner,0,"the Metal backend has no shared device memory yet"));
}

SparkStatus SparkDeviceBackendAddressRelease(SparkDeviceAddress address, uint64_t bytes)
{
	(void)address;
	(void)bytes;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"address_release","",0,"the Metal backend has no shared device memory yet"));
}

SparkStatus SparkDeviceBackendMemoryMap(SparkDeviceAddress address, uint64_t bytes, SparkDeviceMemoryHandle memory, uint64_t offset, uint32_t access)
{
	(void)address;
	(void)bytes;
	(void)memory;
	(void)offset;
	(void)access;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_map","",0,"the Metal backend has no shared device memory yet"));
}

SparkStatus SparkDeviceBackendMemoryUnmap(SparkDeviceAddress address, uint64_t bytes)
{
	(void)address;
	(void)bytes;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_unmap","",0,"the Metal backend has no shared device memory yet"));
}

uint32_t SparkDeviceBackendAddressMapped(SparkDeviceAddress address, uint64_t bytes, uint32_t write)
{
	(void)address;
	(void)bytes;
	(void)write;
	return(0u);
}

uint32_t SparkDeviceBackendAddressOwned(SparkDeviceAddress address, uint64_t bytes)
{
	(void)address;
	(void)bytes;
	return(0u);
}

SparkStatus SparkBackendCopyMap(SparkDeviceQueue *queue, const SparkBackendCopySpec *spec)
{
	(void)spec;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"copy_addresses",queue->owner,0,"the Metal backend has no shared device memory yet"));
}

uint32_t SparkDeviceBackendProgramNative(void)
{
	return(0u);
}

SparkStatus SparkDeviceBackendProgramReplay(SparkDeviceQueue *queue)
{
	(void)queue;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkDeviceBackendProgramBegin(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	(void)queue;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"program_record",program->name,0,
		"the Metal backend records no programs: their replay has not run on Metal hardware, so Metal launches eagerly"));
}

SparkStatus SparkDeviceBackendProgramPatch(SparkDeviceQueue *queue, SparkDeviceProgram *program, SparkDevicePlace *place)
{
	(void)queue;
	(void)place;
	return(SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR,"program_patch",program->name,0,"this backend records programs in the device layer"));
}

SparkStatus SparkDeviceBackendProgramEnd(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	(void)queue;
	return(SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR,"program_finish",program->name,0,"this backend records programs in the device layer"));
}

SparkStatus SparkDeviceBackendProgramRun(SparkDeviceProgram *program, SparkDeviceQueue *queue, const uint64_t *values)
{
	(void)queue;
	(void)values;
	return(SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR,"program_run",program->name,0,"this backend replays programs in the device layer"));
}

uint32_t SparkDeviceBackendProgramLowersCopies(void)
{
	return(0u);
}

SparkStatus SparkDeviceBackendProgramCompile(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	(void)queue;
	(void)program;
	return(SPARK_STATUS_OK);
}

void SparkDeviceBackendProgramRelease(SparkDeviceProgram *program)
{
	(void)program;
}

uint32_t SparkDeviceBackendTensorMapOnDevice(void)
{
	return(0u);
}

SparkStatus SparkDeviceBackendTensorMapEncode(const SparkDeviceTensorMapRequest *requests, uint32_t count, SparkDeviceTensorMap *maps, const char *owner)
{
	(void)requests;
	(void)count;
	(void)maps;
	return(SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"tensor_map",owner,0,"the Metal backend has no tensor maps"));
}
