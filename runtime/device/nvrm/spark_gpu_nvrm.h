#ifndef SPARKPIPE_RUNTIME_DEVICE_NVRM_SPARK_GPU_NVRM_H
#define SPARKPIPE_RUNTIME_DEVICE_NVRM_SPARK_GPU_NVRM_H

#include <stddef.h>
#include <stdint.h>

#include "sparkpipe/spark_device.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t SparkGpuError;
typedef SparkDeviceQueue *SparkGpuStream;
typedef SparkDeviceEvent *SparkGpuEvent;
typedef struct SparkNvrmGpuGraph *SparkGpuGraph;
typedef struct SparkNvrmGpuGraphExec *SparkGpuGraphExec;
typedef struct SparkNvrmGpuGraphNode *SparkGpuGraphNode;
typedef SparkDeviceHostFunction SparkGpuHostFunction;
typedef int32_t SparkGpuCopyKind;
typedef int32_t SparkGpuCaptureStatus;
typedef int32_t SparkGpuCaptureMode;
typedef int32_t SparkGpuDeviceAttribute;
typedef int32_t SparkGpuFunctionAttribute;

typedef struct SparkGpuDeviceProperties {
	char name[256];
	size_t totalGlobalMem;
	size_t sharedMemPerBlock;
	size_t sharedMemPerMultiprocessor;
	int32_t regsPerBlock;
	int32_t warpSize;
	int32_t maxThreadsPerBlock;
	int32_t multiProcessorCount;
	int32_t major;
	int32_t minor;
	int32_t unifiedAddressing;
	int32_t integrated;
	int32_t canMapHostMemory;
	int32_t pageableMemoryAccess;
	int32_t pageableMemoryAccessUsesHostPageTables;
} SparkGpuDeviceProperties;

typedef struct SparkGpuFunctionAttributes {
	int32_t maxThreadsPerBlock;
	int32_t numRegs;
	size_t sharedSizeBytes;
	size_t localSizeBytes;
	size_t constSizeBytes;
	int32_t maxDynamicSharedSizeBytes;
} SparkGpuFunctionAttributes;

#define SPARK_GPU_SUCCESS 0
#define SPARK_GPU_ERROR_INVALID_VALUE 1
#define SPARK_GPU_ERROR_MEMORY_ALLOCATION 2
#define SPARK_GPU_ERROR_INVALID_DEVICE 101
#define SPARK_GPU_ERROR_NOT_READY 600
#define SPARK_GPU_ERROR_NOT_SUPPORTED 801
#define SPARK_GPU_ERROR_UNKNOWN 999

#define SPARK_GPU_COPY_HOST_TO_HOST 0
#define SPARK_GPU_COPY_HOST_TO_DEVICE 1
#define SPARK_GPU_COPY_DEVICE_TO_HOST 2
#define SPARK_GPU_COPY_DEVICE_TO_DEVICE 3
#define SPARK_GPU_COPY_DEFAULT 4

#define SPARK_GPU_STREAM_NON_BLOCKING 1u
#define SPARK_GPU_EVENT_DISABLE_TIMING 2u
#define SPARK_GPU_HOST_ALLOC_DEFAULT 0u
#define SPARK_GPU_HOST_ALLOC_PORTABLE 1u
#define SPARK_GPU_HOST_ALLOC_MAPPED 2u
#define SPARK_GPU_HOST_REGISTER_DEFAULT 0u
#define SPARK_GPU_HOST_REGISTER_PORTABLE 1u
#define SPARK_GPU_HOST_REGISTER_MAPPED 2u
#define SPARK_GPU_HOST_REGISTER_READ_ONLY 8u
#define SPARK_GPU_MEM_ATTACH_GLOBAL 1u
#define SPARK_GPU_CAPTURE_STATUS_NONE 0
#define SPARK_GPU_CAPTURE_STATUS_ACTIVE 1
#define SPARK_GPU_CAPTURE_STATUS_INVALIDATED 2
#define SPARK_GPU_CAPTURE_MODE_GLOBAL 0
#define SPARK_GPU_CAPTURE_MODE_THREAD_LOCAL 1
#define SPARK_GPU_CAPTURE_MODE_RELAXED 2

#define SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS 88
#define SPARK_GPU_ATTRIBUTE_HOST_POINTER_FOR_REGISTERED_MEMORY 91
#define SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES 100
#define SPARK_GPU_FUNCTION_ATTRIBUTE_MAX_DYNAMIC_SHARED_BYTES 8
#define SPARK_GPU_FUNCTION_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT 9

SparkGpuError SparkGpuGetLastError(void);
SparkGpuError SparkGpuPeekAtLastError(void);
const char *SparkGpuGetErrorString(SparkGpuError error);

SparkGpuError SparkGpuGetDeviceCount(int32_t *count);
SparkGpuError SparkGpuGetDevice(int32_t *device);
SparkGpuError SparkGpuSetDevice(int32_t device);
SparkGpuError SparkGpuGetDeviceProperties(SparkGpuDeviceProperties *properties, int32_t device);
SparkGpuError SparkGpuDeviceGetAttribute(int32_t *value, SparkGpuDeviceAttribute attribute,
	int32_t device);
SparkGpuError SparkGpuDeviceGetStreamPriorityRange(int32_t *least_priority, int32_t *greatest_priority);
SparkGpuError SparkGpuDeviceSynchronize(void);
SparkGpuError SparkGpuMemGetInfo(size_t *free_bytes, size_t *total_bytes);

SparkGpuError SparkGpuMalloc(void **pointer, size_t bytes);
SparkGpuError SparkGpuMallocManaged(void **pointer, size_t bytes, uint32_t flags);
SparkGpuError SparkGpuMallocHost(void **pointer, size_t bytes);
SparkGpuError SparkGpuHostAlloc(void **pointer, size_t bytes, uint32_t flags);
SparkGpuError SparkGpuHostGetDevicePointer(void **device_pointer, void *host_pointer, uint32_t flags);
SparkGpuError SparkGpuHostRegister(void *host_pointer, size_t bytes, uint32_t flags);
SparkGpuError SparkGpuHostUnregister(void *host_pointer);
SparkGpuError SparkGpuFree(void *pointer);
SparkGpuError SparkGpuFreeHost(void *pointer);

SparkGpuError SparkGpuMemcpy(void *destination, const void *source, size_t bytes, SparkGpuCopyKind kind);
SparkGpuError SparkGpuMemcpyAsync(void *destination, const void *source, size_t bytes,
	SparkGpuCopyKind kind, SparkGpuStream stream);
SparkGpuError SparkGpuMemcpy2DAsync(void *destination, size_t destination_pitch, const void *source,
	size_t source_pitch, size_t width, size_t height, SparkGpuCopyKind kind, SparkGpuStream stream);
SparkGpuError SparkGpuMemset(void *destination, int32_t value, size_t bytes);
SparkGpuError SparkGpuMemsetAsync(void *destination, int32_t value, size_t bytes, SparkGpuStream stream);
SparkGpuError SparkGpuMemset2DAsync(void *destination, size_t pitch, int32_t value, size_t width,
	size_t height, SparkGpuStream stream);

SparkGpuError SparkGpuStreamCreateWithFlags(SparkGpuStream *stream, uint32_t flags);
SparkGpuError SparkGpuStreamCreateWithPriority(SparkGpuStream *stream, uint32_t flags, int32_t priority);
SparkGpuError SparkGpuStreamDestroy(SparkGpuStream stream);
SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream stream);
SparkGpuError SparkGpuStreamQuery(SparkGpuStream stream);
SparkGpuError SparkGpuStreamWaitEvent(SparkGpuStream stream, SparkGpuEvent event, uint32_t flags);
SparkGpuError SparkGpuStreamIsCapturing(SparkGpuStream stream, SparkGpuCaptureStatus *status);
SparkGpuError SparkGpuStreamBeginCapture(SparkGpuStream stream, SparkGpuCaptureMode mode);
SparkGpuError SparkGpuStreamEndCapture(SparkGpuStream stream, SparkGpuGraph *graph);
SparkGpuError SparkGpuLaunchHostFunc(SparkGpuStream stream, SparkGpuHostFunction function, void *context);

SparkGpuError SparkGpuEventCreate(SparkGpuEvent *event);
SparkGpuError SparkGpuEventCreateWithFlags(SparkGpuEvent *event, uint32_t flags);
SparkGpuError SparkGpuEventDestroy(SparkGpuEvent event);
SparkGpuError SparkGpuEventRecord(SparkGpuEvent event, SparkGpuStream stream);
SparkGpuError SparkGpuEventQuery(SparkGpuEvent event);
SparkGpuError SparkGpuEventSynchronize(SparkGpuEvent event);
SparkGpuError SparkGpuEventElapsedTime(float *milliseconds, SparkGpuEvent start, SparkGpuEvent stop);

SparkGpuError SparkGpuGraphInstantiate(SparkGpuGraphExec *exec, SparkGpuGraph graph, uint64_t flags);
SparkGpuError SparkGpuGraphUpload(SparkGpuGraphExec exec, SparkGpuStream stream);
SparkGpuError SparkGpuGraphLaunch(SparkGpuGraphExec exec, SparkGpuStream stream);
SparkGpuError SparkGpuGraphGetNodes(SparkGpuGraph graph, SparkGpuGraphNode *nodes, size_t *count);
SparkGpuError SparkGpuGraphExecDestroy(SparkGpuGraphExec exec);
SparkGpuError SparkGpuGraphDestroy(SparkGpuGraph graph);

SparkGpuError SparkGpuFuncSetAttribute(const void *function, SparkGpuFunctionAttribute attribute,
	int32_t value);
SparkGpuError SparkGpuFuncGetAttributes(SparkGpuFunctionAttributes *attributes, const void *function);
SparkGpuError SparkGpuOccupancyMaxActiveBlocksPerMultiprocessor(int32_t *blocks, const void *function,
	int32_t block_threads, size_t shared_bytes);

typedef struct SparkNvrmArgumentCapture {
	uint8_t *packed;
	const SparkDeviceParameter *layout;
	uint32_t count;
	uint32_t bytes;
	uint32_t captured;
	uint32_t dependent;
	uint32_t grid[3];
	uint32_t block[3];
	size_t shared;
	SparkGpuStream stream;
	SparkGpuError error;
} SparkNvrmArgumentCapture;

SparkNvrmArgumentCapture *SparkNvrmCaptureSet(SparkNvrmArgumentCapture *capture);
SparkGpuError SparkNvrmLaunchPointers(const void *function, const uint32_t grid[3],
	const uint32_t block[3], uint32_t dependent, size_t shared_bytes, SparkGpuStream stream,
	void **arguments);
SparkGpuError SparkNvrmGpuDefaultStream(SparkGpuStream *stream);
SparkGpuError SparkNvrmGpuRelease(void);
SparkGpuError SparkNvrmLaunchPacked(const void *function, const uint32_t grid[3], const uint32_t block[3],
	size_t shared_bytes, SparkGpuStream stream, const void *parameters,
	const SparkDeviceParameter *layout, uint32_t count, uint32_t bytes);
SparkGpuError SparkNvrmLaunchDependent(const void *function, const uint32_t grid[3],
	const uint32_t block[3], size_t shared_bytes, SparkGpuStream stream, const void *parameters,
	const SparkDeviceParameter *layout, uint32_t count, uint32_t bytes);
SparkGpuError SparkNvrmLaunchCluster(const void *function, const uint32_t grid[3],
	const uint32_t block[3], uint32_t cluster, uint32_t dependent, size_t shared_bytes,
	SparkGpuStream stream, const void *parameters, const SparkDeviceParameter *layout,
	uint32_t count, uint32_t bytes);
SparkGpuError SparkNvrmLaunchEmbedded(const void *bundle_key, const uint8_t *cubin, uint64_t cubin_bytes,
	const char *manifest, uint64_t manifest_bytes, const char *const *names, uint32_t kernel_count,
	uint32_t kernel_index, const uint32_t grid[3], const uint32_t block[3], uint32_t dependent,
	size_t shared_bytes, SparkGpuStream stream, const void *parameters,
	const SparkDeviceParameter *layout, uint32_t count, uint32_t bytes);
SparkGpuError SparkNvrmSharedMemoryOptIn(const void *function, uint32_t shared_bytes);
SparkStatus SparkNvrmVideoMemoryInfo(uint64_t *free_bytes, uint64_t *total_bytes);

#ifdef __cplusplus
}
#endif

#endif
