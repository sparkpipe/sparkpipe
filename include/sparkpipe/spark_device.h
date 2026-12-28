#ifndef SPARKPIPE_SPARK_DEVICE_H
#define SPARKPIPE_SPARK_DEVICE_H

#include <stdint.h>
#include <stdalign.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t SparkDeviceAddress;
typedef uint64_t SparkDeviceMemoryHandle;
typedef uint64_t SparkDeviceInstance;

typedef enum SparkDeviceSpace {
	SPARK_DEVICE_SPACE_DEVICE_PRIVATE = 1, SPARK_DEVICE_SPACE_SHARED_COHERENT = 2,
	SPARK_DEVICE_SPACE_HOST_PINNED = 3, SPARK_DEVICE_SPACE_HOST_PAGEABLE = 4, SPARK_DEVICE_SPACE_FILE_BACKED = 5
} SparkDeviceSpace;

typedef enum SparkDeviceAddressKind {
	SPARK_DEVICE_ADDRESS_OUTSIDE = 0, SPARK_DEVICE_ADDRESS_BUFFER = 1,
	SPARK_DEVICE_ADDRESS_MAPPED = 2, SPARK_DEVICE_ADDRESS_UNKNOWN = 3
} SparkDeviceAddressKind;

#define SPARK_DEVICE_ACCESS_HOST_READ 1u
#define SPARK_DEVICE_ACCESS_HOST_WRITE 2u
#define SPARK_DEVICE_ACCESS_DEVICE_READ 4u
#define SPARK_DEVICE_ACCESS_DEVICE_WRITE 8u

#define SPARK_DEVICE_PROPERTY_UNIFIED_MEMORY 1u
#define SPARK_DEVICE_PROPERTY_SHARED_ADDRESS 2u
#define SPARK_DEVICE_PROPERTY_KERNEL_LIBRARIES 4u
#define SPARK_DEVICE_PROPERTY_PARAMETER_BLOCKS 8u
#define SPARK_DEVICE_PROPERTY_PROGRAMS 16u
#define SPARK_DEVICE_PROPERTY_CLUSTERS 32u
#define SPARK_DEVICE_PROPERTY_TENSOR_MAPS 64u
#define SPARK_DEVICE_PROPERTY_HOST_MEMORY_SHARE 128u
#define SPARK_DEVICE_PROPERTY_NO_PAGE_FALLBACK 256u

#define SPARK_DEVICE_WAIT_FOREVER UINT64_MAX

#define SPARK_DEVICE_GRANULARITY_MINIMUM 0u
#define SPARK_DEVICE_GRANULARITY_RECOMMENDED 1u

#define SPARK_DEVICE_BIND_READ 1u
#define SPARK_DEVICE_BIND_WRITE 2u
#define SPARK_DEVICE_MAX_BINDINGS 30u
#define SPARK_DEVICE_KERNEL_NAME_LIMIT 64u
#define SPARK_DEVICE_ERROR_TEXT_BYTES 256u

#define SPARK_DEVICE_PROGRAM_MAX_PATCHES 64u
#define SPARK_DEVICE_PROGRAM_TARGET_ARGUMENT 1u
#define SPARK_DEVICE_PROGRAM_TARGET_CONSTANT 2u
#define SPARK_DEVICE_PROGRAM_TARGET_GRID_X 3u
#define SPARK_DEVICE_PROGRAM_TARGET_GRID_Y 4u
#define SPARK_DEVICE_PROGRAM_TARGET_GRID_Z 5u

#define SPARK_DEVICE_TENSOR_MAP_BYTES 128u
#define SPARK_DEVICE_TENSOR_MAP_RANK_MAX 3u
#define SPARK_DEVICE_TENSOR_MAP_BOX_MAX 256u
#define SPARK_DEVICE_TENSOR_MAP_BATCH_MAX 4096u

typedef struct SparkDeviceBuffer {
	void *host;
	SparkDeviceAddress device;
	uint64_t bytes;
	uint64_t handle;
	SparkDeviceSpace space;
	uint32_t access;
} SparkDeviceBuffer;

typedef struct SparkDeviceRange {
	const SparkDeviceBuffer *buffer;
	uint64_t offset;
} SparkDeviceRange;

typedef struct SparkDeviceQueue SparkDeviceQueue;
typedef struct SparkDeviceEvent SparkDeviceEvent;
typedef struct SparkDeviceLibrary SparkDeviceLibrary;
typedef struct SparkDeviceKernel SparkDeviceKernel;
typedef struct SparkDeviceProgram SparkDeviceProgram;
typedef void (*SparkDeviceHostFunction)(void *context);

typedef struct SparkDeviceTransform {
	int64_t multiply;
	int64_t add;
	uint64_t divide;
	int64_t scale;
	int64_t offset;
} SparkDeviceTransform;

typedef struct SparkDevicePatch {
	uint32_t value;
	uint32_t target;
	uint32_t argument;
	uint32_t offset;
	uint32_t bytes;
	SparkDeviceTransform transform;
} SparkDevicePatch;

typedef struct SparkDeviceProgramInfo {
	uint32_t nodes;
	uint32_t kernels;
	uint32_t values;
	uint32_t places;
	uint64_t digest;
} SparkDeviceProgramInfo;

typedef struct SparkDeviceGrid {
	uint32_t x;
	uint32_t y;
	uint32_t z;
} SparkDeviceGrid;

typedef struct SparkDeviceBinding {
	SparkDeviceRange range;
	uint64_t bytes;
	uint32_t access;
} SparkDeviceBinding;

typedef struct SparkDeviceLaunch {
	SparkDeviceGrid groups;
	SparkDeviceGrid threads;
	uint32_t shared_bytes;
	uint32_t constant_bytes;
	const void *constants;
	const SparkDeviceBinding *bindings;
	uint32_t binding_count;
	SparkDeviceGrid cluster;
	uint32_t dependent;
} SparkDeviceLaunch;

typedef struct SparkDeviceParameter {
	uint32_t offset;
	uint32_t bytes;
	uint32_t align;
} SparkDeviceParameter;

typedef struct SparkDeviceKernelInfo {
	uint32_t max_threads;
	uint32_t simd_width;
	uint32_t static_shared_bytes;
	uint32_t parameter_count;
	uint32_t parameter_bytes;
	const SparkDeviceParameter *parameters;
} SparkDeviceKernelInfo;

typedef struct SparkDeviceProperties {
	char backend[16];
	char target[64];
	char name[64];
	uint64_t memory_budget_bytes;
	uint64_t max_buffer_bytes;
	uint32_t page_bytes;
	uint32_t compute_units;
	uint32_t simd_width;
	uint32_t properties;
	uint32_t max_group_threads;
	uint32_t max_shared_bytes;
	uint32_t max_constant_bytes;
} SparkDeviceProperties;

typedef struct SparkDeviceConfiguration {
	uint32_t ordinal;
	uint64_t memory_budget_bytes;
} SparkDeviceConfiguration;

#define SPARK_DEVICE_TENSOR_MAP_ALIGN alignas(64)

typedef struct SparkDeviceTensorMap {
	SPARK_DEVICE_TENSOR_MAP_ALIGN uint64_t words[SPARK_DEVICE_TENSOR_MAP_BYTES / 8u];
} SparkDeviceTensorMap;

typedef struct SparkDeviceTensorMapRequest {
	SparkDeviceAddress address;
	uint32_t rank;
	uint32_t swizzle_bytes;
	uint64_t dimension[SPARK_DEVICE_TENSOR_MAP_RANK_MAX];
	uint64_t stride_bytes[SPARK_DEVICE_TENSOR_MAP_RANK_MAX - 1u];
	uint32_t box[SPARK_DEVICE_TENSOR_MAP_RANK_MAX];
	uint32_t element_stride[SPARK_DEVICE_TENSOR_MAP_RANK_MAX];
} SparkDeviceTensorMapRequest;

typedef struct SparkDeviceError {
	SparkStatus status;
	int32_t backend_code;
	char operation[32];
	char owner[48];
	char text[SPARK_DEVICE_ERROR_TEXT_BYTES];
} SparkDeviceError;

SparkStatus SparkDeviceInitialize(const SparkDeviceConfiguration *configuration);
SparkStatus SparkDeviceShutdown(void);
const SparkDeviceProperties *SparkDeviceGetProperties(void);
const SparkDeviceError *SparkDeviceLastError(void);
uint32_t SparkDeviceFaulted(void);
SparkStatus SparkDeviceSynchronize(uint64_t timeout_ns);
SparkStatus SparkDeviceThreadInstance(SparkDeviceInstance *instance);
SparkStatus SparkDeviceThreadBind(SparkDeviceInstance instance);

SparkStatus SparkDeviceAllocate(SparkDeviceBuffer *buffer, SparkDeviceSpace space, uint64_t bytes, const char *owner);
SparkStatus SparkDeviceRegister(SparkDeviceBuffer *buffer, void *host, uint64_t bytes, uint32_t access,
    const char *owner);
typedef struct SparkDeviceAdoptSpec {
	SparkDeviceAddress device;
	void *host;
	uint64_t bytes;
	SparkDeviceSpace space;
	const char *owner;
} SparkDeviceAdoptSpec;

typedef struct SparkDeviceFileMapSpec {
	int32_t fd;
	uint64_t offset;
	uint64_t bytes;
	uint64_t segment_stride;
	const char *owner;
} SparkDeviceFileMapSpec;

static inline SparkDeviceAdoptSpec SparkDeviceMakeAdoptSpec(
	SparkDeviceAddress device, void *host, uint64_t bytes, SparkDeviceSpace space, const char *owner)
{
	SparkDeviceAdoptSpec spec;
	spec.device = device;
	spec.host = host;
	spec.bytes = bytes;
	spec.space = space;
	spec.owner = owner;
	return spec;
}

static inline SparkDeviceFileMapSpec SparkDeviceMakeFileMapSpec(
	int32_t fd, uint64_t offset, uint64_t bytes, uint64_t segment_stride, const char *owner)
{
	SparkDeviceFileMapSpec spec;
	spec.fd = fd;
	spec.offset = offset;
	spec.bytes = bytes;
	spec.segment_stride = segment_stride;
	spec.owner = owner;
	return spec;
}

SparkStatus SparkDeviceAdoptRange(SparkDeviceBuffer *buffer, SparkDeviceAdoptSpec spec);
SparkStatus SparkDeviceMapFile(SparkDeviceBuffer *buffer, int32_t fd, uint64_t offset, uint64_t bytes,
	const char *owner);
SparkStatus SparkDeviceMapRange(SparkDeviceBuffer *buffer, SparkDeviceFileMapSpec spec);

#define SparkDeviceAdopt(buffer, device, host, bytes, space, owner) \
	SparkDeviceAdoptRange((buffer), SparkDeviceMakeAdoptSpec((device), (host), (bytes), (space), (owner)))
#define SparkDeviceMapFileSegments(buffer, fd, offset, bytes, segment_stride, owner) \
	SparkDeviceMapRange((buffer), SparkDeviceMakeFileMapSpec((fd), (offset), (bytes), (segment_stride), (owner)))
SparkStatus SparkDeviceFree(SparkDeviceBuffer *buffer);
SparkStatus SparkDeviceResolve(SparkDeviceAddress address, uint64_t bytes, SparkDeviceRange *range);
SparkDeviceAddressKind SparkDeviceAddressLookup(SparkDeviceAddress address, uint64_t bytes);
SparkStatus SparkDeviceAddressOf(SparkDeviceRange range, uint64_t bytes, SparkDeviceAddress *address);
SparkStatus SparkDeviceHostOf(SparkDeviceRange range, uint64_t bytes, void **host);
uint32_t SparkDeviceSegmented(SparkDeviceRange range);

SparkStatus SparkDeviceMemoryGranularity(uint32_t granularity, uint64_t *bytes);
SparkStatus SparkDeviceMemoryCreate(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner);
SparkStatus SparkDeviceMemoryCreateHost(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner);
SparkStatus SparkDeviceMemoryRelease(SparkDeviceMemoryHandle memory);
SparkStatus SparkDeviceMemoryExport(SparkDeviceMemoryHandle memory, int32_t *fd);
SparkStatus SparkDeviceMemoryImport(SparkDeviceMemoryHandle *memory, int32_t fd, const char *owner);
SparkStatus SparkDeviceAddressReserve(SparkDeviceAddress *address, uint64_t bytes, const char *owner);
SparkStatus SparkDeviceAddressRelease(SparkDeviceAddress address, uint64_t bytes);
SparkStatus SparkDeviceMemoryMap(SparkDeviceAddress address, uint64_t bytes, SparkDeviceMemoryHandle memory,
    uint64_t offset, uint32_t access);
SparkStatus SparkDeviceMemoryUnmap(SparkDeviceAddress address, uint64_t bytes);

SparkStatus SparkDeviceCopy(SparkDeviceQueue *queue, SparkDeviceRange destination, SparkDeviceRange source,
    uint64_t bytes);
SparkStatus SparkDeviceCopyAddresses(SparkDeviceQueue *queue, SparkDeviceAddress destination, SparkDeviceAddress source,
    uint64_t bytes);
SparkStatus SparkDeviceFill(SparkDeviceQueue *queue, SparkDeviceRange destination, uint8_t value, uint64_t bytes);
SparkStatus SparkDeviceCopySync(SparkDeviceRange destination, SparkDeviceRange source, uint64_t bytes);

SparkStatus SparkDeviceQueueCreate(SparkDeviceQueue **queue, const char *owner);
SparkStatus SparkDeviceQueueAdopt(SparkDeviceQueue **queue, void *native, const char *owner);
SparkStatus SparkDeviceQueueDestroy(SparkDeviceQueue *queue);
SparkStatus SparkDeviceQueueQuery(SparkDeviceQueue *queue);
SparkStatus SparkDeviceQueueCapture(SparkDeviceQueue *queue, uint32_t capturing);
SparkStatus SparkDeviceQueueWait(SparkDeviceQueue *queue, uint64_t timeout_ns);
SparkStatus SparkDeviceQueueHostCallback(SparkDeviceQueue *queue, SparkDeviceHostFunction function, void *context);

SparkStatus SparkDeviceEventCreate(SparkDeviceEvent **event);
SparkStatus SparkDeviceEventDestroy(SparkDeviceEvent *event);
SparkStatus SparkDeviceEventRecord(SparkDeviceEvent *event, SparkDeviceQueue *queue);
SparkStatus SparkDeviceQueueWaitEvent(SparkDeviceQueue *queue, SparkDeviceEvent *event);
SparkStatus SparkDeviceEventQuery(SparkDeviceEvent *event);
SparkStatus SparkDeviceEventWait(SparkDeviceEvent *event, uint64_t timeout_ns);
SparkStatus SparkDeviceEventElapsed(SparkDeviceEvent *start, SparkDeviceEvent *stop, uint64_t *nanoseconds);

SparkStatus SparkDeviceLibraryLoad(SparkDeviceLibrary **library, const char *path, const char *owner);
SparkStatus SparkDeviceLibraryUnload(SparkDeviceLibrary *library);
SparkStatus SparkDeviceKernelCreate(SparkDeviceKernel **kernel, SparkDeviceLibrary *library, const char *name);
SparkStatus SparkDeviceKernelDestroy(SparkDeviceKernel *kernel);
SparkStatus SparkDeviceKernelGetInfo(const SparkDeviceKernel *kernel, SparkDeviceKernelInfo *info);
SparkStatus SparkDeviceKernelLaunch(SparkDeviceQueue *queue, const SparkDeviceKernel *kernel,
    const SparkDeviceLaunch *launch);

SparkStatus SparkDeviceProgramRecord(SparkDeviceQueue *queue, const char *name);
SparkStatus SparkDeviceProgramPatch(SparkDeviceQueue *queue, const SparkDevicePatch *patch);
SparkStatus SparkDeviceProgramFinish(SparkDeviceQueue *queue, SparkDeviceProgram **program);
SparkStatus SparkDeviceProgramRun(SparkDeviceProgram *program, SparkDeviceQueue *queue, const uint64_t *values,
    uint32_t count);
SparkStatus SparkDeviceProgramGetInfo(const SparkDeviceProgram *program, SparkDeviceProgramInfo *info);
SparkStatus SparkDeviceProgramDestroy(SparkDeviceProgram *program);
uint64_t SparkDeviceTransformApply(const SparkDeviceTransform *transform, uint64_t value, uint32_t *fits);
SparkStatus SparkDeviceTensorMapEncode(const SparkDeviceTensorMapRequest *requests, uint32_t count,
    SparkDeviceTensorMap *maps, const char *owner);

#ifdef __cplusplus
}
#endif

#endif
