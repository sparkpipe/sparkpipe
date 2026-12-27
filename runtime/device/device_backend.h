#ifndef SPARKPIPE_DEVICE_BACKEND_H
#define SPARKPIPE_DEVICE_BACKEND_H

#include <pthread.h>
#include <stdint.h>

#include "sparkpipe/spark_device.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_DEVICE_STAMPS 8u
#define SPARK_DEVICE_OWNER_BYTES 48u

typedef enum SparkDeviceDirection {
	SPARK_DEVICE_HOST_TO_HOST = 1,
	SPARK_DEVICE_HOST_TO_DEVICE = 2,
	SPARK_DEVICE_DEVICE_TO_HOST = 3,
	SPARK_DEVICE_DEVICE_TO_DEVICE = 4
} SparkDeviceDirection;

typedef struct SparkDeviceStamp {
	uint64_t queue_id;
	uint64_t sequence;
} SparkDeviceStamp;

typedef struct SparkDeviceAllocation {
	SparkDeviceBuffer view;
	SparkDeviceAddress device;
	void *host;
	uint64_t bytes;
	SparkDeviceSpace space;
	uint32_t access;
	uint32_t registered;
	uint32_t programs;
	uint64_t segment_stride;
	void *backend;
	SparkDeviceStamp stamps[SPARK_DEVICE_STAMPS];
	char owner[SPARK_DEVICE_OWNER_BYTES];
} SparkDeviceAllocation;

struct SparkDeviceQueue {
	uint64_t id;
	uint64_t submitted;
	uint32_t borrows;
	uint32_t waiters;
	void *backend;
	SparkDeviceProgram *recording;
	SparkDeviceQueue *next;
	char owner[SPARK_DEVICE_OWNER_BYTES];
};

typedef enum SparkDeviceNodeKind {
	SPARK_DEVICE_NODE_COPY = 1,
	SPARK_DEVICE_NODE_FILL = 2,
	SPARK_DEVICE_NODE_LAUNCH = 3,
	SPARK_DEVICE_NODE_HOST = 4,
	SPARK_DEVICE_NODE_RECORD = 5,
	SPARK_DEVICE_NODE_AWAIT = 6
} SparkDeviceNodeKind;

typedef struct SparkDeviceNode {
	SparkDeviceNodeKind kind;
	SparkDeviceBuffer buffers[2];
	uint64_t offsets[2];
	uint64_t bytes;
	uint8_t value;
	const SparkDeviceKernel *kernel;
	SparkDeviceLaunch launch;
	SparkDeviceBuffer *binding_buffers;
	SparkDeviceHostFunction function;
	void *context;
	SparkDeviceEvent *event;
} SparkDeviceNode;

typedef struct SparkDevicePlace {
	uint32_t node;
	uint32_t value;
	uint32_t target;
	uint32_t argument;
	uint32_t offset;
	uint32_t bytes;
	SparkDeviceTransform transform;
	void *backend;
} SparkDevicePlace;

struct SparkDeviceProgram {
	uint64_t id;
	uint64_t queue_id;
	uint32_t native;
	uint32_t compiled;
	uint32_t finished;
	pthread_t thread;
	uint32_t broken;
	uint32_t kernels;
	uint32_t values;
	uint32_t native_nodes;
	SparkDeviceNode *nodes;
	uint32_t node_count;
	uint32_t node_capacity;
	uint32_t *records;
	uint32_t record_count;
	uint32_t record_capacity;
	SparkDevicePlace *places;
	uint32_t place_count;
	uint32_t place_capacity;
	uint32_t scratch_bytes;
	uint64_t digest;
	void *backend;
	SparkDeviceProgram *next;
	SparkDeviceStamp stamps[SPARK_DEVICE_STAMPS];
	char name[SPARK_DEVICE_OWNER_BYTES];
};

struct SparkDeviceEvent {
	uint64_t id;
	uint64_t queue_id;
	uint64_t sequence;
	uint32_t recorded;
	uint32_t programs;
	uint32_t waiters;
	void *backend;
	SparkDeviceStamp stamps[SPARK_DEVICE_STAMPS];
};

struct SparkDeviceLibrary {
	uint64_t id;
	uint32_t kernels;
	void *backend;
	SparkDeviceLibrary *next;
	char owner[SPARK_DEVICE_OWNER_BYTES];
};

struct SparkDeviceKernel {
	uint64_t id;
	SparkDeviceLibrary *library;
	uint32_t programs;
	SparkDeviceKernelInfo info;
	void *backend;
	SparkDeviceKernel *next;
	SparkDeviceStamp stamps[SPARK_DEVICE_STAMPS];
	char name[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u];
};

#define SparkDeviceBackendMemoryCreateHost SparkBackendMemCreateHost
#define SparkDeviceBackendQueueNeedsDrain SparkBackendQueueDrain
#define SparkDeviceBackendQueueHostCallback SparkBackendQueueCallback
#define SparkDeviceBackendQueueWaitEvent SparkBackendQueueWaitEvt
#define SparkDeviceBackendKernelShortName SparkBackendKernelShort
#define SparkDeviceBackendProgramLowersCopies SparkBackendProgCopies
#define SparkDeviceBackendTensorMapOnDevice SparkBackendTmapOnDev
#define SparkDeviceBackendTensorMapEncode SparkBackendTmapEncode

typedef struct SparkBackendCopySpec {
	SparkDeviceDirection direction;
	const SparkDeviceAllocation *destination;
	uint64_t destination_offset;
	const SparkDeviceAllocation *source;
	uint64_t source_offset;
	uint64_t bytes;
} SparkBackendCopySpec;

SparkStatus SparkDeviceRecordError(SparkStatus, const char *, const char *, int32_t, const char *);
SparkStatus SparkDeviceBackendInitialize(const SparkDeviceConfiguration *, SparkDeviceProperties *);
SparkStatus SparkDeviceBackendShutdown(void);
SparkStatus SparkDeviceBackendThreadInstance(SparkDeviceInstance *);
SparkStatus SparkDeviceBackendThreadBind(SparkDeviceInstance);
SparkStatus SparkDeviceBackendAllocate(SparkDeviceAllocation *);
SparkStatus SparkDeviceBackendRegister(SparkDeviceAllocation *, void *);
SparkStatus SparkDeviceBackendAdopt(SparkDeviceAllocation *);
SparkStatus SparkDeviceBackendMapFile(SparkDeviceAllocation *, int32_t, uint64_t);
void SparkDeviceBackendRelease(SparkDeviceAllocation *);
SparkStatus SparkDeviceBackendMemoryGranularity(uint32_t, uint64_t *);
SparkStatus SparkDeviceBackendMemoryCreate(SparkDeviceMemoryHandle *, uint64_t, const char *);
SparkStatus SparkBackendMemCreateHost(SparkDeviceMemoryHandle *, uint64_t, const char *);
SparkStatus SparkDeviceBackendMemoryRelease(SparkDeviceMemoryHandle);
SparkStatus SparkDeviceBackendMemoryExport(SparkDeviceMemoryHandle, int32_t *);
SparkStatus SparkDeviceBackendMemoryImport(SparkDeviceMemoryHandle *, int32_t, const char *);
SparkStatus SparkDeviceBackendAddressReserve(SparkDeviceAddress *, uint64_t, const char *);
SparkStatus SparkDeviceBackendAddressRelease(SparkDeviceAddress, uint64_t);
SparkStatus SparkDeviceBackendMemoryMap(SparkDeviceAddress, uint64_t, SparkDeviceMemoryHandle, uint64_t, uint32_t);
SparkStatus SparkDeviceBackendMemoryUnmap(SparkDeviceAddress, uint64_t);
uint32_t SparkDeviceBackendAddressMapped(SparkDeviceAddress, uint64_t, uint32_t);
uint32_t SparkDeviceBackendAddressOwned(SparkDeviceAddress, uint64_t);
#if __has_include("nvrm_release.h")
SparkStatus SparkDeviceBackendCopyMapped(SparkDeviceQueue *, const SparkDeviceAllocation *, uint64_t,
	const SparkDeviceAllocation *, uint64_t, uint64_t);
SparkStatus SparkDeviceBackendCopy(SparkDeviceQueue *, SparkDeviceDirection, const SparkDeviceAllocation *,
	uint64_t, const SparkDeviceAllocation *, uint64_t, uint64_t);
#else
SparkStatus SparkBackendCopyMap(SparkDeviceQueue *, const SparkBackendCopySpec *);
SparkStatus SparkBackendCopy(SparkDeviceQueue *, const SparkBackendCopySpec *);
#define SparkDeviceBackendCopyMapped(q, d, da, s, sa, n) \
	SparkBackendCopyMap((q), &(const SparkBackendCopySpec){SPARK_DEVICE_DEVICE_TO_DEVICE, (d), (da), (s), (sa), (n)})
#define SparkDeviceBackendCopy(q, dir, d, doff, s, soff, n) \
	SparkBackendCopy((q), &(const SparkBackendCopySpec){(dir), (d), (doff), (s), (soff), (n)})
#endif
SparkStatus SparkDeviceBackendFill(SparkDeviceQueue *, const SparkDeviceAllocation *, uint64_t, uint8_t, uint64_t);
SparkStatus SparkDeviceBackendQueueCreate(SparkDeviceQueue *);
SparkStatus SparkDeviceBackendQueueAdopt(SparkDeviceQueue *, void *);
void SparkDeviceBackendQueueDestroy(SparkDeviceQueue *);
SparkStatus SparkDeviceBackendQueueWait(SparkDeviceQueue *, uint64_t, uint64_t);
uint32_t SparkBackendQueueDrain(SparkDeviceQueue *, uint64_t *);
uint64_t SparkDeviceBackendQueueCompleted(SparkDeviceQueue *);
SparkStatus SparkDeviceBackendQueueCapture(SparkDeviceQueue *, uint32_t);
SparkStatus SparkBackendQueueCallback(SparkDeviceQueue *, SparkDeviceHostFunction, void *);
SparkStatus SparkDeviceBackendEventCreate(SparkDeviceEvent *);
void SparkDeviceBackendEventDestroy(SparkDeviceEvent *);
SparkStatus SparkDeviceBackendEventRecord(SparkDeviceEvent *, SparkDeviceQueue *);
SparkStatus SparkBackendQueueWaitEvt(SparkDeviceQueue *, SparkDeviceEvent *);
SparkStatus SparkDeviceBackendEventWait(SparkDeviceEvent *, uint64_t);
SparkStatus SparkDeviceBackendEventElapsed(SparkDeviceEvent *, SparkDeviceEvent *, uint64_t *);
SparkStatus SparkDeviceBackendLibraryLoad(SparkDeviceLibrary *, const char *);
void SparkDeviceBackendLibraryUnload(SparkDeviceLibrary *);
SparkStatus SparkDeviceBackendKernelCreate(SparkDeviceKernel *, const char *);
SparkStatus SparkBackendKernelShort(SparkDeviceLibrary *, const char *, char[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u]);
void SparkDeviceBackendKernelDestroy(SparkDeviceKernel *);
SparkStatus SparkDeviceBackendKernelLaunch(SparkDeviceQueue *, const SparkDeviceKernel *,
	const SparkDeviceLaunch *, SparkDeviceAllocation *const *);
uint32_t SparkDeviceBackendProgramNative(void);
SparkStatus SparkDeviceBackendProgramReplay(SparkDeviceQueue *);
SparkStatus SparkDeviceBackendProgramBegin(SparkDeviceQueue *, SparkDeviceProgram *);
SparkStatus SparkDeviceBackendProgramPatch(SparkDeviceQueue *, SparkDeviceProgram *, SparkDevicePlace *);
SparkStatus SparkDeviceBackendProgramEnd(SparkDeviceQueue *, SparkDeviceProgram *);
SparkStatus SparkDeviceBackendProgramCompile(SparkDeviceQueue *, SparkDeviceProgram *);
uint32_t SparkBackendProgCopies(void);
#define SPARK_DEVICE_PROGRAM_OP_COPY 0u
#define SPARK_DEVICE_PROGRAM_OP_FILL 1u
SparkDeviceKernel *SparkDeviceProgramOpHold(uint32_t, const char **);
void SparkDeviceProgramOpRelease(SparkDeviceKernel *);
SparkStatus SparkDeviceBackendProgramRun(SparkDeviceProgram *, SparkDeviceQueue *, const uint64_t *);
void SparkDeviceBackendProgramRelease(SparkDeviceProgram *);
SparkStatus SparkDeviceProgramAppend(SparkDeviceProgram *, const SparkDeviceNode *, const char *);
SparkDeviceRange SparkDeviceNodeRange(const SparkDeviceNode *, uint32_t);
SparkStatus SparkDeviceProgramPlace(SparkDeviceProgram *, const SparkDevicePatch *, SparkDevicePlace *, const char *);
uint64_t SparkDeviceProgramDigest(const SparkDeviceProgram *);
void SparkDeviceProgramFree(SparkDeviceProgram *);
SparkStatus SparkDeviceProgramValues(const SparkDeviceProgram *, const uint64_t *, uint64_t *, const char *);
SparkStatus SparkDeviceProgramReplay(SparkDeviceProgram *, SparkDeviceQueue *, const uint64_t *);
uint32_t SparkBackendTmapOnDev(void);
SparkStatus SparkBackendTmapEncode(const SparkDeviceTensorMapRequest *, uint32_t, SparkDeviceTensorMap *, const char *);
void SparkDeviceProgramPatchLaunch(const SparkDeviceProgram *, uint32_t, const uint64_t *,
	SparkDeviceLaunch *, uint8_t *);

#ifdef __cplusplus
}
#endif

#endif
