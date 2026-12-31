#ifndef SPARKPIPE_RUNTIME_DEVICE_NVRM_NVRM_GPU_H
#define SPARKPIPE_RUNTIME_DEVICE_NVRM_NVRM_GPU_H

#include <stdint.h>

#include "sparkpipe/spark_status.h"
#include "runtime/device/nvrm/nvrm_rm.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_NVRM_PAGE_BYTES 4096u
#define SPARK_NVRM_HUGE_PAGE_BYTES (2u << 20)
#define SPARK_NVRM_BIG_PAGE_BYTES (64u << 10)
#define SPARK_NVRM_HUGE_OBJECT_LIMIT (4ull << 30)
#define SPARK_NVRM_MODULE_PARAMETERS "/proc/driver/nvidia/params"
#define SPARK_NVRM_CHANNEL_ENTRIES 8192u
#define SPARK_NVRM_PUSH_BYTES (2u << 20)
#define SPARK_NVRM_LOCAL_RETIRED 16u
#define SPARK_NVRM_WAIT_TIMEOUT_NS 10000000000ull
#define SPARK_NVRM_MARK_BYTES 32u
#define SPARK_NVRM_MARK_TIME_OFFSET 16u
#define SPARK_NVRM_HUGE_WAIT_NS 60000000000ull
#define SPARK_NVRM_HUGE_POLL_NS 10000000ull
#define SPARK_NVRM_CUBIN_BANK_MAX_BYTES 65536u
#define SPARK_NVRM_SLOT_RING_BYTES (16u << 20)

typedef struct SparkNvrmHugeSource {
	const char *buddyinfo;
	const char *min_free_kbytes;
	uint64_t page_bytes;
	uint64_t wait_ns;
	uint64_t poll_ns;
	uint32_t pull;
} SparkNvrmHugeSource;

typedef enum SparkNvrmMemoryKind {
	SPARK_NVRM_MEMORY_HOST = 1,
	SPARK_NVRM_MEMORY_SYSTEM = 2,
	SPARK_NVRM_MEMORY_SYSTEM_UNCACHED = 3,
	SPARK_NVRM_MEMORY_USER = 4,
	SPARK_NVRM_MEMORY_USER_READ_ONLY = 5,
	SPARK_NVRM_MEMORY_VIDEO = 6,
	SPARK_NVRM_MEMORY_SYSTEM_WRITE_BACK = 7,
	SPARK_NVRM_MEMORY_VIDEO_MAPPED = 8
} SparkNvrmMemoryKind;

typedef enum SparkNvrmEngine {
	SPARK_NVRM_ENGINE_NONE = 0,
	SPARK_NVRM_ENGINE_HOST = 1,
	SPARK_NVRM_ENGINE_COMPUTE = 2,
	SPARK_NVRM_ENGINE_COPY = 3
} SparkNvrmEngine;

typedef struct SparkNvrmRange {
	uint64_t base;
	uint64_t bytes;
} SparkNvrmRange;

#define SPARK_NVRM_KEEP_OUTS 3u

typedef struct SparkNvrmKeepOut {
	uint64_t base;
	uint64_t bytes;
	uint32_t reserved;
	const char *name;
} SparkNvrmKeepOut;

typedef struct SparkNvrmSegment {
	uint64_t start;
	uint64_t end;
	uint64_t value;
	SparkNvrmEngine engine;
} SparkNvrmSegment;

typedef struct SparkNvrmMemory {
	SparkNvrmMemoryKind kind;
	uint32_t handle;
	uint64_t address;
	uint8_t *cpu;
	uint64_t bytes;
	uint32_t page_bytes;
	uint32_t host_mapped;
	uint32_t dma_mapped;
	uint32_t uvm_range;
	uint32_t virtual_reserved;
	uint32_t identity;
	int32_t map_fd;
} SparkNvrmMemory;

#define SPARK_NVRM_SEMAPHORE_METHOD_WORDS 6u
#define SPARK_NVRM_SEMAPHORE_PAYLOAD_WORD 3u
#define SPARK_NVRM_WAIT_IDLE_WORDS 2u
#define SPARK_NVRM_SEGMENT_WORDS_MAX ((1u << 21) - 1u)

typedef enum SparkNvrmSemaphoreOperation {
	SPARK_NVRM_SEMAPHORE_ACQUIRE = 1,
	SPARK_NVRM_SEMAPHORE_RELEASE = 2,
	SPARK_NVRM_SEMAPHORE_RELEASE_TIME = 3,
	SPARK_NVRM_SEMAPHORE_MAX = 4
} SparkNvrmSemaphoreOperation;

typedef struct SparkNvrmChannel {
	uint32_t handle;
	uint32_t group;
	uint32_t compute_object;
	uint32_t copy_object;
	uint32_t token;
	uint32_t entries;
	uint64_t put;
	SparkNvrmMemory control;
	SparkNvrmMemory notifier;
	SparkNvrmMemory push;
	uint64_t push_used;
	uint64_t push_submitted;
	SparkNvrmMemory fence;
	uint64_t fence_value;
	uint32_t segment_fenced;
	SparkNvrmEngine last_engine;
	uint32_t latch;
	uint32_t latch_run;
	uint64_t after_address;
	uint64_t after_value;
	uint64_t uvm_base;
	uint32_t uvm_registered;
	uint64_t local_address;
	uint32_t segment_head;
	uint32_t segment_count;
	SparkNvrmSegment segments[SPARK_NVRM_CHANNEL_ENTRIES];
} SparkNvrmChannel;

typedef struct SparkNvrmFault {
	uint32_t code;
	uint32_t engine;
	uint32_t located;
	uint64_t address;
	char kind[32];
} SparkNvrmFault;

typedef struct SparkNvrmGpu {
	SparkNvrmRm rm;
	int32_t device_fd;
	int32_t uvm_mm_fd;
	int32_t usermode_fd;
	uint32_t minor;
	uint32_t gpu_id;
	uint32_t instance;
	uint32_t integrated;
	uint32_t device;
	uint32_t subdevice;
	uint32_t vaspace;
	uint32_t channel_group;
	uint32_t channel_group_scheduled;
	uint32_t context_share;
	uint32_t copy_group;
	uint32_t copy_group_scheduled;
	uint32_t copy_share;
	uint32_t copy_engine;
	SparkNvrmChannel copy;
	uint32_t usermode;
	volatile uint32_t *usermode_page;
	uint8_t uuid[16];
	uint32_t compute_class;
	uint32_t gpfifo_class;
	uint32_t copy_class;
	uint32_t usermode_class;
	uint32_t architecture;
	uint32_t implementation;
	uint32_t gpcs;
	uint32_t tpcs_per_gpc;
	uint32_t sms_per_tpc;
	uint32_t sm_count;
	uint32_t warps_per_sm;
	uint32_t sm_version;
	uint32_t sass_version;
	uint64_t reserved_base;
	uint64_t reserved_bytes;
	SparkNvrmRange *free_ranges;
	uint32_t free_count;
	uint32_t free_capacity;
	uint32_t virtual_live;
	SparkNvrmKeepOut keep_outs[SPARK_NVRM_KEEP_OUTS];
	SparkNvrmRange *identity_ranges;
	uint32_t identity_count;
	uint32_t identity_capacity;
	uint32_t host_handle_next;
	uint32_t uvm_registered;
	uint32_t vaspace_registered;
	SparkNvrmChannel compute;
	SparkNvrmMemory local_memory;
	uint64_t local_bytes_per_tpc;
	uint32_t local_bytes_per_thread;
	SparkNvrmMemory local_retired[SPARK_NVRM_LOCAL_RETIRED];
	uint32_t local_retired_count;
	uint64_t shared_window;
	uint64_t local_window;
} SparkNvrmGpu;

uint32_t SparkNvrmGpuIntegrated(uint32_t gpu_flags);
SparkStatus SparkNvrmGpuOpen(SparkNvrmGpu *gpu, uint32_t ordinal, SparkNvrmMemoryKind control_kind, const char *owner);
SparkStatus SparkNvrmAddressOpen(SparkNvrmGpu *gpu, uint64_t base, uint64_t bytes, const char *owner);
void SparkNvrmAddressClose(SparkNvrmGpu *gpu);
SparkStatus SparkNvrmIdentityTake(SparkNvrmGpu *gpu, uint64_t base, uint64_t bytes, const char *owner);
void SparkNvrmIdentityGive(SparkNvrmGpu *gpu, uint64_t base, uint64_t bytes);
SparkStatus SparkNvrmVirtual(SparkNvrmGpu *gpu, uint64_t bytes, uint64_t align, uint64_t *address, const char *owner);
void SparkNvrmVirtualRelease(SparkNvrmGpu *gpu, uint64_t address, uint64_t bytes);
SparkStatus SparkNvrmReserveCpu(SparkNvrmGpu *gpu, uint64_t address, uint64_t bytes);
SparkStatus SparkNvrmChannelOpen(SparkNvrmGpu *gpu, SparkNvrmMemoryKind control_kind, const char *owner);
void SparkNvrmChannelClose(SparkNvrmGpu *gpu);
SparkStatus SparkNvrmChannelCreate(SparkNvrmGpu *gpu, SparkNvrmChannel *channel,
	SparkNvrmMemoryKind control_kind, const char *owner);
void SparkNvrmChannelDestroy(SparkNvrmGpu *gpu, SparkNvrmChannel *channel);
void SparkNvrmChannelAfter(SparkNvrmChannel *channel, const SparkNvrmChannel *other);
SparkStatus SparkNvrmCopyEngineAsync(SparkNvrmGpu *gpu, uint32_t *engine, const char *owner);
SparkStatus SparkNvrmCopyEngines(SparkNvrmGpu *gpu, uint32_t *engines, uint32_t capacity,
	uint32_t *count, const char *owner);
SparkStatus SparkNvrmCopyGroupOpen(SparkNvrmGpu *gpu, uint32_t engine, const char *owner);
void SparkNvrmCopyGroupClose(SparkNvrmGpu *gpu);
SparkStatus SparkNvrmCopyChannelCreate(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, const char *owner);
SparkStatus SparkNvrmChannelSync(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, uint64_t timeout_ns, const char *owner);
void SparkNvrmGpuClose(SparkNvrmGpu *gpu);
SparkStatus SparkNvrmMemoryAllocate(SparkNvrmGpu *gpu, uint64_t bytes, SparkNvrmMemoryKind kind,
	SparkNvrmMemory *memory, const char *owner);
typedef struct SparkNvrmMemoryAttachSpec {
	void *host;
	uint64_t bytes;
	SparkNvrmMemoryKind kind;
	SparkNvrmMemory *memory;
} SparkNvrmMemoryAttachSpec;

typedef struct SparkNvrmSysAllocReq {
	uint64_t bytes;
	uint64_t page_bytes;
	SparkNvrmMemoryKind kind;
	uint32_t *handle;
} SparkNvrmSysAllocReq;

typedef struct SparkNvrmCpuMapReq {
	uint32_t handle;
	uint64_t offset;
	uint64_t bytes;
	uint32_t read_only;
	void *target;
	int32_t *fd;
} SparkNvrmCpuMapReq;

typedef struct SparkNvrmGpuMapReq {
	uint64_t address;
	uint64_t bytes;
	uint32_t handle;
	uint64_t offset;
	uint32_t read_only;
} SparkNvrmGpuMapReq;

typedef struct SparkNvrmMethodPush {
	SparkNvrmChannel *channel;
	uint32_t subchannel;
	uint32_t method;
	const uint32_t *values;
	uint32_t count;
} SparkNvrmMethodPush;

typedef struct SparkNvrmSegmentReq {
	SparkNvrmChannel *channel;
	uint64_t address;
	uint64_t words;
	uint64_t done_address;
	uint64_t done_value;
} SparkNvrmSegmentReq;

typedef struct SparkNvrmSyncPoint {
	SparkNvrmChannel *channel;
	uint64_t address;
	uint64_t payload;
	uint64_t *value;
} SparkNvrmSyncPoint;

SparkStatus SparkNvrmAttachMem(SparkNvrmGpu *gpu, const SparkNvrmMemoryAttachSpec *spec, const char *owner);
#define SparkNvrmMemoryAttach(gpu, host, bytes, kind, memory, owner) \
	SparkNvrmAttachMem((gpu), &(const SparkNvrmMemoryAttachSpec){(host), (bytes), (kind), (memory)}, (owner))
void SparkNvrmMemoryRelease(SparkNvrmGpu *gpu, SparkNvrmMemory *memory);
uint32_t SparkNvrmSystemPageBytes(uint64_t bytes);
uint32_t SparkNvrmWbPageBytes(uint64_t bytes);
#define SparkNvrmWriteBackPageBytes(bytes) SparkNvrmWbPageBytes(bytes)
int32_t SparkNvrmModuleZeroesMemory(const char *parameters_path);
SparkStatus SparkNvrmSysAlloc(SparkNvrmGpu *gpu, const SparkNvrmSysAllocReq *req, const char *owner);
#define SparkNvrmSystemAllocate(gpu, bytes, page_bytes, kind, handle, owner) \
	SparkNvrmSysAlloc((gpu), &(const SparkNvrmSysAllocReq){(bytes), (page_bytes), (kind), (handle)}, (owner))
uint32_t SparkNvrmFreeHugeBlocks(const char *buddyinfo, uint64_t page_bytes, uint64_t huge_bytes, uint64_t *blocks);
uint32_t SparkNvrmHugePagesAvailable(uint64_t bytes);
uint64_t SparkNvrmHugePagesPull(uint64_t blocks);
SparkStatus SparkNvrmHugePagesWait(const SparkNvrmHugeSource *source, uint64_t bytes, const char *owner);
SparkStatus SparkNvrmHugePagesReady(uint64_t bytes, const char *owner);
SparkStatus SparkNvrmVideoAllocate(SparkNvrmGpu *gpu, uint64_t bytes, uint64_t page_bytes,
	uint32_t *handle, const char *owner);
SparkNvrmMemoryKind SparkNvrmLaunchControlKind(const SparkNvrmGpu *gpu);
SparkStatus SparkNvrmVideoBytes(SparkNvrmGpu *gpu, uint64_t *heap_bytes, uint64_t *free_bytes, const char *owner);
SparkStatus SparkNvrmMapSysCpu(SparkNvrmGpu *gpu, const SparkNvrmCpuMapReq *req, const char *owner);
#define SparkNvrmSystemMapToCpu(gpu, handle, offset, bytes, ro, target, fd, owner) \
	SparkNvrmMapSysCpu((gpu), &(const SparkNvrmCpuMapReq){(handle), (offset), (bytes), (ro), (target), (fd)}, (owner))
SparkStatus SparkNvrmMapGpuRange(SparkNvrmGpu *gpu, const SparkNvrmGpuMapReq *req, const char *owner);
#define SparkNvrmGpuMap(gpu, addr, bytes, handle, off, ro, owner) \
	SparkNvrmMapGpuRange((gpu), &(const SparkNvrmGpuMapReq){(addr), (bytes), (handle), (off), (ro)}, (owner))
void SparkNvrmGpuUnmap(SparkNvrmGpu *gpu, uint64_t address, uint64_t bytes, uint32_t handle);
SparkStatus SparkNvrmShareExport(SparkNvrmGpu *gpu, uint32_t handle, int32_t *fd, const char *owner);
SparkStatus SparkNvrmShareImport(SparkNvrmGpu *gpu, int32_t fd, uint32_t *handle, uint64_t *bytes, const char *owner);
uint32_t SparkNvrmMethodHeader(uint32_t subchannel, uint32_t method, uint32_t count);
void SparkNvrmWaitIdleWords(uint32_t *words);
void SparkNvrmSemaphoreWords(uint32_t *words, uint64_t address, uint64_t value,
	SparkNvrmSemaphoreOperation operation);
SparkStatus SparkNvrmPushMethod(const SparkNvrmMethodPush *push, const char *owner);
#define SparkNvrmPush(ch, sub, mth, vals, cnt, own) \
	SparkNvrmPushMethod(&(const SparkNvrmMethodPush){(ch), (sub), (mth), (vals), (cnt)}, (own))
SparkStatus SparkNvrmPushWords(SparkNvrmChannel *channel, const uint32_t *words, uint32_t count, const char *owner);
SparkStatus SparkNvrmSubmit(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, const char *owner);
SparkStatus SparkNvrmSubmitSeg(SparkNvrmGpu *gpu, const SparkNvrmSegmentReq *req, const char *owner);
#define SparkNvrmSubmitSegment(gpu, ch, addr, words, daddr, dval, own) \
	SparkNvrmSubmitSeg((gpu), &(const SparkNvrmSegmentReq){(ch), (addr), (words), (daddr), (dval)}, (own))
SparkStatus SparkNvrmSemaphoreRelease(SparkNvrmChannel *channel, uint64_t address, uint64_t value,
	uint32_t timestamp, const char *owner);
SparkStatus SparkNvrmSemaphoreAcquire(SparkNvrmChannel *channel, uint64_t address, uint64_t value, const char *owner);
SparkStatus SparkNvrmSemaphoreMax(SparkNvrmChannel *channel, uint64_t address, uint64_t value, const char *owner);
SparkStatus SparkNvrmEnsureLocalMemory(SparkNvrmGpu *gpu, uint32_t bytes_per_thread, const char *owner);
SparkStatus SparkNvrmBindLocalMemory(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, const char *owner);
SparkStatus SparkNvrmWaitValue(const volatile uint64_t *semaphore, uint64_t value, uint64_t timeout_ns,
	const char *operation, const char *owner);
SparkStatus SparkNvrmWaitFence(const SparkNvrmChannel *channel, uint64_t value, uint64_t timeout_ns,
	const char *operation, const char *owner);
uint64_t SparkNvrmChannelCompleted(const SparkNvrmChannel *channel);

static inline void SparkNvrmChannelRetire(SparkNvrmChannel *channel)
{
	const uint64_t completed = SparkNvrmChannelCompleted(channel);
	while (channel->segment_count != 0u && channel->segments[channel->segment_head].value <= completed) {
		channel->segment_head = (channel->segment_head + 1u) % SPARK_NVRM_CHANNEL_ENTRIES;
		channel->segment_count--;
	}
}

static inline uint32_t SparkNvrmChannelPushFits(const SparkNvrmChannel *channel, uint64_t start, uint64_t end)
{
	if (channel->segment_count == 0u) {
		return 1u;
	}
	const uint64_t tail = channel->segments[channel->segment_head].start;
	if (tail < channel->push_submitted) {
		return (start >= channel->push_submitted || end <= tail) ? 1u : 0u;
	}
	if (tail > channel->push_submitted) {
		return (start >= channel->push_submitted && end <= tail) ? 1u : 0u;
	}
	return 0u;
}
uint32_t SparkNvrmChannelFault(const SparkNvrmChannel *channel, SparkNvrmFault *fault);
void SparkNvrmFaultLocate(SparkNvrmGpu *gpu, const SparkNvrmChannel *channel, SparkNvrmFault *fault);
const char *SparkNvrmFaultName(uint32_t code);
void SparkNvrmFaultText(const SparkNvrmFault *fault, char *text, uint32_t capacity);
SparkStatus SparkNvrmOpBegin(SparkNvrmChannel *channel, SparkNvrmEngine engine, const char *owner);
SparkStatus SparkNvrmOpBeginLatched(SparkNvrmChannel *channel, const char *owner);
SparkStatus SparkNvrmOpEnd(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, SparkNvrmEngine engine,
	uint64_t *value, const char *owner);
void SparkNvrmOpAbandon(SparkNvrmChannel *channel);
SparkStatus SparkNvrmOpFinishHost(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, uint64_t *value, const char *owner);
SparkStatus SparkNvrmMarkPoint(SparkNvrmGpu *gpu, const SparkNvrmSyncPoint *point, const char *owner);
#define SparkNvrmMark(gpu, ch, addr, pay, val, own) \
	SparkNvrmMarkPoint((gpu), &(const SparkNvrmSyncPoint){(ch), (addr), (pay), (val)}, (own))
SparkStatus SparkNvrmAwaitPoint(SparkNvrmGpu *gpu, const SparkNvrmSyncPoint *point, const char *owner);
#define SparkNvrmAwait(gpu, ch, addr, pay, val, own) \
	SparkNvrmAwaitPoint((gpu), &(const SparkNvrmSyncPoint){(ch), (addr), (pay), (val)}, (own))
typedef struct SparkNvrmCopyOp {
	uint64_t destination;
	uint64_t source;
	uint64_t bytes;
	uint64_t *value;
} SparkNvrmCopyOp;

typedef struct SparkNvrmFillOp {
	uint64_t destination;
	uint64_t bytes;
	uint64_t *value;
	uint8_t byte;
} SparkNvrmFillOp;

SparkStatus SparkNvrmCopyRange(SparkNvrmGpu *gpu, SparkNvrmChannel *channel,
	const SparkNvrmCopyOp *op, const char *owner);
#define SparkNvrmCopy(gpu, ch, dst, src, bytes, val, own) \
	SparkNvrmCopyRange((gpu), (ch), &(const SparkNvrmCopyOp){(dst), (src), (bytes), (val)}, (own))
SparkStatus SparkNvrmFillRange(SparkNvrmGpu *gpu, SparkNvrmChannel *channel,
	const SparkNvrmFillOp *op, const char *owner);
#define SparkNvrmFill(gpu, ch, dst, byte, bytes, val, own) \
	SparkNvrmFillRange((gpu), (ch), &(const SparkNvrmFillOp){(dst), (bytes), (val), (byte)}, (own))

#ifdef __cplusplus
}
#endif

#endif
