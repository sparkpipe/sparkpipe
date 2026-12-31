#ifndef SPARKPIPE_DEVICE_STATE_H
#define SPARKPIPE_DEVICE_STATE_H

#include <sched.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"

#define DEVICE_RECORDING_POLL_NS 50000
#define DEVICE_MAX_SLOTS 16384u
#define DEVICE_MAX_QUEUES 256u
#define DEVICE_MAX_EVENTS 4096u
#define DEVICE_MAX_LIBS 256u
#define DEVICE_MAX_KERNELS 16384u
#define DEVICE_MAX_PROGRAMS 512u
#define DEVICE_RW_WRITER_BIT 0x80000000u
#define DEVICE_SPIN_PAUSE_MAX 64u
#define DEVICE_SPIN_YIELD_BUDGET 4096u

typedef struct SparkDeviceSlot {
	SparkDeviceAllocation *allocation;
	uint32_t generation;
} SparkDeviceSlot;

typedef struct DeviceRwLatch {
	alignas(64) uint32_t state;
} DeviceRwLatch;

static DeviceRwLatch device_latch;
static DeviceRwLatch device_ops_latch;
static uint32_t device_initialized;
static uint32_t device_faulted;
static SparkDeviceProperties device_properties;
static _Thread_local SparkDeviceError device_error;

static SparkDeviceSlot device_slots[DEVICE_MAX_SLOTS];
static uint32_t device_slot_count;
static uint32_t device_free_slots[DEVICE_MAX_SLOTS];
static uint32_t device_free_count;
static uint32_t device_index[DEVICE_MAX_SLOTS];
static uint32_t device_index_count;

static SparkDeviceAllocation device_alloc_pool[DEVICE_MAX_SLOTS];
static uint32_t device_alloc_free[DEVICE_MAX_SLOTS];
static uint32_t device_alloc_used;
static uint32_t device_alloc_free_count;

static SparkDeviceQueue device_queue_pool[DEVICE_MAX_QUEUES];
static SparkDeviceEvent device_event_pool[DEVICE_MAX_EVENTS];
static SparkDeviceLibrary device_lib_pool[DEVICE_MAX_LIBS];
static SparkDeviceKernel device_kernel_pool[DEVICE_MAX_KERNELS];
static SparkDeviceProgram device_prog_pool[DEVICE_MAX_PROGRAMS];

static uint32_t device_live_allocations;
static uint32_t device_live_events;
static SparkDeviceQueue *device_queues;
static SparkDeviceQueue *device_sync_queue;
static SparkDeviceLibrary *device_libraries;
static SparkDeviceKernel *device_kernels;
static SparkDeviceProgram *device_programs;
static uint64_t device_next_program_id = 1u;
static uint64_t device_next_queue_id = 1u;
static uint64_t device_next_event_id = 1u;
static uint64_t device_next_library_id = 1u;
static uint64_t device_next_kernel_id = 1u;

static void DeviceProgramOpsEnsure(void);
static void DeviceProgramOpsUnload(void);
static void DeviceProgramOpsReset(void);
static SparkStatus DeviceProgramOpSlot(uint32_t op, uint64_t queue_id, const char *operation, int32_t *slot);
static void DeviceProgramOpStamp(uint32_t op, int32_t slot, SparkDeviceQueue *queue);
static void DeviceDestroyQueueLocked(SparkDeviceQueue *queue);

static inline void DeviceCpuRelax(void)
{
#if defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
	__asm__ volatile("yield" ::: "memory");
#else
	__atomic_signal_fence(__ATOMIC_SEQ_CST);
#endif
}

static inline void DeviceSpinBackoff(uint32_t *spins, uint32_t *step)
{
	for (uint32_t i = 0u; i < *step; i++)
		DeviceCpuRelax();
	*spins += *step;
	if (*step < DEVICE_SPIN_PAUSE_MAX)
		*step <<= 1u;
	if (*spins >= DEVICE_SPIN_YIELD_BUDGET)
		(void)sched_yield();
}

static inline void DeviceRwWriteAcquire(DeviceRwLatch *latch)
{
	uint32_t spins = 0u;
	uint32_t step = 1u;
	for (;;) {
		uint32_t cur = __atomic_load_n(&latch->state, __ATOMIC_RELAXED);
		if (cur == 0u &&
			__atomic_compare_exchange_n(
				&latch->state, &cur, DEVICE_RW_WRITER_BIT, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
			return;
		DeviceSpinBackoff(&spins, &step);
	}
}

static inline void DeviceRwWriteRelease(DeviceRwLatch *latch)
{
	__atomic_store_n(&latch->state, 0u, __ATOMIC_RELEASE);
}

static inline void DeviceReadLock(void)
{
	uint32_t spins = 0u;
	uint32_t step = 1u;
	for (;;) {
		uint32_t cur = __atomic_load_n(&device_latch.state, __ATOMIC_RELAXED);
		if ((cur & DEVICE_RW_WRITER_BIT) == 0u &&
			__atomic_compare_exchange_n(&device_latch.state, &cur, cur + 1u, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
			return;
		DeviceSpinBackoff(&spins, &step);
	}
}

static inline void DeviceReadUnlock(void)
{
	__atomic_sub_fetch(&device_latch.state, 1u, __ATOMIC_RELEASE);
}

static inline void DeviceLock(void)
{
	DeviceRwWriteAcquire(&device_latch);
}

static inline void DeviceUnlock(void)
{
	DeviceRwWriteRelease(&device_latch);
}

static inline void DeviceOpsLock(void)
{
	DeviceRwWriteAcquire(&device_ops_latch);
}

static inline void DeviceOpsUnlock(void)
{
	DeviceRwWriteRelease(&device_ops_latch);
}

static inline void DeviceCopyText(char *destination, size_t capacity, const char *source)
{
	size_t length;
	if (capacity == 0u)
		return;
	if (source == 0)
		source = "";
	length = strlen(source);
	if (length >= capacity)
		length = capacity - 1u;
	memcpy(destination, source, length);
	destination[length] = '\0';
}

static inline SparkStatus DeviceSharedReady(const char *operation, const char *owner)
{
	if (__atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE) == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, operation, owner, 0, "device is not initialized");
	if (SparkDeviceFaulted() != 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_IO_ERROR, operation, owner, 0, "device faulted earlier; every operation fails");
	return SPARK_STATUS_OK;
}

static inline SparkStatus DeviceReady(const char *operation, const char *owner)
{
	return DeviceSharedReady(operation, owner);
}

static inline SparkDeviceAllocation *DevicePoolTakeAlloc(void)
{
	uint32_t idx;
	if (device_alloc_free_count != 0u)
		idx = device_alloc_free[--device_alloc_free_count];
	else if (device_alloc_used < DEVICE_MAX_SLOTS)
		idx = device_alloc_used++;
	else
		return 0;
	memset(&device_alloc_pool[idx], 0, sizeof(device_alloc_pool[idx]));
	return &device_alloc_pool[idx];
}

static inline void DevicePoolPutAlloc(SparkDeviceAllocation *allocation)
{
	if (allocation == 0)
		return;
	const uint32_t idx = (uint32_t)(allocation - device_alloc_pool);
	memset(allocation, 0, sizeof(*allocation));
	device_alloc_free[device_alloc_free_count++] = idx;
}

_Static_assert(offsetof(SparkDeviceQueue, id) == 0u, "SparkDeviceQueue.id offset");
_Static_assert(offsetof(SparkDeviceEvent, id) == 0u, "SparkDeviceEvent.id offset");
_Static_assert(offsetof(SparkDeviceLibrary, id) == 0u, "SparkDeviceLibrary.id offset");
_Static_assert(offsetof(SparkDeviceKernel, id) == 0u, "SparkDeviceKernel.id offset");
_Static_assert(offsetof(SparkDeviceProgram, id) == 0u, "SparkDeviceProgram.id offset");

static inline void *DevicePoolTakeSlotId0(void *pool_base, uint32_t cap, size_t elem_bytes)
{
	uint8_t *base = (uint8_t *)pool_base;
	for (uint32_t i = 0u; i < cap; i++) {
		uint8_t *slot = base + (size_t)i * elem_bytes;
		uint64_t slot_id = 0u;
		memcpy(&slot_id, slot, sizeof(slot_id));
		if (slot_id == 0u) {
			memset(slot, 0, elem_bytes);
			return slot;
		}
	}
	return 0;
}

static inline SparkDeviceQueue *DevicePoolTakeQueue(void)
{
	return (SparkDeviceQueue *)DevicePoolTakeSlotId0(
		device_queue_pool, DEVICE_MAX_QUEUES, sizeof(device_queue_pool[0]));
}

static inline SparkDeviceEvent *DevicePoolTakeEvent(void)
{
	return (SparkDeviceEvent *)DevicePoolTakeSlotId0(
		device_event_pool, DEVICE_MAX_EVENTS, sizeof(device_event_pool[0]));
}

static inline SparkDeviceLibrary *DevicePoolTakeLib(void)
{
	return (SparkDeviceLibrary *)DevicePoolTakeSlotId0(
		device_lib_pool, DEVICE_MAX_LIBS, sizeof(device_lib_pool[0]));
}

static inline SparkDeviceKernel *DevicePoolTakeKernel(void)
{
	return (SparkDeviceKernel *)DevicePoolTakeSlotId0(
		device_kernel_pool, DEVICE_MAX_KERNELS, sizeof(device_kernel_pool[0]));
}

static inline SparkDeviceProgram *DevicePoolTakeProg(void)
{
	return (SparkDeviceProgram *)DevicePoolTakeSlotId0(
		device_prog_pool, DEVICE_MAX_PROGRAMS, sizeof(device_prog_pool[0]));
}

static inline SparkDeviceQueue *DeviceQueueById(uint64_t id)
{
	for (SparkDeviceQueue *q = device_queues; q != 0; q = q->next) {
		if (q->id == id)
			return q;
	}
	return 0;
}

static inline uint32_t DeviceStampDone(const SparkDeviceStamp *stamp)
{
	if (stamp->queue_id == 0u)
		return 1u;
	SparkDeviceQueue *q = DeviceQueueById(stamp->queue_id);
	if (q == 0)
		return 1u;
	return SparkDeviceBackendQueueCompleted(q) >= stamp->sequence ? 1u : 0u;
}

static inline uint32_t DeviceStampsBusy(const SparkDeviceStamp *stamps)
{
	for (uint32_t i = 0u; i < SPARK_DEVICE_STAMPS; i++) {
		if (DeviceStampDone(&stamps[i]) == 0u)
			return 1u;
	}
	return 0u;
}

static inline uint32_t DeviceAllocationBusy(const SparkDeviceAllocation *allocation)
{
	return DeviceStampsBusy(allocation->stamps);
}

static inline int32_t DeviceStampsSlot(const SparkDeviceStamp *stamps, uint64_t queue_id)
{
	for (uint32_t i = 0u; i < SPARK_DEVICE_STAMPS; i++) {
		if (stamps[i].queue_id == queue_id)
			return (int32_t)i;
	}
	for (uint32_t i = 0u; i < SPARK_DEVICE_STAMPS; i++) {
		if (stamps[i].queue_id == 0u)
			return (int32_t)i;
	}
	for (uint32_t i = 0u; i < SPARK_DEVICE_STAMPS; i++) {
		if (DeviceStampDone(&stamps[i]) != 0u)
			return (int32_t)i;
	}
	return -1;
}

static inline int32_t DeviceStampSlot(const SparkDeviceAllocation *allocation, uint64_t queue_id)
{
	return DeviceStampsSlot(allocation->stamps, queue_id);
}

static inline void DeviceStampAt(SparkDeviceStamp *stamps, int32_t slot, uint64_t queue_id, uint64_t sequence)
{
	stamps[slot].queue_id = queue_id;
	stamps[slot].sequence = sequence;
}

static inline void DeviceStamp(
	SparkDeviceAllocation *allocation, int32_t slot, uint64_t queue_id, uint64_t sequence)
{
	DeviceStampAt(allocation->stamps, slot, queue_id, sequence);
}

static inline uint64_t DeviceHandle(uint32_t slot)
{
	return ((uint64_t)device_slots[slot].generation << 32) | ((uint64_t)slot + 1u);
}

static inline SparkDeviceAllocation *DeviceAllocationOf(const SparkDeviceBuffer *buffer)
{
	if (buffer == 0 || buffer->handle == 0u)
		return 0;
	const uint64_t slot = (buffer->handle & 0xffffffffu) - 1u;
	const uint32_t gen = (uint32_t)(buffer->handle >> 32);
	if (slot >= device_slot_count || device_slots[slot].generation != gen)
		return 0;
	SparkDeviceAllocation *a = device_slots[slot].allocation;
	if (a == 0 || a->device != buffer->device || a->host != buffer->host)
		return 0;
	if (a->bytes != buffer->bytes || a->space != buffer->space)
		return 0;
	return a;
}

static inline uint32_t DeviceIndexFind(SparkDeviceAddress address)
{
	uint32_t low = 0u;
	uint32_t high = device_index_count;
	while (low < high) {
		const uint32_t mid = low + (high - low) / 2u;
		if (device_slots[device_index[mid]].allocation->device <= address)
			low = mid + 1u;
		else
			high = mid;
	}
	return low;
}

static inline SparkStatus DeviceInsert(SparkDeviceAllocation *allocation, uint32_t *slot_out)
{
	uint32_t slot;
	if (device_free_count != 0u)
		slot = device_free_slots[--device_free_count];
	else if (device_slot_count < DEVICE_MAX_SLOTS)
		slot = device_slot_count++;
	else
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	device_slots[slot].allocation = allocation;
	device_slots[slot].generation++;
	if (device_slots[slot].generation == 0u)
		device_slots[slot].generation = 1u;
	if (allocation->device != 0u) {
		const uint32_t pos = DeviceIndexFind(allocation->device);
		memmove(
			device_index + pos + 1u,
			device_index + pos,
			(size_t)(device_index_count - pos) * sizeof(*device_index));
		device_index[pos] = slot;
		device_index_count++;
	}
	device_live_allocations++;
	*slot_out = slot;
	return SPARK_STATUS_OK;
}

static inline void DeviceRemove(SparkDeviceAllocation *allocation, uint32_t slot)
{
	if (allocation->device != 0u) {
		uint32_t pos = 0u;
		while (pos < device_index_count && device_index[pos] != slot)
			pos++;
		if (pos < device_index_count) {
			memmove(
				device_index + pos,
				device_index + pos + 1u,
				(size_t)(device_index_count - pos - 1u) * sizeof(*device_index));
			device_index_count--;
		}
	}
	device_slots[slot].allocation = 0;
	device_slots[slot].generation++;
	if (device_slots[slot].generation == 0u)
		device_slots[slot].generation = 1u;
	device_free_slots[device_free_count++] = slot;
	device_live_allocations--;
}

static inline void DevicePoolsReset(void)
{
	for (uint32_t i = 0u; i < device_slot_count; i++)
		device_slots[i].allocation = 0;
	device_slot_count = 0u;
	device_free_count = 0u;
	device_index_count = 0u;
	memset(device_alloc_pool, 0, sizeof(device_alloc_pool));
	device_alloc_used = 0u;
	device_alloc_free_count = 0u;
	memset(device_queue_pool, 0, sizeof(device_queue_pool));
	memset(device_event_pool, 0, sizeof(device_event_pool));
	memset(device_lib_pool, 0, sizeof(device_lib_pool));
	memset(device_kernel_pool, 0, sizeof(device_kernel_pool));
	memset(device_prog_pool, 0, sizeof(device_prog_pool));
	device_live_allocations = 0u;
	device_live_events = 0u;
	device_queues = 0;
	device_sync_queue = 0;
	device_libraries = 0;
	device_kernels = 0;
	device_programs = 0;
	device_next_program_id = 1u;
	device_next_queue_id = 1u;
	device_next_event_id = 1u;
	device_next_library_id = 1u;
	device_next_kernel_id = 1u;
	DeviceProgramOpsReset();
}

#endif
