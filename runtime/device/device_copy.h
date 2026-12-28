#ifndef SPARKPIPE_DEVICE_COPY_H
#define SPARKPIPE_DEVICE_COPY_H

#include "runtime/device/device_queue.h"

static inline uint32_t DeviceDeviceSide(const SparkDeviceAllocation *allocation)
{
	return allocation->space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE ? 1u : 0u;
}

static inline uint32_t DeviceWritable(const SparkDeviceAllocation *allocation)
{
	const uint32_t mask = SPARK_DEVICE_ACCESS_HOST_WRITE | SPARK_DEVICE_ACCESS_DEVICE_WRITE;
	return (allocation->access & mask) != 0u ? 1u : 0u;
}

static inline SparkDeviceDirection DeviceCopyDirection(
	const SparkDeviceAllocation *origin, const SparkDeviceAllocation *target)
{
	if (DeviceDeviceSide(origin) != 0u)
		return DeviceDeviceSide(target) != 0u ? SPARK_DEVICE_DEVICE_TO_DEVICE : SPARK_DEVICE_DEVICE_TO_HOST;
	return DeviceDeviceSide(target) != 0u ? SPARK_DEVICE_HOST_TO_DEVICE : SPARK_DEVICE_HOST_TO_HOST;
}

static inline SparkStatus DeviceStampOne(
	SparkDeviceAllocation *allocation, uint64_t queue_id, int32_t *slot, const char *operation)
{
	*slot = DeviceStampSlot(allocation, queue_id);
	if (*slot < 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, operation, allocation->owner, 0, "buffer is in flight on too many queues");
	return SPARK_STATUS_OK;
}

static inline SparkStatus DeviceRecordCopyNode(
	SparkDeviceQueue *queue, SparkDeviceDirection dir, const SparkDeviceAllocation *target,
	const SparkDeviceAllocation *origin, const SparkDeviceNode *node)
{
	SparkStatus status = DeviceRecorded(queue, node, "copy");
	if (status == SPARK_STATUS_OK && queue->recording->native != 0u) {
		status = DeviceCaptured(
			queue, SparkDeviceBackendCopy(queue, dir, target, node->offsets[0], origin, node->offsets[1], node->bytes));
	}
	return status;
}

typedef struct DeviceCopyPlan {
	SparkDeviceAllocation *target;
	SparkDeviceAllocation *origin;
	int32_t target_slot;
	int32_t origin_slot;
	int32_t op_slot;
} DeviceCopyPlan;

static inline SparkStatus DevicePrepareCopy(
	SparkDeviceQueue *queue, SparkDeviceRange destination, SparkDeviceRange source, uint64_t bytes, DeviceCopyPlan *plan)
{
	SparkStatus status = DeviceReady("copy", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueValid(queue, "copy");
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueEnsureRoom(queue, "copy");
	if (status == SPARK_STATUS_OK)
		status = DeviceRange("copy", destination, bytes, &plan->target);
	if (status == SPARK_STATUS_OK)
		status = DeviceRange("copy", source, bytes, &plan->origin);
	if (status == SPARK_STATUS_OK && DeviceWritable(plan->target) == 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "copy", plan->target->owner, 0, "destination is read only");
	if (status == SPARK_STATUS_OK && plan->target == plan->origin) {
		if (destination.offset < source.offset + bytes && source.offset < destination.offset + bytes)
			status = SparkDeviceRecordError(
				SPARK_STATUS_INVALID_ARGUMENT, "copy", plan->target->owner, 0, "source and destination overlap");
	}
	if (status == SPARK_STATUS_OK)
		status = DeviceStampOne(plan->target, queue->id, &plan->target_slot, "copy");
	if (status == SPARK_STATUS_OK)
		status = DeviceStampOne(plan->origin, queue->id, &plan->origin_slot, "copy");
	if (status == SPARK_STATUS_OK && queue->recording == 0)
		status = DeviceProgramOpSlot(SPARK_DEVICE_PROGRAM_OP_COPY, queue->id, "copy", &plan->op_slot);
	return status;
}

SparkStatus SparkDeviceCopy(
	SparkDeviceQueue *queue, SparkDeviceRange destination, SparkDeviceRange source, uint64_t bytes)
{
	DeviceCopyPlan plan = { 0, 0, -1, -1, -1 };
	DeviceProgramOpsEnsure();
	DeviceLock();
	SparkStatus status = DevicePrepareCopy(queue, destination, source, bytes, &plan);
	if (status == SPARK_STATUS_OK) {
		const SparkDeviceDirection dir = DeviceCopyDirection(plan.origin, plan.target);
		if (queue->recording != 0) {
			SparkDeviceNode node;
			memset(&node, 0, sizeof(node));
			node.kind = SPARK_DEVICE_NODE_COPY;
			node.buffers[0] = *destination.buffer;
			node.offsets[0] = destination.offset;
			node.buffers[1] = *source.buffer;
			node.offsets[1] = source.offset;
			node.bytes = bytes;
			status = DeviceRecordCopyNode(queue, dir, plan.target, plan.origin, &node);
		} else {
			queue->submitted++;
			status = SparkDeviceBackendCopy(
				queue, dir, plan.target, destination.offset, plan.origin, source.offset, bytes);
			if (status != SPARK_STATUS_OK)
				queue->submitted--;
			else {
				DeviceStamp(plan.target, plan.target_slot, queue->id, queue->submitted);
				DeviceStamp(plan.origin, plan.origin_slot, queue->id, queue->submitted);
				DeviceProgramOpStamp(SPARK_DEVICE_PROGRAM_OP_COPY, plan.op_slot, queue);
			}
		}
	}
	DeviceUnlock();
	return status;
}

static inline SparkDeviceAllocation *DeviceBufferHolding(
	SparkDeviceAddress address, uint64_t bytes, uint64_t *offset)
{
	const uint32_t live = __atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE);
	const uint32_t pos = live != 0u ? DeviceIndexFind(address) : 0u;
	if (pos == 0u)
		return 0;
	SparkDeviceAllocation *a = device_slots[device_index[pos - 1u]].allocation;
	if (a->device == 0u || address < a->device || address - a->device >= a->bytes)
		return 0;
	if (bytes > a->bytes - (address - a->device))
		return 0;
	*offset = address - a->device;
	return a;
}

SparkDeviceAddressKind SparkDeviceAddressLookup(SparkDeviceAddress address, uint64_t bytes)
{
	SparkDeviceAddressKind kind = SPARK_DEVICE_ADDRESS_OUTSIDE;
	uint64_t offset = 0u;
	uint64_t end = 0u;
	if (address == 0u || bytes == 0u)
		return SPARK_DEVICE_ADDRESS_OUTSIDE;
	DeviceReadLock();
	if (__atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE) != 0u) {
		if (__builtin_add_overflow(address, bytes, &end))
			kind = SPARK_DEVICE_ADDRESS_UNKNOWN;
		else if (DeviceBufferHolding(address, bytes, &offset) != 0)
			kind = SPARK_DEVICE_ADDRESS_BUFFER;
		else if (SparkDeviceBackendAddressMapped(address, bytes, 0u) != 0u)
			kind = SPARK_DEVICE_ADDRESS_MAPPED;
		else if (SparkDeviceBackendAddressOwned(address, bytes) != 0u)
			kind = SPARK_DEVICE_ADDRESS_UNKNOWN;
	}
	DeviceReadUnlock();
	return kind;
}

typedef struct DeviceResolvedSide {
	SparkDeviceAllocation *allocation;
	uint64_t at;
	uint32_t mapped;
	int32_t slot;
} DeviceResolvedSide;

static inline SparkStatus DeviceResolveSide(
	SparkDeviceQueue *queue, SparkDeviceAddress address, uint64_t bytes, uint32_t write, DeviceResolvedSide *side)
{
	memset(side, 0, sizeof(*side));
	side->mapped = SparkDeviceBackendAddressMapped(address, bytes, write);
	side->allocation = side->mapped != 0u ? 0 : DeviceBufferHolding(address, bytes, &side->at);
	if (side->mapped != 0u)
		side->at = address;
	if (side->mapped == 0u && side->allocation == 0) {
		const char *msg = write != 0u
			? "the destination lies in no device buffer and no writable device mapping"
			: "the source lies in no device buffer and no device mapping";
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "copy_addresses", queue->owner, 0, msg);
	}
	if (write != 0u && side->allocation != 0 && DeviceWritable(side->allocation) == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "copy_addresses", side->allocation->owner, 0, "destination is read only");
	if (side->allocation != 0)
		return DeviceStampOne(side->allocation, queue->id, &side->slot, "copy_addresses");
	return SPARK_STATUS_OK;
}

static inline uint32_t DeviceAddressesValid(SparkDeviceAddress dst, SparkDeviceAddress src, uint64_t bytes)
{
	uint64_t dst_end = 0u;
	uint64_t src_end = 0u;
	if (dst == 0u || src == 0u || bytes == 0u)
		return 0u;
	if (__builtin_add_overflow(dst, bytes, &dst_end) || __builtin_add_overflow(src, bytes, &src_end))
		return 0u;
	return 1u;
}

static inline SparkStatus DeviceValidateCopyAddresses(
	SparkDeviceQueue *queue, SparkDeviceAddress dst, SparkDeviceAddress src, uint64_t bytes)
{
	SparkStatus status = DeviceReady("copy_addresses", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueValid(queue, "copy_addresses");
	if (status == SPARK_STATUS_OK && queue->recording == 0)
		status = DeviceQueueEnsureRoom(queue, "copy_addresses");
	if (status == SPARK_STATUS_OK && DeviceAddressesValid(dst, src, bytes) == 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "copy_addresses", queue->owner, 0, "needs two device addresses and a size");
	if (status == SPARK_STATUS_OK && queue->recording != 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_UNSUPPORTED,
			"copy_addresses",
			queue->owner,
			0,
			"a program records copies of buffers; adopt the mapped range to record a copy of it");
	return status;
}

static inline SparkStatus DeviceDispatchCopyAddresses(
	SparkDeviceQueue *queue, const DeviceResolvedSide *dst_side, const DeviceResolvedSide *src_side,
	uint64_t bytes, int32_t op_slot)
{
	queue->submitted++;
	SparkStatus status = SparkDeviceBackendCopyMapped(
		queue, dst_side->allocation, dst_side->at, src_side->allocation, src_side->at, bytes);
	if (status != SPARK_STATUS_OK) {
		queue->submitted--;
		return status;
	}
	if (dst_side->allocation != 0)
		DeviceStamp(dst_side->allocation, dst_side->slot, queue->id, queue->submitted);
	if (src_side->allocation != 0)
		DeviceStamp(src_side->allocation, src_side->slot, queue->id, queue->submitted);
	DeviceProgramOpStamp(SPARK_DEVICE_PROGRAM_OP_COPY, op_slot, queue);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceCopyAddresses(
	SparkDeviceQueue *queue, SparkDeviceAddress destination, SparkDeviceAddress source, uint64_t bytes)
{
	DeviceResolvedSide dst_side;
	DeviceResolvedSide src_side;
	int32_t op_slot = -1;
	DeviceProgramOpsEnsure();
	DeviceLock();
	SparkStatus status = DeviceValidateCopyAddresses(queue, destination, source, bytes);
	if (status == SPARK_STATUS_OK)
		status = DeviceResolveSide(queue, destination, bytes, 1u, &dst_side);
	if (status == SPARK_STATUS_OK)
		status = DeviceResolveSide(queue, source, bytes, 0u, &src_side);
	if (status == SPARK_STATUS_OK && dst_side.mapped == 0u && src_side.mapped == 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "copy_addresses", queue->owner, 0, "both ranges are buffers; copy the buffers");
	if (status == SPARK_STATUS_OK && destination < source + bytes && source < destination + bytes)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "copy_addresses", queue->owner, 0, "source and destination overlap");
	if (status == SPARK_STATUS_OK)
		status = DeviceProgramOpSlot(SPARK_DEVICE_PROGRAM_OP_COPY, queue->id, "copy_addresses", &op_slot);
	if (status == SPARK_STATUS_OK)
		status = DeviceDispatchCopyAddresses(queue, &dst_side, &src_side, bytes, op_slot);
	DeviceUnlock();
	return status;
}

static inline SparkStatus DeviceRecordFillNode(
	SparkDeviceQueue *queue, SparkDeviceAllocation *target, SparkDeviceRange dst, uint8_t value, uint64_t bytes)
{
	SparkDeviceNode node;
	memset(&node, 0, sizeof(node));
	node.kind = SPARK_DEVICE_NODE_FILL;
	node.buffers[0] = *dst.buffer;
	node.offsets[0] = dst.offset;
	node.value = value;
	node.bytes = bytes;
	SparkStatus status = DeviceRecorded(queue, &node, "fill");
	if (status == SPARK_STATUS_OK && queue->recording->native != 0u)
		status = DeviceCaptured(queue, SparkDeviceBackendFill(queue, target, dst.offset, value, bytes));
	return status;
}

SparkStatus SparkDeviceFill(
	SparkDeviceQueue *queue, SparkDeviceRange destination, uint8_t value, uint64_t bytes)
{
	SparkDeviceAllocation *target = 0;
	int32_t target_slot = -1;
	int32_t op_slot = -1;
	DeviceProgramOpsEnsure();
	DeviceLock();
	SparkStatus status = DeviceReady("fill", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueValid(queue, "fill");
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueEnsureRoom(queue, "fill");
	if (status == SPARK_STATUS_OK)
		status = DeviceRange("fill", destination, bytes, &target);
	if (status == SPARK_STATUS_OK && DeviceWritable(target) == 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "fill", target->owner, 0, "destination is read only");
	if (status == SPARK_STATUS_OK)
		status = DeviceStampOne(target, queue->id, &target_slot, "fill");
	if (status == SPARK_STATUS_OK && queue->recording == 0)
		status = DeviceProgramOpSlot(SPARK_DEVICE_PROGRAM_OP_FILL, queue->id, "fill", &op_slot);
	if (status == SPARK_STATUS_OK && queue->recording != 0)
		status = DeviceRecordFillNode(queue, target, destination, value, bytes);
	else if (status == SPARK_STATUS_OK) {
		queue->submitted++;
		status = SparkDeviceBackendFill(queue, target, destination.offset, value, bytes);
		if (status != SPARK_STATUS_OK)
			queue->submitted--;
		else {
			DeviceStamp(target, target_slot, queue->id, queue->submitted);
			DeviceProgramOpStamp(SPARK_DEVICE_PROGRAM_OP_FILL, op_slot, queue);
		}
	}
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceCopySync(SparkDeviceRange destination, SparkDeviceRange source, uint64_t bytes)
{
	SparkStatus status = SPARK_STATUS_OK;
	DeviceLock();
	if (__atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE) != 0u && device_sync_queue == 0)
		status = DeviceCreateQueueLocked(&device_sync_queue, "synchronous copy", 0);
	SparkDeviceQueue *queue = device_sync_queue;
	DeviceUnlock();
	if (status != SPARK_STATUS_OK)
		return status;
	status = SparkDeviceCopy(queue, destination, source, bytes);
	if (status != SPARK_STATUS_OK)
		return status;
	return SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
}

#endif
