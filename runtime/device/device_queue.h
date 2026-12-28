#ifndef SPARKPIPE_DEVICE_QUEUE_H
#define SPARKPIPE_DEVICE_QUEUE_H

#include <time.h>
#include "runtime/device/device_alloc.h"

static inline SparkStatus DeviceQueueValid(SparkDeviceQueue *queue, const char *operation)
{
	if (queue == 0 || queue->id == 0u || DeviceQueueById(queue->id) != queue)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, operation, 0, 0, "needs a live queue");
	return SPARK_STATUS_OK;
}

static inline uint32_t DeviceRecordingElsewhere(const SparkDeviceQueue *queue)
{
	if (queue->recording == 0)
		return 0u;
	return pthread_equal(queue->recording->thread, pthread_self()) == 0 ? 1u : 0u;
}

static inline uint32_t DeviceAnyRecordingElsewhere(void)
{
	for (const SparkDeviceQueue *q = device_queues; q != 0; q = q->next) {
		if (DeviceRecordingElsewhere(q) != 0u)
			return 1u;
	}
	return 0u;
}

static inline uint32_t DeviceQueueBusyRecording(const SparkDeviceQueue *queue)
{
	return queue != 0 ? DeviceRecordingElsewhere(queue) : DeviceAnyRecordingElsewhere();
}

static inline SparkStatus DeviceAwaitRecordings(
	SparkDeviceQueue *queue, uint64_t timeout_ns, const char *operation)
{
	uint64_t started = 0u;
	SparkStatus status = queue != 0 ? DeviceQueueValid(queue, operation) : SPARK_STATUS_OK;
	while (status == SPARK_STATUS_OK && DeviceQueueBusyRecording(queue) != 0u) {
		struct timespec now;
		const struct timespec pause = { 0, DEVICE_RECORDING_POLL_NS };
		clock_gettime(CLOCK_MONOTONIC, &now);
		const uint64_t elapsed = (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
		if (started == 0u)
			started = elapsed;
		if (timeout_ns != SPARK_DEVICE_WAIT_FOREVER && elapsed - started >= timeout_ns)
			return SPARK_STATUS_PENDING;
		DeviceUnlock();
		nanosleep(&pause, 0);
		DeviceLock();
		status = DeviceReady(operation, 0);
		if (status == SPARK_STATUS_OK && queue != 0)
			status = DeviceQueueValid(queue, operation);
	}
	return status;
}

static inline SparkStatus DeviceQueueSettled(SparkDeviceQueue *queue, const char *operation)
{
	SparkStatus status = DeviceQueueValid(queue, operation);
	if (status == SPARK_STATUS_OK && queue->recording != 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, operation, queue->owner, 0, "the queue is recording a program; finish the program first");
	return status;
}

static inline SparkStatus DeviceQueueEnsureRoom(SparkDeviceQueue *queue, const char *operation)
{
	uint64_t target = 0u;
	while (queue->recording == 0 && SparkDeviceBackendQueueNeedsDrain(queue, &target) != 0u) {
		queue->waiters++;
		DeviceUnlock();
		SparkStatus status = SparkDeviceBackendQueueWait(queue, target, SPARK_DEVICE_WAIT_FOREVER);
		DeviceLock();
		queue->waiters--;
		if (status != SPARK_STATUS_OK)
			return status;
		status = DeviceReady(operation, 0);
		if (status == SPARK_STATUS_OK)
			status = DeviceQueueValid(queue, operation);
		if (status != SPARK_STATUS_OK)
			return status;
	}
	return SPARK_STATUS_OK;
}

static inline void DevicePinBuffer(const SparkDeviceBuffer *buffer, int32_t delta)
{
	SparkDeviceAllocation *a = DeviceAllocationOf(buffer);
	if (a != 0)
		a->programs = (uint32_t)((int32_t)a->programs + delta);
}

static inline void DeviceNodePins(const SparkDeviceNode *node, int32_t delta)
{
	switch (node->kind) {
	case SPARK_DEVICE_NODE_COPY:
		DevicePinBuffer(&node->buffers[1], delta);
		DevicePinBuffer(&node->buffers[0], delta);
		break;
	case SPARK_DEVICE_NODE_FILL:
		DevicePinBuffer(&node->buffers[0], delta);
		break;
	case SPARK_DEVICE_NODE_LAUNCH:
		((SparkDeviceKernel *)node->kernel)->programs = (uint32_t)((int32_t)node->kernel->programs + delta);
		for (uint32_t i = 0u; i < node->launch.binding_count; i++)
			DevicePinBuffer(node->launch.bindings[i].range.buffer, delta);
		break;
	case SPARK_DEVICE_NODE_RECORD:
	case SPARK_DEVICE_NODE_AWAIT:
		node->event->programs = (uint32_t)((int32_t)node->event->programs + delta);
		break;
	default:
		break;
	}
}

static inline void DeviceProgramRelease(SparkDeviceProgram *program)
{
	for (uint32_t i = 0u; i < program->node_count; i++)
		DeviceNodePins(&program->nodes[i], -1);
	SparkDeviceProgramFree(program);
}

static inline SparkStatus DeviceRecorded(
	SparkDeviceQueue *queue, const SparkDeviceNode *node, const char *operation)
{
	SparkDeviceProgram *program = queue->recording;
	const SparkStatus status = SparkDeviceProgramAppend(program, node, operation);
	if (status != SPARK_STATUS_OK)
		program->broken = 1u;
	else
		DeviceNodePins(&program->nodes[program->node_count - 1u], 1);
	return status;
}

static inline SparkStatus DeviceCaptured(SparkDeviceQueue *queue, SparkStatus status)
{
	if (status != SPARK_STATUS_OK)
		queue->recording->broken = 1u;
	return status;
}

static inline SparkStatus DeviceCreateQueueLocked(SparkDeviceQueue **out, const char *owner, void *native)
{
	SparkDeviceQueue *q = DevicePoolTakeQueue();
	if (q == 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "queue_create", owner, 0, "out of host memory for the queue");
	q->id = device_next_queue_id++;
	DeviceCopyText(q->owner, sizeof(q->owner), owner);
	const SparkStatus status = native != 0 ? SparkDeviceBackendQueueAdopt(q, native) : SparkDeviceBackendQueueCreate(q);
	if (status != SPARK_STATUS_OK) {
		q->id = 0u;
		return status;
	}
	q->next = device_queues;
	device_queues = q;
	*out = q;
	return SPARK_STATUS_OK;
}

static void DeviceDestroyQueueLocked(SparkDeviceQueue *queue)
{
	for (SparkDeviceQueue **link = &device_queues; *link != 0; link = &(*link)->next) {
		if (*link == queue) {
			*link = queue->next;
			break;
		}
	}
	SparkDeviceBackendQueueDestroy(queue);
	memset(queue, 0, sizeof(*queue));
}

static inline SparkStatus DeviceQueueOpen(SparkDeviceQueue **queue, const char *owner, void *native)
{
	if (queue == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "queue_create", owner, 0, "needs an output");
	*queue = 0;
	DeviceLock();
	SparkStatus status = DeviceReady("queue_create", owner);
	if (status == SPARK_STATUS_OK)
		status = DeviceCreateQueueLocked(queue, owner, native);
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceQueueCreate(SparkDeviceQueue **queue, const char *owner)
{
	return DeviceQueueOpen(queue, owner, 0);
}

static inline SparkDeviceQueue *DeviceQueueListed(const void *native)
{
	for (SparkDeviceQueue *q = device_queues; q != 0; q = q->next) {
		if ((const void *)q == native)
			return q;
	}
	return 0;
}

SparkStatus SparkDeviceQueueAdopt(SparkDeviceQueue **queue, void *native, const char *owner)
{
	if (native == 0 || queue == 0) {
		const SparkStatus refused = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "queue_adopt", owner, 0, "needs an output and the backend's own queue to adopt");
		SPARK_FAIL(refused);
	}
	DeviceLock();
	SparkStatus status = DeviceReady("queue_adopt", owner);
	SparkDeviceQueue *listed = status == SPARK_STATUS_OK ? DeviceQueueListed(native) : 0;
	if (status == SPARK_STATUS_OK && listed != 0) {
		if (listed == device_sync_queue)
			status = SparkDeviceRecordError(
				SPARK_STATUS_INVALID_ARGUMENT, "queue_adopt", owner, 0, "the synchronous copy queue belongs to the device");
		else {
			listed->borrows++;
			*queue = listed;
		}
	}
	DeviceUnlock();
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	if (listed != 0)
		return SPARK_STATUS_OK;
	return DeviceQueueOpen(queue, owner, native);
}

SparkStatus SparkDeviceQueueWait(SparkDeviceQueue *queue, uint64_t timeout_ns)
{
	uint64_t seq = 0u;
	DeviceLock();
	SparkStatus status = DeviceReady("queue_wait", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceAwaitRecordings(queue, timeout_ns, "queue_wait");
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueSettled(queue, "queue_wait");
	if (status == SPARK_STATUS_OK) {
		seq = queue->submitted;
		queue->waiters++;
	}
	DeviceUnlock();
	if (status != SPARK_STATUS_OK)
		return status;
	status = SparkDeviceBackendQueueWait(queue, seq, timeout_ns);
	DeviceLock();
	queue->waiters--;
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceQueueQuery(SparkDeviceQueue *queue)
{
	return SparkDeviceQueueWait(queue, 0u);
}

SparkStatus SparkDeviceQueueCapture(SparkDeviceQueue *queue, uint32_t capturing)
{
	DeviceLock();
	SparkStatus status = DeviceReady("queue_capture", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueSettled(queue, "queue_capture");
	if (status == SPARK_STATUS_OK)
		queue->waiters++;
	DeviceUnlock();
	if (status != SPARK_STATUS_OK)
		return status;
	status = SparkDeviceBackendQueueCapture(queue, capturing != 0u ? 1u : 0u);
	DeviceLock();
	queue->waiters--;
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceQueueDestroy(SparkDeviceQueue *queue)
{
	uint32_t borrowed = 0u;
	DeviceLock();
	if (DeviceQueueListed(queue) != 0 && queue->borrows != 0u) {
		queue->borrows--;
		borrowed = 1u;
	}
	DeviceUnlock();
	if (borrowed != 0u)
		return SPARK_STATUS_OK;
	SparkStatus status = SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
	if (status != SPARK_STATUS_OK)
		return status;
	DeviceLock();
	status = DeviceQueueSettled(queue, "queue_destroy");
	if (status == SPARK_STATUS_OK && queue == device_sync_queue)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "queue_destroy", queue->owner, 0, "the synchronous copy queue belongs to the device");
	else if (status == SPARK_STATUS_OK && (queue->waiters != 0u || queue->borrows != 0u))
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "queue_destroy", queue->owner, 0, "another thread is still waiting on or borrowing the queue");
	else if (status == SPARK_STATUS_OK)
		DeviceDestroyQueueLocked(queue);
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceQueueHostCallback(
	SparkDeviceQueue *queue, SparkDeviceHostFunction function, void *context)
{
	if (function == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "host_callback", 0, 0, "needs a function");
	DeviceLock();
	SparkStatus status = DeviceReady("host_callback", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueValid(queue, "host_callback");
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueEnsureRoom(queue, "host_callback");
	if (status == SPARK_STATUS_OK && queue->recording != 0) {
		SparkDeviceNode node;
		memset(&node, 0, sizeof(node));
		node.kind = SPARK_DEVICE_NODE_HOST;
		node.function = function;
		node.context = context;
		status = DeviceRecorded(queue, &node, "host_callback");
		if (status == SPARK_STATUS_OK && queue->recording->native != 0u)
			status = DeviceCaptured(queue, SparkDeviceBackendQueueHostCallback(queue, function, context));
	} else if (status == SPARK_STATUS_OK) {
		queue->submitted++;
		status = SparkDeviceBackendQueueHostCallback(queue, function, context);
		if (status != SPARK_STATUS_OK)
			queue->submitted--;
	}
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceSynchronize(uint64_t timeout_ns)
{
	SparkDeviceQueue *queues[DEVICE_MAX_QUEUES];
	uint64_t sequences[DEVICE_MAX_QUEUES];
	uint32_t count = 0u;
	DeviceLock();
	SparkStatus status = DeviceReady("synchronize", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceAwaitRecordings(0, timeout_ns, "synchronize");
	for (SparkDeviceQueue *q = device_queues; status == SPARK_STATUS_OK && q != 0; q = q->next) {
		if (q->recording != 0)
			status = SparkDeviceRecordError(
				SPARK_STATUS_BUSY, "synchronize", q->owner, 0, "a queue is recording a program; finish the program first");
		else {
			queues[count] = q;
			sequences[count] = q->submitted;
			q->waiters++;
			count++;
		}
	}
	if (status != SPARK_STATUS_OK) {
		for (uint32_t i = 0u; i < count; i++)
			queues[i]->waiters--;
		count = 0u;
	}
	DeviceUnlock();
	if (status == SPARK_STATUS_OK && count != 0u) {
		for (uint32_t i = 0u; status == SPARK_STATUS_OK && i < count; i++)
			status = SparkDeviceBackendQueueWait(queues[i], sequences[i], timeout_ns);
		DeviceLock();
		for (uint32_t i = 0u; i < count; i++)
			queues[i]->waiters--;
		DeviceUnlock();
	}
	return status;
}

SparkStatus SparkDeviceEventCreate(SparkDeviceEvent **out_ev)
{
	if (out_ev == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "event_create", 0, 0, "needs an output");
	*out_ev = 0;
	DeviceLock();
	SparkStatus status = DeviceReady("event_create", 0);
	SparkDeviceEvent *created = status == SPARK_STATUS_OK ? DevicePoolTakeEvent() : 0;
	if (status == SPARK_STATUS_OK && created == 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "event_create", 0, 0, "out of host memory for the event");
	if (status == SPARK_STATUS_OK) {
		created->id = device_next_event_id++;
		status = SparkDeviceBackendEventCreate(created);
		if (status != SPARK_STATUS_OK)
			created->id = 0u;
		else {
			device_live_events++;
			*out_ev = created;
		}
	}
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceEventDestroy(SparkDeviceEvent *ev)
{
	if (ev == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "event_destroy", 0, 0, "needs a live event");
	DeviceLock();
	SparkStatus status = SPARK_STATUS_OK;
	if (ev->id == 0u)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "event_destroy", 0, 0, "needs a live event");
	else if (DeviceStampsBusy(ev->stamps) != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "event_destroy", 0, 0, "a queue that records or waits on the event has not passed it");
	else if (ev->programs != 0u || ev->waiters != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "event_destroy", 0, 0, "a program or waiter still uses the event");
	else {
		SparkDeviceBackendEventDestroy(ev);
		memset(ev, 0, sizeof(*ev));
		device_live_events--;
	}
	DeviceUnlock();
	return status;
}

static inline SparkStatus DeviceEventDispatchRecord(
	SparkDeviceEvent *ev, SparkDeviceQueue *queue, int32_t slot)
{
	if (queue->recording != 0) {
		SparkDeviceNode node;
		memset(&node, 0, sizeof(node));
		node.kind = SPARK_DEVICE_NODE_RECORD;
		node.event = ev;
		SparkStatus status = DeviceRecorded(queue, &node, "event_record");
		if (status == SPARK_STATUS_OK && queue->recording->native != 0u)
			status = DeviceCaptured(queue, SparkDeviceBackendEventRecord(ev, queue));
		return status;
	}
	queue->submitted++;
	SparkStatus status = SparkDeviceBackendEventRecord(ev, queue);
	if (status != SPARK_STATUS_OK)
		queue->submitted--;
	else {
		ev->queue_id = queue->id;
		ev->sequence = queue->submitted;
		ev->recorded = 1u;
		DeviceStampAt(ev->stamps, slot, queue->id, queue->submitted);
	}
	return status;
}

SparkStatus SparkDeviceEventRecord(SparkDeviceEvent *ev, SparkDeviceQueue *queue)
{
	if (ev == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "event_record", 0, 0, "needs a live event");
	DeviceLock();
	SparkStatus status = DeviceReady("event_record", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueValid(queue, "event_record");
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueEnsureRoom(queue, "event_record");
	if (status == SPARK_STATUS_OK && ev->id == 0u)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "event_record", 0, 0, "needs a live event");
	int32_t slot = status == SPARK_STATUS_OK ? DeviceStampsSlot(ev->stamps, queue->id) : -1;
	if (status == SPARK_STATUS_OK && slot < 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "event_record", queue->owner, 0, "the event is in flight on too many queues");
	if (status == SPARK_STATUS_OK)
		status = DeviceEventDispatchRecord(ev, queue, slot);
	DeviceUnlock();
	return status;
}

static inline SparkStatus DeviceEventDispatchWait(
	SparkDeviceQueue *queue, SparkDeviceEvent *ev, int32_t slot)
{
	if (queue->recording != 0) {
		SparkDeviceNode node;
		memset(&node, 0, sizeof(node));
		node.kind = SPARK_DEVICE_NODE_AWAIT;
		node.event = ev;
		SparkStatus status = DeviceRecorded(queue, &node, "queue_wait_event");
		if (status == SPARK_STATUS_OK && queue->recording->native != 0u)
			status = DeviceCaptured(queue, SparkDeviceBackendQueueWaitEvent(queue, ev));
		return status;
	}
	if (ev->recorded == 0u)
		return SPARK_STATUS_OK;
	queue->submitted++;
	SparkStatus status = SparkDeviceBackendQueueWaitEvent(queue, ev);
	if (status != SPARK_STATUS_OK)
		queue->submitted--;
	else
		DeviceStampAt(ev->stamps, slot, queue->id, queue->submitted);
	return status;
}

SparkStatus SparkDeviceQueueWaitEvent(SparkDeviceQueue *queue, SparkDeviceEvent *ev)
{
	if (ev == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "queue_wait_event", 0, 0, "needs a live event");
	DeviceLock();
	SparkStatus status = DeviceReady("queue_wait_event", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueValid(queue, "queue_wait_event");
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueEnsureRoom(queue, "queue_wait_event");
	if (status == SPARK_STATUS_OK && ev->id == 0u)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "queue_wait_event", 0, 0, "needs a live event");
	int32_t slot = -1;
	if (status == SPARK_STATUS_OK && ev->recorded != 0u) {
		slot = DeviceStampsSlot(ev->stamps, queue->id);
		if (slot < 0)
			status = SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED,
				"queue_wait_event",
				queue->owner,
				0,
				"the event is in flight on too many queues");
	}
	if (status == SPARK_STATUS_OK)
		status = DeviceEventDispatchWait(queue, ev, slot);
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceEventWait(SparkDeviceEvent *ev, uint64_t timeout_ns)
{
	uint32_t recorded = 0u;
	if (ev == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "event_wait", 0, 0, "needs a live event");
	DeviceLock();
	SparkStatus status = DeviceReady("event_wait", 0);
	if (status == SPARK_STATUS_OK && ev->id == 0u)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "event_wait", 0, 0, "needs a live event");
	if (status == SPARK_STATUS_OK) {
		recorded = ev->recorded;
		if (recorded != 0u)
			ev->waiters++;
	}
	DeviceUnlock();
	if (status != SPARK_STATUS_OK || recorded == 0u)
		return status;
	status = SparkDeviceBackendEventWait(ev, timeout_ns);
	DeviceLock();
	ev->waiters--;
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceEventQuery(SparkDeviceEvent *ev)
{
	return SparkDeviceEventWait(ev, 0u);
}

SparkStatus SparkDeviceEventElapsed(SparkDeviceEvent *start, SparkDeviceEvent *stop, uint64_t *nanoseconds)
{
	if (start == 0 || stop == 0 || nanoseconds == 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "event_elapsed", 0, 0, "needs two recorded events and an output");
	DeviceLock();
	SparkStatus status = DeviceReady("event_elapsed", 0);
	if (status == SPARK_STATUS_OK && (start->id == 0u || stop->id == 0u))
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "event_elapsed", 0, 0, "needs two recorded events and an output");
	if (status == SPARK_STATUS_OK && (start->recorded == 0u || stop->recorded == 0u))
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "event_elapsed", 0, 0, "needs two recorded events and an output");
	if (status == SPARK_STATUS_OK) {
		start->waiters++;
		stop->waiters++;
	}
	DeviceUnlock();
	if (status != SPARK_STATUS_OK)
		return status;
	status = SparkDeviceBackendEventWait(start, 0u);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceBackendEventWait(stop, 0u);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceBackendEventElapsed(start, stop, nanoseconds);
	DeviceLock();
	start->waiters--;
	stop->waiters--;
	DeviceUnlock();
	return status;
}

#endif
