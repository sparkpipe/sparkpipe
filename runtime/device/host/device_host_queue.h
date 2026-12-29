#ifndef SPARKPIPE_DEVICE_HOST_QUEUE_H
#define SPARKPIPE_DEVICE_HOST_QUEUE_H

static HostOperation *HostOpTake(void)
{
	const int32_t idx = HostClaimSlot(
		&host_op_cursor, HOST_OP_SLOTS, (uint8_t *)host_op_pool, sizeof(host_op_pool[0]));
	if (idx < 0)
		return 0;
	HostOperation *op = &host_op_pool[idx];
	op->kind = HOST_OP_COPY;
	op->value = 0u;
	op->sequence = 0u;
	op->bytes = 0u;
	op->generation = 0u;
	op->destination = 0;
	op->source = 0;
	op->function = 0;
	op->context = 0;
	op->event = 0;
	atomic_store_explicit(&op->next, (HostOperation *)0, memory_order_relaxed);
	return op;
}

static HostQueue *HostQueueTake(void)
{
	const int32_t idx = HostClaimSlot(
		&host_queue_cursor, HOST_QUEUE_SLOTS, (uint8_t *)host_queue_pool, sizeof(host_queue_pool[0]));
	if (idx < 0)
		return 0;
	HostQueue *q = &host_queue_pool[idx];
	atomic_store_explicit(&q->stop, 0u, memory_order_relaxed);
	atomic_store_explicit(&q->wake_seq, 0u, memory_order_relaxed);
	atomic_store_explicit(&q->done_seq, 0u, memory_order_relaxed);
	atomic_store_explicit(&q->completed, 0u, memory_order_relaxed);
	atomic_store_explicit(&q->stub.next, (HostOperation *)0, memory_order_relaxed);
	q->head = &q->stub;
	atomic_store_explicit(&q->tail, &q->stub, memory_order_relaxed);
	return q;
}

static HostEvent *HostEventTake(void)
{
	const int32_t idx = HostClaimSlot(
		&host_event_cursor, HOST_EVENT_SLOTS, (uint8_t *)host_event_pool, sizeof(host_event_pool[0]));
	if (idx < 0)
		return 0;
	HostEvent *ev = &host_event_pool[idx];
	atomic_store_explicit(&ev->inflight, 0u, memory_order_relaxed);
	atomic_store_explicit(&ev->wake_seq, 0u, memory_order_relaxed);
	atomic_store_explicit(&ev->recorded, 0u, memory_order_relaxed);
	atomic_store_explicit(&ev->completed, 0u, memory_order_relaxed);
	atomic_store_explicit(&ev->timestamp_ns, 0u, memory_order_relaxed);
	return ev;
}

static void HostQueuePushNode(HostQueue *q, HostOperation *node)
{
	atomic_store_explicit(&node->next, (HostOperation *)0, memory_order_relaxed);
	HostOperation *prev = atomic_exchange_explicit(&q->tail, node, memory_order_acq_rel);
	atomic_store_explicit(&prev->next, node, memory_order_release);
}

static HostOperation *HostQueueWaitNext(HostOperation *node)
{
	HostOperation *next = atomic_load_explicit(&node->next, memory_order_acquire);
	while (next == 0) {
		sched_yield();
		next = atomic_load_explicit(&node->next, memory_order_acquire);
	}
	return next;
}

static HostOperation *HostQueuePop(HostQueue *q)
{
	HostOperation *head = q->head;
	HostOperation *next = atomic_load_explicit(&head->next, memory_order_acquire);
	if (head == &q->stub) {
		if (next == 0) {
			if (atomic_load_explicit(&q->tail, memory_order_acquire) == &q->stub)
				return 0;
			next = HostQueueWaitNext(head);
		}
		q->head = next;
		head = next;
		next = atomic_load_explicit(&head->next, memory_order_acquire);
	}
	if (next != 0) {
		q->head = next;
		return head;
	}
	if (atomic_load_explicit(&q->tail, memory_order_acquire) == head)
		HostQueuePushNode(q, &q->stub);
	q->head = HostQueueWaitNext(head);
	return head;
}

static void HostPublishQueueDone(HostQueue *q, uint64_t seq)
{
	uint64_t cur = atomic_load_explicit(&q->completed, memory_order_relaxed);
	while (cur < seq && !atomic_compare_exchange_weak_explicit(
			&q->completed, &cur, seq, memory_order_release, memory_order_relaxed)) {
	}
	atomic_fetch_add_explicit(&q->done_seq, 1u, memory_order_release);
	HostFutexWake(&q->done_seq);
}

static void HostCompleteRecord(HostQueue *q, const HostOperation *op)
{
	HostEvent *ev = op->event;
	atomic_fetch_add_explicit(&ev->inflight, 1u, memory_order_acq_rel);
	if (atomic_load_explicit(&ev->completed, memory_order_acquire) < op->generation) {
		const uint64_t now = SparkMonotonicNs();
		uint64_t ts = atomic_load_explicit(&ev->timestamp_ns, memory_order_relaxed);
		while (now > ts && !atomic_compare_exchange_weak_explicit(
				&ev->timestamp_ns, &ts, now, memory_order_release, memory_order_relaxed)) {
		}
		uint64_t cur = atomic_load_explicit(&ev->completed, memory_order_acquire);
		while (cur < op->generation && !atomic_compare_exchange_weak_explicit(
				&ev->completed, &cur, op->generation, memory_order_release, memory_order_acquire)) {
		}
	}
	HostPublishQueueDone(q, op->sequence);
	atomic_fetch_add_explicit(&ev->wake_seq, 1u, memory_order_release);
	HostFutexWake(&ev->wake_seq);
	atomic_fetch_sub_explicit(&ev->inflight, 1u, memory_order_release);
}

static void HostRelaxedCopy(uint8_t *dst, const uint8_t *src, uint64_t bytes)
{
	uint64_t i = 0u;
	if ((((uintptr_t)dst | (uintptr_t)src) & 7u) == 0u) {
		for (; i + 8u <= bytes; i += 8u) {
			const uint64_t v = __atomic_load_n((const uint64_t *)(const void *)(src + i), __ATOMIC_RELAXED);
			__atomic_store_n((uint64_t *)(void *)(dst + i), v, __ATOMIC_RELAXED);
		}
	}
	for (; i < bytes; i++)
		__atomic_store_n(&dst[i], __atomic_load_n(&src[i], __ATOMIC_RELAXED), __ATOMIC_RELAXED);
}

static void HostRelaxedFill(uint8_t *dst, uint8_t value, uint64_t bytes)
{
	uint64_t i = 0u;
	const uint64_t w = (uint64_t)value * 0x0101010101010101ull;
	if (((uintptr_t)dst & 7u) == 0u) {
		for (; i + 8u <= bytes; i += 8u)
			__atomic_store_n((uint64_t *)(void *)(dst + i), w, __ATOMIC_RELAXED);
	}
	for (; i < bytes; i++)
		__atomic_store_n(&dst[i], value, __ATOMIC_RELAXED);
}

static void HostRun(HostQueue *q, const HostOperation *op)
{
	if (op->kind == HOST_OP_COPY) {
		HostRelaxedCopy(op->destination, op->source, op->bytes);
	} else if (op->kind == HOST_OP_FILL) {
		HostRelaxedFill(op->destination, op->value, op->bytes);
	} else if (op->kind == HOST_OP_CALLBACK) {
		op->function(op->context);
	} else if (op->kind == HOST_OP_RECORD) {
		HostCompleteRecord(q, op);
	} else if (op->kind == HOST_OP_WAIT) {
		_Atomic uint64_t goal = op->generation;
		(void)HostWaitCounter(&op->event->completed, &op->event->wake_seq, &goal, SPARK_DEVICE_WAIT_FOREVER);
	}
}

static void *HostWorker(void *argument)
{
	HostQueue *q = (HostQueue *)argument;
	for (;;) {
		const uint32_t seq = atomic_load_explicit(&q->wake_seq, memory_order_acquire);
		HostOperation *op = HostQueuePop(q);
		if (op != 0) {
			const uint64_t done = op->sequence;
			HostRun(q, op);
			atomic_store_explicit(&op->used, 0u, memory_order_release);
			HostPublishQueueDone(q, done);
			continue;
		}
		if (atomic_load_explicit(&q->stop, memory_order_acquire) != 0u) {
			op = HostQueuePop(q);
			if (op == 0)
				break;
			const uint64_t done = op->sequence;
			HostRun(q, op);
			atomic_store_explicit(&op->used, 0u, memory_order_release);
			HostPublishQueueDone(q, done);
			continue;
		}
		HostFutexWait(&q->wake_seq, seq, SPARK_DEVICE_WAIT_FOREVER);
	}
	return 0;
}

SparkStatus SparkDeviceBackendQueueCreate(SparkDeviceQueue *queue)
{
	HostQueue *host = HostQueueTake();
	if (host == 0)
		return HostOom("queue_create", queue->owner);
	const int32_t err = (int32_t)pthread_create(&host->thread, 0, HostWorker, host);
	if (err != 0) {
		atomic_store_explicit(&host->used, 0u, memory_order_release);
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "queue_create", queue->owner, err, "cannot start the queue worker");
	}
	queue->backend = host;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendQueueAdopt(SparkDeviceQueue *queue, void *native)
{
	(void)native;
	return HostUnsup("queue_adopt", queue->owner, "the host backend runs only the queues it created");
}

void SparkDeviceBackendQueueDestroy(SparkDeviceQueue *queue)
{
	HostQueue *host = (HostQueue *)queue->backend;
	if (host == 0)
		return;
	atomic_store_explicit(&host->stop, 1u, memory_order_release);
	atomic_fetch_add_explicit(&host->wake_seq, 1u, memory_order_release);
	HostFutexWake(&host->wake_seq);
	(void)pthread_join(host->thread, 0);
	atomic_store_explicit(&host->used, 0u, memory_order_release);
	queue->backend = 0;
}

static void HostSubmitClaimed(SparkDeviceQueue *queue, HostOperation *op)
{
	HostQueue *host = (HostQueue *)queue->backend;
	op->sequence = queue->submitted;
	HostQueuePushNode(host, op);
	atomic_fetch_add_explicit(&host->wake_seq, 1u, memory_order_release);
	HostFutexWake(&host->wake_seq);
}

SparkStatus SparkBackendCopy(SparkDeviceQueue *queue, const SparkBackendCopySpec *spec)
{
	HostOperation *op = HostOpTake();
	if (op == 0)
		return HostOom("copy", queue->owner);
	op->kind = HOST_OP_COPY;
	op->destination = ((HostAllocation *)spec->destination->backend)->data + spec->destination_offset;
	op->source = ((HostAllocation *)spec->source->backend)->data + spec->source_offset;
	op->bytes = spec->bytes;
	HostSubmitClaimed(queue, op);
	return SPARK_STATUS_OK;
}

SparkStatus SparkBackendCopyMap(SparkDeviceQueue *queue, const SparkBackendCopySpec *spec)
{
	HostOperation *op = HostOpTake();
	if (op == 0)
		return HostOom("copy_addresses", queue->owner);
	op->kind = HOST_OP_COPY;
	op->destination = spec->destination != 0
		? ((HostAllocation *)spec->destination->backend)->data + spec->destination_offset
		: (uint8_t *)(uintptr_t)spec->destination_offset;
	op->source = spec->source != 0
		? ((HostAllocation *)spec->source->backend)->data + spec->source_offset
		: (const uint8_t *)(uintptr_t)spec->source_offset;
	op->bytes = spec->bytes;
	HostSubmitClaimed(queue, op);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendFill(
	SparkDeviceQueue *queue, const SparkDeviceAllocation *destination,
	uint64_t offset, uint8_t value, uint64_t bytes)
{
	HostOperation *op = HostOpTake();
	if (op == 0)
		return HostOom("fill", queue->owner);
	op->kind = HOST_OP_FILL;
	op->destination = ((HostAllocation *)destination->backend)->data + offset;
	op->value = value;
	op->bytes = bytes;
	HostSubmitClaimed(queue, op);
	return SPARK_STATUS_OK;
}

SparkStatus SparkBackendQueueCallback(
	SparkDeviceQueue *queue, SparkDeviceHostFunction function, void *context)
{
	HostOperation *op = HostOpTake();
	if (op == 0)
		return HostOom("host_callback", queue->owner);
	op->kind = HOST_OP_CALLBACK;
	op->function = function;
	op->context = context;
	HostSubmitClaimed(queue, op);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendQueueWait(SparkDeviceQueue *queue, uint64_t sequence, uint64_t timeout_ns)
{
	HostQueue *host = (HostQueue *)queue->backend;
	_Atomic uint64_t goal = sequence;
	return HostWaitCounter(&host->completed, &host->done_seq, &goal, timeout_ns);
}

SparkStatus SparkDeviceBackendQueueCapture(SparkDeviceQueue *queue, uint32_t capturing)
{
	(void)capturing;
	return HostUnsup("queue_capture", queue->owner, "the host backend records no queue into a graph");
}

uint32_t SparkBackendQueueDrain(SparkDeviceQueue *queue, uint64_t *target_sequence)
{
	(void)queue;
	(void)target_sequence;
	return 0u;
}

uint64_t SparkDeviceBackendQueueCompleted(SparkDeviceQueue *queue)
{
	const HostQueue *host = (const HostQueue *)queue->backend;
	return atomic_load_explicit(&host->completed, memory_order_acquire);
}

SparkStatus SparkDeviceBackendEventCreate(SparkDeviceEvent *event)
{
	HostEvent *host = HostEventTake();
	if (host == 0)
		return HostOom("event_create", "");
	event->backend = host;
	return SPARK_STATUS_OK;
}

void SparkDeviceBackendEventDestroy(SparkDeviceEvent *event)
{
	HostEvent *host = (HostEvent *)event->backend;
	if (host == 0)
		return;
	while (atomic_load_explicit(&host->inflight, memory_order_acquire) != 0u)
		sched_yield();
	atomic_store_explicit(&host->used, 0u, memory_order_release);
	event->backend = 0;
}

SparkStatus SparkDeviceBackendEventRecord(SparkDeviceEvent *event, SparkDeviceQueue *queue)
{
	HostEvent *host = (HostEvent *)event->backend;
	HostOperation *op = HostOpTake();
	if (op == 0)
		return HostOom("event_record", queue->owner);
	op->kind = HOST_OP_RECORD;
	op->event = host;
	op->generation = atomic_fetch_add_explicit(&host->recorded, 1ull, memory_order_acq_rel) + 1ull;
	HostSubmitClaimed(queue, op);
	return SPARK_STATUS_OK;
}

SparkStatus SparkBackendQueueWaitEvt(SparkDeviceQueue *queue, SparkDeviceEvent *event)
{
	HostEvent *host = (HostEvent *)event->backend;
	HostOperation *op = HostOpTake();
	if (op == 0)
		return HostOom("queue_wait_event", queue->owner);
	op->kind = HOST_OP_WAIT;
	op->event = host;
	op->generation = atomic_load_explicit(&host->recorded, memory_order_acquire);
	HostSubmitClaimed(queue, op);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendEventWait(SparkDeviceEvent *event, uint64_t timeout_ns)
{
	HostEvent *host = (HostEvent *)event->backend;
	const SparkStatus st = HostWaitCounter(&host->completed, &host->wake_seq, &host->recorded, timeout_ns);
	if (st == SPARK_STATUS_OK) {
		while (atomic_load_explicit(&host->inflight, memory_order_acquire) != 0u)
			sched_yield();
	}
	return st;
}

SparkStatus SparkDeviceBackendEventElapsed(
	SparkDeviceEvent *start, SparkDeviceEvent *stop, uint64_t *nanoseconds)
{
	const HostEvent *first = (const HostEvent *)start->backend;
	const HostEvent *second = (const HostEvent *)stop->backend;
	const uint64_t begin = atomic_load_explicit(&first->timestamp_ns, memory_order_acquire);
	const uint64_t end = atomic_load_explicit(&second->timestamp_ns, memory_order_acquire);
	if (end < begin)
		return HostBad("event_elapsed", "", 0, "the stop event completed before the start event");
	*nanoseconds = end - begin;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendLibraryLoad(SparkDeviceLibrary *library, const char *path)
{
	(void)path;
	return HostUnsup("library_load", library->owner, "the host backend loads no device kernel libraries");
}

void SparkDeviceBackendLibraryUnload(SparkDeviceLibrary *library)
{
	library->backend = 0;
}

SparkStatus SparkBackendKernelShort(
	SparkDeviceLibrary *library, const char *name,
	char short_name[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u])
{
	(void)library;
	(void)name;
	(void)short_name;
	return HostUnsup("kernel_create", 0, "the host backend takes kernel names of at most 64 bytes");
}

SparkStatus SparkDeviceBackendKernelCreate(SparkDeviceKernel *kernel, const char *name)
{
	(void)kernel;
	return HostUnsup("kernel_create", name, "the host backend creates no device kernels");
}

void SparkDeviceBackendKernelDestroy(SparkDeviceKernel *kernel)
{
	kernel->backend = 0;
}

SparkStatus SparkDeviceBackendKernelLaunch(
	SparkDeviceQueue *queue, const SparkDeviceKernel *kernel,
	const SparkDeviceLaunch *launch, SparkDeviceAllocation *const *allocations)
{
	(void)queue;
	(void)launch;
	(void)allocations;
	return HostUnsup("kernel_launch", kernel->name, "the host backend launches no device kernels");
}

uint32_t SparkDeviceBackendProgramNative(void)
{
	return 0u;
}

SparkStatus SparkDeviceBackendProgramReplay(SparkDeviceQueue *queue)
{
	(void)queue;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendProgramBegin(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	(void)queue;
	(void)program;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendProgramPatch(
	SparkDeviceQueue *queue, SparkDeviceProgram *program, SparkDevicePlace *place)
{
	(void)queue;
	(void)place;
	return SparkDeviceRecordError(
		SPARK_STATUS_INTERNAL_ERROR, "program_patch", program->name, 0,
		"this backend records programs in the device layer");
}

SparkStatus SparkDeviceBackendProgramEnd(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	(void)queue;
	return SparkDeviceRecordError(
		SPARK_STATUS_INTERNAL_ERROR, "program_finish", program->name, 0,
		"this backend records programs in the device layer");
}

SparkStatus SparkDeviceBackendProgramRun(
	SparkDeviceProgram *program, SparkDeviceQueue *queue, const uint64_t *values)
{
	(void)queue;
	(void)values;
	return SparkDeviceRecordError(
		SPARK_STATUS_INTERNAL_ERROR, "program_run", program->name, 0,
		"this backend replays programs in the device layer");
}

uint32_t SparkBackendProgCopies(void)
{
	return 0u;
}

SparkStatus SparkDeviceBackendProgramCompile(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	(void)queue;
	(void)program;
	return SPARK_STATUS_OK;
}

void SparkDeviceBackendProgramRelease(SparkDeviceProgram *program)
{
	(void)program;
}

uint32_t SparkBackendTmapOnDev(void)
{
	return 0u;
}

SparkStatus SparkBackendTmapEncode(
	const SparkDeviceTensorMapRequest *requests, uint32_t count,
	SparkDeviceTensorMap *maps, const char *owner)
{
	(void)requests;
	(void)count;
	(void)maps;
	return HostUnsup("tensor_map", owner, "the host backend has no tensor maps");
}

#endif
