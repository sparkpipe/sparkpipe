#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_gpu.h"
#include "runtime/device/nvrm/nvrm_wait.h"
#include "class/clc361.h"
#include "class/clc56f.h"
#include "class/clc96f.h"
#include "classes/compute/clcec0.h"

#define SUBMIT_HOST_SUBCHANNEL 0u
#define SUBMIT_COMPUTE_SUBCHANNEL 1u
#define SUBMIT_METHOD_COUNT_MAX 8191u
#define SUBMIT_ENTRY_LEVEL_BIT 41u
#define SUBMIT_ENTRY_LENGTH_SHIFT 42u
#define SUBMIT_SEMAPHORE_WORDS 5u

#define SUBMIT_TRY(call) \
	do { \
		const SparkStatus submit_status = (call); \
		if (submit_status != SPARK_STATUS_OK) \
			SPARK_FAIL(submit_status); \
	} while (0)

#define SUBMIT_REFUSE(code, text) \
	do { \
		const SparkStatus submit_status = SparkDeviceRecordError((code), "submit", owner, 0, (text)); \
		SPARK_FAIL(submit_status); \
	} while (0)

static void SubmitStoreFence(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dsb st" ::: "memory");
#else
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

uint64_t SparkNvrmChannelCompleted(const SparkNvrmChannel *channel)
{
	return __atomic_load_n((const volatile uint64_t *)(const void *)channel->fence.cpu, __ATOMIC_ACQUIRE);
}

SparkStatus SparkNvrmWaitValue(
	const volatile uint64_t *semaphore,
	uint64_t value,
	uint64_t timeout_ns,
	const char *operation,
	const char *owner)
{
	SparkNvrmWait wait;
	int32_t expired = 0;
	SparkNvrmWaitBegin(&wait);
	while (__atomic_load_n(semaphore, __ATOMIC_ACQUIRE) < value) {
		expired = SparkNvrmWaitPace(&wait, timeout_ns);
		if (expired != 0) {
			break;
		}
	}
	SparkNvrmWaitEnd(&wait);
	if (expired != 0) {
		char text[96];
		const uint64_t current = __atomic_load_n(semaphore, __ATOMIC_ACQUIRE);
		SparkStatus status;
		snprintf(
			text,
			sizeof(text),
			"the GPU did not reach %" PRIu64 " (at %" PRIu64 ") in time",
			value,
			current);
		status = SparkDeviceRecordError(SPARK_STATUS_IO_ERROR, operation, owner, 0, text);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmWaitFence(
	const SparkNvrmChannel *channel,
	uint64_t value,
	uint64_t timeout_ns,
	const char *operation,
	const char *owner)
{
	SparkNvrmWait wait;
	SparkNvrmFault fault;
	uint32_t faulted = 0u;
	int32_t expired = 0;
	SparkNvrmWaitBegin(&wait);
	while (SparkNvrmChannelCompleted(channel) < value) {
		expired = SparkNvrmWaitPace(&wait, timeout_ns);
		if (expired != 0) {
			break;
		}
		if (SparkNvrmWaitDue(&wait, SPARK_NVRM_WAIT_WATCH_NS) != 0) {
			faulted = SparkNvrmChannelFault(channel, &fault);
			if (faulted != 0u) {
				break;
			}
		}
	}
	SparkNvrmWaitEnd(&wait);
	if (faulted == 0u && expired != 0) {
		faulted = SparkNvrmChannelFault(channel, &fault);
	}
	if (faulted != 0u) {
		char text[128];
		SparkStatus status;
		SparkNvrmFaultText(&fault, text, sizeof(text));
		status = SparkDeviceRecordError(
			SPARK_STATUS_IO_ERROR, operation, owner, (int32_t)fault.code, text);
		SPARK_FAIL(status);
	}
	if (expired != 0) {
		return SparkNvrmWaitValue(
			(const volatile uint64_t *)(void *)channel->fence.cpu, value, 0u, operation, owner);
	}
	return SPARK_STATUS_OK;
}

static void SubmitRetire(SparkNvrmChannel *channel)
{
	const uint64_t completed = SparkNvrmChannelCompleted(channel);
	while (channel->segment_count != 0u && channel->segments[channel->segment_head].value <= completed) {
		channel->segment_head = (channel->segment_head + 1u) % SPARK_NVRM_CHANNEL_ENTRIES;
		channel->segment_count--;
	}
}

static SparkStatus SubmitRetireOldest(SparkNvrmChannel *channel, const char *owner)
{
	const SparkNvrmSegment *oldest = &channel->segments[channel->segment_head];
	SUBMIT_TRY(SparkNvrmWaitFence(channel, oldest->value, SPARK_NVRM_WAIT_TIMEOUT_NS, "submit", owner));
	channel->segment_head = (channel->segment_head + 1u) % SPARK_NVRM_CHANNEL_ENTRIES;
	channel->segment_count--;
	return SPARK_STATUS_OK;
}

static uint32_t SubmitFree(const SparkNvrmChannel *channel, uint64_t start, uint64_t end)
{
	uint64_t tail;
	if (channel->segment_count == 0u) {
		return 1u;
	}
	tail = channel->segments[channel->segment_head].start;
	if (tail < channel->push_submitted) {
		return start >= channel->push_submitted || end <= tail ? 1u : 0u;
	}
	if (tail > channel->push_submitted) {
		return start >= channel->push_submitted && end <= tail ? 1u : 0u;
	}
	return 0u;
}

static SparkStatus SubmitRoom(SparkNvrmChannel *channel, uint64_t start, uint64_t end, const char *owner)
{
	if (SubmitFree(channel, start, end) != 0u) {
		return SPARK_STATUS_OK;
	}
	SubmitRetire(channel);
	while (SubmitFree(channel, start, end) == 0u) {
		SUBMIT_TRY(SubmitRetireOldest(channel, owner));
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SubmitSpace(SparkNvrmChannel *channel, uint64_t bytes, const char *owner)
{
	const uint64_t open = channel->push_used - channel->push_submitted;
	if (open + bytes > channel->push.bytes) {
		SUBMIT_REFUSE(
			SPARK_STATUS_CAPACITY_EXCEEDED,
			"the methods since the last submission do not fit the push buffer");
	}
	if (channel->push_used + bytes <= channel->push.bytes) {
		return SubmitRoom(channel, channel->push_used, channel->push_used + bytes, owner);
	}
	SUBMIT_TRY(SubmitRoom(channel, 0u, open + bytes, owner));
	memmove(channel->push.cpu, channel->push.cpu + channel->push_submitted, (size_t)open);
	channel->push_submitted = 0u;
	channel->push_used = open;
	return SPARK_STATUS_OK;
}

uint32_t SparkNvrmMethodHeader(uint32_t subchannel, uint32_t method, uint32_t count)
{
	return (uint32_t)(
		SPARK_NVRM_VALUE(NVC56F_DMA_SEC_OP, NVC56F_DMA_SEC_OP_INC_METHOD) |
		SPARK_NVRM_VALUE(NVC56F_DMA_METHOD_COUNT, count) |
		SPARK_NVRM_VALUE(NVC56F_DMA_METHOD_SUBCHANNEL, subchannel) |
		SPARK_NVRM_VALUE(NVC56F_DMA_METHOD_ADDRESS, method >> 2));
}

void SparkNvrmWaitIdleWords(uint32_t *words)
{
	words[0] = SparkNvrmMethodHeader(SUBMIT_COMPUTE_SUBCHANNEL, NVCEC0_WAIT_FOR_IDLE, 1u);
	words[1] = 0u;
}

SparkStatus SparkNvrmPushMethod(const SparkNvrmMethodPush *push, const char *owner)
{
	SparkNvrmChannel *channel = push->channel;
	uint32_t *at;
	const uint64_t bytes = sizeof(uint32_t) * ((uint64_t)push->count + 1u);
	if (push->count == 0u || push->count > SUBMIT_METHOD_COUNT_MAX ||
		(push->method & 3u) != 0u || push->subchannel > 7u) {
		SUBMIT_REFUSE(
			SPARK_STATUS_INVALID_ARGUMENT,
			"a method needs 1 to 8191 words, a word-aligned address and a subchannel below 8");
	}
	SUBMIT_TRY(SubmitSpace(channel, bytes, owner));
	at = (uint32_t *)(void *)(channel->push.cpu + channel->push_used);
	at[0] = SparkNvrmMethodHeader(push->subchannel, push->method, push->count);
	memcpy(at + 1, push->values, (size_t)push->count * sizeof(*push->values));
	channel->push_used += bytes;
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmPushWords(
	SparkNvrmChannel *channel,
	const uint32_t *words,
	uint32_t count,
	const char *owner)
{
	const uint64_t bytes = sizeof(uint32_t) * (uint64_t)count;
	if (count == 0u || words == 0) {
		SUBMIT_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "push words needs at least one word");
	}
	SUBMIT_TRY(SubmitSpace(channel, bytes, owner));
	memcpy(channel->push.cpu + channel->push_used, words, (size_t)bytes);
	channel->push_used += bytes;
	return SPARK_STATUS_OK;
}

static uint32_t SubmitExecute(SparkNvrmSemaphoreOperation operation)
{
	uint32_t execute = (uint32_t)SPARK_NVRM_VALUE(
		NVC56F_SEM_EXECUTE_PAYLOAD_SIZE, NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT);
	if (operation == SPARK_NVRM_SEMAPHORE_ACQUIRE) {
		return execute | (uint32_t)SPARK_NVRM_VALUE(
			NVC56F_SEM_EXECUTE_OPERATION, NVC56F_SEM_EXECUTE_OPERATION_ACQ_CIRC_GEQ);
	}
	execute |= (uint32_t)SPARK_NVRM_VALUE(NVC56F_SEM_EXECUTE_RELEASE_WFI, NVC56F_SEM_EXECUTE_RELEASE_WFI_EN);
	if (operation == SPARK_NVRM_SEMAPHORE_MAX) {
		return execute | (uint32_t)(
			SPARK_NVRM_VALUE(NVC56F_SEM_EXECUTE_OPERATION, NVC56F_SEM_EXECUTE_OPERATION_REDUCTION) |
			SPARK_NVRM_VALUE(NVC56F_SEM_EXECUTE_REDUCTION, NVC56F_SEM_EXECUTE_REDUCTION_IMAX) |
			SPARK_NVRM_VALUE(
				NVC56F_SEM_EXECUTE_REDUCTION_FORMAT, NVC56F_SEM_EXECUTE_REDUCTION_FORMAT_UNSIGNED));
	}
	execute |= (uint32_t)SPARK_NVRM_VALUE(NVC56F_SEM_EXECUTE_OPERATION, NVC56F_SEM_EXECUTE_OPERATION_RELEASE);
	if (operation == SPARK_NVRM_SEMAPHORE_RELEASE_TIME) {
		execute |= (uint32_t)SPARK_NVRM_VALUE(
			NVC56F_SEM_EXECUTE_RELEASE_TIMESTAMP, NVC56F_SEM_EXECUTE_RELEASE_TIMESTAMP_EN);
	}
	return execute;
}

void SparkNvrmSemaphoreWords(
	uint32_t *words,
	uint64_t address,
	uint64_t value,
	SparkNvrmSemaphoreOperation operation)
{
	words[0] = SparkNvrmMethodHeader(SUBMIT_HOST_SUBCHANNEL, NVC56F_SEM_ADDR_LO, SUBMIT_SEMAPHORE_WORDS);
	words[1] = (uint32_t)address;
	words[2] = (uint32_t)(address >> 32);
	words[3] = (uint32_t)value;
	words[4] = (uint32_t)(value >> 32);
	words[5] = SubmitExecute(operation);
}

static SparkStatus SubmitSemaphore(
	SparkNvrmChannel *channel,
	uint64_t address,
	uint64_t value,
	SparkNvrmSemaphoreOperation operation,
	const char *owner)
{
	uint32_t words[SPARK_NVRM_SEMAPHORE_METHOD_WORDS];
	const uint64_t mask = operation == SPARK_NVRM_SEMAPHORE_RELEASE_TIME ? 15u : 7u;
	if ((address & mask) != 0u) {
		SUBMIT_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "a semaphore is not aligned to its payload");
	}
	SparkNvrmSemaphoreWords(words, address, value, operation);
	return SparkNvrmPush(channel, SUBMIT_HOST_SUBCHANNEL, NVC56F_SEM_ADDR_LO, words + 1, SUBMIT_SEMAPHORE_WORDS, owner);
}

SparkStatus SparkNvrmSemaphoreAcquire(
	SparkNvrmChannel *channel,
	uint64_t address,
	uint64_t value,
	const char *owner)
{
	return SubmitSemaphore(channel, address, value, SPARK_NVRM_SEMAPHORE_ACQUIRE, owner);
}

SparkStatus SparkNvrmSemaphoreMax(
	SparkNvrmChannel *channel,
	uint64_t address,
	uint64_t value,
	const char *owner)
{
	return SubmitSemaphore(channel, address, value, SPARK_NVRM_SEMAPHORE_MAX, owner);
}

SparkStatus SparkNvrmSemaphoreRelease(
	SparkNvrmChannel *channel,
	uint64_t address,
	uint64_t value,
	uint32_t timestamp,
	const char *owner)
{
	const SparkNvrmSemaphoreOperation op = timestamp != 0u
		? SPARK_NVRM_SEMAPHORE_RELEASE_TIME
		: SPARK_NVRM_SEMAPHORE_RELEASE;
	return SubmitSemaphore(channel, address, value, op, owner);
}

static uint32_t SubmitOrdered(SparkNvrmEngine previous, SparkNvrmEngine next)
{
	if (previous == SPARK_NVRM_ENGINE_NONE) {
		return 1u;
	}
	return previous == next && (next == SPARK_NVRM_ENGINE_HOST || next == SPARK_NVRM_ENGINE_COPY) ? 1u : 0u;
}

void SparkNvrmOpAbandon(SparkNvrmChannel *channel)
{
	channel->push_used = channel->push_submitted;
}

static SparkStatus SubmitOrder(SparkNvrmChannel *channel, SparkNvrmEngine engine, const char *owner)
{
	if (SubmitOrdered(channel->last_engine, engine) != 0u) {
		return SPARK_STATUS_OK;
	}
	if (channel->last_engine == SPARK_NVRM_ENGINE_COMPUTE && engine == SPARK_NVRM_ENGINE_COMPUTE) {
		uint32_t words[SPARK_NVRM_WAIT_IDLE_WORDS];
		SparkNvrmWaitIdleWords(words);
		return SparkNvrmPushWords(channel, words, SPARK_NVRM_WAIT_IDLE_WORDS, owner);
	}
	return SparkNvrmSemaphoreAcquire(channel, channel->fence.address, channel->fence_value, owner);
}

void SparkNvrmChannelAfter(SparkNvrmChannel *channel, const SparkNvrmChannel *other)
{
	if (SparkNvrmChannelCompleted(other) >= other->fence_value) {
		return;
	}
	channel->after_address = other->fence.address;
	channel->after_value = other->fence_value;
}

SparkStatus SparkNvrmOpBegin(SparkNvrmChannel *channel, SparkNvrmEngine engine, const char *owner)
{
	SparkStatus status = SPARK_STATUS_OK;
	if (channel->push_used != channel->push_submitted) {
		SUBMIT_REFUSE(SPARK_STATUS_BUSY, "an ordered operation starts after the previous submission");
	}
	if (channel->after_value != 0u) {
		status = SparkNvrmSemaphoreAcquire(channel, channel->after_address, channel->after_value, owner);
	}
	if (status == SPARK_STATUS_OK) {
		status = SubmitOrder(channel, engine, owner);
	}
	if (status != SPARK_STATUS_OK) {
		SparkNvrmOpAbandon(channel);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmOpBeginLatched(SparkNvrmChannel *channel, const char *owner)
{
	if (channel->push_used != channel->push_submitted) {
		SUBMIT_REFUSE(SPARK_STATUS_BUSY, "an ordered operation starts after the previous submission");
	}
	if (channel->last_engine != SPARK_NVRM_ENGINE_COMPUTE || channel->latch == 0u || channel->after_value != 0u) {
		SUBMIT_REFUSE(
			SPARK_STATUS_INVALID_ARGUMENT,
			"a latched launch follows a launch on its channel, with no other wait pending");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SubmitHostFence(SparkNvrmChannel *channel, const char *owner)
{
	SUBMIT_TRY(SubmitOrder(channel, SPARK_NVRM_ENGINE_HOST, owner));
	SUBMIT_TRY(SparkNvrmSemaphoreRelease(channel, channel->fence.address, channel->fence_value + 1u, 0u, owner));
	channel->fence_value++;
	channel->segment_fenced = 1u;
	channel->last_engine = SPARK_NVRM_ENGINE_HOST;
	channel->latch = 0u;
	return SPARK_STATUS_OK;
}

static void SubmitEntry(SparkNvrmChannel *channel, uint64_t address, uint64_t words, uint64_t value)
{
	volatile uint64_t *ring = (volatile uint64_t *)(void *)channel->control.cpu;
	const uint32_t slot = (channel->segment_head + channel->segment_count) % SPARK_NVRM_CHANNEL_ENTRIES;
	SparkNvrmSegment *segment = &channel->segments[slot];
	segment->start = channel->push_submitted;
	segment->end = channel->push_used;
	segment->value = value;
	channel->segment_count++;
	channel->push_submitted = channel->push_used;
	ring[channel->put % channel->entries] =
		(address & UINT64_C(0xffffffffff)) |
		(words << SUBMIT_ENTRY_LENGTH_SHIFT) |
		(1ull << SUBMIT_ENTRY_LEVEL_BIT);
	channel->put++;
}

static void SubmitRing(SparkNvrmGpu *gpu, SparkNvrmChannel *channel)
{
	const uint64_t gp_bytes = (uint64_t)channel->entries * NVC96F_GP_ENTRY__SIZE;
	volatile uint32_t *put = (volatile uint32_t *)(void *)(
		channel->control.cpu + gp_bytes + offsetof(Nvc96fControl, GPPut));
	SubmitStoreFence();
	*put = (uint32_t)(channel->put % channel->entries);
	SubmitStoreFence();
	gpu->usermode_page[NVC361_NOTIFY_CHANNEL_PENDING / 4u] = channel->token;
}

static SparkStatus SubmitEntries(SparkNvrmChannel *channel, uint32_t entries, const char *owner)
{
	if (channel->segment_count + entries >= channel->entries ||
		channel->segment_count + entries >= SPARK_NVRM_CHANNEL_ENTRIES) {
		SubmitRetire(channel);
	}
	while (channel->segment_count + entries >= channel->entries ||
		channel->segment_count + entries >= SPARK_NVRM_CHANNEL_ENTRIES) {
		SUBMIT_TRY(SubmitRetireOldest(channel, owner));
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SubmitPushReachable(const SparkNvrmChannel *channel, const char *owner)
{
	uint64_t end = 0u;
	if (channel->push.bytes == 0u ||
		__builtin_add_overflow(channel->push.address, channel->push.bytes, &end) ||
		end > (UINT64_C(1) << 40)) {
		SUBMIT_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "a push buffer must lie below 2^40");
	}
	return SPARK_STATUS_OK;
}

static int32_t SubmitSegmentBad(uint64_t address, uint64_t words)
{
	uint64_t bytes = 0u;
	uint64_t end = 0u;
	if (words == 0u || words > SPARK_NVRM_SEGMENT_WORDS_MAX || (address & 3u) != 0u) {
		return 1;
	}
	if (__builtin_mul_overflow(words, (uint64_t)sizeof(uint32_t), &bytes) ||
		__builtin_add_overflow(address, bytes, &end)) {
		return 1;
	}
	return end > (UINT64_C(1) << 40) ? 1 : 0;
}

SparkStatus SparkNvrmSubmit(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, const char *owner)
{
	const uint64_t open = channel->push_used - channel->push_submitted;
	if (open == 0u) {
		SUBMIT_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "a submission needs methods pushed since the previous one");
	}
	SUBMIT_TRY(SubmitPushReachable(channel, owner));
	SUBMIT_TRY(SubmitEntries(channel, 1u, owner));
	if (channel->segment_fenced == 0u) {
		const SparkStatus status = SubmitHostFence(channel, owner);
		if (status != SPARK_STATUS_OK) {
			channel->push_used = channel->push_submitted + open;
			SPARK_FAIL(status);
		}
	}
	SubmitEntry(
		channel,
		channel->push.address + channel->push_submitted,
		(channel->push_used - channel->push_submitted) / sizeof(uint32_t),
		channel->fence_value);
	channel->segment_fenced = 0u;
	SubmitRing(gpu, channel);
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmSubmitSeg(SparkNvrmGpu *gpu, const SparkNvrmSegmentReq *req, const char *owner)
{
	SparkNvrmChannel *channel = req->channel;
	const uint64_t value = channel->fence_value + 1u;
	const uint64_t head_bytes = channel->push_used - channel->push_submitted;
	uint32_t tail[2u * SPARK_NVRM_SEMAPHORE_METHOD_WORDS];
	uint64_t head_end;
	uint64_t tail_end;
	if (SubmitSegmentBad(req->address, req->words) != 0) {
		SUBMIT_REFUSE(
			SPARK_STATUS_INVALID_ARGUMENT,
			"a prebuilt segment holds 1 to 2^21 - 1 word-aligned words below 2^40");
	}
	if ((req->done_address & 7u) != 0u || (channel->fence.address & 7u) != 0u) {
		SUBMIT_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "a semaphore is not aligned to its payload");
	}
	SUBMIT_TRY(SubmitPushReachable(channel, owner));
	SparkNvrmSemaphoreWords(tail, req->done_address, req->done_value, SPARK_NVRM_SEMAPHORE_ACQUIRE);
	SparkNvrmSemaphoreWords(
		tail + SPARK_NVRM_SEMAPHORE_METHOD_WORDS,
		channel->fence.address,
		value,
		SPARK_NVRM_SEMAPHORE_RELEASE);
	SUBMIT_TRY(SparkNvrmPushWords(channel, tail, 2u * SPARK_NVRM_SEMAPHORE_METHOD_WORDS, owner));
	SUBMIT_TRY(SubmitEntries(channel, head_bytes != 0u ? 3u : 2u, owner));
	tail_end = channel->push_used;
	head_end = channel->push_submitted + head_bytes;
	if (head_bytes != 0u) {
		channel->push_used = head_end;
		SubmitEntry(channel, channel->push.address + channel->push_submitted, head_bytes / sizeof(uint32_t), value);
	}
	SubmitEntry(channel, req->address, req->words, value);
	channel->push_used = tail_end;
	SubmitEntry(channel, channel->push.address + head_end, (tail_end - head_end) / sizeof(uint32_t), value);
	SubmitRing(gpu, channel);
	channel->fence_value = value;
	channel->segment_fenced = 0u;
	channel->last_engine = SPARK_NVRM_ENGINE_COMPUTE;
	channel->latch = 0u;
	channel->after_address = 0u;
	channel->after_value = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmOpEnd(
	SparkNvrmGpu *gpu,
	SparkNvrmChannel *channel,
	SparkNvrmEngine engine,
	uint64_t *value,
	const char *owner)
{
	SparkStatus status;
	channel->fence_value++;
	channel->segment_fenced = 1u;
	status = SparkNvrmSubmit(gpu, channel, owner);
	if (status != SPARK_STATUS_OK) {
		channel->fence_value--;
		channel->segment_fenced = 0u;
		SparkNvrmOpAbandon(channel);
		SPARK_FAIL(status);
	}
	channel->last_engine = engine;
	channel->latch = 0u;
	channel->after_address = 0u;
	channel->after_value = 0u;
	if (value != 0) {
		*value = channel->fence_value;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmChannelSync(
	SparkNvrmGpu *gpu,
	SparkNvrmChannel *channel,
	uint64_t timeout_ns,
	const char *owner)
{
	const uint64_t prev_fence = channel->fence_value;
	const SparkNvrmEngine prev_engine = channel->last_engine;
	const uint32_t prev_latch = channel->latch;
	const uint32_t prev_fenced = channel->segment_fenced;
	SparkStatus status = SubmitHostFence(channel, owner);
	if (status == SPARK_STATUS_OK) {
		status = SparkNvrmSubmit(gpu, channel, owner);
	}
	if (status != SPARK_STATUS_OK) {
		channel->fence_value = prev_fence;
		channel->last_engine = prev_engine;
		channel->latch = prev_latch;
		channel->segment_fenced = prev_fenced;
		SparkNvrmOpAbandon(channel);
		SPARK_FAIL(status);
	}
	return SparkNvrmWaitFence(channel, channel->fence_value, timeout_ns, "synchronize", owner);
}

SparkStatus SparkNvrmOpFinishHost(
	SparkNvrmGpu *gpu,
	SparkNvrmChannel *channel,
	uint64_t *value,
	const char *owner)
{
	SparkStatus status = SparkNvrmSemaphoreRelease(
		channel, channel->fence.address, channel->fence_value + 1u, 0u, owner);
	if (status == SPARK_STATUS_OK) {
		status = SparkNvrmOpEnd(gpu, channel, SPARK_NVRM_ENGINE_HOST, value, owner);
	}
	if (status != SPARK_STATUS_OK) {
		SparkNvrmOpAbandon(channel);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmMarkPoint(SparkNvrmGpu *gpu, const SparkNvrmSyncPoint *point, const char *owner)
{
	SparkNvrmChannel *channel = point->channel;
	uint64_t *value = point->value;
	SparkStatus status;
	SUBMIT_TRY(SparkNvrmOpBegin(channel, SPARK_NVRM_ENGINE_HOST, owner));
	status = SparkNvrmSemaphoreRelease(
		channel, point->address + SPARK_NVRM_MARK_TIME_OFFSET, point->payload, 1u, owner);
	if (status == SPARK_STATUS_OK) {
		status = SparkNvrmSemaphoreRelease(channel, channel->fence.address, channel->fence_value + 1u, 0u, owner);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkNvrmSemaphoreMax(channel, point->address, point->payload, owner);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkNvrmOpEnd(gpu, channel, SPARK_NVRM_ENGINE_HOST, value, owner);
	}
	if (status != SPARK_STATUS_OK) {
		SparkNvrmOpAbandon(channel);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmAwaitPoint(SparkNvrmGpu *gpu, const SparkNvrmSyncPoint *point, const char *owner)
{
	SparkNvrmChannel *channel = point->channel;
	uint64_t *value = point->value;
	SparkStatus status;
	SUBMIT_TRY(SparkNvrmOpBegin(channel, SPARK_NVRM_ENGINE_HOST, owner));
	status = SparkNvrmSemaphoreAcquire(channel, point->address, point->payload, owner);
	if (status != SPARK_STATUS_OK) {
		SparkNvrmOpAbandon(channel);
		SPARK_FAIL(status);
	}
	return SparkNvrmOpFinishHost(gpu, channel, value, owner);
}
