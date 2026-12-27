#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"

#define PROGRAM_GROWTH 64u
#define PROGRAM_ARENA_SLAB 65536u
#define PROGRAM_INLINE_SCRATCH 4096u
#define PROGRAM_DIGEST_SEED 1469598103934665603ull
#define PROGRAM_DIGEST_PRIME 1099511628211ull

typedef struct ProgramArenaChunk {
	struct ProgramArenaChunk *next;
	size_t used;
	size_t cap;
	uint64_t align_pad;
} ProgramArenaChunk;

static void *program_arena_alloc(SparkDeviceProgram *p, size_t n)
{
	size_t aligned = (n + 7u) & ~(size_t)7u;
	ProgramArenaChunk *head = (ProgramArenaChunk *)p->launch_arena;
	if (!n)
		return 0;
	if (!head || head->cap - head->used < aligned) {
		size_t cap = aligned > PROGRAM_ARENA_SLAB ? aligned : PROGRAM_ARENA_SLAB;
		if (cap > SIZE_MAX - sizeof(*head))
			return 0;
		ProgramArenaChunk *chunk = (ProgramArenaChunk *)malloc(sizeof(*head) + cap);
		if (!chunk)
			return 0;
		chunk->next = head;
		chunk->used = 0u;
		chunk->cap = cap;
		chunk->align_pad = 0u;
		p->launch_arena = chunk;
		head = chunk;
	}
	void *out = (uint8_t *)(head + 1) + head->used;
	head->used += aligned;
	return out;
}

static SparkStatus program_init_room(
	const SparkDeviceProgram *p, void **items, uint32_t *cap, uint32_t count, size_t elem)
{
	if (count < *cap)
		return SPARK_STATUS_OK;
	if (*cap > UINT32_MAX - PROGRAM_GROWTH || (elem && (size_t)(*cap + PROGRAM_GROWTH) > SIZE_MAX / elem))
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "program_append", p->name, 0, "out of host memory for the program");
	void *grown = realloc(*items, (size_t)(*cap + PROGRAM_GROWTH) * elem);
	if (!grown)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "program_append", p->name, 0, "out of host memory for the program");
	*items = grown;
	*cap += PROGRAM_GROWTH;
	return SPARK_STATUS_OK;
}

static SparkStatus program_init_scratch(SparkDeviceProgram *p, uint32_t cbytes)
{
	if (cbytes <= p->scratch_bytes)
		return SPARK_STATUS_OK;
	if (cbytes > PROGRAM_INLINE_SCRATCH) {
		uint8_t *buf = (uint8_t *)realloc(p->scratch, cbytes);
		if (!buf)
			return SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED, "program_append", p->name, 0, "out of host memory for patched constants");
		p->scratch = buf;
	}
	p->scratch_bytes = cbytes;
	return SPARK_STATUS_OK;
}

uint64_t SparkDeviceTransformApply(const SparkDeviceTransform *t, uint64_t value, uint32_t *fits)
{
	__int128 total;
	*fits = 1u;
	if (!t || !t->divide)
		return value;
	if (__builtin_mul_overflow((__int128)value, (__int128)t->multiply, &total) ||
			__builtin_add_overflow(total, (__int128)t->add, &total) ||
			total < 0 || __builtin_add_overflow(total, (__int128)t->divide - 1, &total)) {
		*fits = 0u;
		return 0u;
	}
	total /= (__int128)t->divide;
	if (__builtin_mul_overflow(total, (__int128)t->scale, &total) ||
			__builtin_add_overflow(total, (__int128)t->offset, &total) ||
			total < 0 || total > (__int128)UINT64_MAX) {
		*fits = 0u;
		return 0u;
	}
	return (uint64_t)total;
}

SparkDeviceRange SparkDeviceNodeRange(const SparkDeviceNode *node, uint32_t which)
{
	return (SparkDeviceRange){&node->buffers[which], node->offsets[which]};
}

static SparkStatus ProgramCopyLaunch(SparkDeviceProgram *p, SparkDeviceNode *n, const char *op)
{
	uint32_t count = n->launch.binding_count, cbytes = n->launch.constant_bytes;
	size_t bbytes = (size_t)count * sizeof(SparkDeviceBinding);
	size_t total = bbytes + (size_t)count * sizeof(SparkDeviceBuffer) + cbytes;
	uint8_t *slab = (uint8_t *)program_arena_alloc(p, total);
	if (total && !slab)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, op, p->name, 0, "out of host memory for a recorded launch");
	SparkDeviceBinding *bindings = count ? (SparkDeviceBinding *)(void *)slab : 0;
	SparkDeviceBuffer *buffers = count ? (SparkDeviceBuffer *)(void *)(slab + bbytes) : 0;
	void *constants = cbytes ? slab + total - cbytes : 0;
	if (constants)
		memcpy(constants, n->launch.constants, cbytes);
	for (uint32_t i = 0u; i < count; i++) {
		bindings[i] = n->launch.bindings[i];
		buffers[i] = *n->launch.bindings[i].range.buffer;
		bindings[i].range.buffer = &buffers[i];
	}
	n->launch.constants = constants;
	n->launch.bindings = bindings;
	n->binding_buffers = buffers;
	return program_init_scratch(p, cbytes);
}

SparkStatus SparkDeviceProgramAppend(SparkDeviceProgram *p, const SparkDeviceNode *n, const char *op)
{
	SparkStatus status = program_init_room(p, (void **)&p->nodes, &p->node_capacity, p->node_count, sizeof(*p->nodes));
	if (status == SPARK_STATUS_OK && n->kind == SPARK_DEVICE_NODE_RECORD)
		status = program_init_room(p, (void **)&p->records, &p->record_capacity, p->record_count, sizeof(*p->records));
	if (status != SPARK_STATUS_OK) {
		p->broken = 1u;
		SPARK_FAIL(status);
	}
	if (n->kind == SPARK_DEVICE_NODE_RECORD)
		p->records[p->record_count++] = p->node_count;
	SparkDeviceNode *stored = &p->nodes[p->node_count];
	*stored = *n;
	if (n->kind == SPARK_DEVICE_NODE_LAUNCH) {
		status = ProgramCopyLaunch(p, stored, op);
		if (status != SPARK_STATUS_OK) {
			p->broken = 1u;
			SPARK_FAIL(status);
		}
		p->kernels++;
	}
	p->node_count++;
	return SPARK_STATUS_OK;
}

static SparkStatus ProgramRefuse(const char *owner, const char *text)
{
	SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "program_patch", owner, 0, text);
	SPARK_FAIL(status);
}

SparkStatus SparkDeviceProgramPlace(
	SparkDeviceProgram *p, const SparkDevicePatch *patch, SparkDevicePlace *place, const char *owner)
{
	const SparkDeviceNode *n = p->node_count ? &p->nodes[p->node_count - 1u] : 0;
	if (!n || n->kind != SPARK_DEVICE_NODE_LAUNCH)
		return ProgramRefuse(owner,
			"a patch follows the kernel launch it changes, and the queue's last recorded operation is no launch");
	place->node = p->node_count - 1u;
	if (patch->target == SPARK_DEVICE_PROGRAM_TARGET_ARGUMENT) {
		if (!n->kernel->info.parameters || patch->argument >= n->kernel->info.parameter_count)
			return ProgramRefuse(n->kernel->name, "the patched argument is not one of the kernel's parameters");
		place->offset = n->kernel->info.parameters[patch->argument].offset;
		place->bytes = n->kernel->info.parameters[patch->argument].bytes;
	} else if (patch->target == SPARK_DEVICE_PROGRAM_TARGET_CONSTANT) {
		place->offset = patch->offset;
		place->bytes = patch->bytes;
	} else {
		place->offset = 0u;
		place->bytes = 4u;
	}
	uint32_t w = place->bytes;
	uint32_t ok_w = (w == 1u || w == 2u || w == 4u || w == 8u) ? 1u : 0u;
	uint32_t in_c = (patch->target == SPARK_DEVICE_PROGRAM_TARGET_ARGUMENT ||
		patch->target == SPARK_DEVICE_PROGRAM_TARGET_CONSTANT) ? 1u : 0u;
	if (!ok_w || (in_c && (uint64_t)place->offset + w > n->launch.constant_bytes))
		return ProgramRefuse(n->kernel->name, "a patch writes 1, 2, 4 or 8 bytes inside the launch's constants");
	return SPARK_STATUS_OK;
}

static uint64_t ProgramMix(uint64_t d, const void *bytes, size_t count)
{
	for (size_t i = 0u; i < count; i++)
		d = (d ^ ((const uint8_t *)bytes)[i]) * PROGRAM_DIGEST_PRIME;
	return d;
}

static uint64_t ProgramMixRange(uint64_t d, SparkDeviceRange r)
{
	return ProgramMix(ProgramMix(d, &r.buffer->handle, sizeof(r.buffer->handle)), &r.offset, sizeof(r.offset));
}

static uint64_t ProgramMixNode(uint64_t d, const SparkDeviceNode *n)
{
	d = ProgramMix(d, &n->kind, sizeof(n->kind));
	if (n->kind == SPARK_DEVICE_NODE_COPY || n->kind == SPARK_DEVICE_NODE_FILL) {
		d = ProgramMixRange(d, SparkDeviceNodeRange(n, 0u));
		d = n->kind == SPARK_DEVICE_NODE_COPY
			? ProgramMixRange(d, SparkDeviceNodeRange(n, 1u))
			: ProgramMix(d, &n->value, sizeof(n->value));
		return ProgramMix(d, &n->bytes, sizeof(n->bytes));
	}
	if (n->kind != SPARK_DEVICE_NODE_LAUNCH)
		return d;
	d = ProgramMix(d, n->kernel->name, strlen(n->kernel->name));
	d = ProgramMix(d, &n->launch.groups, sizeof(n->launch.groups));
	d = ProgramMix(d, &n->launch.threads, sizeof(n->launch.threads));
	d = ProgramMix(d, &n->launch.shared_bytes, sizeof(n->launch.shared_bytes));
	d = ProgramMix(d, &n->launch.constant_bytes, sizeof(n->launch.constant_bytes));
	if (n->launch.constant_bytes)
		d = ProgramMix(d, n->launch.constants, n->launch.constant_bytes);
	for (uint32_t i = 0u; i < n->launch.binding_count; i++) {
		const SparkDeviceBinding *b = &n->launch.bindings[i];
		d = ProgramMix(ProgramMix(ProgramMixRange(d, b->range), &b->bytes, sizeof(b->bytes)), &b->access, sizeof(b->access));
	}
	return d;
}

uint64_t SparkDeviceProgramDigest(const SparkDeviceProgram *program)
{
	uint64_t d = PROGRAM_DIGEST_SEED;
	for (uint32_t i = 0u; i < program->node_count; i++)
		d = ProgramMixNode(d, &program->nodes[i]);
	for (uint32_t i = 0u; i < program->place_count; i++) {
		const SparkDevicePlace *p = &program->places[i];
		d = ProgramMix(d, &p->node, 3u * sizeof(uint32_t));
		d = ProgramMix(d, &p->offset, 2u * sizeof(uint32_t));
		d = ProgramMix(d, &p->transform, sizeof(p->transform));
	}
	return d;
}

static void program_destroy_state(SparkDeviceProgram *p)
{
	if (!p)
		return;
	ProgramArenaChunk *chunk = (ProgramArenaChunk *)p->launch_arena;
	while (chunk) {
		ProgramArenaChunk *next = chunk->next;
		free(chunk);
		chunk = next;
	}
	free(p->scratch);
	free(p->nodes);
	free(p->records);
	free(p->places);
	free(p);
}

void SparkDeviceProgramFree(SparkDeviceProgram *p)
{
	program_destroy_state(p);
}

SparkStatus SparkDeviceProgramValues(
	const SparkDeviceProgram *program, const uint64_t *values, uint64_t *placed, const char *owner)
{
	for (uint32_t i = 0u; i < program->place_count; i++) {
		const SparkDevicePlace *p = &program->places[i];
		uint32_t fits = 0u;
		uint64_t v = SparkDeviceTransformApply(&p->transform, values[p->value], &fits);
		uint64_t lim = p->bytes >= 8u ? UINT64_MAX : ((uint64_t)1 << (8u * p->bytes)) - 1u;
		uint32_t grid = (p->target >= SPARK_DEVICE_PROGRAM_TARGET_GRID_X &&
			p->target <= SPARK_DEVICE_PROGRAM_TARGET_GRID_Z) ? 1u : 0u;
		if (!fits || v > lim || (grid && !v)) {
			char text[128];
			snprintf(text, sizeof(text),
				"patch value %u gives %" PRIu64 " at place %u, which does not fit its %u-byte target",
				p->value, v, i, p->bytes);
			SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "program_run", owner, 0, text);
			SPARK_FAIL(status);
		}
		placed[i] = v;
	}
	return SPARK_STATUS_OK;
}

void SparkDeviceProgramPatchLaunch(
	const SparkDeviceProgram *program, uint32_t node, const uint64_t *placed,
	SparkDeviceLaunch *launch, uint8_t *scratch)
{
	for (uint32_t i = 0u; i < program->place_count; i++) {
		const SparkDevicePlace *p = &program->places[i];
		if (p->node != node)
			continue;
		if (p->target == SPARK_DEVICE_PROGRAM_TARGET_GRID_X)
			launch->groups.x = (uint32_t)placed[i];
		else if (p->target == SPARK_DEVICE_PROGRAM_TARGET_GRID_Y)
			launch->groups.y = (uint32_t)placed[i];
		else if (p->target == SPARK_DEVICE_PROGRAM_TARGET_GRID_Z)
			launch->groups.z = (uint32_t)placed[i];
		else {
			if (launch->constants != scratch) {
				memcpy(scratch, launch->constants, launch->constant_bytes);
				launch->constants = scratch;
			}
			memcpy(scratch + p->offset, &placed[i], p->bytes);
		}
	}
}

SparkStatus SparkDeviceProgramReplay(
	SparkDeviceProgram *p, SparkDeviceQueue *q, const uint64_t *placed)
{
	uint8_t local[PROGRAM_INLINE_SCRATCH];
	uint8_t *scratch = !p->scratch_bytes ? 0 : (p->scratch_bytes <= sizeof(local) ? local : p->scratch);
	SparkStatus status = SPARK_STATUS_OK;
	for (uint32_t i = 0u; status == SPARK_STATUS_OK && i < p->node_count; i++) {
		const SparkDeviceNode *n = &p->nodes[i];
		SparkDeviceLaunch launch;
		switch (n->kind) {
		case SPARK_DEVICE_NODE_COPY:
			status = SparkDeviceCopy(q, SparkDeviceNodeRange(n, 0u), SparkDeviceNodeRange(n, 1u), n->bytes);
			break;
		case SPARK_DEVICE_NODE_FILL:
			status = SparkDeviceFill(q, SparkDeviceNodeRange(n, 0u), n->value, n->bytes);
			break;
		case SPARK_DEVICE_NODE_LAUNCH:
			launch = n->launch;
			SparkDeviceProgramPatchLaunch(p, i, placed, &launch, scratch);
			status = SparkDeviceKernelLaunch(q, n->kernel, &launch);
			break;
		case SPARK_DEVICE_NODE_HOST:
			status = SparkDeviceQueueHostCallback(q, n->function, n->context);
			break;
		case SPARK_DEVICE_NODE_RECORD:
			status = SparkDeviceEventRecord(n->event, q);
			break;
		case SPARK_DEVICE_NODE_AWAIT:
			status = SparkDeviceQueueWaitEvent(q, n->event);
			break;
		default:
			status = SparkDeviceRecordError(
				SPARK_STATUS_INTERNAL_ERROR, "program_run", p->name, 0, "the program holds an unknown node");
			break;
		}
	}
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}
