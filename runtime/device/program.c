#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"

#define PROGRAM_GROWTH 64u
#define PROGRAM_ARENA_SLAB 65536u
#define PROGRAM_INLINE_SCRATCH 65536u
#define PROGRAM_DIGEST_SEED 1469598103934665603ull
#define PROGRAM_DIGEST_PRIME 1099511628211ull

typedef struct ProgChunk {
	struct ProgChunk *next;
	size_t used, cap;
	uint64_t pad;
} ProgChunk;

static void *program_arena_alloc(SparkDeviceProgram *p, size_t n)
{
	size_t al = (n + 7u) & ~(size_t)7u;
	ProgChunk *h = p->launch_arena;
	if (!n)
		return 0;
	if (!h || h->cap - h->used < al) {
		size_t cap = al > PROGRAM_ARENA_SLAB ? al : PROGRAM_ARENA_SLAB;
		if (cap > SIZE_MAX - sizeof(*h))
			return 0;
		ProgChunk *c = malloc(sizeof(*h) + cap);
		if (!c)
			return 0;
		*c = (ProgChunk){h, 0u, cap, 0u};
		p->launch_arena = h = c;
	}
	void *out = (uint8_t *)(h + 1) + h->used;
	h->used += al;
	return out;
}

static SparkStatus program_init_room(
	const SparkDeviceProgram *p, void **items, uint32_t *cap, uint32_t cnt, size_t elem)
{
	if (cnt < *cap)
		return SPARK_STATUS_OK;
	uint32_t ok = *cap <= UINT32_MAX - PROGRAM_GROWTH && (!elem || (size_t)(*cap + PROGRAM_GROWTH) <= SIZE_MAX / elem);
	void *g = ok ? realloc(*items, (size_t)(*cap + PROGRAM_GROWTH) * elem) : 0;
	if (!g)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "program_append", p->name, 0, "out of host memory for the program");
	*items = g;
	*cap += PROGRAM_GROWTH;
	return SPARK_STATUS_OK;
}

static SparkStatus program_init_scratch(SparkDeviceProgram *p, uint32_t cbytes)
{
	if (cbytes > PROGRAM_INLINE_SCRATCH)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "program_patch", p->name, 0, "out of host memory for patched constants");
	if (cbytes > p->scratch_bytes)
		p->scratch_bytes = cbytes;
	return SPARK_STATUS_OK;
}

static SparkStatus program_broken_error(const SparkDeviceProgram *p, const char *op, const char *owner)
{
	SparkStatus st = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, op, p ? p->name : owner, 0,
		"an operation recorded into the program failed, so the program is incomplete");
	SPARK_FAIL(st);
}

uint64_t SparkDeviceTransformApply(const SparkDeviceTransform *t, uint64_t val, uint32_t *fits)
{
	__int128 tot;
	*fits = 1u;
	if (!t || !t->divide)
		return val;
	if (__builtin_mul_overflow((__int128)val, t->multiply, &tot) ||
		__builtin_add_overflow(tot, t->add, &tot) ||
		tot < 0 || __builtin_add_overflow(tot, (__int128)t->divide - 1, &tot)) {
		*fits = 0u;
		return 0u;
	}
	tot /= t->divide;
	if (__builtin_mul_overflow(tot, t->scale, &tot) ||
		__builtin_add_overflow(tot, t->offset, &tot) || tot < 0 || tot > UINT64_MAX) {
		*fits = 0u;
		return 0u;
	}
	return (uint64_t)tot;
}

SparkDeviceRange SparkDeviceNodeRange(const SparkDeviceNode *n, uint32_t w)
{
	return (SparkDeviceRange){&n->buffers[w], n->offsets[w]};
}

static SparkStatus ProgramCopyLaunch(SparkDeviceProgram *p, SparkDeviceNode *n, const char *op)
{
	uint32_t cnt = n->launch.binding_count, cb = n->launch.constant_bytes;
	size_t bb = (size_t)cnt * sizeof(SparkDeviceBinding);
	size_t tot = bb + (size_t)cnt * sizeof(SparkDeviceBuffer) + cb;
	uint8_t *slab = program_arena_alloc(p, tot);
	if (tot && !slab)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, op, p->name, 0, "out of host memory for a recorded launch");
	SparkDeviceBinding *bs = cnt ? (void *)slab : 0;
	SparkDeviceBuffer *bufs = cnt ? (void *)(slab + bb) : 0;
	void *cs = cb ? slab + tot - cb : 0;
	if (cs)
		memcpy(cs, n->launch.constants, cb);
	for (uint32_t i = 0u; i < cnt; i++) {
		bs[i] = n->launch.bindings[i];
		bufs[i] = *n->launch.bindings[i].range.buffer;
		bs[i].range.buffer = &bufs[i];
	}
	n->launch.constants = cs;
	n->launch.bindings = bs;
	n->binding_buffers = bufs;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceProgramAppend(SparkDeviceProgram *p, const SparkDeviceNode *n, const char *op)
{
	if (!p || p->broken)
		return program_broken_error(p, op, "program");
	SparkStatus st = program_init_room(p, (void **)&p->nodes, &p->node_capacity, p->node_count, sizeof(*p->nodes));
	if (st == SPARK_STATUS_OK && n->kind == SPARK_DEVICE_NODE_RECORD)
		st = program_init_room(p, (void **)&p->records, &p->record_capacity, p->record_count, sizeof(*p->records));
	if (st != SPARK_STATUS_OK) {
		p->broken = 1u;
		SPARK_FAIL(st);
	}
	SparkDeviceNode *stored = &p->nodes[p->node_count];
	*stored = *n;
	if (n->kind == SPARK_DEVICE_NODE_LAUNCH) {
		st = ProgramCopyLaunch(p, stored, op);
		if (st != SPARK_STATUS_OK) {
			memset(stored, 0, sizeof(*stored));
			p->broken = 1u;
			SPARK_FAIL(st);
		}
		p->kernels++;
	} else if (n->kind == SPARK_DEVICE_NODE_RECORD)
		p->records[p->record_count++] = p->node_count;
	p->node_count++;
	return SPARK_STATUS_OK;
}

static SparkStatus ProgramRefuse(const char *owner, const char *text)
{
	SparkStatus st = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "program_patch", owner, 0, text);
	SPARK_FAIL(st);
}

static SparkStatus program_place_geometry(
	const SparkDeviceNode *n, const SparkDevicePatch *patch, SparkDevicePlace *pl, uint32_t in_c)
{
	if (patch->target == SPARK_DEVICE_PROGRAM_TARGET_ARGUMENT) {
		if (!n->kernel->info.parameters || patch->argument >= n->kernel->info.parameter_count)
			return ProgramRefuse(n->kernel->name, "the patched argument is not one of the kernel's parameters");
		pl->offset = n->kernel->info.parameters[patch->argument].offset;
		pl->bytes = n->kernel->info.parameters[patch->argument].bytes;
	} else if (patch->target == SPARK_DEVICE_PROGRAM_TARGET_CONSTANT) {
		pl->offset = patch->offset;
		pl->bytes = patch->bytes;
	} else {
		pl->offset = 0u;
		pl->bytes = 4u;
	}
	uint32_t w = pl->bytes, bad_w = !w || w > 8u || (w & (w - 1u)) != 0u;
	if (bad_w || (in_c && (uint64_t)pl->offset + w > n->launch.constant_bytes))
		return ProgramRefuse(n->kernel->name, "a patch writes 1, 2, 4 or 8 bytes inside the launch's constants");
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceProgramPlace(
	SparkDeviceProgram *p, const SparkDevicePatch *patch, SparkDevicePlace *pl, const char *owner)
{
	if (!p || p->broken)
		return program_broken_error(p, "program_patch", owner);
	const SparkDeviceNode *n = p->node_count ? &p->nodes[p->node_count - 1u] : 0;
	if (!n || n->kind != SPARK_DEVICE_NODE_LAUNCH)
		return ProgramRefuse(owner,
			"a patch follows the kernel launch it changes, and the queue's last recorded operation is no launch");
	pl->node = p->node_count - 1u;
	uint32_t in_c = patch->target == SPARK_DEVICE_PROGRAM_TARGET_ARGUMENT ||
		patch->target == SPARK_DEVICE_PROGRAM_TARGET_CONSTANT;
	SparkStatus st = program_place_geometry(n, patch, pl, in_c);
	if (st != SPARK_STATUS_OK)
		return st;
	if (in_c) {
		st = program_init_scratch(p, n->launch.constant_bytes);
		if (st != SPARK_STATUS_OK) {
			p->broken = 1u;
			SPARK_FAIL(st);
		}
	}
	return SPARK_STATUS_OK;
}

static uint64_t ProgramMix(uint64_t d, const void *b, size_t cnt)
{
	for (size_t i = 0u; i < cnt; i++)
		d = (d ^ ((const uint8_t *)b)[i]) * PROGRAM_DIGEST_PRIME;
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
		d = n->kind == SPARK_DEVICE_NODE_COPY ? ProgramMixRange(d, SparkDeviceNodeRange(n, 1u))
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

uint64_t SparkDeviceProgramDigest(const SparkDeviceProgram *p)
{
	if (!p || p->broken)
		return 0u;
	uint64_t d = PROGRAM_DIGEST_SEED;
	for (uint32_t i = 0u; i < p->node_count; i++)
		d = ProgramMixNode(d, &p->nodes[i]);
	for (uint32_t i = 0u; i < p->place_count; i++) {
		const SparkDevicePlace *pl = &p->places[i];
		d = ProgramMix(d, &pl->node, 3u * sizeof(uint32_t));
		d = ProgramMix(d, &pl->offset, 2u * sizeof(uint32_t));
		d = ProgramMix(d, &pl->transform, sizeof(pl->transform));
	}
	return d;
}

static void program_destroy_state(SparkDeviceProgram *p)
{
	if (!p)
		return;
	for (ProgChunk *c = p->launch_arena, *nx; c; c = nx) {
		nx = c->next;
		free(c);
	}
	free(p->nodes);
	free(p->records);
	free(p->places);
	memset(p, 0, sizeof(*p));
}

void SparkDeviceProgramFree(SparkDeviceProgram *p)
{
	program_destroy_state(p);
}

SparkStatus SparkDeviceProgramValues(
	const SparkDeviceProgram *p, const uint64_t *vals, uint64_t *placed, const char *owner)
{
	if (!p || p->broken)
		return program_broken_error(p, "program_run", owner);
	for (uint32_t i = 0u; i < p->place_count; i++) {
		const SparkDevicePlace *pl = &p->places[i];
		uint32_t fits = 0u;
		uint64_t v = SparkDeviceTransformApply(&pl->transform, vals[pl->value], &fits);
		uint64_t lim = pl->bytes >= 8u ? UINT64_MAX : ((uint64_t)1 << (8u * pl->bytes)) - 1u;
		uint32_t grid = pl->target >= SPARK_DEVICE_PROGRAM_TARGET_GRID_X && pl->target <= SPARK_DEVICE_PROGRAM_TARGET_GRID_Z;
		if (!fits || v > lim || (grid && !v)) {
			char text[128];
			snprintf(text, sizeof(text),
				"patch value %u gives %" PRIu64 " at place %u, which does not fit its %u-byte target",
				pl->value, v, i, pl->bytes);
			SparkStatus st = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "program_run", owner, 0, text);
			SPARK_FAIL(st);
		}
		placed[i] = v;
	}
	return SPARK_STATUS_OK;
}

void SparkDeviceProgramPatchLaunch(
	const SparkDeviceProgram *p, uint32_t node, const uint64_t *placed,
	SparkDeviceLaunch *l, uint8_t *sc)
{
	for (uint32_t i = 0u; i < p->place_count; i++) {
		const SparkDevicePlace *pl = &p->places[i];
		if (pl->node != node)
			continue;
		if (pl->target == SPARK_DEVICE_PROGRAM_TARGET_GRID_X)
			l->groups.x = (uint32_t)placed[i];
		else if (pl->target == SPARK_DEVICE_PROGRAM_TARGET_GRID_Y)
			l->groups.y = (uint32_t)placed[i];
		else if (pl->target == SPARK_DEVICE_PROGRAM_TARGET_GRID_Z)
			l->groups.z = (uint32_t)placed[i];
		else if (sc) {
			if (l->constants != sc) {
				memcpy(sc, l->constants, l->constant_bytes);
				l->constants = sc;
			}
			memcpy(sc + pl->offset, &placed[i], pl->bytes);
		}
	}
}

static SparkStatus program_replay_node(
	const SparkDeviceProgram *p, SparkDeviceQueue *q, uint32_t i, const uint64_t *placed, uint8_t *sc)
{
	const SparkDeviceNode *n = &p->nodes[i];
	SparkDeviceLaunch l;
	switch (n->kind) {
	case SPARK_DEVICE_NODE_COPY:
		return SparkDeviceCopy(q, SparkDeviceNodeRange(n, 0u), SparkDeviceNodeRange(n, 1u), n->bytes);
	case SPARK_DEVICE_NODE_FILL:
		return SparkDeviceFill(q, SparkDeviceNodeRange(n, 0u), n->value, n->bytes);
	case SPARK_DEVICE_NODE_LAUNCH:
		l = n->launch;
		SparkDeviceProgramPatchLaunch(p, i, placed, &l, sc);
		return SparkDeviceKernelLaunch(q, n->kernel, &l);
	case SPARK_DEVICE_NODE_HOST:
		return SparkDeviceQueueHostCallback(q, n->function, n->context);
	case SPARK_DEVICE_NODE_RECORD:
		return SparkDeviceEventRecord(n->event, q);
	case SPARK_DEVICE_NODE_AWAIT:
		return SparkDeviceQueueWaitEvent(q, n->event);
	default:
		return SparkDeviceRecordError(
			SPARK_STATUS_INTERNAL_ERROR, "program_run", p->name, 0, "the program holds an unknown node");
	}
}

SparkStatus SparkDeviceProgramReplay(
	SparkDeviceProgram *p, SparkDeviceQueue *q, const uint64_t *placed)
{
	if (!p || p->broken)
		return program_broken_error(p, "program_run", "program");
	static _Thread_local uint8_t local[PROGRAM_INLINE_SCRATCH];
	if (p->place_count && p->scratch_bytes > sizeof(local)) {
		SparkStatus st = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "program_run", p->name, 0, "out of host memory for patched constants");
		SPARK_FAIL(st);
	}
	uint8_t *sc = (p->place_count && p->scratch_bytes) ? local : 0;
	for (uint32_t i = 0u; i < p->node_count; i++) {
		SparkStatus st = program_replay_node(p, q, i, placed, sc);
		if (st != SPARK_STATUS_OK)
			SPARK_FAIL(st);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceProgramAddPlace(SparkDeviceProgram *p, const SparkDevicePlace *place)
{
	if (p->place_count >= SPARK_DEVICE_PROGRAM_MAX_PLACES)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "program_patch", p->name, 0, "out of host memory for the patch table");
	SparkStatus st = program_init_room(
		p, (void **)&p->places, &p->place_capacity, p->place_count, sizeof(*p->places));
	if (st != SPARK_STATUS_OK)
		return st;
	p->places[p->place_count++] = *place;
	return SPARK_STATUS_OK;
}
