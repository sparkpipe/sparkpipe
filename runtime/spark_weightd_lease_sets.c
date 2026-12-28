#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "sparkpipe/spark_weightd_lease_sets.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_weightd_map.h"
#include "sparkpipe/spark_error_site.h"
#include <sys/mman.h>

enum {
	LEASE_SET_EMPTY = 0u,
	LEASE_SET_ACQUIRED = 1u,
	LEASE_SET_BEGUN = 2u,
	LEASE_SET_RECORDED = 3u
};

#define LEASE_PHASE_POISONED 0x80000000u
#define LEASE_ROLLBACK_GRACE_NS UINT64_C(2000000)

struct SparkWeightdLeaseSets {
	size_t slab_bytes;
	SparkWeightdLeaseRecord record;
	void *context;
	uint64_t *identifier;
	uint32_t *phase;
	uint32_t set_count;
	uint32_t slots;
};

static SparkWeightdLeaseSets *lease_sets_alloc(uint32_t set_count, uint32_t slots)
{
	const size_t slot_bytes = sizeof(uint64_t) + sizeof(uint32_t);
	size_t total, bytes;
	SparkWeightdLeaseSets *sets;
	if (!set_count || !slots || (size_t)slots > SIZE_MAX / slot_bytes)
		return 0;
	if ((size_t)set_count > SIZE_MAX / ((size_t)slots * slot_bytes))
		return 0;
	total = (size_t)set_count * (size_t)slots;
	if (total > UINT32_MAX || total * slot_bytes > SIZE_MAX - sizeof(*sets) - 4095u)
		return 0;
	bytes = (sizeof(*sets) + total * slot_bytes + 4095u) & ~(size_t)4095u;
	sets = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (sets == MAP_FAILED)
		return 0;
	sets->slab_bytes = bytes;
	sets->identifier = (uint64_t *)(sets + 1);
	sets->phase = (uint32_t *)(sets->identifier + total);
	return sets;
}

SparkStatus SparkWeightdLeaseSetsCreate(uint32_t set_count, uint32_t keys_max,
	SparkWeightdLeaseRecord record, void *context, SparkWeightdLeaseSets **out)
{
	SparkWeightdLeaseSets *sets;
	uint32_t slots;
	if (!out)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*out = 0;
	if (!record || !set_count || !keys_max ||
		keys_max > UINT32_MAX - SPARK_WEIGHTD_LEASE_GROUPS_MAX)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	slots = 1u + (keys_max - 1u) / SPARK_WEIGHTD_LEASE_GROUPS_MAX;
	sets = lease_sets_alloc(set_count, slots);
	if (!sets)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	sets->record = record;
	sets->context = context;
	sets->set_count = set_count;
	sets->slots = slots;
	*out = sets;
	return SPARK_STATUS_OK;
}

uint32_t SparkWeightdLeaseSetsCount(const SparkWeightdLeaseSets *sets)
{
	return sets ? sets->set_count : 0u;
}

uint32_t SparkWeightdLeaseSetsHeld(const SparkWeightdLeaseSets *sets, uint32_t set)
{
	uint32_t slot, held = 0u;
	if (!sets || set >= sets->set_count)
		return 0u;
	for (slot = 0u; slot < sets->slots; slot++)
		held += sets->identifier[set * sets->slots + slot] != 0u;
	return held;
}

static uint32_t set_poisoned(const SparkWeightdLeaseSets *sets, uint32_t set)
{
	uint32_t slot, base = set * sets->slots;
	for (slot = 0u; slot < sets->slots; slot++)
		if ((sets->phase[base + slot] & LEASE_PHASE_POISONED) != 0u)
			return 1u;
	return 0u;
}

static void poison_held_slots(SparkWeightdLeaseSets *sets, uint32_t set)
{
	uint32_t slot, idx;
	for (slot = 0u; slot < sets->slots; slot++) {
		idx = set * sets->slots + slot;
		if (sets->identifier[idx] != 0u)
			sets->phase[idx] |= LEASE_PHASE_POISONED;
	}
}

SparkStatus SparkWeightdLeaseSetsDestroy(SparkWeightdLeaseSets *sets)
{
	uint32_t set;
	if (!sets)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (set = 0u; set < sets->set_count; set++)
		if (SparkWeightdLeaseSetsHeld(sets, set))
			SPARK_FAIL(SPARK_STATUS_BUSY);
	munmap(sets, sets->slab_bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus release_slot(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint32_t idx, uint64_t deadline)
{
	uint32_t poison = sets->phase[idx] & LEASE_PHASE_POISONED;
	uint32_t base_phase = sets->phase[idx] & ~LEASE_PHASE_POISONED;
	uint64_t now;
	SparkStatus st;
	if (!sets->identifier[idx]) {
		sets->phase[idx] = LEASE_SET_EMPTY;
		return base_phase == LEASE_SET_EMPTY ?
			SPARK_STATUS_OK : SPARK_STATUS_VALIDATION_FAILED;
	}
	if (base_phase == LEASE_SET_BEGUN) {
		st = sets->record(sets->context, map, sets->identifier[idx]);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		base_phase = LEASE_SET_RECORDED;
		sets->phase[idx] = base_phase | poison;
	}
	now = SparkMonotonicNs();
	if (!now || now >= deadline)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	st = base_phase == LEASE_SET_RECORDED ?
		SparkWeightdMapReleaseCompleted(map, sets->identifier[idx], deadline - now) :
		SparkWeightdMapRelease(map, sets->identifier[idx], deadline - now);
	if (st == SPARK_STATUS_OK) {
		sets->identifier[idx] = 0u;
		sets->phase[idx] = LEASE_SET_EMPTY;
	}
	SPARK_RETURN(st);
}

static SparkStatus lease_deadline(uint64_t timeout, uint64_t *deadline)
{
	uint64_t now = SparkMonotonicNs();
	if (!timeout || !now || timeout > UINT64_MAX - now)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*deadline = now + timeout;
	return SPARK_STATUS_OK;
}

static SparkStatus release_set_until(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint32_t set, uint64_t deadline)
{
	SparkStatus st, res = SPARK_STATUS_OK;
	uint32_t slot;
	if (!SparkWeightdLeaseSetsHeld(sets, set))
		return SPARK_STATUS_OK;
	if (!map)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (slot = 0u; slot < sets->slots; slot++) {
		st = release_slot(sets, map, set * sets->slots + slot, deadline);
		if (st != SPARK_STATUS_OK && res == SPARK_STATUS_OK)
			res = st;
	}
	SPARK_RETURN(res);
}

SparkStatus SparkWeightdLeaseSetsRelease(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint32_t set, uint64_t timeout)
{
	uint64_t deadline = 0u;
	if (!sets || set >= sets->set_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (lease_deadline(timeout, &deadline) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return release_set_until(sets, map, set, deadline);
}

SparkStatus SparkWeightdLeaseSetsDrop(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint64_t timeout)
{
	SparkStatus st, res = SPARK_STATUS_OK;
	uint64_t deadline = 0u;
	uint32_t set;
	if (!sets || lease_deadline(timeout, &deadline) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (set = 0u; set < sets->set_count; set++) {
		st = release_set_until(sets, map, set, deadline);
		if (st != SPARK_STATUS_OK && res == SPARK_STATUS_OK)
			res = st;
	}
	SPARK_RETURN(res);
}

SparkStatus SparkWeightdLeaseSetsRecord(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint32_t set)
{
	SparkStatus st;
	uint32_t slot, idx;
	if (!sets || set >= sets->set_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (set_poisoned(sets, set) != 0u)
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	for (slot = 0u; slot < sets->slots; slot++) {
		idx = set * sets->slots + slot;
		if (sets->phase[idx] != LEASE_SET_BEGUN)
			continue;
		if (!map)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		st = sets->record(sets->context, map, sets->identifier[idx]);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		sets->phase[idx] = LEASE_SET_RECORDED;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus acquire_slot(const SparkWeightdLeaseTakeReq *req,
	uint32_t slot, uint64_t deadline, void **base)
{
	SparkWeightdLeaseSets *sets = req->sets;
	uint32_t first = slot * SPARK_WEIGHTD_LEASE_GROUPS_MAX;
	uint32_t rem = req->count - first;
	uint32_t chunk = rem < SPARK_WEIGHTD_LEASE_GROUPS_MAX ?
		rem : SPARK_WEIGHTD_LEASE_GROUPS_MAX;
	uint32_t idx = req->set * sets->slots + slot;
	uint64_t now = SparkMonotonicNs();
	SparkStatus st;
	if (!now || now >= deadline)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	st = SparkWeightdMapAcquire(req->map, req->keys + first,
		chunk, &sets->identifier[idx], deadline - now);
	if (sets->identifier[idx])
		sets->phase[idx] = LEASE_SET_ACQUIRED;
	if (st == SPARK_STATUS_OK && !sets->identifier[idx])
		st = SPARK_STATUS_VALIDATION_FAILED;
	if (st == SPARK_STATUS_OK)
		st = SparkWeightdMapBeginUse(req->map, sets->identifier[idx], base);
	if (st == SPARK_STATUS_OK)
		sets->phase[idx] = LEASE_SET_BEGUN;
	return st;
}

static int32_t take_req_ok(const SparkWeightdLeaseTakeReq *r)
{
	if (!r || !r->sets || !r->map)
		return 0;
	if (r->set >= r->sets->set_count || !r->keys || !r->count)
		return 0;
	if ((uint64_t)r->count > (uint64_t)r->sets->slots * SPARK_WEIGHTD_LEASE_GROUPS_MAX)
		return 0;
	return !SparkWeightdLeaseSetsHeld(r->sets, r->set) ||
		set_poisoned(r->sets, r->set) != 0u;
}

static void rollback_partial_take(const SparkWeightdLeaseTakeReq *req, uint64_t deadline)
{
	uint64_t now = SparkMonotonicNs();
	uint64_t rb_dl = deadline;
	if (now != 0u && rb_dl <= now) {
		uint64_t grace = req->timeout < LEASE_ROLLBACK_GRACE_NS ?
			req->timeout : LEASE_ROLLBACK_GRACE_NS;
		rb_dl = grace > UINT64_MAX - now ? UINT64_MAX : now + grace;
	}
	if (release_set_until(req->sets, req->map, req->set, rb_dl) != SPARK_STATUS_OK)
		poison_held_slots(req->sets, req->set);
}

SparkStatus SparkWeightdLeaseSetTake(const SparkWeightdLeaseTakeReq *req, void **base)
{
	uint64_t deadline = 0u;
	uint32_t slots, slot;
	SparkStatus st = SPARK_STATUS_OK;
	if (!base)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*base = 0;
	if (!take_req_ok(req) || lease_deadline(req->timeout, &deadline) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (set_poisoned(req->sets, req->set) != 0u) {
		st = release_set_until(req->sets, req->map, req->set, deadline);
		if (st != SPARK_STATUS_OK) {
			poison_held_slots(req->sets, req->set);
			SPARK_RETURN(st);
		}
	}
	slots = 1u + (req->count - 1u) / SPARK_WEIGHTD_LEASE_GROUPS_MAX;
	for (slot = 0u; slot < slots && st == SPARK_STATUS_OK; slot++)
		st = acquire_slot(req, slot, deadline, base);
	if (st == SPARK_STATUS_OK)
		return SPARK_STATUS_OK;
	*base = 0;
	rollback_partial_take(req, deadline);
	SPARK_RETURN(st);
}

SparkStatus SparkWeightdLeaseSetsSize(const SparkWeightdLeaseFitReq *r,
	uint64_t *widest, uint64_t *pool_chunks)
{
	uint64_t chunks;
	uint32_t layer;
	SparkStatus st;
	if (!widest || !pool_chunks)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*widest = *pool_chunks = 0u;
	if (!r || !r->manifest || !r->attached || !r->attached->chunk_bytes)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!r->layers || !r->set_count || r->set_count > r->layers)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (layer = 0u; layer + r->set_count <= r->layers; layer++) {
		st = SparkWeightdManifestLayerChunks(r->manifest,
			r->attached->chunk_bytes, layer, r->set_count, &chunks);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		if (chunks > *widest)
			*widest = chunks;
	}
	*pool_chunks = r->attached->expert_pool_bytes > r->attached->arena_bytes ?
		UINT64_MAX : r->attached->expert_pool_bytes / r->attached->chunk_bytes;
	return SPARK_STATUS_OK;
}
