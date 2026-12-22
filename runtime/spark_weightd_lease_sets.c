#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_weightd_lease_sets.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_weightd_map.h"
#include "sparkpipe/spark_error_site.h"
#include <stdlib.h>
#include <string.h>

enum {
	LEASE_SET_EMPTY,
	LEASE_SET_ACQUIRED,
	LEASE_SET_BEGUN,
	LEASE_SET_RECORDED
};

struct SparkWeightdLeaseSets {
	SparkWeightdLeaseRecord record;
	void *context;
	uint32_t set_count;
	uint32_t slots;
	uint64_t *identifier;
	uint32_t *phase;
};

typedef struct LeaseSlotReq {
	SparkWeightdLeaseSets *sets;
	SparkWeightdMap *map;
	uint32_t index;
	const SparkWeightdExpertKey *keys;
	uint32_t chunk;
	uint64_t timeout;
	void **base;
} LeaseSlotReq;

static void lease_sets_free(SparkWeightdLeaseSets *sets)
{
	if (sets == 0)
		return;
	free(sets->identifier);
	free(sets->phase);
	free(sets);
}

static SparkWeightdLeaseSets *lease_sets_alloc(uint32_t set_count,
	uint32_t slots)
{
	SparkWeightdLeaseSets *sets = calloc(1u, sizeof(*sets));
	size_t total = (size_t)set_count * slots;
	if (sets == 0)
		return 0;
	sets->identifier = calloc(total, sizeof(*sets->identifier));
	sets->phase = calloc(total, sizeof(*sets->phase));
	if (sets->identifier == 0 || sets->phase == 0) {
		lease_sets_free(sets);
		return 0;
	}
	return sets;
}

SparkStatus SparkWeightdLeaseSetsCreate(uint32_t set_count, uint32_t keys_max,
	SparkWeightdLeaseRecord record, void *context,
	SparkWeightdLeaseSets **out)
{
	SparkWeightdLeaseSets *sets;
	uint32_t slots;
	if (out == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*out = 0;
	if (record == 0 || set_count == 0u || keys_max == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (keys_max > (UINT32_MAX - SPARK_WEIGHTD_LEASE_GROUPS_MAX))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	slots = (keys_max + SPARK_WEIGHTD_LEASE_GROUPS_MAX - 1u) /
		SPARK_WEIGHTD_LEASE_GROUPS_MAX;
	sets = lease_sets_alloc(set_count, slots);
	if (sets == 0)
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
	return sets != 0 ? sets->set_count : 0u;
}

uint32_t SparkWeightdLeaseSetsHeld(const SparkWeightdLeaseSets *sets,
	uint32_t set)
{
	uint32_t slot, held = 0u;
	if (sets == 0 || set >= sets->set_count)
		return 0u;
	for (slot = 0u; slot < sets->slots; slot++) {
		if (sets->identifier[(set * sets->slots) + slot] != 0u)
			held++;
	}
	return held;
}

SparkStatus SparkWeightdLeaseSetsDestroy(SparkWeightdLeaseSets *sets)
{
	uint32_t set;
	if (sets == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (set = 0u; set < sets->set_count; set++) {
		if (SparkWeightdLeaseSetsHeld(sets, set) != 0u)
			SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	lease_sets_free(sets);
	return SPARK_STATUS_OK;
}

static SparkStatus release_slot(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint32_t index, uint64_t deadline)
{
	uint64_t now;
	SparkStatus status;
	if (sets->identifier[index] == 0u) {
		return sets->phase[index] == LEASE_SET_EMPTY ?
			SPARK_STATUS_OK : SPARK_STATUS_VALIDATION_FAILED;
	}
	if (sets->phase[index] == LEASE_SET_BEGUN) {
		status = sets->record(sets->context, map, sets->identifier[index]);
		if (status != SPARK_STATUS_OK)
			SPARK_RETURN(status);
		sets->phase[index] = LEASE_SET_RECORDED;
	}
	now = SparkMonotonicNs();
	if (now == 0u || now >= deadline)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	status = sets->phase[index] == LEASE_SET_RECORDED ?
		SparkWeightdMapReleaseCompleted(map, sets->identifier[index],
			deadline - now) :
		SparkWeightdMapRelease(map, sets->identifier[index], deadline - now);
	if (status == SPARK_STATUS_OK) {
		sets->identifier[index] = 0u;
		sets->phase[index] = LEASE_SET_EMPTY;
	}
	SPARK_RETURN(status);
}

SparkStatus SparkWeightdLeaseSetsRelease(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint32_t set, uint64_t timeout)
{
	SparkStatus status, result = SPARK_STATUS_OK;
	uint64_t now = SparkMonotonicNs();
	uint32_t slot;
	if (sets == 0 || set >= sets->set_count || timeout == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (now == 0u || timeout > (UINT64_MAX - now))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkWeightdLeaseSetsHeld(sets, set) == 0u)
		return SPARK_STATUS_OK;
	if (map == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (slot = 0u; slot < sets->slots; slot++) {
		status = release_slot(sets, map, (set * sets->slots) + slot,
			now + timeout);
		if (status != SPARK_STATUS_OK && result == SPARK_STATUS_OK)
			result = status;
	}
	SPARK_RETURN(result);
}

SparkStatus SparkWeightdLeaseSetsReleaseAll(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint64_t timeout)
{
	SparkStatus status, result = SPARK_STATUS_OK;
	uint32_t set;
	if (sets == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (set = 0u; set < sets->set_count; set++) {
		status = SparkWeightdLeaseSetsRelease(sets, map, set, timeout);
		if (status != SPARK_STATUS_OK && result == SPARK_STATUS_OK)
			result = status;
	}
	SPARK_RETURN(result);
}

SparkStatus SparkWeightdLeaseSetsRecord(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint32_t set)
{
	SparkStatus status;
	uint32_t slot;
	if (sets == 0 || set >= sets->set_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (slot = 0u; slot < sets->slots; slot++) {
		uint32_t index = (set * sets->slots) + slot;
		if (sets->phase[index] != LEASE_SET_BEGUN)
			continue;
		if (map == 0)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		status = sets->record(sets->context, map, sets->identifier[index]);
		if (status != SPARK_STATUS_OK)
			SPARK_RETURN(status);
		sets->phase[index] = LEASE_SET_RECORDED;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus acquire_slot(const LeaseSlotReq *req)
{
	SparkWeightdLeaseSets *sets = req->sets;
	uint32_t idx = req->index;
	SparkStatus status = SparkWeightdMapAcquire(req->map, req->keys,
		req->chunk, &sets->identifier[idx], req->timeout);
	if (sets->identifier[idx] != 0u)
		sets->phase[idx] = LEASE_SET_ACQUIRED;
	if (status == SPARK_STATUS_OK && sets->identifier[idx] == 0u)
		status = SPARK_STATUS_VALIDATION_FAILED;
	if (status == SPARK_STATUS_OK)
		status = SparkWeightdMapBeginUse(req->map, sets->identifier[idx],
			req->base);
	if (status == SPARK_STATUS_OK)
		sets->phase[idx] = LEASE_SET_BEGUN;
	return status;
}

SparkStatus SparkWeightdLeaseSetsAcquire(SparkWeightdLeaseSets *sets,
	SparkWeightdMap *map, uint32_t set, const SparkWeightdExpertKey *keys,
	uint32_t count, uint64_t timeout, void **base)
{
	uint32_t first, slot;
	SparkStatus status = SPARK_STATUS_OK;
	if (base == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*base = 0;
	if (sets == 0 || map == 0 || set >= sets->set_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (keys == 0 || count == 0u || timeout == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (count > (sets->slots * SPARK_WEIGHTD_LEASE_GROUPS_MAX) ||
		SparkWeightdLeaseSetsHeld(sets, set) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (first = 0u, slot = 0u; first < count && status == SPARK_STATUS_OK;
		slot++) {
		uint32_t rem = count - first;
		uint32_t chunk = rem < SPARK_WEIGHTD_LEASE_GROUPS_MAX ?
			rem : SPARK_WEIGHTD_LEASE_GROUPS_MAX;
		LeaseSlotReq req = {
			sets, map, (set * sets->slots) + slot, keys + first,
			chunk, timeout, base
		};
		status = acquire_slot(&req);
		first += chunk;
	}
	if (status == SPARK_STATUS_OK)
		return SPARK_STATUS_OK;
	*base = 0;
	(void)SparkWeightdLeaseSetsRelease(sets, map, set, timeout);
	SPARK_RETURN(status);
}

SparkStatus SparkWeightdLeaseSetsFit(const SparkWeightdManifest *manifest,
	const SparkWeightdLazyAttachResult *attached, uint32_t layers,
	uint32_t set_count, uint64_t *widest, uint64_t *pool_chunks)
{
	uint64_t chunks;
	uint32_t layer;
	SparkStatus status;
	if (widest == 0 || pool_chunks == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*widest = 0u;
	*pool_chunks = 0u;
	if (manifest == 0 || attached == 0 || attached->chunk_bytes == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (layers == 0u || set_count == 0u || set_count > layers)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (layer = 0u; layer + set_count <= layers; layer++) {
		status = SparkWeightdManifestLayerChunks(manifest,
			attached->chunk_bytes, layer, set_count, &chunks);
		if (status != SPARK_STATUS_OK)
			SPARK_RETURN(status);
		if (chunks > *widest)
			*widest = chunks;
	}
	*pool_chunks = attached->expert_pool_bytes > attached->arena_bytes ?
		UINT64_MAX : (attached->expert_pool_bytes / attached->chunk_bytes);
	return SPARK_STATUS_OK;
}
