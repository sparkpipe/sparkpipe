#include "sparkpipe/spark_weightd_lease.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_error_site.h"
#include <stdio.h>
#include <sys/mman.h>

SparkStatus SparkWeightdLeaseTableCreate(
	const SparkWeightdManifest *manifest,
	SparkWeightdLeaseTable **out)
{
	SparkWeightdLeaseTable *table;
	size_t raw_bytes;
	size_t slab_bytes;
	void *mapped;
	if (out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*out = 0;
	if (manifest == 0 || manifest->groups == 0 ||
		manifest->group_count > SPARK_WEIGHTD_RANGE_COUNT_MAX) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	raw_bytes = sizeof(*table) + ((size_t)manifest->group_count + 1u) * sizeof(*table->pins);
	slab_bytes = (raw_bytes + 4095u) & ~(size_t)4095u;
	mapped = mmap(0, slab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (mapped == MAP_FAILED) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	table = (SparkWeightdLeaseTable *)mapped;
	table->pins = (uint32_t *)(table + 1);
	table->slab_bytes = slab_bytes;
	table->manifest = manifest;
	table->next_identifier = 1u;
	*out = table;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdLeaseTableDestroy(SparkWeightdLeaseTable *table)
{
	if (table == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (uint32_t idx = 0u; idx < SPARK_WEIGHTD_LEASE_COUNT_MAX; idx++) {
		if (table->leases[idx].count != 0u) {
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
	}
	SparkWeightdLeaseTableFree(table);
	return SPARK_STATUS_OK;
}

void SparkWeightdLeaseTableFree(SparkWeightdLeaseTable *table)
{
	if (table != 0 && table->slab_bytes != 0u) {
		(void)munmap(table, table->slab_bytes);
	}
}

static void sift_groups(uint32_t *groups, uint32_t root, uint32_t count)
{
	for (;;) {
		uint32_t child = (root * 2u) + 1u;
		uint32_t value;
		if (child >= count) {
			return;
		}
		if ((child + 1u) < count && groups[child] < groups[child + 1u]) {
			child++;
		}
		if (groups[root] >= groups[child]) {
			return;
		}
		value = groups[root];
		groups[root] = groups[child];
		groups[child] = value;
		root = child;
	}
}

static void sort_groups(uint32_t *groups, uint32_t count)
{
	for (uint32_t idx = count / 2u; idx > 0u; idx--) {
		sift_groups(groups, idx - 1u, count);
	}
	for (uint32_t idx = count; idx > 1u; idx--) {
		uint32_t value = groups[0];
		groups[0] = groups[idx - 1u];
		groups[idx - 1u] = value;
		sift_groups(groups, 0u, idx - 1u);
	}
}

static void log_lease_miss(const SparkWeightdManifest *manifest, SparkWeightdExpertKey key)
{
	uint32_t layer_groups = 0u;
	uint32_t lo = 0u;
	uint32_t hi = 0u;
	for (uint32_t scan = 0u; scan < manifest->group_count; scan++) {
		if (manifest->groups[scan].layer != key.layer) {
			continue;
		}
		if (layer_groups == 0u || manifest->groups[scan].expert < lo) {
			lo = manifest->groups[scan].expert;
		}
		if (layer_groups == 0u || manifest->groups[scan].expert > hi) {
			hi = manifest->groups[scan].expert;
		}
		layer_groups++;
	}
	fprintf(
		stderr,
		"weightd_parity lease_miss layer=%u expert=%u layer_groups=%u lo=%u hi=%u groups=%u\n",
		key.layer,
		key.expert,
		layer_groups,
		lo,
		hi,
		manifest->group_count);
}

static SparkStatus prepare_groups(
	SparkWeightdLeaseTable *table,
	SparkWeightdLease *lease,
	const SparkWeightdLeaseReq *req,
	uint32_t *unique)
{
	*unique = 0u;
	for (uint32_t idx = 0u; idx < req->count; idx++) {
		const SparkWeightdRangeGroup *group =
			SparkWeightdManifestFind(table->manifest, req->keys[idx].layer, req->keys[idx].expert);
		if (group == 0) {
			log_lease_miss(table->manifest, req->keys[idx]);
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		}
		lease->groups[idx] = (uint32_t)(group - table->manifest->groups);
	}
	sort_groups(lease->groups, req->count);
	for (uint32_t idx = 0u; idx < req->count; idx++) {
		if (*unique == 0u || lease->groups[idx] != lease->groups[*unique - 1u]) {
			lease->groups[(*unique)++] = lease->groups[idx];
		}
	}
	for (uint32_t idx = 0u; idx < *unique; idx++) {
		if (table->pins[lease->groups[idx]] == UINT32_MAX) {
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t lease_req_valid(
	const SparkWeightdLeaseTable *table,
	const SparkWeightdLeaseReq *req)
{
	if (table == 0 || req == 0 || req->owner == 0u || req->keys == 0) {
		return 0u;
	}
	if (req->count == 0u || req->count > SPARK_WEIGHTD_LEASE_GROUPS_MAX) {
		return 0u;
	}
	if (req->lane != SPARK_WEIGHTD_LANE_NONE && req->lane >= SPARK_WEIGHTD_MESH_MAX_LANES) {
		return 0u;
	}
	return 1u;
}

SparkStatus SparkWeightdAcquireReq(
	SparkWeightdLeaseTable *table,
	const SparkWeightdLeaseReq *req,
	uint64_t *identifier)
{
	SparkWeightdLease *lease = 0;
	SparkStatus status;
	uint32_t unique = 0u;
	if (identifier == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*identifier = 0u;
	if (lease_req_valid(table, req) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (table->next_identifier == UINT64_MAX) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (uint32_t idx = 0u; idx < SPARK_WEIGHTD_LEASE_COUNT_MAX; idx++) {
		if (table->leases[idx].count == 0u) {
			lease = &table->leases[idx];
			break;
		}
	}
	if (lease == 0) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	status = prepare_groups(table, lease, req, &unique);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	for (uint32_t idx = 0u; idx < unique; idx++) {
		table->pins[lease->groups[idx]]++;
	}
	lease->count = unique;
	lease->owner = req->owner;
	lease->lane = req->lane;
	lease->identifier = table->next_identifier++;
	*identifier = lease->identifier;
	return SPARK_STATUS_OK;
}

const SparkWeightdLease *SparkWeightdLeaseFind(
	const SparkWeightdLeaseTable *table,
	uint64_t owner,
	uint64_t identifier)
{
	if (table == 0 || owner == 0u || identifier == 0u) {
		return 0;
	}
	for (uint32_t idx = 0u; idx < SPARK_WEIGHTD_LEASE_COUNT_MAX; idx++) {
		if (table->leases[idx].count != 0u &&
			table->leases[idx].owner == owner &&
			table->leases[idx].identifier == identifier) {
			return &table->leases[idx];
		}
	}
	return 0;
}

SparkStatus SparkWeightdLeaseRelease(
	SparkWeightdLeaseTable *table,
	uint64_t owner,
	uint64_t identifier)
{
	const SparkWeightdLease *found = SparkWeightdLeaseFind(table, owner, identifier);
	SparkWeightdLease *lease;
	if (found == 0) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	lease = &table->leases[found - table->leases];
	for (uint32_t idx = 0u; idx < lease->count; idx++) {
		if (table->pins[lease->groups[idx]] == 0u) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	for (uint32_t idx = 0u; idx < lease->count; idx++) {
		table->pins[lease->groups[idx]]--;
	}
	lease->count = 0u;
	lease->owner = 0u;
	lease->lane = SPARK_WEIGHTD_LANE_NONE;
	lease->identifier = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdDropLaneLeases(
	SparkWeightdLeaseTable *table,
	uint32_t lane,
	uint32_t *released_count)
{
	uint32_t released = 0u;
	if (released_count == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*released_count = 0u;
	if (table == 0 || lane >= SPARK_WEIGHTD_MESH_MAX_LANES) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (uint32_t idx = 0u; idx < SPARK_WEIGHTD_LEASE_COUNT_MAX; idx++) {
		SparkStatus status;
		if (table->leases[idx].count == 0u || table->leases[idx].lane != lane) {
			continue;
		}
		status = SparkWeightdLeaseRelease(table, table->leases[idx].owner, table->leases[idx].identifier);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		released++;
	}
	*released_count = released;
	return SPARK_STATUS_OK;
}

static SparkStatus route_count_needed(
	const SparkWeightdRouteSpec *spec,
	uint32_t *needed_out)
{
	uint32_t needed = 0u;
	if (spec->offsets[0] != 0u || spec->offsets[spec->expert_count] != spec->packed_rows) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	for (uint32_t idx = 0u; idx < spec->expert_count; idx++) {
		if (spec->offsets[idx] > spec->offsets[idx + 1u] ||
			spec->offsets[idx + 1u] > spec->packed_rows) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		if (spec->offsets[idx] != spec->offsets[idx + 1u]) {
			needed++;
		}
	}
	*needed_out = needed;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdBuildRouteKeys(
	const SparkWeightdRouteSpec *spec,
	SparkWeightdExpertKey *keys,
	uint32_t capacity,
	uint32_t *count)
{
	SparkStatus status;
	uint32_t needed = 0u;
	if (count == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*count = 0u;
	if (spec == 0 || spec->offsets == 0 || keys == 0 || spec->expert_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (spec->expert_count > SPARK_WEIGHTD_RANGE_COUNT_MAX || spec->packed_rows == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = route_count_needed(spec, &needed);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	if (needed > capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (uint32_t idx = 0u; idx < spec->expert_count; idx++) {
		if (spec->offsets[idx] != spec->offsets[idx + 1u]) {
			keys[*count].layer = spec->layer;
			keys[*count].expert = idx;
			(*count)++;
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdLeaseReleaseOwner(SparkWeightdLeaseTable *table, uint64_t owner)
{
	SparkStatus result = SPARK_STATUS_OK;
	if (table == 0 || owner == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (uint32_t idx = 0u; idx < SPARK_WEIGHTD_LEASE_COUNT_MAX; idx++) {
		if (table->leases[idx].count != 0u && table->leases[idx].owner == owner) {
			SparkStatus status = SparkWeightdLeaseRelease(table, owner, table->leases[idx].identifier);
			if (status != SPARK_STATUS_OK) {
				result = status;
			}
		}
	}
	return result;
}
