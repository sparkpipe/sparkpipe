#include "sparkpipe/spark_expert_working_set.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_step_verdict.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int32_t working_set_args_valid(uint32_t layers, uint32_t experts,
	uint32_t pack_stride, uint32_t cap_keys, SparkExpertWorkingSetAcquire acquire)
{
	if (layers == 0u || experts == 0u || pack_stride <= experts) {
		return 0;
	}
	if (acquire == 0 || cap_keys == 0u) {
		return 0;
	}
	return ((uint64_t)layers * pack_stride <= UINT32_MAX &&
		cap_keys <= layers * experts) ? 1 : 0;
}

SparkStatus SparkExpertWorkingSetCreate(SparkExpertWorkingSet *set, uint32_t layers,
	uint32_t experts, uint32_t pack_stride, uint32_t cap_keys,
	SparkExpertWorkingSetAcquire acquire, void *acquire_context)
{
	if (set == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(set, 0, sizeof(*set));
	if (!working_set_args_valid(layers, experts, pack_stride, cap_keys, acquire)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	set->stride = (experts + 31u) / 32u;
	uint64_t words = (uint64_t)layers * set->stride;
	set->cover = (uint32_t *)calloc((size_t)words, sizeof(uint32_t));
	if (set->cover == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	set->layers = layers;
	set->experts = experts;
	set->pack_stride = pack_stride;
	set->cap_keys = cap_keys;
	set->acquire = acquire;
	set->acquire_context = acquire_context;
	return SPARK_STATUS_OK;
}

void SparkExpertWorkingSetDestroy(SparkExpertWorkingSet *set)
{
	if (set == 0) {
		return;
	}
	free(set->cover);
	memset(set, 0, sizeof(*set));
}

uint32_t SparkExpertWorkingSetCovered(const SparkExpertWorkingSet *set,
	uint32_t layer, uint32_t expert)
{
	if (set == 0 || set->cover == 0 || layer >= set->layers || expert >= set->experts) {
		return 0u;
	}
	return (set->cover[(uint64_t)layer * set->stride + (expert >> 5u)] >>
		(expert & 31u)) & 1u;
}

uint64_t SparkExpertWorkingSetCoverBytes(const SparkExpertWorkingSet *set)
{
	return set != 0 ? (uint64_t)set->layers * set->stride * sizeof(uint32_t) : 0u;
}

static int32_t compare_expert_key(const void *left, const void *right)
{
	uint32_t a = *(const uint32_t *)left;
	uint32_t b = *(const uint32_t *)right;
	return a < b ? -1 : (a > b ? 1 : 0);
}

static uint32_t unique_expert_keys(uint32_t *keys, uint32_t count)
{
	uint32_t unique = 0u;
	qsort(keys, count, sizeof(*keys), compare_expert_key);
	for (uint32_t index = 0u; index < count; index++) {
		if (unique == 0u || keys[unique - 1u] != keys[index]) {
			keys[unique++] = keys[index];
		}
	}
	return unique;
}

static SparkStatus collect_fresh_keys(const SparkExpertWorkingSet *set,
	const uint32_t *keys, uint32_t count, uint32_t *fresh, uint32_t *fresh_count)
{
	uint32_t unique = 0u;
	for (uint32_t index = 0u; index < count; index++) {
		uint32_t layer = keys[index] / set->pack_stride;
		uint32_t expert = keys[index] % set->pack_stride;
		if (layer >= set->layers || expert >= set->experts) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		if (SparkExpertWorkingSetCovered(set, layer, expert) == 0u) {
			fresh[unique++] = keys[index];
		}
	}
	*fresh_count = unique_expert_keys(fresh, unique);
	return SPARK_STATUS_OK;
}

SparkStatus SparkExpertWorkingSetAdd(SparkExpertWorkingSet *set, const uint32_t *keys,
	uint32_t count)
{
	if (set == 0 || set->cover == 0 || (count != 0u && keys == 0)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (count == 0u) {
		return SPARK_STATUS_OK;
	}
	uint32_t *fresh = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
	if (fresh == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	uint32_t fresh_count = 0u;
	SparkStatus status = collect_fresh_keys(set, keys, count, fresh, &fresh_count);
	if (status == SPARK_STATUS_OK && fresh_count > set->cap_keys - set->key_count) {
		status = SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if (status == SPARK_STATUS_OK && fresh_count != 0u) {
		status = set->acquire(set->acquire_context, fresh, fresh_count);
	}
	if (status != SPARK_STATUS_OK) {
		set->grow_denied += status != SPARK_STATUS_INVALID_ARGUMENT ? 1u : 0u;
		free(fresh);
		SPARK_FAIL(status);
	}
	for (uint32_t index = 0u; index < fresh_count; index++) {
		uint32_t layer = fresh[index] / set->pack_stride;
		uint32_t expert = fresh[index] % set->pack_stride;
		set->cover[(uint64_t)layer * set->stride + (expert >> 5u)] |=
			UINT32_C(1) << (expert & 31u);
	}
	set->key_count += fresh_count;
	set->grown += fresh_count;
	set->generation += fresh_count != 0u ? 1u : 0u;
	free(fresh);
	return SPARK_STATUS_OK;
}

static int32_t anchors_range_valid(const SparkExpertWorkingSet *set, uint32_t first_layer,
	uint32_t layer_count, const uint32_t *missing_layer)
{
	if (set == 0 || set->cover == 0 || missing_layer == 0) {
		return 0;
	}
	return (first_layer <= set->layers &&
		layer_count <= set->layers - first_layer) ? 1 : 0;
}

SparkStatus SparkExpertWorkingSetCheckAnchors(const SparkExpertWorkingSet *set,
	uint32_t first_layer, uint32_t layer_count, uint32_t *missing_layer)
{
	if (!anchors_range_valid(set, first_layer, layer_count, missing_layer)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*missing_layer = UINT32_MAX;
	for (uint32_t layer = first_layer; layer < first_layer + layer_count; layer++) {
		uint32_t held = 0u;
		for (uint32_t word = 0u; word < set->stride && held == 0u; word++) {
			held = set->cover[(uint64_t)layer * set->stride + word] != 0u ? 1u : 0u;
		}
		if (held == 0u) {
			*missing_layer = layer;
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus scan_miss_layers(const SparkExpertWorkingSet *set,
	const volatile uint32_t *miss, uint32_t entries,
	uint32_t *first_layer, uint32_t *last_layer)
{
	*first_layer = UINT32_MAX;
	*last_layer = 0u;
	for (uint32_t index = 0u; index < entries; index++) {
		uint32_t entry = miss[SPARK_STEP_MISS_ENTRIES + index];
		uint32_t layer = entry / set->pack_stride;
		uint32_t expert = entry % set->pack_stride;
		if (layer >= set->layers || expert > set->experts) {
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
		*first_layer = layer < *first_layer ? layer : *first_layer;
		*last_layer = layer > *last_layer ? layer : *last_layer;
	}
	return SPARK_STATUS_OK;
}

static int32_t harvest_args_valid(const SparkExpertWorkingSet *set,
	const volatile uint32_t *miss, uint32_t ring_capacity,
	const uint32_t *keys, const SparkExpertMissHarvest *harvest)
{
	if (set == 0 || miss == 0 || keys == 0) {
		return 0;
	}
	return (harvest != 0 && ring_capacity != 0u) ? 1 : 0;
}

SparkStatus SparkExpertWorkingSetHarvest(SparkExpertWorkingSet *set,
	const volatile uint32_t *miss, uint32_t ring_capacity, uint32_t *keys,
	uint32_t key_capacity, SparkExpertMissHarvest *harvest)
{
	if (!harvest_args_valid(set, miss, ring_capacity, keys, harvest)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(harvest, 0, sizeof(*harvest));
	harvest->first_layer = UINT32_MAX;
	harvest->recorded = miss[SPARK_STEP_MISS_COUNT];
	harvest->entries = harvest->recorded < ring_capacity ? harvest->recorded : ring_capacity;
	set->harvests++;
	if ((miss[SPARK_STEP_MISS_FLAG] != 0u) != (harvest->recorded != 0u)) {
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	if (harvest->recorded == 0u) {
		return SPARK_STATUS_OK;
	}
	uint32_t first_layer = 0u;
	uint32_t last_layer = 0u;
	SparkStatus status = scan_miss_layers(set, miss, harvest->entries,
		&first_layer, &last_layer);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	harvest->first_layer = first_layer;
	if (harvest->recorded > ring_capacity) {
		set->harvest_overflow++;
		if (last_layer == first_layer) {
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
	}
	uint32_t count = 0u;
	for (uint32_t index = 0u; index < harvest->entries; index++) {
		uint32_t entry = miss[SPARK_STEP_MISS_ENTRIES + index];
		if (entry / set->pack_stride != first_layer) {
			continue;
		}
		if (entry % set->pack_stride >= set->experts) {
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
		if (count >= key_capacity) {
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		keys[count++] = entry;
	}
	harvest->key_count = unique_expert_keys(keys, count);
	return SPARK_STATUS_OK;
}
