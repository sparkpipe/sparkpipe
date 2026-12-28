#include "sparkpipe/spark_expert_working_set.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_step_verdict.h"
#include <stdlib.h>
#include <string.h>

static uint32_t *ews_create_words(size_t count)
{
    return (uint32_t *)calloc(count, sizeof(uint32_t));
}

static void ews_destroy_words(uint32_t *words)
{
    free(words);
}

static int32_t ews_create_valid(const SparkExpertCreateCtx *c)
{
    if (c->layers == 0u || c->experts == 0u || c->pack_stride <= c->experts) {
        return 0;
    }
    if (c->acquire == 0 || c->cap_keys == 0u) {
        return 0;
    }
    if ((uint64_t)c->layers * c->pack_stride > UINT32_MAX) {
        return 0;
    }
    return c->cap_keys <= (uint64_t)c->layers * c->experts;
}

SparkStatus SparkExpertSetInit(const SparkExpertCreateCtx *c)
{
    SparkExpertWorkingSet *set;
    uint64_t words;
    uint64_t max_experts;
    if (c == 0 || c->set == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    set = c->set;
    memset(set, 0, sizeof(*set));
    if (!ews_create_valid(c)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    set->stride = (c->experts + 31u) / 32u;
    words = (uint64_t)c->layers * set->stride;
    max_experts = (uint64_t)c->layers * c->experts;
    set->cover = ews_create_words((size_t)words);
    set->fresh_scratch = ews_create_words((size_t)max_experts);
    if (set->cover == 0 || set->fresh_scratch == 0) {
        SparkExpertSetDestroy(set);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    set->layers = c->layers;
    set->experts = c->experts;
    set->pack_stride = c->pack_stride;
    set->cap_keys = c->cap_keys;
    set->acquire = c->acquire;
    set->acquire_context = c->acquire_context;
    return SPARK_STATUS_OK;
}

void SparkExpertSetDestroy(SparkExpertWorkingSet *set)
{
    if (set == 0) {
        return;
    }
    ews_destroy_words(set->cover);
    ews_destroy_words(set->fresh_scratch);
    memset(set, 0, sizeof(*set));
}

uint32_t SparkExpertSetCovered(const SparkExpertWorkingSet *set, uint32_t layer, uint32_t expert)
{
    if (set == 0 || set->cover == 0) {
        return 0u;
    }
    if (layer >= set->layers || expert >= set->experts) {
        return 0u;
    }
    return (set->cover[(uint64_t)layer * set->stride + (expert >> 5u)] >> (expert & 31u)) & 1u;
}

uint64_t SparkExpertSetBytes(const SparkExpertWorkingSet *set)
{
    return set != 0 ? (uint64_t)set->layers * set->stride * sizeof(uint32_t) : 0u;
}

static void ews_sort_u32(uint32_t *keys, uint32_t count)
{
    uint32_t gap = count / 2u;
    while (gap > 0u) {
        for (uint32_t i = gap; i < count; i++) {
            const uint32_t val = keys[i];
            uint32_t j = i;
            while (j >= gap && keys[j - gap] > val) {
                keys[j] = keys[j - gap];
                j -= gap;
            }
            keys[j] = val;
        }
        gap /= 2u;
    }
}

static uint32_t ews_unique_u32(uint32_t *keys, uint32_t count)
{
    uint32_t unique = 0u;
    ews_sort_u32(keys, count);
    for (uint32_t index = 0u; index < count; index++) {
        if (unique == 0u || keys[unique - 1u] != keys[index]) {
            keys[unique++] = keys[index];
        }
    }
    return unique;
}

static SparkStatus ews_collect_fresh(
    SparkExpertWorkingSet *set,
    const uint32_t *keys,
    uint32_t count,
    uint32_t *fresh_count)
{
    const uint32_t scratch_cap = set->layers * set->experts;
    uint32_t unique = 0u;
    for (uint32_t index = 0u; index < count; index++) {
        const uint32_t key = keys[index];
        const uint32_t layer = key / set->pack_stride;
        const uint32_t expert = key % set->pack_stride;
        if (layer >= set->layers || expert >= set->experts) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        if (SparkExpertSetCovered(set, layer, expert) != 0u) {
            continue;
        }
        if (unique == scratch_cap) {
            unique = ews_unique_u32(set->fresh_scratch, unique);
            if (unique == scratch_cap) {
                continue;
            }
        }
        set->fresh_scratch[unique++] = key;
    }
    *fresh_count = ews_unique_u32(set->fresh_scratch, unique);
    return SPARK_STATUS_OK;
}

static void ews_commit_fresh(SparkExpertWorkingSet *set, uint32_t fresh_count)
{
    for (uint32_t index = 0u; index < fresh_count; index++) {
        const uint32_t key = set->fresh_scratch[index];
        const uint32_t layer = key / set->pack_stride;
        const uint32_t expert = key % set->pack_stride;
        set->cover[(uint64_t)layer * set->stride + (expert >> 5u)] |=
            UINT32_C(1) << (expert & 31u);
    }
    set->key_count += fresh_count;
    set->grown += fresh_count;
    set->generation += fresh_count != 0u ? 1u : 0u;
}

SparkStatus SparkExpertSetAdd(
    SparkExpertWorkingSet *set,
    const uint32_t *keys,
    uint32_t count)
{
    uint32_t fresh_count = 0u;
    SparkStatus status;
    if (set == 0 || set->cover == 0 || set->fresh_scratch == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (count != 0u && keys == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (count == 0u) {
        return SPARK_STATUS_OK;
    }
    status = ews_collect_fresh(set, keys, count, &fresh_count);
    if (status == SPARK_STATUS_OK && fresh_count > set->cap_keys - set->key_count) {
        status = SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (status == SPARK_STATUS_OK && fresh_count != 0u) {
        status = set->acquire(set->acquire_context, set->fresh_scratch, fresh_count);
    }
    if (status != SPARK_STATUS_OK) {
        set->grow_denied += status != SPARK_STATUS_INVALID_ARGUMENT ? 1u : 0u;
        SPARK_FAIL(status);
    }
    ews_commit_fresh(set, fresh_count);
    return SPARK_STATUS_OK;
}

static uint32_t ews_layer_held(const SparkExpertWorkingSet *set, uint32_t layer)
{
    for (uint32_t word = 0u; word < set->stride; word++) {
        if (set->cover[(uint64_t)layer * set->stride + word] != 0u) {
            return 1u;
        }
    }
    return 0u;
}

SparkStatus SparkExpertSetAnchors(
    const SparkExpertWorkingSet *set,
    uint32_t first_layer,
    uint32_t layer_count,
    uint32_t *missing_layer)
{
    if (set == 0 || set->cover == 0 || missing_layer == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (first_layer > set->layers || layer_count > set->layers - first_layer) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *missing_layer = UINT32_MAX;
    for (uint32_t layer = first_layer; layer < first_layer + layer_count; layer++) {
        if (ews_layer_held(set, layer) == 0u) {
            *missing_layer = layer;
            SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ews_scan_bounds(
    const SparkExpertWorkingSet *set,
    const volatile uint32_t *miss,
    uint32_t entries,
    uint32_t *first_layer,
    uint32_t *last_layer)
{
    *first_layer = UINT32_MAX;
    *last_layer = 0u;
    for (uint32_t index = 0u; index < entries; index++) {
        const uint32_t entry = miss[SPARK_STEP_MISS_ENTRIES + index];
        const uint32_t layer = entry / set->pack_stride;
        const uint32_t expert = entry % set->pack_stride;
        if (layer >= set->layers || expert >= set->experts) {
            SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
        }
        *first_layer = layer < *first_layer ? layer : *first_layer;
        *last_layer = layer > *last_layer ? layer : *last_layer;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ews_extract_layer_keys(
    const SparkExpertHarvestCtx *c,
    uint32_t first_layer,
    uint32_t *out_count)
{
    uint32_t count = 0u;
    for (uint32_t index = 0u; index < c->harvest->entries; index++) {
        const uint32_t entry = c->miss[SPARK_STEP_MISS_ENTRIES + index];
        if (entry / c->set->pack_stride != first_layer) {
            continue;
        }
        if (entry % c->set->pack_stride >= c->set->experts) {
            SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
        }
        if (count >= c->key_capacity) {
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        c->keys[count++] = entry;
    }
    *out_count = count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkExpertSetHarvest(const SparkExpertHarvestCtx *c)
{
    uint32_t count = 0u;
    uint32_t first_layer;
    uint32_t last_layer;
    SparkStatus status;
    if (c == 0 || c->set == 0 || c->miss == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (c->keys == 0 || c->harvest == 0 || c->ring_capacity == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(c->harvest, 0, sizeof(*c->harvest));
    c->harvest->first_layer = UINT32_MAX;
    c->harvest->recorded = c->miss[SPARK_STEP_MISS_COUNT];
    c->harvest->entries = c->harvest->recorded < c->ring_capacity
        ? c->harvest->recorded
        : c->ring_capacity;
    c->set->harvests++;
    if ((c->miss[SPARK_STEP_MISS_FLAG] != 0u) != (c->harvest->recorded != 0u)) {
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    if (c->harvest->recorded == 0u) {
        return SPARK_STATUS_OK;
    }
    status = ews_scan_bounds(c->set, c->miss, c->harvest->entries, &first_layer, &last_layer);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    c->harvest->first_layer = first_layer;
    if (c->harvest->recorded > c->ring_capacity) {
        c->set->harvest_overflow++;
        if (last_layer == first_layer) {
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
    }
    status = ews_extract_layer_keys(c, first_layer, &count);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    c->harvest->key_count = ews_unique_u32(c->keys, count);
    return SPARK_STATUS_OK;
}
