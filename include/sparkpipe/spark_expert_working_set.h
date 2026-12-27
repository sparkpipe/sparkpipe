#ifndef SPARKPIPE_SPARK_EXPERT_WORKING_SET_H
#define SPARKPIPE_SPARK_EXPERT_WORKING_SET_H

#include <stdint.h>
#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef SparkStatus (*SparkExpertWorkingSetAcquire)(
    void *context,
    const uint32_t *keys,
    uint32_t count);

typedef struct SparkExpertWorkingSet {
    uint32_t *cover;
    uint32_t *fresh_scratch;
    uint32_t layers;
    uint32_t experts;
    uint32_t stride;
    uint32_t pack_stride;
    uint32_t cap_keys;
    uint32_t key_count;
    uint64_t generation;
    uint64_t grown;
    uint64_t grow_denied;
    uint64_t harvests;
    uint64_t harvest_overflow;
    SparkExpertWorkingSetAcquire acquire;
    void *acquire_context;
} SparkExpertWorkingSet;

typedef struct SparkExpertMissHarvest {
    uint32_t first_layer;
    uint32_t entries;
    uint32_t recorded;
    uint32_t key_count;
    uint64_t generation;
    uint8_t overflowed;
} SparkExpertMissHarvest;

typedef struct SparkExpertCreateCtx {
    SparkExpertWorkingSet *set;
    uint32_t layers;
    uint32_t experts;
    uint32_t pack_stride;
    uint32_t cap_keys;
    SparkExpertWorkingSetAcquire acquire;
    void *acquire_context;
} SparkExpertCreateCtx;

typedef struct SparkExpertHarvestCtx {
    SparkExpertWorkingSet *set;
    const volatile uint32_t *miss;
    uint32_t ring_capacity;
    uint32_t *keys;
    uint32_t key_capacity;
    SparkExpertMissHarvest *harvest;
} SparkExpertHarvestCtx;

SparkStatus SparkExpertSetInit(const SparkExpertCreateCtx *ctx);
void SparkExpertSetDestroy(SparkExpertWorkingSet *set);
uint32_t SparkExpertSetCovered(const SparkExpertWorkingSet *set, uint32_t layer, uint32_t expert);
SparkStatus SparkExpertSetAdd(SparkExpertWorkingSet *set, const uint32_t *keys, uint32_t count);
SparkStatus SparkExpertSetAnchors(
    const SparkExpertWorkingSet *set,
    uint32_t first_layer,
    uint32_t layer_count,
    uint32_t *missing_layer);
SparkStatus SparkExpertSetHarvest(const SparkExpertHarvestCtx *ctx);
uint64_t SparkExpertSetBytes(const SparkExpertWorkingSet *set);

#define SparkExpertWorkingSetCreate(st_, ly_, ex_, ps_, ck_, aq_, ac_) \
    SparkExpertSetInit(&(const SparkExpertCreateCtx){ \
        (st_), (ly_), (ex_), (ps_), (ck_), (aq_), (ac_) })
#define SparkExpertWorkingSetDestroy SparkExpertSetDestroy
#define SparkExpertWorkingSetCovered SparkExpertSetCovered
#define SparkExpertWorkingSetAdd SparkExpertSetAdd
#define SparkExpertWorkingSetCheckAnchors SparkExpertSetAnchors
#define SparkExpertWorkingSetHarvest(st_, ms_, rc_, ks_, kc_, hv_) \
    SparkExpertSetHarvest(&(const SparkExpertHarvestCtx){ \
        (st_), (ms_), (rc_), (ks_), (kc_), (hv_) })
#define SparkExpertWorkingSetCoverBytes SparkExpertSetBytes

#ifdef __cplusplus
}
#endif

#endif
