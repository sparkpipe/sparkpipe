#ifndef SPARKPIPE_SPARK_STAGE_MODULE_CLAIMS_H
#define SPARKPIPE_SPARK_STAGE_MODULE_CLAIMS_H

#include <stdatomic.h>
#include <stdint.h>

#include "sparkpipe/spark_status.h"

#define SPARK_STAGE_MODULE_SLOT_FREE 0u
#define SPARK_STAGE_MODULE_SLOT_CLAIMED 1u

typedef SparkStatus (*SparkStageModuleClaimedIndexPrepareFunction)(void *prepare_context);

typedef struct SparkStageModuleClaimedLaneContext {
    const atomic_uint *index_states;
    uint32_t index_capacity;
} SparkStageModuleClaimedLaneContext;

typedef struct SparkModuleClaimPrepCtx {
    atomic_uint *index_states;
    uint32_t index_capacity;
    const uint32_t *indices;
    uint32_t index_count;
    SparkStageModuleClaimedIndexPrepareFunction prepare_function;
    void *prepare_context;
} SparkModuleClaimPrepCtx;

SparkStatus SparkModuleSlotClaim(
    atomic_uint *slot_states,
    uint32_t slot_count,
    uint32_t *slot_index);
SparkStatus SparkModuleSetClaim(
    atomic_uint *index_states,
    uint32_t index_capacity,
    const uint32_t *indices,
    uint32_t index_count);
SparkStatus SparkModuleClaimOrdinal(
    const atomic_uint *index_states,
    uint32_t index_capacity,
    uint32_t index,
    uint32_t *ordinal_out);

static inline SparkStatus SparkModuleLaneOrdinal(
    void *context,
    uint32_t lane_id,
    uint32_t *ordinal_out)
{
    const SparkStageModuleClaimedLaneContext *lanes =
        (const SparkStageModuleClaimedLaneContext *)context;
    if (lanes == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SparkModuleClaimOrdinal(
        lanes->index_states, lanes->index_capacity, lane_id, ordinal_out);
}

SparkStatus SparkModuleClaimPrep(const SparkModuleClaimPrepCtx *ctx);
void SparkModuleSetRelease(
    atomic_uint *index_states,
    uint32_t index_capacity,
    const uint32_t *indices,
    uint32_t index_count);
void SparkModuleStateInit(atomic_uint *states, uint32_t state_count);
uint32_t SparkModuleFreeCount(const atomic_uint *slot_states, uint32_t slot_count);
void SparkModuleSlotRelease(
    atomic_uint *slot_states,
    uint32_t slot_count,
    uint32_t slot_index);

#define SparkStageModuleSlotClaim SparkModuleSlotClaim
#define SparkStageModuleIndexSetClaim SparkModuleSetClaim
#define SparkStageModuleIndexClaimOrdinal SparkModuleClaimOrdinal
#define SparkStageModuleClaimedLaneOrdinal SparkModuleLaneOrdinal
#define SparkStageModuleIndexSetClaimAndPrepare(st_, cp_, ix_, cn_, pf_, pc_) \
    SparkModuleClaimPrep(&(const SparkModuleClaimPrepCtx){ \
        (st_), (cp_), (ix_), (cn_), (pf_), (pc_) })
#define SparkStageModuleIndexSetRelease SparkModuleSetRelease
#define SparkStageModuleAtomicStateArrayInitialize SparkModuleStateInit
#define SparkStageModuleSlotAvailableCount SparkModuleFreeCount
#define SparkStageModuleSlotRelease SparkModuleSlotRelease

#endif
