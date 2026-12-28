#include "sparkpipe/spark_stage_module_claims.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_model_driver.h"

SparkStatus SparkModuleSlotClaim(
    atomic_uint *slot_states,
    uint32_t slot_count,
    uint32_t *slot_index)
{
    if (slot_states == 0 || slot_index == 0 || slot_count == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *slot_index = SPARK_MODEL_DRIVER_INVALID_DISPATCH_SLOT;
    for (uint32_t index = 0u; index < slot_count; index++) {
        uint32_t expected = SPARK_STAGE_MODULE_SLOT_FREE;
        if (atomic_compare_exchange_strong_explicit(
                &slot_states[index],
                &expected,
                SPARK_STAGE_MODULE_SLOT_CLAIMED,
                memory_order_acquire,
                memory_order_relaxed)) {
            *slot_index = index;
            return SPARK_STATUS_OK;
        }
    }
    SPARK_FAIL(SPARK_STATUS_BUSY);
}

static SparkStatus ClaimConflictStatus(
    const uint32_t *indices,
    uint32_t claimed_count,
    uint32_t index)
{
    for (uint32_t prev = 0u; prev < claimed_count; prev++) {
        if (indices[prev] == index) {
            return SPARK_STATUS_INVALID_ARGUMENT;
        }
    }
    return SPARK_STATUS_BUSY;
}

SparkStatus SparkModuleSetClaim(
    atomic_uint *index_states,
    uint32_t index_capacity,
    const uint32_t *indices,
    uint32_t index_count)
{
    if (index_states == 0 || indices == 0 || index_capacity == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (index_count == 0u || index_count > index_capacity) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    for (uint32_t claimed_count = 0u; claimed_count < index_count; claimed_count++) {
        const uint32_t index = indices[claimed_count];
        uint32_t expected_state = SPARK_STAGE_MODULE_SLOT_FREE;
        if (index >= index_capacity) {
            SparkModuleSetRelease(index_states, index_capacity, indices, claimed_count);
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        if (!atomic_compare_exchange_strong_explicit(
                &index_states[index],
                &expected_state,
                claimed_count + 1u,
                memory_order_acquire,
                memory_order_relaxed)) {
            const SparkStatus status = ClaimConflictStatus(indices, claimed_count, index);
            SparkModuleSetRelease(index_states, index_capacity, indices, claimed_count);
            SPARK_RETURN(status);
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkModuleClaimOrdinal(
    const atomic_uint *index_states,
    uint32_t index_capacity,
    uint32_t index,
    uint32_t *ordinal_out)
{
    uint32_t claim;
    if (index_states == 0 || ordinal_out == 0 || index >= index_capacity) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *ordinal_out = UINT32_MAX;
    claim = (uint32_t)atomic_load_explicit(&index_states[index], memory_order_acquire);
    if (claim == SPARK_STAGE_MODULE_SLOT_FREE) {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (claim > index_capacity) {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    *ordinal_out = claim - 1u;
    return SPARK_STATUS_OK;
}

SparkStatus SparkModuleClaimPrep(const SparkModuleClaimPrepCtx *ctx)
{
    SparkStatus status;
    if (ctx == 0 || ctx->prepare_function == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    status = SparkModuleSetClaim(
        ctx->index_states, ctx->index_capacity, ctx->indices, ctx->index_count);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    status = ctx->prepare_function(ctx->prepare_context);
    if (status != SPARK_STATUS_OK) {
        SparkModuleSetRelease(
            ctx->index_states, ctx->index_capacity, ctx->indices, ctx->index_count);
    }
    SPARK_RETURN(status);
}

void SparkModuleSetRelease(
    atomic_uint *index_states,
    uint32_t index_capacity,
    const uint32_t *indices,
    uint32_t index_count)
{
    if (index_states == 0 || indices == 0) {
        return;
    }
    for (uint32_t offset = 0u; offset < index_count; offset++) {
        const uint32_t index = indices[offset];
        if (index < index_capacity) {
            atomic_store_explicit(
                &index_states[index], SPARK_STAGE_MODULE_SLOT_FREE, memory_order_release);
        }
    }
}

void SparkModuleStateInit(atomic_uint *states, uint32_t state_count)
{
    if (states == 0) {
        return;
    }
    for (uint32_t state_index = 0u; state_index < state_count; state_index++) {
        atomic_init(&states[state_index], SPARK_STAGE_MODULE_SLOT_FREE);
    }
}

uint32_t SparkModuleFreeCount(const atomic_uint *slot_states, uint32_t slot_count)
{
    uint32_t available_count = 0u;
    if (slot_states == 0) {
        return 0u;
    }
    for (uint32_t index = 0u; index < slot_count; index++) {
        if (atomic_load_explicit(&slot_states[index], memory_order_relaxed) ==
            SPARK_STAGE_MODULE_SLOT_FREE) {
            available_count++;
        }
    }
    return available_count;
}

void SparkModuleSlotRelease(
    atomic_uint *slot_states,
    uint32_t slot_count,
    uint32_t slot_index)
{
    if (slot_states == 0 ||
        slot_index == SPARK_MODEL_DRIVER_INVALID_DISPATCH_SLOT ||
        slot_index >= slot_count) {
        return;
    }
    atomic_store_explicit(
        &slot_states[slot_index], SPARK_STAGE_MODULE_SLOT_FREE, memory_order_release);
}
