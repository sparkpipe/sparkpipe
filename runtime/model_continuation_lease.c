#include "model_continuation_lease.h"
#include "sparkpipe/spark_error_site.h"

#include <string.h>

void SparkLeaseInvalidate(SparkModelContinuationLease *lease)
{
    if (lease != 0) {
        memset(lease, 0, sizeof(*lease));
    }
}

uint32_t SparkLeaseIsActive(const SparkModelContinuationLease *lease)
{
    return (lease != 0 && lease->lease_client_generation != 0u) ? 1u : 0u;
}

SparkStatus SparkLeaseEstablish(
    SparkModelContinuationLease *lease,
    uint64_t client_generation,
    uint64_t control_generation,
    uint64_t next_sequence_position,
    uint64_t step_generation)
{
    if (lease == 0 || client_generation == 0u ||
        control_generation == 0u || step_generation == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    lease->lease_client_generation = client_generation;
    lease->lease_control_generation = control_generation;
    lease->next_sequence_position = next_sequence_position;
    lease->last_step_generation = step_generation;
    return SPARK_STATUS_OK;
}

SparkStatus SparkLeaseDecodePos(
    uint64_t context_token_count,
    uint32_t tokens_per_sequence,
    uint64_t *next_sequence_position)
{
    uint64_t advance;
    if (tokens_per_sequence == 0u || next_sequence_position == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    advance = (uint64_t)tokens_per_sequence - 1u;
    if (context_token_count > UINT64_MAX - advance) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    *next_sequence_position = context_token_count + advance;
    return SPARK_STATUS_OK;
}

SparkStatus SparkLeaseVerifyPos(
    uint64_t sequence_position,
    uint32_t kept_token_count,
    uint64_t *next_sequence_position)
{
    if (kept_token_count == 0u || next_sequence_position == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (sequence_position > UINT64_MAX - kept_token_count) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    *next_sequence_position = sequence_position + kept_token_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkLeaseValidate(
    const SparkModelContinuationLease *lease,
    uint64_t client_generation,
    uint64_t control_generation,
    uint64_t sequence_position,
    uint64_t step_generation)
{
    if (lease == 0 || client_generation == 0u ||
        control_generation == 0u || step_generation == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (lease->lease_client_generation == 0u) {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (lease->lease_client_generation != client_generation ||
        lease->lease_control_generation != control_generation ||
        lease->next_sequence_position != sequence_position ||
        step_generation <= lease->last_step_generation) {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}
