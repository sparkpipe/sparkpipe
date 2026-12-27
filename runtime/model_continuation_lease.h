#ifndef SPARKPIPE_MODEL_CONTINUATION_LEASE_H
#define SPARKPIPE_MODEL_CONTINUATION_LEASE_H

#include <stdint.h>

#include "sparkpipe/spark_status.h"

typedef struct SparkModelContinuationLease {
    uint64_t lease_client_generation;
    uint64_t lease_control_generation;
    uint64_t next_sequence_position;
    uint64_t last_step_generation;
    uint8_t active_flag;
} SparkModelContinuationLease;

void SparkLeaseInvalidate(SparkModelContinuationLease *lease);
uint32_t SparkLeaseIsActive(const SparkModelContinuationLease *lease);
SparkStatus SparkLeaseEstablish(
    SparkModelContinuationLease *lease,
    uint64_t client_generation,
    uint64_t control_generation,
    uint64_t next_sequence_position,
    uint64_t step_generation);
SparkStatus SparkLeaseDecodePos(
    uint64_t context_token_count,
    uint32_t tokens_per_sequence,
    uint64_t *next_sequence_position);
SparkStatus SparkLeaseVerifyPos(
    uint64_t sequence_position,
    uint32_t kept_token_count,
    uint64_t *next_sequence_position);
SparkStatus SparkLeaseValidate(
    const SparkModelContinuationLease *lease,
    uint64_t client_generation,
    uint64_t control_generation,
    uint64_t sequence_position,
    uint64_t step_generation);

#define SparkModelContinuationLeaseInvalidate SparkLeaseInvalidate
#define SparkModelContinuationLeaseIsActive SparkLeaseIsActive
#define SparkModelContinuationLeaseEstablish SparkLeaseEstablish
#define SparkModelContinuationLeaseDecodePosition SparkLeaseDecodePos
#define SparkModelContinuationLeaseVerifyPosition SparkLeaseVerifyPos
#define SparkModelContinuationLeaseValidate SparkLeaseValidate

#endif
