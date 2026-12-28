#ifndef MODEL_PIPELINE_CLIENT_HELPERS_H
#define MODEL_PIPELINE_CLIENT_HELPERS_H

typedef struct {
    uint32_t continuation;
    uint32_t tokens_only;
    uint32_t spans;
    uint32_t message_bytes;
} sp_submit_plan_t;

static SparkStatus sp_validate_submit(
    SparkModelPipelineClient *pl, const SparkModelServingSubmission *sub) {
    SparkStatus st;
    if (pl == 0 || sub == 0) { SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
    if (pl->failed_status != SPARK_STATUS_OK) { SPARK_RETURN((SparkStatus)pl->failed_status); }
    st = SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(
        pl->adapter_descriptor, &pl->runtime_limits, sub);
    if (st != SPARK_STATUS_OK) { SPARK_RETURN(st); }
    if (sub->submission_id <= pl->last_submission_id) { SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
    return SparkModelPipelineClientPreflight(pl);
}

static SparkStatus sp_check_cont(
    SparkModelPipelineClient *pl, const SparkModelServingSubmission *sub, sp_submit_plan_t *plan) {
    SparkStatus st = SPARK_STATUS_OK;
    uint32_t rank;
    if (plan->tokens_only != 0u) {
        st = SparkModelResidentIpcCalculateTokenContinuationBytes(
            sub->lane_count, &plan->message_bytes);
    } else if (plan->spans == 0u) {
        uint32_t tree_rows = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u
            ? sub->row_count : 0u;
        st = SparkModelResidentIpcCalculateSubmitBytes(
            sub->lane_count, sub->row_count, sub->cache_block_identity_count,
            sub->model_extension_bytes, tree_rows, &plan->message_bytes);
    }
    for (rank = 0u; st == SPARK_STATUS_OK && rank < pl->rank_count; rank++) {
        st = SparkModelResidentClientCanQueueEncodedContinuation(
            pl->clients[rank], sub->submission_id, plan->message_bytes);
    }
    return st;
}

static SparkStatus sp_encode_submit(
    SparkModelPipelineClient *pl, const SparkModelServingSubmission *sub, sp_submit_plan_t *plan) {
    if (plan->tokens_only != 0u) {
        return SparkModelResidentIpcEncodeTokenContinuation(
            sub, 1u, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
    }
    if (plan->spans != 0u) {
        if (plan->continuation != 0u) {
            return SparkModelResidentIpcEncodeSpanContinuation(
                sub, 1u, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
        }
        return SparkModelResidentIpcEncodeSpanPreparation(
            sub, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
    }
    if (plan->continuation != 0u) {
        return SparkModelResidentIpcEncodeContinuation(
            sub, 1u, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
    }
    return SparkModelResidentIpcEncodePreparation(
        sub, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
}

static SparkStatus sp_queue_error(
    SparkModelPipelineClient *pl, SparkModelPipelineTransaction *tx,
    uint32_t rank, SparkStatus st) {
    uint32_t r;
    SparkModelPipelineClientRecordFailure(tx, st);
    if (st != SPARK_STATUS_BUSY) {
        SparkModelPipelineClientSetFailure(pl, st, rank);
        SparkModelPipelineClientRelease(pl, tx);
        SPARK_RETURN(st);
    }
    if (rank == 0u) {
        SparkModelPipelineClientRelease(pl, tx);
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    if (tx->continued != 0u) {
        SparkModelPipelineClientSetFailure(pl, st, rank);
        SparkModelPipelineClientRelease(pl, tx);
        SPARK_RETURN(st);
    }
    for (r = rank; r < pl->rank_count; r++) {
        tx->result_mask |= UINT32_C(1) << r;
    }
    return SparkModelPipelineClientResolveAdmission(pl, tx);
}

static SparkStatus sp_dispatch_submit(
    SparkModelPipelineClient *pl, SparkModelPipelineTransaction *tx,
    const SparkModelServingSubmission *sub, SparkStatus st, uint32_t msg_bytes) {
    uint32_t rank;
    for (rank = 0u; rank < pl->rank_count; rank++) {
        if (st == SPARK_STATUS_OK) {
            st = SparkModelResidentClientQueueEncoded(
                pl->clients[rank], sub, pl->message, msg_bytes);
        }
        if (st != SPARK_STATUS_OK) { return sp_queue_error(pl, tx, rank, st); }
    }
    return SPARK_STATUS_OK;
}

#endif
