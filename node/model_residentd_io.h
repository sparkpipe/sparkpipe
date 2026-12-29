#pragma once

#include "model_residentd_ipc.h"

static SparkStatus resd_validate_cont_lease(
    const SparkModelResidentdRuntime *runtime,
    const SparkModelResidentIpcSubmit *wire,
    const SparkModelServingSubmission *submission)
{
    if (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH)
        return SPARK_STATUS_UNSUPPORTED;
    if ((runtime->adapter_library.adapter_interface.descriptor->capability_flags &
        SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) == 0u)
        return SPARK_STATUS_UNSUPPORTED;
    if (wire->client_generation != runtime->client.generation)
        return SPARK_STATUS_SCHEMA_ERROR;
    for (uint32_t lane_idx = 0u; lane_idx < submission->active_sequence_count; lane_idx++) {
        const SparkModelServingLane *lane = &submission->lanes[lane_idx];
        const SparkModelResidentdSequenceSlot *slot =
            &runtime->sequence_slots[lane->resident_sequence_slot];
        SparkStatus status = SPARK_STATUS_OK;
        if (!resd_slot_matches(slot, lane)) {
            fprintf(stderr,
                "model_residentd slot_mismatch slot=%u bound=%u slot_req=%" PRIu64 " "
                "slot_gen=%" PRIu64 " slot_seq=%" PRIu64 " lane_req=%" PRIu64 " "
                "lane_gen=%" PRIu64 " lane_seq=%" PRIu64 " pos=%" PRIu64 "\n",
                lane->resident_sequence_slot, slot->bound, slot->request_id,
                slot->request_generation, slot->sequence_id, lane->request_id,
                lane->request_generation, lane->sequence_id, lane->sequence_position);
            return SPARK_STATUS_SCHEMA_ERROR;
        }
        status = SparkModelContinuationLeaseValidate(
            &slot->lease, wire->client_generation, submission->control_generation,
            lane->sequence_position, lane->step_generation);
        if (status) {
            fprintf(stderr,
                "model_residentd lease_reject slot=%u status=%u client_gen=%" PRIu64 " "
                "control_gen=%" PRIu64 " pos=%" PRIu64 " step_gen=%" PRIu64 "\n",
                lane->resident_sequence_slot, status, wire->client_generation,
                submission->control_generation, lane->sequence_position, lane->step_generation);
            return status;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_process_cont(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    const SparkModelResidentIpcSubmit *wire = message;
    SparkModelServingSubmission submission;
    SparkModelResidentdRoute *route = 0;
    ResdRouteMsg rmsg = {message, message_bytes, 0u};
    SparkStatus status = SparkModelResidentIpcDecodeSubmission(message, message_bytes, &submission);
    if (!status)
        status = SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(
            runtime->adapter_library.adapter_interface.descriptor,
            &runtime->runtime_limits, &submission);
    if (!status && submission.submission_id <= runtime->client.last_submission_id)
        status = SPARK_STATUS_INVALID_ARGUMENT;
    pthread_mutex_lock(&runtime->mutex);
    if (!status)
        status = resd_validate_cont_lease(runtime, wire, &submission);
    if (!status)
        route = resd_reserve_route(runtime, &submission, wire->header.message_id);
    pthread_mutex_unlock(&runtime->mutex);
    if (status)
        return status;
    if (!route)
        return SPARK_STATUS_BUSY;
    status = resd_bind_route(runtime, route, &rmsg, &submission);
    pthread_mutex_lock(&runtime->mutex);
    if (!status) {
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING;
        runtime->client.last_submission_id = submission.submission_id;
        if (submission.submission_id > runtime->submission_id_floor)
            runtime->submission_id_floor = submission.submission_id;
    } else {
        SparkStatus clean_st = resd_deactivate_locked(runtime, route);
        if (clean_st)
            status = clean_st;
    }
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}

static SparkStatus resd_process_tok_cont(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    const SparkModelResidentIpcContinueToken *tokens = 0;
    uint32_t expanded_bytes = 0u, lane = 0u, token_count = 0u;
    SparkStatus status = SparkModelResidentIpcTokenContinuationTokens(
        message, message_bytes, &tokens, &token_count);
    if (!status && token_count > runtime->runtime_limits.max_active_sequence_count)
        status = SPARK_STATUS_CAPACITY_EXCEEDED;
    if (status)
        return status;
    pthread_mutex_lock(&runtime->mutex);
    for (lane = 0u; !status && lane < token_count; lane++) {
        uint32_t slot_id = tokens[lane].resident_sequence_slot;
        const SparkModelResidentdSequenceSlot *slot = 0;
        if (slot_id >= runtime->runtime_limits.resident_sequence_capacity) {
            status = SPARK_STATUS_CAPACITY_EXCEEDED;
            break;
        }
        slot = &runtime->sequence_slots[slot_id];
        if (!slot->bound || !SparkModelContinuationLeaseIsActive(&slot->lease)) {
            fprintf(stderr, "model_residentd token continuation refused: slot %u holds no leased lane\n",
                slot_id);
            status = SPARK_STATUS_SCHEMA_ERROR;
            break;
        }
        runtime->continued_lanes[lane] = slot->lane;
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (!status)
        status = SparkModelResidentIpcExpandTokenContinuation(
            message, message_bytes, runtime->continued_lanes,
            runtime->expanded_message, runtime->route_message_capacity, &expanded_bytes);
    if (status)
        return status;
    return resd_process_cont(runtime, runtime->expanded_message, expanded_bytes);
}

static SparkStatus resd_process_spans(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    const SparkModelResidentIpcHeader *header = message;
    uint32_t expanded_bytes = 0u;
    SparkStatus status = SparkModelResidentIpcExpandSpans(
        message, message_bytes, runtime->expanded_message,
        runtime->route_message_capacity, &expanded_bytes);
    if (status)
        return status;
    if (header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS)
        return resd_process_cont(runtime, runtime->expanded_message, expanded_bytes);
    return resd_process_submission(runtime, runtime->expanded_message, expanded_bytes);
}

static uint32_t resd_decision_matches_route(
    const SparkModelResidentdRoute *route, const SparkModelResidentIpcDecision *dec)
{
    if (!route->decision_required || route->state != SPARK_MODEL_RESIDENTD_ROUTE_RESERVED)
        return 0u;
    if (route->submission.control_generation != dec->control_generation ||
        route->submission.transaction_id != dec->transaction_id)
        return 0u;
    return route->submission.dispatch_generation == dec->dispatch_generation ? 1u : 0u;
}

static SparkStatus resd_apply_decision_locked(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    uint32_t slot_index,
    const SparkModelResidentIpcDecision *dec,
    SparkStatus res_status)
{
    if (slot_index == UINT32_MAX)
        return res_status;
    if (route != &runtime->routes[slot_index] || !route->active)
        res_status = SPARK_STATUS_SCHEMA_ERROR; else if (route->state != SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING ||
        route->submission_id != dec->submission_id)
        res_status = SPARK_STATUS_SCHEMA_ERROR;
    if (!res_status) {
        route->prepared_cache = 0u;
        if (dec->decision == SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT) {
            res_status = resd_enqueue_fifo_locked(runtime, route);
            if (!res_status)
                route->state = route->ready_state; else
                resd_fail_route_locked(route, res_status, 0u);
        } else
            res_status = resd_deactivate_locked(runtime, route);
    } else if (route->active && route->state == SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING)
        resd_fail_route_locked(route, res_status, 0u);
    return res_status;
}

static SparkStatus resd_process_decision(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentIpcDecision *decision,
    uint32_t message_bytes)
{
    SparkModelResidentdRoute *route = 0;
    SparkModelResidentIpcDecisionResult result;
    SparkStatus status = SparkModelResidentIpcValidateDecision(decision, message_bytes);
    SparkStatus queue_status = SPARK_STATUS_OK;
    uint32_t slot_index = UINT32_MAX;
    if (status)
        return status;
    pthread_mutex_lock(&runtime->mutex);
    route = resd_find_route(runtime, decision->submission_id);
    if (!route)
        status = SPARK_STATUS_NOT_FOUND; else if (!resd_decision_matches_route(route, decision))
        status = SPARK_STATUS_SCHEMA_ERROR; else {
        slot_index = route->slot_index;
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING;
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (!status) {
        uint32_t resolution = decision->decision == SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT ?
            SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT :
            SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT;
        status = SparkModelServingAdapterResolvePrefetch(
            &runtime->adapter_library.adapter_interface, runtime->adapter_state,
            &route->submission, resolution);
    }
    pthread_mutex_lock(&runtime->mutex);
    status = resd_apply_decision_locked(runtime, route, slot_index, decision, status);
    queue_status = SparkModelResidentIpcInitializeDecisionResult(&result, decision, status);
    if (!queue_status)
        queue_status = resd_queue_raw_locked(runtime, &result, sizeof(result));
    if (!queue_status && slot_index != UINT32_MAX &&
        route->active && route->state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED)
        route->failure_delivered = 1u;
    pthread_mutex_unlock(&runtime->mutex);
    return queue_status;
}

static SparkStatus resd_process_cache_hint(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    const SparkModelResidentIpcCacheHint *hint = message;
    SparkStatus status = SparkModelResidentIpcValidateCacheHint(message, message_bytes);
    if (status)
        return status;
    runtime->cache_hint_count++;
    if (!runtime->adapter_state || !runtime->adapter_library.adapter_interface.cache_hint) {
        runtime->cache_hint_unsupported_count++;
        return SPARK_STATUS_OK;
    }
    status = runtime->adapter_library.adapter_interface.cache_hint(
        runtime->adapter_state, &hint->identity, hint->token_count);
    if (status) {
        runtime->cache_hint_failure_count++;
        if ((runtime->cache_hint_failure_count & (runtime->cache_hint_failure_count - 1u)) == 0u) {
            fprintf(stderr,
                "model_residentd cache_hint status=%s tokens=%u failures=%" PRIu64 "\n",
                SparkStatusToString(status), hint->token_count, runtime->cache_hint_failure_count);
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_process_cache_probe(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    const SparkModelResidentIpcCacheProbe *request =
        message;
    SparkModelResidentIpcCacheProbeReport report;
    SparkModelServingCacheProbe probe = {0};
    SparkStatus probe_status = SPARK_STATUS_UNSUPPORTED;
    SparkStatus status = SparkModelResidentIpcValidateCacheProbe(message, message_bytes);
    if (status)
        return status;
    if (runtime->adapter_state &&
        runtime->adapter_library.adapter_interface.cache_probe)
        probe_status = runtime->adapter_library.adapter_interface.cache_probe(
            runtime->adapter_state, &request->identity, request->token_count, &probe);
    if (probe_status)
        memset(&probe, 0, sizeof(probe));
    status = SparkModelResidentIpcInitializeCacheProbeReport(
        &report, request, probe_status, runtime->rank_plan.rank_index, &probe);
    if (status)
        return status;
    pthread_mutex_lock(&runtime->mutex);
    status = resd_queue_raw_locked(runtime, &report, sizeof(report));
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}

static SparkStatus resd_dispatch_sub_kind(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentIpcHeader *header,
    const void *message,
    uint32_t message_bytes)
{
    SparkStatus status = SparkModelResidentIpcValidateHeader(
        header, message_bytes, header->kind, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
    if (status)
        return status;
    if (header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS)
        return resd_process_tok_cont(runtime, message, message_bytes);
    if (header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS ||
        header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS)
        return resd_process_spans(runtime, message, message_bytes);
    if (header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE)
        return resd_process_cont(runtime, message, message_bytes);
    return resd_process_submission(runtime, message, message_bytes);
}

static SparkStatus resd_dispatch_ctrl_msg(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentIpcHeader *header,
    const void *message,
    uint32_t message_bytes)
{
    if (SparkModelResidentIpcIsSubmissionKind(header->kind))
        return resd_dispatch_sub_kind(runtime, header, message, message_bytes);
    if (header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_DECISION)
        return resd_process_decision(
            runtime, message, message_bytes);
    if (header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REQUEST)
        {
    SparkModelServingAdapterSnapshot snapshot;
    SparkModelResidentIpcStatusReport report;
    SparkStatus snap_status = SPARK_STATUS_UNSUPPORTED;
    SparkStatus status = SparkModelResidentIpcValidateHeader(
        message, message_bytes,
        SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REQUEST, SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES);
    if (status)
        return status;
    memset(&snapshot, 0, sizeof(snapshot));
    if (runtime->adapter_state && runtime->adapter_library.adapter_interface.snapshot)
        snap_status = runtime->adapter_library.adapter_interface.snapshot(
            runtime->adapter_state, &snapshot);
    if (snap_status)
        memset(&snapshot, 0, sizeof(snapshot));
    status = SparkModelResidentIpcInitializeStatusReport(
        &report, message, snap_status,
        runtime->client.generation, runtime->rank_plan.rank_index,
        runtime->rank_plan.stage_index, getpid(), &snapshot);
    if (status)
        return status;
    pthread_mutex_lock(&runtime->mutex);
    status = resd_queue_raw_locked(runtime, &report, sizeof(report));
    pthread_mutex_unlock(&runtime->mutex);
    return status;
        }
    if (header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_HINT)
        return resd_process_cache_hint(runtime, message, message_bytes);
    if (header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE)
        return resd_process_cache_probe(runtime, message, message_bytes);
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus resd_process_message(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    const SparkModelResidentIpcHeader *header = 0;
    SparkStatus status = SPARK_STATUS_OK;
    if (!message || message_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES)
        return SPARK_STATUS_INVALID_ARGUMENT;
    header = message;
    if (header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_HELLO)
        {
    SparkStatus status = SparkModelResidentIpcValidateHeader(
        header, message_bytes, SPARK_MODEL_RESIDENT_IPC_KIND_HELLO,
        SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
    if (status)
        return status;
    status = !cl_->hello_complete ?
        resd_process_hello(runtime, message, message_bytes) : SPARK_STATUS_DUPLICATE;
    if (!status)
        cl_->last_message_id = header->message_id;
    return status;
        }
    if (!cl_->hello_complete ||
        header->message_id <= cl_->last_message_id)
        return SPARK_STATUS_SCHEMA_ERROR;
    status = resd_dispatch_ctrl_msg(runtime, header, message, message_bytes);
    if (!status)
        cl_->last_message_id = header->message_id;
    return status;
}

static SparkStatus resd_read_client_chunk(
    SparkModelResidentdRuntime *runtime, uint32_t *drained, uint32_t *done_out)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    uint32_t requested = cl_->input_capacity - cl_->input_bytes;
    ssize_t bytes_read = 0;
    *done_out = 0u;
    if (*drained != 0u) {
        *done_out = 1u;
        return SPARK_STATUS_OK;
    }
    do {
        bytes_read = read(
            cl_->fd, cl_->input + cl_->input_bytes, requested);
    } while (bytes_read < 0 && errno == EINTR);
    if (!bytes_read) {
        fprintf(stderr, "model_residentd client closed: peer eof fd=%" PRId32 "\n",
            cl_->fd);
        resd_detach_client(runtime);
        *done_out = 1u;
        return SPARK_STATUS_OK;
    }
    if (bytes_read < 0) {
        if (errno != EAGAIN && errno != EWOULDBLOCK)
            return SPARK_STATUS_IO_ERROR;
        *done_out = 1u;
        return SPARK_STATUS_OK;
    }
    SparkModelResidentArmQuickAck(cl_->fd);
    cl_->input_bytes += bytes_read;
    cl_->last_activity_ns = SparkMonotonicNs();
    *drained = bytes_read < requested ? 1u : 0u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_update_input_target(SparkModelResidentdRuntime *runtime)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    const SparkModelResidentIpcHeader *header = 0;
    if (cl_->input_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES) {
        cl_->target_bytes = SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES;
        return SPARK_STATUS_OK;
    }
    header = (const SparkModelResidentIpcHeader *)cl_->input;
    if (header->message_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES ||
        header->message_bytes > cl_->input_capacity)
        return SPARK_STATUS_SCHEMA_ERROR;
    cl_->target_bytes = header->message_bytes;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_consume_client_frame(
    SparkModelResidentdRuntime *runtime, uint32_t *sub_out, uint32_t * detached_out)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    const SparkModelResidentIpcHeader *header =
        (const SparkModelResidentIpcHeader *)cl_->input;
    uint32_t message_bytes = cl_->target_bytes;
    uint64_t generation = cl_->generation;
    SparkStatus status = resd_process_message(runtime, cl_->input, message_bytes);
    *detached_out = 0u;
    if (!status && SparkModelResidentIpcIsSubmissionKind(header->kind))
        *sub_out = 1u;
    if (cl_->fd < 0 || cl_->generation != generation) {
        *detached_out = 1u;
        return status;
    }
    cl_->input_bytes -= message_bytes;
    if (cl_->input_bytes) {
        memmove(cl_->input,
            cl_->input + message_bytes, cl_->input_bytes);
    }
    cl_->target_bytes = SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES;
    return status;
}

static SparkStatus resd_read_client(
    SparkModelResidentdRuntime *runtime, uint32_t *submission_processed_out)
{
    uint32_t drained = 0u;
    if (!submission_processed_out)
        return SPARK_STATUS_INVALID_ARGUMENT;
    *submission_processed_out = 0u;
    while (runtime->client.fd >= 0) {
        uint32_t done = 0u;
        SparkStatus status = resd_update_input_target(runtime);
        if (status)
            return status;
        if (runtime->client.input_bytes < runtime->client.target_bytes) {
            status = resd_read_client_chunk(runtime, &drained, &done);
            if (status || done)
                return status;
            continue;
        }
        status = resd_consume_client_frame(runtime, submission_processed_out, &done);
        if (done || status)
            return status;
    }
    return SPARK_STATUS_OK;
}

static void resd_frame_sent(SparkModelResidentdRuntime *runtime)
{
    const uint64_t now_ns = SparkMonotonicNs();
    if (runtime->frame_completed_ns && now_ns >= runtime->frame_completed_ns)
        runtime->frame_ns[3] += now_ns - runtime->frame_completed_ns;
    runtime->frame_completed_ns = 0u;
    runtime->frame_flush_ns = now_ns;
    if (++runtime->frame_count < 128u)
        return;
    fprintf(stderr,
        "RESIDENTD-FRAMES rank=%u frames=%u idle_after_completion_ms=%.3f "
        "to_adapter_ms=%.3f adapter_ms=%.3f to_sent_ms=%.3f\n",
        runtime->rank_plan.rank_index, runtime->frame_count,
        (double)runtime->frame_ns[0] / runtime->frame_count / 1e6,
        (double)runtime->frame_ns[1] / runtime->frame_count / 1e6,
        (double)runtime->frame_ns[2] / runtime->frame_count / 1e6,
        (double)runtime->frame_ns[3] / runtime->frame_count / 1e6);
    memset(runtime->frame_ns, 0, sizeof(runtime->frame_ns));
    runtime->frame_count = 0u;
}

static SparkStatus resd_send_one_output(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdOutput *output, uint32_t *partial_out)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    ssize_t written = 0;
    *partial_out = 0u;
    do {
        written = SparkIoSend(
            cl_->fd, output->message + output->sent_bytes,
            output->message_bytes - output->sent_bytes);
    } while (written < 0 && errno == EINTR);
    if (written <= 0) {
        if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            *partial_out = 1u;
            return SPARK_STATUS_OK;
        }
        return SPARK_STATUS_IO_ERROR;
    }
    output->sent_bytes += written;
    if (output->sent_bytes != output->message_bytes) {
        *partial_out = 1u;
        return SPARK_STATUS_OK;
    }
    if (((const SparkModelResidentIpcHeader *)output->message)->kind ==
        SPARK_MODEL_RESIDENT_IPC_KIND_COMPLETION)
        resd_frame_sent(runtime);
    cl_->output_head =
        (cl_->output_head + 1u) % cl_->output_capacity;
    cl_->output_count--;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_write_client(SparkModelResidentdRuntime *runtime)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    uint32_t close_client = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    while (cl_->fd >= 0 && cl_->output_count) {
        uint32_t partial = 0u;
        SparkModelResidentdOutput *output = &cl_->output[cl_->output_head];
        status = resd_send_one_output(runtime, output, &partial);
        if (status || partial)
            break;
    }
    if (!status && cl_->close_after_output &&
        !cl_->output_count)
        close_client = 1u;
    pthread_mutex_unlock(&runtime->mutex);
    if (status)
        return status;
    if (close_client)
        resd_close_client(runtime);
    return SPARK_STATUS_OK;
}

