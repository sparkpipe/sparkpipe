#pragma once

#include <inttypes.h>
#include "model_residentd_io.h"

static uint32_t resd_transport_matches(
    const SparkHiddenTransportCompletion *completion, const SparkHiddenTransportPacket *packet)
{
    uint64_t transfer_bytes;
    if (!completion || !packet)
        return 0u;
    transfer_bytes = packet->active_sequence_count *
        (packet->bytes_per_sequence + packet->sideband_bytes_per_sequence);
    if (completion->sequence_id != packet->sequence_id ||
        completion->token_index != packet->token_index)
        return 0u;
    if (completion->active_sequence_count != packet->active_sequence_count ||
        completion->transfer_bytes != transfer_bytes)
        return 0u;
    return 1u;
}

static SparkStatus resd_finish_expired_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = resd_queue_deadline_comp(runtime, route);
    if (status == SPARK_STATUS_CAPACITY_EXCEEDED)
        return SPARK_STATUS_OK;
    if (!status) {
        if (route->deadline_wait_state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT)
            status = resd_complete_slots_locked(runtime, route); else
            status = resd_release_slots_locked(runtime, route);
    }
    if (!status &&
        (route->deadline_completion_queued ||
            resd_client_disconnected(runtime, route)))
        status = resd_deactivate_locked(runtime, route);
    return status;
}

static SparkStatus resd_finish_route(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t wake = 0u;
    pthread_mutex_lock(&runtime->mutex);
    if (!route->active || route->state != SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION)
        status = SPARK_STATUS_OK; else if (route->prepared_cache || route->committed_fifo_queued) {
        SparkStatus fail_st = route->completion.status != SPARK_STATUS_OK ?
            (SparkStatus)route->completion.status : SPARK_STATUS_IO_ERROR;
        resd_fail_route_locked(route, fail_st, route->deadline_completion_queued);
        wake = 1u;
    } else if (route->deadline_expired)
        status = resd_finish_expired_locked(runtime, route); else if (resd_client_disconnected(runtime, route)) {
        status = resd_complete_slots_locked(runtime, route);
        if (!status)
            status = resd_deactivate_locked(runtime, route);
    } else if (!route->result_queued)
        status = SPARK_STATUS_INTERNAL_ERROR; else {
        status = resd_queue_comp_locked(runtime, route);
        if (status == SPARK_STATUS_CAPACITY_EXCEEDED)
            status = SPARK_STATUS_OK;
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (wake)
        resd_wake(runtime);
    return status;
}

static SparkStatus resd_match_trans_route(
    SparkModelResidentdRuntime *runtime,
    const SparkHiddenTransportCompletion *completion,
    uint32_t input,
    uint32_t state,
    SparkModelResidentdRoute **matched_out)
{
    SparkModelResidentdRoute *matched = 0;
    for (uint32_t index = 0u; index < runtime->route_capacity; index++) {
        SparkModelResidentdRoute *route = &runtime->routes[index];
        const SparkHiddenTransportPacket *pkt =
            input ? &route->input_packet : &route->output_packet;
        if (!route->active || route->state != state ||
            !resd_transport_matches(completion, pkt))
            continue;
        if (matched)
            return SPARK_STATUS_DUPLICATE;
        matched = route;
    }
    if (!matched)
        return SPARK_STATUS_NOT_FOUND;
    *matched_out = matched;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_apply_trans_comp(
    SparkModelResidentdRuntime *runtime,
    const SparkHiddenTransportCompletion *completion,
    uint32_t input)
{
    SparkModelResidentdRoute *matched = 0;
    uint32_t state = input ?
        SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT : SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT;
    SparkStatus status = resd_match_trans_route(runtime, completion, input, state, &matched);
    if (status)
        return status;
    if (!matched->transport_cancelled && !matched->deadline_expired) {
        SparkStatus dl_status = resd_expire_transport(runtime, matched, state);
        if (dl_status && dl_status != SPARK_STATUS_CAPACITY_EXCEEDED)
            return dl_status;
    }
    if (matched->transport_cancelled || matched->deadline_expired) {
        if (state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT) {
            resd_fail_route_locked(
                matched, SPARK_STATUS_IO_ERROR, matched->deadline_completion_queued);
        } else
            matched->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
        return SPARK_STATUS_OK;
    }
    if (completion->status)
        return completion->status;
    matched->state = input ?
        SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER : SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_progress_transport(
    SparkModelResidentdRuntime *runtime, SparkHiddenTransportSession *session, uint32_t input)
{
    if (!session)
        return SPARK_STATUS_OK;
    for (uint32_t step = 0u; step < runtime->route_capacity; step++) {
        SparkHiddenTransportCompletion completion = {0};
        SparkStatus status = SparkHiddenTransportPoll(session, &completion);
        if (status || completion.status == SPARK_STATUS_BUSY)
            return status;
        pthread_mutex_lock(&runtime->mutex);
        status = resd_apply_trans_comp(runtime, &completion, input);
        pthread_mutex_unlock(&runtime->mutex);
        if (status)
            return status;
    }
    return SPARK_STATUS_OK;
}

static uint32_t resd_valid_post_submit_state(uint32_t state)
{
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT)
        return 1u;
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED)
        return 1u;
    return 0u;
}

static SparkStatus resd_finish_adap_submit(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, SparkStatus sub_status)
{
    SparkStatus result = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    uint32_t state = route->state;
    if (sub_status == SPARK_STATUS_BUSY && state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER) {
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER;
        route->adapter_submit_time_ns = 0u;
        result = SPARK_STATUS_BUSY;
    } else if (sub_status == SPARK_STATUS_BUSY)
        result = SPARK_STATUS_SCHEMA_ERROR; else if (sub_status)
        result = sub_status; else {
        result = resd_remove_fifo_locked(runtime, route);
        if (!result && !resd_valid_post_submit_state(state))
            result = SPARK_STATUS_SCHEMA_ERROR;
    }
    pthread_mutex_unlock(&runtime->mutex);
    return result;
}

static SparkStatus resd_submit_adapter(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t *submitted)
{
    const SparkModelServingSubmission *sb_ = &route->submission;
    SparkStatus status = SPARK_STATUS_OK;
    *submitted = 0u;
    pthread_mutex_lock(&runtime->mutex);
    if (!route->active || route->state != SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_OK;
    }
    if ((runtime->committed_fifo_head &&
            runtime->committed_fifo_head != route->slot_index + 1u) ||
        resd_earlier_uncommitted(runtime, route)) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_OK;
    }
    if (!runtime->committed_fifo_head && route->committed_fifo_queued) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_INTERNAL_ERROR;
    }
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER;
    route->adapter_submit_time_ns = SparkMonotonicNs();
    runtime->frame_ns[1] += route->adapter_submit_time_ns - route->active_since_ns;
    pthread_mutex_unlock(&runtime->mutex);
    *submitted = 1u;
    status = runtime->adapter_library.adapter_interface.submit(
        runtime->adapter_state, &route->submission);
    if (status && status != SPARK_STATUS_BUSY) {
        fprintf(stderr,
            "model_residentd adapter_submit status=%s rank=%u stage=%u submission=%" PRIu64 " "
            "kind=%u rows=%u lanes=%u\n",
            SparkStatusToString(status), runtime->rank_plan.rank_index,
            runtime->rank_plan.stage_index, sb_->submission_id,
            sb_->work_kind, sb_->row_count,
            sb_->active_sequence_count);
    }
    return resd_finish_adap_submit(runtime, route, status);
}

static SparkStatus resd_prepare_cont(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    if (!route->active ||
        route->state != SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING ||
        route->client_generation != runtime->client.generation) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    pthread_mutex_unlock(&runtime->mutex);
    status = SparkModelServingAdapterPrepareSubmission(
        &runtime->adapter_library.adapter_interface, runtime->adapter_state, &route->submission);
    if (status == SPARK_STATUS_BUSY)
        return status;
    if (status) {
        resd_log_submission("CONTINUATION-REJECTED", &route->submission, status);
        pthread_mutex_lock(&runtime->mutex);
        status = resd_fail_route_locked(route, status, 0u);
        pthread_mutex_unlock(&runtime->mutex);
        return status;
    }
    route->prepared_cache = 1u;
    {
    SparkStatus status = SparkModelServingAdapterResolvePrefetch(
        &runtime->adapter_library.adapter_interface, runtime->adapter_state,
        &route->submission, SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT);
    pthread_mutex_lock(&runtime->mutex);
    if (!route->active ||
        route->state != SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING ||
        route->client_generation != runtime->client.generation)
        status = SPARK_STATUS_SCHEMA_ERROR;
    if (!status) {
        route->prepared_cache = 0u;
        status = resd_enqueue_fifo_locked(runtime, route);
    }
    if (!status)
        status = resd_queue_submit_res(
            runtime, route->message_id, route->submission_id, SPARK_STATUS_OK, route);
    if (!status)
        route->state = route->ready_state; else
        status = resd_fail_route_locked(route, status, 0u);
    pthread_mutex_unlock(&runtime->mutex);
    return status;
    }
}

static SparkStatus resd_post_transport(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t input)
{
    uint32_t ready_state = input ?
        SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT : SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT;
    uint32_t wait_state = input ?
        SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT : SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT;
    SparkHiddenTransportSession *session =
        input ? runtime->input_transport : runtime->output_transport;
    SparkHiddenTransportPacket *packet =
        input ? &route->input_packet : &route->output_packet;
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    if (!route->active || route->state != ready_state) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_OK;
    }
    route->state = wait_state;
    pthread_mutex_unlock(&runtime->mutex);
    status = input ?
        SparkHiddenTransportPostReceive(session, packet) :
        SparkHiddenTransportSend(session, packet);
    if (status == SPARK_STATUS_BUSY) {
        pthread_mutex_lock(&runtime->mutex);
        if (route->active && route->state == wait_state)
            route->state = ready_state;
        pthread_mutex_unlock(&runtime->mutex);
    }
    return status;
}

static SparkStatus resd_queue_fail_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SPARK_STATUS_OK;
    if (route->failure_delivered || route->deadline_completion_queued ||
        resd_client_disconnected(runtime, route))
        return SPARK_STATUS_OK;
    if (!route->result_queued) {
        status = resd_queue_submit_res(
            runtime, route->message_id, route->submission_id,
            (SparkStatus)route->failure_status, 0);
    } else
        status = resd_queue_status_comp(runtime, route, (SparkStatus)route->failure_status);
    if (!status)
        route->failure_delivered = 1u;
    return status;
}

static SparkStatus resd_close_failed_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, SparkStatus abort_status)
{
    SparkStatus status;
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
    if (abort_status)
        resd_req_session_reset(runtime, route->submission_id, abort_status);
    route->prepared_cache = 0u;
    status = resd_remove_fifo_locked(runtime, route);
    if (!status)
        status = resd_queue_fail_locked(runtime, route);
    if (status == SPARK_STATUS_CAPACITY_EXCEEDED)
        return SPARK_STATUS_OK;
    if (status)
        atomic_store(&runtime->failed_status, status);
    if (route->driver_completed)
        resd_settle_ran_slots(runtime, route);
    resd_drop_claims_locked(runtime, route);
    fprintf(stderr,
        "ROUTE-FAILED id=%" PRIu64 " kind=%u status=%s abort=%s delivered=%u abandoned=%u — route released\n",
        route->submission_id, route->submission.work_kind,
        SparkStatusToString((SparkStatus)route->failure_status),
        SparkStatusToString(abort_status), route->failure_delivered, route->abandoned);
    route->active = 0u;
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_check_lane_fatal(SparkModelResidentdRuntime *runtime)
{
    SparkModelServingAdapterSnapshot snapshot = {0};
    if (!runtime->adapter_state || !runtime->adapter_library.adapter_interface.snapshot)
        return SPARK_STATUS_OK;
    if (runtime->adapter_library.adapter_interface.snapshot(
            runtime->adapter_state, &snapshot) != SPARK_STATUS_OK ||
        (snapshot.degraded_flags & SPARK_MODEL_DRIVER_DEGRADED_LANE_FATAL) == 0u)
        return SPARK_STATUS_OK;
    fprintf(stderr,
        "model_residentd lane_fatal rank=%u stage=%u: the adapter reports that this lane "
        "cannot serve again, so the rank exits for a restart instead of refusing every request\n",
        runtime->rank_plan.rank_index, runtime->rank_plan.stage_index);
    atomic_store(&runtime->failed_status, SPARK_STATUS_INTERNAL_ERROR);
    return SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus resd_finalize_failed(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t abort_cache = 0u;
    pthread_mutex_lock(&runtime->mutex);
    if (!route->active || route->state != SPARK_MODEL_RESIDENTD_ROUTE_FAILED) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_OK;
    }
    abort_cache = (route->prepared_cache || route->committed_fifo_queued);
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING;
    pthread_mutex_unlock(&runtime->mutex);
    if (abort_cache)
        status = SparkModelServingAdapterResolvePrefetch(
            &runtime->adapter_library.adapter_interface, runtime->adapter_state,
            &route->submission, SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
    pthread_mutex_lock(&runtime->mutex);
    if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) {
        uint64_t now_ns = SparkMonotonicNs();
        if (!route->abort_retry_since_ns)
            route->abort_retry_since_ns = now_ns;
        if (now_ns - route->abort_retry_since_ns < SPARK_MODEL_RESIDENTD_ABORT_RETRY_NS) {
            route->state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
            pthread_mutex_unlock(&runtime->mutex);
            return SPARK_STATUS_OK;
        }
    }
    status = resd_close_failed_locked(runtime, route, status);
    pthread_mutex_unlock(&runtime->mutex);
    if (!status)
        status = resd_check_lane_fatal(runtime);
    return status;
}

static SparkStatus resd_cancel_ready_route(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    uint32_t expected_state,
    uint32_t *cancelled)
{
    SparkStatus status = SPARK_STATUS_OK;
    *cancelled = 0u;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active && route->state == expected_state) {
        status = resd_expire_transport(runtime, route, SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT);
        if (route->deadline_expired || resd_client_disconnected(runtime, route)) {
            resd_fail_route_locked(
                route, SPARK_STATUS_IO_ERROR, route->deadline_completion_queued);
            *cancelled = 1u;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    return status == SPARK_STATUS_CAPACITY_EXCEEDED ? SPARK_STATUS_OK : status;
}

static uint32_t resd_budget_ready(const SparkModelResidentdAdapterBudget *budget)
{
    if (!budget || !budget->allowed || budget->refused)
        return 0u;
    if (budget->serial && budget->ops)
        return 0u;
    return 1u;
}

static uint32_t resd_needs_wait_cancel(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route)
{
    if (route->transport_cancelled)
        return 0u;
    if (route->deadline_expired || route->abandoned)
        return 1u;
    if (runtime->client.fd < 0 || route->client_generation != runtime->client.generation)
        return 1u;
    return 0u;
}

static SparkStatus resd_cancel_wait(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t state)
{
    uint32_t is_input = state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT ? 1u : 0u;
    const char *wait_name = is_input ? "input" : "output";
    SparkStatus cancel_status = SPARK_STATUS_OK;
    if (is_input)
        cancel_status = SparkHiddenTransportCancel(runtime->input_transport, &route->input_packet); else
        cancel_status = SparkHiddenTransportCancel(runtime->output_transport, &route->output_packet);
    fprintf(stderr,
        "ROUTE-TRANSPORT-CANCEL id=%" PRIu64 " wait=%s abandoned=%u deadline=%u status=%s\n",
        route->submission_id, wait_name,
        route->abandoned, route->deadline_expired, SparkStatusToString(cancel_status));
    if (cancel_status == SPARK_STATUS_BUSY) {
        pthread_mutex_lock(&runtime->mutex);
        route->transport_cancelled = 0u;
        pthread_mutex_unlock(&runtime->mutex);
    }
    return cancel_status;
}

static SparkStatus resd_handle_wait(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t state)
{
    uint32_t cancel = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active && route->state == state) {
        status = resd_expire_transport(runtime, route, state);
        if (resd_needs_wait_cancel(runtime, route)) {
            route->transport_cancelled = 1u;
            route->deadline_wait_state = state;
            cancel = 1u;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (cancel) {
        SparkStatus cancel_status = resd_cancel_wait(runtime, route, state);
        if (cancel_status == SPARK_STATUS_BUSY)
            return SPARK_STATUS_OK;
        if (cancel_status)
            return cancel_status;
    }
    if (status != SPARK_STATUS_CAPACITY_EXCEEDED)
        return status;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_handle_prep(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget,
    uint32_t *again)
{
    SparkStatus status;
    if (!resd_budget_ready(budget))
        return SPARK_STATUS_OK;
    status = resd_prepare_cont(runtime, route);
    if (status == SPARK_STATUS_BUSY) {
        budget->refused = 1u;
        return SPARK_STATUS_OK;
    }
    if (status)
        return status;
    budget->ops++;
    runtime->adapter_op_count++;
    resd_wake(runtime);
    *again = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_handle_ready_in(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    uint32_t state,
    uint32_t *again)
{
    uint32_t cancelled = 0u;
    SparkStatus status = resd_cancel_ready_route(runtime, route, state, &cancelled);
    if (cancelled) {
        *again = 1u;
        return SPARK_STATUS_OK;
    }
    if (status)
        return status;
    status = resd_post_transport(runtime, route, 1u);
    if (status && status != SPARK_STATUS_BUSY)
        return status;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_handle_ready_adap(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget,
    uint32_t *again)
{
    uint32_t cancelled = 0u, submitted = 0u;
    SparkStatus status = resd_cancel_ready_route(
        runtime, route, SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER, &cancelled);
    if (cancelled) {
        *again = 1u;
        return SPARK_STATUS_OK;
    }
    if (status)
        return status;
    if (!resd_budget_ready(budget))
        return SPARK_STATUS_OK;
    status = resd_submit_adapter(runtime, route, &submitted);
    if (!status && !submitted)
        return SPARK_STATUS_OK;
    if (status == SPARK_STATUS_BUSY) {
        budget->refused = 1u;
        return SPARK_STATUS_OK;
    }
    if (status) {
        {
    pthread_mutex_lock(&runtime->mutex);
    if (route->active && route->state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER) {
        resd_remove_fifo_locked(runtime, route);
        resd_fill_status_comp(&route->completion, route, status);
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
    }
    pthread_mutex_unlock(&runtime->mutex);
        }
        return SPARK_STATUS_OK;
    }
    budget->ops++;
    runtime->adapter_op_count++;
    resd_wake(runtime);
    *again = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_handle_ready_done(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    uint32_t failed = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active && route->completion.status != SPARK_STATUS_OK)
        failed = 1u;
    pthread_mutex_unlock(&runtime->mutex);
    status = resd_finish_route(runtime, route);
    if (!status && failed)
        status = resd_check_lane_fatal(runtime);
    return status;
}

static SparkStatus resd_dispatch_state(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget,
    uint32_t state,
    uint32_t *again)
{
    if (((state == SPARK_MODEL_RESIDENTD_ROUTE_IDLE ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_RESERVED) || (state == SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER)))
        return SPARK_STATUS_OK;
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED)
        return resd_finalize_failed(runtime, route);
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING)
        return resd_handle_prep(runtime, route, budget, again);
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT)
        return resd_handle_wait(runtime, route, state);
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT)
        return resd_handle_ready_in(runtime, route, state, again);
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER)
        return resd_handle_ready_adap(runtime, route, budget, again);
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT)
        {
    SparkStatus status = resd_post_transport(runtime, route, 0u);
    if (status && status != SPARK_STATUS_BUSY)
        return status;
    return SPARK_STATUS_OK;
        }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION)
        return resd_handle_ready_done(runtime, route);
    return SPARK_STATUS_SCHEMA_ERROR;
}


#define SparkModelResidentdOpenWakePipe resd_open_wake_pipe
#define SparkModelResidentdValidatePersistentSlot resd_validate_persist_slot
#define SparkModelResidentdEnqueueCommittedLocked resd_enqueue_fifo_locked
#define SparkModelResidentdDeactivateRouteLocked resd_deactivate_locked
#define SparkModelResidentdExpireTransportRouteLocked resd_expire_transport
#define SparkModelResidentdCompletion resd_on_completion
#define SparkModelResidentdReserveRoute resd_reserve_route
#define SparkModelResidentdProcessTokenContinuation resd_process_tok_cont
#define SparkModelResidentdProcessSpans resd_process_spans
#define SparkModelResidentdFinishRoute resd_finish_route
#define SparkModelResidentdApplyTransportCompletionLocked resd_apply_trans_comp
#define SparkModelResidentdFinalizeFailedRoute resd_finalize_failed
#define SparkModelResidentdProgressRoute resd_progress_route
#define SparkModelResidentdProgressRoutes resd_progress_routes
#define SparkModelResidentdReportStuckRoutesAt resd_report_stuck_at
#define SparkModelResidentdBindRoute(rt, r, m, mb, sub, dec) \
    resd_bind_route((rt), (r), &(ResdRouteMsg){(m), (mb), (dec)}, (sub))

