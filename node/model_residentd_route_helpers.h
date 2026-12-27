#ifndef SPARKPIPE_MODEL_RESIDENTD_ROUTE_HELPERS_H
#define SPARKPIPE_MODEL_RESIDENTD_ROUTE_HELPERS_H

#include <inttypes.h>
#include "model_residentd_io.h"

static uint32_t resd_transport_matches(
    const SparkHiddenTransportCompletion *completion, const SparkHiddenTransportPacket *packet)
{
    uint64_t transfer_bytes = 0u;
    if (completion == 0 || packet == 0) {
        return 0u;
    }
    transfer_bytes = (uint64_t)packet->active_sequence_count *
        ((uint64_t)packet->bytes_per_sequence + packet->sideband_bytes_per_sequence);
    if (completion->sequence_id != packet->sequence_id ||
        completion->token_index != packet->token_index) {
        return 0u;
    }
    if (completion->active_sequence_count != packet->active_sequence_count ||
        completion->transfer_bytes != transfer_bytes) {
        return 0u;
    }
    return 1u;
}

static SparkStatus resd_finish_expired_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = resd_queue_deadline_comp(runtime, route);
    if (status == SPARK_STATUS_CAPACITY_EXCEEDED) {
        return SPARK_STATUS_OK;
    }
    if (status == SPARK_STATUS_OK) {
        if (route->deadline_wait_state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT) {
            status = resd_complete_slots_locked(runtime, route);
        } else {
            status = resd_release_slots_locked(runtime, route);
        }
    }
    if (status == SPARK_STATUS_OK &&
        (route->deadline_completion_queued != 0u ||
            resd_client_disconnected(runtime, route) != 0u)) {
        status = resd_deactivate_locked(runtime, route);
    }
    return status;
}

static SparkStatus resd_finish_route(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t wake = 0u;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active == 0u || route->state != SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION) {
        status = SPARK_STATUS_OK;
    } else if (route->prepared_cache != 0u || route->committed_fifo_queued != 0u) {
        SparkStatus fail_st = route->completion.status != (uint32_t)SPARK_STATUS_OK ?
            (SparkStatus)route->completion.status : SPARK_STATUS_IO_ERROR;
        (void)resd_fail_route_locked(route, fail_st, route->deadline_completion_queued);
        wake = 1u;
    } else if (route->deadline_expired != 0u) {
        status = resd_finish_expired_locked(runtime, route);
    } else if (resd_client_disconnected(runtime, route) != 0u) {
        status = resd_complete_slots_locked(runtime, route);
        if (status == SPARK_STATUS_OK) {
            status = resd_deactivate_locked(runtime, route);
        }
    } else if (route->result_queued == 0u) {
        status = SPARK_STATUS_INTERNAL_ERROR;
    } else {
        status = resd_queue_comp_locked(runtime, route);
        if (status == SPARK_STATUS_CAPACITY_EXCEEDED) {
            status = SPARK_STATUS_OK;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (wake != 0u) {
        resd_wake(runtime);
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_match_trans_route(
    SparkModelResidentdRuntime *runtime,
    const SparkHiddenTransportCompletion *completion,
    uint32_t input,
    uint32_t state,
    SparkModelResidentdRoute **matched_out)
{
    SparkModelResidentdRoute *matched = 0;
    uint32_t index = 0u;
    for (index = 0u; index < runtime->route_capacity; index++) {
        SparkModelResidentdRoute *route = &runtime->routes[index];
        const SparkHiddenTransportPacket *pkt =
            input != 0u ? &route->input_packet : &route->output_packet;
        if (route->active == 0u || route->state != state ||
            resd_transport_matches(completion, pkt) == 0u) {
            continue;
        }
        if (matched != 0) {
            SPARK_FAIL(SPARK_STATUS_DUPLICATE);
        }
        matched = route;
    }
    if (matched == 0) {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    *matched_out = matched;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_apply_trans_comp(
    SparkModelResidentdRuntime *runtime,
    const SparkHiddenTransportCompletion *completion,
    uint32_t input)
{
    SparkModelResidentdRoute *matched = 0;
    uint32_t state = input != 0u ?
        SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT : SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT;
    SparkStatus status = resd_match_trans_route(runtime, completion, input, state, &matched);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    if (matched->transport_cancelled == 0u && matched->deadline_expired == 0u) {
        SparkStatus dl_status = resd_expire_transport(runtime, matched, state);
        if (dl_status != SPARK_STATUS_OK && dl_status != SPARK_STATUS_CAPACITY_EXCEEDED) {
            SPARK_RETURN(dl_status);
        }
    }
    if (matched->transport_cancelled != 0u || matched->deadline_expired != 0u) {
        if (state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT) {
            (void)resd_fail_route_locked(
                matched, SPARK_STATUS_IO_ERROR, matched->deadline_completion_queued);
        } else {
            matched->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
        }
        return SPARK_STATUS_OK;
    }
    if (completion->status != SPARK_STATUS_OK) {
        return completion->status;
    }
    matched->state = input != 0u ?
        SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER : SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_progress_transport(
    SparkModelResidentdRuntime *runtime, SparkHiddenTransportSession *session, uint32_t input)
{
    uint32_t step = 0u;
    if (session == 0) {
        return SPARK_STATUS_OK;
    }
    for (step = 0u; step < runtime->route_capacity; step++) {
        SparkHiddenTransportCompletion completion;
        SparkStatus status = SPARK_STATUS_OK;
        memset(&completion, 0, sizeof(completion));
        status = SparkHiddenTransportPoll(session, &completion);
        if (status != SPARK_STATUS_OK || completion.status == SPARK_STATUS_BUSY) {
            SPARK_RETURN(status);
        }
        pthread_mutex_lock(&runtime->mutex);
        status = resd_apply_trans_comp(runtime, &completion, input);
        pthread_mutex_unlock(&runtime->mutex);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
    }
    return SPARK_STATUS_OK;
}

static uint32_t resd_valid_post_submit_state(uint32_t state)
{
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT) {
        return 1u;
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED) {
        return 1u;
    }
    return 0u;
}

static SparkStatus resd_finish_adap_submit(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, SparkStatus sub_status)
{
    uint32_t state = 0u;
    SparkStatus result = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    state = route->state;
    if (sub_status == SPARK_STATUS_BUSY && state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER) {
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER;
        route->adapter_submit_time_ns = 0u;
        result = SPARK_STATUS_BUSY;
    } else if (sub_status == SPARK_STATUS_BUSY) {
        result = SPARK_STATUS_SCHEMA_ERROR;
    } else if (sub_status != SPARK_STATUS_OK) {
        result = sub_status;
    } else {
        result = resd_remove_fifo_locked(runtime, route);
        if (result == SPARK_STATUS_OK && resd_valid_post_submit_state(state) == 0u) {
            result = SPARK_STATUS_SCHEMA_ERROR;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    return result;
}

static SparkStatus resd_submit_adapter(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t *submitted)
{
    SparkStatus status = SPARK_STATUS_OK;
    *submitted = 0u;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active == 0u || route->state != SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_OK;
    }
    if ((runtime->committed_fifo_head != 0u &&
            runtime->committed_fifo_head != route->slot_index + 1u) ||
        resd_earlier_uncommitted(runtime, route) != 0u) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_OK;
    }
    if (runtime->committed_fifo_head == 0u && route->committed_fifo_queued != 0u) {
        pthread_mutex_unlock(&runtime->mutex);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER;
    route->adapter_submit_time_ns = SparkMonotonicNs();
    runtime->frame_ns[1] += route->adapter_submit_time_ns - route->active_since_ns;
    pthread_mutex_unlock(&runtime->mutex);
    *submitted = 1u;
    status = runtime->adapter_library.adapter_interface.submit(
        runtime->adapter_state, &route->submission);
    if (status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY) {
        fprintf(stderr,
            "model_residentd adapter_submit status=%s rank=%u stage=%u submission=%" PRIu64 " "
            "kind=%u rows=%u lanes=%u\n",
            SparkStatusToString(status), runtime->rank_plan.rank_index,
            runtime->rank_plan.stage_index, route->submission.submission_id,
            route->submission.work_kind, route->submission.row_count,
            route->submission.active_sequence_count);
    }
    return resd_finish_adap_submit(runtime, route, status);
}

static SparkStatus resd_commit_cont(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SparkModelServingAdapterResolvePrefetch(
        &runtime->adapter_library.adapter_interface, runtime->adapter_state,
        &route->submission, SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT);
    pthread_mutex_lock(&runtime->mutex);
    if (route->active == 0u ||
        route->state != SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING ||
        route->client_generation != runtime->client.generation) {
        status = SPARK_STATUS_SCHEMA_ERROR;
    }
    if (status == SPARK_STATUS_OK) {
        route->prepared_cache = 0u;
        status = resd_enqueue_fifo_locked(runtime, route);
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_queue_submit_res(
            runtime, route->message_id, route->submission_id, SPARK_STATUS_OK, route);
    }
    if (status == SPARK_STATUS_OK) {
        route->state = route->ready_state;
    } else {
        status = resd_fail_route_locked(route, status, 0u);
    }
    pthread_mutex_unlock(&runtime->mutex);
    SPARK_RETURN(status);
}

static SparkStatus resd_prepare_cont(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active == 0u ||
        route->state != SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING ||
        route->client_generation != runtime->client.generation) {
        pthread_mutex_unlock(&runtime->mutex);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    pthread_mutex_unlock(&runtime->mutex);
    status = SparkModelServingAdapterPrepareSubmission(
        &runtime->adapter_library.adapter_interface, runtime->adapter_state, &route->submission);
    if (status == SPARK_STATUS_BUSY) {
        SPARK_RETURN(status);
    }
    if (status != SPARK_STATUS_OK) {
        resd_log_submission("CONTINUATION-REJECTED", &route->submission, status);
        pthread_mutex_lock(&runtime->mutex);
        status = resd_fail_route_locked(route, status, 0u);
        pthread_mutex_unlock(&runtime->mutex);
        SPARK_RETURN(status);
    }
    route->prepared_cache = 1u;
    return resd_commit_cont(runtime, route);
}

static SparkStatus resd_post_transport(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t input)
{
    uint32_t ready_state = input != 0u ?
        SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT : SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT;
    uint32_t wait_state = input != 0u ?
        SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT : SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT;
    SparkHiddenTransportSession *session =
        input != 0u ? runtime->input_transport : runtime->output_transport;
    SparkHiddenTransportPacket *packet =
        input != 0u ? &route->input_packet : &route->output_packet;
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active == 0u || route->state != ready_state) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_OK;
    }
    route->state = wait_state;
    pthread_mutex_unlock(&runtime->mutex);
    status = input != 0u ?
        SparkHiddenTransportPostReceive(session, packet) :
        SparkHiddenTransportSend(session, packet);
    if (status == SPARK_STATUS_BUSY) {
        pthread_mutex_lock(&runtime->mutex);
        if (route->active != 0u && route->state == wait_state) {
            route->state = ready_state;
        }
        pthread_mutex_unlock(&runtime->mutex);
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_queue_fail_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SPARK_STATUS_OK;
    if (route->failure_delivered != 0u || route->deadline_completion_queued != 0u ||
        resd_client_disconnected(runtime, route) != 0u) {
        return SPARK_STATUS_OK;
    }
    if (route->result_queued == 0u) {
        status = resd_queue_submit_res(
            runtime, route->message_id, route->submission_id,
            (SparkStatus)route->failure_status, 0);
    } else {
        status = resd_queue_status_comp(runtime, route, (SparkStatus)route->failure_status);
    }
    if (status == SPARK_STATUS_OK) {
        route->failure_delivered = 1u;
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_close_failed_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, SparkStatus abort_status)
{
    SparkStatus status = SPARK_STATUS_OK;
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
    if (abort_status != SPARK_STATUS_OK) {
        resd_req_session_reset(runtime, route->submission_id, abort_status);
    }
    route->prepared_cache = 0u;
    status = resd_remove_fifo_locked(runtime, route);
    if (status == SPARK_STATUS_OK) {
        status = resd_queue_fail_locked(runtime, route);
    }
    if (status == SPARK_STATUS_CAPACITY_EXCEEDED) {
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        atomic_store(&runtime->failed_status, status);
    }
    if (route->driver_completed != 0u) {
        resd_settle_ran_slots(runtime, route);
    }
    resd_drop_claims_locked(runtime, route);
    fprintf(stderr,
        "ROUTE-FAILED id=%" PRIu64 " kind=%u status=%s abort=%s delivered=%u "
        "abandoned=%u — route released\n",
        route->submission_id, route->submission.work_kind,
        SparkStatusToString((SparkStatus)route->failure_status),
        SparkStatusToString(abort_status), route->failure_delivered, route->abandoned);
    route->active = 0u;
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_check_lane_fatal(SparkModelResidentdRuntime *runtime)
{
    SparkModelServingAdapterSnapshot snapshot;
    memset(&snapshot, 0, sizeof(snapshot));
    if (runtime->adapter_state == 0 || runtime->adapter_library.adapter_interface.snapshot == 0) {
        return SPARK_STATUS_OK;
    }
    if (runtime->adapter_library.adapter_interface.snapshot(
            runtime->adapter_state, &snapshot) != SPARK_STATUS_OK ||
        (snapshot.degraded_flags & SPARK_MODEL_DRIVER_DEGRADED_LANE_FATAL) == 0u) {
        return SPARK_STATUS_OK;
    }
    fprintf(stderr,
        "model_residentd lane_fatal rank=%u stage=%u: the adapter reports that this lane "
        "cannot serve again, so the rank exits for a restart instead of refusing every request\n",
        runtime->rank_plan.rank_index, runtime->rank_plan.stage_index);
    atomic_store(&runtime->failed_status, SPARK_STATUS_INTERNAL_ERROR);
    SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus resd_finalize_failed(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t abort_cache = 0u;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active == 0u || route->state != SPARK_MODEL_RESIDENTD_ROUTE_FAILED) {
        pthread_mutex_unlock(&runtime->mutex);
        return SPARK_STATUS_OK;
    }
    abort_cache = (route->prepared_cache != 0u || route->committed_fifo_queued != 0u) ? 1u : 0u;
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING;
    pthread_mutex_unlock(&runtime->mutex);
    if (abort_cache != 0u) {
        status = SparkModelServingAdapterResolvePrefetch(
            &runtime->adapter_library.adapter_interface, runtime->adapter_state,
            &route->submission, SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
    }
    pthread_mutex_lock(&runtime->mutex);
    if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) {
        uint64_t now_ns = SparkMonotonicNs();
        if (route->abort_retry_since_ns == 0u) {
            route->abort_retry_since_ns = now_ns;
        }
        if (now_ns - route->abort_retry_since_ns < SPARK_MODEL_RESIDENTD_ABORT_RETRY_NS) {
            route->state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
            pthread_mutex_unlock(&runtime->mutex);
            return SPARK_STATUS_OK;
        }
    }
    status = resd_close_failed_locked(runtime, route, status);
    pthread_mutex_unlock(&runtime->mutex);
    if (status == SPARK_STATUS_OK) {
        status = resd_check_lane_fatal(runtime);
    }
    SPARK_RETURN(status);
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
    if (route->active != 0u && route->state == expected_state) {
        status = resd_expire_transport(runtime, route, SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT);
        if (route->deadline_expired != 0u || resd_client_disconnected(runtime, route) != 0u) {
            (void)resd_fail_route_locked(
                route, SPARK_STATUS_IO_ERROR, route->deadline_completion_queued);
            *cancelled = 1u;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    return status == SPARK_STATUS_CAPACITY_EXCEEDED ? SPARK_STATUS_OK : status;
}

static uint32_t resd_route_is_idle(uint32_t state)
{
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_IDLE ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_RESERVED) {
        return 1u;
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER) {
        return 1u;
    }
    return 0u;
}

static uint32_t resd_budget_ready(const SparkModelResidentdAdapterBudget *budget)
{
    if (budget == 0 || budget->allowed == 0u || budget->refused != 0u) {
        return 0u;
    }
    if (budget->serial != 0u && budget->ops != 0u) {
        return 0u;
    }
    return 1u;
}

static uint32_t resd_needs_wait_cancel(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route)
{
    if (route->transport_cancelled != 0u) {
        return 0u;
    }
    if (route->deadline_expired != 0u || route->abandoned != 0u) {
        return 1u;
    }
    if (runtime->client.fd < 0 || route->client_generation != runtime->client.generation) {
        return 1u;
    }
    return 0u;
}

static SparkStatus resd_cancel_wait(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t state)
{
    uint32_t is_input = state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT ? 1u : 0u;
    const char *wait_name = is_input != 0u ? "input" : "output";
    SparkStatus cancel_status = SPARK_STATUS_OK;
    if (is_input != 0u) {
        cancel_status = SparkHiddenTransportCancel(runtime->input_transport, &route->input_packet);
    } else {
        cancel_status = SparkHiddenTransportCancel(runtime->output_transport, &route->output_packet);
    }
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
    if (route->active != 0u && route->state == state) {
        status = resd_expire_transport(runtime, route, state);
        if (resd_needs_wait_cancel(runtime, route) != 0u) {
            route->transport_cancelled = 1u;
            route->deadline_wait_state = state;
            cancel = 1u;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (cancel != 0u) {
        SparkStatus cancel_status = resd_cancel_wait(runtime, route, state);
        if (cancel_status == SPARK_STATUS_BUSY) {
            return SPARK_STATUS_OK;
        }
        if (cancel_status != SPARK_STATUS_OK) {
            SPARK_RETURN(cancel_status);
        }
    }
    if (status != SPARK_STATUS_CAPACITY_EXCEEDED) {
        SPARK_RETURN(status);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_handle_prep(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget,
    uint32_t *again)
{
    SparkStatus status = SPARK_STATUS_OK;
    if (resd_budget_ready(budget) == 0u) {
        return SPARK_STATUS_OK;
    }
    status = resd_prepare_cont(runtime, route);
    if (status == SPARK_STATUS_BUSY) {
        budget->refused = 1u;
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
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
    if (cancelled != 0u) {
        *again = 1u;
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    status = resd_post_transport(runtime, route, 1u);
    if (status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY) {
        SPARK_RETURN(status);
    }
    return SPARK_STATUS_OK;
}

static void resd_record_submit_err(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, SparkStatus status)
{
    pthread_mutex_lock(&runtime->mutex);
    if (route->active != 0u && route->state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER) {
        (void)resd_remove_fifo_locked(runtime, route);
        resd_fill_status_comp(&route->completion, route, status);
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
    }
    pthread_mutex_unlock(&runtime->mutex);
}

static SparkStatus resd_handle_ready_adap(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget,
    uint32_t *again)
{
    uint32_t cancelled = 0u;
    uint32_t submitted = 0u;
    SparkStatus status = resd_cancel_ready_route(
        runtime, route, SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER, &cancelled);
    if (cancelled != 0u) {
        *again = 1u;
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    if (resd_budget_ready(budget) == 0u) {
        return SPARK_STATUS_OK;
    }
    status = resd_submit_adapter(runtime, route, &submitted);
    if (status == SPARK_STATUS_OK && submitted == 0u) {
        return SPARK_STATUS_OK;
    }
    if (status == SPARK_STATUS_BUSY) {
        budget->refused = 1u;
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        resd_record_submit_err(runtime, route, status);
        return SPARK_STATUS_OK;
    }
    budget->ops++;
    runtime->adapter_op_count++;
    resd_wake(runtime);
    *again = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_handle_ready_out(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = resd_post_transport(runtime, route, 0u);
    if (status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY) {
        SPARK_RETURN(status);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_handle_ready_done(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    uint32_t failed = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active != 0u && route->completion.status != (uint32_t)SPARK_STATUS_OK) {
        failed = 1u;
    }
    pthread_mutex_unlock(&runtime->mutex);
    status = resd_finish_route(runtime, route);
    if (status == SPARK_STATUS_OK && failed != 0u) {
        status = resd_check_lane_fatal(runtime);
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_dispatch_state(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget,
    uint32_t state,
    uint32_t *again)
{
    if (resd_route_is_idle(state) != 0u) {
        return SPARK_STATUS_OK;
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED) {
        return resd_finalize_failed(runtime, route);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING) {
        return resd_handle_prep(runtime, route, budget, again);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT) {
        return resd_handle_wait(runtime, route, state);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT) {
        return resd_handle_ready_in(runtime, route, state, again);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER) {
        return resd_handle_ready_adap(runtime, route, budget, again);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT) {
        return resd_handle_ready_out(runtime, route);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION) {
        return resd_handle_ready_done(runtime, route);
    }
    SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}


#define SparkModelResidentdStop resd_stop_flag
#define SparkModelResidentdSignal resd_on_signal
#define SparkModelResidentdAlarm resd_on_alarm
#define SparkModelResidentdParseUnsigned resd_parse_u32
#define SparkModelResidentdUsage resd_usage
#define SparkModelResidentdSetText resd_set_text
#define SparkModelResidentdParseLaunch resd_parse_launch
#define SparkModelResidentdBuildConfiguration resd_build_config
#define SparkModelResidentdKvFilesystemRefusal resd_kv_fs_refusal
#define SparkModelResidentdValidateKvPartition resd_validate_kv_part
#define SparkModelResidentdValidateDirectories resd_validate_dirs
#define SparkModelResidentdTransportContract resd_transport_contract
#define SparkModelResidentdSetNonblocking resd_set_nonblocking
#define SparkModelResidentdOpenWakePipe resd_open_wake_pipe
#define SparkModelResidentdOpenUnixListenSocket resd_open_unix_listen
#define SparkModelResidentdOpenTcpListenSocket resd_open_tcp_listen
#define SparkModelResidentdOpenControlListener resd_open_ctrl_listener
#define SparkModelResidentdOpenTransports resd_open_transports
#define SparkModelResidentdAllocateBoundary resd_alloc_boundary
#define SparkModelResidentdFreeBoundary resd_free_boundary
#define SparkModelResidentdAllocateCuda resd_alloc_cuda
#define SparkModelResidentdMaximumU32 resd_max_u32
#define SparkModelResidentdAllocateHostStorage resd_alloc_host_storage
#define SparkModelResidentdWake resd_wake
#define SparkModelResidentdFindRoute resd_find_route
#define SparkModelResidentdSequenceSlotMatches resd_slot_matches
#define SparkModelResidentdValidatePersistentSlot resd_validate_persist_slot
#define SparkModelResidentdReportSlotOwner resd_report_slot_owner
#define SparkModelResidentdClaimResidentSlotsLocked resd_claim_slots_locked
#define SparkModelResidentdReleaseResidentSlotsLocked resd_release_slots_locked
#define SparkModelResidentdSettleRanSlotsLocked resd_settle_ran_slots
#define SparkModelResidentdDropClaimsLocked resd_drop_claims_locked
#define SparkModelResidentdCompleteContinuationLease resd_complete_lease
#define SparkModelResidentdCompleteResidentSlotsLocked resd_complete_slots_locked
#define SparkModelResidentdEnqueueCommittedLocked resd_enqueue_fifo_locked
#define SparkModelResidentdEarlierRouteUncommittedLocked resd_earlier_uncommitted
#define SparkModelResidentdRemoveCommittedLocked resd_remove_fifo_locked
#define SparkModelResidentdDeactivateRouteLocked resd_deactivate_locked
#define SparkModelResidentdFailRouteLocked resd_fail_route_locked
#define SparkModelResidentdQueueRawLocked resd_queue_raw_locked
#define SparkModelResidentdQueueStatusCompletionLocked resd_queue_status_comp
#define SparkModelResidentdQueueDeadlineCompletionLocked resd_queue_deadline_comp
#define SparkModelResidentdExpireTransportRouteLocked resd_expire_transport
#define SparkModelResidentdQueueCompletionLocked resd_queue_comp_locked
#define SparkModelResidentdValidateRouteCompletion resd_validate_route_comp
#define SparkModelResidentdAcceptCompletionLocked resd_accept_comp_locked
#define SparkModelResidentdCompletion resd_on_completion
#define SparkModelResidentdInitializeAdapter resd_init_adapter
#define SparkModelResidentdReadAdapterLimits resd_read_adapter_limits
#define SparkModelResidentdResetRuntime resd_reset_runtime
#define SparkModelResidentdInitializeLimits resd_init_limits
#define SparkModelResidentdBuildRankPlan resd_build_rank_plan
#define SparkModelResidentdInitializePlan resd_init_plan
#define SparkModelResidentdInitializeResources resd_init_resources
#define SparkModelResidentdInitialize resd_init_runtime
#define SparkModelResidentdCloseClientLocked resd_close_client_locked
#define SparkModelResidentdRequestSessionResetLocked resd_req_session_reset
#define SparkModelResidentdAbortPreparedRoutes resd_abort_prepared
#define SparkModelResidentdCloseClient resd_close_client
#define SparkModelResidentdDetachClient resd_detach_client
#define SparkModelResidentdQuiesceAdapter resd_quiesce_adapter
#define SparkModelResidentdDestroy resd_destroy_runtime
#define SparkModelResidentdAcceptClient resd_accept_client
#define SparkModelResidentdReserveRoute resd_reserve_route
#define SparkModelResidentdSidebandAddress resd_sideband_addr
#define SparkModelResidentdRebase resd_rebase_ptr
#define SparkModelResidentdRebaseSubmission resd_rebase_submission
#define SparkModelResidentdFinishHello resd_finish_hello
#define SparkModelResidentdProcessHello resd_process_hello
#define SparkModelResidentdAdoptCandidate resd_adopt_candidate
#define SparkModelResidentdReadCandidate resd_read_candidate
#define SparkModelResidentdQueueSubmitResult resd_queue_submit_res
#define SparkModelResidentdIdentityPresent resd_identity_present
#define SparkModelResidentdLogSubmission resd_log_submission
#define SparkModelResidentdProcessSubmission resd_process_submission
#define SparkModelResidentdValidateContinuationLease resd_validate_cont_lease
#define SparkModelResidentdProcessContinuation resd_process_cont
#define SparkModelResidentdProcessTokenContinuation resd_process_tok_cont
#define SparkModelResidentdProcessSpans resd_process_spans
#define SparkModelResidentdProcessDecision resd_process_decision
#define SparkModelResidentdProcessStatusRequest resd_process_status_req
#define SparkModelResidentdProcessCacheHint resd_process_cache_hint
#define SparkModelResidentdProcessCacheProbe resd_process_cache_probe
#define SparkModelResidentdProcessMessage resd_process_message
#define SparkModelResidentdReadClient resd_read_client
#define SparkModelResidentdFrameSent resd_frame_sent
#define SparkModelResidentdWriteClient resd_write_client
#define SparkModelResidentdTransportCompletionMatches resd_transport_matches
#define SparkModelResidentdFinishRoute resd_finish_route
#define SparkModelResidentdApplyTransportCompletionLocked resd_apply_trans_comp
#define SparkModelResidentdProgressTransport resd_progress_transport
#define SparkModelResidentdSubmitAdapter resd_submit_adapter
#define SparkModelResidentdCommitContinuation resd_commit_cont
#define SparkModelResidentdPrepareContinuation resd_prepare_cont
#define SparkModelResidentdPostTransport resd_post_transport
#define SparkModelResidentdQueueFailureLocked resd_queue_fail_locked
#define SparkModelResidentdCloseFailedRouteLocked resd_close_failed_locked
#define SparkModelResidentdCheckLaneFatal resd_check_lane_fatal
#define SparkModelResidentdFinalizeFailedRoute resd_finalize_failed
#define SparkModelResidentdCancelReadyRoute resd_cancel_ready_route
#define SparkModelResidentdProgressRoute resd_progress_route
#define SparkModelResidentdProgressRoutes resd_progress_routes
#define SparkModelResidentdStuckRouteDue resd_stuck_route_due
#define SparkModelResidentdPrintStuckRoute resd_print_stuck_route
#define SparkModelResidentdReportStuckRoutesAt resd_report_stuck_at
#define SparkModelResidentdReportStuckRoutes resd_report_stuck
#define SparkModelResidentdProgressReset resd_progress_reset
#define SparkModelResidentdProgress resd_progress
#define SparkModelResidentdAppendTransportFds resd_append_trans_fds
#define SparkModelResidentdBuildPollFds resd_build_poll_fds
#define SparkModelResidentdDrainWake resd_drain_wake
#define SparkModelResidentdPollTimeoutMs resd_poll_timeout_ms
#define SparkModelResidentdFlushClient resd_flush_client
#define SparkModelResidentdRun resd_run
#define SparkModelResidentdPinBigCores resd_pin_big_cores
#define SparkModelResidentdBindRoute(rt, r, m, mb, sub, dec) \
    resd_bind_route((rt), (r), &(ResdRouteMsg){(m), (mb), (dec)}, (sub))

#endif
