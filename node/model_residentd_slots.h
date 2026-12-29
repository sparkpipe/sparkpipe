#pragma once

#include "model_residentd_types.h"

static void resd_wake(void *wake_context)
{
    SparkModelResidentdRuntime *runtime = wake_context;
    uint8_t value = 1u;
    if (runtime && runtime->wake_write_fd >= 0) {
        ssize_t written = write(runtime->wake_write_fd, &value, sizeof value);
        (void)written;
    }
}

static SparkModelResidentdRoute *resd_find_route(
    SparkModelResidentdRuntime *runtime, uint64_t submission_id)
{
    for (uint32_t index = 0u; index < runtime->route_capacity; index++) {
        if (runtime->routes[index].active &&
            runtime->routes[index].submission_id == submission_id)
            return &runtime->routes[index];
    }
    return 0;
}

static uint32_t resd_slot_matches(
    const SparkModelResidentdSequenceSlot *slot, const SparkModelServingLane *lane)
{
    if (!slot->bound || slot->request_id != lane->request_id)
        return 0u;
    if (slot->request_generation != lane->request_generation ||
        slot->sequence_id != lane->sequence_id)
        return 0u;
    return 1u;
}

static SparkStatus resd_validate_persist_slot(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route, uint32_t lane_idx)
{
    const SparkModelServingLane *lane = &route->submission.lanes[lane_idx];
    SparkModelResidentdSequenceSlot *slot = &runtime->sequence_slots[lane->resident_sequence_slot];
    if (!SparkModelServingWorkKindUsesRows(route->submission.work_kind)) {
        if (!slot->bound && route->submission.work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE)
            return SPARK_STATUS_OK;
        if (!slot->bound)
            return SPARK_STATUS_NOT_FOUND;
        if (!resd_slot_matches(slot, lane))
            return SPARK_STATUS_INVALID_ARGUMENT;
        return SPARK_STATUS_OK;
    }
    if (!slot->bound || resd_slot_matches(slot, lane))
        return SPARK_STATUS_OK;
    return SPARK_STATUS_INVALID_ARGUMENT;
}

static void resd_report_slot_owner(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route, uint32_t slot)
{
    static uint64_t reported_ns;
    const SparkModelResidentdRoute *owner = 0;
    uint64_t now_ns = SparkMonotonicNs(), age_ms = 0u;
    uint32_t owner_index = runtime->sequence_slots[slot].active_owner - 1u;
    if (owner_index >= runtime->route_capacity)
        return;
    if (reported_ns && now_ns - reported_ns < UINT64_C(1000000000))
        return;
    reported_ns = now_ns;
    owner = &runtime->routes[owner_index];
    if (owner->active_since_ns && now_ns > owner->active_since_ns)
        age_ms = (now_ns - owner->active_since_ns) / UINT64_C(1000000);
    fprintf(stderr,
        "SLOT-BUSY slot=%u submission=%" PRIu64 " kind=%u owner=%" PRIu64 " owner_kind=%u "
        "owner_state=%u owner_active=%u owner_age_ms=%" PRIu64 " owner_fifo=%u owner_result=%u\n",
        slot, route->submission_id, route->submission.work_kind, owner->submission_id,
        owner->submission.work_kind, owner->state, owner->active, age_ms,
        owner->committed_fifo_queued, owner->result_queued);
}

static SparkStatus resd_claim_slots_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    const SparkModelServingSubmission *sb_ = &route->submission;
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t lane = 0u, owner = route->slot_index + 1u;
    if (route->resident_slots_claimed)
        return SPARK_STATUS_DUPLICATE;
    for (lane = 0u; lane < sb_->active_sequence_count; lane++) {
        uint32_t slot = sb_->lanes[lane].resident_sequence_slot;
        if (slot >= runtime->runtime_limits.resident_sequence_capacity)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        if (runtime->sequence_slots[slot].active_owner) {
            resd_report_slot_owner(runtime, route, slot);
            return SPARK_STATUS_BUSY;
        }
        status = resd_validate_persist_slot(runtime, route, lane);
        if (status)
            return status;
    }
    for (lane = 0u; lane < sb_->active_sequence_count; lane++) {
        uint32_t slot = sb_->lanes[lane].resident_sequence_slot;
        runtime->sequence_slots[slot].active_owner = owner;
    }
    route->resident_slots_claimed = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_release_slots_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    const SparkModelServingSubmission *sb_ = &route->submission;
    uint32_t lane = 0u, owner = route->slot_index + 1u;
    if (!route->resident_slots_claimed)
        return SPARK_STATUS_OK;
    for (lane = 0u; lane < sb_->active_sequence_count; lane++) {
        uint32_t slot = sb_->lanes[lane].resident_sequence_slot, cur_owner = 0u;
        if (slot >= runtime->runtime_limits.resident_sequence_capacity)
            return SPARK_STATUS_INTERNAL_ERROR;
        cur_owner = runtime->sequence_slots[slot].active_owner;
        if (cur_owner != owner && cur_owner)
            return SPARK_STATUS_INTERNAL_ERROR;
    }
    for (lane = 0u; lane < sb_->active_sequence_count; lane++) {
        uint32_t slot = sb_->lanes[lane].resident_sequence_slot;
        runtime->sequence_slots[slot].active_owner = 0u;
    }
    route->resident_slots_claimed = 0u;
    return SPARK_STATUS_OK;
}

static void resd_bind_slot_identity(
    SparkModelResidentdSequenceSlot *slot, const SparkModelServingLane *lane, uint32_t bound)
{
    slot->bound = bound;
    slot->request_id = bound ? lane->request_id : 0u;
    slot->request_generation = bound ? lane->request_generation : 0u;
    slot->sequence_id = bound ? lane->sequence_id : 0u;
}

static void resd_settle_ran_slots(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route)
{
    uint32_t index = 0u, owner = route->slot_index + 1u;
    uint32_t keep = route->submission.work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE ? 1u : 0u;
    if (!route->resident_slots_claimed)
        return;
    for (index = 0u; index < route->submission.active_sequence_count; index++) {
        const SparkModelServingLane *lane = &route->submission.lanes[index];
        SparkModelResidentdSequenceSlot *slot = 0;
        if (lane->resident_sequence_slot >= runtime->runtime_limits.resident_sequence_capacity)
            continue;
        slot = &runtime->sequence_slots[lane->resident_sequence_slot];
        if (slot->active_owner == owner)
            resd_bind_slot_identity(slot, lane, keep);
    }
}

static void resd_drop_claims_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    uint32_t lane = 0u, owner = route->slot_index + 1u;
    for (lane = 0u; route->resident_slots_claimed &&
        lane < route->submission.active_sequence_count; lane++) {
        uint32_t slot = route->submission.lanes[lane].resident_sequence_slot;
        if (slot >= runtime->runtime_limits.resident_sequence_capacity)
            continue;
        if (runtime->sequence_slots[slot].active_owner == owner) {
            runtime->sequence_slots[slot].active_owner = 0u;
            SparkModelContinuationLeaseInvalidate(&runtime->sequence_slots[slot].lease);
        }
    }
    route->resident_slots_claimed = 0u;
}

static SparkStatus resd_complete_lease(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    uint32_t lane_index,
    SparkModelResidentdSequenceSlot *slot)
{
    const SparkModelServingSubmission *sb_ = &route->submission;
    const SparkModelServingLane *lane = &sb_->lanes[lane_index];
    SparkStatus status = SPARK_STATUS_OK;
    uint64_t next_pos = lane->context_token_count;
    if (sb_->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE) {
        SparkModelContinuationLeaseInvalidate(&slot->lease);
        return SPARK_STATUS_OK;
    }
    if ((sb_->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY)) {
        uint32_t kept = SparkModelServingCompletionKeptRows(&route->completion, lane_index);
        status = SparkModelContinuationLeaseVerifyPosition(lane->sequence_position, kept, &next_pos);
        if (status)
            return status;
    } else if (sb_->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE) {
        uint32_t done_tok = route->completion.tokens_per_sequence;
        if (!done_tok)
            done_tok = sb_->tokens_per_sequence;
        if (done_tok) {
            status = SparkModelContinuationLeaseDecodePosition(
                lane->context_token_count, done_tok, &next_pos);
            if (status)
                return status;
        }
    }
    status = SparkModelContinuationLeaseEstablish(
        &slot->lease, runtime->client.generation, sb_->control_generation,
        next_pos, lane->step_generation);
    if (!status)
        slot->lane = *lane;
    return status;
}

static SparkStatus resd_settle_one_slot(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    uint32_t lane_idx,
    uint32_t has_lease_cap)
{
    const SparkModelServingLane *lane = &route->submission.lanes[lane_idx];
    SparkModelResidentdSequenceSlot *slot = &runtime->sequence_slots[lane->resident_sequence_slot];
    uint32_t is_rel = route->submission.work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE ? 1u : 0u;
    uint32_t ok_or_bound = (!route->completion.status || slot->bound);
    SparkStatus status = SPARK_STATUS_OK;
    resd_bind_slot_identity(slot, lane, (!is_rel && ok_or_bound));
    if (route->completion.status && !is_rel)
        SparkModelContinuationLeaseInvalidate(&slot->lease); else if (has_lease_cap) {
        status = resd_complete_lease(runtime, route, lane_idx, slot);
        if (status)
            return status;
    }
    slot->active_owner = 0u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_complete_slots_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    const SparkModelServingAdapterDescriptor *desc =
        runtime->adapter_library.adapter_interface.descriptor;
    uint32_t has_lease =
        (desc->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE);
    uint32_t owner = route->slot_index + 1u, idx = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    if (!route->resident_slots_claimed)
        return SPARK_STATUS_INTERNAL_ERROR;
    for (idx = 0u; idx < route->submission.active_sequence_count; idx++) {
        uint32_t slot_id = route->submission.lanes[idx].resident_sequence_slot;
        if (runtime->sequence_slots[slot_id].active_owner != owner)
            return SPARK_STATUS_INTERNAL_ERROR;
        status = resd_validate_persist_slot(runtime, route, idx);
        if (status)
            return status;
    }
    for (idx = 0u; idx < route->submission.active_sequence_count; idx++) {
        status = resd_settle_one_slot(runtime, route, idx, has_lease);
        if (status)
            return status;
    }
    route->resident_slots_claimed = 0u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_enqueue_fifo_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    uint32_t encoded_index = route->slot_index + 1u, previous_index = 0u, index = runtime->committed_fifo_head;
    if (route->committed_fifo_queued) {
        return SPARK_STATUS_DUPLICATE;
    }
    while (index && runtime->routes[index - 1u].submission_id < route->submission_id) {
        previous_index = index;
        index = runtime->routes[index - 1u].committed_fifo_next;
    }
    route->committed_fifo_next = index;
    if (previous_index)
        runtime->routes[previous_index - 1u].committed_fifo_next = encoded_index; else
        runtime->committed_fifo_head = encoded_index;
    if (!index)
        runtime->committed_fifo_tail = encoded_index;
    route->committed_fifo_queued = 1u;
    return SPARK_STATUS_OK;
}

static uint32_t resd_state_blocks_commit(uint32_t state)
{
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_IDLE ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_RESERVED)
        return 1u;
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING)
        return 1u;
    return state == SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER ? 1u : 0u;
}

static uint32_t resd_earlier_uncommitted(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route)
{
    for (uint32_t index = 0u; index < runtime->route_capacity; index++) {
        const SparkModelResidentdRoute *other = &runtime->routes[index];
        if (other == route || !other->active || other->committed_fifo_queued)
            continue;
        if (other->submission_id < route->submission_id &&
            resd_state_blocks_commit(other->state))
            return 1u;
    }
    return 0u;
}

static SparkStatus resd_remove_fifo_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    uint32_t encoded_index = route->slot_index + 1u, previous_index = 0u;
    uint32_t index = runtime->committed_fifo_head, next = 0u;
    if (!route->committed_fifo_queued) {
        return SPARK_STATUS_OK;
    }
    while (index && index != encoded_index) {
        previous_index = index;
        index = runtime->routes[index - 1u].committed_fifo_next;
    }
    if (!index)
        return SPARK_STATUS_INTERNAL_ERROR;
    next = route->committed_fifo_next;
    if (previous_index)
        runtime->routes[previous_index - 1u].committed_fifo_next = next; else
        runtime->committed_fifo_head = next;
    if (runtime->committed_fifo_tail == encoded_index)
        runtime->committed_fifo_tail = previous_index;
    route->committed_fifo_queued = 0u;
    route->committed_fifo_next = 0u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_deactivate_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = resd_remove_fifo_locked(runtime, route);
    if (!status)
        status = resd_release_slots_locked(runtime, route);
    if (!status) {
        route->active = 0u;
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
    }
    return status;
}

static SparkStatus resd_fail_route_locked(
    SparkModelResidentdRoute *route, SparkStatus status, uint32_t delivered)
{
    if (route->state != SPARK_MODEL_RESIDENTD_ROUTE_FAILED)
        route->failure_status =
            (status ? status : SPARK_STATUS_INTERNAL_ERROR);
    route->failure_delivered |= delivered;
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
    return status;
}

static SparkStatus resd_queue_raw_locked(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    SparkModelResidentdOutput *output = 0;
    uint32_t index;
    if (!message || !message_bytes)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    if (message_bytes > cl_->output_message_capacity ||
        cl_->output_count >= cl_->output_capacity)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    index = (cl_->output_head + cl_->output_count) %
        cl_->output_capacity;
    output = &cl_->output[index];
    memcpy(output->message, message, message_bytes);
    output->message_bytes = message_bytes;
    output->sent_bytes = 0u;
    cl_->output_count++;
    return SPARK_STATUS_OK;
}

static void resd_fill_status_comp(
    SparkModelServingCompletion *comp,
    const SparkModelResidentdRoute *route,
    SparkStatus completion_status)
{
    const SparkModelServingSubmission *sb_ = &route->submission;
    memset(comp, 0, sizeof(*comp));
    comp->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
    comp->descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
    comp->status = completion_status;
    comp->submission_id = sb_->submission_id;
    comp->request_id = sb_->request_id;
    comp->sequence_id = sb_->sequence_id;
    comp->sequence_position = sb_->sequence_position;
    comp->control_generation = sb_->control_generation;
    comp->transaction_id = sb_->transaction_id;
    comp->dispatch_generation = sb_->dispatch_generation;
    comp->request_generation = sb_->request_generation;
    comp->step_generation = sb_->step_generation;
    comp->residency = sb_->residency;
}

static SparkStatus resd_queue_status_comp(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentdRoute *route,
    SparkStatus completion_status)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    SparkModelResidentdOutput *output = 0;
    SparkModelServingCompletion completion;
    uint32_t index = 0u, message_bytes = 0u;
    SparkStatus status;
    if (cl_->output_count >= cl_->output_capacity)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    resd_fill_status_comp(&completion, route, completion_status);
    index = (cl_->output_head + cl_->output_count) %
        cl_->output_capacity;
    output = &cl_->output[index];
    status = SparkModelResidentIpcEncodeCompletion(
        &completion, route->message_id, output->message,
        cl_->output_message_capacity, &message_bytes);
    if (status)
        return status;
    output->message_bytes = message_bytes;
    output->sent_bytes = 0u;
    cl_->output_count++;
    return SPARK_STATUS_OK;
}

static uint32_t resd_client_disconnected(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route)
{
    if (route->abandoned || runtime->client.fd < 0)
        return 1u;
    return route->client_generation != runtime->client.generation ? 1u : 0u;
}

static SparkStatus resd_queue_deadline_comp(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status;
    if (route->deadline_completion_queued ||
        resd_client_disconnected(runtime, route))
        return SPARK_STATUS_OK;
    if (!route->result_queued)
        return SPARK_STATUS_INTERNAL_ERROR;
    status = resd_queue_status_comp(runtime, route, SPARK_STATUS_IO_ERROR);
    if (!status)
        route->deadline_completion_queued = 1u;
    return status;
}

static SparkStatus resd_expire_transport(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t wait_state)
{
    if (!route->deadline_expired) {
        uint64_t now;
        if (!route->submission.deadline_time_ns)
            return SPARK_STATUS_OK;
        now = SparkMonotonicNs();
        if (!now)
            return SPARK_STATUS_INTERNAL_ERROR;
        if (now < route->submission.deadline_time_ns)
            return SPARK_STATUS_OK;
        route->deadline_expired = 1u;
        route->deadline_wait_state = wait_state;
    }
    return resd_queue_deadline_comp(runtime, route);
}

static SparkStatus resd_queue_comp_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    SparkModelResidentdOutput *output = 0;
    uint32_t index = 0u, message_bytes = 0u;
    SparkStatus status;
    if (cl_->output_count >= cl_->output_capacity)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    index = (cl_->output_head + cl_->output_count) %
        cl_->output_capacity;
    output = &cl_->output[index];
    status = SparkModelResidentIpcEncodeCompletion(
        &route->completion, route->message_id, output->message,
        cl_->output_message_capacity, &message_bytes);
    if (status)
        return status;
    status = resd_complete_slots_locked(runtime, route);
    if (status) {
        uint32_t clear_toks = route->completion.token_count;
        if (clear_toks > SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT)
            clear_toks = SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT;
        fprintf(stderr,
            "ROUTE-SLOTS-UNSETTLED id=%" PRIu64 " kind=%u status=%s — releasing the route's "
            "claims and failing its completion\n",
            route->submission_id, route->submission.work_kind, SparkStatusToString(status));
        resd_drop_claims_locked(runtime, route);
        memset(route->completion.token_ids, 0,
            clear_toks * sizeof(route->completion.token_ids[0]));
        route->completion.status = status;
        route->completion.completion_flags = 0u;
        route->completion.accepted_token_count = 0u;
        route->completion.token_count = 0u;
        route->completion.tokens_per_sequence = 0u;
        status = SparkModelResidentIpcEncodeCompletion(
            &route->completion, route->message_id, output->message,
            cl_->output_message_capacity, &message_bytes);
        if (status)
            return status;
    }
    output->message_bytes = message_bytes;
    output->sent_bytes = 0u;
    cl_->output_count++;
    route->active = 0u;
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
    return SPARK_STATUS_OK;
}

static uint32_t resd_comp_identity_matches(
    const SparkModelResidentdRoute *route, const SparkModelServingCompletion *comp)
{
    const SparkModelServingSubmission *sb_ = &route->submission;
    if (route->request_id != comp->request_id || route->sequence_id != comp->sequence_id ||
        route->sequence_position != comp->sequence_position)
        return 0u;
    if (sb_->control_generation != comp->control_generation ||
        sb_->transaction_id != comp->transaction_id)
        return 0u;
    if (sb_->dispatch_generation != comp->dispatch_generation ||
        sb_->request_generation != comp->request_generation)
        return 0u;
    return sb_->step_generation == comp->step_generation ? 1u : 0u;
}

static SparkStatus resd_validate_route_comp(
    const SparkModelResidentdRuntime *runtime,
    const SparkModelResidentdRoute *route,
    const SparkModelServingCompletion *completion,
    uint32_t *failure_reason)
{
    const SparkModelServingAdapterDescriptor *descriptor =
        runtime->adapter_library.adapter_interface.descriptor;
    *failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_RESIDENCY;
    SparkStatus status =
        SparkModelServingAdapterValidateCompletionResidency(
        descriptor, &route->submission.residency, completion);
    if (status)
        return status;
    *failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_IDENTITY;
    if (!resd_comp_identity_matches(route, completion))
        return SPARK_STATUS_SCHEMA_ERROR;
    *failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_ACCEPTED_TOKENS;
    if (completion->accepted_token_count >
        route->submission.new_token_count + descriptor->max_speculative_token_count)
        return SPARK_STATUS_SCHEMA_ERROR;
    *failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATUS;
    if (completion->status)
        SPARK_RETURN((SparkStatus)completion->status);
    *failure_reason = 0u;
    return SPARK_STATUS_OK;
}

static void resd_accept_comp_locked(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    const SparkModelServingCompletion *completion)
{
    uint64_t done_ns = SparkMonotonicNs();
    uint32_t has_next =
        (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT);
    SparkModelServingCompletionCopy(&route->completion, completion);
    route->driver_completed = 1u;
    route->completed_time_ns = done_ns;
    if (route->adapter_submit_time_ns && done_ns >= route->adapter_submit_time_ns) {
        uint64_t elapsed = done_ns - route->adapter_submit_time_ns;
        runtime->frame_ns[2] += elapsed;
        if (!route->completion.service_time_ns)
            route->completion.service_time_ns = elapsed;
    }
    runtime->frame_completed_ns = done_ns;
    if (SparkModelServingWorkKindUsesRows(route->submission.work_kind) && has_next)
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT; else
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
}

static void resd_on_completion(
    void *completion_context, const SparkModelServingCompletion *completion)
{
    SparkModelResidentdRuntime *runtime = completion_context;
    SparkModelResidentdRoute *route = 0;
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t failure_reason = 0u;
    if (!runtime || !completion)
        return;
    pthread_mutex_lock(&runtime->mutex);
    route = resd_find_route(runtime, completion->submission_id);
    if (!route || route->state != SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER) {
        uint32_t reason = !route ?
            SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_ROUTE :
            SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATE;
        fprintf(stderr,
            "COMPLETION-STRAY id=%" PRIu64 " status=%u reason=%u — no route waits on the adapter for it; dropped\n",
            completion->submission_id, completion->status, reason);
        pthread_mutex_unlock(&runtime->mutex);
        return;
    }
    status = resd_validate_route_comp(runtime, route, completion, &failure_reason);
    if (!status)
        resd_accept_comp_locked(runtime, route,
            completion); else if (failure_reason == SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATUS) {
        SparkModelServingCompletionCopy(&route->completion, completion);
        route->completion.accepted_token_count = 0u;
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
    } else {
        fprintf(stderr,
            "COMPLETION-REJECTED id=%" PRIu64 " kind=%u reason=%u completion_status=%u "
            "status=%s — failing the route\n",
            route->submission_id, route->submission.work_kind, failure_reason,
            completion->status, SparkStatusToString(status));
        resd_fail_route_locked(route, status, 0u);
    }
    pthread_mutex_unlock(&runtime->mutex);
    resd_wake(runtime);
}

