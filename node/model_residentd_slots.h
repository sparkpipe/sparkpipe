#ifndef SPARKPIPE_MODEL_RESIDENTD_SLOTS_H
#define SPARKPIPE_MODEL_RESIDENTD_SLOTS_H

#include "model_residentd_types.h"

static void resd_wake(void *wake_context)
{
    SparkModelResidentdRuntime *runtime = (SparkModelResidentdRuntime *)wake_context;
    uint8_t value = 1u;
    if (runtime != 0 && runtime->wake_write_fd >= 0) {
        ssize_t written = write(runtime->wake_write_fd, &value, sizeof(value));
        (void)written;
    }
}

static SparkModelResidentdRoute *resd_find_route(
    SparkModelResidentdRuntime *runtime, uint64_t submission_id)
{
    uint32_t index = 0u;
    for (index = 0u; index < runtime->route_capacity; index++) {
        if (runtime->routes[index].active != 0u &&
            runtime->routes[index].submission_id == submission_id) {
            return &runtime->routes[index];
        }
    }
    return 0;
}

static uint32_t resd_slot_matches(
    const SparkModelResidentdSequenceSlot *slot, const SparkModelServingLane *lane)
{
    if (slot->bound == 0u || slot->request_id != lane->request_id) {
        return 0u;
    }
    if (slot->request_generation != lane->request_generation ||
        slot->sequence_id != lane->sequence_id) {
        return 0u;
    }
    return 1u;
}

static SparkStatus resd_validate_persist_slot(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route, uint32_t lane_idx)
{
    const SparkModelServingLane *lane = &route->submission.lanes[lane_idx];
    SparkModelResidentdSequenceSlot *slot = &runtime->sequence_slots[lane->resident_sequence_slot];
    if (SparkModelServingWorkKindUsesRows(route->submission.work_kind) == 0u) {
        if (slot->bound == 0u && route->submission.work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE) {
            return SPARK_STATUS_OK;
        }
        if (slot->bound == 0u) {
            SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
        }
        if (resd_slot_matches(slot, lane) == 0u) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        return SPARK_STATUS_OK;
    }
    if (slot->bound == 0u || resd_slot_matches(slot, lane) != 0u) {
        return SPARK_STATUS_OK;
    }
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static void resd_report_slot_owner(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route, uint32_t slot)
{
    static uint64_t reported_ns;
    const SparkModelResidentdRoute *owner = 0;
    uint64_t now_ns = SparkMonotonicNs();
    uint64_t age_ms = 0u;
    uint32_t owner_index = runtime->sequence_slots[slot].active_owner - 1u;
    if (owner_index >= runtime->route_capacity) {
        return;
    }
    if (reported_ns != 0u && now_ns - reported_ns < UINT64_C(1000000000)) {
        return;
    }
    reported_ns = now_ns;
    owner = &runtime->routes[owner_index];
    if (owner->active_since_ns != 0u && now_ns > owner->active_since_ns) {
        age_ms = (now_ns - owner->active_since_ns) / UINT64_C(1000000);
    }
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
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t lane = 0u;
    uint32_t owner = route->slot_index + 1u;
    if (route->resident_slots_claimed != 0u) {
        SPARK_FAIL(SPARK_STATUS_DUPLICATE);
    }
    for (lane = 0u; lane < route->submission.active_sequence_count; lane++) {
        uint32_t slot = route->submission.lanes[lane].resident_sequence_slot;
        if (slot >= runtime->runtime_limits.resident_sequence_capacity) {
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        if (runtime->sequence_slots[slot].active_owner != 0u) {
            resd_report_slot_owner(runtime, route, slot);
            SPARK_FAIL(SPARK_STATUS_BUSY);
        }
        status = resd_validate_persist_slot(runtime, route, lane);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
    }
    for (lane = 0u; lane < route->submission.active_sequence_count; lane++) {
        uint32_t slot = route->submission.lanes[lane].resident_sequence_slot;
        runtime->sequence_slots[slot].active_owner = owner;
    }
    route->resident_slots_claimed = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_release_slots_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    uint32_t lane = 0u;
    uint32_t owner = route->slot_index + 1u;
    if (route->resident_slots_claimed == 0u) {
        return SPARK_STATUS_OK;
    }
    for (lane = 0u; lane < route->submission.active_sequence_count; lane++) {
        uint32_t slot = route->submission.lanes[lane].resident_sequence_slot;
        uint32_t cur_owner = 0u;
        if (slot >= runtime->runtime_limits.resident_sequence_capacity) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        cur_owner = runtime->sequence_slots[slot].active_owner;
        if (cur_owner != owner && cur_owner != 0u) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
    }
    for (lane = 0u; lane < route->submission.active_sequence_count; lane++) {
        uint32_t slot = route->submission.lanes[lane].resident_sequence_slot;
        runtime->sequence_slots[slot].active_owner = 0u;
    }
    route->resident_slots_claimed = 0u;
    return SPARK_STATUS_OK;
}

static void resd_bind_slot_identity(
    SparkModelResidentdSequenceSlot *slot, const SparkModelServingLane *lane, uint32_t bound)
{
    slot->bound = bound;
    slot->request_id = bound != 0u ? lane->request_id : 0u;
    slot->request_generation = bound != 0u ? lane->request_generation : 0u;
    slot->sequence_id = bound != 0u ? lane->sequence_id : 0u;
}

static void resd_settle_ran_slots(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route)
{
    uint32_t index = 0u;
    uint32_t owner = route->slot_index + 1u;
    uint32_t keep = route->submission.work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE ? 1u : 0u;
    if (route->resident_slots_claimed == 0u) {
        return;
    }
    for (index = 0u; index < route->submission.active_sequence_count; index++) {
        const SparkModelServingLane *lane = &route->submission.lanes[index];
        SparkModelResidentdSequenceSlot *slot = 0;
        if (lane->resident_sequence_slot >= runtime->runtime_limits.resident_sequence_capacity) {
            continue;
        }
        slot = &runtime->sequence_slots[lane->resident_sequence_slot];
        if (slot->active_owner == owner) {
            resd_bind_slot_identity(slot, lane, keep);
        }
    }
}

static void resd_drop_claims_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    uint32_t lane = 0u;
    uint32_t owner = route->slot_index + 1u;
    for (lane = 0u; route->resident_slots_claimed != 0u &&
        lane < route->submission.active_sequence_count; lane++) {
        uint32_t slot = route->submission.lanes[lane].resident_sequence_slot;
        if (slot >= runtime->runtime_limits.resident_sequence_capacity) {
            continue;
        }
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
    const SparkModelServingLane *lane = &route->submission.lanes[lane_index];
    SparkStatus status = SPARK_STATUS_OK;
    uint64_t next_pos = lane->context_token_count;
    if (route->submission.work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE) {
        SparkModelContinuationLeaseInvalidate(&slot->lease);
        return SPARK_STATUS_OK;
    }
    if ((route->submission.flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u) {
        uint32_t kept = SparkModelServingCompletionKeptRows(&route->completion, lane_index);
        status = SparkModelContinuationLeaseVerifyPosition(lane->sequence_position, kept, &next_pos);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
    } else if (route->submission.work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE) {
        uint32_t done_tok = route->completion.tokens_per_sequence;
        if (done_tok == 0u) {
            done_tok = route->submission.tokens_per_sequence;
        }
        if (done_tok != 0u) {
            status = SparkModelContinuationLeaseDecodePosition(
                lane->context_token_count, done_tok, &next_pos);
            if (status != SPARK_STATUS_OK) {
                SPARK_RETURN(status);
            }
        }
    }
    status = SparkModelContinuationLeaseEstablish(
        &slot->lease, runtime->client.generation, route->submission.control_generation,
        next_pos, lane->step_generation);
    if (status == SPARK_STATUS_OK) {
        slot->lane = *lane;
    }
    SPARK_RETURN(status);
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
    uint32_t ok_or_bound = (route->completion.status == SPARK_STATUS_OK || slot->bound != 0u) ? 1u : 0u;
    SparkStatus status = SPARK_STATUS_OK;
    resd_bind_slot_identity(slot, lane, (is_rel == 0u && ok_or_bound != 0u) ? 1u : 0u);
    if (route->completion.status != SPARK_STATUS_OK && is_rel == 0u) {
        SparkModelContinuationLeaseInvalidate(&slot->lease);
    } else if (has_lease_cap != 0u) {
        status = resd_complete_lease(runtime, route, lane_idx, slot);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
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
        (desc->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) != 0u ? 1u : 0u;
    uint32_t owner = route->slot_index + 1u;
    uint32_t idx = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    if (route->resident_slots_claimed == 0u) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    for (idx = 0u; idx < route->submission.active_sequence_count; idx++) {
        uint32_t slot_id = route->submission.lanes[idx].resident_sequence_slot;
        if (runtime->sequence_slots[slot_id].active_owner != owner) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        status = resd_validate_persist_slot(runtime, route, idx);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
    }
    for (idx = 0u; idx < route->submission.active_sequence_count; idx++) {
        status = resd_settle_one_slot(runtime, route, idx, has_lease);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
    }
    route->resident_slots_claimed = 0u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_enqueue_fifo_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    uint32_t encoded_index = route->slot_index + 1u;
    uint32_t previous_index = 0u;
    uint32_t index = runtime->committed_fifo_head;
    if (route->committed_fifo_queued != 0u) {
        SPARK_FAIL(SPARK_STATUS_DUPLICATE);
    }
    while (index != 0u && runtime->routes[index - 1u].submission_id < route->submission_id) {
        previous_index = index;
        index = runtime->routes[index - 1u].committed_fifo_next;
    }
    route->committed_fifo_next = index;
    if (previous_index != 0u) {
        runtime->routes[previous_index - 1u].committed_fifo_next = encoded_index;
    } else {
        runtime->committed_fifo_head = encoded_index;
    }
    if (index == 0u) {
        runtime->committed_fifo_tail = encoded_index;
    }
    route->committed_fifo_queued = 1u;
    return SPARK_STATUS_OK;
}

static uint32_t resd_state_blocks_commit(uint32_t state)
{
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_IDLE ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_RESERVED) {
        return 1u;
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING ||
        state == SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING) {
        return 1u;
    }
    return state == SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER ? 1u : 0u;
}

static uint32_t resd_earlier_uncommitted(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route)
{
    uint32_t index = 0u;
    for (index = 0u; index < runtime->route_capacity; index++) {
        const SparkModelResidentdRoute *other = &runtime->routes[index];
        if (other == route || other->active == 0u || other->committed_fifo_queued != 0u) {
            continue;
        }
        if (other->submission_id < route->submission_id &&
            resd_state_blocks_commit(other->state) != 0u) {
            return 1u;
        }
    }
    return 0u;
}

static SparkStatus resd_remove_fifo_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    uint32_t encoded_index = route->slot_index + 1u;
    uint32_t previous_index = 0u;
    uint32_t index = runtime->committed_fifo_head;
    uint32_t next = 0u;
    if (route->committed_fifo_queued == 0u) {
        return SPARK_STATUS_OK;
    }
    while (index != 0u && index != encoded_index) {
        previous_index = index;
        index = runtime->routes[index - 1u].committed_fifo_next;
    }
    if (index == 0u) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    next = route->committed_fifo_next;
    if (previous_index != 0u) {
        runtime->routes[previous_index - 1u].committed_fifo_next = next;
    } else {
        runtime->committed_fifo_head = next;
    }
    if (runtime->committed_fifo_tail == encoded_index) {
        runtime->committed_fifo_tail = previous_index;
    }
    route->committed_fifo_queued = 0u;
    route->committed_fifo_next = 0u;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_deactivate_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = resd_remove_fifo_locked(runtime, route);
    if (status == SPARK_STATUS_OK) {
        status = resd_release_slots_locked(runtime, route);
    }
    if (status == SPARK_STATUS_OK) {
        route->active = 0u;
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_fail_route_locked(
    SparkModelResidentdRoute *route, SparkStatus status, uint32_t delivered)
{
    if (route->state != SPARK_MODEL_RESIDENTD_ROUTE_FAILED) {
        route->failure_status =
            (uint32_t)(status != SPARK_STATUS_OK ? status : SPARK_STATUS_INTERNAL_ERROR);
    }
    route->failure_delivered |= delivered;
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
    SPARK_RETURN(status);
}

static SparkStatus resd_queue_raw_locked(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    SparkModelResidentdOutput *output = 0;
    uint32_t index = 0u;
    if (message == 0 || message_bytes == 0u) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (message_bytes > runtime->client.output_message_capacity ||
        runtime->client.output_count >= runtime->client.output_capacity) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    index = (runtime->client.output_head + runtime->client.output_count) %
        runtime->client.output_capacity;
    output = &runtime->client.output[index];
    memcpy(output->message, message, message_bytes);
    output->message_bytes = message_bytes;
    output->sent_bytes = 0u;
    runtime->client.output_count++;
    return SPARK_STATUS_OK;
}

static void resd_fill_status_comp(
    SparkModelServingCompletion *comp,
    const SparkModelResidentdRoute *route,
    SparkStatus completion_status)
{
    memset(comp, 0, sizeof(*comp));
    comp->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
    comp->descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
    comp->status = (uint32_t)completion_status;
    comp->submission_id = route->submission.submission_id;
    comp->request_id = route->submission.request_id;
    comp->sequence_id = route->submission.sequence_id;
    comp->sequence_position = route->submission.sequence_position;
    comp->control_generation = route->submission.control_generation;
    comp->transaction_id = route->submission.transaction_id;
    comp->dispatch_generation = route->submission.dispatch_generation;
    comp->request_generation = route->submission.request_generation;
    comp->step_generation = route->submission.step_generation;
    comp->residency = route->submission.residency;
}

static SparkStatus resd_queue_status_comp(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentdRoute *route,
    SparkStatus completion_status)
{
    SparkModelResidentdOutput *output = 0;
    SparkModelServingCompletion completion;
    uint32_t index = 0u;
    uint32_t message_bytes = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    if (runtime->client.output_count >= runtime->client.output_capacity) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    resd_fill_status_comp(&completion, route, completion_status);
    index = (runtime->client.output_head + runtime->client.output_count) %
        runtime->client.output_capacity;
    output = &runtime->client.output[index];
    status = SparkModelResidentIpcEncodeCompletion(
        &completion, route->message_id, output->message,
        runtime->client.output_message_capacity, &message_bytes);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    output->message_bytes = message_bytes;
    output->sent_bytes = 0u;
    runtime->client.output_count++;
    return SPARK_STATUS_OK;
}

static uint32_t resd_client_disconnected(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route)
{
    if (route->abandoned != 0u || runtime->client.fd < 0) {
        return 1u;
    }
    return route->client_generation != runtime->client.generation ? 1u : 0u;
}

static SparkStatus resd_queue_deadline_comp(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkStatus status = SPARK_STATUS_OK;
    if (route->deadline_completion_queued != 0u ||
        resd_client_disconnected(runtime, route) != 0u) {
        return SPARK_STATUS_OK;
    }
    if (route->result_queued == 0u) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    status = resd_queue_status_comp(runtime, route, SPARK_STATUS_IO_ERROR);
    if (status == SPARK_STATUS_OK) {
        route->deadline_completion_queued = 1u;
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_expire_transport(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t wait_state)
{
    if (route->deadline_expired == 0u) {
        uint64_t now = 0u;
        if (route->submission.deadline_time_ns == 0u) {
            return SPARK_STATUS_OK;
        }
        now = SparkMonotonicNs();
        if (now == 0u) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        if (now < route->submission.deadline_time_ns) {
            return SPARK_STATUS_OK;
        }
        route->deadline_expired = 1u;
        route->deadline_wait_state = wait_state;
    }
    return resd_queue_deadline_comp(runtime, route);
}

static SparkStatus resd_queue_comp_locked(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route)
{
    SparkModelResidentdOutput *output = 0;
    uint32_t index = 0u;
    uint32_t message_bytes = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    if (runtime->client.output_count >= runtime->client.output_capacity) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    index = (runtime->client.output_head + runtime->client.output_count) %
        runtime->client.output_capacity;
    output = &runtime->client.output[index];
    status = SparkModelResidentIpcEncodeCompletion(
        &route->completion, route->message_id, output->message,
        runtime->client.output_message_capacity, &message_bytes);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    status = resd_complete_slots_locked(runtime, route);
    if (status != SPARK_STATUS_OK) {
        uint32_t clear_toks = route->completion.token_count;
        if (clear_toks > SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT) {
            clear_toks = SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT;
        }
        fprintf(stderr,
            "ROUTE-SLOTS-UNSETTLED id=%" PRIu64 " kind=%u status=%s — releasing the route's "
            "claims and failing its completion\n",
            route->submission_id, route->submission.work_kind, SparkStatusToString(status));
        resd_drop_claims_locked(runtime, route);
        memset(route->completion.token_ids, 0,
            (size_t)clear_toks * sizeof(route->completion.token_ids[0]));
        route->completion.status = (uint32_t)status;
        route->completion.completion_flags = 0u;
        route->completion.accepted_token_count = 0u;
        route->completion.token_count = 0u;
        route->completion.tokens_per_sequence = 0u;
        status = SparkModelResidentIpcEncodeCompletion(
            &route->completion, route->message_id, output->message,
            runtime->client.output_message_capacity, &message_bytes);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
    }
    output->message_bytes = message_bytes;
    output->sent_bytes = 0u;
    runtime->client.output_count++;
    route->active = 0u;
    route->state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
    return SPARK_STATUS_OK;
}

static uint32_t resd_comp_identity_matches(
    const SparkModelResidentdRoute *route, const SparkModelServingCompletion *comp)
{
    if (route->request_id != comp->request_id || route->sequence_id != comp->sequence_id ||
        route->sequence_position != comp->sequence_position) {
        return 0u;
    }
    if (route->submission.control_generation != comp->control_generation ||
        route->submission.transaction_id != comp->transaction_id) {
        return 0u;
    }
    if (route->submission.dispatch_generation != comp->dispatch_generation ||
        route->submission.request_generation != comp->request_generation) {
        return 0u;
    }
    return route->submission.step_generation == comp->step_generation ? 1u : 0u;
}

static SparkStatus resd_validate_route_comp(
    const SparkModelResidentdRuntime *runtime,
    const SparkModelResidentdRoute *route,
    const SparkModelServingCompletion *completion,
    uint32_t *failure_reason)
{
    const SparkModelServingAdapterDescriptor *descriptor =
        runtime->adapter_library.adapter_interface.descriptor;
    SparkStatus status = SPARK_STATUS_OK;
    *failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_RESIDENCY;
    status = SparkModelServingAdapterValidateCompletionResidency(
        descriptor, &route->submission.residency, completion);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    *failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_IDENTITY;
    if (resd_comp_identity_matches(route, completion) == 0u) {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    *failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_ACCEPTED_TOKENS;
    if (completion->accepted_token_count >
        route->submission.new_token_count + descriptor->max_speculative_token_count) {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    *failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATUS;
    if (completion->status != SPARK_STATUS_OK) {
        SPARK_RETURN((SparkStatus)completion->status);
    }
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
        (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u ? 1u : 0u;
    SparkModelServingCompletionCopy(&route->completion, completion);
    route->driver_completed = 1u;
    route->completed_time_ns = done_ns;
    if (route->adapter_submit_time_ns != 0u && done_ns >= route->adapter_submit_time_ns) {
        uint64_t elapsed = done_ns - route->adapter_submit_time_ns;
        runtime->frame_ns[2] += elapsed;
        if (route->completion.service_time_ns == 0u) {
            route->completion.service_time_ns = elapsed;
        }
    }
    runtime->frame_completed_ns = done_ns;
    if (SparkModelServingWorkKindUsesRows(route->submission.work_kind) != 0u && has_next != 0u) {
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT;
    } else {
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
    }
}

static void resd_on_completion(
    void *completion_context, const SparkModelServingCompletion *completion)
{
    SparkModelResidentdRuntime *runtime = (SparkModelResidentdRuntime *)completion_context;
    SparkModelResidentdRoute *route = 0;
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t failure_reason = 0u;
    if (runtime == 0 || completion == 0) {
        return;
    }
    pthread_mutex_lock(&runtime->mutex);
    route = resd_find_route(runtime, completion->submission_id);
    if (route == 0 || route->state != SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER) {
        uint32_t reason = route == 0 ?
            SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_ROUTE :
            SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATE;
        fprintf(stderr,
            "COMPLETION-STRAY id=%" PRIu64 " status=%u reason=%u — no route waits on the "
            "adapter for it; dropped\n",
            completion->submission_id, completion->status, reason);
        pthread_mutex_unlock(&runtime->mutex);
        return;
    }
    status = resd_validate_route_comp(runtime, route, completion, &failure_reason);
    if (status == SPARK_STATUS_OK) {
        resd_accept_comp_locked(runtime, route, completion);
    } else if (failure_reason == SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATUS) {
        SparkModelServingCompletionCopy(&route->completion, completion);
        route->completion.accepted_token_count = 0u;
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
    } else {
        fprintf(stderr,
            "COMPLETION-REJECTED id=%" PRIu64 " kind=%u reason=%u completion_status=%u "
            "status=%s — failing the route\n",
            route->submission_id, route->submission.work_kind, failure_reason,
            completion->status, SparkStatusToString(status));
        (void)resd_fail_route_locked(route, status, 0u);
    }
    pthread_mutex_unlock(&runtime->mutex);
    resd_wake(runtime);
}

#endif
