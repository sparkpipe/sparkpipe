#ifndef SPARKPIPE_MODEL_RESIDENTD_IPC_H
#define SPARKPIPE_MODEL_RESIDENTD_IPC_H

#include "model_residentd_init.h"

#define RESD_CAND_TIMEOUT_NS UINT64_C(2000000000)

static void resd_expire_cands(SparkModelResidentdRuntime *runtime, uint64_t now_ns)
{
    uint32_t i;
    if (runtime->candidate_fd >= 0 && runtime->candidate_since_ns != 0u &&
        now_ns - runtime->candidate_since_ns >= RESD_CAND_TIMEOUT_NS) {
        close(runtime->candidate_fd);
        runtime->candidate_fd = -1;
        runtime->candidate_input_bytes = 0u;
        runtime->candidate_since_ns = 0u;
    }
    for (i = 0u; i < 3u; i++) {
        if (runtime->extra_cand_fds[i] >= 0 &&
            now_ns - runtime->extra_cand_since_ns[i] >= RESD_CAND_TIMEOUT_NS) {
            close(runtime->extra_cand_fds[i]);
            runtime->extra_cand_fds[i] = -1;
            runtime->extra_cand_bytes[i] = 0u;
            runtime->extra_cand_since_ns[i] = 0u;
        }
    }
}

static uint32_t resd_has_cand_slot(const SparkModelResidentdRuntime *runtime)
{
    if (runtime->candidate_fd < 0) {
        return 1u;
    }
    if (runtime->extra_cand_fds[0] < 0 || runtime->extra_cand_fds[1] < 0) {
        return 1u;
    }
    return runtime->extra_cand_fds[2] < 0 ? 1u : 0u;
}

static uint32_t resd_any_cand_open(const SparkModelResidentdRuntime *runtime)
{
    if (runtime->candidate_fd >= 0) {
        return 1u;
    }
    if (runtime->extra_cand_fds[0] >= 0 || runtime->extra_cand_fds[1] >= 0) {
        return 1u;
    }
    return runtime->extra_cand_fds[2] >= 0 ? 1u : 0u;
}

static void resd_store_cand_fd(SparkModelResidentdRuntime *runtime, int32_t fd)
{
    uint64_t now_ns = SparkMonotonicNs();
    uint32_t i;
    resd_expire_cands(runtime, now_ns);
    if (runtime->candidate_fd < 0) {
        runtime->candidate_fd = fd;
        runtime->candidate_input_bytes = 0u;
        runtime->candidate_since_ns = now_ns;
        return;
    }
    for (i = 0u; i < 3u; i++) {
        if (runtime->extra_cand_fds[i] < 0) {
            runtime->extra_cand_fds[i] = fd;
            runtime->extra_cand_bytes[i] = 0u;
            runtime->extra_cand_since_ns[i] = now_ns;
            return;
        }
    }
    close(fd);
}

static void resd_accept_client(SparkModelResidentdRuntime *runtime)
{
    int32_t fd = accept(runtime->listen_fd, 0, 0);
    if (fd < 0) {
        return;
    }
    if (resd_set_nonblocking(fd) != 0 || resd_set_cloexec(fd) != 0 ||
        SparkModelResidentConfigureSocket(fd) != SPARK_STATUS_OK) {
        close(fd);
        return;
    }
    if (runtime->control_endpoint_kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP &&
        SparkModelResidentConfigureTcp(fd) != SPARK_STATUS_OK) {
        fprintf(stderr, "model_residentd TCP configuration failed: %s\n", strerror(errno));
        close(fd);
        return;
    }
    resd_store_cand_fd(runtime, fd);
}

static SparkModelResidentdRoute *resd_reserve_route(
    SparkModelResidentdRuntime *runtime,
    const SparkModelServingSubmission *submission,
    uint64_t message_id)
{
    uint32_t index = 0u;
    if (resd_find_route(runtime, submission->submission_id) != 0) {
        return 0;
    }
    for (index = 0u; index < runtime->route_capacity; index++) {
        SparkModelResidentdRoute *route = &runtime->routes[index];
        if (route->active != 0u) {
            continue;
        }
        memset(route, 0, offsetof(SparkModelResidentdRoute, completion));
        SparkModelServingCompletionReset(&route->completion);
        route->active = 1u;
        route->active_since_ns = SparkMonotonicNs();
        if (runtime->frame_flush_ns != 0u && route->active_since_ns >= runtime->frame_flush_ns) {
            runtime->frame_ns[0] += route->active_since_ns - runtime->frame_flush_ns;
        }
        runtime->frame_flush_ns = 0u;
        route->last_reported_state = 0u;
        route->slot_index = index;
        route->message_id = message_id;
        route->submission_id = submission->submission_id;
        route->request_id = submission->request_id;
        route->sequence_id = submission->sequence_id;
        route->sequence_position = submission->sequence_position;
        route->client_generation = runtime->client.generation;
        return route;
    }
    return 0;
}

static void resd_init_packet(
    SparkModelResidentdRuntime *runtime,
    SparkHiddenTransportPacket *packet,
    const SparkModelServingSubmission *submission,
    const ResdPacketSpec *spec)
{
    memset(packet, 0, sizeof(*packet));
    packet->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
    packet->descriptor_bytes = SPARK_HIDDEN_TRANSPORT_PACKET_BYTES;
    packet->flags = SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_BF16 |
        SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_DEVICE_POINTER;
    packet->active_sequence_count = submission->row_count;
    packet->hidden_dimension = runtime->rank_plan.boundary_element_count;
    packet->bytes_per_sequence = (uint32_t)runtime->rank_plan.boundary_bytes_per_sequence;
    packet->sequence_id = submission->submission_id;
    packet->token_index = submission->dispatch_generation;
    packet->hidden_bf16 = spec->hidden_bf16;
    packet->cuda_stream = runtime->transport_stream;
    if (spec->sideband_bytes != 0u) {
        packet->flags |= SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_SIDEBAND_PAYLOAD;
        packet->sideband_payload = spec->sideband_payload;
        packet->sideband_kind = spec->sideband_kind;
        packet->sideband_bytes_per_sequence = spec->sideband_bytes;
    }
}

static void *resd_sideband_addr(
    const SparkModelResidentdBoundary *boundary, const SparkPipelineRuntimeRankPlan *rank_plan)
{
    uint64_t primary_capacity = 0u;
    if (boundary == 0 || rank_plan == 0 || boundary->cuda_address == 0) {
        return 0;
    }
    primary_capacity = rank_plan->boundary_bytes_per_sequence * rank_plan->max_input_row_count;
    return (uint8_t *)boundary->cuda_address + primary_capacity;
}

static const void *resd_rebase_ptr(const void *pointer, const void *from, void *to)
{
    if (pointer == 0) {
        return 0;
    }
    return (const void *)((uint8_t *)to + ((const uint8_t *)pointer - (const uint8_t *)from));
}

static void resd_rebase_submission(
    SparkModelServingSubmission *submission, const void *from, void *to)
{
    submission->lanes =
        (const SparkModelServingLane *)resd_rebase_ptr(submission->lanes, from, to);
    submission->token_ids =
        (const uint32_t *)resd_rebase_ptr(submission->token_ids, from, to);
    submission->row_lane_indices =
        (const uint32_t *)resd_rebase_ptr(submission->row_lane_indices, from, to);
    submission->row_positions =
        (const uint64_t *)resd_rebase_ptr(submission->row_positions, from, to);
    submission->row_sequence_ids =
        (const uint64_t *)resd_rebase_ptr(submission->row_sequence_ids, from, to);
    submission->row_parent_rows =
        (const uint32_t *)resd_rebase_ptr(submission->row_parent_rows, from, to);
    submission->row_slots =
        (const uint32_t *)resd_rebase_ptr(submission->row_slots, from, to);
    submission->model_extension = resd_rebase_ptr(submission->model_extension, from, to);
    submission->cache_block_identities =
        (const SparkModelServingCacheIdentity *)resd_rebase_ptr(
            submission->cache_block_identities, from, to);
}

static void resd_bind_route_packets(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdSlot *slot,
    uint64_t hidden_bytes)
{
    uint32_t uses_rows = SparkModelServingWorkKindUsesRows(route->submission.work_kind);
    uint32_t has_prev =
        (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) != 0u ? 1u : 0u;
    uint32_t has_next =
        (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u ? 1u : 0u;
    if (uses_rows != 0u && has_prev != 0u) {
        uint32_t sb_per_seq = runtime->rank_plan.input_sideband_bytes_per_sequence;
        uint64_t sb_bytes = (uint64_t)route->submission.row_count * sb_per_seq;
        void *sb_addr = sb_per_seq != 0u ? resd_sideband_addr(&slot->input, &runtime->rank_plan) : 0;
        ResdPacketSpec pspec = {
            slot->input.cuda_address, sb_addr, runtime->rank_plan.input_sideband_kind, sb_per_seq
        };
        route->submission.hidden_input_address = slot->input.cuda_address;
        route->submission.hidden_input_bytes = hidden_bytes;
        route->submission.boundary_sideband_input_address = sb_addr;
        route->submission.boundary_sideband_input_bytes = sb_bytes;
        resd_init_packet(runtime, &route->input_packet, &route->submission, &pspec);
        route->ready_state = SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT;
    } else {
        route->ready_state = SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER;
    }
    if (uses_rows != 0u && has_next != 0u) {
        uint32_t sb_per_seq = runtime->rank_plan.output_sideband_bytes_per_sequence;
        uint64_t sb_bytes = (uint64_t)route->submission.row_count * sb_per_seq;
        void *sb_addr = sb_per_seq != 0u ? resd_sideband_addr(&slot->output, &runtime->rank_plan) : 0;
        ResdPacketSpec pspec = {
            slot->output.cuda_address, sb_addr, runtime->rank_plan.output_sideband_kind, sb_per_seq
        };
        route->submission.hidden_output_address = slot->output.cuda_address;
        route->submission.hidden_output_bytes = hidden_bytes;
        route->submission.boundary_sideband_output_address = sb_addr;
        route->submission.boundary_sideband_output_bytes = sb_bytes;
        resd_init_packet(runtime, &route->output_packet, &route->submission, &pspec);
    }
}

static SparkStatus resd_check_route_args(
    const SparkModelResidentdRuntime *runtime,
    const SparkModelResidentdRoute *route,
    const ResdRouteMsg *msg,
    const SparkModelServingSubmission *submission)
{
    if (runtime == 0 || route == 0 || msg == 0 || submission == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (msg->message == 0 || msg->message_bytes > runtime->route_message_capacity ||
        route->slot_index >= runtime->route_capacity) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_bind_route(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    const ResdRouteMsg *msg,
    const SparkModelServingSubmission *submission)
{
    SparkModelResidentdSlot *slot = 0;
    uint64_t hidden_bytes = 0u;
    uint64_t in_sb_bytes = 0u;
    uint64_t out_sb_bytes = 0u;
    SparkStatus status = resd_check_route_args(runtime, route, msg, submission);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    slot = &runtime->slots[route->slot_index];
    memcpy(slot->message, msg->message, msg->message_bytes);
    route->message_bytes = msg->message_bytes;
    route->submission = *submission;
    resd_rebase_submission(&route->submission, msg->message, slot->message);
    if ((runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_PARALLEL_FANOUT) == 0u ||
        (runtime->adapter_library.adapter_interface.descriptor->capability_flags &
            SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u) {
        hidden_bytes =
            (uint64_t)route->submission.row_count * runtime->rank_plan.boundary_bytes_per_sequence;
    }
    if ((runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) != 0u) {
        in_sb_bytes = (uint64_t)route->submission.row_count *
            runtime->rank_plan.input_sideband_bytes_per_sequence;
    }
    if ((runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u) {
        out_sb_bytes = (uint64_t)route->submission.row_count *
            runtime->rank_plan.output_sideband_bytes_per_sequence;
    }
    if (hidden_bytes + in_sb_bytes > runtime->rank_plan.input_max_packet_bytes ||
        hidden_bytes + out_sb_bytes > runtime->rank_plan.output_max_packet_bytes) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    pthread_mutex_lock(&runtime->mutex);
    status = resd_claim_slots_locked(runtime, route);
    pthread_mutex_unlock(&runtime->mutex);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    resd_bind_route_packets(runtime, route, slot, hidden_bytes);
    route->decision_required = msg->decision_required;
    route->prepared_cache = msg->decision_required;
    route->state =
        msg->decision_required != 0u ? SPARK_MODEL_RESIDENTD_ROUTE_RESERVED : route->ready_state;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_finish_hello(SparkModelResidentdRuntime *runtime)
{
    SparkModelResidentIpcHelloAck ack;
    SparkStatus status = SPARK_STATUS_OK;
    if (runtime->client.hello_message_id == 0u ||
        runtime->client.pending_client_reset != 0u || runtime->client.fd < 0) {
        return SPARK_STATUS_OK;
    }
    status = SparkModelResidentIpcInitializeHelloAck(
        &ack, runtime->client.hello_message_id, SPARK_STATUS_OK,
        runtime->rank_plan.rank_index, runtime->rank_plan.stage_index,
        runtime->client.generation, runtime->client.session_epoch,
        runtime->adapter_library.adapter_interface.descriptor, &runtime->runtime_limits,
        runtime->adapter_max_sequence_positions);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    pthread_mutex_lock(&runtime->mutex);
    ack.submission_id_floor = runtime->submission_id_floor;
    status = resd_queue_raw_locked(runtime, &ack, sizeof(ack));
    if (status == SPARK_STATUS_OK) {
        runtime->client.hello_complete = 1u;
        runtime->client.last_message_id = runtime->client.hello_message_id;
        runtime->client.hello_message_id = 0u;
    }
    pthread_mutex_unlock(&runtime->mutex);
    SPARK_RETURN(status);
}

static SparkStatus resd_process_hello(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    const SparkModelResidentIpcHello *hello = (const SparkModelResidentIpcHello *)message;
    SparkStatus status = SparkModelResidentIpcValidateHello(
        hello, message_bytes, runtime->rank_plan.rank_index, runtime->rank_plan.stage_index,
        runtime->adapter_library.adapter_interface.descriptor);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    runtime->client.session_epoch = hello->session_epoch;
    runtime->client.hello_message_id = hello->header.message_id;
    return resd_finish_hello(runtime);
}

static SparkStatus resd_reject_busy_cand(
    SparkModelResidentdRuntime *runtime, int32_t fd, const SparkModelResidentIpcHello *hello)
{
    SparkModelResidentIpcHelloAck ack;
    SparkStatus status = SPARK_STATUS_OK;
    fprintf(stderr,
        "model_residentd client_rejected status=BUSY rank=%u owner_session=%" PRIu64 " "
        "candidate_session=%" PRIu64 "; stop the owning API before reconnecting\n",
        runtime->rank_plan.rank_index, runtime->client.session_epoch, hello->session_epoch);
    status = SparkModelResidentIpcInitializeHelloAck(
        &ack, hello->header.message_id, SPARK_STATUS_BUSY,
        runtime->rank_plan.rank_index, runtime->rank_plan.stage_index,
        runtime->client.generation, hello->session_epoch,
        runtime->adapter_library.adapter_interface.descriptor, &runtime->runtime_limits,
        runtime->adapter_max_sequence_positions);
    if (status == SPARK_STATUS_OK && SparkIoSend(fd, &ack, sizeof(ack)) != sizeof(ack)) {
        fprintf(stderr, "model_residentd client_rejection_reply_failed rank=%u\n",
            runtime->rank_plan.rank_index);
    }
    close(fd);
    SPARK_FAIL(SPARK_STATUS_BUSY);
}

static SparkStatus resd_adopt_candidate(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentIpcHello *hello)
{
    int32_t fd = runtime->candidate_fd;
    SparkStatus status = SPARK_STATUS_OK;
    runtime->candidate_fd = -1;
    status = SparkModelResidentIpcValidateHello(
        hello, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES, runtime->rank_plan.rank_index,
        runtime->rank_plan.stage_index, runtime->adapter_library.adapter_interface.descriptor);
    if (status != SPARK_STATUS_OK) {
        close(fd);
        SPARK_RETURN(status);
    }
    if (runtime->client.fd >= 0) {
        return resd_reject_busy_cand(runtime, fd, hello);
    }
    resd_close_client(runtime);
    if (atomic_load(&runtime->failed_status) != SPARK_STATUS_OK) {
        close(fd);
        SPARK_RETURN((SparkStatus)atomic_load(&runtime->failed_status));
    }
    if (runtime->client.session_epoch != 0u) {
        runtime->client.generation += 1u;
        if (runtime->client.generation == 0u) {
            runtime->client.generation = 1u;
        }
        runtime->client.pending_client_reset = runtime->client.generation;
    }
    runtime->client.fd = fd;
    runtime->client.last_activity_ns = SparkMonotonicNs();
    return resd_process_hello(runtime, hello, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
}

static void resd_drop_candidate(SparkModelResidentdRuntime *runtime)
{
    if (runtime->candidate_fd >= 0) {
        close(runtime->candidate_fd);
        runtime->candidate_fd = -1;
    }
    runtime->candidate_input_bytes = 0u;
    runtime->candidate_since_ns = 0u;
}

static void resd_read_candidate(SparkModelResidentdRuntime *runtime)
{
    const SparkModelResidentIpcHeader *header = 0;
    ssize_t bytes_read = 0;
    if (runtime->candidate_fd < 0) {
        return;
    }
    if (runtime->candidate_input_bytes >= sizeof(runtime->candidate_input)) {
        resd_drop_candidate(runtime);
        return;
    }
    do {
        bytes_read = read(
            runtime->candidate_fd, runtime->candidate_input + runtime->candidate_input_bytes,
            SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES - runtime->candidate_input_bytes);
    } while (bytes_read < 0 && errno == EINTR);
    if (bytes_read == 0) {
        resd_drop_candidate(runtime);
        return;
    }
    if (bytes_read < 0) {
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
            resd_drop_candidate(runtime);
        }
        return;
    }
    runtime->candidate_input_bytes += (uint32_t)bytes_read;
    if (runtime->candidate_input_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES) {
        return;
    }
    header = (const SparkModelResidentIpcHeader *)runtime->candidate_input;
    if (header->kind != SPARK_MODEL_RESIDENT_IPC_KIND_HELLO ||
        header->message_bytes != SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES) {
        resd_drop_candidate(runtime);
        return;
    }
    if (runtime->candidate_input_bytes < SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES) {
        return;
    }
    (void)resd_adopt_candidate(
        runtime, (const SparkModelResidentIpcHello *)runtime->candidate_input);
    runtime->candidate_input_bytes = 0u;
}

static void resd_read_extra_cand(SparkModelResidentdRuntime *runtime, uint32_t slot)
{
    int32_t saved_fd = runtime->candidate_fd;
    uint32_t saved_bytes = runtime->candidate_input_bytes;
    uint64_t saved_ns = runtime->candidate_since_ns;
    uint8_t saved_in[sizeof(SparkModelResidentIpcHello)];
    memcpy(saved_in, runtime->candidate_input, sizeof(saved_in));
    runtime->candidate_fd = runtime->extra_cand_fds[slot];
    runtime->candidate_input_bytes = runtime->extra_cand_bytes[slot];
    runtime->candidate_since_ns = runtime->extra_cand_since_ns[slot];
    memcpy(runtime->candidate_input, runtime->extra_cand_inputs[slot], sizeof(saved_in));
    resd_read_candidate(runtime);
    runtime->extra_cand_fds[slot] = runtime->candidate_fd;
    runtime->extra_cand_bytes[slot] = runtime->candidate_input_bytes;
    runtime->extra_cand_since_ns[slot] = runtime->candidate_since_ns;
    memcpy(runtime->extra_cand_inputs[slot], runtime->candidate_input, sizeof(saved_in));
    runtime->candidate_fd = saved_fd;
    runtime->candidate_input_bytes = saved_bytes;
    runtime->candidate_since_ns = saved_ns;
    memcpy(runtime->candidate_input, saved_in, sizeof(saved_in));
}

static SparkStatus resd_queue_submit_res(
    SparkModelResidentdRuntime *runtime,
    uint64_t message_id,
    uint64_t submission_id,
    SparkStatus submit_status,
    SparkModelResidentdRoute *route)
{
    SparkModelResidentIpcSubmitResult result;
    SparkStatus status = SparkModelResidentIpcInitializeSubmitResult(
        &result, message_id, submission_id, submit_status);
    if (status == SPARK_STATUS_OK) {
        status = resd_queue_raw_locked(runtime, &result, sizeof(result));
    }
    if (route != 0 && submit_status == SPARK_STATUS_OK && status == SPARK_STATUS_OK) {
        route->result_queued = 1u;
    }
#ifdef DEBUG
    {
        static uint32_t submit_result_trace;
        if (submit_result_trace < 12u) {
            uint32_t queued_val = route != 0 ? route->result_queued : 2u;
            submit_result_trace++;
            fprintf(stderr,
                "SUBMIT-RESULT-TRACE id=%" PRIu64 " status=%" PRId32 " queued=%u "
                "output_count=%u fd=%" PRId32 "\n",
                submission_id, (int32_t)submit_status, queued_val,
                runtime->client.output_count, runtime->client.fd);
        }
    }
#endif
    SPARK_RETURN(status);
}

static uint32_t resd_identity_present(const SparkModelServingCacheIdentity *identity)
{
    uint32_t index = 0u;
    uint32_t present = 0u;
    for (index = 0u; index < sizeof(identity->sha256); index++) {
        present |= identity->sha256[index];
    }
    return present != 0u ? 1u : 0u;
}

static void resd_log_submission_rows(
    const char *tag, const SparkModelServingSubmission *submission)
{
    uint32_t index = 0u;
    if (submission->row_lane_indices == 0 || submission->row_positions == 0 ||
        submission->row_sequence_ids == 0) {
        return;
    }
    for (index = 0u; index < submission->row_count &&
        index < SPARK_MODEL_RESIDENTD_LOG_ROWS; index++) {
        fprintf(stderr,
            "%s-ROW id=%" PRIu64 " row=%u lane=%u sequence=%" PRIu64 " position=%" PRIu64 "\n",
            tag, submission->submission_id, index, submission->row_lane_indices[index],
            submission->row_sequence_ids[index], submission->row_positions[index]);
    }
}

static void resd_log_submission(
    const char *tag, const SparkModelServingSubmission *submission, SparkStatus status)
{
    uint32_t index = 0u;
    fprintf(stderr,
        "%s id=%" PRIu64 " kind=%u status=%s lanes=%u/%u rows=%u "
        "tokens_per_sequence=%u position=%" PRIu64 "\n",
        tag, submission->submission_id, submission->work_kind, SparkStatusToString(status),
        submission->active_sequence_count, submission->lane_count, submission->row_count,
        submission->tokens_per_sequence, submission->sequence_position);
    for (index = 0u; submission->lanes != 0 && index < submission->lane_count &&
        index < SPARK_MODEL_RESIDENTD_LOG_LANES; index++) {
        const SparkModelServingLane *lane = &submission->lanes[index];
        fprintf(stderr,
            "%s-LANE id=%" PRIu64 " lane=%u slot=%u request=%" PRIu64 "/%" PRIu64 " "
            "step=%" PRIu64 " sequence=%" PRIu64 " position=%" PRIu64 " context=%u "
            "flags=0x%x prefix=%u/%u publish=%u/%u\n",
            tag, submission->submission_id, index, lane->resident_sequence_slot,
            lane->request_id, lane->request_generation, lane->step_generation,
            lane->sequence_id, lane->sequence_position, lane->context_token_count,
            lane->flags, lane->cache_prefix_token_count,
            resd_identity_present(&lane->cache_prefix_identity),
            lane->cache_publish_token_count,
            resd_identity_present(&lane->cache_publish_identity));
    }
    resd_log_submission_rows(tag, submission);
}

static uint32_t resd_is_transient_reject(SparkStatus status)
{
    if (status == SPARK_STATUS_OK || status == SPARK_STATUS_BUSY) {
        return 1u;
    }
    return (status == SPARK_STATUS_PENDING || status == SPARK_STATUS_DUPLICATE) ? 1u : 0u;
}

static SparkStatus resd_admit_submission(
    SparkModelResidentdRuntime *runtime,
    const SparkModelServingSubmission *submission)
{
    SparkStatus status = SPARK_STATUS_OK;
    if (runtime->client.hello_complete == 0u || runtime->client.pending_client_reset != 0u) {
        status = SPARK_STATUS_BUSY;
    }
    if (status == SPARK_STATUS_OK) {
        status = SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(
            runtime->adapter_library.adapter_interface.descriptor,
            &runtime->runtime_limits, submission);
    }
    if (status == SPARK_STATUS_OK && submission->submission_id <= runtime->client.last_submission_id) {
        status = submission->submission_id == runtime->client.last_submission_id ?
            SPARK_STATUS_DUPLICATE : SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr,
            "ADMIT9-RESIDENTD submission=%" PRIu64 " status=%u last_submission=%" PRIu64 "\n",
            submission->submission_id, (uint32_t)status, runtime->client.last_submission_id);
    }
    return status;
}

static SparkStatus resd_abort_unbound_sub(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    const SparkModelServingSubmission *submission,
    SparkStatus bind_status)
{
    SparkStatus res_st = SparkModelServingAdapterResolvePrefetch(
        &runtime->adapter_library.adapter_interface, runtime->adapter_state,
        submission, SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
    SparkStatus status = res_st != SPARK_STATUS_OK ? res_st : bind_status;
    if (route == 0) {
        return status;
    }
    pthread_mutex_lock(&runtime->mutex);
    if (res_st == SPARK_STATUS_OK) {
        SparkStatus cl = resd_deactivate_locked(runtime, route);
        if (cl != SPARK_STATUS_OK) {
            status = cl;
        }
    } else {
        route->prepared_cache = 1u;
        (void)resd_fail_route_locked(route, status, 0u);
    }
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}

static SparkStatus resd_bind_new_submission(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentIpcSubmit *wire,
    const void *message,
    uint32_t message_bytes,
    SparkModelServingSubmission *submission)
{
    uint64_t decoded_ns = SparkMonotonicNs();
    SparkModelResidentdRoute *route = 0;
    SparkStatus status = SparkModelServingAdapterPrepareSubmission(
        &runtime->adapter_library.adapter_interface, runtime->adapter_state, submission);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    pthread_mutex_lock(&runtime->mutex);
    route = resd_reserve_route(runtime, submission, wire->header.message_id);
    pthread_mutex_unlock(&runtime->mutex);
    if (route == 0) {
        return resd_abort_unbound_sub(runtime, 0, submission, SPARK_STATUS_BUSY);
    }
    {
        ResdRouteMsg rmsg = {message, message_bytes, 1u};
        if (submission->deadline_time_ns != 0u) {
            submission->deadline_time_ns += SparkMonotonicNs() - decoded_ns;
        }
        status = resd_bind_route(runtime, route, &rmsg, submission);
    }
    if (status == SPARK_STATUS_OK) {
        route->prepared_cache = 1u;
        return SPARK_STATUS_OK;
    }
    return resd_abort_unbound_sub(runtime, route, submission, status);
}

static SparkStatus resd_rollback_queue_err(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkStatus queue_status)
{
    SparkStatus res_st = SPARK_STATUS_OK;
    SparkStatus clean_st = SPARK_STATUS_OK;
    if (route->prepared_cache != 0u) {
        res_st = SparkModelServingAdapterResolvePrefetch(
            &runtime->adapter_library.adapter_interface, runtime->adapter_state,
            &route->submission, SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
    }
    pthread_mutex_lock(&runtime->mutex);
    if (res_st == SPARK_STATUS_OK) {
        clean_st = resd_deactivate_locked(runtime, route);
    } else {
        (void)resd_fail_route_locked(route, queue_status, 0u);
        clean_st = res_st;
    }
    pthread_mutex_unlock(&runtime->mutex);
    return clean_st != SPARK_STATUS_OK ? clean_st : queue_status;
}

static void resd_report_submit_reject(
    const SparkModelResidentdRuntime *runtime,
    const SparkModelServingSubmission *submission,
    uint32_t decoded,
    SparkStatus status)
{
    fprintf(stderr,
        "model_residentd submission_rejected status=%u id=%" PRIu64 " kind=%u rows=%u "
        "lanes=%u last_id=%" PRIu64 "\n",
        (uint32_t)status, submission->submission_id, submission->work_kind,
        submission->row_count, submission->active_sequence_count,
        runtime->client.last_submission_id);
    if (decoded != 0u && resd_is_transient_reject(status) == 0u) {
        resd_log_submission("SUBMISSION-REJECTED", submission, status);
    }
}

static SparkStatus resd_record_submit_reply(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentIpcSubmit *wire,
    uint64_t sub_id,
    uint32_t decoded,
    SparkStatus status)
{
    SparkModelResidentdRoute *route = 0;
    SparkStatus queue_status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    route = decoded != 0u ? resd_find_route(runtime, sub_id) : 0;
    queue_status = resd_queue_submit_res(
        runtime, wire->header.message_id, wire->submission_id, status,
        status == SPARK_STATUS_OK ? route : 0);
    if (queue_status == SPARK_STATUS_OK && route != 0 &&
        route->state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED) {
        route->failure_delivered = 1u;
    }
    if (queue_status == SPARK_STATUS_OK && status == SPARK_STATUS_OK) {
        runtime->client.last_submission_id = sub_id;
        if (sub_id > runtime->submission_id_floor) {
            runtime->submission_id_floor = sub_id;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (queue_status != SPARK_STATUS_OK && route != 0 && status == SPARK_STATUS_OK) {
        return resd_rollback_queue_err(runtime, route, queue_status);
    }
    return queue_status;
}

static SparkStatus resd_process_submission(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    const SparkModelResidentIpcSubmit *wire = (const SparkModelResidentIpcSubmit *)message;
    SparkModelServingSubmission submission;
    SparkStatus status = SparkModelResidentIpcDecodeSubmission(message, message_bytes, &submission);
    uint32_t decoded = status == SPARK_STATUS_OK ? 1u : 0u;
    if (status == SPARK_STATUS_OK) {
        status = resd_admit_submission(runtime, &submission);
    } else {
        fprintf(stderr,
            "ADMIT9-RESIDENTD submission=%" PRIu64 " status=%u last_submission=%" PRIu64 "\n",
            submission.submission_id, (uint32_t)status, runtime->client.last_submission_id);
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_bind_new_submission(runtime, wire, message, message_bytes, &submission);
    }
    if (status != SPARK_STATUS_OK) {
        resd_report_submit_reject(runtime, &submission, decoded, status);
    }
    SPARK_RETURN(resd_record_submit_reply(
        runtime, wire, submission.submission_id, decoded, status));
}

#endif
