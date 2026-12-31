#ifndef SPARKPIPE_MODEL_RESIDENTD_IPC_H
#define SPARKPIPE_MODEL_RESIDENTD_IPC_H

#include "model_residentd_init.h"

#define RESD_CAND_TIMEOUT_NS UINT64_C(2000000000)

static void resd_drop_cand(SparkModelResidentdRuntime *r, uint32_t i)
{
    if (r->cand_fds[i] >= 0)
        close(r->cand_fds[i]);
    r->cand_fds[i] = -1;
    r->cand_bytes[i] = 0u;
    r->cand_since[i] = 0u;
}

static void resd_expire_cands(SparkModelResidentdRuntime *r, uint64_t now_ns)
{
    for (uint32_t i = 0u; i < 4u; i++)
        if (r->cand_fds[i] >= 0 && r->cand_since[i] && now_ns - r->cand_since[i] >= RESD_CAND_TIMEOUT_NS)
            resd_drop_cand(r, i);
}

static uint32_t resd_has_cand_slot(const SparkModelResidentdRuntime *r)
{
    return r->cand_fds[0] < 0 || r->cand_fds[1] < 0 || r->cand_fds[2] < 0 || r->cand_fds[3] < 0;
}

static uint32_t resd_any_cand_open(const SparkModelResidentdRuntime *r)
{
    return r->cand_fds[0] >= 0 || r->cand_fds[1] >= 0 || r->cand_fds[2] >= 0 || r->cand_fds[3] >= 0;
}

static int32_t resd_find_zero_cand(const SparkModelResidentdRuntime *r)
{
    int32_t pick = -1;
    for (uint32_t i = 0u; i < 4u; i++) {
        if (r->cand_fds[i] < 0 || r->cand_bytes[i] != 0u)
            continue;
        if (pick < 0 || r->cand_since[i] < r->cand_since[(uint32_t)pick])
            pick = (int32_t)i;
    }
    return pick;
}

static uint32_t resd_can_accept_cand(const SparkModelResidentdRuntime *r)
{
    return resd_has_cand_slot(r) || resd_find_zero_cand(r) >= 0;
}

static void resd_store_cand_fd(SparkModelResidentdRuntime *r, int32_t fd)
{
    uint64_t now_ns = SparkMonotonicNs();
    int32_t slot = -1;
    resd_expire_cands(r, now_ns);
    for (uint32_t i = 0u; i < 4u && slot < 0; i++)
        if (r->cand_fds[i] < 0)
            slot = (int32_t)i;
    if (slot < 0) {
        slot = resd_find_zero_cand(r);
        if (slot >= 0)
            resd_drop_cand(r, (uint32_t)slot);
    }
    if (slot >= 0) {
        r->cand_fds[(uint32_t)slot] = fd;
        r->cand_bytes[(uint32_t)slot] = 0u;
        r->cand_since[(uint32_t)slot] = now_ns;
        return;
    }
    close(fd);
}

static void resd_accept_client(SparkModelResidentdRuntime *runtime)
{
    int32_t fd = accept(runtime->listen_fd, 0, 0);
    if (fd < 0)
        return;
    if (resd_set_nonblocking(fd) || resd_set_cloexec(fd) ||
        SparkModelResidentConfigureSocket(fd)) {
        close(fd);
        return;
    }
    if (runtime->control_endpoint_kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP &&
        SparkModelResidentConfigureTcp(fd)) {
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
    if (resd_find_route(runtime, submission->submission_id))
        return 0;
    for (uint32_t index = 0u; index < runtime->route_capacity; index++) {
        SparkModelResidentdRoute *route = &runtime->routes[index];
        if (route->active)
            continue;
        memset(route, 0, offsetof(SparkModelResidentdRoute, completion));
        SparkModelServingCompletionReset(&route->completion);
        route->active = 1u;
        route->active_since_ns = SparkMonotonicNs();
        if (runtime->frame_flush_ns && route->active_since_ns >= runtime->frame_flush_ns)
            runtime->frame_ns[0] += route->active_since_ns - runtime->frame_flush_ns;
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
    packet->bytes_per_sequence = runtime->rank_plan.boundary_bytes_per_sequence;
    packet->sequence_id = submission->submission_id;
    packet->token_index = submission->dispatch_generation;
    packet->hidden_bf16 = spec->hidden_bf16;
    packet->cuda_stream = runtime->transport_stream;
    if (spec->sideband_bytes) {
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
    if (!boundary || !rank_plan || !boundary->cuda_address)
        return 0;
    primary_capacity = rank_plan->boundary_bytes_per_sequence * rank_plan->max_input_row_count;
    return boundary->cuda_address + primary_capacity;
}

static const void *resd_rebase_ptr(const void *pointer, const void *from, void *to)
{
    if (!pointer)
        return 0;
    return (to + ((const uint8_t *)pointer - (const uint8_t *)from));
}

static void resd_rebase_submission(
    SparkModelServingSubmission *submission, const void *from, void *to)
{
    submission->lanes =
        resd_rebase_ptr(submission->lanes, from, to);
    submission->token_ids =
        resd_rebase_ptr(submission->token_ids, from, to);
    submission->row_lane_indices =
        resd_rebase_ptr(submission->row_lane_indices, from, to);
    submission->row_positions =
        resd_rebase_ptr(submission->row_positions, from, to);
    submission->row_sequence_ids =
        resd_rebase_ptr(submission->row_sequence_ids, from, to);
    submission->row_parent_rows =
        resd_rebase_ptr(submission->row_parent_rows, from, to);
    submission->row_slots =
        resd_rebase_ptr(submission->row_slots, from, to);
    submission->model_extension = resd_rebase_ptr(submission->model_extension, from, to);
    submission->cache_block_identities =
        resd_rebase_ptr(
            submission->cache_block_identities, from, to);
}

static void resd_bind_route_packets(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdSlot *slot,
    uint64_t hidden_bytes)
{
    SparkPipelineRuntimeRankPlan *rp_ = &runtime->rank_plan;
    uint32_t uses_rows = SparkModelServingWorkKindUsesRows(route->submission.work_kind);
    uint32_t has_prev =
        (rp_->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS);
    uint32_t has_next =
        (rp_->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT);
    if (uses_rows && has_prev) {
        uint32_t sb_per_seq = rp_->input_sideband_bytes_per_sequence;
        uint64_t sb_bytes = route->submission.row_count * sb_per_seq;
        void *sb_addr = sb_per_seq ? resd_sideband_addr(&slot->input, &runtime->rank_plan) : 0;
        ResdPacketSpec pspec = {
            slot->input.cuda_address, sb_addr, rp_->input_sideband_kind, sb_per_seq
        };
        route->submission.hidden_input_address = slot->input.cuda_address;
        route->submission.hidden_input_bytes = hidden_bytes;
        route->submission.boundary_sideband_input_address = sb_addr;
        route->submission.boundary_sideband_input_bytes = sb_bytes;
        resd_init_packet(runtime, &route->input_packet, &route->submission, &pspec);
        route->ready_state = SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT;
    } else
        route->ready_state = SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER;
    if (uses_rows && has_next) {
        uint32_t sb_per_seq = rp_->output_sideband_bytes_per_sequence;
        uint64_t sb_bytes = route->submission.row_count * sb_per_seq;
        void *sb_addr = sb_per_seq ? resd_sideband_addr(&slot->output, &runtime->rank_plan) : 0;
        ResdPacketSpec pspec = {
            slot->output.cuda_address, sb_addr, rp_->output_sideband_kind, sb_per_seq
        };
        route->submission.hidden_output_address = slot->output.cuda_address;
        route->submission.hidden_output_bytes = hidden_bytes;
        route->submission.boundary_sideband_output_address = sb_addr;
        route->submission.boundary_sideband_output_bytes = sb_bytes;
        resd_init_packet(runtime, &route->output_packet, &route->submission, &pspec);
    }
}

static SparkStatus resd_bind_route(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    const ResdRouteMsg *msg,
    const SparkModelServingSubmission *submission)
{
    SparkPipelineRuntimeRankPlan *rp_ = &runtime->rank_plan;
    SparkModelResidentdSlot *slot = 0;
    uint64_t hidden_bytes = 0u, in_sb_bytes = 0u, out_sb_bytes = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    if (!runtime || !route || !msg || !submission)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!msg->message || msg->message_bytes > runtime->route_message_capacity ||
        route->slot_index >= runtime->route_capacity)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    slot = &runtime->slots[route->slot_index];
    memcpy(slot->message, msg->message, msg->message_bytes);
    route->message_bytes = msg->message_bytes;
    route->submission = *submission;
    resd_rebase_submission(&route->submission, msg->message, slot->message);
    if ((rp_->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_PARALLEL_FANOUT) == 0u ||
        (runtime->adapter_library.adapter_interface.descriptor->capability_flags &
            SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u)
        hidden_bytes =
            route->submission.row_count * rp_->boundary_bytes_per_sequence;
    if ((rp_->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS))
        in_sb_bytes = route->submission.row_count *
            rp_->input_sideband_bytes_per_sequence;
    if ((rp_->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT))
        out_sb_bytes = route->submission.row_count *
            rp_->output_sideband_bytes_per_sequence;
    if (hidden_bytes + in_sb_bytes > rp_->input_max_packet_bytes ||
        hidden_bytes + out_sb_bytes > rp_->output_max_packet_bytes)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    pthread_mutex_lock(&runtime->mutex);
    status = resd_claim_slots_locked(runtime, route);
    pthread_mutex_unlock(&runtime->mutex);
    if (status)
        return status;
    resd_bind_route_packets(runtime, route, slot, hidden_bytes);
    route->decision_required = msg->decision_required;
    route->prepared_cache = msg->decision_required;
    route->state =
        msg->decision_required ? SPARK_MODEL_RESIDENTD_ROUTE_RESERVED : route->ready_state;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_finish_hello(SparkModelResidentdRuntime *runtime)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    SparkModelResidentIpcHelloAck ack;
    SparkStatus status = SPARK_STATUS_OK;
    if (!cl_->hello_message_id ||
        cl_->pending_client_reset || cl_->fd < 0)
        return SPARK_STATUS_OK;
    status = SparkModelResidentIpcInitializeHelloAck(
        &ack, cl_->hello_message_id, SPARK_STATUS_OK,
        runtime->rank_plan.rank_index, runtime->rank_plan.stage_index,
        cl_->generation, cl_->session_epoch,
        runtime->adapter_library.adapter_interface.descriptor, &runtime->runtime_limits,
        runtime->adapter_max_sequence_positions);
    if (status)
        return status;
    pthread_mutex_lock(&runtime->mutex);
    ack.submission_id_floor = runtime->submission_id_floor;
    status = resd_queue_raw_locked(runtime, &ack, sizeof(ack));
    if (!status) {
        cl_->hello_complete = 1u;
        cl_->last_message_id = cl_->hello_message_id;
        cl_->hello_message_id = 0u;
    }
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}

static SparkStatus resd_process_hello(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    const SparkModelResidentIpcHello *hello = message;
    SparkStatus status = SparkModelResidentIpcValidateHello(
        hello, message_bytes, runtime->rank_plan.rank_index, runtime->rank_plan.stage_index,
        runtime->adapter_library.adapter_interface.descriptor);
    if (status)
        return status;
    runtime->client.session_epoch = hello->session_epoch;
    runtime->client.hello_message_id = hello->header.message_id;
    return resd_finish_hello(runtime);
}

static SparkStatus resd_adopt_cand(SparkModelResidentdRuntime *r, uint32_t i)
{
    SparkPipelineRuntimeRankPlan *rp_ = &r->rank_plan;
    SparkModelResidentdClient *cl_ = &r->client;
    const SparkModelResidentIpcHello *h = (const SparkModelResidentIpcHello *)r->cand_in[i];
    int32_t fd = r->cand_fds[i];
    r->cand_fds[i] = -1;
    r->cand_bytes[i] = 0u;
    r->cand_since[i] = 0u;
    SparkStatus st =
        SparkModelResidentIpcValidateHello(h, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES,
        rp_->rank_index, rp_->stage_index, r->adapter_library.adapter_interface.descriptor);
    if (st) {
        close(fd);
        return st;
    }
    if (cl_->fd >= 0)
        {
            SparkModelResidentIpcHelloAck ack;
    SparkStatus status = SPARK_STATUS_OK;
    fprintf(stderr,
        "model_residentd client_rejected status=BUSY rank=%u owner_session=%" PRIu64 " "
        "candidate_session=%" PRIu64 "; stop the owning API before reconnecting\n",
        rp_->rank_index, cl_->session_epoch, h->session_epoch);
    status = SparkModelResidentIpcInitializeHelloAck(
        &ack, h->header.message_id, SPARK_STATUS_BUSY,
        rp_->rank_index, rp_->stage_index,
        cl_->generation, h->session_epoch,
        r->adapter_library.adapter_interface.descriptor, &r->runtime_limits,
        r->adapter_max_sequence_positions);
    if (!status && SparkIoSend(fd, &ack, sizeof ack) != sizeof ack) {
        fprintf(stderr, "model_residentd client_rejection_reply_failed rank=%u\n",
            rp_->rank_index);
    }
    close(fd);
    SPARK_FAIL(SPARK_STATUS_BUSY);
        }
    resd_close_client(r);
    if (atomic_load(&r->failed_status)) {
        close(fd);
        return (SparkStatus)atomic_load(&r->failed_status);
    }
    if (cl_->session_epoch) {
        if (!++cl_->generation)
            cl_->generation = 1u;
        cl_->pending_client_reset = cl_->generation;
    }
    cl_->fd = fd;
    cl_->last_activity_ns = SparkMonotonicNs();
    return resd_process_hello(r, h, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
}

static void resd_read_cand_slot(SparkModelResidentdRuntime *r, uint32_t i)
{
    const SparkModelResidentIpcHeader *hdr;
    ssize_t n;
    if (r->cand_fds[i] < 0)
        return;
    if (r->cand_bytes[i] >= SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES)
        {
        resd_drop_cand(r, i);
        return;
    }
    do {
        n = read(r->cand_fds[i], r->cand_in[i] + r->cand_bytes[i],
            SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES - r->cand_bytes[i]);
    } while (n < 0 && errno == EINTR);
    if (!n || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK))
        {
        resd_drop_cand(r, i);
        return;
    }
    if (n < 0)
        return;
    r->cand_bytes[i] += n;
    if (r->cand_bytes[i] < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES)
        return;
    hdr = (const SparkModelResidentIpcHeader *)r->cand_in[i];
    if (hdr->kind != SPARK_MODEL_RESIDENT_IPC_KIND_HELLO ||
        hdr->message_bytes != SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES)
        {
        resd_drop_cand(r, i);
        return;
    }
    if (r->cand_bytes[i] >= SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES)
        resd_adopt_cand(r, i);
}

static inline void resd_read_candidate(SparkModelResidentdRuntime *r)
{
    resd_read_cand_slot(r, 0u);
}

static inline void resd_read_extra_cand(SparkModelResidentdRuntime *r, uint32_t s)
{
    resd_read_cand_slot(r, s + 1u);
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
    if (!status)
        status = resd_queue_raw_locked(runtime, &result, sizeof(result));
    if (route && !submit_status && !status)
        route->result_queued = 1u;
#ifdef DEBUG
    {
        static uint32_t submit_result_trace;
        if (submit_result_trace < 12u) {
            uint32_t queued_val = route ? route->result_queued : 2u;
            submit_result_trace++;
            fprintf(stderr,
                "SUBMIT-RESULT-TRACE id=%" PRIu64 " status=%" PRId32 " queued=%u output_count=%u fd=%" PRId32 "\n",
                submission_id, submit_status, queued_val,
                runtime->client.output_count, runtime->client.fd);
        }
    }
#endif
    return status;
}

static uint32_t resd_identity_present(const SparkModelServingCacheIdentity *identity)
{
    uint32_t index = 0u, present = 0u;
    for (index = 0u; index < sizeof(identity->sha256); index++) {
        present |= identity->sha256[index];
    }
    return present ? 1u : 0u;
}

static void resd_log_submission_rows(
    const char *tag, const SparkModelServingSubmission *submission)
{
    if (!submission->row_lane_indices || !submission->row_positions ||
        !submission->row_sequence_ids)
        return;
    for (uint32_t index = 0u; index < submission->row_count &&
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
    fprintf(stderr,
        "%s id=%" PRIu64 " kind=%u status=%s lanes=%u/%u rows=%u tokens_per_sequence=%u position=%" PRIu64 "\n",
        tag, submission->submission_id, submission->work_kind, SparkStatusToString(status),
        submission->active_sequence_count, submission->lane_count, submission->row_count,
        submission->tokens_per_sequence, submission->sequence_position);
    for (uint32_t index = 0u; submission->lanes && index < submission->lane_count &&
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
    if (!status || status == SPARK_STATUS_BUSY)
        return 1u;
    return (status == SPARK_STATUS_PENDING || status == SPARK_STATUS_DUPLICATE) ? 1u : 0u;
}

static SparkStatus resd_admit_submission(
    SparkModelResidentdRuntime *runtime,
    const SparkModelServingSubmission *submission)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    SparkStatus status = SPARK_STATUS_OK;
    if (!cl_->hello_complete || cl_->pending_client_reset)
        status = SPARK_STATUS_BUSY;
    if (!status)
        status = SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(
            runtime->adapter_library.adapter_interface.descriptor,
            &runtime->runtime_limits, submission);
    if (!status && submission->submission_id <= cl_->last_submission_id)
        status = submission->submission_id == cl_->last_submission_id ?
            SPARK_STATUS_DUPLICATE : SPARK_STATUS_INVALID_ARGUMENT;
    if (status ) {
        fprintf(stderr,
            "ADMIT9-RESIDENTD submission=%" PRIu64 " status=%u last_submission=%" PRIu64 "\n",
            submission->submission_id, status, cl_->last_submission_id);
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
    SparkStatus status = res_st  ? res_st : bind_status;
    if (!route)
        return status;
    pthread_mutex_lock(&runtime->mutex);
    if (!res_st) {
        SparkStatus cl = resd_deactivate_locked(runtime, route);
        if (cl )
            status = cl;
    } else {
        route->prepared_cache = 1u;
        resd_fail_route_locked(route, status, 0u);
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
    if (status )
        return status;
    pthread_mutex_lock(&runtime->mutex);
    route = resd_reserve_route(runtime, submission, wire->header.message_id);
    pthread_mutex_unlock(&runtime->mutex);
    if (!route)
        return resd_abort_unbound_sub(runtime, 0, submission, SPARK_STATUS_BUSY);
    {
        ResdRouteMsg rmsg = {message, message_bytes, 1u};
        if (submission->deadline_time_ns)
            submission->deadline_time_ns += SparkMonotonicNs() - decoded_ns;
        status = resd_bind_route(runtime, route, &rmsg, submission);
    }
    if (!status) {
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
    SparkStatus res_st = SPARK_STATUS_OK, clean_st = SPARK_STATUS_OK;
    if (route->prepared_cache)
        res_st = SparkModelServingAdapterResolvePrefetch(
            &runtime->adapter_library.adapter_interface, runtime->adapter_state,
            &route->submission, SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
    pthread_mutex_lock(&runtime->mutex);
    if (!res_st) {
        clean_st = resd_deactivate_locked(runtime, route);
    } else {
        resd_fail_route_locked(route, queue_status, 0u);
        clean_st = res_st;
    }
    pthread_mutex_unlock(&runtime->mutex);
    return clean_st  ? clean_st : queue_status;
}

static void resd_report_submit_reject(
    const SparkModelResidentdRuntime *runtime,
    const SparkModelServingSubmission *submission,
    uint32_t decoded,
    SparkStatus status)
{
    fprintf(stderr,
        "model_residentd submission_rejected status=%u id=%" PRIu64 " kind=%u rows=%u lanes=%u last_id=%" PRIu64 "\n",
        status, submission->submission_id, submission->work_kind,
        submission->row_count, submission->active_sequence_count,
        runtime->client.last_submission_id);
    if (decoded && resd_is_transient_reject(status) == 0u)
        resd_log_submission("SUBMISSION-REJECTED", submission, status);
}

static SparkStatus resd_record_submit_reply(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentIpcSubmit *wire,
    uint64_t sub_id,
    uint32_t decoded,
    SparkStatus status)
{
    SparkModelResidentdRoute *route = 0;
    pthread_mutex_lock(&runtime->mutex);
    route = decoded ? resd_find_route(runtime, sub_id) : 0;
    SparkStatus queue_status =
        resd_queue_submit_res(
        runtime, wire->header.message_id, wire->submission_id, status,
        !status ? route : 0);
    if (!queue_status && route &&
        route->state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED)
        route->failure_delivered = 1u;
    if (!queue_status && !status) {
        runtime->client.last_submission_id = sub_id;
        if (sub_id > runtime->submission_id_floor)
            runtime->submission_id_floor = sub_id;
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (queue_status  && route && !status)
        return resd_rollback_queue_err(runtime, route, queue_status);
    return queue_status;
}

static SparkStatus resd_process_submission(
    SparkModelResidentdRuntime *runtime, const void *message, uint32_t message_bytes)
{
    const SparkModelResidentIpcSubmit *wire = message;
    SparkModelServingSubmission submission;
    SparkStatus status = SparkModelResidentIpcDecodeSubmission(message, message_bytes, &submission);
    uint32_t decoded = !status ? 1u : 0u;
    if (!status) {
        status = resd_admit_submission(runtime, &submission);
    } else {
        fprintf(stderr,
            "ADMIT9-RESIDENTD submission=%" PRIu64 " status=%u last_submission=%" PRIu64 "\n",
            submission.submission_id, status, runtime->client.last_submission_id);
    }
    if (!status)
        status = resd_bind_new_submission(runtime, wire, message, message_bytes, &submission);
    if (status )
        resd_report_submit_reject(runtime, &submission, decoded, status);
    SPARK_RETURN(resd_record_submit_reply(
        runtime, wire, submission.submission_id, decoded, status));
}

#endif
