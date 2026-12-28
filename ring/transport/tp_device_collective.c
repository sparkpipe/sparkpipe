#include "tp_device_collective_rounds.h"

const SparkTpMeshLaunchers *SparkTpMeshLaunchersRegistered;
_Atomic uint32_t g_tp_reg_lock;
SparkTpDeviceCollectiveImplementation *g_tp_reg_owners;
_Atomic uint64_t g_tp_slot_mask;
SparkTpDeviceCollectiveImplementation g_tp_slots[SPARK_TP_COLLECTIVE_POOL_CAP];

void SparkTpRegLaunchers(const SparkTpMeshLaunchers *l)
{
    if (l == 0 || l->abi_version != SPARK_TP_MESH_LAUNCHERS_ABI_VERSION)
        return;
    if (l->descriptor_bytes != (uint32_t)sizeof(*l) || l->copy_down == 0 || l->publish == 0)
        return;
    if (l->tree == 0 || l->hardware_prepare == 0 || l->hardware == 0)
        return;
    if (l->seq_pad == 0 || l->guard == 0 || l->wait == 0 || l->round_loop == 0)
        return;
    SparkTpMeshLaunchersRegistered = l;
}

#undef SparkTpDeviceCollectiveRegisterLaunchers
void SparkTpDeviceCollectiveRegisterLaunchers(const SparkTpMeshLaunchers *l)
    __attribute__((alias("SparkTpRegLaunchers")));
#define SparkTpDeviceCollectiveRegisterLaunchers SparkTpRegLaunchers

SparkStatus SparkTpApplyTopo(
    const SparkTpDeviceCollectiveTopology *topology,
    SparkTpDeviceCollectiveConfig *config)
{
    if (topology == 0 || config == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    config->tp_degree = topology->rank_count;
    config->wait_mode = topology->wait_mode;
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpSliceTopo(
    const SparkTpDeviceCollectiveTopology *src,
    uint32_t first_rank,
    uint32_t rank_count,
    SparkTpDeviceCollectiveTopology *dst)
{
    SparkTpDeviceCollectiveTopology sliced;
    if (src == 0 || dst == 0 || rank_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (src->rank_count > SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE || first_rank >= src->rank_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (rank_count > src->rank_count - first_rank || src->rail_count > SPARK_TP_DEVICE_COLLECTIVE_MAX_RAIL_COUNT)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (src->abi_version != SPARK_TP_DEVICE_COLLECTIVE_TOPOLOGY_ABI_VERSION ||
        src->descriptor_bytes != SPARK_TP_DEVICE_COLLECTIVE_TOPOLOGY_BYTES)
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    sliced = *src;
    sliced.rank_count = rank_count;
    memset(sliced.rank_hosts, 0, sizeof(sliced.rank_hosts));
    memset(sliced.rail_rank_hosts, 0, sizeof(sliced.rail_rank_hosts));
    memset(sliced.session_ports, 0, sizeof(sliced.session_ports));
    for (uint32_t r = 0u; r < rank_count; r++) {
        memcpy(sliced.rank_hosts[r], src->rank_hosts[first_rank + r], sizeof(sliced.rank_hosts[r]));
        for (uint32_t rail = 0u; rail < src->rail_count; rail++)
            memcpy(sliced.rail_rank_hosts[rail][r], src->rail_rank_hosts[rail][first_rank + r],
                sizeof(sliced.rail_rank_hosts[rail][r]));
        for (uint32_t peer = 0u; peer < rank_count; peer++)
            sliced.session_ports[r][peer] = src->session_ports[first_rank + r][first_rank + peer];
    }
    *dst = sliced;
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpMeshTopo(
    uint32_t rank,
    uint32_t degree,
    const uint32_t *mesh_ranks,
    SparkWeightdMeshTopology *topology)
{
    uint32_t seen = 0u;
    if (topology == 0 || mesh_ranks == 0 || degree == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (degree > SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE || rank >= degree)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(topology, 0, sizeof(*topology));
    topology->rank_count = degree;
    topology->local_rank = rank;
    for (uint32_t i = 0u; i < degree; i++) {
        uint32_t physical = mesh_ranks[i];
        if (physical >= SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE ||
            (seen & (uint32_t)(UINT64_C(1) << physical)) != 0u)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        seen |= (uint32_t)(UINT64_C(1) << physical);
        topology->physical_ranks[i] = physical;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpEndChain(SparkTpDeviceCollective *collective, SparkDeviceQueue *stream)
{
    SparkTpDeviceCollectiveImplementation *imp;
    SparkStatus status;
    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->active_stream_valid == 0u)
        return SPARK_STATUS_OK;
    if (imp->active_stream != stream)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    status = tp_stream_terminal(stream);
    if (status != SPARK_STATUS_OK)
        return status;
    imp->active_stream = 0;
    imp->seed_stream = 0;
    imp->active_stream_valid = 0u;
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpChainQueue(SparkTpDeviceCollective *collective, uint64_t request_id, void *queue)
{
    SparkTpDeviceCollectiveImplementation *imp;
    SparkStatus status;
    uint64_t epoch;

    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (request_id > SPARK_TP_DEVICE_COLLECTIVE_REQUEST_ID_MAX)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (imp->mesh_buffer == 0 || imp->capture_armed != 0u)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    epoch = tp_wave_epoch(imp, request_id);
    if (epoch < imp->chain_epoch)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    status = imp->active_stream_valid != 0u ? tp_stream_terminal(imp->active_stream) : SPARK_STATUS_OK;
    if (status == SPARK_STATUS_OK && imp->hardware_wait != 0u)
        status = tp_prepare_hw(imp);
    if (status == SPARK_STATUS_OK)
        status = tp_begin_activity(imp);
    if (status == SPARK_STATUS_OK)
        status = tp_ensure_cells(imp);
    if (status != SPARK_STATUS_OK)
        return status;
    if (epoch != imp->chain_epoch) {
        status = tp_seed_epoch(imp, epoch, queue);
        if (status != SPARK_STATUS_OK)
            return status;
    }
    imp->chain_key = (epoch << SPARK_TP_DEVICE_COLLECTIVE_CHAIN_ID_BITS) |
        (request_id & SPARK_TP_DEVICE_COLLECTIVE_CHAIN_ID_MASK);
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpChainKey(SparkTpDeviceCollective *collective, uint64_t request_id)
{
    return SparkTpChainQueue(collective, request_id, 0);
}

SparkStatus SparkTpDeviceCollectiveCreate(
    const SparkTpDeviceCollectiveConfig *cfg,
    SparkTpDeviceCollective *out)
{
    SparkTpDeviceCollectiveImplementation *imp;
    SparkStatus st;

    if (cfg == 0 || out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(out, 0, sizeof(*out));
    st = tp_validate_create_cfg(cfg);
    if (st != SPARK_STATUS_OK)
        return st;
    out->abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
    out->backend_kind = cfg->backend_kind;
    out->tp_degree = cfg->tp_degree;
    out->tp_rank = cfg->tp_rank;
    out->local_hidden_dimension = cfg->local_hidden_dimension;
    out->max_active_sequence_count = cfg->max_active_sequence_count;
    out->credit_count = 1u;
    out->operation_timeout_milli = cfg->operation_timeout_milli;
    out->memory_mode = SPARK_TP_DEVICE_COLLECTIVE_MEMORY_MODE_MAPPED_HOST;
    imp = tp_collective_create_state();
    if (imp == 0)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    imp->hardware_wait = cfg->wait_mode == SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE ? 1u : 0u;
    imp->tp_rank = cfg->tp_rank;
    imp->tp_degree = cfg->tp_degree;
    imp->local_hidden_dimension = cfg->local_hidden_dimension;
    imp->slot_bytes = SPARK_WEIGHTD_MESH_SLOT_BYTES;
    imp->round_timeout_ns = (uint64_t)cfg->operation_timeout_milli * UINT64_C(1000000);
    imp->combine_bf16 = cfg->combine_bf16_function;
    imp->combine_u64_max = cfg->combine_u64_max_function;
    imp->combine_fused_bf16 = cfg->combine_fused_bf16_function;
    imp->combine_gather_bf16 = cfg->combine_gather_bf16_function;
    imp->combine_context = cfg->combine_context;
    imp->max_active_sequence_count = cfg->max_active_sequence_count;
    if (SparkWeightdClientConnect(cfg->weightd_socket_path, &imp->client, 0) != SPARK_STATUS_OK) {
        tp_collective_destroy_state(imp);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    out->implementation = imp;
    st = tp_acquire_lane(cfg, imp);
    if (st != SPARK_STATUS_OK) {
        SparkTpDeviceCollectiveDestroy(out);
        return st;
    }
    if (tp_comp_init(imp) != 0 || pthread_create(&imp->completion_thread, 0, tp_comp_worker, imp) != 0) {
        SparkTpDeviceCollectiveDestroy(out);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    imp->completion_thread_live = 1u;
    return SPARK_STATUS_OK;
}

void SparkTpDeviceCollectiveDestroy(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;

    if (collective == 0 || collective->implementation == 0)
        return;
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->seed_stream != 0) {
        (void)SparkGpuStreamSynchronize(imp->seed_stream);
        imp->seed_stream = 0;
    }
    if (imp->active_stream_valid != 0u) {
        if (imp->active_stream != 0)
            (void)SparkGpuStreamSynchronize(imp->active_stream);
        imp->active_stream = 0;
        imp->active_stream_valid = 0u;
    }
    if (tp_end_activity(imp) != SPARK_STATUS_OK) {
        fprintf(stderr, "COLLECTIVE-DESTROY-ACTIVITY-WARN rank=%u gen=%" PRIu64 "\n",
            imp->tp_rank, imp->mesh_activity_generation);
        imp->mesh_activity_active = 0u;
    }
    tp_comp_stop_join(imp);
    tp_release_region(imp);
    if (imp->lane_client != 0 &&
        SparkWeightdClientLaneUnbind(imp->lane_client, imp->mesh_band_index) != SPARK_STATUS_OK) {
        fprintf(stderr, "COLLECTIVE-DESTROY-LANE-WARN rank=%u band=%u\n",
            imp->tp_rank, imp->mesh_band_index);
    }
    imp->lane_client = 0;
    tp_destroy_gpu_buffers(imp);
    tp_destroy_mappings(imp);
    if (imp->client != 0) {
        SparkWeightdClientClose(imp->client);
        imp->client = 0;
    }
    tp_collective_destroy_state(imp);
    collective->implementation = 0;
}

SparkStatus SparkTpSubmitBf16(
    SparkTpDeviceCollective *collective,
    const SparkTpDeviceCollectiveSubmission *submission)
{
    return tp_submit_internal(collective, submission, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16);
}

static uint32_t tp_can_split_stage(
    const SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    uint32_t op)
{
    uint64_t elements = (uint64_t)sub->active_sequence_count * tp_row_elems(imp, sub);
    if (imp->capture_armed == 0u || imp->hardware_wait == 0u || imp->mesh_device == 0)
        return 0u;
    if (tp_host_round(imp, sub, op) != 0u)
        return 0u;
    if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER)
        elements *= imp->tp_degree;
    return SparkTpMeshDirectStaged(
        imp->slot_bytes, SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,
        imp->tp_degree, elements, op, 1u, 1u, imp->slice_routes);
}

SparkStatus SparkTpDeviceCollectiveBegin(
    SparkTpDeviceCollective *collective,
    const SparkTpDeviceCollectiveSubmission *submission,
    uint32_t operation_kind)
{
    SparkTpDeviceCollectiveImplementation *imp;
    SparkStatus status = tp_validate_submission(collective, submission);
    if (status != SPARK_STATUS_OK)
        return status;
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->split_state != 0u || operation_kind > SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp->split_submission = *submission;
    imp->split_operation = operation_kind;
    imp->split_state = 2u;
    if (tp_can_split_stage(imp, submission, operation_kind) == 0u)
        return SPARK_STATUS_OK;
    status = tp_round_admit(imp, &imp->split_submission, operation_kind);
    if (status == SPARK_STATUS_OK)
        status = tp_run_device_rounds(imp, &imp->split_submission, operation_kind, 1u, SPARK_TP_MESH_STAGE_PUBLISH);
    imp->split_state = status == SPARK_STATUS_OK ? 1u : 0u;
    return status;
}

uint32_t SparkTpCanScatter(const SparkTpDeviceCollective *collective)
{
    if (collective == 0 || collective->implementation == 0)
        return 0u;
    return tp_scatter_ready((const SparkTpDeviceCollectiveImplementation *)collective->implementation);
}

uint32_t SparkTpCanPairSum(const SparkTpDeviceCollective *collective, uint32_t rows, uint32_t row_elements)
{
    const SparkTpDeviceCollectiveImplementation *imp;
    if (collective == 0 || collective->implementation == 0 || rows == 0u)
        return 0u;
    if (rows > collective->max_active_sequence_count || row_elements > collective->local_hidden_dimension)
        return 0u;
    imp = (const SparkTpDeviceCollectiveImplementation *)collective->implementation;
    return tp_pair_sum_fits(imp, (uint64_t)rows * (row_elements != 0u ? row_elements : imp->local_hidden_dimension));
}

uint32_t SparkTpDeviceCollectivePublished(const SparkTpDeviceCollective *collective)
{
    if (collective == 0 || collective->implementation == 0)
        return 0u;
    return ((const SparkTpDeviceCollectiveImplementation *)collective->implementation)->split_state == 1u ? 1u : 0u;
}

SparkStatus SparkTpDeviceCollectiveFinish(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint32_t state;
    SparkStatus status;
    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    state = imp->split_state;
    imp->split_state = 0u;
    if (state == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (state == 2u)
        return tp_submit_internal(collective, &imp->split_submission, imp->split_operation);
    status = tp_run_device_rounds(
        imp, &imp->split_submission, imp->split_operation, 1u, SPARK_TP_MESH_STAGE_COMPLETE);
    if (status == SPARK_STATUS_OK && imp->chain_key != UINT64_C(0))
        imp->round_index++;
    imp->round_count++;
    return status;
}

SparkStatus SparkTpDeviceCollectiveEnqueue(
    SparkTpDeviceCollective *collective,
    const SparkTpDeviceCollectiveSubmission *submission,
    uint32_t operation_kind)
{
    return tp_submit_internal(collective, submission, operation_kind);
}

SparkStatus SparkTpEnqueueRounds(
    SparkTpDeviceCollective *collective,
    const SparkTpDeviceCollectiveSubmission *submission,
    uint32_t round_count)
{
    SparkTpDeviceCollectiveImplementation *imp;
    SparkStatus status = tp_validate_submission(collective, submission);
    if (status != SPARK_STATUS_OK)
        return status;
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    SparkTpDeviceCollectiveSubmission copy = *submission;
    if (tp_comp_reserve(imp) == 0u)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    status = tp_enqueue_rounds_body(collective, &copy, round_count);
    if (status == SPARK_STATUS_OK)
        tp_comp_publish(imp, &copy, SPARK_STATUS_OK);
    else
        tp_comp_unreserve(imp);
    return status;
}

uint64_t SparkTpRoundsDone(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t rounds_done = UINT64_C(0);
    if (collective == 0 || collective->implementation == 0)
        return UINT64_C(0);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->round_control == 0)
        return UINT64_C(0);
    if (SparkGpuMemcpy(
            &rounds_done,
            (uint8_t *)imp->round_control + SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUNDS_DONE * sizeof(uint64_t),
            sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0)
        return UINT64_C(0);
    return rounds_done;
}

SparkStatus SparkTpAttachMesh(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;
    SparkStatus status;
    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->mesh_buffer != 0 || imp->owned_mesh_mapping != 0)
        SPARK_FAIL(SPARK_STATUS_DUPLICATE);
    status = SparkWeightdClientMeshMap(imp->client, &imp->owned_mesh_mapping, imp->round_timeout_ns);
    if (status != SPARK_STATUS_OK)
        return status;
    return SparkTpPrepRecv(collective, imp->owned_mesh_mapping);
}

static SparkStatus tp_register_recv_locked(
    SparkTpDeviceCollectiveImplementation *imp,
    void *receive_device)
{
    SparkTpDeviceCollectiveImplementation *owner = g_tp_reg_owners;
    int32_t result = 0;

    while (owner != 0 && owner->mesh_buffer != receive_device)
        owner = owner->registration_next;
    if (owner != 0) {
        imp->mesh_registered = owner->mesh_registered;
    } else {
        result = SparkGpuHostRegister(
            receive_device, (size_t)SPARK_WEIGHTD_MESH_REGION_BYTES,
            SPARK_GPU_HOST_REGISTER_PORTABLE | SPARK_GPU_HOST_REGISTER_MAPPED);
        imp->mesh_registered = result == 0 ? 1u : 0u;
    }
    if (result == 1 && tp_pageable_coherent() != 0u)
        result = 0;
    if (result != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    imp->mesh_buffer = (uint8_t *)receive_device;
    imp->registration_next = g_tp_reg_owners;
    g_tp_reg_owners = imp;
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpPrepRecv(SparkTpDeviceCollective *collective, void *receive_device)
{
    SparkTpDeviceCollectiveImplementation *imp;
    SparkStatus st;

    if (collective == 0 || collective->implementation == 0 || receive_device == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (atomic_load_explicit(&imp->completion_stop, memory_order_acquire) != 0u)
        return SPARK_STATUS_BUSY;
    tp_reg_lock_acquire();
    if (imp->mesh_buffer != 0) {
        st = imp->mesh_buffer == receive_device ? SPARK_STATUS_OK : SPARK_STATUS_UNSUPPORTED;
        tp_reg_lock_release();
        return st == SPARK_STATUS_OK ? tp_prepare_hw(imp) : st;
    }
    st = tp_register_recv_locked(imp, receive_device);
    tp_reg_lock_release();
    if (st != SPARK_STATUS_OK)
        return st;
    tp_clear_band_tails(imp);
    return tp_prepare_hw(imp);
}

SparkStatus SparkTpDeviceCollectiveReady(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;
    SparkStatus st = SPARK_STATUS_OK;
    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->mesh_buffer == 0) {
        st = imp->owned_mesh_mapping == 0
            ? SparkTpAttachMesh(collective)
            : SparkTpPrepRecv(collective, imp->owned_mesh_mapping);
    } else if (imp->hardware_wait != 0u && (imp->mesh_device == 0 || imp->staging_device == 0)) {
        st = tp_prepare_hw(imp);
    }
    if (st == SPARK_STATUS_OK)
        st = tp_ensure_cells(imp);
    if (st == SPARK_STATUS_OK)
        st = tp_ensure_f32_scratch(imp, UINT64_C(2) * imp->slot_bytes);
    return st;
}

SparkStatus SparkTpArmCapture(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t zero = 0u;
    SparkStatus st;

    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->mesh_buffer == 0)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    st = tp_begin_activity(imp);
    if (st == SPARK_STATUS_OK)
        st = tp_ensure_cells(imp);
    if (st != SPARK_STATUS_OK)
        return st;
    if (imp->active_stream_valid != 0u && SparkGpuStreamSynchronize(imp->active_stream) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (SparkGpuMemcpy(imp->error_word, &zero, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != 0 ||
        SparkGpuMemcpy(imp->diag_word, &zero, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (imp->f32_scratch == 0 && imp->slot_bytes != 0u) {
        st = tp_ensure_f32_scratch(imp, UINT64_C(2) * imp->slot_bytes);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    imp->capture_rounds = 0u;
    imp->capture_parity = (uint32_t)(imp->cell_mirror & (uint64_t)(SPARK_WEIGHTD_MESH_SLOTS_PER_RANK - 1u));
    imp->capture_armed = 1u;
    imp->pair_only_streak = 0u;
    imp->stats_cached = 0u;
    imp->settle_queued = 0u;
    memset(imp->path_logged, 0, sizeof(imp->path_logged));
    return SPARK_STATUS_OK;
}

static SparkStatus tp_read_seq_cell(
    SparkTpDeviceCollectiveImplementation *imp,
    SparkDeviceQueue *stream,
    uint64_t *cell_out)
{
    if (imp->arrival_ring != 0 && stream != 0 &&
        SparkGpuMemsetAsync(imp->arrival_ring, 0, 256u * sizeof(uint64_t), stream) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (stream != 0) {
        if (SparkGpuMemcpyAsync(
                cell_out, imp->seq_cell, sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != 0 ||
            SparkGpuStreamSynchronize(stream) != 0)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        return SPARK_STATUS_OK;
    }
    if (SparkGpuMemcpy(cell_out, imp->seq_cell, sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpPreLaunch(SparkTpDeviceCollective *collective, SparkDeviceQueue *stream)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t cell = UINT64_C(0);
    SparkStatus st;

    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->seq_cell == 0)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    st = tp_use_stream(imp, stream);
    if (st != SPARK_STATUS_OK)
        return st;
    imp->stats_cached = 0u;
    imp->settle_queued = 0u;
    if (imp->hardware_wait != 0u)
        return imp->mesh_device != 0 ? SPARK_STATUS_OK : SPARK_STATUS_UNSUPPORTED;
    st = tp_read_seq_cell(imp, stream, &cell);
    if (st != SPARK_STATUS_OK)
        return st;
    uint64_t mask = (uint64_t)(SPARK_WEIGHTD_MESH_SLOTS_PER_RANK - 1u);
    uint64_t pads = ((uint64_t)imp->capture_parity + SPARK_WEIGHTD_MESH_SLOTS_PER_RANK - (cell & mask)) & mask;
    for (uint64_t pad = UINT64_C(0); pad < pads; pad++) {
        if (SparkTpMeshLaunchersRegistered->seq_pad(stream, imp->seq_cell) != 0)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    imp->capture_rounds = 0u;
    imp->cell_mirror = cell + pads;
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpCancelSeed(SparkTpDeviceCollective *collective, SparkDeviceQueue *stream)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t *seed;
    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (atomic_load_explicit(&imp->completion_stop, memory_order_acquire) != 0u)
        return SPARK_STATUS_BUSY;
    if (imp->cancel_expected == 0)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    uint64_t cur = imp->mesh_buffer != 0
        ? tp_cancel_read(tp_cancel_cell(imp, tp_band_idx(imp)))
        : imp->cancel_seen;
    imp->cancel_seen = cur;
    if (imp->cancel_expected_seeded != 0u && imp->cancel_expected_value == cur)
        return SPARK_STATUS_OK;
    seed = (uint64_t *)(uintptr_t)(imp->published_host_cell +
        SPARK_TP_MESH_ROUND_CONTROL_WORDS + SPARK_TP_MESH_ROUND_CONTROL_WORD_CANCEL_EXPECTED);
    *seed = cur;
    if (SparkGpuMemcpyAsync(imp->cancel_expected, seed, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    imp->cancel_expected_seeded = 1u;
    imp->cancel_expected_value = cur;
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpDisarmCapture(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t cell = 0u;
    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    imp->capture_armed = 0u;
    if (imp->seq_cell != 0) {
        if (SparkGpuMemcpy(&cell, imp->seq_cell, sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0 ||
            SparkGpuMemcpy(
                &imp->publish_ack_prev, imp->round_seq_device,
                sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        imp->cell_mirror = cell;
        imp->capture_rounds = 0u;
        if (cell != UINT64_C(0))
            imp->round_seq = cell;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpSettleBegin(SparkTpDeviceCollective *collective, void *queue)
{
    SparkTpDeviceCollectiveImplementation *imp;
    if (collective == 0 || collective->implementation == 0 || queue == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    imp->capture_armed = 0u;
    if (imp->seq_cell == 0) {
        imp->settle_queued = 0u;
        return SPARK_STATUS_OK;
    }
    if (SparkGpuMemcpyAsync(
            (void *)imp->published_host_cell, imp->round_control,
            SPARK_TP_MESH_ROUND_CONTROL_BYTES, SPARK_GPU_COPY_DEVICE_TO_HOST, queue) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    imp->settle_queued = 1u;
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpSettleFinish(SparkTpDeviceCollective *collective, uint64_t *error_out)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t cell;
    if (error_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *error_out = UINT64_C(0);
    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    imp->capture_armed = 0u;
    if (imp->seq_cell == 0)
        return SPARK_STATUS_OK;
    if (imp->settle_queued == 0u) {
        *error_out = UINT64_C(1);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    imp->settle_queued = 0u;
    tp_report_records(imp, imp->published_host_cell);
    memcpy(&imp->round_control_host, (const void *)imp->published_host_cell, sizeof(imp->round_control_host));
    cell = imp->round_control_host.seq;
    imp->publish_ack_prev = imp->round_control_host.round_seq;
    imp->cell_mirror = cell;
    imp->capture_rounds = 0u;
    if (cell != UINT64_C(0))
        imp->round_seq = cell;
    imp->stats_cached = 1u;
    *error_out = imp->round_control_host.error_word;
    return SPARK_STATUS_OK;
}

SparkStatus SparkTpGraphSettle(
    SparkTpDeviceCollective *collective,
    SparkDeviceQueue *stream,
    uint64_t *error_out)
{
    SparkStatus status;
    SparkTpDeviceCollectiveImplementation *imp;
    if (error_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *error_out = UINT64_C(0);
    status = SparkTpSettleBegin(collective, stream);
    if (status != SPARK_STATUS_OK) {
        if (status != SPARK_STATUS_INVALID_ARGUMENT)
            *error_out = UINT64_C(1);
        return status;
    }
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->seq_cell == 0)
        return SPARK_STATUS_OK;
    if (SparkGpuStreamSynchronize(stream) != 0) {
        imp->settle_queued = 0u;
        *error_out = UINT64_C(1);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SparkTpSettleFinish(collective, error_out);
}

uint64_t SparkTpChainEpoch(const SparkTpDeviceCollective *collective)
{
    if (collective == 0 || collective->implementation == 0)
        return UINT64_C(0);
    return ((const SparkTpDeviceCollectiveImplementation *)collective->implementation)->chain_epoch;
}

uint64_t SparkTpRoundIndex(SparkTpDeviceCollective *collective)
{
    if (collective == 0 || collective->implementation == 0)
        return UINT64_C(0);
    return ((const SparkTpDeviceCollectiveImplementation *)collective->implementation)->round_index;
}

SparkStatus SparkTpSetTimeout(
    SparkTpDeviceCollective *collective,
    uint32_t timeout_milli,
    uint32_t *previous_milli)
{
    SparkTpDeviceCollectiveImplementation *imp;
    if (collective == 0 || collective->implementation == 0 || timeout_milli == 0u || previous_milli == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    *previous_milli = collective->operation_timeout_milli;
    collective->operation_timeout_milli = timeout_milli;
    imp->round_timeout_ns = (uint64_t)timeout_milli * UINT64_C(1000000);
    return SPARK_STATUS_OK;
}

void SparkTpSendCancel(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;
    if (collective == 0 || collective->implementation == 0)
        return;
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->mesh_buffer == 0)
        return;
    uint32_t band = tp_band_idx(imp);
    uint64_t cancel_off = tp_cancel_cell_off(band);
    volatile uint64_t *cancel_cell = (volatile uint64_t *)(imp->mesh_buffer + cancel_off);
    uint64_t next_epoch =
        atomic_fetch_add_explicit(&imp->cancel_epoch, UINT64_C(1), memory_order_acq_rel) + UINT64_C(1);
    uint64_t val = next_epoch | ((uint64_t)imp->tp_rank << 56u);
    __atomic_store_n(cancel_cell, val, __ATOMIC_RELEASE);
    (void)SparkWeightdClientMeshBroadcast(
        imp->client, imp->physical_peer_mask, cancel_off, cancel_off, 8u,
        UINT64_C(0), UINT64_C(0), imp->round_timeout_ns);
}

uint64_t SparkTpGraphProgress(SparkTpDeviceCollective *collective, uint64_t *cell_out)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t round = UINT64_C(0);
    if (cell_out != 0)
        *cell_out = UINT64_C(0);
    if (collective == 0 || collective->implementation == 0)
        return UINT64_C(0);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->round_seq_device == 0 || imp->seq_cell == 0)
        return UINT64_C(0);
    if (SparkGpuMemcpy(&round, imp->round_seq_device, sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0)
        return UINT64_C(0);
    if (cell_out != 0 && SparkGpuMemcpy(cell_out, imp->seq_cell, sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0)
        *cell_out = UINT64_C(0);
    return round;
}

uint64_t SparkTpStuckDump(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t seq = UINT64_C(0);
    if (collective == 0 || collective->implementation == 0)
        return UINT64_C(0);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->round_seq_device == 0 || imp->mesh_buffer == 0)
        return UINT64_C(0);
    if (SparkGpuMemcpy(&seq, imp->round_seq_device, sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0)
        return UINT64_C(0);
    uint64_t low = seq & UINT64_C(0xffffffff);
    uint64_t base_low = low > UINT64_C(0) ? low - UINT64_C(1) : UINT64_C(0);
    uint64_t parity = base_low & (uint64_t)(SPARK_WEIGHTD_MESH_SLOTS_PER_RANK - 1u);
    uint32_t band = tp_band_idx(imp);
    volatile uint64_t *entry = (volatile uint64_t *)(
        imp->mesh_buffer + SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band, imp->tp_rank));
    fprintf(stderr,
        "STUCK-TAILS rank=%u seq=%" PRIu64 " parity=%" PRIu64 " doorbell=(%" PRIu64 ",%" PRIu64 ",%" PRIu64 ")\n",
        imp->tp_rank, seq, parity, (uint64_t)entry[0], (uint64_t)entry[1], (uint64_t)entry[2]);
    return seq;
}

SparkStatus SparkTpArrivalDump(SparkTpDeviceCollective *collective, uint32_t rank)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t ring[256u];
    uint64_t prev = UINT64_C(0);
    uint32_t printed = 0u;

    if (collective == 0 || collective->implementation == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->arrival_ring == 0)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    if (SparkGpuMemcpy(ring, imp->arrival_ring, sizeof(ring), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    for (uint32_t i = 0u; i < 256u && printed < 96u; i++) {
        if (ring[i] == UINT64_C(0))
            continue;
        if (prev != UINT64_C(0) && ring[i] >= prev) {
            fprintf(stderr,
                "COLLECTIVE-WAIT-END rank=%u slot_idx=%u elapsed_us=%" PRIu64 " gpu_ns=%" PRIu64 "\n",
                rank, i, (ring[i] - prev) / UINT64_C(1000), ring[i]);
        }
        prev = ring[i];
        printed++;
    }
    return SPARK_STATUS_OK;
}

static uint64_t tp_read_ctrl_word(
    SparkTpDeviceCollective *collective,
    uint32_t is_error,
    uint64_t fail_value)
{
    SparkTpDeviceCollectiveImplementation *imp;
    void *word_dev;
    uint64_t val = UINT64_C(0);
    if (collective == 0 || collective->implementation == 0)
        return UINT64_C(0);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    word_dev = is_error != 0u ? imp->error_word : imp->diag_word;
    if (word_dev == 0)
        return UINT64_C(0);
    return SparkGpuMemcpy(&val, word_dev, sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) == 0
        ? val
        : fail_value;
}

uint64_t SparkTpGraphDiag(SparkTpDeviceCollective *collective)
{
    return tp_read_ctrl_word(collective, 0u, UINT64_C(0));
}

uint64_t SparkTpGraphError(SparkTpDeviceCollective *collective)
{
    return tp_read_ctrl_word(collective, 1u, UINT64_C(1));
}

void SparkTpClearError(SparkTpDeviceCollective *collective)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t zero = 0u;
    if (collective == 0 || collective->implementation == 0)
        return;
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->error_word != 0)
        (void)SparkGpuMemcpy(imp->error_word, &zero, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE);
}

SparkStatus SparkTpHwStats(
    SparkTpDeviceCollective *collective,
    SparkTpDeviceCollectiveHardwareTiming *timing_out)
{
    SparkTpDeviceCollectiveImplementation *imp;
    if (collective == 0 || collective->implementation == 0 || timing_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (imp->hardware_wait == 0u || imp->round_control == 0)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    if (imp->active_stream_valid != 0u) {
        SparkStatus st = tp_stream_terminal(imp->active_stream);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    if (imp->stats_cached != 0u) {
        timing_out->source_wait_ns = imp->round_control_host.source_wait_ns;
        timing_out->peer_wait_ns = imp->round_control_host.peer_wait_ns;
        timing_out->copy_ns = imp->round_control_host.copy_ns;
        timing_out->combine_ns = imp->round_control_host.combine_ns;
        timing_out->first_arrival_ns = imp->round_control_host.first_arrival_ns;
        memcpy(timing_out->peer_arrival_ns, imp->round_control_host.peer_arrival_ns,
            sizeof(timing_out->peer_arrival_ns));
        return SPARK_STATUS_OK;
    }
    uint8_t *ctrl = (uint8_t *)imp->round_control;
    if (SparkGpuMemcpy(
            timing_out, ctrl + SPARK_TP_MESH_ROUND_CONTROL_WORD_SOURCE_WAIT_NS * sizeof(uint64_t),
            4u * sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0 ||
        SparkGpuMemcpy(
            &timing_out->first_arrival_ns,
            ctrl + SPARK_TP_MESH_ROUND_CONTROL_WORD_FIRST_ARRIVAL_NS * sizeof(uint64_t),
            (1u + SPARK_TP_MESH_ROUND_CONTROL_PEERS) * sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return SPARK_STATUS_OK;
}

uint32_t SparkTpStreamOrdered(const SparkTpDeviceCollective *collective)
{
    const SparkTpDeviceCollectiveImplementation *imp;
    if (collective == 0 || collective->implementation == 0)
        return 0u;
    imp = (const SparkTpDeviceCollectiveImplementation *)collective->implementation;
    return imp->hardware_wait != 0u && imp->mesh_buffer != 0 ? 1u : 0u;
}

uint32_t SparkTpHasAllRoutes(const SparkTpDeviceCollective *collective)
{
    if (collective == 0 || collective->implementation == 0)
        return 0u;
    return ((const SparkTpDeviceCollectiveImplementation *)collective->implementation)->slice_routes;
}

SparkStatus SparkTpVerifyDeferred(SparkTpDeviceCollective *collective, SparkDeviceQueue *stream)
{
    SparkTpDeviceCollectiveImplementation *imp;
    uint64_t expected;
    SparkStatus status;
    if (collective == 0 || collective->implementation == 0 || stream == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    expected = imp->deferred_rounds;
    if (expected == 0u)
        return SPARK_STATUS_OK;
    imp->deferred_rounds = 0u;
    status = tp_read_control(imp, stream);
    if (status != SPARK_STATUS_OK)
        return status;
    if (imp->round_control_host.error_word == 0u && imp->round_control_host.rounds_done == expected) {
        imp->stats_cached = 1u;
        return SPARK_STATUS_OK;
    }
    SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

void SparkTpRoundStats(
    SparkTpDeviceCollective *collective,
    uint64_t *count_out,
    uint64_t *total_ns_out,
    uint32_t reset)
{
    SparkTpDeviceCollectiveImplementation *imp;
    if (collective == 0 || collective->implementation == 0)
        return;
    imp = (SparkTpDeviceCollectiveImplementation *)collective->implementation;
    if (count_out != 0)
        *count_out = imp->round_count;
    if (total_ns_out != 0)
        *total_ns_out = imp->round_ns_total;
    if (reset != 0u) {
        imp->round_count = 0u;
        imp->round_ns_total = 0u;
    }
}
