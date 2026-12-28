#ifndef SPARKPIPE_MODEL_RESIDENTD_INIT_H
#define SPARKPIPE_MODEL_RESIDENTD_INIT_H

#include "model_residentd_slots.h"

static SparkStatus resd_transport_contract(
    const char *mode,
    uint32_t *capabilities,
    const char **module_id,
    SparkModelResidentdMemoryMode *memory_mode)
{
    if (mode == 0 || capabilities == 0 || module_id == 0 || memory_mode == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (strcmp(mode, "host-rdma") != 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *capabilities = SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS;
    *module_id = SPARK_HIDDEN_TRANSPORT_SPARK_HOST_RDMA_VERBS_MODULE_ID;
    *memory_mode = SPARK_MODEL_RESIDENTD_MEMORY_MAPPED_HOST;
    return SPARK_STATUS_OK;
}

static int32_t resd_set_nonblocking(int32_t fd)
{
    int32_t flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
        return -1;
    }
    return 0;
}

static int32_t resd_set_cloexec(int32_t fd)
{
    int32_t fd_flags = fcntl(fd, F_GETFD, 0);
    if (fd_flags < 0 || fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC) != 0) {
        return -1;
    }
    return 0;
}

static SparkStatus resd_open_wake_pipe(SparkModelResidentdRuntime *runtime)
{
    int32_t fds[2];
    if (pipe(fds) != 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (resd_set_nonblocking(fds[0]) != 0 || resd_set_nonblocking(fds[1]) != 0) {
        close(fds[0]);
        close(fds[1]);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (resd_set_cloexec(fds[0]) != 0 || resd_set_cloexec(fds[1]) != 0) {
        close(fds[0]);
        close(fds[1]);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    runtime->wake_read_fd = fds[0];
    runtime->wake_write_fd = fds[1];
    return SPARK_STATUS_OK;
}

static SparkStatus resd_check_unix_parent(const char *socket_path)
{
    char parent_dir[256];
    struct stat dir_st;
    const char *slash = strrchr(socket_path, '/');
    if (slash == 0) {
        memcpy(parent_dir, ".", sizeof("."));
    } else if (slash == socket_path) {
        memcpy(parent_dir, "/", sizeof("/"));
    } else {
        size_t dir_len = (size_t)(slash - socket_path);
        if (dir_len >= sizeof(parent_dir)) {
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        memcpy(parent_dir, socket_path, dir_len);
        parent_dir[dir_len] = '\0';
    }
    if (lstat(parent_dir, &dir_st) != 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (!S_ISDIR(dir_st.st_mode) || S_ISLNK(dir_st.st_mode)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (dir_st.st_uid != geteuid() || (dir_st.st_mode & (mode_t)0077) != 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_unlink_stale_unix(const char *socket_path)
{
    struct stat existing;
    if (lstat(socket_path, &existing) == 0) {
        if (S_ISLNK(existing.st_mode) || !S_ISSOCK(existing.st_mode) ||
            existing.st_uid != geteuid()) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        if (unlink(socket_path) != 0) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
    } else if (errno != ENOENT) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_open_unix_listen(
    SparkModelResidentdRuntime *runtime, const char *socket_path)
{
    struct sockaddr_un address;
    SparkStatus status;
    int32_t fd = -1;
    if (socket_path == 0 || socket_path[0] == '\0') {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (strlen(socket_path) >= sizeof(address.sun_path)) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    status = resd_check_unix_parent(socket_path);
    if (status == SPARK_STATUS_OK) {
        status = resd_unlink_stale_unix(socket_path);
    }
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0 || resd_set_cloexec(fd) != 0) {
        if (fd >= 0) {
            close(fd);
        }
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, socket_path, strlen(socket_path) + 1u);
    if (bind(fd, (const struct sockaddr *)&address, sizeof(address)) != 0) {
        close(fd);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (chmod(socket_path, 0600) != 0 ||
        listen(fd, SPARK_MODEL_RESIDENTD_LISTEN_BACKLOG) != 0 ||
        resd_set_nonblocking(fd) != 0) {
        close(fd);
        unlink(socket_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    runtime->listen_fd = fd;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_bind_tcp_addr(
    SparkModelResidentdRuntime *runtime, const ResdTcpSpec *spec)
{
    int32_t enabled = 1;
    int32_t fd = socket(spec->family, spec->socktype, spec->protocol);
    if (fd < 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (resd_set_cloexec(fd) == 0 &&
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled)) == 0 &&
        bind(fd, spec->address, spec->address_length) == 0) {
        if (listen(fd, SPARK_MODEL_RESIDENTD_LISTEN_BACKLOG) == 0 &&
            resd_set_nonblocking(fd) == 0) {
            runtime->listen_fd = fd;
            return SPARK_STATUS_OK;
        }
    }
    close(fd);
    SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus resd_open_tcp_listen(
    SparkModelResidentdRuntime *runtime, const char *listen_address, uint32_t listen_port)
{
    struct sockaddr_in numeric;
    struct addrinfo hints;
    struct addrinfo *addresses = 0;
    struct addrinfo *cur = 0;
    char service[16];
    uint32_t attempt = 0u;
    SparkStatus status = SPARK_STATUS_IO_ERROR;
    memset(&numeric, 0, sizeof(numeric));
    numeric.sin_family = AF_INET;
    numeric.sin_port = htons((uint16_t)listen_port);
    if (inet_pton(AF_INET, listen_address, &numeric.sin_addr) == 1) {
        ResdTcpSpec spec = {
            AF_INET, SOCK_STREAM, IPPROTO_TCP,
            (const struct sockaddr *)&numeric, (socklen_t)sizeof(numeric)
        };
        return resd_bind_tcp_addr(runtime, &spec);
    }
    if (snprintf(service, sizeof(service), "%u", listen_port) < 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_NUMERICSERV;
    for (attempt = 0u; attempt < 4u; ++attempt) {
        if (getaddrinfo(listen_address, service, &hints, &addresses) == 0 && addresses != 0) {
            break;
        }
        addresses = 0;
        usleep(25000u);
    }
    if (addresses == 0) {
        SPARK_FAIL(SPARK_STATUS_ROUTE_NOT_FOUND);
    }
    for (cur = addresses; cur != 0 && status != SPARK_STATUS_OK; cur = cur->ai_next) {
        ResdTcpSpec spec = {
            cur->ai_family, cur->ai_socktype, cur->ai_protocol,
            cur->ai_addr, (socklen_t)cur->ai_addrlen
        };
        status = resd_bind_tcp_addr(runtime, &spec);
    }
    freeaddrinfo(addresses);
    SPARK_RETURN(status);
}

static SparkStatus resd_open_ctrl_listener(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdConfiguration *cfg)
{
    SparkStatus status = SPARK_STATUS_OK;
    if (cfg->socket_path != 0) {
        status = resd_open_unix_listen(runtime, cfg->socket_path);
        if (status == SPARK_STATUS_OK) {
            runtime->control_endpoint_kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX;
        }
    } else {
        status = resd_open_tcp_listen(runtime, cfg->listen_address, cfg->listen_port);
        if (status == SPARK_STATUS_OK) {
            runtime->control_endpoint_kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP;
        }
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_open_transports(
    SparkModelResidentdRuntime *runtime, uint32_t required_capabilities)
{
    const SparkModelServingAdapterDescriptor *descriptor =
        runtime->adapter_library.adapter_interface.descriptor;
    SparkHiddenTransportEndpoint endpoint;
    SparkStatus status = SPARK_STATUS_OK;
    if ((runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) != 0u) {
        status = SparkPipelineRuntimeBuildInputEndpoint(descriptor, &runtime->rank_plan, &endpoint);
        if (status == SPARK_STATUS_OK) {
            status = SparkHiddenTransportOpen(
                &endpoint, &runtime->transport_library.transport_interface,
                required_capabilities, &runtime->input_transport);
        }
    }
    if (status == SPARK_STATUS_OK &&
        (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u) {
        status = SparkPipelineRuntimeBuildOutputEndpoint(descriptor, &runtime->rank_plan, &endpoint);
        if (status == SPARK_STATUS_OK) {
            status = SparkHiddenTransportOpen(
                &endpoint, &runtime->transport_library.transport_interface,
                required_capabilities, &runtime->output_transport);
        }
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_alloc_boundary(
    SparkModelResidentdBoundary *boundary, SparkModelResidentdMemoryMode memory_mode, uint64_t bytes)
{
    SparkGpuError error = SPARK_GPU_SUCCESS;
    if (boundary == 0 || bytes == 0u || bytes > SIZE_MAX) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(boundary, 0, sizeof(*boundary));
    boundary->bytes = bytes;
    if (memory_mode == SPARK_MODEL_RESIDENTD_MEMORY_MAPPED_HOST) {
        error = SparkGpuHostAlloc(
            &boundary->allocation, (size_t)bytes,
            SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED);
        if (error == SPARK_GPU_SUCCESS) {
            error = SparkGpuHostGetDevicePointer(&boundary->cuda_address, boundary->allocation, 0u);
        }
    } else {
        error = SparkGpuMalloc(&boundary->allocation, (size_t)bytes);
        boundary->cuda_address = boundary->allocation;
    }
    if (error != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

static void resd_free_boundary(
    SparkModelResidentdBoundary *boundary, SparkModelResidentdMemoryMode memory_mode)
{
    if (boundary == 0) {
        return;
    }
    if (boundary->allocation != 0 && memory_mode == SPARK_MODEL_RESIDENTD_MEMORY_MAPPED_HOST) {
        (void)SparkGpuFreeHost(boundary->allocation);
    } else if (boundary->allocation != 0) {
        (void)SparkGpuFree(boundary->allocation);
    }
    memset(boundary, 0, sizeof(*boundary));
}

static SparkStatus resd_alloc_cuda(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdMemoryMode memory_mode)
{
    SparkStatus status = SPARK_STATUS_OK;
    SparkGpuError error = SPARK_GPU_SUCCESS;
    uint32_t index = 0u;
    int32_t least_prio = 0;
    int32_t greatest_prio = 0;
    runtime->memory_mode = memory_mode;
    error = SparkGpuDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    if (error == SPARK_GPU_SUCCESS) {
        error = SparkGpuStreamCreateWithPriority(
            &runtime->execution_stream, SPARK_GPU_STREAM_NON_BLOCKING, greatest_prio);
    }
    if (error != SPARK_GPU_SUCCESS) {
        fprintf(stderr,
            "model_residentd cuda_stream_create stream=execution rank=%u stage=%u "
            "cuda_error=%" PRId32 " detail=%s\n",
            runtime->rank_plan.rank_index, runtime->rank_plan.stage_index,
            (int32_t)error, SparkGpuGetErrorString(error));
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    error = SparkGpuStreamCreateWithFlags(&runtime->transport_stream, SPARK_GPU_STREAM_NON_BLOCKING);
    if (error != SPARK_GPU_SUCCESS) {
        fprintf(stderr,
            "model_residentd cuda_stream_create stream=transport rank=%u stage=%u "
            "cuda_error=%" PRId32 " detail=%s\n",
            runtime->rank_plan.rank_index, runtime->rank_plan.stage_index,
            (int32_t)error, SparkGpuGetErrorString(error));
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    for (index = 0u; status == SPARK_STATUS_OK && index < runtime->route_capacity; index++) {
        if ((runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) != 0u) {
            status = resd_alloc_boundary(
                &runtime->slots[index].input, memory_mode, runtime->rank_plan.input_max_packet_bytes);
        }
        if (status == SPARK_STATUS_OK &&
            (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u) {
            status = resd_alloc_boundary(
                &runtime->slots[index].output, memory_mode, runtime->rank_plan.output_max_packet_bytes);
        }
    }
    SPARK_RETURN(status);
}

static uint32_t resd_max_u32(uint32_t left, uint32_t right)
{
    return left > right ? left : right;
}

static uint32_t resd_host_buffers_valid(const SparkModelResidentdRuntime *runtime)
{
    if (runtime->routes == 0 || runtime->slots == 0 || runtime->sequence_slots == 0) {
        return 0u;
    }
    if (runtime->route_messages == 0 || runtime->client.output == 0 ||
        runtime->client.output_storage == 0) {
        return 0u;
    }
    if (runtime->client.input == 0 || runtime->continued_lanes == 0 ||
        runtime->expanded_message == 0) {
        return 0u;
    }
    return 1u;
}

static SparkStatus resd_compute_host_caps(SparkModelResidentdRuntime *runtime)
{
    const SparkModelServingAdapterDescriptor *desc =
        runtime->adapter_library.adapter_interface.descriptor;
    uint32_t completion_bytes = 0u;
    uint32_t output_bytes = 0u;
    uint32_t submit_bytes = 0u;
    SparkStatus status = SparkModelResidentIpcCalculateSubmitCapacity(
        &runtime->runtime_limits, &submit_bytes);
    if (status == SPARK_STATUS_OK) {
        status = SparkModelResidentIpcCalculateCompletionBytes(
            SparkModelServingAdapterCompletionTokenCapacity(desc),
            SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES,
            SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES, &completion_bytes);
    }
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    runtime->route_capacity = runtime->runtime_limits.max_inflight_submission_count;
    runtime->route_message_capacity = submit_bytes;
    runtime->client.input_capacity = resd_max_u32(submit_bytes, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
    runtime->client.output_capacity = (2u * runtime->route_capacity) + 3u;
    output_bytes = resd_max_u32(completion_bytes, SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES);
    output_bytes = resd_max_u32(output_bytes, SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES);
    runtime->client.output_message_capacity =
        resd_max_u32(output_bytes, SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES);
    if (runtime->route_message_capacity > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES ||
        runtime->client.input_capacity > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES ||
        runtime->client.output_message_capacity > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES) {
        fprintf(stderr,
            "model_residentd: the runtime limits need %u-byte submissions and %u-byte completions, "
            "above the %u-byte IPC message limit; lower max_input_row_count or "
            "max_active_sequence_count\n",
            runtime->route_message_capacity, runtime->client.output_message_capacity,
            (uint32_t)SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_init_host_storage(SparkModelResidentdRuntime *runtime)
{
    uint32_t index = 0u;
    size_t route_bytes = 0u;
    size_t out_bytes = 0u;
    SparkStatus status = resd_compute_host_caps(runtime);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    runtime->routes = (SparkModelResidentdRoute *)calloc(
        runtime->route_capacity, sizeof(runtime->routes[0]));
    runtime->slots = (SparkModelResidentdSlot *)calloc(
        runtime->route_capacity, sizeof(runtime->slots[0]));
    runtime->sequence_slots = (SparkModelResidentdSequenceSlot *)calloc(
        runtime->runtime_limits.resident_sequence_capacity, sizeof(runtime->sequence_slots[0]));
    runtime->client.output = (SparkModelResidentdOutput *)calloc(
        runtime->client.output_capacity, sizeof(runtime->client.output[0]));
    route_bytes = (size_t)runtime->route_capacity * runtime->route_message_capacity;
    runtime->route_messages = (uint8_t *)malloc(route_bytes);
    out_bytes = (size_t)runtime->client.output_capacity * runtime->client.output_message_capacity;
    runtime->client.output_storage = (uint8_t *)malloc(out_bytes);
    runtime->client.input = (uint8_t *)malloc(runtime->client.input_capacity);
    runtime->continued_lanes = (SparkModelServingLane *)calloc(
        runtime->runtime_limits.max_active_sequence_count, sizeof(runtime->continued_lanes[0]));
    runtime->expanded_message = (uint8_t *)malloc(runtime->route_message_capacity);
    if (resd_host_buffers_valid(runtime) == 0u) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    for (index = 0u; index < runtime->route_capacity; index++) {
        runtime->slots[index].message =
            runtime->route_messages + ((size_t)index * runtime->route_message_capacity);
    }
    for (index = 0u; index < runtime->client.output_capacity; index++) {
        runtime->client.output[index].message =
            runtime->client.output_storage + ((size_t)index * runtime->client.output_message_capacity);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_init_adapter(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdConfiguration *cfg)
{
    SparkModelServingAdapterConfiguration acfg;
    memset(&acfg, 0, sizeof(acfg));
    acfg.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
    acfg.descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_CONFIGURATION_BYTES;
    acfg.rank_index = cfg->rank_index;
    acfg.stage_index = cfg->stage_index;
    acfg.runtime_limits = runtime->runtime_limits;
    acfg.runtime_root = cfg->runtime_root;
    acfg.node_id = runtime->rank_plan.host_name;
    acfg.node_target = cfg->node_target;
    acfg.adapter_configuration_path = cfg->adapter_configuration_path;
    acfg.driver_shared_object_path = cfg->driver_path;
    acfg.driver_program_name = cfg->driver_program_name;
    acfg.kv_backing_directory = cfg->kv_backing_directory;
    acfg.kv_backing_maximum_bytes = cfg->kv_backing_maximum_bytes;
    acfg.kv_snapshot_directory = cfg->kv_snapshot_directory;
    acfg.kv_ledger_path = cfg->kv_ledger_path[0] != '\0' ? cfg->kv_ledger_path : 0;
    acfg.execution_stream = runtime->execution_stream;
    acfg.completion_function = resd_on_completion;
    acfg.completion_context = runtime;
    acfg.wake_function = resd_wake;
    acfg.wake_context = runtime;
    return runtime->adapter_library.adapter_interface.initialize(&acfg, &runtime->adapter_state);
}

static SparkStatus resd_read_adapter_limits(SparkModelResidentdRuntime *runtime)
{
    SparkModelServingAdapterSnapshot snapshot;
    SparkStatus status = SPARK_STATUS_UNSUPPORTED;
    memset(&snapshot, 0, sizeof(snapshot));
    if (runtime->adapter_library.adapter_interface.snapshot != 0) {
        status = runtime->adapter_library.adapter_interface.snapshot(
            runtime->adapter_state, &snapshot);
    }
    if (status != SPARK_STATUS_OK || snapshot.max_sequence_positions == 0u) {
        fprintf(stderr,
            "model_residentd: the adapter reports no max_sequence_positions (snapshot status=%s)\n",
            SparkStatusToString(status));
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    runtime->adapter_max_sequence_positions = snapshot.max_sequence_positions;
    fprintf(stderr, "model_residentd adapter_max_sequence_positions=%u\n",
        snapshot.max_sequence_positions);
    return SPARK_STATUS_OK;
}

static void resd_reset_runtime(SparkModelResidentdRuntime *runtime)
{
    memset(runtime, 0, sizeof(*runtime));
    runtime->listen_fd = -1;
    runtime->wake_read_fd = -1;
    runtime->wake_write_fd = -1;
    runtime->client.fd = -1;
    runtime->candidate_fd = -1;
    runtime->candidate_input_bytes = 0u;
    runtime->candidate_since_ns = 0u;
    runtime->extra_cand_fds[0] = -1;
    runtime->extra_cand_fds[1] = -1;
    runtime->extra_cand_fds[2] = -1;
    runtime->client.generation = SparkMonotonicNs();
    if (runtime->client.generation == 0u) {
        runtime->client.generation = 1u;
    }
    atomic_init(&runtime->failed_status, SPARK_STATUS_OK);
    pthread_mutex_init(&runtime->mutex, 0);
}

static SparkStatus resd_init_limits(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdConfiguration *cfg)
{
    runtime->runtime_limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
    runtime->runtime_limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
    runtime->runtime_limits.max_inflight_submission_count = cfg->max_inflight_submission_count;
    runtime->runtime_limits.max_active_sequence_count = cfg->max_active_sequence_count;
    runtime->runtime_limits.max_input_row_count = cfg->max_input_row_count;
    runtime->runtime_limits.resident_sequence_capacity = cfg->resident_sequence_capacity;
    runtime->runtime_limits.kv_logical_page_capacity = cfg->kv_logical_page_capacity;
    runtime->runtime_limits.kv_physical_page_capacity = cfg->kv_physical_page_capacity;
    runtime->runtime_limits.output_vocabulary = cfg->output_vocabulary;
    return SparkModelServingAdapterValidateRuntimeLimits(
        runtime->adapter_library.adapter_interface.descriptor, &runtime->runtime_limits);
}

static SparkStatus resd_build_hybrid_plan(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentdConfiguration *cfg,
    SparkPipelineRuntimeLinearNode *linear_node,
    uint32_t transport_caps,
    const char *transport_mod)
{
    const SparkModelServingAdapterDescriptor *desc =
        runtime->adapter_library.adapter_interface.descriptor;
    uint32_t group_size = desc->parallel_group_size;
    const SparkModelResidentDeploymentNode *previous = 0;
    const SparkModelResidentDeploymentNode *next = 0;
    if (cfg->rank_index >= group_size) {
        previous = SparkModelResidentDeploymentFindRank(cfg->deployment, cfg->rank_index - group_size);
        if (previous == 0) {
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        }
    }
    if (cfg->rank_index + group_size < desc->stage_count) {
        next = SparkModelResidentDeploymentFindRank(cfg->deployment, cfg->rank_index + group_size);
        if (next == 0) {
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        }
    }
    linear_node->previous_rank_index =
        previous != 0 ? previous->rank_index : SPARK_PIPELINE_RUNTIME_NO_RANK;
    linear_node->next_rank_index =
        next != 0 ? next->rank_index : SPARK_PIPELINE_RUNTIME_NO_RANK;
    linear_node->previous_host_name = previous != 0 ? previous->transport_host : 0;
    linear_node->next_host_name = next != 0 ? next->transport_host : 0;
    return SparkPipelineRuntimeBuildHybridRankPlan(
        desc, linear_node, runtime->runtime_limits.max_active_sequence_count,
        runtime->runtime_limits.max_input_row_count, transport_caps,
        cfg->port_base, transport_mod, &runtime->rank_plan);
}

static SparkStatus resd_build_rank_plan(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentdConfiguration *cfg,
    uint32_t transport_caps,
    const char *transport_mod)
{
    const SparkModelServingAdapterDescriptor *desc =
        runtime->adapter_library.adapter_interface.descriptor;
    SparkPipelineRuntimeLinearNode linear_node;
    uint32_t hybrid =
        (desc->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u ? 1u : 0u;
    if (hybrid == 0u &&
        (desc->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) != 0u) {
        SparkPipelineRuntimeFanoutNode fanout_node;
        memset(&fanout_node, 0, sizeof(fanout_node));
        fanout_node.abi_version = SPARK_PIPELINE_RUNTIME_ABI_VERSION;
        fanout_node.descriptor_bytes = SPARK_PIPELINE_RUNTIME_FANOUT_NODE_BYTES;
        fanout_node.rank_index = cfg->rank_index;
        fanout_node.stage_index = cfg->stage_index;
        fanout_node.stage_count = cfg->deployment->node_count;
        fanout_node.host_name = cfg->transport_host;
        return SparkPipelineRuntimeBuildFanoutRankPlan(
            desc, &fanout_node, runtime->runtime_limits.max_active_sequence_count,
            runtime->runtime_limits.max_input_row_count, 0u, &runtime->rank_plan);
    }
    memset(&linear_node, 0, sizeof(linear_node));
    linear_node.abi_version = SPARK_PIPELINE_RUNTIME_ABI_VERSION;
    linear_node.descriptor_bytes = SPARK_PIPELINE_RUNTIME_LINEAR_NODE_BYTES;
    linear_node.rank_index = cfg->rank_index;
    linear_node.stage_index = cfg->stage_index;
    linear_node.stage_count = cfg->deployment->node_count;
    linear_node.host_name = cfg->transport_host;
    if (hybrid != 0u) {
        return resd_build_hybrid_plan(runtime, cfg, &linear_node, transport_caps, transport_mod);
    }
    linear_node.previous_rank_index = cfg->previous_rank_index;
    linear_node.next_rank_index = cfg->next_rank_index;
    linear_node.previous_host_name = cfg->previous_transport_host;
    linear_node.next_host_name = cfg->next_transport_host;
    return SparkPipelineRuntimeBuildLinearRankPlan(
        desc, &linear_node, runtime->runtime_limits.max_active_sequence_count,
        runtime->runtime_limits.max_input_row_count, transport_caps,
        cfg->port_base, transport_mod, &runtime->rank_plan);
}

static uint32_t resd_is_pure_fanout(const SparkModelResidentdRuntime *runtime)
{
    uint32_t mask = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
        SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP;
    uint32_t flags = runtime->adapter_library.adapter_interface.descriptor->capability_flags;
    return (flags & mask) == SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT ? 1u : 0u;
}

static SparkStatus resd_init_plan(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentdConfiguration *cfg,
    uint32_t *transport_caps,
    const char **transport_mod,
    SparkModelResidentdMemoryMode *memory_mode)
{
    SparkStatus status = SPARK_STATUS_OK;
    runtime->initialize_phase = "adapter_load";
    status = SparkModelServingAdapterLoadInterfaceFromSharedObject(
        cfg->adapter_path, 0u, &runtime->adapter_library);
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "deployment_validation";
        status = SparkModelResidentDeploymentValidateForAdapter(
            cfg->deployment, runtime->adapter_library.adapter_interface.descriptor);
    }
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "runtime_limits";
        status = resd_init_limits(runtime, cfg);
    }
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "transport_contract";
        if (resd_is_pure_fanout(runtime) != 0u) {
            *transport_caps = 0u;
            *transport_mod = 0;
            *memory_mode = SPARK_MODEL_RESIDENTD_MEMORY_DEVICE;
        } else {
            status = resd_transport_contract(
                cfg->transport_mode, transport_caps, transport_mod, memory_mode);
        }
    }
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "rank_plan";
        status = resd_build_rank_plan(runtime, cfg, *transport_caps, *transport_mod);
    }
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "transport_load";
        if (resd_is_pure_fanout(runtime) == 0u) {
            status = SparkHiddenTransportLoadInterfaceFromSharedObject(
                cfg->transport_path, *transport_caps, &runtime->transport_library);
        }
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_init_resources(
    SparkModelResidentdRuntime *runtime,
    const SparkModelResidentdConfiguration *cfg,
    uint32_t transport_caps,
    SparkModelResidentdMemoryMode memory_mode)
{
    SparkStatus status = SPARK_STATUS_OK;
    runtime->initialize_phase = "transport_open";
    status = resd_open_transports(runtime, transport_caps);
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "host_storage";
        status = resd_init_host_storage(runtime);
    }
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "cuda_storage";
        status = resd_alloc_cuda(runtime, memory_mode);
    }
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "wake_pipe";
        status = resd_open_wake_pipe(runtime);
    }
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "adapter_initialize";
        status = resd_init_adapter(runtime, cfg);
    }
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "adapter_limits";
        status = resd_read_adapter_limits(runtime);
    }
    if (status == SPARK_STATUS_OK) {
        runtime->initialize_phase = "control_listener";
        status = resd_open_ctrl_listener(runtime, cfg);
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_init_runtime(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdConfiguration *cfg)
{
    uint32_t transport_caps = 0u;
    const char *transport_mod = 0;
    SparkModelResidentdMemoryMode memory_mode = SPARK_MODEL_RESIDENTD_MEMORY_DEVICE;
    SparkStatus status = SPARK_STATUS_OK;
    resd_reset_runtime(runtime);
    status = resd_init_plan(runtime, cfg, &transport_caps, &transport_mod, &memory_mode);
    if (status == SPARK_STATUS_OK) {
        status = resd_init_resources(runtime, cfg, transport_caps, memory_mode);
    }
    SPARK_RETURN(status);
}

static uint32_t resd_clear_client_leases(SparkModelResidentdRuntime *runtime)
{
    uint32_t index = 0u;
    uint32_t live_lease = 0u;
    if (runtime->sequence_slots == 0) {
        return 0u;
    }
    for (index = 0u; index < runtime->runtime_limits.resident_sequence_capacity; index++) {
        if (runtime->sequence_slots[index].lease.lease_client_generation ==
            runtime->client.generation) {
            live_lease = 1u;
            SparkModelContinuationLeaseInvalidate(&runtime->sequence_slots[index].lease);
        }
    }
    return live_lease;
}

static void resd_abandon_client_routes(SparkModelResidentdRuntime *runtime)
{
    uint32_t index = 0u;
    if (runtime->routes == 0) {
        return;
    }
    for (index = 0u; index < runtime->route_capacity; index++) {
        if (runtime->routes[index].active == 0u) {
            continue;
        }
        runtime->client.had_active_routes = 1u;
        if (runtime->routes[index].client_generation == runtime->client.generation) {
            runtime->routes[index].abandoned = 1u;
        }
    }
}

static void resd_close_client_locked(SparkModelResidentdRuntime *runtime)
{
    uint32_t live_lease = resd_clear_client_leases(runtime);
    if (live_lease != 0u && resd_stop_flag == 0) {
        fprintf(stderr, "model_residentd client_lease_disconnect live_leases reset\n");
    }
    if (runtime->client.fd >= 0) {
        close(runtime->client.fd);
    }
    runtime->client.fd = -1;
    runtime->client.hello_complete = 0u;
    runtime->client.hello_message_id = 0u;
    runtime->client.last_activity_ns = 0u;
    runtime->client.close_after_output = 0u;
    runtime->client.input_bytes = 0u;
    runtime->client.target_bytes = SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES;
    runtime->client.last_submission_id = 0u;
    runtime->client.last_message_id = 0u;
    runtime->client.output_head = 0u;
    runtime->client.output_count = 0u;
    resd_abandon_client_routes(runtime);
}

static void resd_req_session_reset(
    SparkModelResidentdRuntime *runtime, uint64_t submission_id, SparkStatus status)
{
    runtime->session_reset_count++;
    fprintf(stderr,
        "model_residentd session_reset rank=%u submission=%" PRIu64 " abort=%s resets=%" PRIu64 ": "
        "the driver's cache state for this route is unknown, so the rank drops its client and "
        "resets every lane before the next hello instead of restarting\n",
        runtime->rank_plan.rank_index, submission_id, SparkStatusToString(status),
        runtime->session_reset_count);
    resd_close_client_locked(runtime);
    runtime->client.generation += 1u;
    if (runtime->client.generation == 0u) {
        runtime->client.generation = 1u;
    }
    runtime->client.pending_client_reset = runtime->client.generation;
}

static SparkStatus resd_abort_prepared(SparkModelResidentdRuntime *runtime)
{
    uint32_t index = 0u;
    for (index = 0u; index < runtime->route_capacity; index++) {
        SparkModelResidentdRoute *route = 0;
        SparkStatus status = SPARK_STATUS_OK;
        pthread_mutex_lock(&runtime->mutex);
        route = &runtime->routes[index];
        if (route->active == 0u || route->abandoned == 0u ||
            route->state != SPARK_MODEL_RESIDENTD_ROUTE_RESERVED) {
            pthread_mutex_unlock(&runtime->mutex);
            continue;
        }
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING;
        pthread_mutex_unlock(&runtime->mutex);
        status = SparkModelServingAdapterResolvePrefetch(
            &runtime->adapter_library.adapter_interface, runtime->adapter_state,
            &route->submission, SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
        pthread_mutex_lock(&runtime->mutex);
        if (status == SPARK_STATUS_OK) {
            route->prepared_cache = 0u;
            (void)resd_deactivate_locked(runtime, route);
        } else if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) {
            route->state = SPARK_MODEL_RESIDENTD_ROUTE_RESERVED;
        } else {
            route->prepared_cache = 0u;
            (void)resd_fail_route_locked(route, status, 1u);
            resd_req_session_reset(runtime, route->submission_id, status);
        }
        pthread_mutex_unlock(&runtime->mutex);
    }
    return SPARK_STATUS_OK;
}

static void resd_close_client(SparkModelResidentdRuntime *runtime)
{
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    resd_close_client_locked(runtime);
    pthread_mutex_unlock(&runtime->mutex);
    status = resd_abort_prepared(runtime);
    if (status != SPARK_STATUS_OK) {
        atomic_store(&runtime->failed_status, status);
    }
}

static void resd_detach_client(SparkModelResidentdRuntime *runtime)
{
    resd_close_client(runtime);
}

static SparkStatus resd_quiesce_loop(SparkModelResidentdRuntime *runtime)
{
    const struct timespec sleep_time = {0, SPARK_MODEL_RESIDENTD_QUIESCE_POLL_NS};
    uint64_t now = SparkMonotonicNs();
    uint64_t deadline = 0u;
    if (now == 0u) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    deadline = now + SPARK_MODEL_RESIDENTD_QUIESCE_TIMEOUT_NS;
    for (;;) {
        SparkStatus q_status = runtime->adapter_library.adapter_interface.quiesce(
            runtime->adapter_state, deadline);
        SparkStatus p_status = SPARK_STATUS_OK;
        if (q_status == SPARK_STATUS_OK) {
            return SPARK_STATUS_OK;
        }
        if (q_status != SPARK_STATUS_BUSY && q_status != SPARK_STATUS_PENDING) {
            SPARK_RETURN(q_status);
        }
        p_status = runtime->adapter_library.adapter_interface.progress(
            runtime->adapter_state, SPARK_MODEL_RESIDENTD_PROGRESS_STEPS);
        if (p_status != SPARK_STATUS_OK && p_status != SPARK_STATUS_BUSY &&
            p_status != SPARK_STATUS_PENDING) {
            SPARK_RETURN(p_status);
        }
        (void)nanosleep(&sleep_time, 0);
        now = SparkMonotonicNs();
        if (now == 0u) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        if (now >= deadline) {
            SPARK_FAIL(SPARK_STATUS_BUSY);
        }
    }
}

static SparkStatus resd_quiesce_adapter(SparkModelResidentdRuntime *runtime)
{
    if (runtime->adapter_state != 0) {
        SparkStatus status = resd_quiesce_loop(runtime);
        if (status != SPARK_STATUS_OK) {
            SPARK_RETURN(status);
        }
    }
    if (runtime->execution_stream != 0 &&
        SparkGpuStreamSynchronize(runtime->execution_stream) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (runtime->transport_stream != 0 &&
        SparkGpuStreamSynchronize(runtime->transport_stream) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static void resd_free_host_storage(SparkModelResidentdRuntime *runtime)
{
    free(runtime->client.input);
    free(runtime->client.output_storage);
    free(runtime->client.output);
    free(runtime->expanded_message);
    free(runtime->continued_lanes);
    free(runtime->route_messages);
    free(runtime->sequence_slots);
    free(runtime->slots);
    free(runtime->routes);
}

static void resd_close_cand_fds(SparkModelResidentdRuntime *runtime)
{
    uint32_t ci;
    if (runtime->candidate_fd >= 0) {
        close(runtime->candidate_fd);
        runtime->candidate_fd = -1;
    }
    for (ci = 0u; ci < 3u; ci++) {
        if (runtime->extra_cand_fds[ci] >= 0) {
            close(runtime->extra_cand_fds[ci]);
            runtime->extra_cand_fds[ci] = -1;
        }
    }
}

static void resd_destroy_runtime(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdConfiguration *cfg)
{
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t index = 0u;
    if (runtime == 0) {
        return;
    }
    resd_close_client(runtime);
    if (runtime->listen_fd >= 0) {
        close(runtime->listen_fd);
    }
    resd_close_cand_fds(runtime);
    if (cfg != 0 && runtime->control_endpoint_kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX &&
        cfg->socket_path != 0) {
        unlink(cfg->socket_path);
    }
    status = resd_quiesce_adapter(runtime);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "model_residentd quiesce=%s; preserving live resources until process exit\n",
            SparkStatusToString(status));
        return;
    }
    SparkHiddenTransportClose(runtime->input_transport);
    SparkHiddenTransportClose(runtime->output_transport);
    runtime->input_transport = 0;
    runtime->output_transport = 0;
    SparkHiddenTransportUnloadInterface(&runtime->transport_library);
    if (runtime->adapter_library.adapter_interface.destroy != 0 && runtime->adapter_state != 0) {
        runtime->adapter_library.adapter_interface.destroy(runtime->adapter_state);
    }
    runtime->adapter_state = 0;
    SparkModelServingAdapterUnloadInterface(&runtime->adapter_library);
    if (runtime->slots != 0) {
        for (index = 0u; index < runtime->route_capacity; index++) {
            resd_free_boundary(&runtime->slots[index].input, runtime->memory_mode);
            resd_free_boundary(&runtime->slots[index].output, runtime->memory_mode);
        }
    }
    if (runtime->execution_stream != 0) {
        (void)SparkGpuStreamDestroy(runtime->execution_stream);
    }
    if (runtime->transport_stream != 0) {
        (void)SparkGpuStreamDestroy(runtime->transport_stream);
    }
    if (runtime->wake_read_fd >= 0) {
        close(runtime->wake_read_fd);
    }
    if (runtime->wake_write_fd >= 0) {
        close(runtime->wake_write_fd);
    }
    resd_free_host_storage(runtime);
    pthread_mutex_destroy(&runtime->mutex);
}

#endif
