#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif

#include "model_residentd_io.h"
#ifdef __linux__
static uint32_t node_cpu_capacity(uint32_t cpu)
{
    char path[96];
    uint32_t cap = 0u;
    FILE *f;
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%u/cpu_capacity", cpu);
    f = fopen(path, "r");
    if (!f)
        return 0u;
    if (fscanf(f, "%u", &cap) != 1)
        cap = 0u;
    fclose(f);
    return cap;
}
#endif

#include "model_residentd_route_helpers.h"

static SparkStatus resd_progress_route(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget)
{
    for (uint32_t step = 0u; step < 4u; step++) {
        uint32_t state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE, again = 0u;
        pthread_mutex_lock(&runtime->mutex);
        state = route->active ? route->state : SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
        pthread_mutex_unlock(&runtime->mutex);
        SparkStatus status = resd_dispatch_state(runtime, route, budget, state, &again);
        if (!again)
            return status;
    }
    return SPARK_STATUS_OK;
}

static void resd_log_fairness(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdAdapterBudget *budget)
{
    uint64_t now_ns;
    if (!budget->refused || budget->ops)
        return;
    now_ns = SparkMonotonicNs();
    if (!runtime->fairness_log_ns ||
        now_ns - runtime->fairness_log_ns >= UINT64_C(1000000000)) {
        runtime->fairness_log_ns = now_ns;
        fprintf(stderr, "ROUTE-FAIRNESS adapter busy; routes queue fairly behind the active chain\n");
    }
}

static SparkStatus resd_progress_routes(
    SparkModelResidentdRuntime *runtime, uint32_t allow_adapter)
{
    SparkModelResidentdAdapterBudget budget = {0};
    uint32_t cap_flags = runtime->adapter_library.adapter_interface.descriptor->capability_flags;
    uint32_t start = allow_adapter ? runtime->next_adapter_route : 0u;
    budget.allowed = allow_adapter;
    budget.serial =
        (cap_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_ASYNC_COMPLETION) ? 0u : 1u;
    for (uint32_t offset = 0u; offset < runtime->route_capacity && budget.refused == 0u; offset++) {
        uint32_t index = (start + offset) % runtime->route_capacity;
        SparkStatus status = resd_progress_route(
            runtime, &runtime->routes[index], allow_adapter ? &budget : 0);
        if (status) {
            fprintf(stderr,
                "ROUTE-ERROR-CONTAINED index=%u status=%s — fencing route, engine stays up\n",
                index, SparkStatusToString(status));
            pthread_mutex_lock(&runtime->mutex);
            if (runtime->routes[index].active)
                resd_fail_route_locked(&runtime->routes[index], status, 0u);
            pthread_mutex_unlock(&runtime->mutex);
        }
        runtime->next_adapter_route = (index + 1u) % runtime->route_capacity;
        resd_log_fairness(runtime, &budget);
    }
    return SPARK_STATUS_OK;
}

static uint32_t resd_stuck_route_due(SparkModelResidentdRoute *route, uint64_t now_ns)
{
    if (!route->active || !route->active_since_ns ||
        now_ns - route->active_since_ns < UINT64_C(30000000000))
        return 0u;
    if (route->state == route->last_reported_state && route->last_reported_ns &&
        now_ns - route->last_reported_ns < UINT64_C(60000000000))
        return 0u;
    route->last_reported_state = route->state;
    route->last_reported_ns = now_ns;
    return 1u;
}

static void resd_print_stuck_route(
    const SparkModelResidentdRoute *route, uint64_t now_ns, uint32_t fifo_position)
{
    int32_t first_slot = route->submission.active_sequence_count ?
        (int32_t)route->submission.lanes[0].resident_sequence_slot : -1;
    int32_t fifo_val = fifo_position == UINT32_MAX ? -1 : (int32_t)fifo_position;
    uint64_t age_ms = (now_ns - route->active_since_ns) / UINT64_C(1000000);
    fprintf(stderr,
        "ROUTE-STUCK id=%" PRIu64 " state=%u age_ms=%" PRIu64 " claimed=%u abandoned=%u "
        "gen=%" PRIu64 " fifo=%" PRId32 " lanes=%u first_slot=%" PRId32 "\n",
        route->submission_id, route->state, age_ms, route->resident_slots_claimed,
        route->abandoned, route->client_generation, fifo_val,
        route->submission.active_sequence_count, first_slot);
}

static uint32_t resd_report_stuck_at(SparkModelResidentdRuntime *runtime, uint64_t now_ns)
{
    uint32_t index = 0u, position = 0u, reported = 0u;
    pthread_mutex_lock(&runtime->mutex);
    index = runtime->committed_fifo_head;
    while (index && position < runtime->route_capacity) {
        SparkModelResidentdRoute *route = &runtime->routes[index - 1u];
        if (resd_stuck_route_due(route, now_ns)) {
            resd_print_stuck_route(route, now_ns, position);
            reported++;
        }
        index = route->committed_fifo_next;
        position++;
    }
    for (index = 0u; index < runtime->route_capacity; index++) {
        SparkModelResidentdRoute *route = &runtime->routes[index];
        if (!route->committed_fifo_queued && resd_stuck_route_due(route, now_ns)) {
            resd_print_stuck_route(route, now_ns, UINT32_MAX);
            reported++;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    return reported;
}

static void resd_report_stuck(SparkModelResidentdRuntime *runtime)
{
    uint64_t now_ns = SparkMonotonicNs();
    if (!runtime->routes)
        return;
    if (runtime->last_stuck_scan_ns &&
        now_ns - runtime->last_stuck_scan_ns < UINT64_C(10000000000))
        return;
    runtime->last_stuck_scan_ns = now_ns;
    resd_report_stuck_at(runtime, now_ns);
}

static SparkStatus resd_progress_reset(SparkModelResidentdRuntime *runtime)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t index = 0u;
    if (!cl_->pending_client_reset)
        return resd_finish_hello(runtime);
    pthread_mutex_lock(&runtime->mutex);
    for (index = 0u; index < runtime->route_capacity; index++) {
        if (runtime->routes[index].active) {
            pthread_mutex_unlock(&runtime->mutex);
            return SPARK_STATUS_OK;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (!runtime->adapter_library.adapter_interface.reset)
        return SPARK_STATUS_UNSUPPORTED;
    status = runtime->adapter_library.adapter_interface.reset(
        runtime->adapter_state, cl_->pending_client_reset);
    if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING)
        return SPARK_STATUS_OK;
    if (status) {
        atomic_store(&runtime->failed_status, status);
        return status;
    }
    pthread_mutex_lock(&runtime->mutex);
    for (index = 0u; index < runtime->runtime_limits.resident_sequence_capacity; index++) {
        memset(&runtime->sequence_slots[index], 0, sizeof(runtime->sequence_slots[index]));
    }
    cl_->pending_client_reset = 0u;
    cl_->reset_done = 1u;
    pthread_mutex_unlock(&runtime->mutex);
    return resd_finish_hello(runtime);
}

static SparkStatus resd_log_stage_err(
    const SparkModelResidentdRuntime *runtime, const char *stage, SparkStatus status)
{
    if (status) {
        fprintf(stderr, "model_residentd progress stage=%s status=%s rank=%u\n",
            stage, SparkStatusToString(status), runtime->rank_plan.rank_index);
    }
    return status;
}

static SparkStatus resd_run_adapter_pass(SparkModelResidentdRuntime *runtime)
{
    uint64_t ops_before = runtime->adapter_op_count;
    SparkStatus status = resd_progress_routes(runtime, 1u);
    if (runtime->adapter_op_count > ops_before) {
        uint64_t ops = runtime->adapter_op_count - ops_before;
        if (ops > runtime->adapter_op_max_per_pass)
            runtime->adapter_op_max_per_pass = ops;
    }
    runtime->progress_pass_count++;
    status = resd_log_stage_err(runtime, "routes-adapter", status);
    if (!status) {
        status = runtime->adapter_library.adapter_interface.progress(
            runtime->adapter_state, SPARK_MODEL_RESIDENTD_PROGRESS_STEPS);
        if (status == SPARK_STATUS_BUSY)
            status = SPARK_STATUS_OK;
    }
    return status;
}

static SparkStatus resd_progress(SparkModelResidentdRuntime *runtime)
{
    resd_report_stuck(runtime);
    SparkStatus status = resd_abort_prepared(runtime);
    if (!status)
        status = resd_progress_reset(runtime);
    if (status)
        return status;
    status = resd_log_stage_err(runtime, "routes-pre", resd_progress_routes(runtime, 0u));
    if (!status)
        status = resd_log_stage_err(
            runtime, "input-transport-pre",
            resd_progress_transport(runtime, runtime->input_transport, 1u));
    if (!status)
        status = resd_log_stage_err(
            runtime, "output-transport-pre",
            resd_progress_transport(runtime, runtime->output_transport, 0u));
    if (!status)
        status = resd_log_stage_err(runtime, "routes-mid", resd_progress_routes(runtime, 0u));
    if (!status)
        status = resd_run_adapter_pass(runtime);
    if (!status)
        status = resd_log_stage_err(
            runtime, "input-transport-post",
            resd_progress_transport(runtime, runtime->input_transport, 1u));
    if (!status)
        status = resd_log_stage_err(
            runtime, "output-transport-post",
            resd_progress_transport(runtime, runtime->output_transport, 0u));
    if (!status)
        status = resd_log_stage_err(runtime, "routes-final", resd_progress_routes(runtime, 0u));
    return status;
}

static SparkStatus resd_append_trans_fds(
    SparkHiddenTransportSession *session, struct pollfd *fds, uint32_t capacity, uint32_t *count)
{
    SparkHiddenTransportPollDescriptor descs[SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY];
    uint32_t desc_count = 0u, index = 0u;
    SparkStatus status;
    if (!session)
        return SPARK_STATUS_OK;
    status = SparkHiddenTransportGetPollDescriptors(
        session, descs, SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY, &desc_count);
    for (index = 0u; !status && index < desc_count; index++) {
        if (*count >= capacity)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        fds[*count].fd = descs[index].fd;
        fds[*count].events = 0;
        if ((descs[index].events & SPARK_HIDDEN_TRANSPORT_POLL_READ))
            fds[*count].events |= POLLIN;
        if ((descs[index].events & SPARK_HIDDEN_TRANSPORT_POLL_WRITE))
            fds[*count].events |= POLLOUT;
        (*count)++;
    }
    return status;
}

static SparkStatus resd_build_poll_fds(
    SparkModelResidentdRuntime *runtime, struct pollfd *fds, uint32_t capacity, uint32_t *count_out)
{
    SparkModelResidentdClient *cl_ = &runtime->client;
    uint32_t count = 7u, ci;
    SparkStatus status = SPARK_STATUS_OK;
    if (capacity < 7u)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    resd_expire_cands(runtime, SparkMonotonicNs());
    memset(fds, 0, capacity * sizeof(fds[0]));
    fds[0].fd = runtime->listen_fd;
    fds[0].events = resd_can_accept_cand(runtime) ? POLLIN : 0;
    pthread_mutex_lock(&runtime->mutex);
    fds[1].fd = cl_->fd;
    if (cl_->fd >= 0 && !cl_->close_after_output)
        fds[1].events = POLLIN;
    if (cl_->fd >= 0 && cl_->output_count)
        fds[1].events |= POLLOUT;
    pthread_mutex_unlock(&runtime->mutex);
    fds[2].fd = runtime->wake_read_fd;
    fds[2].events = POLLIN;
    for (ci = 0u; ci < 4u; ci++) {
        fds[3u + ci].fd = runtime->cand_fds[ci];
        fds[3u + ci].events = runtime->cand_fds[ci] >= 0 ? POLLIN : 0;
    }
    status = resd_append_trans_fds(runtime->input_transport, fds, capacity, &count);
    if (!status)
        status = resd_append_trans_fds(runtime->output_transport, fds, capacity, &count);
    *count_out = count;
    return status;
}

static int32_t resd_poll_timeout_ms(SparkModelResidentdRuntime *runtime)
{
    uint32_t active = 0u, index = 0u;
    pthread_mutex_lock(&runtime->mutex);
    for (index = 0u; !active && index < runtime->route_capacity; index++) {
        active = runtime->routes[index].active;
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (active || runtime->client.pending_client_reset)
        return 1;
    return resd_any_cand_open(runtime) ? 50 : 1000;
}

static void resd_flush_client(SparkModelResidentdRuntime *runtime)
{
    pthread_mutex_lock(&runtime->mutex);
    uint32_t has_output = (runtime->client.fd >= 0 && runtime->client.output_count);
    pthread_mutex_unlock(&runtime->mutex);
    if (has_output && resd_write_client(runtime))
        resd_detach_client(runtime);
}

static void resd_handle_client_events(
    SparkModelResidentdRuntime *runtime, const struct pollfd *pfd, SparkStatus loop_status)
{
    uint32_t sub_processed = 0u;
    if (pfd->fd < 0 || pfd->fd != runtime->client.fd)
        return;
    if ((pfd->revents & POLLIN)) {
        if (resd_read_client(runtime, &sub_processed))
            resd_detach_client(runtime); else
            resd_flush_client(runtime);
    }
    if (!loop_status && pfd->fd == runtime->client.fd &&
        (pfd->revents & POLLOUT)) {
        if (resd_write_client(runtime))
            resd_detach_client(runtime);
    }
    if (pfd->fd == runtime->client.fd &&
        (pfd->revents & (POLLERR | POLLHUP | POLLNVAL)) != 0)
        resd_detach_client(runtime);
}

static SparkStatus resd_poll_step(
    SparkModelResidentdRuntime *runtime, struct pollfd *fds, uint32_t cap)
{
    uint32_t count = 0u;
    int32_t poll_rc;
    SparkStatus status = resd_progress(runtime);
    if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING)
        status = SPARK_STATUS_OK;
    if (status)
        return status;
    resd_flush_client(runtime);
    status = resd_build_poll_fds(runtime, fds, cap, &count);
    if (status)
        return status;
    poll_rc = poll(fds, count, resd_poll_timeout_ms(runtime));
    if (poll_rc < 0 && errno != EINTR)
        status = SPARK_STATUS_IO_ERROR;
    if (poll_rc > 0)
        if ((fds[0].revents & POLLIN))
        resd_accept_client(runtime);
    for (uint32_t ci = 0u; ci < 4u; ci++)
        if (fds[3u + ci].fd >= 0 && (fds[3u + ci].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) {
            resd_read_cand_slot(runtime, ci);
            resd_flush_client(runtime);
        }
    resd_handle_client_events(runtime, &fds[1], status);
    if ((fds[2].revents & POLLIN))
        {
    uint8_t values[64];
    while (read(runtime->wake_read_fd, values, sizeof values) > 0) {
    }
        }
    return status;
}

static SparkStatus resd_run(SparkModelResidentdRuntime *runtime)
{
    struct pollfd fds[7u + (2u * SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY)];
    uint32_t cap = (sizeof(fds) / sizeof(fds[0]));
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t failed_status = 0u;
    while (!resd_stop_flag &&
        !atomic_load(&runtime->failed_status) &&
        !status)
        status = resd_poll_step(runtime, fds, cap);
    failed_status = atomic_load(&runtime->failed_status);
    if (failed_status || status)
        resd_write_client(runtime);
    if (failed_status && !status)
        SPARK_RETURN((SparkStatus)failed_status);
    return status;
}

#if defined(__linux__)
static uint32_t resd_select_big_cores(
    const cpu_set_t *current, uint32_t cpus, uint32_t highest, uint32_t excl_top, cpu_set_t *out)
{
    uint32_t cpu = 0u, count = 0u;
    CPU_ZERO(out);
    for (cpu = 0u; cpu < cpus; cpu++) {
        uint32_t cap;
        if (!CPU_ISSET(cpu, current))
            continue;
        cap = node_cpu_capacity(cpu);
        if (cap * 10u >= highest * 9u && (!excl_top || cap < highest)) {
            CPU_SET(cpu, out);
            count++;
        }
    }
    return count;
}

static void resd_scan_cpu_bounds(
    const cpu_set_t *current, uint32_t cpus, uint32_t *high_out, uint32_t *low_out)
{
    uint32_t cpu = 0u, highest = 0u, lowest = UINT32_MAX;
    for (cpu = 0u; cpu < cpus; cpu++) {
        uint32_t cap;
        if (!CPU_ISSET(cpu, current))
            continue;
        cap = node_cpu_capacity(cpu);
        if (!cap)
            continue;
        if (cap > highest)
            highest = cap;
        if (cap < lowest)
            lowest = cap;
    }
    *high_out = highest;
    *low_out = lowest;
}

static void resd_pin_big_cores(void)
{
    int64_t configured = (int64_t)sysconf(_SC_NPROCESSORS_CONF);
    uint32_t cpus = (configured > 0 && configured < CPU_SETSIZE) ? configured : 0u;
    uint32_t highest = 0u, lowest = UINT32_MAX, count = 0u, excl_top = 1u;
    cpu_set_t current, set;
    if (cpus < 2u || sched_getaffinity(0, sizeof(current), &current) != 0)
        return;
    resd_scan_cpu_bounds(&current, cpus, &highest, &lowest);
    if (!highest || highest == lowest)
        return;
    count = resd_select_big_cores(&current, cpus, highest, 1u, &set);
    if (count < 2u) {
        excl_top = 0u;
        count = resd_select_big_cores(&current, cpus, highest, 0u, &set);
    }
    if (count) {
        int32_t rc = sched_setaffinity(0, sizeof(set), &set);
        fprintf(stderr,
            "model_residentd affinity=big_cores cpus=%u highest=%u lowest=%u excluded_top=%u rc=%" PRId32 "\n",
            count, highest, lowest, excl_top, rc);
    }
}
#else
static void resd_pin_big_cores(void)
{
}
#endif

static void resd_print_ready(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdConfiguration *cfg)
{
    const SparkModelServingRuntimeLimits *rl_ = &runtime->runtime_limits;
    const SparkPipelineRuntimeRankPlan *rp_ = &runtime->rank_plan;
    const SparkModelServingAdapterDescriptor *desc =
        runtime->adapter_library.adapter_interface.descriptor;
    if (cfg->socket_path) {
        printf(
            "model_residentd ready rank=%u stage=%u inflight=%u active=%u rows=%u "
            "resident=%u adapter=%s model=%s revision=%s unix=%s\n",
            rp_->rank_index, rp_->stage_index,
            rl_->max_inflight_submission_count,
            rl_->max_active_sequence_count,
            rl_->max_input_row_count,
            rl_->resident_sequence_capacity,
            desc->adapter_id, desc->model_id, desc->model_revision, cfg->socket_path);
    } else {
        printf(
            "model_residentd ready rank=%u stage=%u inflight=%u active=%u rows=%u "
            "resident=%u adapter=%s model=%s revision=%s tcp=%s:%u\n",
            rp_->rank_index, rp_->stage_index,
            rl_->max_inflight_submission_count,
            rl_->max_active_sequence_count,
            rl_->max_input_row_count,
            rl_->resident_sequence_capacity,
            desc->adapter_id, desc->model_id, desc->model_revision,
            cfg->listen_address, cfg->listen_port);
    }
    fflush(stdout);
}

static SparkStatus resd_load_and_validate(
    int32_t argc,
    char **argv,
    SparkModelResidentDeployment *deployment,
    SparkModelResidentdConfiguration *cfg)
{
    SparkModelResidentdLaunch launch;
    SparkStatus status = resd_parse_launch(argc, argv, &launch);
    if (!status)
        status = SparkModelResidentDeploymentLoad(launch.deployment_path, deployment);
    if (!status)
        status = resd_build_config(deployment, launch.rank_index, cfg);
    if (!status)
        status = resd_validate_dirs(cfg);
    if (status) {
        fprintf(stderr, "usage: %s --deployment PATH --rank-index N\n", (argv[0]));
        fprintf(stderr, "model_residentd deployment=%s\n", SparkStatusToString(status));
    }
    return status;
}

int main(int argument_count, char **arguments)
{
    SparkModelResidentDeployment deployment;
    SparkModelResidentdConfiguration cfg;
    SparkModelResidentdRuntime runtime;
    SparkStatus status = SPARK_STATUS_OK;
    SparkModelResidentDeploymentReset(&deployment);
    if (resd_load_and_validate(argument_count, arguments, &deployment, &cfg)) {
        SparkModelResidentDeploymentDestroy(&deployment);
        return 2;
    }
    signal(SIGINT, resd_on_signal);
    signal(SIGTERM, resd_on_signal);
    signal(SIGALRM, resd_on_alarm);
    resd_pin_big_cores();
    if (deployment.weightd_socket_path && deployment.weightd_socket_path[0] != '\0') {
        int32_t wd_rc = SparkModelResidentdPrepareWeightd(
            cfg.runtime_root, deployment.weightd_socket_path);
        if (wd_rc) {
            fprintf(stderr,
                "model_residentd weightd-required status=%" PRId32 " root=%s socket=%s: "
                "require one valid packs/*.sha256 and a supervised daemon; "
                "direct loading is disabled\n",
                wd_rc, cfg.runtime_root, deployment.weightd_socket_path);
            SparkModelResidentDeploymentDestroy(&deployment);
            return 1;
        }
    }
    status = resd_init_runtime(&runtime, &cfg);
    if (!status) {
        resd_print_ready(&runtime, &cfg);
        status = resd_run(&runtime);
        if (status) {
            fprintf(stderr,
                "model_residentd run=%s status=%u rank=%u stage=%u reason=%u "
                "submission=%" PRIu64 " kind=%u route_state=%u\n",
                SparkStatusToString(status), status, runtime.rank_plan.rank_index,
                runtime.rank_plan.stage_index, runtime.failed_reason,
                runtime.failed_submission_id, runtime.failed_work_kind, runtime.failed_route_state);
        }
        fprintf(stderr,
            "model_residentd_exit rank=%u stage=%u passes=%" PRIu64 " adapter_ops=%" PRIu64 " max_ops_per_pass=%u\n",
            runtime.rank_plan.rank_index, runtime.rank_plan.stage_index,
            runtime.progress_pass_count, runtime.adapter_op_count, runtime.adapter_op_max_per_pass);
    } else {
        alarm(60u);
        fprintf(stderr, "model_residentd initialize=%s status=%u phase=%s rank=%u stage=%u\n",
            SparkStatusToString(status), status,
            runtime.initialize_phase ? runtime.initialize_phase : "reset",
            cfg.rank_index, cfg.stage_index);
    }
    resd_destroy_runtime(&runtime, &cfg);
    alarm(0u);
    SparkModelResidentDeploymentDestroy(&deployment);
    return !status ? 0 : 1;
}
