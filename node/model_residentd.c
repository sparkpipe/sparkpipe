#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif

#include "node_cpu_capacity.h"
#include "model_residentd_io.h"

#include "model_residentd_route_helpers.h"

static SparkStatus resd_progress_route(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget)
{
    uint32_t step = 0u;
    for (step = 0u; step < 4u; step++) {
        uint32_t state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
        uint32_t again = 0u;
        SparkStatus status = SPARK_STATUS_OK;
        pthread_mutex_lock(&runtime->mutex);
        state = route->active != 0u ? route->state : SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
        pthread_mutex_unlock(&runtime->mutex);
        status = resd_dispatch_state(runtime, route, budget, state, &again);
        if (again == 0u) {
            return status;
        }
    }
    return SPARK_STATUS_OK;
}

static void resd_log_fairness(
    SparkModelResidentdRuntime *runtime, const SparkModelResidentdAdapterBudget *budget)
{
    uint64_t now_ns = 0u;
    if (budget->refused == 0u || budget->ops != 0u) {
        return;
    }
    now_ns = SparkMonotonicNs();
    if (runtime->fairness_log_ns == 0u ||
        now_ns - runtime->fairness_log_ns >= UINT64_C(1000000000)) {
        runtime->fairness_log_ns = now_ns;
        fprintf(stderr, "ROUTE-FAIRNESS adapter busy; routes queue fairly behind the active chain\n");
    }
}

static SparkStatus resd_progress_routes(
    SparkModelResidentdRuntime *runtime, uint32_t allow_adapter)
{
    SparkModelResidentdAdapterBudget budget;
    uint32_t cap_flags = runtime->adapter_library.adapter_interface.descriptor->capability_flags;
    uint32_t start = allow_adapter != 0u ? runtime->next_adapter_route : 0u;
    uint32_t offset = 0u;
    memset(&budget, 0, sizeof(budget));
    budget.allowed = allow_adapter;
    budget.serial =
        (cap_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_ASYNC_COMPLETION) != 0u ? 0u : 1u;
    for (offset = 0u; offset < runtime->route_capacity && budget.refused == 0u; offset++) {
        uint32_t index = (start + offset) % runtime->route_capacity;
        SparkStatus status = resd_progress_route(
            runtime, &runtime->routes[index], allow_adapter != 0u ? &budget : 0);
        if (status != SPARK_STATUS_OK) {
            fprintf(stderr,
                "ROUTE-ERROR-CONTAINED index=%u status=%s — fencing route, engine stays up\n",
                index, SparkStatusToString(status));
            pthread_mutex_lock(&runtime->mutex);
            if (runtime->routes[index].active != 0u) {
                (void)resd_fail_route_locked(&runtime->routes[index], status, 0u);
            }
            pthread_mutex_unlock(&runtime->mutex);
        }
        runtime->next_adapter_route = (index + 1u) % runtime->route_capacity;
        resd_log_fairness(runtime, &budget);
    }
    return SPARK_STATUS_OK;
}

static uint32_t resd_stuck_route_due(SparkModelResidentdRoute *route, uint64_t now_ns)
{
    if (route->active == 0u || route->active_since_ns == 0u ||
        now_ns - route->active_since_ns < UINT64_C(30000000000)) {
        return 0u;
    }
    if (route->state == route->last_reported_state && route->last_reported_ns != 0u &&
        now_ns - route->last_reported_ns < UINT64_C(60000000000)) {
        return 0u;
    }
    route->last_reported_state = route->state;
    route->last_reported_ns = now_ns;
    return 1u;
}

static void resd_print_stuck_route(
    const SparkModelResidentdRoute *route, uint64_t now_ns, uint32_t fifo_position)
{
    int32_t first_slot = route->submission.active_sequence_count != 0u ?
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
    uint32_t index = 0u;
    uint32_t position = 0u;
    uint32_t reported = 0u;
    pthread_mutex_lock(&runtime->mutex);
    index = runtime->committed_fifo_head;
    while (index != 0u && position < runtime->route_capacity) {
        SparkModelResidentdRoute *route = &runtime->routes[index - 1u];
        if (resd_stuck_route_due(route, now_ns) != 0u) {
            resd_print_stuck_route(route, now_ns, position);
            reported++;
        }
        index = route->committed_fifo_next;
        position++;
    }
    for (index = 0u; index < runtime->route_capacity; index++) {
        SparkModelResidentdRoute *route = &runtime->routes[index];
        if (route->committed_fifo_queued == 0u && resd_stuck_route_due(route, now_ns) != 0u) {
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
    if (runtime->routes == 0) {
        return;
    }
    if (runtime->last_stuck_scan_ns != 0u &&
        now_ns - runtime->last_stuck_scan_ns < UINT64_C(10000000000)) {
        return;
    }
    runtime->last_stuck_scan_ns = now_ns;
    (void)resd_report_stuck_at(runtime, now_ns);
}

static SparkStatus resd_progress_reset(SparkModelResidentdRuntime *runtime)
{
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t index = 0u;
    if (runtime->client.pending_client_reset == 0u) {
        return resd_finish_hello(runtime);
    }
    pthread_mutex_lock(&runtime->mutex);
    for (index = 0u; index < runtime->route_capacity; index++) {
        if (runtime->routes[index].active != 0u) {
            pthread_mutex_unlock(&runtime->mutex);
            return SPARK_STATUS_OK;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (runtime->adapter_library.adapter_interface.reset == 0) {
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    status = runtime->adapter_library.adapter_interface.reset(
        runtime->adapter_state, runtime->client.pending_client_reset);
    if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) {
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        atomic_store(&runtime->failed_status, status);
        SPARK_RETURN(status);
    }
    pthread_mutex_lock(&runtime->mutex);
    for (index = 0u; index < runtime->runtime_limits.resident_sequence_capacity; index++) {
        memset(&runtime->sequence_slots[index], 0, sizeof(runtime->sequence_slots[index]));
    }
    runtime->client.pending_client_reset = 0u;
    runtime->client.reset_done = 1u;
    pthread_mutex_unlock(&runtime->mutex);
    return resd_finish_hello(runtime);
}

static SparkStatus resd_log_stage_err(
    const SparkModelResidentdRuntime *runtime, const char *stage, SparkStatus status)
{
    if (status != SPARK_STATUS_OK) {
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
        if (ops > (uint64_t)runtime->adapter_op_max_per_pass) {
            runtime->adapter_op_max_per_pass = (uint32_t)ops;
        }
    }
    runtime->progress_pass_count++;
    status = resd_log_stage_err(runtime, "routes-adapter", status);
    if (status == SPARK_STATUS_OK) {
        status = runtime->adapter_library.adapter_interface.progress(
            runtime->adapter_state, SPARK_MODEL_RESIDENTD_PROGRESS_STEPS);
        if (status == SPARK_STATUS_BUSY) {
            status = SPARK_STATUS_OK;
        }
    }
    return status;
}

static SparkStatus resd_progress(SparkModelResidentdRuntime *runtime)
{
    SparkStatus status = SPARK_STATUS_OK;
    resd_report_stuck(runtime);
    status = resd_abort_prepared(runtime);
    if (status == SPARK_STATUS_OK) {
        status = resd_progress_reset(runtime);
    }
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    status = resd_log_stage_err(runtime, "routes-pre", resd_progress_routes(runtime, 0u));
    if (status == SPARK_STATUS_OK) {
        status = resd_log_stage_err(
            runtime, "input-transport-pre",
            resd_progress_transport(runtime, runtime->input_transport, 1u));
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_log_stage_err(
            runtime, "output-transport-pre",
            resd_progress_transport(runtime, runtime->output_transport, 0u));
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_log_stage_err(runtime, "routes-mid", resd_progress_routes(runtime, 0u));
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_run_adapter_pass(runtime);
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_log_stage_err(
            runtime, "input-transport-post",
            resd_progress_transport(runtime, runtime->input_transport, 1u));
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_log_stage_err(
            runtime, "output-transport-post",
            resd_progress_transport(runtime, runtime->output_transport, 0u));
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_log_stage_err(runtime, "routes-final", resd_progress_routes(runtime, 0u));
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_append_trans_fds(
    SparkHiddenTransportSession *session, struct pollfd *fds, uint32_t capacity, uint32_t *count)
{
    SparkHiddenTransportPollDescriptor descs[SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY];
    uint32_t desc_count = 0u;
    uint32_t index = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    if (session == 0) {
        return SPARK_STATUS_OK;
    }
    status = SparkHiddenTransportGetPollDescriptors(
        session, descs, SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY, &desc_count);
    for (index = 0u; status == SPARK_STATUS_OK && index < desc_count; index++) {
        if (*count >= capacity) {
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        fds[*count].fd = descs[index].fd;
        fds[*count].events = 0;
        if ((descs[index].events & SPARK_HIDDEN_TRANSPORT_POLL_READ) != 0u) {
            fds[*count].events |= POLLIN;
        }
        if ((descs[index].events & SPARK_HIDDEN_TRANSPORT_POLL_WRITE) != 0u) {
            fds[*count].events |= POLLOUT;
        }
        (*count)++;
    }
    SPARK_RETURN(status);
}

static SparkStatus resd_build_poll_fds(
    SparkModelResidentdRuntime *runtime, struct pollfd *fds, uint32_t capacity, uint32_t *count_out)
{
    uint32_t count = 7u;
    uint32_t ci;
    SparkStatus status = SPARK_STATUS_OK;
    if (capacity < 7u) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    resd_expire_cands(runtime, SparkMonotonicNs());
    memset(fds, 0, capacity * sizeof(fds[0]));
    fds[0].fd = runtime->listen_fd;
    fds[0].events = resd_has_cand_slot(runtime) != 0u ? POLLIN : 0;
    pthread_mutex_lock(&runtime->mutex);
    fds[1].fd = runtime->client.fd;
    if (runtime->client.fd >= 0 && runtime->client.close_after_output == 0u) {
        fds[1].events = POLLIN;
    }
    if (runtime->client.fd >= 0 && runtime->client.output_count != 0u) {
        fds[1].events |= POLLOUT;
    }
    pthread_mutex_unlock(&runtime->mutex);
    fds[2].fd = runtime->wake_read_fd;
    fds[2].events = POLLIN;
    fds[3].fd = runtime->candidate_fd;
    fds[3].events = runtime->candidate_fd >= 0 ? POLLIN : 0;
    for (ci = 0u; ci < 3u; ci++) {
        fds[4u + ci].fd = runtime->extra_cand_fds[ci];
        fds[4u + ci].events = runtime->extra_cand_fds[ci] >= 0 ? POLLIN : 0;
    }
    status = resd_append_trans_fds(runtime->input_transport, fds, capacity, &count);
    if (status == SPARK_STATUS_OK) {
        status = resd_append_trans_fds(runtime->output_transport, fds, capacity, &count);
    }
    *count_out = count;
    SPARK_RETURN(status);
}

static void resd_drain_wake(SparkModelResidentdRuntime *runtime)
{
    uint8_t values[64];
    while (read(runtime->wake_read_fd, values, sizeof(values)) > 0) {
    }
}

static int32_t resd_poll_timeout_ms(SparkModelResidentdRuntime *runtime)
{
    uint32_t active = 0u;
    uint32_t index = 0u;
    pthread_mutex_lock(&runtime->mutex);
    for (index = 0u; active == 0u && index < runtime->route_capacity; index++) {
        active = runtime->routes[index].active;
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (active != 0u || runtime->client.pending_client_reset != 0u) {
        return 1;
    }
    return resd_any_cand_open(runtime) != 0u ? 50 : 1000;
}

static void resd_flush_client(SparkModelResidentdRuntime *runtime)
{
    uint32_t has_output = 0u;
    pthread_mutex_lock(&runtime->mutex);
    has_output = (runtime->client.fd >= 0 && runtime->client.output_count != 0u) ? 1u : 0u;
    pthread_mutex_unlock(&runtime->mutex);
    if (has_output != 0u && resd_write_client(runtime) != SPARK_STATUS_OK) {
        resd_detach_client(runtime);
    }
}

static void resd_handle_client_events(
    SparkModelResidentdRuntime *runtime, const struct pollfd *pfd, SparkStatus loop_status)
{
    uint32_t sub_processed = 0u;
    if (pfd->fd < 0 || pfd->fd != runtime->client.fd) {
        return;
    }
    if ((pfd->revents & POLLIN) != 0) {
        if (resd_read_client(runtime, &sub_processed) != SPARK_STATUS_OK) {
            resd_detach_client(runtime);
        } else {
            resd_flush_client(runtime);
        }
    }
    if (loop_status == SPARK_STATUS_OK && pfd->fd == runtime->client.fd &&
        (pfd->revents & POLLOUT) != 0) {
        if (resd_write_client(runtime) != SPARK_STATUS_OK) {
            resd_detach_client(runtime);
        }
    }
    if (pfd->fd == runtime->client.fd &&
        (pfd->revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        resd_detach_client(runtime);
    }
}

static void resd_dispatch_poll_fds(
    SparkModelResidentdRuntime *runtime, const struct pollfd *fds, SparkStatus loop_status)
{
    if ((fds[0].revents & POLLIN) != 0) {
        resd_accept_client(runtime);
    }
    if (fds[3].fd >= 0 && (fds[3].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) != 0) {
        resd_read_candidate(runtime);
        resd_flush_client(runtime);
    }
    {
        uint32_t ci;
        for (ci = 0u; ci < 3u; ci++) {
            int16_t rev = fds[4u + ci].revents;
            if (fds[4u + ci].fd >= 0 && (rev & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) != 0) {
                resd_read_extra_cand(runtime, ci);
                resd_flush_client(runtime);
            }
        }
    }
    resd_handle_client_events(runtime, &fds[1], loop_status);
    if ((fds[2].revents & POLLIN) != 0) {
        resd_drain_wake(runtime);
    }
}

static SparkStatus resd_poll_step(
    SparkModelResidentdRuntime *runtime, struct pollfd *fds, uint32_t cap)
{
    uint32_t count = 0u;
    int32_t poll_rc = 0;
    SparkStatus status = resd_progress(runtime);
    if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) {
        status = SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    resd_flush_client(runtime);
    status = resd_build_poll_fds(runtime, fds, cap, &count);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    poll_rc = poll(fds, count, resd_poll_timeout_ms(runtime));
    if (poll_rc < 0 && errno != EINTR) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (poll_rc > 0) {
        resd_dispatch_poll_fds(runtime, fds, status);
    }
    return status;
}

static SparkStatus resd_run(SparkModelResidentdRuntime *runtime)
{
    struct pollfd fds[7u + (2u * SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY)];
    uint32_t cap = (uint32_t)(sizeof(fds) / sizeof(fds[0]));
    SparkStatus status = SPARK_STATUS_OK;
    uint32_t failed_status = 0u;
    while (resd_stop_flag == 0 &&
        atomic_load(&runtime->failed_status) == SPARK_STATUS_OK &&
        status == SPARK_STATUS_OK) {
        status = resd_poll_step(runtime, fds, cap);
    }
    failed_status = atomic_load(&runtime->failed_status);
    if (failed_status != SPARK_STATUS_OK || status != SPARK_STATUS_OK) {
        (void)resd_write_client(runtime);
    }
    if (failed_status != SPARK_STATUS_OK && status == SPARK_STATUS_OK) {
        SPARK_RETURN((SparkStatus)failed_status);
    }
    SPARK_RETURN(status);
}

#if defined(__linux__)
static uint32_t resd_select_big_cores(
    const cpu_set_t *current, uint32_t cpus, uint32_t highest, uint32_t excl_top, cpu_set_t *out)
{
    uint32_t cpu = 0u;
    uint32_t count = 0u;
    CPU_ZERO(out);
    for (cpu = 0u; cpu < cpus; cpu++) {
        uint32_t cap = 0u;
        if (!CPU_ISSET(cpu, current)) {
            continue;
        }
        cap = node_cpu_capacity(cpu);
        if (cap * 10u >= highest * 9u && (excl_top == 0u || cap < highest)) {
            CPU_SET(cpu, out);
            count++;
        }
    }
    return count;
}

static void resd_scan_cpu_bounds(
    const cpu_set_t *current, uint32_t cpus, uint32_t *high_out, uint32_t *low_out)
{
    uint32_t cpu = 0u;
    uint32_t highest = 0u;
    uint32_t lowest = UINT32_MAX;
    for (cpu = 0u; cpu < cpus; cpu++) {
        uint32_t cap = 0u;
        if (!CPU_ISSET(cpu, current)) {
            continue;
        }
        cap = node_cpu_capacity(cpu);
        if (cap == 0u) {
            continue;
        }
        if (cap > highest) {
            highest = cap;
        }
        if (cap < lowest) {
            lowest = cap;
        }
    }
    *high_out = highest;
    *low_out = lowest;
}

static void resd_pin_big_cores(void)
{
    int64_t configured = (int64_t)sysconf(_SC_NPROCESSORS_CONF);
    uint32_t cpus = (configured > 0 && configured < CPU_SETSIZE) ? (uint32_t)configured : 0u;
    uint32_t highest = 0u;
    uint32_t lowest = UINT32_MAX;
    uint32_t count = 0u;
    uint32_t excl_top = 1u;
    cpu_set_t current;
    cpu_set_t set;
    if (cpus < 2u || sched_getaffinity(0, sizeof(current), &current) != 0) {
        return;
    }
    resd_scan_cpu_bounds(&current, cpus, &highest, &lowest);
    if (highest == 0u || highest == lowest) {
        return;
    }
    count = resd_select_big_cores(&current, cpus, highest, 1u, &set);
    if (count < 2u) {
        excl_top = 0u;
        count = resd_select_big_cores(&current, cpus, highest, 0u, &set);
    }
    if (count != 0u) {
        int32_t rc = (int32_t)sched_setaffinity(0, sizeof(set), &set);
        fprintf(stderr,
            "model_residentd affinity=big_cores cpus=%u highest=%u lowest=%u "
            "excluded_top=%u rc=%" PRId32 "\n",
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
    const SparkModelServingAdapterDescriptor *desc =
        runtime->adapter_library.adapter_interface.descriptor;
    if (cfg->socket_path != 0) {
        printf(
            "model_residentd ready rank=%u stage=%u inflight=%u active=%u rows=%u "
            "resident=%u adapter=%s model=%s revision=%s unix=%s\n",
            runtime->rank_plan.rank_index, runtime->rank_plan.stage_index,
            runtime->runtime_limits.max_inflight_submission_count,
            runtime->runtime_limits.max_active_sequence_count,
            runtime->runtime_limits.max_input_row_count,
            runtime->runtime_limits.resident_sequence_capacity,
            desc->adapter_id, desc->model_id, desc->model_revision, cfg->socket_path);
    } else {
        printf(
            "model_residentd ready rank=%u stage=%u inflight=%u active=%u rows=%u "
            "resident=%u adapter=%s model=%s revision=%s tcp=%s:%u\n",
            runtime->rank_plan.rank_index, runtime->rank_plan.stage_index,
            runtime->runtime_limits.max_inflight_submission_count,
            runtime->runtime_limits.max_active_sequence_count,
            runtime->runtime_limits.max_input_row_count,
            runtime->runtime_limits.resident_sequence_capacity,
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
    if (status == SPARK_STATUS_OK) {
        status = SparkModelResidentDeploymentLoad(launch.deployment_path, deployment);
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_build_config(deployment, launch.rank_index, cfg);
    }
    if (status == SPARK_STATUS_OK) {
        status = resd_validate_dirs(cfg);
    }
    if (status != SPARK_STATUS_OK) {
        resd_usage(argv[0]);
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
    if (resd_load_and_validate(argument_count, arguments, &deployment, &cfg) != SPARK_STATUS_OK) {
        SparkModelResidentDeploymentDestroy(&deployment);
        return 2;
    }
    signal(SIGINT, resd_on_signal);
    signal(SIGTERM, resd_on_signal);
    signal(SIGALRM, resd_on_alarm);
    resd_pin_big_cores();
    if (deployment.weightd_socket_path != 0 && deployment.weightd_socket_path[0] != '\0') {
        int32_t wd_rc = SparkModelResidentdPrepareWeightd(
            cfg.runtime_root, deployment.weightd_socket_path);
        if (wd_rc != 0) {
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
    if (status == SPARK_STATUS_OK) {
        resd_print_ready(&runtime, &cfg);
        status = resd_run(&runtime);
        if (status != SPARK_STATUS_OK) {
            fprintf(stderr,
                "model_residentd run=%s status=%u rank=%u stage=%u reason=%u "
                "submission=%" PRIu64 " kind=%u route_state=%u\n",
                SparkStatusToString(status), (uint32_t)status, runtime.rank_plan.rank_index,
                runtime.rank_plan.stage_index, runtime.failed_reason,
                runtime.failed_submission_id, runtime.failed_work_kind, runtime.failed_route_state);
        }
        fprintf(stderr,
            "model_residentd_exit rank=%u stage=%u passes=%" PRIu64 " adapter_ops=%" PRIu64 " "
            "max_ops_per_pass=%u\n",
            runtime.rank_plan.rank_index, runtime.rank_plan.stage_index,
            runtime.progress_pass_count, runtime.adapter_op_count, runtime.adapter_op_max_per_pass);
    } else {
        alarm(60u);
        fprintf(stderr, "model_residentd initialize=%s status=%u phase=%s rank=%u stage=%u\n",
            SparkStatusToString(status), (uint32_t)status,
            runtime.initialize_phase != 0 ? runtime.initialize_phase : "reset",
            cfg.rank_index, cfg.stage_index);
    }
    resd_destroy_runtime(&runtime, &cfg);
    alarm(0u);
    SparkModelResidentDeploymentDestroy(&deployment);
    return status == SPARK_STATUS_OK ? 0 : 1;
}
