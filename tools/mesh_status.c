#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_weightd.h"
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MESH_STATUS_EXIT_MET 0
#define MESH_STATUS_EXIT_FAULT 1
#define MESH_STATUS_EXIT_USAGE 2
#define MESH_STATUS_EXIT_TIMEOUT 3
#define MESH_STATUS_EXIT_MIXED 4
#define MESH_STATUS_EXIT_LANE_CONFLICT 5
#define MESH_STATUS_EXIT_ABSENT 6
#define MESH_STATUS_EXIT_DISABLED 7
#define MESH_STATUS_EXIT_UNRESPONSIVE 8
#define MESH_STATUS_EXIT_DEGRADED 9
#define MESH_STATUS_POLL_NS UINT64_C(250000000)
#define MESH_STATUS_ATTEMPT_NS UINT64_C(2000000000)
#define MESH_STATUS_ATTEMPT_MIN_NS UINT64_C(100000000)
#define MESH_STATUS_NO_LANE UINT32_MAX

static const char *const ms_counter_names[SPARK_WEIGHTD_MESH_STATUS_COUNTERS] = {
    "trywire", "record_failures", "record_invalid", "wire_failures",
    "rewires", "unready", "repairs", "cq_ok", "cq_err",
    "peer_resets", "peer_reset_bits", "lane_resets"
};
static const char *const ms_peer_names[] = {
    "absent", "self", "no_record", "record_rejected",
    "record_invalid", "wire_failed", "wired"
};
static const char *const ms_busy_names[] = {
    "none", "activity", "rpc", "buffer", "pending", "wait", "doorbell"
};

typedef struct MsOptions {
    const char *socket_path;
    uint32_t timeout;
    uint32_t mask;
    uint32_t lane;
} MsOptions;

typedef struct MsWaitState {
    const char *socket_path;
    uint64_t started;
    uint64_t deadline;
    uint64_t gen;
    uint32_t mask;
    uint32_t lane;
    uint32_t outcome;
    uint32_t answered;
    SparkWeightdIpcMeshStatusResult res;
} MsWaitState;

static uint64_t ms_now(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        return 0u;
    }
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static int32_t ms_parse_u32(const char *text, uint64_t low, uint64_t high, uint32_t *val)
{
    char *end = 0;
    uint64_t parsed;
    if (text == 0 || text[0] == '\0' || text[0] == '-' || text[0] == '+') {
        return 0;
    }
    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || *end != '\0' || parsed < low || parsed > high) {
        return 0;
    }
    *val = (uint32_t)parsed;
    return 1;
}

static void ms_state_text(uint32_t state, char *text, size_t bytes)
{
    static const char *const names[] = {"disabled", "wiring", "ready"};
    if (state < sizeof(names) / sizeof(names[0])) {
        (void)snprintf(text, bytes, "%s", names[state]);
    } else {
        (void)snprintf(text, bytes, "unknown(%u)", state);
    }
}

static void ms_peer_text(uint32_t state, char *text, size_t bytes)
{
    if (state < sizeof(ms_peer_names) / sizeof(ms_peer_names[0])) {
        (void)snprintf(text, bytes, "%s", ms_peer_names[state]);
    } else {
        (void)snprintf(text, bytes, "unknown(%u)", state);
    }
}

static const char *ms_busy_text(uint32_t reason)
{
    if (reason < sizeof(ms_busy_names) / sizeof(ms_busy_names[0])) {
        return ms_busy_names[reason];
    }
    return "unknown";
}

static uint32_t ms_degraded(const SparkWeightdIpcMeshStatusResult *res, uint32_t mask)
{
    uint32_t rank;
    uint32_t degraded = 0u;
    for (rank = 0u; rank < SPARK_WEIGHTD_MESH_RANKS; rank++) {
        if ((mask & (1u << rank)) != 0u && rank != res->local_rank &&
            res->peers[rank].state == SPARK_WEIGHTD_MESH_PEER_WIRED &&
            (res->peers[rank].qp_flags & SPARK_WEIGHTD_MESH_PEER_QP_DEGRADED) != 0u) {
            degraded |= 1u << rank;
        }
    }
    return degraded;
}

static void ms_print_peers(const SparkWeightdIpcMeshStatusResult *res)
{
    char text[32];
    uint32_t i;
    printf("},\"peers\":[");
    for (i = 0u; i < SPARK_WEIGHTD_MESH_RANKS; i++) {
        const SparkWeightdMeshPeerStatus *p = &res->peers[i];
        const char *second = (p->qp_flags & SPARK_WEIGHTD_MESH_PEER_QP_PAIR_LINK) != 0u
            ? "true" : "false";
        const char *deg = (p->qp_flags & SPARK_WEIGHTD_MESH_PEER_QP_DEGRADED) != 0u
            ? "true" : "false";
        ms_peer_text(p->state, text, sizeof(text));
        printf("%s{\"rank\":%u,\"state\":\"%s\",\"record_status\":\"%s\","
            "\"qp_flags\":%u,\"second_port\":%s,\"degraded\":%s,"
            "\"wired_boot_ns\":%" PRIu64 ",\"record_boot_ns\":%" PRIu64 ","
            "\"since_mono_ns\":%" PRIu64 ",\"last_ok_mono_ns\":%" PRIu64 ","
            "\"last_err_mono_ns\":%" PRIu64 ",\"send_pending\":%u,"
            "\"rpc_pending\":%u,\"cq_err_since_ok\":%u}",
            i != 0u ? "," : "", i, text,
            SparkStatusToString((SparkStatus)p->record_status),
            p->qp_flags, second, deg,
            p->wired_boot_ns, p->record_boot_ns,
            p->since_mono_ns, p->last_ok_mono_ns,
            p->last_err_mono_ns,
            p->send_pending, p->rpc_pending, p->cq_err_since_ok);
    }
}

static void ms_print_lanes(const SparkWeightdIpcMeshStatusResult *res)
{
    uint32_t i;
    uint32_t r;
    printf("],\"lanes\":[");
    for (i = 0u; i < SPARK_WEIGHTD_MESH_MAX_LANES; i++) {
        const SparkWeightdMeshLaneStatus *ln = &res->lanes[i];
        printf("%s{\"lane\":%u,\"configured\":%s,\"owned\":%s,\"quarantined\":%s,\"ranks\":[",
            i != 0u ? "," : "", i,
            (ln->flags & SPARK_WEIGHTD_MESH_LANE_CONFIGURED) != 0u ? "true" : "false",
            (ln->flags & SPARK_WEIGHTD_MESH_LANE_OWNED) != 0u ? "true" : "false",
            (ln->flags & SPARK_WEIGHTD_MESH_LANE_QUARANTINED) != 0u ? "true" : "false");
        for (r = 0u; r < ln->rank_count && r < SPARK_WEIGHTD_MESH_RANKS; r++) {
            uint32_t pr = (uint32_t)((ln->packed_ranks >> (4u * r)) & 0xfu);
            printf("%s%u", r != 0u ? "," : "", pr);
        }
        printf("],\"local_rank\":%u,\"physical_mask\":\"0x%04x\",\"activity\":%u,"
            "\"failed_cells\":%u,\"pending_cells\":%u,\"configure_status\":\"%s\","
            "\"busy_reason\":\"%s\",\"busy_index\":%u}",
            ln->local_rank, ln->physical_mask, ln->activity, ln->failed_cells,
            ln->pending_cells, SparkStatusToString((SparkStatus)ln->configure_status),
            ms_busy_text(ln->busy_reason), ln->busy_index);
    }
    printf("]}\n");
}

static void ms_print_json(const SparkWeightdIpcMeshStatusResult *res)
{
    char text[32];
    uint32_t i;
    ms_state_text(res->mesh_state, text, sizeof(text));
    printf("{\"status\":\"%s\",\"layout\":%u,\"layout_compat\":%u,"
        "\"mesh_state\":\"%s\",\"pid\":%u,\"rank\":%u,"
        "\"rank_mask\":\"0x%04x\",\"wired_mask\":\"0x%04x\",",
        SparkStatusToString((SparkStatus)res->status), res->layout,
        res->layout_compat, text, res->pid, res->local_rank,
        res->rank_mask, res->wired_mask);
    if (res->pair_rank == UINT32_MAX) {
        printf("\"pair_rank\":null,");
    } else {
        printf("\"pair_rank\":%u,", res->pair_rank);
    }
    printf("\"degraded_mask\":\"0x%04x\",\"daemon_generation\":%" PRIu64 ","
        "\"boot_ns\":%" PRIu64 ",\"mesh_generation\":%" PRIu64 ","
        "\"now_mono_ns\":%" PRIu64 ",\"ready_since_mono_ns\":%" PRIu64 ",\"counters\":{",
        ms_degraded(res, 0xffffu), res->daemon_generation,
        res->boot_ns, res->mesh_generation,
        res->now_mono_ns, res->ready_since_mono_ns);
    for (i = 0u; i < SPARK_WEIGHTD_MESH_STATUS_COUNTERS; i++) {
        printf("%s\"%s\":%" PRIu64, i != 0u ? "," : "", ms_counter_names[i],
            res->counters[i]);
    }
    ms_print_peers(res);
    ms_print_lanes(res);
}

static void ms_print_unmet(
    const SparkWeightdIpcMeshStatusResult *res,
    uint32_t mask,
    uint32_t lane)
{
    char text[32];
    uint32_t rank;
    uint32_t missing = (mask | res->rank_mask) & ~res->wired_mask;
    ms_state_text(res->mesh_state, text, sizeof(text));
    fprintf(stderr, "MESH-STATUS-TIMEOUT state=%s missing=0x%04x\n", text, missing);
    for (rank = 0u; rank < SPARK_WEIGHTD_MESH_RANKS; rank++) {
        const SparkWeightdMeshPeerStatus *p = &res->peers[rank];
        uint64_t age_ms = 0ull;
        if ((missing & (1u << rank)) == 0u) {
            continue;
        }
        if (res->now_mono_ns > p->since_mono_ns && p->since_mono_ns != 0u) {
            age_ms = (res->now_mono_ns - p->since_mono_ns) / UINT64_C(1000000);
        }
        ms_peer_text(p->state, text, sizeof(text));
        fprintf(stderr,
            "MESH-STATUS-PEER rank=%u state=%s record_status=%s "
            "wired_boot_ns=%" PRIu64 " record_boot_ns=%" PRIu64
            " age_ms=%" PRIu64 " cq_err_since_ok=%u\n",
            rank, text, SparkStatusToString((SparkStatus)p->record_status),
            p->wired_boot_ns, p->record_boot_ns, age_ms, p->cq_err_since_ok);
    }
    if (lane != MESH_STATUS_NO_LANE) {
        fprintf(stderr,
            "MESH-STATUS-LANE lane=%u flags=%u physical_mask=0x%04x "
            "configure_status=%s busy_reason=%s busy_index=%u\n",
            lane, res->lanes[lane].flags, res->lanes[lane].physical_mask,
            SparkStatusToString((SparkStatus)res->lanes[lane].configure_status),
            ms_busy_text(res->lanes[lane].busy_reason), res->lanes[lane].busy_index);
    }
}

static int32_t ms_outcome_exit(uint32_t outcome, const char *socket_path)
{
    switch (outcome) {
        case SPARK_WEIGHTD_MESH_QUERY_ABSENT:
            fprintf(stderr, "MESH-STATUS-ABSENT socket=%s\n", socket_path);
            return MESH_STATUS_EXIT_ABSENT;
        case SPARK_WEIGHTD_MESH_QUERY_UNRESPONSIVE:
            fprintf(stderr, "MESH-STATUS-UNRESPONSIVE socket=%s\n", socket_path);
            return MESH_STATUS_EXIT_UNRESPONSIVE;
        case SPARK_WEIGHTD_MESH_QUERY_UNSERVED:
        case SPARK_WEIGHTD_MESH_QUERY_INCOMPATIBLE:
            fprintf(stderr, "MESH-STATUS-MIXED-VERSION socket=%s outcome=%u\n",
                socket_path, outcome);
            return MESH_STATUS_EXIT_MIXED;
        default:
            fprintf(stderr, "MESH-STATUS-FAULT socket=%s\n", socket_path);
            return MESH_STATUS_EXIT_FAULT;
    }
}

static int32_t ms_met(const SparkWeightdIpcMeshStatusResult *res, uint32_t mask, uint32_t lane)
{
    if (res->status != SPARK_STATUS_OK ||
        res->mesh_state != SPARK_WEIGHTD_MESH_STATE_READY ||
        (mask & ~res->wired_mask) != 0u) {
        return 0;
    }
    if (lane == MESH_STATUS_NO_LANE) {
        return 1;
    }
    return (res->lanes[lane].flags &
            (SPARK_WEIGHTD_MESH_LANE_OWNED | SPARK_WEIGHTD_MESH_LANE_QUARANTINED)) == 0u &&
        res->lanes[lane].configure_status == SPARK_STATUS_OK;
}

static int32_t ms_report_degraded(const SparkWeightdIpcMeshStatusResult *res, uint32_t mask)
{
    uint32_t degraded = ms_degraded(res, mask);
    uint32_t rank;
    fprintf(stderr,
        "MESH-STATUS-DEGRADED rank=%u mask=0x%04x wired=0x%04x degraded=0x%04x\n",
        res->local_rank, mask, res->wired_mask, degraded);
    for (rank = 0u; rank < SPARK_WEIGHTD_MESH_RANKS; rank++) {
        if ((degraded & (1u << rank)) != 0u) {
            const char *port =
                (res->peers[rank].qp_flags & SPARK_WEIGHTD_MESH_PEER_QP_PAIR_LINK) != 0u
                ? "second" : "first";
            fprintf(stderr, "MESH-STATUS-DEGRADED-PEER rank=%u port=%s\n", rank, port);
        }
    }
    return MESH_STATUS_EXIT_DEGRADED;
}

static int32_t ms_check_answer(
    const SparkWeightdIpcMeshStatusResult *res,
    const char *socket_path,
    uint32_t mask,
    uint32_t lane,
    uint64_t *gen_io)
{
    uint32_t self = 1u << res->local_rank;
    if (res->status == SPARK_STATUS_INVALID_ARGUMENT) {
        return ms_outcome_exit(SPARK_WEIGHTD_MESH_QUERY_FAULT, socket_path);
    }
    if (res->status == SPARK_STATUS_UNSUPPORTED ||
        res->mesh_state == SPARK_WEIGHTD_MESH_STATE_DISABLED) {
        fprintf(stderr, "MESH-STATUS-DISABLED socket=%s status=%s\n",
            socket_path, SparkStatusToString((SparkStatus)res->status));
        return MESH_STATUS_EXIT_DISABLED;
    }
    if (*gen_io != 0u && res->daemon_generation != *gen_io) {
        fprintf(stderr, "MESH-STATUS-DAEMON-RESTART previous=%" PRIu64 " current=%" PRIu64 "\n",
            *gen_io, res->daemon_generation);
    }
    *gen_io = res->daemon_generation;
    if ((mask & ~res->rank_mask) != 0u) {
        fprintf(stderr, "MESH-STATUS-USAGE mask=0x%04x outside rank_mask=0x%04x\n",
            mask, res->rank_mask);
        return MESH_STATUS_EXIT_USAGE;
    }
    if (lane != MESH_STATUS_NO_LANE &&
        (res->lanes[lane].flags & SPARK_WEIGHTD_MESH_LANE_CONFIGURED) != 0u &&
        (res->lanes[lane].physical_mask | self) != (mask | self)) {
        fprintf(stderr, "MESH-STATUS-LANE-CONFLICT lane=%u physical_mask=0x%04x requested=0x%04x\n",
            lane, res->lanes[lane].physical_mask, mask);
        return MESH_STATUS_EXIT_LANE_CONFLICT;
    }
    if (ms_met(res, mask, lane) != 0) {
        if (ms_degraded(res, mask) != 0u) {
            return ms_report_degraded(res, mask);
        }
        return MESH_STATUS_EXIT_MET;
    }
    return -1;
}

static void ms_sleep_until(uint64_t deadline)
{
    uint64_t now = ms_now();
    if (now < deadline) {
        uint64_t rem = deadline - now;
        uint64_t wait_ns = rem < MESH_STATUS_POLL_NS ? rem : MESH_STATUS_POLL_NS;
        struct timespec pause;
        pause.tv_sec = (time_t)(wait_ns / UINT64_C(1000000000));
        pause.tv_nsec = (int64_t)(wait_ns % UINT64_C(1000000000));
        (void)nanosleep(&pause, 0);
    }
}

static void ms_print_ready(const MsWaitState *state)
{
    uint64_t waited_ms = (ms_now() - state->started) / UINT64_C(1000000);
    printf("MESH-STATUS-READY rank=%u mask=0x%04x wired=0x%04x "
        "daemon_generation=%" PRIu64 " boot_ns=%" PRIu64
        " mesh_generation=%" PRIu64 " waited_ms=%" PRIu64 "\n",
        state->res.local_rank, state->mask, state->res.wired_mask,
        state->res.daemon_generation, state->res.boot_ns,
        state->res.mesh_generation, waited_ms);
}

static int32_t ms_wait_step(MsWaitState *state)
{
    uint64_t now = ms_now();
    uint64_t att = state->deadline > now ? state->deadline - now : 0u;
    int32_t rc;
    att = att < MESH_STATUS_ATTEMPT_NS ? att : MESH_STATUS_ATTEMPT_NS;
    att = att > MESH_STATUS_ATTEMPT_MIN_NS ? att : MESH_STATUS_ATTEMPT_MIN_NS;
    (void)SparkWeightdMeshStatusQuery(state->socket_path, att, &state->res, &state->outcome);
    if (state->outcome == SPARK_WEIGHTD_MESH_QUERY_UNSERVED ||
        state->outcome == SPARK_WEIGHTD_MESH_QUERY_INCOMPATIBLE ||
        state->outcome == SPARK_WEIGHTD_MESH_QUERY_FAULT) {
        return ms_outcome_exit(state->outcome, state->socket_path);
    }
    state->answered = state->outcome == SPARK_WEIGHTD_MESH_QUERY_ANSWERED ? 1u : 0u;
    if (state->answered == 0u) {
        return -1;
    }
    rc = ms_check_answer(&state->res, state->socket_path, state->mask, state->lane, &state->gen);
    if (rc == MESH_STATUS_EXIT_MET) {
        ms_print_ready(state);
    }
    return rc;
}

static int32_t ms_wait(const char *socket_path, uint64_t timeout_ns, uint32_t mask, uint32_t lane)
{
    MsWaitState state;
    memset(&state, 0, sizeof(state));
    state.socket_path = socket_path;
    state.started = ms_now();
    state.deadline = state.started + timeout_ns;
    state.mask = mask;
    state.lane = lane;
    for (;;) {
        int32_t rc = ms_wait_step(&state);
        if (rc >= 0) {
            return rc;
        }
        ms_sleep_until(state.deadline);
        if (ms_now() >= state.deadline) {
            if (state.answered == 0u) {
                return ms_outcome_exit(state.outcome, socket_path);
            }
            ms_print_unmet(&state.res, mask, lane);
            return MESH_STATUS_EXIT_TIMEOUT;
        }
    }
}

static int32_t ms_usage(const char *program)
{
    fprintf(stderr,
        "usage: %s --socket PATH --timeout SECONDS [--wait-lane-peers MASK [--lane N]]\n",
        program);
    return MESH_STATUS_EXIT_USAGE;
}

static int32_t ms_parse_arg(const char *flag, const char *val, MsOptions *opt)
{
    if (strcmp(flag, "--socket") == 0 && val != 0 && val[0] != '\0') {
        opt->socket_path = val;
        return 1;
    }
    if (strcmp(flag, "--timeout") == 0) {
        return ms_parse_u32(val, 1ull, 86400ull, &opt->timeout);
    }
    if (strcmp(flag, "--wait-lane-peers") == 0) {
        return ms_parse_u32(val, 1ull, 0xffffull, &opt->mask);
    }
    if (strcmp(flag, "--lane") == 0) {
        return ms_parse_u32(val, 0ull, SPARK_WEIGHTD_MESH_MAX_LANES - 1u, &opt->lane);
    }
    return 0;
}

int main(int argc, char **argv)
{
    SparkWeightdIpcMeshStatusResult res;
    MsOptions opt = {0, 0u, 0u, MESH_STATUS_NO_LANE};
    uint32_t outcome = 0u;
    int32_t i;
    for (i = 1; i < argc; i += 2) {
        const char *val = i + 1 < argc ? argv[i + 1] : 0;
        if (ms_parse_arg(argv[i], val, &opt) == 0) {
            return ms_usage(argv[0]);
        }
    }
    if (opt.socket_path == 0 || opt.timeout == 0u ||
        (opt.lane != MESH_STATUS_NO_LANE && opt.mask == 0u)) {
        return ms_usage(argv[0]);
    }
    if (opt.mask != 0u) {
        return ms_wait(opt.socket_path, (uint64_t)opt.timeout * UINT64_C(1000000000),
            opt.mask, opt.lane);
    }
    (void)SparkWeightdMeshStatusQuery(
        opt.socket_path, (uint64_t)opt.timeout * UINT64_C(1000000000), &res, &outcome);
    if (outcome != SPARK_WEIGHTD_MESH_QUERY_ANSWERED) {
        return ms_outcome_exit(outcome, opt.socket_path);
    }
    ms_print_json(&res);
    return res.status == SPARK_STATUS_OK || res.status == SPARK_STATUS_UNSUPPORTED
        ? MESH_STATUS_EXIT_MET : MESH_STATUS_EXIT_FAULT;
}
