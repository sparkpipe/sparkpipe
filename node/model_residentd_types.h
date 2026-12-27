#ifndef SPARKPIPE_MODEL_RESIDENTD_TYPES_H
#define SPARKPIPE_MODEL_RESIDENTD_TYPES_H

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/un.h>
#include <time.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/vfs.h>
#else
#include <sys/mount.h>
#include <sys/param.h>
#endif
#include <unistd.h>

#include "runtime/model_continuation_lease.h"
#include "runtime/model_resident_socket.h"
#include "spark_filesystem.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_hidden_transport.h"
#include "sparkpipe/spark_io.h"
#include "sparkpipe/spark_kv_ledger.h"
#include "sparkpipe/spark_model_resident_deployment.h"
#include "sparkpipe/spark_model_resident_ipc.h"
#include "sparkpipe/spark_pipeline_runtime.h"
#include "weightd_spawn.h"

#define SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY 32u
#define SPARK_MODEL_RESIDENTD_PROGRESS_STEPS 64u
#define SPARK_MODEL_RESIDENTD_QUIESCE_TIMEOUT_NS UINT64_C(5000000000)
#define SPARK_MODEL_RESIDENTD_QUIESCE_POLL_NS INT64_C(1000000)
#define SPARK_MODEL_RESIDENTD_ABORT_RETRY_NS UINT64_C(5000000000)
#define SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_ROUTE 1u
#define SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_RESIDENCY 2u
#define SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_IDENTITY 3u
#define SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_ACCEPTED_TOKENS 4u
#define SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATE 5u
#define SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATUS 6u
#define SPARK_MODEL_RESIDENTD_LOG_LANES 16u
#define SPARK_MODEL_RESIDENTD_LOG_ROWS 16u
#define SPARK_MODEL_RESIDENTD_FAILURE_DEACTIVATE_ROUTE 7u
#define SPARK_MODEL_RESIDENTD_FAILURE_CONTINUE_LEASE 8u
#define SPARK_MODEL_RESIDENTD_FAILURE_CLIENT_LEASE_DISCONNECT 9u
#define SPARK_MODEL_RESIDENTD_UNSET_UINT32 UINT32_MAX
#define SPARK_MODEL_RESIDENTD_STOP_GRACE_SECONDS 60u
#define SPARK_MODEL_RESIDENTD_LISTEN_BACKLOG 64

typedef struct SparkModelResidentdConfiguration {
    const SparkModelResidentDeployment *deployment;
    const char *runtime_root;
    const char *socket_path;
    const char *listen_address;
    char adapter_path[SPARK_MODEL_RESIDENT_DEPLOYMENT_PATH_BYTES];
    char adapter_configuration_path[SPARK_MODEL_RESIDENT_DEPLOYMENT_PATH_BYTES];
    char driver_path[SPARK_MODEL_RESIDENT_DEPLOYMENT_PATH_BYTES];
    const char *driver_program_name;
    char transport_path[SPARK_MODEL_RESIDENT_DEPLOYMENT_PATH_BYTES];
    const char *transport_mode;
    const char *node_target;
    const char *transport_host;
    const char *previous_transport_host;
    const char *next_transport_host;
    const char *kv_backing_directory;
    const char *kv_partition;
    uint64_t kv_backing_maximum_bytes;
    const char *kv_snapshot_directory;
    char kv_ledger_path[SPARK_KV_LEDGER_DIRECTORY_BYTES];
    uint32_t rank_index;
    uint32_t stage_index;
    uint32_t previous_rank_index;
    uint32_t next_rank_index;
    uint32_t max_inflight_submission_count;
    uint32_t max_active_sequence_count;
    uint32_t max_input_row_count;
    uint32_t resident_sequence_capacity;
    uint32_t kv_logical_page_capacity;
    uint32_t kv_physical_page_capacity;
    uint32_t output_vocabulary;
    uint32_t port_base;
    uint32_t listen_port;
} SparkModelResidentdConfiguration;

typedef struct SparkModelResidentdLaunch {
    const char *deployment_path;
    uint32_t rank_index;
} SparkModelResidentdLaunch;

typedef enum SparkModelResidentdMemoryMode {
    SPARK_MODEL_RESIDENTD_MEMORY_DEVICE = 1,
    SPARK_MODEL_RESIDENTD_MEMORY_MAPPED_HOST = 2
} SparkModelResidentdMemoryMode;

typedef enum SparkModelResidentdRouteState {
    SPARK_MODEL_RESIDENTD_ROUTE_IDLE = 0,
    SPARK_MODEL_RESIDENTD_ROUTE_RESERVED = 1,
    SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT = 2,
    SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT = 3,
    SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER = 4,
    SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER = 5,
    SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT = 6,
    SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT = 7,
    SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION = 8,
    SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING = 9,
    SPARK_MODEL_RESIDENTD_ROUTE_FAILED = 10,
    SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING = 11
} SparkModelResidentdRouteState;

typedef struct SparkModelResidentdBoundary {
    void *allocation;
    void *cuda_address;
    uint64_t bytes;
} SparkModelResidentdBoundary;

typedef struct SparkModelResidentdSlot {
    uint8_t *message;
    SparkModelResidentdBoundary input;
    SparkModelResidentdBoundary output;
} SparkModelResidentdSlot;

typedef struct SparkModelResidentdOutput {
    uint32_t message_bytes;
    uint32_t sent_bytes;
    uint8_t *message;
} SparkModelResidentdOutput;

typedef struct SparkModelResidentdClient {
    int32_t fd;
    uint32_t hello_complete;
    uint32_t close_after_output;
    uint8_t *input;
    uint32_t input_bytes;
    uint32_t target_bytes;
    uint32_t output_head;
    uint32_t output_count;
    uint32_t output_capacity;
    uint32_t output_message_capacity;
    uint32_t input_capacity;
    uint64_t had_active_routes;
    uint64_t generation;
    uint64_t session_epoch;
    uint64_t pending_client_reset;
    uint64_t hello_message_id;
    uint64_t reset_done;
    uint64_t last_message_id;
    uint64_t last_activity_ns;
    uint64_t last_submission_id;
    SparkModelResidentdOutput *output;
    uint8_t *output_storage;
} SparkModelResidentdClient;

typedef struct SparkModelResidentdRoute {
    uint32_t active;
    uint64_t active_since_ns;
    uint64_t last_reported_ns;
    uint32_t last_reported_state;
    uint32_t result_queued;
    uint32_t abandoned;
    uint32_t state;
    uint32_t slot_index;
    uint32_t message_bytes;
    uint32_t ready_state;
    uint32_t resident_slots_claimed;
    uint32_t decision_required;
    uint32_t prepared_cache;
    uint32_t committed_fifo_queued;
    uint32_t committed_fifo_next;
    uint32_t deadline_expired;
    uint32_t deadline_completion_queued;
    uint32_t deadline_wait_state;
    uint32_t transport_cancelled;
    uint32_t failure_status;
    uint32_t failure_delivered;
    uint32_t driver_completed;
    uint64_t message_id;
    uint64_t submission_id;
    uint64_t request_id;
    uint64_t sequence_id;
    uint64_t sequence_position;
    uint64_t client_generation;
    uint64_t adapter_submit_time_ns;
    uint64_t completed_time_ns;
    uint64_t abort_retry_since_ns;
    SparkModelServingSubmission submission;
    SparkHiddenTransportPacket input_packet;
    SparkHiddenTransportPacket output_packet;
    SparkModelServingCompletion completion;
} SparkModelResidentdRoute;

typedef struct SparkModelResidentdSequenceSlot {
    uint32_t active_owner;
    uint32_t bound;
    uint64_t request_id;
    uint64_t request_generation;
    uint64_t sequence_id;
    SparkModelContinuationLease lease;
    SparkModelServingLane lane;
} SparkModelResidentdSequenceSlot;

typedef struct SparkModelResidentdRuntime {
    uint64_t submission_id_floor;
    SparkModelServingAdapterDynamicLibrary adapter_library;
    void *adapter_state;
    SparkHiddenTransportDynamicLibrary transport_library;
    SparkHiddenTransportSession *input_transport;
    SparkHiddenTransportSession *output_transport;
    SparkPipelineRuntimeRankPlan rank_plan;
    SparkModelServingRuntimeLimits runtime_limits;
    uint32_t adapter_max_sequence_positions;
    uint64_t cache_hint_count;
    uint64_t cache_hint_unsupported_count;
    uint64_t cache_hint_failure_count;
    SparkModelResidentdClient client;
    SparkModelResidentdRoute *routes;
    SparkModelResidentdSlot *slots;
    SparkModelResidentdSequenceSlot *sequence_slots;
    SparkModelServingLane *continued_lanes;
    uint8_t *expanded_message;
    uint8_t *route_messages;
    uint32_t route_capacity;
    uint64_t last_stuck_scan_ns;
    uint64_t frame_flush_ns;
    uint64_t frame_completed_ns;
    uint64_t frame_ns[4];
    uint32_t frame_count;
    uint64_t fairness_log_ns;
    uint32_t route_message_capacity;
    uint32_t next_adapter_route;
    uint32_t committed_fifo_head;
    uint32_t committed_fifo_tail;
    uint64_t progress_pass_count;
    uint64_t session_reset_count;
    uint64_t adapter_op_count;
    uint32_t adapter_op_max_per_pass;
    SparkModelResidentdMemoryMode memory_mode;
    SparkGpuStream execution_stream;
    SparkGpuStream transport_stream;
    int32_t listen_fd;
    int32_t candidate_fd;
    uint32_t candidate_input_bytes;
    uint64_t candidate_since_ns;
    uint8_t candidate_input[sizeof(SparkModelResidentIpcHello)];
    int32_t extra_cand_fds[3];
    uint32_t extra_cand_bytes[3];
    uint64_t extra_cand_since_ns[3];
    uint8_t extra_cand_inputs[3][sizeof(SparkModelResidentIpcHello)];
    int32_t wake_read_fd;
    int32_t wake_write_fd;
    uint32_t control_endpoint_kind;
    uint32_t failed_reason;
    uint32_t failed_route_state;
    uint32_t failed_work_kind;
    uint64_t failed_submission_id;
    const char *initialize_phase;
    atomic_uint failed_status;
    pthread_mutex_t mutex;
} SparkModelResidentdRuntime;

typedef struct SparkModelResidentdAdapterBudget {
    uint32_t allowed, serial, refused, ops;
} SparkModelResidentdAdapterBudget;

typedef struct ResdTcpSpec {
    int32_t family, socktype, protocol;
    const struct sockaddr *address;
    socklen_t address_length;
} ResdTcpSpec;

typedef struct ResdPacketSpec {
    const void *hidden_bf16, *sideband_payload;
    uint32_t sideband_kind, sideband_bytes;
} ResdPacketSpec;

typedef struct ResdRouteMsg {
    const void *message;
    uint32_t message_bytes, decision_required;
} ResdRouteMsg;

static volatile sig_atomic_t resd_stop_flag;

static void resd_on_signal(int32_t signal_number)
{
    (void)signal_number;
    resd_stop_flag = 1;
    alarm(SPARK_MODEL_RESIDENTD_STOP_GRACE_SECONDS);
}

static void resd_on_alarm(int32_t signal_number)
{
    (void)signal_number;
    _exit(1);
}

static SparkStatus resd_parse_u32(const char *text, uint32_t *value)
{
    char *end = 0;
    uint64_t parsed = 0u;
    if (text == 0 || text[0] == '\0' || value == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    errno = 0;
    parsed = (uint64_t)strtoull(text, &end, 10);
    if (errno != 0 || end == text) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (end[0] != '\0' || parsed > UINT32_MAX) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *value = (uint32_t)parsed;
    return SPARK_STATUS_OK;
}

static void resd_usage(const char *program)
{
    fprintf(stderr, "usage: %s --deployment PATH --rank-index N\n", program);
}

static SparkStatus resd_set_text(const char **destination, const char *value)
{
    if (destination == 0 || *destination != 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (value == 0 || value[0] == '\0') {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *destination = value;
    return SPARK_STATUS_OK;
}

static SparkStatus resd_parse_launch(
    int32_t argument_count, char **arguments, SparkModelResidentdLaunch *launch)
{
    SparkStatus status = SPARK_STATUS_OK;
    int32_t index = 0;
    if (launch == 0 || argument_count != 5) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(launch, 0, sizeof(*launch));
    launch->rank_index = SPARK_MODEL_RESIDENTD_UNSET_UINT32;
    for (index = 1; status == SPARK_STATUS_OK && index < argument_count; index += 2) {
        if (strcmp(arguments[index], "--deployment") == 0) {
            status = resd_set_text(&launch->deployment_path, arguments[index + 1]);
        } else if (strcmp(arguments[index], "--rank-index") == 0 &&
            launch->rank_index == SPARK_MODEL_RESIDENTD_UNSET_UINT32) {
            status = resd_parse_u32(arguments[index + 1], &launch->rank_index);
        } else {
            status = SPARK_STATUS_INVALID_ARGUMENT;
        }
    }
    if (status != SPARK_STATUS_OK || launch->deployment_path == 0 ||
        launch->rank_index == SPARK_MODEL_RESIDENTD_UNSET_UINT32) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus resd_resolve_config_paths(
    const SparkModelResidentDeployment *deployment,
    const SparkModelResidentDeploymentNode *node,
    SparkModelResidentdConfiguration *cfg)
{
    SparkStatus status = SparkModelResidentDeploymentResolvePath(
        node, deployment->adapter_shared_object_path, cfg->adapter_path, sizeof(cfg->adapter_path));
    if (status == SPARK_STATUS_OK) {
        status = SparkModelResidentDeploymentResolvePath(
            node, node->adapter_configuration_path,
            cfg->adapter_configuration_path, sizeof(cfg->adapter_configuration_path));
    }
    if (status == SPARK_STATUS_OK) {
        status = SparkModelResidentDeploymentResolvePath(
            node, deployment->driver_shared_object_path, cfg->driver_path, sizeof(cfg->driver_path));
    }
    if (status == SPARK_STATUS_OK) {
        status = SparkModelResidentDeploymentResolvePath(
            node, deployment->transport_shared_object_path,
            cfg->transport_path, sizeof(cfg->transport_path));
    }
    SPARK_RETURN(status);
}

static void resd_copy_config_limits(
    const SparkModelResidentDeployment *deployment,
    const SparkModelResidentDeploymentNode *node,
    const SparkModelResidentDeploymentNode *previous,
    const SparkModelResidentDeploymentNode *next,
    SparkModelResidentdConfiguration *cfg)
{
    cfg->driver_program_name = deployment->driver_program_name;
    cfg->transport_mode = deployment->transport_mode;
    cfg->node_target = node->node_target;
    cfg->transport_host = node->transport_host;
    cfg->previous_transport_host = previous != 0 ? previous->transport_host : 0;
    cfg->next_transport_host = next != 0 ? next->transport_host : 0;
    cfg->kv_backing_directory = node->kv_backing_directory;
    cfg->kv_partition = node->kv_partition;
    cfg->kv_backing_maximum_bytes = node->kv_backing_maximum_bytes;
    cfg->kv_snapshot_directory = node->kv_snapshot_directory;
    if (SparkKvLedgerDefaultPath(cfg->kv_ledger_path, sizeof(cfg->kv_ledger_path)) != SPARK_STATUS_OK) {
        cfg->kv_ledger_path[0] = '\0';
    }
    cfg->rank_index = node->rank_index;
    cfg->stage_index = node->stage_index;
    cfg->previous_rank_index = previous != 0 ? previous->rank_index : SPARK_PIPELINE_RUNTIME_NO_RANK;
    cfg->next_rank_index = next != 0 ? next->rank_index : SPARK_PIPELINE_RUNTIME_NO_RANK;
    cfg->max_inflight_submission_count = deployment->runtime_limits.max_inflight_submission_count;
    cfg->max_active_sequence_count = deployment->runtime_limits.max_active_sequence_count;
    cfg->max_input_row_count = deployment->runtime_limits.max_input_row_count;
    cfg->resident_sequence_capacity = deployment->runtime_limits.resident_sequence_capacity;
    cfg->kv_logical_page_capacity = deployment->runtime_limits.kv_logical_page_capacity;
    cfg->kv_physical_page_capacity = deployment->runtime_limits.kv_physical_page_capacity;
    cfg->output_vocabulary = deployment->runtime_limits.output_vocabulary;
    cfg->port_base = deployment->transport_control_port_base;
}

static SparkStatus resd_build_config(
    const SparkModelResidentDeployment *deployment,
    uint32_t rank_index,
    SparkModelResidentdConfiguration *cfg)
{
    const SparkModelResidentDeploymentNode *node =
        SparkModelResidentDeploymentFindRank(deployment, rank_index);
    const SparkModelResidentDeploymentNode *previous = 0;
    const SparkModelResidentDeploymentNode *next = 0;
    SparkStatus status = SPARK_STATUS_OK;
    if (node == 0 || cfg == 0) {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (node->stage_index != 0u) {
        previous = SparkModelResidentDeploymentFindStage(deployment, node->stage_index - 1u);
        if (previous == 0) {
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        }
    }
    if (node->stage_index + 1u < deployment->node_count) {
        next = SparkModelResidentDeploymentFindStage(deployment, node->stage_index + 1u);
        if (next == 0) {
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        }
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->deployment = deployment;
    cfg->runtime_root = node->runtime_root;
    cfg->socket_path = node->control_endpoint.unix_socket_path;
    cfg->listen_address = node->control_endpoint.tcp_host;
    cfg->listen_port = node->control_endpoint.tcp_port;
    status = resd_resolve_config_paths(deployment, node, cfg);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    resd_copy_config_limits(deployment, node, previous, next, cfg);
    return SPARK_STATUS_OK;
}

static const char *resd_kv_fs_refusal(const char *partition)
{
#if defined(__linux__)
    static const struct {
        int64_t magic;
        const char *name;
    } refused[] = {
        {INT64_C(0x01021994), "tmpfs"},
        {(int64_t)UINT64_C(0x858458f6), "ramfs"},
        {INT64_C(0x6969), "nfs"},
        {INT64_C(0x00c36400), "ceph"},
        {INT64_C(0x65735546), "fuse"},
        {(int64_t)UINT64_C(0xff534d42), "cifs"},
        {(int64_t)UINT64_C(0xfe534d42), "smb2"},
        {INT64_C(0x01021997), "9p"},
    };
    struct statfs info;
    uint32_t index = 0u;
    if (statfs(partition, &info) != 0) {
        return "unreadable";
    }
    for (index = 0u; index < sizeof(refused) / sizeof(refused[0]); index++) {
        if ((int64_t)info.f_type == refused[index].magic) {
            return refused[index].name;
        }
    }
#else
    static const char *const refused[] = {"nfs", "smbfs", "afpfs", "webdav", "devfs", "autofs"};
    struct statfs info;
    uint32_t index = 0u;
    if (statfs(partition, &info) != 0) {
        return "unreadable";
    }
    for (index = 0u; index < sizeof(refused) / sizeof(refused[0]); index++) {
        if (strcmp(info.f_fstypename, refused[index]) == 0) {
            return refused[index];
        }
    }
#endif
    return 0;
}

static SparkStatus resd_check_kv_snapshot(
    const SparkModelResidentdConfiguration *cfg, dev_t part_dev)
{
    struct stat directory;
    struct statvfs space;
    uint64_t free_bytes = 0u;
    if (cfg->kv_snapshot_directory == 0) {
        return SPARK_STATUS_OK;
    }
    if (stat(cfg->kv_snapshot_directory, &directory) != 0 || directory.st_dev != part_dev) {
        fprintf(stderr, "model_residentd: kv_snapshot_directory %s is not on kv_partition %s\n",
            cfg->kv_snapshot_directory, cfg->kv_partition);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (cfg->kv_ledger_path[0] == '\0') {
        fprintf(stderr,
            "model_residentd: no node KV root holds the ledger %s: %s must be the full path of "
            "an existing folder, and without it uid %" PRIu32 " needs a home directory\n",
            SPARK_KV_LEDGER_NAME, SPARK_KV_NODE_ROOT_VARIABLE, (uint32_t)geteuid());
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (statvfs(cfg->kv_partition, &space) != 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    free_bytes = (uint64_t)space.f_bavail * (uint64_t)space.f_frsize;
    fprintf(stderr,
        "model_residentd: kv_partition %s free_bytes=%" PRIu64 " node_kv_ledger=%s; the node's "
        "own KV on disk shares the ledger's quota (%" PRIu64 " bytes by default)\n",
        cfg->kv_partition, free_bytes, cfg->kv_ledger_path, (uint64_t)SPARK_KV_NODE_QUOTA_BYTES);
    return SPARK_STATUS_OK;
}

static SparkStatus resd_validate_kv_part(const SparkModelResidentdConfiguration *cfg)
{
    struct stat partition;
    struct stat directory;
    const char *refusal = 0;
    if (cfg->kv_partition == 0 || stat(cfg->kv_partition, &partition) != 0 ||
        !S_ISDIR(partition.st_mode)) {
        fprintf(stderr, "model_residentd: kv_partition %s is not a directory\n",
            cfg->kv_partition != 0 ? cfg->kv_partition : "(missing)");
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    refusal = resd_kv_fs_refusal(cfg->kv_partition);
    if (refusal != 0) {
        fprintf(stderr,
            "model_residentd: kv_partition %s is on a %s filesystem; KV spill and snapshots "
            "need a local block device\n", cfg->kv_partition, refusal);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (stat(cfg->kv_backing_directory, &directory) != 0 || directory.st_dev != partition.st_dev) {
        fprintf(stderr, "model_residentd: kv_backing_directory %s is not on kv_partition %s\n",
            cfg->kv_backing_directory, cfg->kv_partition);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return resd_check_kv_snapshot(cfg, partition.st_dev);
}

static SparkStatus resd_validate_dirs(const SparkModelResidentdConfiguration *cfg)
{
    if (cfg == 0 || !SparkPathIsRealDirectoryTree(cfg->runtime_root)) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (cfg->kv_backing_directory == 0 ||
        !SparkPathIsRealDirectoryTree(cfg->kv_backing_directory)) {
        fprintf(stderr, "model_residentd: kv_backing_directory %s is not a real directory\n",
            cfg->kv_backing_directory != 0 ? cfg->kv_backing_directory : "(missing)");
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (cfg->kv_snapshot_directory != 0 &&
        !SparkPathIsRealDirectoryTree(cfg->kv_snapshot_directory)) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return resd_validate_kv_part(cfg);
}

#endif
