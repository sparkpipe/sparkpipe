#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif

#include <errno.h>
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_io.h"
#include "sparkpipe/spark_error_site.h"
#include <arpa/inet.h>
#include <fcntl.h>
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
#include <time.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/un.h>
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
#include "sparkpipe/spark_hidden_transport.h"
#include "sparkpipe/spark_kv_ledger.h"
#include "sparkpipe/spark_model_resident_deployment.h"
#include "sparkpipe/spark_model_resident_ipc.h"
#include "sparkpipe/spark_pipeline_runtime.h"
#include "weightd_spawn.h"
#include "sparkpipe/spark_gpu.h"

#define SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY 32u
#define SPARK_MODEL_RESIDENTD_PROGRESS_STEPS 64u
#define SPARK_MODEL_RESIDENTD_QUIESCE_TIMEOUT_NS UINT64_C(5000000000)
#define SPARK_MODEL_RESIDENTD_QUIESCE_POLL_NS 1000000L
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

typedef struct SparkModelResidentdConfiguration
{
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

typedef struct SparkModelResidentdLaunch
{
	const char *deployment_path;
	uint32_t rank_index;
} SparkModelResidentdLaunch;

#define SPARK_MODEL_RESIDENTD_UNSET_UINT32 UINT32_MAX

typedef enum SparkModelResidentdMemoryMode
{
	SPARK_MODEL_RESIDENTD_MEMORY_DEVICE = 1,
	SPARK_MODEL_RESIDENTD_MEMORY_MAPPED_HOST = 2
} SparkModelResidentdMemoryMode;

typedef enum SparkModelResidentdRouteState
{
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

typedef struct SparkModelResidentdBoundary
{
	void *allocation;
	void *cuda_address;
	uint64_t bytes;
} SparkModelResidentdBoundary;

typedef struct SparkModelResidentdSlot
{
	uint8_t *message;
	SparkModelResidentdBoundary input;
	SparkModelResidentdBoundary output;
} SparkModelResidentdSlot;

typedef struct SparkModelResidentdOutput
{
	uint32_t message_bytes;
	uint32_t sent_bytes;
	uint8_t *message;
} SparkModelResidentdOutput;

typedef struct SparkModelResidentdClient
{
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

typedef struct SparkModelResidentdRoute
{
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

typedef struct SparkModelResidentdSequenceSlot
{
	uint32_t active_owner;
	uint32_t bound;
	uint64_t request_id;
	uint64_t request_generation;
	uint64_t sequence_id;
	SparkModelContinuationLease lease;
	SparkModelServingLane lane;
} SparkModelResidentdSequenceSlot;

typedef struct SparkModelResidentdRuntime
{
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
	uint8_t candidate_input[sizeof(SparkModelResidentIpcHello)];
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

#define SPARK_MODEL_RESIDENTD_STOP_GRACE_SECONDS 60u
#define SPARK_MODEL_RESIDENTD_LISTEN_BACKLOG 16

static volatile sig_atomic_t SparkModelResidentdStop;


static void SparkModelResidentdSignal(int32_t signal_number)
{
	(void)signal_number;
	SparkModelResidentdStop = 1;
	alarm(SPARK_MODEL_RESIDENTD_STOP_GRACE_SECONDS);
}

static void SparkModelResidentdAlarm(int32_t signal_number)
{
	(void)signal_number;
	_exit(1);
}

static SparkStatus SparkModelResidentdParseUnsigned(
	const char *text,
	uint32_t *value)
{
	char *end;
	unsigned long parsed;
	if ( text == 0 || text[0] == '\0' || value == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	errno = 0;
	end = 0;
	parsed = strtoul(text,&end,10);
	if ( errno != 0 || end == text || end[0] != '\0' || parsed > UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*value = (uint32_t)parsed;
	return(SPARK_STATUS_OK);
}

static void SparkModelResidentdUsage(const char *program)
{
	fprintf(stderr,"usage: %s --deployment PATH --rank-index N\n",program);
}

static SparkStatus SparkModelResidentdSetText(
	const char **destination,
	const char *value)
{
	if ( destination == 0 || *destination != 0 || value == 0 || value[0] == '\0' )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*destination = value;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdParseLaunch(
	int32_t argument_count,
	char **arguments,
	SparkModelResidentdLaunch *launch)
{
	SparkStatus status;
	int32_t index;
	if ( launch == 0 || argument_count != 5 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(launch,0,sizeof(*launch));
	launch->rank_index = SPARK_MODEL_RESIDENTD_UNSET_UINT32;
	status = SPARK_STATUS_OK;
	for (index=1; status == SPARK_STATUS_OK && index<argument_count; index+=2)
	{
		if ( strcmp(arguments[index],"--deployment") == 0 )
			status = SparkModelResidentdSetText(&launch->deployment_path,arguments[index + 1]);
		else if ( strcmp(arguments[index],"--rank-index") == 0 && launch->rank_index == SPARK_MODEL_RESIDENTD_UNSET_UINT32 )
			status = SparkModelResidentdParseUnsigned(arguments[index + 1],&launch->rank_index);
		else
			status = SPARK_STATUS_INVALID_ARGUMENT;
	}
	if ( status != SPARK_STATUS_OK || launch->deployment_path == 0 || launch->rank_index == SPARK_MODEL_RESIDENTD_UNSET_UINT32 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdBuildConfiguration(
	const SparkModelResidentDeployment *deployment,
	uint32_t rank_index,
	SparkModelResidentdConfiguration *configuration)
{
	const SparkModelResidentDeploymentNode *node,*previous,*next;
	SparkStatus status;
	node = SparkModelResidentDeploymentFindRank(deployment,rank_index);
	if ( node == 0 || configuration == 0 )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	previous = node->stage_index != 0u ? SparkModelResidentDeploymentFindStage(deployment,node->stage_index - 1u) : 0;
	next = node->stage_index + 1u < deployment->node_count ? SparkModelResidentDeploymentFindStage(deployment,node->stage_index + 1u) : 0;
	if ( (node->stage_index != 0u && previous == 0) || (node->stage_index + 1u < deployment->node_count && next == 0) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	memset(configuration,0,sizeof(*configuration));
	configuration->deployment = deployment;
	configuration->runtime_root = node->runtime_root;
	configuration->socket_path = node->control_endpoint.unix_socket_path;
	configuration->listen_address = node->control_endpoint.tcp_host;
	configuration->listen_port = node->control_endpoint.tcp_port;
	status = SparkModelResidentDeploymentResolvePath(node,deployment->adapter_shared_object_path,configuration->adapter_path,sizeof(configuration->adapter_path));
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentResolvePath(node,node->adapter_configuration_path,configuration->adapter_configuration_path,sizeof(configuration->adapter_configuration_path));
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentResolvePath(node,deployment->driver_shared_object_path,configuration->driver_path,sizeof(configuration->driver_path));
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentResolvePath(node,deployment->transport_shared_object_path,configuration->transport_path,sizeof(configuration->transport_path));
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	configuration->driver_program_name = deployment->driver_program_name;
	configuration->transport_mode = deployment->transport_mode;
	configuration->node_target = node->node_target;
	configuration->transport_host = node->transport_host;
	configuration->previous_transport_host = previous != 0 ? previous->transport_host : 0;
	configuration->next_transport_host = next != 0 ? next->transport_host : 0;
	configuration->kv_backing_directory = node->kv_backing_directory;
	configuration->kv_partition = node->kv_partition;
	configuration->kv_backing_maximum_bytes = node->kv_backing_maximum_bytes;
	configuration->kv_snapshot_directory = node->kv_snapshot_directory;
	if ( SparkKvLedgerDefaultPath(configuration->kv_ledger_path,sizeof(configuration->kv_ledger_path)) != SPARK_STATUS_OK )
		configuration->kv_ledger_path[0] = '\0';
	configuration->rank_index = node->rank_index;
	configuration->stage_index = node->stage_index;
	configuration->previous_rank_index = previous != 0 ? previous->rank_index : SPARK_PIPELINE_RUNTIME_NO_RANK;
	configuration->next_rank_index = next != 0 ? next->rank_index : SPARK_PIPELINE_RUNTIME_NO_RANK;
	configuration->max_inflight_submission_count = deployment->runtime_limits.max_inflight_submission_count;
	configuration->max_active_sequence_count = deployment->runtime_limits.max_active_sequence_count;
	configuration->max_input_row_count = deployment->runtime_limits.max_input_row_count;
	configuration->resident_sequence_capacity = deployment->runtime_limits.resident_sequence_capacity;
	configuration->kv_logical_page_capacity =
		deployment->runtime_limits.kv_logical_page_capacity;
	configuration->kv_physical_page_capacity =
		deployment->runtime_limits.kv_physical_page_capacity;
	configuration->output_vocabulary = deployment->runtime_limits.output_vocabulary;
	configuration->port_base = deployment->transport_control_port_base;
	return(SPARK_STATUS_OK);
}

static const char *SparkModelResidentdKvFilesystemRefusal(const char *partition)
{
#if defined(__linux__)
	static const struct { long magic; const char *name; } refused[] = {
		{ 0x01021994L,"tmpfs" },{ (long)0x858458f6L,"ramfs" },{ 0x6969L,"nfs" },{ 0x00c36400L,"ceph" },
		{ 0x65735546L,"fuse" },{ (long)0xff534d42L,"cifs" },{ (long)0xfe534d42L,"smb2" },{ 0x01021997L,"9p" }
	};
	struct statfs info;
	uint32_t index;
	if ( statfs(partition,&info) != 0 )
		return("unreadable");
	for (index=0u; index<sizeof(refused) / sizeof(refused[0]); index++)
		if ( (long)info.f_type == refused[index].magic )
			return(refused[index].name);
#else
	static const char *const refused[] = { "nfs","smbfs","afpfs","webdav","devfs","autofs" };
	struct statfs info;
	uint32_t index;
	if ( statfs(partition,&info) != 0 )
		return("unreadable");
	for (index=0u; index<sizeof(refused) / sizeof(refused[0]); index++)
		if ( strcmp(info.f_fstypename,refused[index]) == 0 )
			return(refused[index]);
#endif
	return(0);
}

static SparkStatus SparkModelResidentdValidateKvPartition(
	const SparkModelResidentdConfiguration *configuration)
{
	struct stat partition,directory;
	struct statvfs space;
	const char *refusal;
	if ( configuration->kv_partition == 0 || stat(configuration->kv_partition,&partition) != 0 || !S_ISDIR(partition.st_mode) )
	{
		fprintf(stderr,"model_residentd: kv_partition %s is not a directory\n",configuration->kv_partition != 0 ? configuration->kv_partition : "(missing)");
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	refusal = SparkModelResidentdKvFilesystemRefusal(configuration->kv_partition);
	if ( refusal != 0 )
	{
		fprintf(stderr,"model_residentd: kv_partition %s is on a %s filesystem; KV spill and snapshots need a local block device\n",configuration->kv_partition,refusal);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( stat(configuration->kv_backing_directory,&directory) != 0 || directory.st_dev != partition.st_dev )
	{
		fprintf(stderr,"model_residentd: kv_backing_directory %s is not on kv_partition %s\n",configuration->kv_backing_directory,configuration->kv_partition);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( configuration->kv_snapshot_directory != 0 && (stat(configuration->kv_snapshot_directory,&directory) != 0 || directory.st_dev != partition.st_dev) )
	{
		fprintf(stderr,"model_residentd: kv_snapshot_directory %s is not on kv_partition %s\n",configuration->kv_snapshot_directory,configuration->kv_partition);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( configuration->kv_snapshot_directory != 0 && configuration->kv_ledger_path[0] == '\0' )
	{
		fprintf(stderr,"model_residentd: no node KV root holds the ledger %s: %s must be the full path of an existing folder, and without it uid %u needs a home directory\n",
			SPARK_KV_LEDGER_NAME,SPARK_KV_NODE_ROOT_VARIABLE,(unsigned)geteuid());
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	if ( configuration->kv_snapshot_directory != 0 && statvfs(configuration->kv_partition,&space) != 0 )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( configuration->kv_snapshot_directory != 0 )
		fprintf(stderr,"model_residentd: kv_partition %s free_bytes=%llu node_kv_ledger=%s; the node's own KV on disk shares the ledger's quota (%llu bytes by default)\n",
			configuration->kv_partition,(unsigned long long)((uint64_t)space.f_bavail * (uint64_t)space.f_frsize),configuration->kv_ledger_path,
			(unsigned long long)SPARK_KV_NODE_QUOTA_BYTES);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdValidateDirectories(
	const SparkModelResidentdConfiguration *configuration)
{
	if ( configuration == 0 ||
		!SparkPathIsRealDirectoryTree(configuration->runtime_root) )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( configuration->kv_backing_directory == 0 ||
		!SparkPathIsRealDirectoryTree(configuration->kv_backing_directory) )
	{
		fprintf(stderr,"model_residentd: kv_backing_directory %s is not a real directory\n",configuration->kv_backing_directory != 0 ? configuration->kv_backing_directory : "(missing)");
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( configuration->kv_snapshot_directory != 0 &&
		!SparkPathIsRealDirectoryTree(configuration->kv_snapshot_directory) )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return(SparkModelResidentdValidateKvPartition(configuration));
}

static SparkStatus SparkModelResidentdTransportContract(
	const char *mode,
	uint32_t *capabilities,
	const char **module_id,
	SparkModelResidentdMemoryMode *memory_mode)
{
	if ( mode == 0 || capabilities == 0 || module_id == 0 || memory_mode == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( strcmp(mode,"host-rdma") == 0 )
	{
		*capabilities = SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS;
		*module_id = SPARK_HIDDEN_TRANSPORT_SPARK_HOST_RDMA_VERBS_MODULE_ID;
		*memory_mode = SPARK_MODEL_RESIDENTD_MEMORY_MAPPED_HOST;
	}
	else
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static int32_t SparkModelResidentdSetNonblocking(int32_t fd)
{
	int32_t flags;
	flags = fcntl(fd,F_GETFL,0);
	return(flags < 0 || fcntl(fd,F_SETFL,flags | O_NONBLOCK) != 0 ? -1 : 0);
}

static SparkStatus SparkModelResidentdOpenWakePipe(
	SparkModelResidentdRuntime *runtime)
{
	int32_t fds[2];
	if ( pipe(fds) != 0 )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( SparkModelResidentdSetNonblocking(fds[0]) != 0 || SparkModelResidentdSetNonblocking(fds[1]) != 0 )
	{
		close(fds[0]);
		close(fds[1]);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	runtime->wake_read_fd = fds[0];
	runtime->wake_write_fd = fds[1];
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdOpenUnixListenSocket(
	SparkModelResidentdRuntime *runtime,
	const char *socket_path)
{
	struct sockaddr_un address;
	struct stat existing;
	int32_t fd;
	if ( strlen(socket_path) >= sizeof(address.sun_path) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( lstat(socket_path,&existing) == 0 )
	{
		if ( !S_ISSOCK(existing.st_mode) || existing.st_uid != geteuid() )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( unlink(socket_path) != 0 )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	else if ( errno != ENOENT )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	fd = socket(AF_UNIX,SOCK_STREAM,0);
	if ( fd < 0 )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	memset(&address,0,sizeof(address));
	address.sun_family = AF_UNIX;
	memcpy(address.sun_path,socket_path,strlen(socket_path) + 1u);
	if ( bind(fd,(const struct sockaddr *)&address,sizeof(address)) != 0 || listen(fd,SPARK_MODEL_RESIDENTD_LISTEN_BACKLOG) != 0 || SparkModelResidentdSetNonblocking(fd) != 0 )
	{
		close(fd);
		unlink(socket_path);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	(void)chmod(socket_path,0600);
	runtime->listen_fd = fd;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdBindTcpAddress(
	SparkModelResidentdRuntime *runtime,
	int32_t family,
	int32_t socktype,
	int32_t protocol,
	const struct sockaddr *address,
	socklen_t address_length)
{
	int32_t enabled = 1,fd = socket(family,socktype,protocol);
	if ( fd < 0 )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&enabled,sizeof(enabled)) == 0 && bind(fd,address,address_length) == 0 && listen(fd,SPARK_MODEL_RESIDENTD_LISTEN_BACKLOG) == 0 && SparkModelResidentdSetNonblocking(fd) == 0 )
	{
		runtime->listen_fd = fd;
		return(SPARK_STATUS_OK);
	}
	close(fd);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus SparkModelResidentdOpenTcpListenSocket(
	SparkModelResidentdRuntime *runtime,
	const char *listen_address,
	uint32_t listen_port)
{
	struct sockaddr_in numeric;
	struct addrinfo hints,*addresses,*address;
	char service[16];
	SparkStatus status;
	memset(&numeric,0,sizeof(numeric));
	numeric.sin_family = AF_INET;
	numeric.sin_port = htons((uint16_t)listen_port);
	if ( inet_pton(AF_INET,listen_address,&numeric.sin_addr) == 1 )
		return(SparkModelResidentdBindTcpAddress(runtime,AF_INET,SOCK_STREAM,IPPROTO_TCP,(const struct sockaddr *)&numeric,(socklen_t)sizeof(numeric)));
	if ( snprintf(service,sizeof(service),"%u",listen_port) < 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(&hints,0,sizeof(hints));
	hints.ai_family = AF_INET;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_protocol = IPPROTO_TCP;
	hints.ai_flags = AI_NUMERICSERV;
	addresses = 0;
	{
		uint32_t resolve_attempt;
		for ( resolve_attempt = 0u; resolve_attempt < 4u; ++resolve_attempt )
		{
			if ( getaddrinfo(listen_address,service,&hints,&addresses) == 0 && addresses != 0 )
				break;
			addresses = 0;
			usleep(25000u);
		}
	}
	if ( addresses == 0 )
		SPARK_FAIL(SPARK_STATUS_ROUTE_NOT_FOUND);
	status = SPARK_STATUS_IO_ERROR;
	for (address=addresses; address!=0 && status!=SPARK_STATUS_OK; address=address->ai_next)
		status = SparkModelResidentdBindTcpAddress(runtime,address->ai_family,address->ai_socktype,address->ai_protocol,address->ai_addr,(socklen_t)address->ai_addrlen);
	freeaddrinfo(addresses);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdOpenControlListener(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdConfiguration *configuration)
{
	SparkStatus status;
	if ( configuration->socket_path != 0 )
	{
		status = SparkModelResidentdOpenUnixListenSocket(runtime,configuration->socket_path);
		if ( status == SPARK_STATUS_OK )
			runtime->control_endpoint_kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX;
	}
	else
	{
		status = SparkModelResidentdOpenTcpListenSocket(runtime,configuration->listen_address,configuration->listen_port);
		if ( status == SPARK_STATUS_OK )
			runtime->control_endpoint_kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP;
	}
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdOpenTransports(
	SparkModelResidentdRuntime *runtime,
	uint32_t required_capabilities)
{
	const SparkModelServingAdapterDescriptor *descriptor;
	SparkHiddenTransportEndpoint endpoint;
	SparkStatus status;
	descriptor = runtime->adapter_library.adapter_interface.descriptor;
	status = SPARK_STATUS_OK;
	if ( (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) != 0u )
	{
		status = SparkPipelineRuntimeBuildInputEndpoint(descriptor,&runtime->rank_plan,&endpoint);
		if ( status == SPARK_STATUS_OK )
			status = SparkHiddenTransportOpen(&endpoint,&runtime->transport_library.transport_interface,required_capabilities,&runtime->input_transport);
	}
	if ( status == SPARK_STATUS_OK && (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u )
	{
		status = SparkPipelineRuntimeBuildOutputEndpoint(descriptor,&runtime->rank_plan,&endpoint);
		if ( status == SPARK_STATUS_OK )
			status = SparkHiddenTransportOpen(&endpoint,&runtime->transport_library.transport_interface,required_capabilities,&runtime->output_transport);
	}
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdAllocateBoundary(
	SparkModelResidentdBoundary *boundary,
	SparkModelResidentdMemoryMode memory_mode,
	uint64_t bytes)
{
	SparkGpuError error;
	if ( boundary == 0 || bytes == 0u || bytes > SIZE_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(boundary,0,sizeof(*boundary));
	boundary->bytes = bytes;
	if ( memory_mode == SPARK_MODEL_RESIDENTD_MEMORY_MAPPED_HOST )
	{
		error = SparkGpuHostAlloc(&boundary->allocation,(size_t)bytes,SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED);
		if ( error == SPARK_GPU_SUCCESS )
			error = SparkGpuHostGetDevicePointer(&boundary->cuda_address,boundary->allocation,0u);
	}
	else
	{
		error = SparkGpuMalloc(&boundary->allocation,(size_t)bytes);
		boundary->cuda_address = boundary->allocation;
	}
	if ( error != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return(SPARK_STATUS_OK);
}

static void SparkModelResidentdFreeBoundary(
	SparkModelResidentdBoundary *boundary,
	SparkModelResidentdMemoryMode memory_mode)
{
	if ( boundary == 0 )
		return;
	if ( boundary->allocation != 0 && memory_mode == SPARK_MODEL_RESIDENTD_MEMORY_MAPPED_HOST )
		(void)SparkGpuFreeHost(boundary->allocation);
	else if ( boundary->allocation != 0 )
		(void)SparkGpuFree(boundary->allocation);
	memset(boundary,0,sizeof(*boundary));
}

static SparkStatus SparkModelResidentdAllocateCuda(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdMemoryMode memory_mode)
{
	SparkStatus status;
	SparkGpuError error;
	uint32_t index;
	int least_priority = 0,greatest_priority = 0;
	runtime->memory_mode = memory_mode;
	error = SparkGpuDeviceGetStreamPriorityRange(&least_priority,&greatest_priority);
	if ( error == SPARK_GPU_SUCCESS )
		error = SparkGpuStreamCreateWithPriority(&runtime->execution_stream,SPARK_GPU_STREAM_NON_BLOCKING,greatest_priority);
	if ( error != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr,"model_residentd cuda_stream_create stream=execution rank=%u stage=%u cuda_error=%d detail=%s\n",
			runtime->rank_plan.rank_index,runtime->rank_plan.stage_index,(int)error,SparkGpuGetErrorString(error));
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	error = SparkGpuStreamCreateWithFlags(&runtime->transport_stream,SPARK_GPU_STREAM_NON_BLOCKING);
	if ( error != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr,"model_residentd cuda_stream_create stream=transport rank=%u stage=%u cuda_error=%d detail=%s\n",
			runtime->rank_plan.rank_index,runtime->rank_plan.stage_index,(int)error,SparkGpuGetErrorString(error));
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	status = SPARK_STATUS_OK;
	for (index=0u; status == SPARK_STATUS_OK && index<runtime->route_capacity; index++)
	{
		if ( (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) != 0u )
			status = SparkModelResidentdAllocateBoundary(&runtime->slots[index].input,memory_mode,runtime->rank_plan.input_max_packet_bytes);
		if ( status == SPARK_STATUS_OK && (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u )
			status = SparkModelResidentdAllocateBoundary(&runtime->slots[index].output,memory_mode,runtime->rank_plan.output_max_packet_bytes);
	}
	SPARK_RETURN(status);
}

static uint32_t SparkModelResidentdMaximumU32(uint32_t left,uint32_t right)
{
	return(left > right ? left : right);
}

static SparkStatus SparkModelResidentdAllocateHostStorage(
	SparkModelResidentdRuntime *runtime)
{
	const SparkModelServingAdapterDescriptor *descriptor;
	uint32_t completion_bytes,index,output_bytes,submit_bytes;
	size_t bytes;
	SparkStatus status;
	descriptor = runtime->adapter_library.adapter_interface.descriptor;
	status = SparkModelResidentIpcCalculateSubmitCapacity(&runtime->runtime_limits,&submit_bytes);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentIpcCalculateCompletionBytes(SparkModelServingAdapterCompletionTokenCapacity(descriptor),SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES,SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES,&completion_bytes);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	runtime->route_capacity = runtime->runtime_limits.max_inflight_submission_count;
	runtime->route_message_capacity = submit_bytes;
	runtime->client.input_capacity = SparkModelResidentdMaximumU32(submit_bytes,SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
	runtime->client.output_capacity = (2u * runtime->route_capacity) + 3u;
	output_bytes = SparkModelResidentdMaximumU32(completion_bytes,SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES);
	runtime->client.output_message_capacity = SparkModelResidentdMaximumU32(SparkModelResidentdMaximumU32(output_bytes,SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES),SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES);
	if ( runtime->route_message_capacity > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES || runtime->client.input_capacity > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES || runtime->client.output_message_capacity > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES )
	{
		fprintf(stderr,"model_residentd: the runtime limits need %u-byte submissions and %u-byte completions, above the %u-byte IPC message limit; lower max_input_row_count or max_active_sequence_count\n",
			runtime->route_message_capacity,runtime->client.output_message_capacity,(unsigned)SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	runtime->routes = (SparkModelResidentdRoute *)calloc(runtime->route_capacity,sizeof(runtime->routes[0]));
	runtime->slots = (SparkModelResidentdSlot *)calloc(runtime->route_capacity,sizeof(runtime->slots[0]));
	runtime->sequence_slots = (SparkModelResidentdSequenceSlot *)calloc(runtime->runtime_limits.resident_sequence_capacity,sizeof(runtime->sequence_slots[0]));
	runtime->client.output = (SparkModelResidentdOutput *)calloc(runtime->client.output_capacity,sizeof(runtime->client.output[0]));
	bytes = (size_t)runtime->route_capacity * runtime->route_message_capacity;
	runtime->route_messages = (uint8_t *)malloc(bytes);
	bytes = (size_t)runtime->client.output_capacity * runtime->client.output_message_capacity;
	runtime->client.output_storage = (uint8_t *)malloc(bytes);
	runtime->client.input = (uint8_t *)malloc(runtime->client.input_capacity);
	runtime->continued_lanes = (SparkModelServingLane *)calloc(runtime->runtime_limits.max_active_sequence_count,sizeof(runtime->continued_lanes[0]));
	runtime->expanded_message = (uint8_t *)malloc(runtime->route_message_capacity);
	if ( runtime->routes == 0 || runtime->slots == 0 || runtime->sequence_slots == 0 || runtime->route_messages == 0 || runtime->client.output == 0 || runtime->client.output_storage == 0 || runtime->client.input == 0 ||
		runtime->continued_lanes == 0 || runtime->expanded_message == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (index=0u; index<runtime->route_capacity; index++)
		runtime->slots[index].message = runtime->route_messages + ((size_t)index * runtime->route_message_capacity);
	for (index=0u; index<runtime->client.output_capacity; index++)
		runtime->client.output[index].message = runtime->client.output_storage + ((size_t)index * runtime->client.output_message_capacity);
	return(SPARK_STATUS_OK);
}

static void SparkModelResidentdWake(void *wake_context)
{
	SparkModelResidentdRuntime *runtime;
	ssize_t written;
	uint8_t value;
	runtime = (SparkModelResidentdRuntime *)wake_context;
	value = 1u;
	if ( runtime != 0 && runtime->wake_write_fd >= 0 )
	{
		written = write(runtime->wake_write_fd,&value,sizeof(value));
		(void)written;
	}
}

static SparkModelResidentdRoute *SparkModelResidentdFindRoute(
	SparkModelResidentdRuntime *runtime,
	uint64_t submission_id)
{
	uint32_t index;
	for (index=0u; index<runtime->route_capacity; index++)
		if ( runtime->routes[index].active != 0u && runtime->routes[index].submission_id == submission_id )
			return(&runtime->routes[index]);
	return(0);
}

static uint32_t SparkModelResidentdSequenceSlotMatches(
	const SparkModelResidentdSequenceSlot *slot,
	const SparkModelServingLane *lane)
{
	return(slot->bound != 0u && slot->request_id == lane->request_id && slot->request_generation == lane->request_generation && slot->sequence_id == lane->sequence_id ? 1u : 0u);
}

static SparkStatus SparkModelResidentdValidatePersistentSlot(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdRoute *route,
	uint32_t lane_index)
{
	SparkModelResidentdSequenceSlot *slot;
	const SparkModelServingLane *lane;
	lane = &route->submission.lanes[lane_index];
	slot = &runtime->sequence_slots[lane->resident_sequence_slot];
	if ( SparkModelServingWorkKindUsesRows(route->submission.work_kind) == 0u )
	{
		if ( slot->bound == 0u && route->submission.work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE )
			return(SPARK_STATUS_OK);
		if ( slot->bound == 0u )
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		if ( SparkModelResidentdSequenceSlotMatches(slot,lane) == 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return(SPARK_STATUS_OK);
	}
	if ( slot->bound == 0u || SparkModelResidentdSequenceSlotMatches(slot,lane) != 0u )
		return(SPARK_STATUS_OK);
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static void SparkModelResidentdReportSlotOwner(const SparkModelResidentdRuntime *runtime,const SparkModelResidentdRoute *route,uint32_t slot)
{
	static uint64_t reported_ns;
	const SparkModelResidentdRoute *owner;
	uint64_t now_ns;
	uint32_t owner_index;
	now_ns = SparkMonotonicNs();
	owner_index = runtime->sequence_slots[slot].active_owner - 1u;
	if ( owner_index >= runtime->route_capacity || (reported_ns != 0u && now_ns - reported_ns < UINT64_C(1000000000)) )
		return;
	reported_ns = now_ns;
	owner = &runtime->routes[owner_index];
	fprintf(stderr,"SLOT-BUSY slot=%u submission=%llu kind=%u owner=%llu owner_kind=%u owner_state=%u owner_active=%u owner_age_ms=%llu owner_fifo=%u owner_result=%u\n",slot,(unsigned long long)route->submission_id,route->submission.work_kind,(unsigned long long)owner->submission_id,owner->submission.work_kind,owner->state,owner->active,(unsigned long long)(owner->active_since_ns != 0u && now_ns > owner->active_since_ns ? (now_ns - owner->active_since_ns) / UINT64_C(1000000) : 0u),owner->committed_fifo_queued,owner->result_queued);
}

static SparkStatus SparkModelResidentdClaimResidentSlotsLocked(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	SparkStatus status;
	uint32_t lane,owner,slot;
	if ( route->resident_slots_claimed != 0u )
		SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	owner = route->slot_index + 1u;
	for (lane=0u; lane<route->submission.active_sequence_count; lane++)
	{
		slot = route->submission.lanes[lane].resident_sequence_slot;
		if ( slot >= runtime->runtime_limits.resident_sequence_capacity )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		if ( runtime->sequence_slots[slot].active_owner != 0u )
		{
			SparkModelResidentdReportSlotOwner(runtime,route,slot);
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
		status = SparkModelResidentdValidatePersistentSlot(runtime,route,lane);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
	}
	for (lane=0u; lane<route->submission.active_sequence_count; lane++)
		runtime->sequence_slots[route->submission.lanes[lane].resident_sequence_slot].active_owner = owner;
	route->resident_slots_claimed = 1u;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdReleaseResidentSlotsLocked(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	uint32_t lane,owner,slot;
	if ( route->resident_slots_claimed == 0u )
		return(SPARK_STATUS_OK);
	owner = route->slot_index + 1u;
	for (lane=0u; lane<route->submission.active_sequence_count; lane++)
	{
		slot = route->submission.lanes[lane].resident_sequence_slot;
		if ( slot >= runtime->runtime_limits.resident_sequence_capacity )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( runtime->sequence_slots[slot].active_owner != owner &&
			runtime->sequence_slots[slot].active_owner != 0u )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	for (lane=0u; lane<route->submission.active_sequence_count; lane++)
		runtime->sequence_slots[route->submission.lanes[lane].resident_sequence_slot].active_owner = 0u;
	route->resident_slots_claimed = 0u;
	return(SPARK_STATUS_OK);
}

static void SparkModelResidentdSettleRanSlotsLocked(SparkModelResidentdRuntime *runtime,const SparkModelResidentdRoute *route)
{
	SparkModelResidentdSequenceSlot *slot;
	const SparkModelServingLane *lane;
	uint32_t index,owner = route->slot_index + 1u;
	for (index=0u; route->resident_slots_claimed != 0u && index<route->submission.active_sequence_count; index++)
	{
		lane = &route->submission.lanes[index];
		if ( lane->resident_sequence_slot >= runtime->runtime_limits.resident_sequence_capacity )
			continue;
		slot = &runtime->sequence_slots[lane->resident_sequence_slot];
		if ( slot->active_owner != owner )
			continue;
		slot->bound = route->submission.work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE ? 1u : 0u;
		slot->request_id = slot->bound != 0u ? lane->request_id : 0u;
		slot->request_generation = slot->bound != 0u ? lane->request_generation : 0u;
		slot->sequence_id = slot->bound != 0u ? lane->sequence_id : 0u;
	}
}

static void SparkModelResidentdDropClaimsLocked(SparkModelResidentdRuntime *runtime,SparkModelResidentdRoute *route)
{
	uint32_t lane,owner,slot;
	owner = route->slot_index + 1u;
	for (lane=0u; route->resident_slots_claimed != 0u && lane<route->submission.active_sequence_count; lane++)
	{
		slot = route->submission.lanes[lane].resident_sequence_slot;
		if ( slot >= runtime->runtime_limits.resident_sequence_capacity || runtime->sequence_slots[slot].active_owner != owner )
			continue;
		runtime->sequence_slots[slot].active_owner = 0u;
		SparkModelContinuationLeaseInvalidate(&runtime->sequence_slots[slot].lease);
	}
	route->resident_slots_claimed = 0u;
}

static SparkStatus SparkModelResidentdCompleteContinuationLease(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route,
	uint32_t lane_index,
	SparkModelResidentdSequenceSlot *slot)
{
	const SparkModelServingLane *lane = &route->submission.lanes[lane_index];
	SparkStatus status;
	uint64_t next_sequence_position;
	if ( route->submission.work_kind ==
		SPARK_MODEL_SERVING_WORK_KIND_RELEASE )
	{
		SparkModelContinuationLeaseInvalidate(&slot->lease);
		return(SPARK_STATUS_OK);
	}
	next_sequence_position = lane->context_token_count;
	if ( (route->submission.flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u )
	{
		status = SparkModelContinuationLeaseVerifyPosition(lane->sequence_position,
			SparkModelServingCompletionKeptRows(&route->completion,lane_index),&next_sequence_position);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
	}
	else if ( route->submission.work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE )
	{
		uint32_t completed_tokens = route->completion.tokens_per_sequence;
		if ( completed_tokens == 0u )
			completed_tokens = route->submission.tokens_per_sequence;
		if ( completed_tokens != 0u )
		{
			status = SparkModelContinuationLeaseDecodePosition(
				lane->context_token_count,
				completed_tokens,&next_sequence_position);
			if ( status != SPARK_STATUS_OK )
				SPARK_RETURN(status);
		}
	}
	status = SparkModelContinuationLeaseEstablish(&slot->lease,
		runtime->client.generation,route->submission.control_generation,
		next_sequence_position,lane->step_generation);
	if ( status == SPARK_STATUS_OK )
		slot->lane = *lane;
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdCompleteResidentSlotsLocked(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	const SparkModelServingAdapterDescriptor *descriptor;
	SparkModelResidentdSequenceSlot *slot;
	const SparkModelServingLane *lane;
	SparkStatus status;
	uint32_t lane_index,owner;
	if ( route->resident_slots_claimed == 0u )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	descriptor = runtime->adapter_library.adapter_interface.descriptor;
	owner = route->slot_index + 1u;
	for (lane_index=0u; lane_index<route->submission.active_sequence_count; lane_index++)
	{
		lane = &route->submission.lanes[lane_index];
		slot = &runtime->sequence_slots[lane->resident_sequence_slot];
		if ( slot->active_owner != owner )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = SparkModelResidentdValidatePersistentSlot(runtime,route,lane_index);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
	}
	for (lane_index=0u; lane_index<route->submission.active_sequence_count; lane_index++)
	{
		lane = &route->submission.lanes[lane_index];
		slot = &runtime->sequence_slots[lane->resident_sequence_slot];
		slot->bound = route->submission.work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE && (route->completion.status == SPARK_STATUS_OK || slot->bound != 0u) ? 1u : 0u;
		slot->request_id = slot->bound != 0u ? lane->request_id : 0u;
		slot->request_generation = slot->bound != 0u ? lane->request_generation : 0u;
		slot->sequence_id = slot->bound != 0u ? lane->sequence_id : 0u;
		if ( route->completion.status != SPARK_STATUS_OK && route->submission.work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE )
			SparkModelContinuationLeaseInvalidate(&slot->lease);
		else if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) != 0u )
		{
			status = SparkModelResidentdCompleteContinuationLease(runtime,route,lane_index,slot);
			if ( status != SPARK_STATUS_OK )
				SPARK_RETURN(status);
		}
		slot->active_owner = 0u;
	}
	route->resident_slots_claimed = 0u;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdEnqueueCommittedLocked(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	uint32_t encoded_index,index,previous_index;
	if ( route->committed_fifo_queued != 0u )
		SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	encoded_index = route->slot_index + 1u;
	previous_index = 0u;
	index = runtime->committed_fifo_head;
	while ( index != 0u && runtime->routes[index - 1u].submission_id < route->submission_id )
	{
		previous_index = index;
		index = runtime->routes[index - 1u].committed_fifo_next;
	}
	route->committed_fifo_next = index;
	if ( previous_index != 0u )
		runtime->routes[previous_index - 1u].committed_fifo_next = encoded_index;
	else
		runtime->committed_fifo_head = encoded_index;
	if ( index == 0u )
		runtime->committed_fifo_tail = encoded_index;
	route->committed_fifo_queued = 1u;
	return(SPARK_STATUS_OK);
}

static uint32_t SparkModelResidentdEarlierRouteUncommittedLocked(
	const SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdRoute *route)
{
	const SparkModelResidentdRoute *other;
	uint32_t index;
	for (index=0u; index<runtime->route_capacity; index++)
	{
		other = &runtime->routes[index];
		if ( other != route && other->active != 0u && other->committed_fifo_queued == 0u && other->submission_id < route->submission_id &&
			(other->state == SPARK_MODEL_RESIDENTD_ROUTE_IDLE || other->state == SPARK_MODEL_RESIDENTD_ROUTE_RESERVED || other->state == SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING || other->state == SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING || other->state == SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER) )
			return(1u);
	}
	return(0u);
}

static SparkStatus SparkModelResidentdRemoveCommittedLocked(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	SparkModelResidentdRoute *previous;
	uint32_t encoded_index,index,next,previous_index;
	if ( route->committed_fifo_queued == 0u )
		return(SPARK_STATUS_OK);
	encoded_index = route->slot_index + 1u;
	previous_index = 0u;
	index = runtime->committed_fifo_head;
	while ( index != 0u && index != encoded_index )
	{
		previous_index = index;
		index = runtime->routes[index - 1u].committed_fifo_next;
	}
	if ( index == 0u )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	next = route->committed_fifo_next;
	if ( previous_index != 0u )
	{
		previous = &runtime->routes[previous_index - 1u];
		previous->committed_fifo_next = next;
	}
	else
		runtime->committed_fifo_head = next;
	if ( runtime->committed_fifo_tail == encoded_index )
		runtime->committed_fifo_tail = previous_index;
	route->committed_fifo_queued = 0u;
	route->committed_fifo_next = 0u;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdDeactivateRouteLocked(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	SparkStatus status;
	status = SparkModelResidentdRemoveCommittedLocked(runtime,route);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdReleaseResidentSlotsLocked(runtime,route);
	if ( status == SPARK_STATUS_OK )
	{
		route->active = 0u;
		route->state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
	}
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdFailRouteLocked(SparkModelResidentdRoute *route,SparkStatus status,uint32_t delivered)
{
	if ( route->state != SPARK_MODEL_RESIDENTD_ROUTE_FAILED )
		route->failure_status = (uint32_t)(status != SPARK_STATUS_OK ? status : SPARK_STATUS_INTERNAL_ERROR);
	route->failure_delivered |= delivered;
	route->state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdQueueRawLocked(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	SparkModelResidentdOutput *output;
	uint32_t index;
	if ( message == 0 || message_bytes == 0u || message_bytes > runtime->client.output_message_capacity || runtime->client.output_count >= runtime->client.output_capacity )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	index = (runtime->client.output_head + runtime->client.output_count) % runtime->client.output_capacity;
	output = &runtime->client.output[index];
	memcpy(output->message,message,message_bytes);
	output->message_bytes = message_bytes;
	output->sent_bytes = 0u;
	runtime->client.output_count++;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdQueueStatusCompletionLocked(SparkModelResidentdRuntime *runtime,const SparkModelResidentdRoute *route,SparkStatus completion_status)
{
	SparkModelResidentdOutput *output;
	SparkModelServingCompletion completion;
	uint32_t index,message_bytes;
	SparkStatus status;
	if ( runtime->client.output_count >= runtime->client.output_capacity )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&completion,0,sizeof(completion));
	completion.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	completion.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
	completion.status = (uint32_t)completion_status;
	completion.submission_id = route->submission.submission_id;
	completion.request_id = route->submission.request_id;
	completion.sequence_id = route->submission.sequence_id;
	completion.sequence_position = route->submission.sequence_position;
	completion.control_generation = route->submission.control_generation;
	completion.transaction_id = route->submission.transaction_id;
	completion.dispatch_generation = route->submission.dispatch_generation;
	completion.request_generation = route->submission.request_generation;
	completion.step_generation = route->submission.step_generation;
	completion.residency = route->submission.residency;
	index = (runtime->client.output_head + runtime->client.output_count) %
		runtime->client.output_capacity;
	output = &runtime->client.output[index];
	status = SparkModelResidentIpcEncodeCompletion(&completion,route->message_id,
		output->message,runtime->client.output_message_capacity,&message_bytes);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	output->message_bytes = message_bytes;
	output->sent_bytes = 0u;
	runtime->client.output_count++;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdQueueDeadlineCompletionLocked(SparkModelResidentdRuntime *runtime,SparkModelResidentdRoute *route)
{
	SparkStatus status;
	if ( route->deadline_completion_queued != 0u || route->abandoned != 0u || runtime->client.fd < 0 || route->client_generation != runtime->client.generation )
		return(SPARK_STATUS_OK);
	if ( route->result_queued == 0u )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SparkModelResidentdQueueStatusCompletionLocked(runtime,route,SPARK_STATUS_IO_ERROR);
	if ( status == SPARK_STATUS_OK )
		route->deadline_completion_queued = 1u;
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdExpireTransportRouteLocked(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route,
	uint32_t wait_state)
{
	uint64_t now;
	if ( route->deadline_expired == 0u )
	{
		if ( route->submission.deadline_time_ns == 0u )
			return(SPARK_STATUS_OK);
		now = SparkMonotonicNs();
		if ( now == 0u )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( now < route->submission.deadline_time_ns )
			return(SPARK_STATUS_OK);
		route->deadline_expired = 1u;
		route->deadline_wait_state = wait_state;
	}
	return(SparkModelResidentdQueueDeadlineCompletionLocked(runtime,route));
}

static SparkStatus SparkModelResidentdQueueCompletionLocked(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	SparkModelResidentdOutput *output;
	uint32_t index,message_bytes;
	SparkStatus status;
	if ( runtime->client.output_count >= runtime->client.output_capacity )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	index = (runtime->client.output_head + runtime->client.output_count) % runtime->client.output_capacity;
	output = &runtime->client.output[index];
	status = SparkModelResidentIpcEncodeCompletion(&route->completion,route->message_id,output->message,runtime->client.output_message_capacity,&message_bytes);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkModelResidentdCompleteResidentSlotsLocked(runtime,route);
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr,"ROUTE-SLOTS-UNSETTLED id=%llu kind=%u status=%s — releasing the route's claims and failing its completion\n",(unsigned long long)route->submission_id,route->submission.work_kind,SparkStatusToString(status));
		SparkModelResidentdDropClaimsLocked(runtime,route);
		memset(route->completion.token_ids,0,(size_t)(route->completion.token_count < SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT ?
			route->completion.token_count : SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT) * sizeof(route->completion.token_ids[0]));
		route->completion.status = (uint32_t)status;
		route->completion.completion_flags = 0u;
		route->completion.accepted_token_count = 0u;
		route->completion.token_count = 0u;
		route->completion.tokens_per_sequence = 0u;
		status = SparkModelResidentIpcEncodeCompletion(&route->completion,route->message_id,output->message,runtime->client.output_message_capacity,&message_bytes);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
	}
	output->message_bytes = message_bytes;
	output->sent_bytes = 0u;
	runtime->client.output_count++;
	route->active = 0u;
	route->state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdValidateRouteCompletion(const SparkModelResidentdRuntime *runtime,const SparkModelResidentdRoute *route,const SparkModelServingCompletion *completion,uint32_t *failure_reason)
{
	const SparkModelServingAdapterDescriptor *descriptor = runtime->adapter_library.adapter_interface.descriptor;
	SparkStatus status;
	*failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_RESIDENCY;
	status = SparkModelServingAdapterValidateCompletionResidency(descriptor,&route->submission.residency,completion);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	*failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_IDENTITY;
	if ( route->request_id != completion->request_id || route->sequence_id != completion->sequence_id || route->sequence_position != completion->sequence_position || route->submission.control_generation != completion->control_generation || route->submission.transaction_id != completion->transaction_id || route->submission.dispatch_generation != completion->dispatch_generation || route->submission.request_generation != completion->request_generation || route->submission.step_generation != completion->step_generation )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	*failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_ACCEPTED_TOKENS;
	if ( completion->accepted_token_count > route->submission.new_token_count + descriptor->max_speculative_token_count )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	*failure_reason = SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATUS;
	if ( completion->status != SPARK_STATUS_OK )
		SPARK_RETURN((SparkStatus)completion->status);
	*failure_reason = 0u;
	return(SPARK_STATUS_OK);
}

static void SparkModelResidentdAcceptCompletionLocked(SparkModelResidentdRuntime *runtime,SparkModelResidentdRoute *route,const SparkModelServingCompletion *completion)
{
	uint64_t completed_time_ns;
	SparkModelServingCompletionCopy(&route->completion,completion);
	route->driver_completed = 1u;
	completed_time_ns = SparkMonotonicNs();
	route->completed_time_ns = completed_time_ns;
	if ( route->adapter_submit_time_ns != 0u && completed_time_ns >= route->adapter_submit_time_ns )
		runtime->frame_ns[2] += completed_time_ns - route->adapter_submit_time_ns;
	runtime->frame_completed_ns = completed_time_ns;
	if ( route->completion.service_time_ns == 0u && route->adapter_submit_time_ns != 0u && completed_time_ns >= route->adapter_submit_time_ns )
		route->completion.service_time_ns = completed_time_ns - route->adapter_submit_time_ns;
	route->state = SparkModelServingWorkKindUsesRows(route->submission.work_kind) != 0u && (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u ? SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT : SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
}

static void SparkModelResidentdCompletion(void *completion_context,const SparkModelServingCompletion *completion)
{
	SparkModelResidentdRuntime *runtime;
	SparkModelResidentdRoute *route;
	SparkStatus status;
	uint32_t failure_reason;
	runtime = (SparkModelResidentdRuntime *)completion_context;
	if ( runtime == 0 || completion == 0 )
		return;
	pthread_mutex_lock(&runtime->mutex);
	route = SparkModelResidentdFindRoute(runtime,completion->submission_id);
	if ( route == 0 || route->state != SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER )
	{
		fprintf(stderr,"COMPLETION-STRAY id=%llu status=%u reason=%u — no route waits on the adapter for it; dropped\n",(unsigned long long)completion->submission_id,(unsigned)completion->status,route == 0 ? SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_ROUTE : SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATE);
		pthread_mutex_unlock(&runtime->mutex);
		return;
	}
	status = SparkModelResidentdValidateRouteCompletion(runtime,route,completion,&failure_reason);
	if ( status == SPARK_STATUS_OK )
		SparkModelResidentdAcceptCompletionLocked(runtime,route,completion);
	else if ( failure_reason == SPARK_MODEL_RESIDENTD_FAILURE_COMPLETION_STATUS )
	{
		SparkModelServingCompletionCopy(&route->completion,completion);
		route->completion.accepted_token_count = 0u;
		route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
	}
	else
	{
		fprintf(stderr,"COMPLETION-REJECTED id=%llu kind=%u reason=%u completion_status=%u status=%s — failing the route\n",(unsigned long long)route->submission_id,route->submission.work_kind,failure_reason,completion->status,SparkStatusToString(status));
		(void)SparkModelResidentdFailRouteLocked(route,status,0u);
	}
	pthread_mutex_unlock(&runtime->mutex);
	SparkModelResidentdWake(runtime);
}

static SparkStatus SparkModelResidentdInitializeAdapter(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdConfiguration *configuration)
{
	SparkModelServingAdapterConfiguration adapter_configuration;
	memset(&adapter_configuration,0,sizeof(adapter_configuration));
	adapter_configuration.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	adapter_configuration.descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_CONFIGURATION_BYTES;
	adapter_configuration.rank_index = configuration->rank_index;
	adapter_configuration.stage_index = configuration->stage_index;
	adapter_configuration.runtime_limits = runtime->runtime_limits;
	adapter_configuration.runtime_root = configuration->runtime_root;
	adapter_configuration.node_id = runtime->rank_plan.host_name;
	adapter_configuration.node_target = configuration->node_target;
	adapter_configuration.adapter_configuration_path = configuration->adapter_configuration_path;
	adapter_configuration.driver_shared_object_path = configuration->driver_path;
	adapter_configuration.driver_program_name = configuration->driver_program_name;
	adapter_configuration.kv_backing_directory =
		configuration->kv_backing_directory;
	adapter_configuration.kv_backing_maximum_bytes =
		configuration->kv_backing_maximum_bytes;
	adapter_configuration.kv_snapshot_directory =
		configuration->kv_snapshot_directory;
	adapter_configuration.kv_ledger_path =
		configuration->kv_ledger_path[0] != '\0' ? configuration->kv_ledger_path : 0;
	adapter_configuration.execution_stream = runtime->execution_stream;
	adapter_configuration.completion_function = SparkModelResidentdCompletion;
	adapter_configuration.completion_context = runtime;
	adapter_configuration.wake_function = SparkModelResidentdWake;
	adapter_configuration.wake_context = runtime;
	return(runtime->adapter_library.adapter_interface.initialize(&adapter_configuration,&runtime->adapter_state));
}

static SparkStatus SparkModelResidentdReadAdapterLimits(SparkModelResidentdRuntime *runtime)
{
	SparkModelServingAdapterSnapshot snapshot;
	SparkStatus status;
	memset(&snapshot,0,sizeof(snapshot));
	status = runtime->adapter_library.adapter_interface.snapshot != 0 ?
		runtime->adapter_library.adapter_interface.snapshot(runtime->adapter_state,&snapshot) : SPARK_STATUS_UNSUPPORTED;
	if ( status != SPARK_STATUS_OK || snapshot.max_sequence_positions == 0u )
	{
		fprintf(stderr,"model_residentd: the adapter reports no max_sequence_positions (snapshot status=%s)\n",SparkStatusToString(status));
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	runtime->adapter_max_sequence_positions = snapshot.max_sequence_positions;
	fprintf(stderr,"model_residentd adapter_max_sequence_positions=%u\n",snapshot.max_sequence_positions);
	return(SPARK_STATUS_OK);
}

static void SparkModelResidentdResetRuntime(SparkModelResidentdRuntime *runtime)
{
	memset(runtime,0,sizeof(*runtime));
	runtime->listen_fd = -1;
	runtime->wake_read_fd = -1;
	runtime->wake_write_fd = -1;
	runtime->client.fd = -1;
	runtime->candidate_fd = -1;
	runtime->candidate_input_bytes = 0u;
	runtime->client.generation = SparkMonotonicNs();
	if ( runtime->client.generation == 0u )
		runtime->client.generation = 1u;
	atomic_init(&runtime->failed_status,SPARK_STATUS_OK);
	pthread_mutex_init(&runtime->mutex,0);
}

static SparkStatus SparkModelResidentdInitializeLimits(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdConfiguration *configuration)
{
	runtime->runtime_limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	runtime->runtime_limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	runtime->runtime_limits.max_inflight_submission_count = configuration->max_inflight_submission_count;
	runtime->runtime_limits.max_active_sequence_count = configuration->max_active_sequence_count;
	runtime->runtime_limits.max_input_row_count = configuration->max_input_row_count;
	runtime->runtime_limits.resident_sequence_capacity = configuration->resident_sequence_capacity;
	runtime->runtime_limits.kv_logical_page_capacity =
		configuration->kv_logical_page_capacity;
	runtime->runtime_limits.kv_physical_page_capacity =
		configuration->kv_physical_page_capacity;
	runtime->runtime_limits.output_vocabulary = configuration->output_vocabulary;
	return(SparkModelServingAdapterValidateRuntimeLimits(runtime->adapter_library.adapter_interface.descriptor,&runtime->runtime_limits));
}

static SparkStatus SparkModelResidentdBuildRankPlan(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdConfiguration *configuration,
	uint32_t transport_capabilities,
	const char *transport_module_id)
{
	const SparkModelServingAdapterDescriptor *descriptor;
	const SparkModelResidentDeploymentNode *next,*previous;
	SparkPipelineRuntimeLinearNode linear_node;
	SparkPipelineRuntimeFanoutNode fanout_node;
	uint32_t hybrid,group_size;
	descriptor = runtime->adapter_library.adapter_interface.descriptor;
	hybrid = (descriptor->capability_flags &
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u ? 1u : 0u;
	if ( hybrid == 0u && (descriptor->capability_flags &
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) != 0u )
	{
		memset(&fanout_node,0,sizeof(fanout_node));
		fanout_node.abi_version = SPARK_PIPELINE_RUNTIME_ABI_VERSION;
		fanout_node.descriptor_bytes = SPARK_PIPELINE_RUNTIME_FANOUT_NODE_BYTES;
		fanout_node.rank_index = configuration->rank_index;
		fanout_node.stage_index = configuration->stage_index;
		fanout_node.stage_count = configuration->deployment->node_count;
		fanout_node.host_name = configuration->transport_host;
		return(SparkPipelineRuntimeBuildFanoutRankPlan(descriptor,&fanout_node,runtime->runtime_limits.max_active_sequence_count,runtime->runtime_limits.max_input_row_count,0u,&runtime->rank_plan));
	}
	memset(&linear_node,0,sizeof(linear_node));
	linear_node.abi_version = SPARK_PIPELINE_RUNTIME_ABI_VERSION;
	linear_node.descriptor_bytes = SPARK_PIPELINE_RUNTIME_LINEAR_NODE_BYTES;
	linear_node.rank_index = configuration->rank_index;
	linear_node.stage_index = configuration->stage_index;
	linear_node.stage_count = configuration->deployment->node_count;
	linear_node.host_name = configuration->transport_host;
	if ( hybrid != 0u )
	{
		group_size = descriptor->parallel_group_size;
		previous = configuration->rank_index >= group_size ?
			SparkModelResidentDeploymentFindRank(configuration->deployment,
				configuration->rank_index - group_size) : 0;
		next = configuration->rank_index + group_size < descriptor->stage_count ?
			SparkModelResidentDeploymentFindRank(configuration->deployment,
				configuration->rank_index + group_size) : 0;
		if ( (configuration->rank_index >= group_size && previous == 0) ||
			(configuration->rank_index + group_size < descriptor->stage_count &&
			 next == 0) )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		linear_node.previous_rank_index = previous != 0 ? previous->rank_index :
			SPARK_PIPELINE_RUNTIME_NO_RANK;
		linear_node.next_rank_index = next != 0 ? next->rank_index :
			SPARK_PIPELINE_RUNTIME_NO_RANK;
		linear_node.previous_host_name = previous != 0 ? previous->transport_host : 0;
		linear_node.next_host_name = next != 0 ? next->transport_host : 0;
		return(SparkPipelineRuntimeBuildHybridRankPlan(descriptor,&linear_node,
			runtime->runtime_limits.max_active_sequence_count,
			runtime->runtime_limits.max_input_row_count,transport_capabilities,
			configuration->port_base,transport_module_id,&runtime->rank_plan));
	}
	linear_node.previous_rank_index = configuration->previous_rank_index;
	linear_node.next_rank_index = configuration->next_rank_index;
	linear_node.previous_host_name = configuration->previous_transport_host;
	linear_node.next_host_name = configuration->next_transport_host;
	return(SparkPipelineRuntimeBuildLinearRankPlan(descriptor,&linear_node,runtime->runtime_limits.max_active_sequence_count,runtime->runtime_limits.max_input_row_count,transport_capabilities,configuration->port_base,transport_module_id,&runtime->rank_plan));
}

static SparkStatus SparkModelResidentdInitializePlan(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdConfiguration *configuration,
	uint32_t *transport_capabilities,
	const char **transport_module_id,
	SparkModelResidentdMemoryMode *memory_mode)
{
	SparkStatus status;
	runtime->initialize_phase = "adapter_load";
	status = SparkModelServingAdapterLoadInterfaceFromSharedObject(configuration->adapter_path,0u,&runtime->adapter_library);
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "deployment_validation";
		status = SparkModelResidentDeploymentValidateForAdapter(configuration->deployment,runtime->adapter_library.adapter_interface.descriptor);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "runtime_limits";
		status = SparkModelResidentdInitializeLimits(runtime,configuration);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "transport_contract";
		if ( (runtime->adapter_library.adapter_interface.descriptor->capability_flags &
			(SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
			 SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP)) ==
			SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT )
		{
			*transport_capabilities = 0u;
			*transport_module_id = 0;
			*memory_mode = SPARK_MODEL_RESIDENTD_MEMORY_DEVICE;
			status = SPARK_STATUS_OK;
		}
		else
			status = SparkModelResidentdTransportContract(configuration->transport_mode,transport_capabilities,transport_module_id,memory_mode);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "rank_plan";
		status = SparkModelResidentdBuildRankPlan(runtime,configuration,*transport_capabilities,*transport_module_id);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "transport_load";
		if ( (runtime->adapter_library.adapter_interface.descriptor->capability_flags &
			(SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
			 SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP)) ==
			SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT )
			status = SPARK_STATUS_OK;
		else
			status = SparkHiddenTransportLoadInterfaceFromSharedObject(configuration->transport_path,*transport_capabilities,&runtime->transport_library);
	}
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdInitializeResources(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdConfiguration *configuration,
	uint32_t transport_capabilities,
	SparkModelResidentdMemoryMode memory_mode)
{
	SparkStatus status;
	status = SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "transport_open";
		status = SparkModelResidentdOpenTransports(runtime,transport_capabilities);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "host_storage";
		status = SparkModelResidentdAllocateHostStorage(runtime);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "cuda_storage";
		status = SparkModelResidentdAllocateCuda(runtime,memory_mode);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "wake_pipe";
		status = SparkModelResidentdOpenWakePipe(runtime);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "adapter_initialize";
		status = SparkModelResidentdInitializeAdapter(runtime,configuration);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "adapter_limits";
		status = SparkModelResidentdReadAdapterLimits(runtime);
	}
	if ( status == SPARK_STATUS_OK )
	{
		runtime->initialize_phase = "control_listener";
		status = SparkModelResidentdOpenControlListener(runtime,configuration);
	}
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdInitialize(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdConfiguration *configuration)
{
	uint32_t transport_capabilities;
	const char *transport_module_id;
	SparkModelResidentdMemoryMode memory_mode;
	SparkStatus status;
	SparkModelResidentdResetRuntime(runtime);
	status = SparkModelResidentdInitializePlan(runtime,configuration,&transport_capabilities,&transport_module_id,&memory_mode);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdInitializeResources(runtime,configuration,transport_capabilities,memory_mode);
	SPARK_RETURN(status);
}

static void SparkModelResidentdCloseClientLocked(
	SparkModelResidentdRuntime *runtime)
{
	uint32_t index,live_lease;
	live_lease = 0u;
	if ( runtime->sequence_slots != 0 )
		for (index=0u; index<runtime->runtime_limits.resident_sequence_capacity;
			index++)
			if ( runtime->sequence_slots[index].lease.
				lease_client_generation == runtime->client.generation )
			{
				live_lease = 1u;
				SparkModelContinuationLeaseInvalidate(
					&runtime->sequence_slots[index].lease);
			}
	if ( live_lease != 0u && SparkModelResidentdStop == 0 )
		fprintf(stderr,"model_residentd client_lease_disconnect live_leases reset\n");
	if ( runtime->client.fd >= 0 )
		close(runtime->client.fd);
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
	if ( runtime->routes != 0 )
		for (index=0u; index<runtime->route_capacity; index++)
		{
			if ( runtime->routes[index].active != 0u )
				runtime->client.had_active_routes = 1u;
			if ( runtime->routes[index].active != 0u && runtime->routes[index].client_generation == runtime->client.generation )
				runtime->routes[index].abandoned = 1u;
		}
}

static void SparkModelResidentdRequestSessionResetLocked(SparkModelResidentdRuntime *runtime,uint64_t submission_id,SparkStatus status)
{
	runtime->session_reset_count++;
	fprintf(stderr,"model_residentd session_reset rank=%u submission=%llu abort=%s resets=%llu: the driver's cache state for this route is unknown, so the rank drops its client and resets every lane before the next hello instead of restarting\n",
		runtime->rank_plan.rank_index,(unsigned long long)submission_id,SparkStatusToString(status),(unsigned long long)runtime->session_reset_count);
	SparkModelResidentdCloseClientLocked(runtime);
	runtime->client.generation += 1u;
	if ( runtime->client.generation == 0u )
		runtime->client.generation = 1u;
	runtime->client.pending_client_reset = runtime->client.generation;
}

static SparkStatus SparkModelResidentdAbortPreparedRoutes(
	SparkModelResidentdRuntime *runtime)
{
	SparkModelResidentdRoute *route;
	SparkStatus status;
	uint32_t index;
	for (index=0u; index<runtime->route_capacity; index++)
	{
		pthread_mutex_lock(&runtime->mutex);
		route = &runtime->routes[index];
		if ( route->active == 0u || route->abandoned == 0u ||
			route->state != SPARK_MODEL_RESIDENTD_ROUTE_RESERVED )
		{
			pthread_mutex_unlock(&runtime->mutex);
			continue;
		}
		route->state = SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING;
		pthread_mutex_unlock(&runtime->mutex);
		status = SparkModelServingAdapterResolvePrefetch(
			&runtime->adapter_library.adapter_interface,runtime->adapter_state,
			&route->submission,SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
		pthread_mutex_lock(&runtime->mutex);
		if ( status == SPARK_STATUS_OK )
		{
			route->prepared_cache = 0u;
			status = SparkModelResidentdDeactivateRouteLocked(runtime,route);
		}
		else if ( status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING )
			route->state = SPARK_MODEL_RESIDENTD_ROUTE_RESERVED;
		else
		{
			route->prepared_cache = 0u;
			(void)SparkModelResidentdFailRouteLocked(route,status,1u);
			SparkModelResidentdRequestSessionResetLocked(runtime,route->submission_id,status);
		}
		pthread_mutex_unlock(&runtime->mutex);
	}
	return(SPARK_STATUS_OK);
}

static void SparkModelResidentdCloseClient(SparkModelResidentdRuntime *runtime)
{
	SparkStatus status;
	pthread_mutex_lock(&runtime->mutex);
	SparkModelResidentdCloseClientLocked(runtime);
	pthread_mutex_unlock(&runtime->mutex);
	status = SparkModelResidentdAbortPreparedRoutes(runtime);
	if ( status != SPARK_STATUS_OK )
		atomic_store(&runtime->failed_status,status);
}

static void SparkModelResidentdDetachClient(SparkModelResidentdRuntime *runtime)
{
	SparkModelResidentdCloseClient(runtime);
}

static SparkStatus SparkModelResidentdQuiesceAdapter(
	SparkModelResidentdRuntime *runtime)
{
	const struct timespec sleep_time = {0,SPARK_MODEL_RESIDENTD_QUIESCE_POLL_NS};
	uint64_t deadline,now;
	SparkStatus progress_status,quiesce_status;
	if ( runtime->adapter_state == 0 )
		quiesce_status = SPARK_STATUS_OK;
	else
	{
		now = SparkMonotonicNs();
		if ( now == 0u )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		deadline = now + SPARK_MODEL_RESIDENTD_QUIESCE_TIMEOUT_NS;
		for (;;)
		{
			quiesce_status = runtime->adapter_library.adapter_interface.quiesce(runtime->adapter_state,deadline);
			if ( quiesce_status == SPARK_STATUS_OK )
				break;
			if ( quiesce_status != SPARK_STATUS_BUSY && quiesce_status != SPARK_STATUS_PENDING )
				SPARK_RETURN(quiesce_status);
			progress_status = runtime->adapter_library.adapter_interface.progress(runtime->adapter_state,SPARK_MODEL_RESIDENTD_PROGRESS_STEPS);
			if ( progress_status != SPARK_STATUS_OK && progress_status != SPARK_STATUS_BUSY && progress_status != SPARK_STATUS_PENDING )
				SPARK_RETURN(progress_status);
			(void)nanosleep(&sleep_time,0);
			now = SparkMonotonicNs();
			if ( now == 0u )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( now >= deadline )
				SPARK_FAIL(SPARK_STATUS_BUSY);
		}
	}
	if ( runtime->execution_stream != 0 && SparkGpuStreamSynchronize(runtime->execution_stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( runtime->transport_stream != 0 && SparkGpuStreamSynchronize(runtime->transport_stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return(SPARK_STATUS_OK);
}

static void SparkModelResidentdDestroy(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentdConfiguration *configuration)
{
	SparkStatus status;
	uint32_t index;
	if ( runtime == 0 )
		return;
	SparkModelResidentdCloseClient(runtime);
	if ( runtime->listen_fd >= 0 )
		close(runtime->listen_fd);
	if ( runtime->candidate_fd >= 0 )
		close(runtime->candidate_fd);
	if ( configuration != 0 && runtime->control_endpoint_kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX && configuration->socket_path != 0 )
		unlink(configuration->socket_path);
	status = SparkModelResidentdQuiesceAdapter(runtime);
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr,"model_residentd quiesce=%s; preserving live resources until process exit\n",SparkStatusToString(status));
		return;
	}
	SparkHiddenTransportClose(runtime->input_transport);
	SparkHiddenTransportClose(runtime->output_transport);
	runtime->input_transport = 0;
	runtime->output_transport = 0;
	SparkHiddenTransportUnloadInterface(&runtime->transport_library);
	if ( runtime->adapter_library.adapter_interface.destroy != 0 && runtime->adapter_state != 0 )
		runtime->adapter_library.adapter_interface.destroy(runtime->adapter_state);
	runtime->adapter_state = 0;
	SparkModelServingAdapterUnloadInterface(&runtime->adapter_library);
	if ( runtime->slots != 0 )
		for (index=0u; index<runtime->route_capacity; index++)
		{
			SparkModelResidentdFreeBoundary(&runtime->slots[index].input,runtime->memory_mode);
			SparkModelResidentdFreeBoundary(&runtime->slots[index].output,runtime->memory_mode);
		}
	if ( runtime->execution_stream != 0 )
		(void)SparkGpuStreamDestroy(runtime->execution_stream);
	if ( runtime->transport_stream != 0 )
		(void)SparkGpuStreamDestroy(runtime->transport_stream);
	if ( runtime->wake_read_fd >= 0 )
		close(runtime->wake_read_fd);
	if ( runtime->wake_write_fd >= 0 )
		close(runtime->wake_write_fd);
	free(runtime->client.input);
	free(runtime->client.output_storage);
	free(runtime->client.output);
	free(runtime->expanded_message);
	free(runtime->continued_lanes);
	free(runtime->route_messages);
	free(runtime->sequence_slots);
	free(runtime->slots);
	free(runtime->routes);
	pthread_mutex_destroy(&runtime->mutex);
}

static void SparkModelResidentdAcceptClient(SparkModelResidentdRuntime *runtime)
{
	int32_t fd;
	fd = accept(runtime->listen_fd,0,0);
	if ( fd < 0 )
		return;
	if ( SparkModelResidentdSetNonblocking(fd) != 0 ||
		SparkModelResidentConfigureSocket(fd) != SPARK_STATUS_OK )
	{
		close(fd);
		return;
	}
	if ( runtime->control_endpoint_kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP &&
		SparkModelResidentConfigureTcp(fd) != SPARK_STATUS_OK )
	{
		fprintf(stderr,"model_residentd TCP configuration failed: %s\n",strerror(errno));
		close(fd);
		return;
	}
	if ( runtime->candidate_fd >= 0 )
		close(runtime->candidate_fd);
	runtime->candidate_fd = fd;
	runtime->candidate_input_bytes = 0u;
}

static SparkModelResidentdRoute *SparkModelResidentdReserveRoute(
	SparkModelResidentdRuntime *runtime,
	const SparkModelServingSubmission *submission,
	uint64_t message_id)
{
	SparkModelResidentdRoute *route;
	uint32_t index;
	if ( SparkModelResidentdFindRoute(runtime,submission->submission_id) != 0 )
		return(0);
	for (index=0u; index<runtime->route_capacity; index++)
	{
		route = &runtime->routes[index];
		if ( route->active == 0u )
		{
			memset(route,0,offsetof(SparkModelResidentdRoute,completion));
			SparkModelServingCompletionReset(&route->completion);
			route->active = 1u;
			route->active_since_ns = SparkMonotonicNs();
			if ( runtime->frame_flush_ns != 0u && route->active_since_ns >= runtime->frame_flush_ns )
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
			return(route);
		}
	}
	return(0);
}

static void SparkModelResidentdInitializePacket(
	SparkModelResidentdRuntime *runtime,
	SparkHiddenTransportPacket *packet,
	const SparkModelServingSubmission *submission,
	const void *hidden_bf16,
	const void *sideband_payload,
	uint32_t sideband_kind,
	uint32_t sideband_bytes_per_sequence)
{
	memset(packet,0,sizeof(*packet));
	packet->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
	packet->descriptor_bytes = SPARK_HIDDEN_TRANSPORT_PACKET_BYTES;
	packet->flags = SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_BF16 |
		SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_DEVICE_POINTER;
	packet->active_sequence_count = submission->row_count;
	packet->hidden_dimension = runtime->rank_plan.boundary_element_count;
	packet->bytes_per_sequence = (uint32_t)runtime->rank_plan.boundary_bytes_per_sequence;
	packet->sequence_id = submission->submission_id;
	packet->token_index = submission->dispatch_generation;
	packet->hidden_bf16 = hidden_bf16;
	packet->cuda_stream = runtime->transport_stream;
	if ( sideband_bytes_per_sequence != 0u )
	{
		packet->flags |= SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_SIDEBAND_PAYLOAD;
		packet->sideband_payload = sideband_payload;
		packet->sideband_kind = sideband_kind;
		packet->sideband_bytes_per_sequence = sideband_bytes_per_sequence;
	}
}

static void *SparkModelResidentdSidebandAddress(
	const SparkModelResidentdBoundary *boundary,
	const SparkPipelineRuntimeRankPlan *rank_plan)
{
	uint64_t primary_capacity;
	if ( boundary == 0 || rank_plan == 0 || boundary->cuda_address == 0 )
		return(0);
	primary_capacity = rank_plan->boundary_bytes_per_sequence * rank_plan->max_input_row_count;
	return((uint8_t *)boundary->cuda_address + primary_capacity);
}

static const void *SparkModelResidentdRebase(const void *pointer,const void *from,void *to)
{
	return(pointer != 0 ? (const void *)((uint8_t *)to + ((const uint8_t *)pointer - (const uint8_t *)from)) : 0);
}

static void SparkModelResidentdRebaseSubmission(SparkModelServingSubmission *submission,const void *from,void *to)
{
	submission->lanes = (const SparkModelServingLane *)SparkModelResidentdRebase(submission->lanes,from,to);
	submission->token_ids = (const uint32_t *)SparkModelResidentdRebase(submission->token_ids,from,to);
	submission->row_lane_indices = (const uint32_t *)SparkModelResidentdRebase(submission->row_lane_indices,from,to);
	submission->row_positions = (const uint64_t *)SparkModelResidentdRebase(submission->row_positions,from,to);
	submission->row_sequence_ids = (const uint64_t *)SparkModelResidentdRebase(submission->row_sequence_ids,from,to);
	submission->row_parent_rows = (const uint32_t *)SparkModelResidentdRebase(submission->row_parent_rows,from,to);
	submission->row_slots = (const uint32_t *)SparkModelResidentdRebase(submission->row_slots,from,to);
	submission->model_extension = SparkModelResidentdRebase(submission->model_extension,from,to);
	submission->cache_block_identities = (const SparkModelServingCacheIdentity *)SparkModelResidentdRebase(submission->cache_block_identities,from,to);
}

static SparkStatus SparkModelResidentdBindRoute(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route,
	const void *message,
	uint32_t message_bytes,
	const SparkModelServingSubmission *submission,
	uint32_t decision_required)
{
	SparkModelResidentdSlot *slot;
	uint64_t hidden_bytes,input_sideband_bytes,output_sideband_bytes;
	void *input_sideband_address,*output_sideband_address;
	SparkStatus status;
	if ( runtime == 0 || route == 0 || message == 0 || submission == 0 || message_bytes > runtime->route_message_capacity || route->slot_index >= runtime->route_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	slot = &runtime->slots[route->slot_index];
	memcpy(slot->message,message,message_bytes);
	route->message_bytes = message_bytes;
	route->submission = *submission;
	SparkModelResidentdRebaseSubmission(&route->submission,message,slot->message);
	hidden_bytes = (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_PARALLEL_FANOUT) == 0u ||
		(runtime->adapter_library.adapter_interface.descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u ?
		(uint64_t)route->submission.row_count * runtime->rank_plan.boundary_bytes_per_sequence : 0u;
	input_sideband_bytes = (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) != 0u ? (uint64_t)route->submission.row_count * runtime->rank_plan.input_sideband_bytes_per_sequence : 0u;
	output_sideband_bytes = (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u ? (uint64_t)route->submission.row_count * runtime->rank_plan.output_sideband_bytes_per_sequence : 0u;
	if ( hidden_bytes + input_sideband_bytes > runtime->rank_plan.input_max_packet_bytes || hidden_bytes + output_sideband_bytes > runtime->rank_plan.output_max_packet_bytes )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	pthread_mutex_lock(&runtime->mutex);
	status = SparkModelResidentdClaimResidentSlotsLocked(runtime,route);
	pthread_mutex_unlock(&runtime->mutex);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	if ( SparkModelServingWorkKindUsesRows(route->submission.work_kind) != 0u && (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) != 0u )
	{
		input_sideband_address = runtime->rank_plan.input_sideband_bytes_per_sequence != 0u ? SparkModelResidentdSidebandAddress(&slot->input,&runtime->rank_plan) : 0;
		route->submission.hidden_input_address = slot->input.cuda_address;
		route->submission.hidden_input_bytes = hidden_bytes;
		route->submission.boundary_sideband_input_address = input_sideband_address;
		route->submission.boundary_sideband_input_bytes = input_sideband_bytes;
		SparkModelResidentdInitializePacket(runtime,&route->input_packet,&route->submission,slot->input.cuda_address,input_sideband_address,runtime->rank_plan.input_sideband_kind,runtime->rank_plan.input_sideband_bytes_per_sequence);
		route->ready_state = SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT;
	}
	else
		route->ready_state = SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER;
	if ( SparkModelServingWorkKindUsesRows(route->submission.work_kind) != 0u && (runtime->rank_plan.flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u )
	{
		output_sideband_address = runtime->rank_plan.output_sideband_bytes_per_sequence != 0u ? SparkModelResidentdSidebandAddress(&slot->output,&runtime->rank_plan) : 0;
		route->submission.hidden_output_address = slot->output.cuda_address;
		route->submission.hidden_output_bytes = hidden_bytes;
		route->submission.boundary_sideband_output_address = output_sideband_address;
		route->submission.boundary_sideband_output_bytes = output_sideband_bytes;
		SparkModelResidentdInitializePacket(runtime,&route->output_packet,&route->submission,slot->output.cuda_address,output_sideband_address,runtime->rank_plan.output_sideband_kind,runtime->rank_plan.output_sideband_bytes_per_sequence);
	}
	route->decision_required = decision_required;
	route->prepared_cache = decision_required;
	route->state = decision_required != 0u ? SPARK_MODEL_RESIDENTD_ROUTE_RESERVED : route->ready_state;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdFinishHello(SparkModelResidentdRuntime *runtime)
{
	SparkModelResidentIpcHelloAck ack;
	SparkStatus status;
	if ( runtime->client.hello_message_id == 0u ||
		runtime->client.pending_client_reset != 0u || runtime->client.fd < 0 )
		return(SPARK_STATUS_OK);
	status = SparkModelResidentIpcInitializeHelloAck(&ack,
		runtime->client.hello_message_id,SPARK_STATUS_OK,
		runtime->rank_plan.rank_index,runtime->rank_plan.stage_index,
		runtime->client.generation,runtime->client.session_epoch,
		runtime->adapter_library.adapter_interface.descriptor,&runtime->runtime_limits,
		runtime->adapter_max_sequence_positions);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	pthread_mutex_lock(&runtime->mutex);
	ack.submission_id_floor = runtime->submission_id_floor;
	status = SparkModelResidentdQueueRawLocked(runtime,&ack,sizeof(ack));
	if ( status == SPARK_STATUS_OK )
	{
		runtime->client.hello_complete = 1u;
		runtime->client.last_message_id = runtime->client.hello_message_id;
		runtime->client.hello_message_id = 0u;
	}
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdProcessHello(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	const SparkModelResidentIpcHello *hello = message;
	SparkStatus status = SparkModelResidentIpcValidateHello(hello,message_bytes,
		runtime->rank_plan.rank_index,runtime->rank_plan.stage_index,
		runtime->adapter_library.adapter_interface.descriptor);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	runtime->client.session_epoch = hello->session_epoch;
	runtime->client.hello_message_id = hello->header.message_id;
	return(SparkModelResidentdFinishHello(runtime));
}

static SparkStatus SparkModelResidentdAdoptCandidate(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentIpcHello *hello)
{
	SparkStatus status;
	int32_t fd = runtime->candidate_fd;
	runtime->candidate_fd = -1;
	status = SparkModelResidentIpcValidateHello(hello,
		SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES,runtime->rank_plan.rank_index,
		runtime->rank_plan.stage_index,
		runtime->adapter_library.adapter_interface.descriptor);
	if ( status != SPARK_STATUS_OK )
	{
		close(fd);
		SPARK_RETURN(status);
	}
	if ( runtime->client.fd >= 0 )
	{
		SparkModelResidentIpcHelloAck ack;
		fprintf(stderr,"model_residentd client_rejected status=BUSY rank=%u owner_session=%llu candidate_session=%llu; stop the owning API before reconnecting\n",
			runtime->rank_plan.rank_index,
			(unsigned long long)runtime->client.session_epoch,
			(unsigned long long)hello->session_epoch);
		status = SparkModelResidentIpcInitializeHelloAck(&ack,
			hello->header.message_id,SPARK_STATUS_BUSY,
			runtime->rank_plan.rank_index,runtime->rank_plan.stage_index,
			runtime->client.generation,hello->session_epoch,
			runtime->adapter_library.adapter_interface.descriptor,&runtime->runtime_limits,
			runtime->adapter_max_sequence_positions);
		if ( status == SPARK_STATUS_OK && SparkIoSend(fd,&ack,sizeof(ack)) != sizeof(ack) )
			fprintf(stderr,"model_residentd client_rejection_reply_failed rank=%u\n",runtime->rank_plan.rank_index);
		close(fd);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	SparkModelResidentdCloseClient(runtime);
	if ( atomic_load(&runtime->failed_status) != SPARK_STATUS_OK )
	{
		close(fd);
		SPARK_RETURN((SparkStatus)atomic_load(&runtime->failed_status));
	}
	if ( runtime->client.session_epoch != 0u )
	{
		runtime->client.generation += 1u;
		if ( runtime->client.generation == 0u )
			runtime->client.generation = 1u;
		runtime->client.pending_client_reset = runtime->client.generation;
	}
	runtime->client.fd = fd;
	runtime->client.last_activity_ns = SparkMonotonicNs();
	return(SparkModelResidentdProcessHello(runtime,hello,
		SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES));
}

static void SparkModelResidentdReadCandidate(
	SparkModelResidentdRuntime *runtime)
{
	const SparkModelResidentIpcHeader *header;
	ssize_t bytes_read;
	if ( runtime->candidate_fd < 0 )
		return;
	if ( runtime->candidate_input_bytes >= sizeof(runtime->candidate_input) )
	{
		close(runtime->candidate_fd);
		runtime->candidate_fd = -1;
		runtime->candidate_input_bytes = 0u;
		return;
	}
	bytes_read = read(runtime->candidate_fd,
		runtime->candidate_input + runtime->candidate_input_bytes,
		SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES - runtime->candidate_input_bytes);
	if ( bytes_read == 0 )
	{
		close(runtime->candidate_fd);
		runtime->candidate_fd = -1;
		runtime->candidate_input_bytes = 0u;
		return;
	}
	if ( bytes_read < 0 )
	{
		if ( errno != EAGAIN && errno != EWOULDBLOCK )
		{
			close(runtime->candidate_fd);
			runtime->candidate_fd = -1;
			runtime->candidate_input_bytes = 0u;
		}
		return;
	}
	runtime->candidate_input_bytes += (uint32_t)bytes_read;
	if ( runtime->candidate_input_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES )
		return;
	header = (const SparkModelResidentIpcHeader *)runtime->candidate_input;
	if ( runtime->candidate_input_bytes >= SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES &&
		( header->kind != SPARK_MODEL_RESIDENT_IPC_KIND_HELLO ||
		 header->message_bytes != SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES ) )
	{
		close(runtime->candidate_fd);
		runtime->candidate_fd = -1;
		runtime->candidate_input_bytes = 0u;
		return;
	}
	if ( runtime->candidate_input_bytes < SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES )
		return;
	(void)SparkModelResidentdAdoptCandidate(runtime,
		(const SparkModelResidentIpcHello *)runtime->candidate_input);
	runtime->candidate_input_bytes = 0u;
}

static SparkStatus SparkModelResidentdQueueSubmitResult(
	SparkModelResidentdRuntime *runtime,
	uint64_t message_id,
	uint64_t submission_id,
	SparkStatus submit_status,
	SparkModelResidentdRoute *route)
{
	SparkModelResidentIpcSubmitResult result;
	SparkStatus status;
	status = SparkModelResidentIpcInitializeSubmitResult(&result,message_id,submission_id,submit_status);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdQueueRawLocked(runtime,&result,sizeof(result));
	if ( route != 0 && submit_status == SPARK_STATUS_OK && status == SPARK_STATUS_OK )
		route->result_queued = 1u;
#ifdef DEBUG
	{
		static uint32_t submit_result_trace;
		if ( submit_result_trace < 12u )
		{
			submit_result_trace++;
			fprintf(stderr,
			    "SUBMIT-RESULT-TRACE id=%llu status=%d queued=%u output_count=%u fd=%d\n",
			    (unsigned long long)submission_id,(int)submit_status,
			    (unsigned)(route != 0 ? route->result_queued : 2u),
			    (unsigned)runtime->client.output_count,
			    runtime->client.fd);
		}
	}
#endif
	SPARK_RETURN(status);
}

static uint32_t SparkModelResidentdIdentityPresent(const SparkModelServingCacheIdentity *identity)
{
	uint32_t index,present;
	present = 0u;
	for (index=0u; index<sizeof(identity->sha256); index++)
		present |= identity->sha256[index];
	return(present != 0u ? 1u : 0u);
}

static void SparkModelResidentdLogSubmission(const char *tag,const SparkModelServingSubmission *submission,SparkStatus status)
{
	const SparkModelServingLane *lane;
	uint32_t index;
	fprintf(stderr,"%s id=%llu kind=%u status=%s lanes=%u/%u rows=%u tokens_per_sequence=%u position=%llu\n",tag,(unsigned long long)submission->submission_id,submission->work_kind,SparkStatusToString(status),submission->active_sequence_count,submission->lane_count,submission->row_count,submission->tokens_per_sequence,(unsigned long long)submission->sequence_position);
	for (index=0u; submission->lanes != 0 && index<submission->lane_count && index<SPARK_MODEL_RESIDENTD_LOG_LANES; index++)
	{
		lane = &submission->lanes[index];
		fprintf(stderr,"%s-LANE id=%llu lane=%u slot=%u request=%llu/%llu step=%llu sequence=%llu position=%llu context=%u flags=0x%x prefix=%u/%u publish=%u/%u\n",tag,(unsigned long long)submission->submission_id,index,lane->resident_sequence_slot,(unsigned long long)lane->request_id,(unsigned long long)lane->request_generation,(unsigned long long)lane->step_generation,(unsigned long long)lane->sequence_id,(unsigned long long)lane->sequence_position,lane->context_token_count,lane->flags,lane->cache_prefix_token_count,SparkModelResidentdIdentityPresent(&lane->cache_prefix_identity),lane->cache_publish_token_count,SparkModelResidentdIdentityPresent(&lane->cache_publish_identity));
	}
	for (index=0u; submission->row_lane_indices != 0 && submission->row_positions != 0 && submission->row_sequence_ids != 0 && index<submission->row_count && index<SPARK_MODEL_RESIDENTD_LOG_ROWS; index++)
		fprintf(stderr,"%s-ROW id=%llu row=%u lane=%u sequence=%llu position=%llu\n",tag,(unsigned long long)submission->submission_id,index,submission->row_lane_indices[index],(unsigned long long)submission->row_sequence_ids[index],(unsigned long long)submission->row_positions[index]);
}

static SparkStatus SparkModelResidentdProcessSubmission(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	const SparkModelResidentIpcSubmit *wire;
	SparkModelServingSubmission submission;
	SparkModelResidentdRoute *route;
	SparkStatus cleanup_status,queue_status,resolution_status,status;
	uint32_t cache_prepared,decoded;
	uint64_t decoded_ns;
	wire = (const SparkModelResidentIpcSubmit *)message;
#ifdef DEBUG
	fprintf(stderr,"SUBMIT-ARRIVED id=%llu bytes=%u\n",
		(unsigned long long)(message_bytes >= 24u ? wire->submission_id : 0ull),
		(unsigned)message_bytes);
#endif
	status = SparkModelResidentIpcDecodeSubmission(message,message_bytes,&submission);
	decoded_ns = SparkMonotonicNs();
	decoded = status == SPARK_STATUS_OK ? 1u : 0u;
	if ( status == SPARK_STATUS_OK && (runtime->client.hello_complete == 0u ||
		runtime->client.pending_client_reset != 0u) )
		status = SPARK_STATUS_BUSY;
	if ( status == SPARK_STATUS_OK )
		status = SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(runtime->adapter_library.adapter_interface.descriptor,&runtime->runtime_limits,&submission);
	if ( status == SPARK_STATUS_OK && submission.submission_id <= runtime->client.last_submission_id )
		status = submission.submission_id == runtime->client.last_submission_id ? SPARK_STATUS_DUPLICATE : SPARK_STATUS_INVALID_ARGUMENT;
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"ADMIT9-RESIDENTD submission=%llu status=%u last_submission=%llu\n",
			(unsigned long long)submission.submission_id,(unsigned)status,
			(unsigned long long)runtime->client.last_submission_id);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelServingAdapterPrepareSubmission(&runtime->adapter_library.adapter_interface,runtime->adapter_state,&submission);
	cache_prepared = status == SPARK_STATUS_OK ? 1u : 0u;
	route = 0;
	if ( status == SPARK_STATUS_OK )
	{
		pthread_mutex_lock(&runtime->mutex);
		route = SparkModelResidentdReserveRoute(runtime,&submission,wire->header.message_id);
		pthread_mutex_unlock(&runtime->mutex);
		if ( route == 0 )
			status = SPARK_STATUS_BUSY;
	}
	if ( status == SPARK_STATUS_OK )
	{
		if ( submission.deadline_time_ns != 0u )
			submission.deadline_time_ns += SparkMonotonicNs() - decoded_ns;
		status = SparkModelResidentdBindRoute(runtime,route,message,message_bytes,&submission,1u);
		if ( status == SPARK_STATUS_OK )
			route->prepared_cache = cache_prepared;
	}
	resolution_status = SPARK_STATUS_OK;
	if ( status != SPARK_STATUS_OK && cache_prepared != 0u )
	{
		resolution_status = SparkModelServingAdapterResolvePrefetch(
			&runtime->adapter_library.adapter_interface,runtime->adapter_state,
			&submission,SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
		if ( resolution_status == SPARK_STATUS_OK )
			cache_prepared = 0u;
		else
			status = resolution_status;
	}
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"model_residentd submission_rejected status=%u id=%llu kind=%u rows=%u lanes=%u last_id=%llu\n",
			(uint32_t)status,(unsigned long long)submission.submission_id,submission.work_kind,
			submission.row_count,submission.active_sequence_count,
			(unsigned long long)runtime->client.last_submission_id);
	if ( decoded != 0u && status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY && status != SPARK_STATUS_PENDING && status != SPARK_STATUS_DUPLICATE )
		SparkModelResidentdLogSubmission("SUBMISSION-REJECTED",&submission,status);
	pthread_mutex_lock(&runtime->mutex);
	if ( route != 0 && status != SPARK_STATUS_OK )
	{
		if ( resolution_status == SPARK_STATUS_OK )
			cleanup_status = SparkModelResidentdDeactivateRouteLocked(runtime,
				route);
		else
		{
			route->prepared_cache |= cache_prepared;
			(void)SparkModelResidentdFailRouteLocked(route,status,0u);
			cleanup_status = SPARK_STATUS_OK;
		}
		if ( cleanup_status != SPARK_STATUS_OK )
			status = cleanup_status;
	}
	queue_status = SparkModelResidentdQueueSubmitResult(runtime,wire->header.message_id,wire->submission_id,status,route);
	if ( queue_status == SPARK_STATUS_OK && route != 0 && route->active != 0u && route->state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED )
		route->failure_delivered = 1u;
	if ( queue_status == SPARK_STATUS_OK && status == SPARK_STATUS_OK )
	{
		runtime->client.last_submission_id = submission.submission_id;
		if ( submission.submission_id > runtime->submission_id_floor )
			runtime->submission_id_floor = submission.submission_id;
	}
	pthread_mutex_unlock(&runtime->mutex);
	if ( queue_status != SPARK_STATUS_OK && route != 0 && status == SPARK_STATUS_OK )
	{
		if ( cache_prepared != 0u )
			resolution_status = SparkModelServingAdapterResolvePrefetch(
				&runtime->adapter_library.adapter_interface,
				runtime->adapter_state,&route->submission,
				SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
		pthread_mutex_lock(&runtime->mutex);
		if ( resolution_status == SPARK_STATUS_OK )
			cleanup_status = SparkModelResidentdDeactivateRouteLocked(runtime,
				route);
		else
		{
			(void)SparkModelResidentdFailRouteLocked(route,queue_status,0u);
			cleanup_status = resolution_status;
		}
		pthread_mutex_unlock(&runtime->mutex);
		if ( cleanup_status != SPARK_STATUS_OK )
			SPARK_RETURN(cleanup_status);
	}
	SPARK_RETURN(queue_status);
}

static SparkStatus SparkModelResidentdValidateContinuationLease(
	const SparkModelResidentdRuntime *runtime,
	const SparkModelResidentIpcSubmit *wire,
	const SparkModelServingSubmission *submission)
{
	const SparkModelResidentdSequenceSlot *slot;
	const SparkModelServingLane *lane;
	SparkStatus status;
	uint32_t lane_index;
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( (runtime->adapter_library.adapter_interface.descriptor->
		capability_flags &
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( wire->client_generation != runtime->client.generation )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for (lane_index=0u; lane_index<submission->active_sequence_count;
		lane_index++)
	{
		lane = &submission->lanes[lane_index];
		slot = &runtime->sequence_slots[lane->resident_sequence_slot];
		if ( SparkModelResidentdSequenceSlotMatches(slot,lane) == 0u )
		{
			fprintf(stderr,"model_residentd slot_mismatch slot=%u bound=%u slot_req=%llu slot_gen=%llu slot_seq=%llu lane_req=%llu lane_gen=%llu lane_seq=%llu pos=%llu\n",
				(unsigned)lane->resident_sequence_slot,(unsigned)slot->bound,
				(unsigned long long)slot->request_id,(unsigned long long)slot->request_generation,
				(unsigned long long)slot->sequence_id,
				(unsigned long long)lane->request_id,(unsigned long long)lane->request_generation,
				(unsigned long long)lane->sequence_id,(unsigned long long)lane->sequence_position);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		status = SparkModelContinuationLeaseValidate(&slot->lease,
			wire->client_generation,submission->control_generation,
			lane->sequence_position,lane->step_generation);
		if ( status != SPARK_STATUS_OK )
		{
			fprintf(stderr,"model_residentd lease_reject slot=%u status=%u client_gen=%llu control_gen=%llu pos=%llu step_gen=%llu\n",
				(unsigned)lane->resident_sequence_slot,(unsigned)status,
				(unsigned long long)wire->client_generation,
				(unsigned long long)submission->control_generation,
				(unsigned long long)lane->sequence_position,
				(unsigned long long)lane->step_generation);
			SPARK_RETURN(status);
		}
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdProcessContinuation(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	const SparkModelResidentIpcSubmit *wire;
	SparkModelServingSubmission submission;
	SparkModelResidentdRoute *route;
	SparkStatus cleanup_status,status;
	wire = (const SparkModelResidentIpcSubmit *)message;
	status = SparkModelResidentIpcDecodeSubmission(message,message_bytes,
		&submission);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(
			runtime->adapter_library.adapter_interface.descriptor,
			&runtime->runtime_limits,&submission);
	if ( status == SPARK_STATUS_OK && submission.submission_id <=
		runtime->client.last_submission_id )
		status = SPARK_STATUS_INVALID_ARGUMENT;
	pthread_mutex_lock(&runtime->mutex);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdValidateContinuationLease(runtime,wire,
			&submission);
	route = status == SPARK_STATUS_OK ? SparkModelResidentdReserveRoute(runtime,
		&submission,wire->header.message_id) : 0;
	pthread_mutex_unlock(&runtime->mutex);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	if ( route == 0 )
		SPARK_FAIL(SPARK_STATUS_BUSY);
	status = SparkModelResidentdBindRoute(runtime,route,message,message_bytes,&submission,0u);
	pthread_mutex_lock(&runtime->mutex);
	if ( status == SPARK_STATUS_OK )
	{
		route->state = SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING;
		runtime->client.last_submission_id = submission.submission_id;
		if ( submission.submission_id > runtime->submission_id_floor )
			runtime->submission_id_floor = submission.submission_id;
	}
	else
	{
		cleanup_status = SparkModelResidentdDeactivateRouteLocked(runtime,route);
		if ( cleanup_status != SPARK_STATUS_OK )
			status = cleanup_status;
	}
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdProcessTokenContinuation(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	const SparkModelResidentIpcContinueToken *tokens;
	const SparkModelResidentdSequenceSlot *slot;
	uint32_t expanded_bytes,lane,token_count;
	SparkStatus status;
	status = SparkModelResidentIpcTokenContinuationTokens(message,message_bytes,&tokens,&token_count);
	if ( status == SPARK_STATUS_OK && token_count > runtime->runtime_limits.max_active_sequence_count )
		status = SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	pthread_mutex_lock(&runtime->mutex);
	for (lane=0u; status == SPARK_STATUS_OK && lane<token_count; lane++)
	{
		if ( tokens[lane].resident_sequence_slot >= runtime->runtime_limits.resident_sequence_capacity )
		{
			status = SPARK_STATUS_CAPACITY_EXCEEDED;
			break;
		}
		slot = &runtime->sequence_slots[tokens[lane].resident_sequence_slot];
		if ( slot->bound == 0u || SparkModelContinuationLeaseIsActive(&slot->lease) == 0u )
		{
			fprintf(stderr,"model_residentd token continuation refused: slot %u holds no leased lane\n",(unsigned)tokens[lane].resident_sequence_slot);
			status = SPARK_STATUS_SCHEMA_ERROR;
			break;
		}
		runtime->continued_lanes[lane] = slot->lane;
	}
	pthread_mutex_unlock(&runtime->mutex);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentIpcExpandTokenContinuation(message,message_bytes,runtime->continued_lanes,
			runtime->expanded_message,runtime->route_message_capacity,&expanded_bytes);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	return(SparkModelResidentdProcessContinuation(runtime,runtime->expanded_message,expanded_bytes));
}

static SparkStatus SparkModelResidentdProcessSpans(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	const SparkModelResidentIpcHeader *header = (const SparkModelResidentIpcHeader *)message;
	uint32_t expanded_bytes;
	SparkStatus status;
	status = SparkModelResidentIpcExpandSpans(message,message_bytes,runtime->expanded_message,runtime->route_message_capacity,&expanded_bytes);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	if ( header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS )
		return(SparkModelResidentdProcessContinuation(runtime,runtime->expanded_message,expanded_bytes));
	return(SparkModelResidentdProcessSubmission(runtime,runtime->expanded_message,expanded_bytes));
}

static SparkStatus SparkModelResidentdProcessDecision(
	SparkModelResidentdRuntime *runtime,
	const SparkModelResidentIpcDecision *decision,
	uint32_t message_bytes)
{
	SparkModelResidentdRoute *route;
	SparkModelResidentIpcDecisionResult result;
	SparkStatus queue_status,status;
	uint32_t resolution,slot_index;
	status = SparkModelResidentIpcValidateDecision(decision,message_bytes);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	pthread_mutex_lock(&runtime->mutex);
	route = SparkModelResidentdFindRoute(runtime,decision->submission_id);
	if ( route == 0 )
		status = SPARK_STATUS_NOT_FOUND;
	if ( status == SPARK_STATUS_OK && (route->decision_required == 0u || route->state != SPARK_MODEL_RESIDENTD_ROUTE_RESERVED || route->submission.control_generation != decision->control_generation || route->submission.transaction_id != decision->transaction_id || route->submission.dispatch_generation != decision->dispatch_generation) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	slot_index = status == SPARK_STATUS_OK ? route->slot_index : UINT32_MAX;
	if ( status == SPARK_STATUS_OK )
		route->state = SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING;
	pthread_mutex_unlock(&runtime->mutex);
	if ( status == SPARK_STATUS_OK )
	{
		resolution = decision->decision ==
			SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT ?
			SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT :
			SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT;
		status = SparkModelServingAdapterResolvePrefetch(
			&runtime->adapter_library.adapter_interface,runtime->adapter_state,
			&route->submission,resolution);
	}
	pthread_mutex_lock(&runtime->mutex);
#ifdef DEBUG
	fprintf(stderr,"DECISION id=%llu decision=%u status=%u slot=%u\n",
		(unsigned long long)decision->submission_id,
		(unsigned)decision->decision,(unsigned)status,
		(unsigned)(slot_index == UINT32_MAX ? 999u : slot_index));
#endif
	if ( slot_index != UINT32_MAX && (route != &runtime->routes[slot_index] ||
		route->active == 0u ||
		route->state != SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING ||
		route->submission_id != decision->submission_id) )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( slot_index != UINT32_MAX && status == SPARK_STATUS_OK )
	{
		route->prepared_cache = 0u;
		if ( decision->decision == SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT )
		{
			status = SparkModelResidentdEnqueueCommittedLocked(runtime,route);
			if ( status == SPARK_STATUS_OK )
				route->state = route->ready_state;
			else
				(void)SparkModelResidentdFailRouteLocked(route,status,0u);
		}
		else
			status = SparkModelResidentdDeactivateRouteLocked(runtime,route);
	}
	else if ( slot_index != UINT32_MAX && route->active != 0u &&
		route->state == SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING )
		(void)SparkModelResidentdFailRouteLocked(route,status,0u);
	queue_status = SparkModelResidentIpcInitializeDecisionResult(&result,decision,status);
	if ( queue_status == SPARK_STATUS_OK )
		queue_status = SparkModelResidentdQueueRawLocked(runtime,&result,sizeof(result));
	if ( queue_status == SPARK_STATUS_OK && slot_index != UINT32_MAX && route->active != 0u && route->state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED )
		route->failure_delivered = 1u;
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(queue_status);
}

static SparkStatus SparkModelResidentdProcessStatusRequest(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	SparkModelServingAdapterSnapshot snapshot;
	SparkModelResidentIpcStatusReport report;
	SparkStatus status,snapshot_status;
	status = SparkModelResidentIpcValidateHeader((const SparkModelResidentIpcHeader *)message,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REQUEST,SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	memset(&snapshot,0,sizeof(snapshot));
	snapshot_status = runtime->adapter_state != 0 && runtime->adapter_library.adapter_interface.snapshot != 0 ?
		runtime->adapter_library.adapter_interface.snapshot(runtime->adapter_state,&snapshot) : SPARK_STATUS_UNSUPPORTED;
	if ( snapshot_status != SPARK_STATUS_OK )
		memset(&snapshot,0,sizeof(snapshot));
	status = SparkModelResidentIpcInitializeStatusReport(&report,(const SparkModelResidentIpcStatusRequest *)message,snapshot_status,runtime->client.generation,
		runtime->rank_plan.rank_index,runtime->rank_plan.stage_index,(uint32_t)getpid(),&snapshot);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	pthread_mutex_lock(&runtime->mutex);
	status = SparkModelResidentdQueueRawLocked(runtime,&report,sizeof(report));
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdProcessCacheHint(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	const SparkModelResidentIpcCacheHint *hint = (const SparkModelResidentIpcCacheHint *)message;
	SparkStatus status;
	status = SparkModelResidentIpcValidateCacheHint(message,message_bytes);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	runtime->cache_hint_count++;
	if ( runtime->adapter_state == 0 || runtime->adapter_library.adapter_interface.cache_hint == 0 )
	{
		runtime->cache_hint_unsupported_count++;
		return(SPARK_STATUS_OK);
	}
	status = runtime->adapter_library.adapter_interface.cache_hint(runtime->adapter_state,&hint->identity,hint->token_count);
	if ( status != SPARK_STATUS_OK )
	{
		runtime->cache_hint_failure_count++;
		if ( (runtime->cache_hint_failure_count & (runtime->cache_hint_failure_count - 1u)) == 0u )
			fprintf(stderr,"model_residentd cache_hint status=%s tokens=%u failures=%llu\n",SparkStatusToString(status),hint->token_count,(unsigned long long)runtime->cache_hint_failure_count);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdProcessCacheProbe(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	const SparkModelResidentIpcCacheProbe *request = (const SparkModelResidentIpcCacheProbe *)message;
	SparkModelResidentIpcCacheProbeReport report;
	SparkModelServingCacheProbe probe;
	SparkStatus status,probe_status;
	status = SparkModelResidentIpcValidateCacheProbe(message,message_bytes);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	memset(&probe,0,sizeof(probe));
	probe_status = runtime->adapter_state != 0 && runtime->adapter_library.adapter_interface.cache_probe != 0 ?
		runtime->adapter_library.adapter_interface.cache_probe(runtime->adapter_state,&request->identity,request->token_count,&probe) : SPARK_STATUS_UNSUPPORTED;
	if ( probe_status != SPARK_STATUS_OK )
		memset(&probe,0,sizeof(probe));
	status = SparkModelResidentIpcInitializeCacheProbeReport(&report,request,probe_status,runtime->rank_plan.rank_index,&probe);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	pthread_mutex_lock(&runtime->mutex);
	status = SparkModelResidentdQueueRawLocked(runtime,&report,sizeof(report));
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdProcessMessage(
	SparkModelResidentdRuntime *runtime,
	const void *message,
	uint32_t message_bytes)
{
	const SparkModelResidentIpcHeader *header;
	SparkStatus status;
	if ( message == 0 || message_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	header = (const SparkModelResidentIpcHeader *)message;
	if ( header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_HELLO )
	{
		status = SparkModelResidentIpcValidateHeader(header,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_HELLO,SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
		status = runtime->client.hello_complete == 0u ? SparkModelResidentdProcessHello(runtime,message,message_bytes) : SPARK_STATUS_DUPLICATE;
		if ( status == SPARK_STATUS_OK )
			runtime->client.last_message_id = header->message_id;
		SPARK_RETURN(status);
	}
	if ( runtime->client.hello_complete == 0u || header->message_id <= runtime->client.last_message_id )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( SparkModelResidentIpcIsSubmissionKind(header->kind) != 0u )
	{
		status = SparkModelResidentIpcValidateHeader(header,message_bytes,header->kind,SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
		if ( header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS )
			status = SparkModelResidentdProcessTokenContinuation(runtime,message,
				message_bytes);
		else if ( header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS ||
			header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS )
			status = SparkModelResidentdProcessSpans(runtime,message,
				message_bytes);
		else if ( header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE )
			status = SparkModelResidentdProcessContinuation(runtime,message,
				message_bytes);
		else
			status = SparkModelResidentdProcessSubmission(runtime,message,
				message_bytes);
	}
	else if ( header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_DECISION )
		status = SparkModelResidentdProcessDecision(runtime,(const SparkModelResidentIpcDecision *)message,message_bytes);
	else if ( header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REQUEST )
		status = SparkModelResidentdProcessStatusRequest(runtime,message,message_bytes);
	else if ( header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_HINT )
		status = SparkModelResidentdProcessCacheHint(runtime,message,message_bytes);
	else if ( header->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE )
		status = SparkModelResidentdProcessCacheProbe(runtime,message,message_bytes);
	else
		status = SPARK_STATUS_UNSUPPORTED;
	if ( status == SPARK_STATUS_OK )
		runtime->client.last_message_id = header->message_id;
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdReadClient(
	SparkModelResidentdRuntime *runtime,
	uint32_t *submission_processed_out)
{
	SparkModelResidentIpcHeader *header;
	uint64_t generation;
	uint32_t drained,message_bytes,requested;
	ssize_t bytes_read;
	SparkStatus status;
	if ( submission_processed_out == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*submission_processed_out = 0u;
	drained = 0u;
	while ( runtime->client.fd >= 0 )
	{
		if ( runtime->client.input_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES )
			runtime->client.target_bytes = SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES;
		else
		{
			header = (SparkModelResidentIpcHeader *)runtime->client.input;
			if ( header->message_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES || header->message_bytes > runtime->client.input_capacity )
				SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
			runtime->client.target_bytes = header->message_bytes;
		}
		if ( runtime->client.input_bytes < runtime->client.target_bytes )
		{
			if ( drained != 0u )
				return(SPARK_STATUS_OK);
			requested = runtime->client.input_capacity - runtime->client.input_bytes;
			bytes_read = read(runtime->client.fd,runtime->client.input + runtime->client.input_bytes,requested);
			if ( bytes_read == 0 )
			{
				fprintf(stderr,"model_residentd client closed: peer eof fd=%d\n",runtime->client.fd);
				SparkModelResidentdDetachClient(runtime);
				return(SPARK_STATUS_OK);
			}
			if ( bytes_read < 0 && errno != EAGAIN && errno != EWOULDBLOCK )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			if ( bytes_read < 0 )
				return(SPARK_STATUS_OK);
			SparkModelResidentArmQuickAck(runtime->client.fd);
			runtime->client.input_bytes += (uint32_t)bytes_read;
			runtime->client.last_activity_ns = SparkMonotonicNs();
			drained = (uint32_t)bytes_read < requested ? 1u : 0u;
			continue;
		}
		header = (SparkModelResidentIpcHeader *)runtime->client.input;
		message_bytes = runtime->client.target_bytes;
		generation = runtime->client.generation;
		status = SparkModelResidentdProcessMessage(runtime,runtime->client.input,message_bytes);
		if ( status == SPARK_STATUS_OK && SparkModelResidentIpcIsSubmissionKind(header->kind) != 0u )
			*submission_processed_out = 1u;
		if ( runtime->client.fd < 0 || runtime->client.generation != generation )
			return(status);
		runtime->client.input_bytes -= message_bytes;
		if ( runtime->client.input_bytes != 0u )
			memmove(runtime->client.input,runtime->client.input + message_bytes,runtime->client.input_bytes);
		runtime->client.target_bytes = SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES;
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
	}
	return(SPARK_STATUS_OK);
}

static void SparkModelResidentdFrameSent(SparkModelResidentdRuntime *runtime)
{
	const uint64_t now_ns = SparkMonotonicNs();
	if ( runtime->frame_completed_ns != 0u && now_ns >= runtime->frame_completed_ns )
		runtime->frame_ns[3] += now_ns - runtime->frame_completed_ns;
	runtime->frame_completed_ns = 0u;
	runtime->frame_flush_ns = now_ns;
	if ( ++runtime->frame_count < 128u )
		return;
	fprintf(stderr,"RESIDENTD-FRAMES rank=%u frames=%u idle_after_completion_ms=%.3f to_adapter_ms=%.3f adapter_ms=%.3f to_sent_ms=%.3f\n",
		runtime->rank_plan.rank_index,runtime->frame_count,(double)runtime->frame_ns[0] / runtime->frame_count / 1e6,
		(double)runtime->frame_ns[1] / runtime->frame_count / 1e6,(double)runtime->frame_ns[2] / runtime->frame_count / 1e6,
		(double)runtime->frame_ns[3] / runtime->frame_count / 1e6);
	memset(runtime->frame_ns,0,sizeof(runtime->frame_ns));
	runtime->frame_count = 0u;
}

static SparkStatus SparkModelResidentdWriteClient(SparkModelResidentdRuntime *runtime)
{
	SparkModelResidentdOutput *output;
	ssize_t bytes_written;
	uint32_t close_client;
	close_client = 0u;
	pthread_mutex_lock(&runtime->mutex);
	while ( runtime->client.fd >= 0 && runtime->client.output_count != 0u )
	{
		output = &runtime->client.output[runtime->client.output_head];
		bytes_written = SparkIoSend(runtime->client.fd,output->message + output->sent_bytes,output->message_bytes - output->sent_bytes);
		if ( bytes_written <= 0 )
		{
			pthread_mutex_unlock(&runtime->mutex);
			if ( bytes_written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) )
				return(SPARK_STATUS_OK);
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		output->sent_bytes += (uint32_t)bytes_written;
#ifdef DEBUG
		{
			static uint32_t flush_trace;
			if ( flush_trace < 12u )
			{
				flush_trace++;
				fprintf(stderr,
				    "FLUSH-TRACE fd=%d wrote=%u of %u remaining=%u\n",
				    runtime->client.fd,
				    (unsigned)bytes_written,
				    (unsigned)output->message_bytes,
				    (unsigned)runtime->client.output_count);
			}
		}
#endif
		if ( output->sent_bytes != output->message_bytes )
			break;
		if ( ((const SparkModelResidentIpcHeader *)output->message)->kind == SPARK_MODEL_RESIDENT_IPC_KIND_COMPLETION )
			SparkModelResidentdFrameSent(runtime);
		runtime->client.output_head = (runtime->client.output_head + 1u) % runtime->client.output_capacity;
		runtime->client.output_count--;
	}
	if ( runtime->client.close_after_output != 0u && runtime->client.output_count == 0u )
		close_client = 1u;
	pthread_mutex_unlock(&runtime->mutex);
	if ( close_client != 0u )
		SparkModelResidentdCloseClient(runtime);
	return(SPARK_STATUS_OK);
}

static uint32_t SparkModelResidentdTransportCompletionMatches(
	const SparkHiddenTransportCompletion *completion,
	const SparkHiddenTransportPacket *packet)
{
	uint64_t transfer_bytes;
	if ( completion == 0 || packet == 0 )
		return(0u);
	transfer_bytes = (uint64_t)packet->active_sequence_count * ((uint64_t)packet->bytes_per_sequence + packet->sideband_bytes_per_sequence);
	return(completion->sequence_id == packet->sequence_id && completion->token_index == packet->token_index && completion->active_sequence_count == packet->active_sequence_count && completion->transfer_bytes == transfer_bytes ? 1u : 0u);
}

static SparkStatus SparkModelResidentdFinishRoute(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	SparkStatus status;
	uint32_t wake = 0u;
	pthread_mutex_lock(&runtime->mutex);
	if ( route->active == 0u || route->state != SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION )
		status = SPARK_STATUS_OK;
	else if ( route->prepared_cache != 0u || route->committed_fifo_queued != 0u )
	{
		(void)SparkModelResidentdFailRouteLocked(route,
			route->completion.status != (uint32_t)SPARK_STATUS_OK ? (SparkStatus)route->completion.status : SPARK_STATUS_IO_ERROR,
			route->deadline_completion_queued);
		wake = 1u;
		status = SPARK_STATUS_OK;
	}
	else if ( route->deadline_expired != 0u )
	{
		status = SparkModelResidentdQueueDeadlineCompletionLocked(runtime,route);
		if ( status == SPARK_STATUS_CAPACITY_EXCEEDED )
			status = SPARK_STATUS_OK;
		else if ( status == SPARK_STATUS_OK && route->deadline_wait_state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT )
			status = SparkModelResidentdCompleteResidentSlotsLocked(runtime,route);
		else if ( status == SPARK_STATUS_OK )
			status = SparkModelResidentdReleaseResidentSlotsLocked(runtime,route);
		if ( status == SPARK_STATUS_OK && (route->deadline_completion_queued != 0u || route->abandoned != 0u || runtime->client.fd < 0 || route->client_generation != runtime->client.generation) )
			status = SparkModelResidentdDeactivateRouteLocked(runtime,route);
	}
	else if ( route->abandoned != 0u || runtime->client.fd < 0 || route->client_generation != runtime->client.generation )
	{
		status = SparkModelResidentdCompleteResidentSlotsLocked(runtime,route);
		if ( status == SPARK_STATUS_OK )
			status = SparkModelResidentdDeactivateRouteLocked(runtime,route);
	}
	else if ( route->result_queued == 0u )
		status = SPARK_STATUS_INTERNAL_ERROR;
	else
	{
		status = SparkModelResidentdQueueCompletionLocked(runtime,route);
		if ( status == SPARK_STATUS_CAPACITY_EXCEEDED )
			status = SPARK_STATUS_OK;
	}
	pthread_mutex_unlock(&runtime->mutex);
	if ( wake != 0u )
		SparkModelResidentdWake(runtime);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdApplyTransportCompletionLocked(
	SparkModelResidentdRuntime *runtime,
	const SparkHiddenTransportCompletion *completion,
	uint32_t input)
{
	SparkModelResidentdRoute *route,*matched;
	const SparkHiddenTransportPacket *packet;
	uint32_t index,state;
	matched = 0;
	state = input != 0u ? SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT : SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT;
	for (index=0u; index<runtime->route_capacity; index++)
	{
		route = &runtime->routes[index];
		packet = input != 0u ? &route->input_packet : &route->output_packet;
		if ( route->active != 0u && route->state == state && SparkModelResidentdTransportCompletionMatches(completion,packet) != 0u )
		{
			if ( matched != 0 )
				SPARK_FAIL(SPARK_STATUS_DUPLICATE);
			matched = route;
		}
	}
	if ( matched == 0 )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( matched->transport_cancelled == 0u && matched->deadline_expired == 0u )
	{
		SparkStatus deadline_status = SparkModelResidentdExpireTransportRouteLocked(runtime,matched,state);
		if ( deadline_status != SPARK_STATUS_OK && deadline_status != SPARK_STATUS_CAPACITY_EXCEEDED )
			SPARK_RETURN(deadline_status);
	}
	if ( matched->transport_cancelled != 0u || matched->deadline_expired != 0u )
	{
		if ( state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT )
			(void)SparkModelResidentdFailRouteLocked(matched,SPARK_STATUS_IO_ERROR,matched->deadline_completion_queued);
		else
			matched->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
		return(SPARK_STATUS_OK);
	}
	if ( completion->status != SPARK_STATUS_OK )
		return(completion->status);
	matched->state = input != 0u ? SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER : SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdProgressTransport(
	SparkModelResidentdRuntime *runtime,
	SparkHiddenTransportSession *session,
	uint32_t input)
{
	SparkHiddenTransportCompletion completion;
	SparkStatus status;
	uint32_t step;
	if ( session == 0 )
		return(SPARK_STATUS_OK);
	for (step=0u; step<runtime->route_capacity; step++)
	{
		memset(&completion,0,sizeof(completion));
		status = SparkHiddenTransportPoll(session,&completion);
		if ( status != SPARK_STATUS_OK || completion.status == SPARK_STATUS_BUSY )
			SPARK_RETURN(status);
		pthread_mutex_lock(&runtime->mutex);
		status = SparkModelResidentdApplyTransportCompletionLocked(runtime,&completion,input);
		pthread_mutex_unlock(&runtime->mutex);
		if ( status != SPARK_STATUS_OK )
			SPARK_RETURN(status);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdSubmitAdapter(SparkModelResidentdRuntime *runtime,SparkModelResidentdRoute *route,uint32_t *submitted)
{
	SparkStatus status,result;
	uint32_t state;
	*submitted = 0u;
	pthread_mutex_lock(&runtime->mutex);
	if ( route->active == 0u || route->state != SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER )
	{
		pthread_mutex_unlock(&runtime->mutex);
		return(SPARK_STATUS_OK);
	}
	if ( (runtime->committed_fifo_head != 0u &&
		runtime->committed_fifo_head != route->slot_index + 1u) ||
		SparkModelResidentdEarlierRouteUncommittedLocked(runtime,route) != 0u )
	{
		pthread_mutex_unlock(&runtime->mutex);
		return(SPARK_STATUS_OK);
	}
	if ( runtime->committed_fifo_head == 0u &&
		route->committed_fifo_queued != 0u )
	{
		pthread_mutex_unlock(&runtime->mutex);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	route->state = SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER;
	route->adapter_submit_time_ns = SparkMonotonicNs();
	runtime->frame_ns[1] += route->adapter_submit_time_ns - route->active_since_ns;
	pthread_mutex_unlock(&runtime->mutex);
	*submitted = 1u;
	status = runtime->adapter_library.adapter_interface.submit(runtime->adapter_state,&route->submission);
	if ( status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY )
		fprintf(stderr,"model_residentd adapter_submit status=%s rank=%u stage=%u submission=%llu kind=%u rows=%u lanes=%u\n",SparkStatusToString(status),runtime->rank_plan.rank_index,runtime->rank_plan.stage_index,(unsigned long long)route->submission.submission_id,route->submission.work_kind,route->submission.row_count,route->submission.active_sequence_count);
	pthread_mutex_lock(&runtime->mutex);
	state = route->state;
	result = SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_BUSY && state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER )
	{
		route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER;
		route->adapter_submit_time_ns = 0u;
		result = SPARK_STATUS_BUSY;
	}
	else if ( status == SPARK_STATUS_BUSY )
		result = SPARK_STATUS_SCHEMA_ERROR;
	else if ( status != SPARK_STATUS_OK )
		result = status;
	else
	{
		result = SparkModelResidentdRemoveCommittedLocked(runtime,route);
		if ( result == SPARK_STATUS_OK && state != SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER && state != SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT && state != SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION && state != SPARK_MODEL_RESIDENTD_ROUTE_FAILED )
			result = SPARK_STATUS_SCHEMA_ERROR;
	}
	pthread_mutex_unlock(&runtime->mutex);
	return(result);
}

static SparkStatus SparkModelResidentdCommitContinuation(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	SparkStatus status;
	status = SparkModelServingAdapterResolvePrefetch(
		&runtime->adapter_library.adapter_interface,runtime->adapter_state,
		&route->submission,SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT);
	pthread_mutex_lock(&runtime->mutex);
	if ( route->active == 0u || route->state !=
		SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING ||
		route->client_generation != runtime->client.generation )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
	{
		route->prepared_cache = 0u;
		status = SparkModelResidentdEnqueueCommittedLocked(runtime,route);
	}
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdQueueSubmitResult(runtime,route->message_id,
			route->submission_id,SPARK_STATUS_OK,route);
	if ( status == SPARK_STATUS_OK )
		route->state = route->ready_state;
	else
		status = SparkModelResidentdFailRouteLocked(route,status,0u);
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdPrepareContinuation(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route)
{
	SparkStatus status;
	pthread_mutex_lock(&runtime->mutex);
	if ( route->active == 0u || route->state !=
		SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING ||
		route->client_generation != runtime->client.generation )
	{
		pthread_mutex_unlock(&runtime->mutex);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	pthread_mutex_unlock(&runtime->mutex);
	status = SparkModelServingAdapterPrepareSubmission(
		&runtime->adapter_library.adapter_interface,runtime->adapter_state,
		&route->submission);
	if ( status == SPARK_STATUS_BUSY )
		SPARK_RETURN(status);
	if ( status != SPARK_STATUS_OK )
	{
		SparkModelResidentdLogSubmission("CONTINUATION-REJECTED",&route->submission,status);
		pthread_mutex_lock(&runtime->mutex);
		status = SparkModelResidentdFailRouteLocked(route,status,0u);
		pthread_mutex_unlock(&runtime->mutex);
		SPARK_RETURN(status);
	}
	route->prepared_cache = 1u;
	return(SparkModelResidentdCommitContinuation(runtime,route));
}

static SparkStatus SparkModelResidentdPostTransport(
	SparkModelResidentdRuntime *runtime,
	SparkModelResidentdRoute *route,
	uint32_t input)
{
	SparkHiddenTransportSession *session;
	SparkHiddenTransportPacket *packet;
	SparkStatus status;
	uint32_t ready_state,wait_state;
	ready_state = input != 0u ? SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT : SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT;
	wait_state = input != 0u ? SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT : SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT;
	session = input != 0u ? runtime->input_transport : runtime->output_transport;
	packet = input != 0u ? &route->input_packet : &route->output_packet;
	pthread_mutex_lock(&runtime->mutex);
	if ( route->active == 0u || route->state != ready_state )
	{
		pthread_mutex_unlock(&runtime->mutex);
		return(SPARK_STATUS_OK);
	}
	route->state = wait_state;
	pthread_mutex_unlock(&runtime->mutex);
	status = input != 0u ? SparkHiddenTransportPostReceive(session,packet) : SparkHiddenTransportSend(session,packet);
	if ( status == SPARK_STATUS_BUSY )
	{
		pthread_mutex_lock(&runtime->mutex);
		if ( route->active != 0u && route->state == wait_state )
			route->state = ready_state;
		pthread_mutex_unlock(&runtime->mutex);
	}
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdQueueFailureLocked(SparkModelResidentdRuntime *runtime,SparkModelResidentdRoute *route)
{
	SparkStatus status;
	if ( route->failure_delivered != 0u || route->deadline_completion_queued != 0u || route->abandoned != 0u || runtime->client.fd < 0 || route->client_generation != runtime->client.generation )
		return(SPARK_STATUS_OK);
	status = route->result_queued == 0u ? SparkModelResidentdQueueSubmitResult(runtime,route->message_id,route->submission_id,(SparkStatus)route->failure_status,0) : SparkModelResidentdQueueStatusCompletionLocked(runtime,route,(SparkStatus)route->failure_status);
	if ( status == SPARK_STATUS_OK )
		route->failure_delivered = 1u;
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdCloseFailedRouteLocked(SparkModelResidentdRuntime *runtime,SparkModelResidentdRoute *route,SparkStatus abort_status)
{
	SparkStatus status;
	route->state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
	if ( abort_status != SPARK_STATUS_OK )
		SparkModelResidentdRequestSessionResetLocked(runtime,route->submission_id,abort_status);
	route->prepared_cache = 0u;
	status = SparkModelResidentdRemoveCommittedLocked(runtime,route);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdQueueFailureLocked(runtime,route);
	if ( status == SPARK_STATUS_CAPACITY_EXCEEDED )
		return(SPARK_STATUS_OK);
	if ( status != SPARK_STATUS_OK )
		atomic_store(&runtime->failed_status,status);
	if ( route->driver_completed != 0u )
		SparkModelResidentdSettleRanSlotsLocked(runtime,route);
	SparkModelResidentdDropClaimsLocked(runtime,route);
	fprintf(stderr,"ROUTE-FAILED id=%llu kind=%u status=%s abort=%s delivered=%u abandoned=%u — route released\n",(unsigned long long)route->submission_id,route->submission.work_kind,SparkStatusToString((SparkStatus)route->failure_status),SparkStatusToString(abort_status),route->failure_delivered,route->abandoned);
	route->active = 0u;
	route->state = SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdCheckLaneFatal(SparkModelResidentdRuntime *runtime)
{
	SparkModelServingAdapterSnapshot snapshot;
	memset(&snapshot,0,sizeof(snapshot));
	if ( runtime->adapter_state == 0 || runtime->adapter_library.adapter_interface.snapshot == 0 ||
		runtime->adapter_library.adapter_interface.snapshot(runtime->adapter_state,&snapshot) != SPARK_STATUS_OK ||
		(snapshot.degraded_flags & SPARK_MODEL_DRIVER_DEGRADED_LANE_FATAL) == 0u )
		return(SPARK_STATUS_OK);
	fprintf(stderr,"model_residentd lane_fatal rank=%u stage=%u: the adapter reports that this lane cannot serve again, so the rank exits for a restart instead of refusing every request\n",
		runtime->rank_plan.rank_index,runtime->rank_plan.stage_index);
	atomic_store(&runtime->failed_status,SPARK_STATUS_INTERNAL_ERROR);
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus SparkModelResidentdFinalizeFailedRoute(SparkModelResidentdRuntime *runtime,SparkModelResidentdRoute *route)
{
	SparkStatus status;
	uint32_t abort_cache;
	pthread_mutex_lock(&runtime->mutex);
	if ( route->active == 0u || route->state != SPARK_MODEL_RESIDENTD_ROUTE_FAILED )
	{
		pthread_mutex_unlock(&runtime->mutex);
		return(SPARK_STATUS_OK);
	}
	abort_cache = route->prepared_cache != 0u || route->committed_fifo_queued != 0u ? 1u : 0u;
	route->state = SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING;
	pthread_mutex_unlock(&runtime->mutex);
	status = abort_cache != 0u ? SparkModelServingAdapterResolvePrefetch(&runtime->adapter_library.adapter_interface,runtime->adapter_state,&route->submission,SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT) : SPARK_STATUS_OK;
	pthread_mutex_lock(&runtime->mutex);
	if ( status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING )
	{
		uint64_t now_ns = SparkMonotonicNs();
		if ( route->abort_retry_since_ns == 0u )
			route->abort_retry_since_ns = now_ns;
		if ( now_ns - route->abort_retry_since_ns < SPARK_MODEL_RESIDENTD_ABORT_RETRY_NS )
		{
			route->state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
			pthread_mutex_unlock(&runtime->mutex);
			return(SPARK_STATUS_OK);
		}
	}
	status = SparkModelResidentdCloseFailedRouteLocked(runtime,route,status);
	pthread_mutex_unlock(&runtime->mutex);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdCheckLaneFatal(runtime);
	SPARK_RETURN(status);
}

typedef struct SparkModelResidentdAdapterBudget
{
	uint32_t allowed;
	uint32_t serial;
	uint32_t refused;
	uint32_t ops;
} SparkModelResidentdAdapterBudget;

static SparkStatus SparkModelResidentdCancelReadyRoute(SparkModelResidentdRuntime *runtime,SparkModelResidentdRoute *route,uint32_t expected_state,uint32_t *cancelled)
{
	SparkStatus status = SPARK_STATUS_OK;
	*cancelled = 0u;
	pthread_mutex_lock(&runtime->mutex);
	if ( route->active != 0u && route->state == expected_state )
	{
		status = SparkModelResidentdExpireTransportRouteLocked(runtime,route,SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT);
		if ( route->deadline_expired != 0u || route->abandoned != 0u || runtime->client.fd < 0 || route->client_generation != runtime->client.generation )
		{
			(void)SparkModelResidentdFailRouteLocked(route,SPARK_STATUS_IO_ERROR,route->deadline_completion_queued);
			*cancelled = 1u;
		}
	}
	pthread_mutex_unlock(&runtime->mutex);
	return(status == SPARK_STATUS_CAPACITY_EXCEEDED ? SPARK_STATUS_OK : status);
}

static SparkStatus SparkModelResidentdProgressRoute(SparkModelResidentdRuntime *runtime,SparkModelResidentdRoute *route,SparkModelResidentdAdapterBudget *budget)
{
	SparkStatus status;
	uint32_t state,step,submitted,failed;
	for (step=0u; step<4u; step++)
	{
		pthread_mutex_lock(&runtime->mutex);
		state = route->active != 0u ? route->state : SPARK_MODEL_RESIDENTD_ROUTE_IDLE;
		pthread_mutex_unlock(&runtime->mutex);
		if ( state == SPARK_MODEL_RESIDENTD_ROUTE_IDLE || state == SPARK_MODEL_RESIDENTD_ROUTE_RESERVED || state == SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING || state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER )
			return(SPARK_STATUS_OK);
		if ( state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED )
			return(SparkModelResidentdFinalizeFailedRoute(runtime,route));
		if ( state == SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING )
		{
			if ( budget == 0 || budget->allowed == 0u || budget->refused != 0u || (budget->serial != 0u && budget->ops != 0u) )
				return(SPARK_STATUS_OK);
			status = SparkModelResidentdPrepareContinuation(runtime,route);
			if ( status == SPARK_STATUS_BUSY )
			{
				budget->refused = 1u;
				return(SPARK_STATUS_OK);
			}
			if ( status != SPARK_STATUS_OK )
				SPARK_RETURN(status);
			budget->ops++;
			runtime->adapter_op_count++;
			SparkModelResidentdWake(runtime);
			continue;
		}
		if ( state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT || state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT )
		{
			uint32_t cancel = 0u;
			pthread_mutex_lock(&runtime->mutex);
			if ( route->active != 0u && route->state == state )
			{
				status = SparkModelResidentdExpireTransportRouteLocked(runtime,
					route,state);
				if ( route->transport_cancelled == 0u && (route->deadline_expired != 0u || route->abandoned != 0u ||
					runtime->client.fd < 0 || route->client_generation != runtime->client.generation) )
				{
					route->transport_cancelled = 1u;
					route->deadline_wait_state = state;
					cancel = 1u;
				}
			}
			else
				status = SPARK_STATUS_OK;
			pthread_mutex_unlock(&runtime->mutex);
			if ( cancel != 0u )
			{
				SparkStatus cancel_status = SparkHiddenTransportCancel(
					state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT ? runtime->input_transport : runtime->output_transport,
					state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT ? &route->input_packet : &route->output_packet);
				fprintf(stderr,"ROUTE-TRANSPORT-CANCEL id=%llu wait=%s abandoned=%u deadline=%u status=%s\n",(unsigned long long)route->submission_id,
					state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT ? "input" : "output",route->abandoned,route->deadline_expired,SparkStatusToString(cancel_status));
				if ( cancel_status == SPARK_STATUS_BUSY )
				{
					pthread_mutex_lock(&runtime->mutex);
					route->transport_cancelled = 0u;
					pthread_mutex_unlock(&runtime->mutex);
					return(SPARK_STATUS_OK);
				}
				if ( cancel_status != SPARK_STATUS_OK )
					SPARK_RETURN(cancel_status);
			}
			if ( status != SPARK_STATUS_CAPACITY_EXCEEDED )
				SPARK_RETURN(status);
			return(SPARK_STATUS_OK);
		}
		if ( state == SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT )
		{
			uint32_t cancelled = 0u;
			status = SparkModelResidentdCancelReadyRoute(runtime,route,state,&cancelled);
			if ( cancelled != 0u )
				continue;
			if ( status != SPARK_STATUS_OK )
				SPARK_RETURN(status);
			status = SparkModelResidentdPostTransport(runtime,route,1u);
			if ( status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY )
				SPARK_RETURN(status);
			return(SPARK_STATUS_OK);
		}
		if ( state == SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER )
		{
			uint32_t cancelled = 0u;
			status = SparkModelResidentdCancelReadyRoute(runtime,route,state,&cancelled);
			if ( cancelled != 0u )
				continue;
			if ( status != SPARK_STATUS_OK )
				SPARK_RETURN(status);
			if ( budget == 0 || budget->allowed == 0u || budget->refused != 0u || (budget->serial != 0u && budget->ops != 0u) )
				return(SPARK_STATUS_OK);
			status = SparkModelResidentdSubmitAdapter(runtime,route,&submitted);
			if ( status == SPARK_STATUS_OK && submitted == 0u )
				return(SPARK_STATUS_OK);
			if ( status == SPARK_STATUS_BUSY )
			{
				budget->refused = 1u;
				return(SPARK_STATUS_OK);
			}
			if ( status != SPARK_STATUS_OK )
			{
				pthread_mutex_lock(&runtime->mutex);
				if ( route->active != 0u && route->state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER )
				{
					(void)SparkModelResidentdRemoveCommittedLocked(runtime,route);
					memset(&route->completion,0,sizeof(route->completion));
					route->completion.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
					route->completion.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
					route->completion.status = (uint32_t)status;
					route->completion.submission_id = route->submission.submission_id;
					route->completion.request_id = route->submission.request_id;
					route->completion.sequence_id = route->submission.sequence_id;
					route->completion.sequence_position = route->submission.sequence_position;
					route->completion.control_generation = route->submission.control_generation;
					route->completion.transaction_id = route->submission.transaction_id;
					route->completion.dispatch_generation = route->submission.dispatch_generation;
					route->completion.request_generation = route->submission.request_generation;
					route->completion.step_generation = route->submission.step_generation;
					route->completion.residency = route->submission.residency;
					route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
				}
				pthread_mutex_unlock(&runtime->mutex);
				return(SPARK_STATUS_OK);
			}
			budget->ops++;
			runtime->adapter_op_count++;
			SparkModelResidentdWake(runtime);
			continue;
		}
		if ( state == SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT )
		{
			status = SparkModelResidentdPostTransport(runtime,route,0u);
			if ( status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY )
				SPARK_RETURN(status);
			return(SPARK_STATUS_OK);
		}
		if ( state == SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION )
		{
			pthread_mutex_lock(&runtime->mutex);
			failed = route->active != 0u && route->completion.status != (uint32_t)SPARK_STATUS_OK ? 1u : 0u;
			pthread_mutex_unlock(&runtime->mutex);
			status = SparkModelResidentdFinishRoute(runtime,route);
			if ( status == SPARK_STATUS_OK && failed != 0u )
				status = SparkModelResidentdCheckLaneFatal(runtime);
			SPARK_RETURN(status);
		}
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelResidentdProgressRoutes(
	SparkModelResidentdRuntime *runtime,
	uint32_t allow_adapter)
{
	SparkModelResidentdAdapterBudget budget;
	SparkStatus status;
	uint32_t index,offset,start;
	status = SPARK_STATUS_OK;
	memset(&budget,0,sizeof(budget));
	budget.allowed = allow_adapter;
	budget.serial = (runtime->adapter_library.adapter_interface.descriptor->
		capability_flags &
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_ASYNC_COMPLETION) != 0u ?
		0u : 1u;
	start = allow_adapter != 0u ? runtime->next_adapter_route : 0u;
	for (offset=0u; status == SPARK_STATUS_OK && offset<runtime->route_capacity &&
		budget.refused == 0u; offset++)
	{
		index = (start + offset) % runtime->route_capacity;
		status = SparkModelResidentdProgressRoute(runtime,&runtime->routes[index],
			allow_adapter != 0u ? &budget : 0);
		if ( status != SPARK_STATUS_OK )
		{
			fprintf(stderr,
			    "ROUTE-ERROR-CONTAINED index=%u status=%s — fencing route, engine stays up\n",
			    (unsigned)index,SparkStatusToString(status));
			pthread_mutex_lock(&runtime->mutex);
			if ( runtime->routes[index].active != 0u )
				(void)SparkModelResidentdFailRouteLocked(
					&runtime->routes[index],status,0u);
			pthread_mutex_unlock(&runtime->mutex);
			status = SPARK_STATUS_OK;
		}

		runtime->next_adapter_route = (index + 1u) % runtime->route_capacity;
		if ( budget.refused != 0u && budget.ops == 0u )
		{
			uint64_t now_ns = SparkMonotonicNs();
			if ( runtime->fairness_log_ns == 0u ||
			     now_ns - runtime->fairness_log_ns >= UINT64_C(1000000000) )
			{
				runtime->fairness_log_ns = now_ns;
				fprintf(stderr,
					"ROUTE-FAIRNESS adapter busy; routes queue fairly behind the active chain\n");
			}
		}
	}
	SPARK_RETURN(status);
}

static uint32_t SparkModelResidentdStuckRouteDue(SparkModelResidentdRoute *route, uint64_t now_ns)
{
	if ( route->active == 0u || route->active_since_ns == 0u || now_ns - route->active_since_ns < UINT64_C(30000000000) )
		return(0u);
	if ( route->state == route->last_reported_state && route->last_reported_ns != 0u && now_ns - route->last_reported_ns < UINT64_C(60000000000) )
		return(0u);
	route->last_reported_state = route->state;
	route->last_reported_ns = now_ns;
	return(1u);
}

static void SparkModelResidentdPrintStuckRoute(const SparkModelResidentdRoute *route, uint64_t now_ns, uint32_t fifo_position)
{
	int32_t first_slot = route->submission.active_sequence_count != 0u ? (int32_t)route->submission.lanes[0].resident_sequence_slot : -1;
	fprintf(stderr,"ROUTE-STUCK id=%llu state=%u age_ms=%llu claimed=%u abandoned=%u gen=%llu fifo=%d lanes=%u first_slot=%d\n",(unsigned long long)route->submission_id,(unsigned)route->state,(unsigned long long)((now_ns - route->active_since_ns) / 1000000ull),(unsigned)route->resident_slots_claimed,(unsigned)route->abandoned,(unsigned long long)route->client_generation,fifo_position == UINT32_MAX ? -1 : (int)fifo_position,(unsigned)route->submission.active_sequence_count,(int)first_slot);
}

static uint32_t SparkModelResidentdReportStuckRoutesAt(SparkModelResidentdRuntime *runtime, uint64_t now_ns)
{
	SparkModelResidentdRoute *route;
	uint32_t index,position = 0u,reported = 0u;
	pthread_mutex_lock(&runtime->mutex);
	index = runtime->committed_fifo_head;
	while ( index != 0u && position < runtime->route_capacity )
	{
		route = &runtime->routes[index - 1u];
		if ( SparkModelResidentdStuckRouteDue(route,now_ns) != 0u )
		{
			SparkModelResidentdPrintStuckRoute(route,now_ns,position);
			reported++;
		}
		index = route->committed_fifo_next;
		position++;
	}
	for (index = 0u; index < runtime->route_capacity; index++)
	{
		route = &runtime->routes[index];
		if ( route->committed_fifo_queued == 0u && SparkModelResidentdStuckRouteDue(route,now_ns) != 0u )
		{
			SparkModelResidentdPrintStuckRoute(route,now_ns,UINT32_MAX);
			reported++;
		}
	}
	pthread_mutex_unlock(&runtime->mutex);
	return(reported);
}

static void SparkModelResidentdReportStuckRoutes(SparkModelResidentdRuntime *runtime)
{
	uint64_t now_ns = SparkMonotonicNs();
	if ( runtime->routes == 0 || (runtime->last_stuck_scan_ns != 0u && now_ns - runtime->last_stuck_scan_ns < UINT64_C(10000000000)) )
		return;
	runtime->last_stuck_scan_ns = now_ns;
	(void)SparkModelResidentdReportStuckRoutesAt(runtime,now_ns);
}

static SparkStatus SparkModelResidentdProgressReset(SparkModelResidentdRuntime *runtime)
{
	SparkStatus status;
	uint32_t index;
	if ( runtime->client.pending_client_reset == 0u )
		return(SparkModelResidentdFinishHello(runtime));
	pthread_mutex_lock(&runtime->mutex);
	for (index=0u; index<runtime->route_capacity; index++)
		if ( runtime->routes[index].active != 0u )
		{
			pthread_mutex_unlock(&runtime->mutex);
			return(SPARK_STATUS_OK);
		}
	pthread_mutex_unlock(&runtime->mutex);
	if ( runtime->adapter_library.adapter_interface.reset == 0 )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	status = runtime->adapter_library.adapter_interface.reset(
		runtime->adapter_state,runtime->client.pending_client_reset);
	if ( status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING )
		return(SPARK_STATUS_OK);
	if ( status != SPARK_STATUS_OK )
	{
		atomic_store(&runtime->failed_status,status);
		SPARK_RETURN(status);
	}
	pthread_mutex_lock(&runtime->mutex);
	for (index=0u; index<runtime->runtime_limits.resident_sequence_capacity; index++)
		memset(&runtime->sequence_slots[index],0,sizeof(runtime->sequence_slots[index]));
	runtime->client.pending_client_reset = 0u;
	runtime->client.reset_done = 1u;
	pthread_mutex_unlock(&runtime->mutex);
	return(SparkModelResidentdFinishHello(runtime));
}

static SparkStatus SparkModelResidentdProgress(SparkModelResidentdRuntime *runtime)
{
	SparkStatus status;
	SparkModelResidentdReportStuckRoutes(runtime);
	status = SparkModelResidentdAbortPreparedRoutes(runtime);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkModelResidentdProgressReset(runtime);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkModelResidentdProgressRoutes(runtime,0u);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"model_residentd progress stage=routes-pre status=%s rank=%u\n",SparkStatusToString(status),runtime->rank_plan.rank_index);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdProgressTransport(runtime,runtime->input_transport,1u);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"model_residentd progress stage=input-transport-pre status=%s rank=%u\n",SparkStatusToString(status),runtime->rank_plan.rank_index);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdProgressTransport(runtime,runtime->output_transport,0u);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"model_residentd progress stage=output-transport-pre status=%s rank=%u\n",SparkStatusToString(status),runtime->rank_plan.rank_index);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdProgressRoutes(runtime,0u);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"model_residentd progress stage=routes-mid status=%s rank=%u\n",SparkStatusToString(status),runtime->rank_plan.rank_index);
	if ( status == SPARK_STATUS_OK )
	{
		uint64_t ops_before;
		ops_before = runtime->adapter_op_count;
		status = SparkModelResidentdProgressRoutes(runtime,1u);
		if ( runtime->adapter_op_count > ops_before )
		{
			uint64_t ops;
			ops = runtime->adapter_op_count - ops_before;
			if ( ops > (uint64_t)runtime->adapter_op_max_per_pass )
				runtime->adapter_op_max_per_pass = (uint32_t)ops;
		}
		runtime->progress_pass_count++;
	}
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"model_residentd progress stage=routes-adapter status=%s rank=%u\n",SparkStatusToString(status),runtime->rank_plan.rank_index);
	if ( status == SPARK_STATUS_OK )
	{
		status = runtime->adapter_library.adapter_interface.progress(runtime->adapter_state,SPARK_MODEL_RESIDENTD_PROGRESS_STEPS);
		if ( status == SPARK_STATUS_BUSY )
			status = SPARK_STATUS_OK;
	}
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdProgressTransport(runtime,runtime->input_transport,1u);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"model_residentd progress stage=input-transport-post status=%s rank=%u\n",SparkStatusToString(status),runtime->rank_plan.rank_index);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdProgressTransport(runtime,runtime->output_transport,0u);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"model_residentd progress stage=output-transport-post status=%s rank=%u\n",SparkStatusToString(status),runtime->rank_plan.rank_index);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdProgressRoutes(runtime,0u);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"model_residentd progress stage=routes-final status=%s rank=%u\n",SparkStatusToString(status),runtime->rank_plan.rank_index);
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdAppendTransportFds(
	SparkHiddenTransportSession *session,
	struct pollfd *fds,
	uint32_t capacity,
	uint32_t *count)
{
	SparkHiddenTransportPollDescriptor descriptors[SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY];
	SparkStatus status;
	uint32_t descriptor_count,index;
	if ( session == 0 )
		return(SPARK_STATUS_OK);
	descriptor_count = 0u;
	status = SparkHiddenTransportGetPollDescriptors(session,descriptors,SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY,&descriptor_count);
	for (index=0u; status == SPARK_STATUS_OK && index<descriptor_count; index++)
	{
		if ( *count >= capacity )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		fds[*count].fd = descriptors[index].fd;
		fds[*count].events = 0;
		if ( (descriptors[index].events & SPARK_HIDDEN_TRANSPORT_POLL_READ) != 0u )
			fds[*count].events |= POLLIN;
		if ( (descriptors[index].events & SPARK_HIDDEN_TRANSPORT_POLL_WRITE) != 0u )
			fds[*count].events |= POLLOUT;
		(*count)++;
	}
	SPARK_RETURN(status);
}

static SparkStatus SparkModelResidentdBuildPollFds(
	SparkModelResidentdRuntime *runtime,
	struct pollfd *fds,
	uint32_t capacity,
	uint32_t *count_out)
{
	SparkStatus status;
	uint32_t count;
	if ( capacity < 4u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(fds,0,capacity * sizeof(fds[0]));
	fds[0].fd = runtime->listen_fd;
	pthread_mutex_lock(&runtime->mutex);
	fds[0].events = POLLIN;
	fds[1].fd = runtime->client.fd;
	fds[1].events = runtime->client.fd >= 0 && runtime->client.close_after_output == 0u ? POLLIN : 0;
	if ( runtime->client.fd >= 0 && runtime->client.output_count != 0u )
		fds[1].events |= POLLOUT;
	pthread_mutex_unlock(&runtime->mutex);
	fds[2].fd = runtime->wake_read_fd;
	fds[2].events = POLLIN;
	fds[3].fd = runtime->candidate_fd;
	fds[3].events = runtime->candidate_fd >= 0 ? POLLIN : 0;
	count = 4u;
	status = SparkModelResidentdAppendTransportFds(runtime->input_transport,fds,capacity,&count);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdAppendTransportFds(runtime->output_transport,fds,capacity,&count);
	*count_out = count;
	SPARK_RETURN(status);
}

static void SparkModelResidentdDrainWake(SparkModelResidentdRuntime *runtime)
{
	uint8_t values[64];
	while ( read(runtime->wake_read_fd,values,sizeof(values)) > 0 )
		;
}

static int32_t SparkModelResidentdPollTimeoutMs(
	SparkModelResidentdRuntime *runtime)
{
	uint32_t active,index;
	active = 0u;
	pthread_mutex_lock(&runtime->mutex);
	for (index=0u; active == 0u && index<runtime->route_capacity; index++)
		active = runtime->routes[index].active;
	pthread_mutex_unlock(&runtime->mutex);
	return(active != 0u || runtime->client.pending_client_reset != 0u ? 1 : 1000);
}

static void SparkModelResidentdFlushClient(SparkModelResidentdRuntime *runtime)
{
	uint32_t has_output;
	pthread_mutex_lock(&runtime->mutex);
	has_output = runtime->client.fd >= 0 && runtime->client.output_count != 0u ? 1u : 0u;
	pthread_mutex_unlock(&runtime->mutex);
	if ( has_output != 0u && SparkModelResidentdWriteClient(runtime) != SPARK_STATUS_OK )
		SparkModelResidentdDetachClient(runtime);
}

static SparkStatus SparkModelResidentdRun(SparkModelResidentdRuntime *runtime)
{
	struct pollfd fds[4u + (2u * SPARK_MODEL_RESIDENTD_TRANSPORT_POLL_CAPACITY)];
	uint32_t count;
	SparkStatus status;
	SparkStatus client_status;
	uint32_t failed_status,submission_processed;
	int32_t poll_status;
	status = SPARK_STATUS_OK;
	while ( SparkModelResidentdStop == 0 && atomic_load(&runtime->failed_status) == SPARK_STATUS_OK && status == SPARK_STATUS_OK )
	{
		status = SparkModelResidentdProgress(runtime);
		if ( status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING )
			status = SPARK_STATUS_OK;
		if ( status != SPARK_STATUS_OK )
			break;
		SparkModelResidentdFlushClient(runtime);
		status = SparkModelResidentdBuildPollFds(runtime,fds,sizeof(fds) / sizeof(fds[0]),&count);
		if ( status != SPARK_STATUS_OK )
			break;
		poll_status = poll(fds,count,SparkModelResidentdPollTimeoutMs(runtime));
		if ( poll_status < 0 && errno != EINTR )
			status = SPARK_STATUS_IO_ERROR;
		if ( poll_status > 0 && (fds[0].revents & POLLIN) != 0 )
			SparkModelResidentdAcceptClient(runtime);
		if ( poll_status > 0 && fds[3].fd >= 0 && (fds[3].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) != 0 )
		{
			SparkModelResidentdReadCandidate(runtime);
			SparkModelResidentdFlushClient(runtime);
		}
		if ( poll_status > 0 && fds[1].fd >= 0 && fds[1].fd == runtime->client.fd && (fds[1].revents & POLLIN) != 0 )
		{
			client_status = SparkModelResidentdReadClient(runtime,
				&submission_processed);
			if ( client_status != SPARK_STATUS_OK )
				SparkModelResidentdDetachClient(runtime);
			else
				SparkModelResidentdFlushClient(runtime);
		}
		if ( status == SPARK_STATUS_OK && poll_status > 0 && fds[1].fd >= 0 && fds[1].fd == runtime->client.fd && (fds[1].revents & POLLOUT) != 0 )
		{
			client_status = SparkModelResidentdWriteClient(runtime);
			if ( client_status != SPARK_STATUS_OK )
				SparkModelResidentdDetachClient(runtime);
		}
		if ( poll_status > 0 && fds[1].fd >= 0 && fds[1].fd == runtime->client.fd && (fds[1].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 )
			SparkModelResidentdDetachClient(runtime);
		if ( poll_status > 0 && (fds[2].revents & POLLIN) != 0 )
			SparkModelResidentdDrainWake(runtime);
	}
	failed_status = atomic_load(&runtime->failed_status);
	if ( failed_status != SPARK_STATUS_OK || status != SPARK_STATUS_OK )
		(void)SparkModelResidentdWriteClient(runtime);
	SPARK_RETURN(failed_status != SPARK_STATUS_OK && status == SPARK_STATUS_OK ? (SparkStatus)failed_status : status);
}

#if defined(__linux__)
static uint32_t SparkModelResidentdCpuCapacity(uint32_t cpu)
{
	char path[96];
	unsigned int capacity = 0u;
	FILE *file;
	(void)snprintf(path,sizeof(path),"/sys/devices/system/cpu/cpu%u/cpu_capacity",cpu);
	file = fopen(path,"r");
	if ( file == 0 )
		return(0u);
	if ( fscanf(file,"%u",&capacity) != 1 )
		capacity = 0u;
	(void)fclose(file);
	return(capacity);
}

static void SparkModelResidentdPinBigCores(void)
{
	long configured = sysconf(_SC_NPROCESSORS_CONF);
	uint32_t cpu, cpus, highest = 0u, lowest = UINT32_MAX, capacity, count = 0u, exclude_top = 1u;
	cpu_set_t current, set;
	cpus = configured > 0 && configured < CPU_SETSIZE ? (uint32_t)configured : 0u;
	if ( cpus < 2u || sched_getaffinity(0,sizeof(current),&current) != 0 )
		return;
	for ( cpu = 0u; cpu < cpus; cpu++ )
	{
		if ( !CPU_ISSET(cpu,&current) )
			continue;
		capacity = SparkModelResidentdCpuCapacity(cpu);
		if ( capacity == 0u )
			continue;
		highest = capacity > highest ? capacity : highest;
		lowest = capacity < lowest ? capacity : lowest;
	}
	if ( highest == 0u || highest == lowest )
		return;
	CPU_ZERO(&set);
	for ( cpu = 0u; cpu < cpus; cpu++ )
	{
		if ( !CPU_ISSET(cpu,&current) )
			continue;
		capacity = SparkModelResidentdCpuCapacity(cpu);
		if ( capacity * 10u >= highest * 9u && capacity < highest )
		{
			CPU_SET(cpu,&set);
			count++;
		}
	}
	if ( count < 2u )
	{
		exclude_top = 0u;
		count = 0u;
		CPU_ZERO(&set);
		for ( cpu = 0u; cpu < cpus; cpu++ )
		{
			if ( !CPU_ISSET(cpu,&current) )
				continue;
			capacity = SparkModelResidentdCpuCapacity(cpu);
			if ( capacity * 10u >= highest * 9u )
			{
				CPU_SET(cpu,&set);
				count++;
			}
		}
	}
	if ( count != 0u )
		fprintf(stderr,"model_residentd affinity=big_cores cpus=%u highest=%u lowest=%u excluded_top=%u rc=%d\n",count,highest,lowest,exclude_top,sched_setaffinity(0,sizeof(set),&set));
}
#else
static void SparkModelResidentdPinBigCores(void)
{
}
#endif

int main(int argument_count,char **arguments)
{
	SparkModelResidentDeployment deployment;
	SparkModelResidentdConfiguration configuration;
	SparkModelResidentdLaunch launch;
	SparkModelResidentdRuntime runtime;
	SparkStatus status;
	int32_t weightd_status;
	SparkModelResidentDeploymentReset(&deployment);
	status = SparkModelResidentdParseLaunch(argument_count,arguments,&launch);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentDeploymentLoad(launch.deployment_path,&deployment);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdBuildConfiguration(&deployment,launch.rank_index,&configuration);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelResidentdValidateDirectories(&configuration);
	if ( status != SPARK_STATUS_OK )
	{
		SparkModelResidentdUsage(arguments[0]);
		fprintf(stderr,"model_residentd deployment=%s\n",SparkStatusToString(status));
		SparkModelResidentDeploymentDestroy(&deployment);
		return(2);
	}
	signal(SIGINT,SparkModelResidentdSignal);
	signal(SIGTERM,SparkModelResidentdSignal);
	signal(SIGALRM,SparkModelResidentdAlarm);
	SparkModelResidentdPinBigCores();
	if ( deployment.weightd_socket_path != 0 &&
		deployment.weightd_socket_path[0] != '\0' )
	{
		weightd_status = SparkModelResidentdPrepareWeightd(configuration.runtime_root,deployment.weightd_socket_path);
		if ( weightd_status != 0 )
		{
			fprintf(stderr,"model_residentd weightd-required status=%d root=%s socket=%s: require one valid packs/*.sha256 and a supervised daemon; direct loading is disabled\n",weightd_status,configuration.runtime_root,deployment.weightd_socket_path);
			SparkModelResidentDeploymentDestroy(&deployment);
			return(1);
		}
	}
	status = SparkModelResidentdInitialize(&runtime,&configuration);
	if ( status == SPARK_STATUS_OK )
	{
		if ( configuration.socket_path != 0 )
			printf("model_residentd ready rank=%u stage=%u inflight=%u active=%u rows=%u resident=%u adapter=%s model=%s revision=%s unix=%s\n",runtime.rank_plan.rank_index,runtime.rank_plan.stage_index,runtime.runtime_limits.max_inflight_submission_count,runtime.runtime_limits.max_active_sequence_count,runtime.runtime_limits.max_input_row_count,runtime.runtime_limits.resident_sequence_capacity,runtime.adapter_library.adapter_interface.descriptor->adapter_id,runtime.adapter_library.adapter_interface.descriptor->model_id,runtime.adapter_library.adapter_interface.descriptor->model_revision,configuration.socket_path);
		else
			printf("model_residentd ready rank=%u stage=%u inflight=%u active=%u rows=%u resident=%u adapter=%s model=%s revision=%s tcp=%s:%u\n",runtime.rank_plan.rank_index,runtime.rank_plan.stage_index,runtime.runtime_limits.max_inflight_submission_count,runtime.runtime_limits.max_active_sequence_count,runtime.runtime_limits.max_input_row_count,runtime.runtime_limits.resident_sequence_capacity,runtime.adapter_library.adapter_interface.descriptor->adapter_id,runtime.adapter_library.adapter_interface.descriptor->model_id,runtime.adapter_library.adapter_interface.descriptor->model_revision,configuration.listen_address,configuration.listen_port);
		fflush(stdout);
		status = SparkModelResidentdRun(&runtime);
		if ( status != SPARK_STATUS_OK )
			fprintf(stderr,"model_residentd run=%s status=%u rank=%u stage=%u reason=%u submission=%llu kind=%u route_state=%u\n",SparkStatusToString(status),(uint32_t)status,runtime.rank_plan.rank_index,runtime.rank_plan.stage_index,runtime.failed_reason,(unsigned long long)runtime.failed_submission_id,runtime.failed_work_kind,runtime.failed_route_state);
		fprintf(stderr,"model_residentd_exit rank=%u stage=%u passes=%llu adapter_ops=%llu max_ops_per_pass=%u\n",runtime.rank_plan.rank_index,runtime.rank_plan.stage_index,(unsigned long long)runtime.progress_pass_count,(unsigned long long)runtime.adapter_op_count,runtime.adapter_op_max_per_pass);
	}
	else
	{
		alarm(60u);
		fprintf(stderr,"model_residentd initialize=%s status=%u phase=%s rank=%u stage=%u\n",SparkStatusToString(status),(uint32_t)status,runtime.initialize_phase != 0 ? runtime.initialize_phase : "reset",configuration.rank_index,configuration.stage_index);
	}
	SparkModelResidentdDestroy(&runtime,&configuration);
	alarm(0u);
	SparkModelResidentDeploymentDestroy(&deployment);
	return(status == SPARK_STATUS_OK ? 0 : 1);
}
