#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "fixtures/model_resident_deployment_fixture.h"
#include "sparkpipe/spark_model_resident_client.h"
#include "sparkpipe/spark_model_resident_deployment.h"
#include "sparkpipe/spark_model_resident_ipc.h"
#include "fixtures/test_child_guard.h"
#include "fixtures/test_tcp_port.h"

#ifndef TEST_MODEL_RESIDENTD_PATH
#define TEST_MODEL_RESIDENTD_PATH ""
#endif
#ifndef TEST_MODEL_SERVING_ADAPTER_PATH
#define TEST_MODEL_SERVING_ADAPTER_PATH ""
#endif
#ifndef TEST_MODEL_RESIDENT_TRANSPORT_PATH
#define TEST_MODEL_RESIDENT_TRANSPORT_PATH ""
#endif

#define TEST_MODEL_RESIDENT_RANK_COUNT 3u
#define TEST_MODEL_RESIDENT_RECONNECT_ATTEMPTS 5000u

static const char *const TestModelResidentTransportHosts[
	TEST_MODEL_RESIDENT_RANK_COUNT] =
{
	"spark0","spark1","spark2"
};

typedef struct TestModelResidentState
{
	uint32_t result_count;
	uint32_t completion_count;
	uint64_t result_submission_id;
	SparkStatus result_status;
	SparkModelServingCompletion completion;
} TestModelResidentState;

static void TestModelResidentResult(
	void *result_context,
	uint64_t submission_id,
	SparkStatus status)
{
	TestModelResidentState *state;
	state = (TestModelResidentState *)result_context;
	state->result_submission_id = submission_id;
	state->result_status = status;
	state->result_count++;
}

static void TestModelResidentCompletion(
	void *completion_context,
	const SparkModelServingCompletion *completion)
{
	TestModelResidentState *state;
	state = (TestModelResidentState *)completion_context;
	state->completion = *completion;
	state->completion_count++;
}

static pid_t TestModelResidentStart(
	const char *deployment_path,
	uint32_t rank_index)
{
	pid_t child;
	char rank[16];
	assert(snprintf(rank,sizeof(rank),"%u",rank_index) > 0);
	child = TestChildGuardFork();
	assert(child >= 0);
	if ( child == 0 )
	{
		execl(TEST_MODEL_RESIDENTD_PATH,TEST_MODEL_RESIDENTD_PATH,
			"--deployment",deployment_path,
			"--rank-index",rank,
			(char *)0);
		_exit(127);
	}
	return(child);
}

static void TestModelResidentWaitForSocket(const char *socket_path)
{
	struct stat status;
	struct timespec delay;
	uint32_t attempt;
	delay.tv_sec = 0;
	delay.tv_nsec = 10000000;
	for (attempt=0u; attempt<500u; attempt++)
	{
		if ( lstat(socket_path,&status) == 0 && S_ISSOCK(status.st_mode) )
			return;
		nanosleep(&delay,0);
	}
	assert(0 && "model resident socket did not become ready");
}

static uint32_t TestModelResidentOpenFds(void)
{
	uint32_t fd,count = 0u;
	for (fd=0u; fd<4096u; fd++)
		count += fcntl((int)fd,F_GETFD) != -1 ? 1u : 0u;
	return(count);
}

static void TestModelResidentBuildDecode(
	SparkModelServingSubmission *submission,
	SparkModelServingLane *lanes,
	uint32_t *tokens,
	uint32_t *row_lanes,
	uint64_t *positions,
	uint64_t *sequences,
	uint64_t submission_id)
{
	memset(lanes,0,2u * sizeof(lanes[0]));
	lanes[0].request_id = 900u;
	lanes[0].request_generation = 1u;
	lanes[0].step_generation = 1u;
	lanes[0].sequence_id = 100u;
	lanes[0].resident_sequence_slot = 7u;
	lanes[0].context_token_count = 1u;
	lanes[0].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	lanes[1].request_id = 901u;
	lanes[1].request_generation = 1u;
	lanes[1].step_generation = 1u;
	lanes[1].sequence_id = 101u;
	lanes[1].resident_sequence_slot = 3u;
	lanes[1].context_token_count = 1u;
	lanes[1].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	tokens[0] = 11u;
	tokens[1] = 12u;
	row_lanes[0] = 0u;
	row_lanes[1] = 1u;
	positions[0] = 0u;
	positions[1] = 0u;
	sequences[0] = 100u;
	sequences[1] = 101u;
	memset(submission,0,sizeof(*submission));
	submission->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission->descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission->work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	submission->tokens_per_sequence = 1u;
	submission->submission_id = submission_id;
	submission->request_id = 9u;
	submission->sequence_id = 100u;
	submission->control_generation = 1u;
	submission->transaction_id = submission_id + 1000u;
	submission->dispatch_generation = submission_id + 2000u;
	submission->request_generation = 1u;
	submission->step_generation = submission_id + 3000u;
	submission->residency.word0 = submission_id;
	submission->residency.word1 = submission_id + 100u;
	submission->residency.generation = submission_id + 200u;
	submission->residency.owner = 13u;
	submission->active_sequence_count = 2u;
	submission->new_token_count = 2u;
	submission->lane_count = 2u;
	submission->row_count = 2u;
	submission->token_count = 2u;
	submission->lanes = lanes;
	submission->token_ids = tokens;
	submission->row_lane_indices = row_lanes;
	submission->row_positions = positions;
	submission->row_sequence_ids = sequences;
}

static void TestModelResidentWaitForCompletion(
	SparkModelResidentClient *client,
	const TestModelResidentState *state,
	uint32_t completion_count)
{
	struct timespec delay;
	uint32_t attempt;
	delay.tv_sec = 0;
	delay.tv_nsec = 1000000;
	for (attempt=0u; attempt<5000u && state->completion_count < completion_count; attempt++)
	{
		assert(SparkModelResidentClientProgress(client,8u) == SPARK_STATUS_OK);
		nanosleep(&delay,0);
	}
	assert(state->completion_count == completion_count);
}

static void TestModelResidentWaitForResult(
	SparkModelResidentClient *client,
	const TestModelResidentState *state,
	uint32_t result_count)
{
	struct timespec delay;
	uint32_t attempt;
	delay.tv_sec = 0;
	delay.tv_nsec = 1000000;
	for (attempt=0u; attempt<5000u && state->result_count < result_count; attempt++)
	{
		assert(SparkModelResidentClientProgress(client,8u) == SPARK_STATUS_OK);
		nanosleep(&delay,0);
	}
	assert(state->result_count == result_count);
}

static void TestModelResidentWriteDeployment(
	const char *path,
	const SparkModelResidentEndpoint *endpoints)
{
	TestModelResidentDeploymentFixture fixture;
	const char *runtime_roots[TEST_MODEL_RESIDENT_RANK_COUNT];
	char runtime_root[SPARK_MODEL_RESIDENT_DEPLOYMENT_PATH_BYTES];
	uint32_t rank;
	assert(getcwd(runtime_root,sizeof(runtime_root)) != 0);
	for (rank=0u; rank<TEST_MODEL_RESIDENT_RANK_COUNT; rank++)
		runtime_roots[rank] = runtime_root;
	memset(&fixture,0,sizeof(fixture));
	fixture.adapter_shared_object_path = TEST_MODEL_SERVING_ADAPTER_PATH;
	fixture.driver_shared_object_path = TEST_MODEL_SERVING_ADAPTER_PATH;
	fixture.driver_program_name = "resident_decode";
	fixture.transport_shared_object_path = TEST_MODEL_RESIDENT_TRANSPORT_PATH;
	fixture.transport_mode = "host-rdma";
	fixture.node_target = "test.model.serving.target";
	fixture.adapter_configuration_path = "tests/fixtures/model_serving_adapter_config.json";
	fixture.runtime_roots = runtime_roots;
	fixture.transport_hosts = TestModelResidentTransportHosts;
	fixture.control_endpoints = endpoints;
	fixture.runtime_limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	fixture.runtime_limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	fixture.runtime_limits.max_inflight_submission_count = 2u;
	fixture.runtime_limits.max_active_sequence_count = 2u;
	fixture.runtime_limits.max_input_row_count = 4u;
	fixture.runtime_limits.resident_sequence_capacity = 8u;
	fixture.runtime_limits.kv_logical_page_capacity = 16u;
	fixture.runtime_limits.kv_physical_page_capacity = 8u;
	fixture.runtime_limits.output_vocabulary = TEST_MODEL_RESIDENT_OUTPUT_VOCABULARY;
	fixture.control_port_base = TestTcpPortRange(TEST_MODEL_RESIDENT_RANK_COUNT);
	assert(fixture.control_port_base != 0u && "no free loopback port range below the ephemeral range");
	fixture.node_count = TEST_MODEL_RESIDENT_RANK_COUNT;
	fixture.coordinator_rank_index = 0u;
	assert(TestModelResidentDeploymentWrite(path,&fixture) == 0);
}

static int32_t TestModelResidentListen(char *path,size_t path_bytes,const char *name)
{
	struct sockaddr_un address;
	int32_t listener;
	assert(snprintf(path,path_bytes,"/tmp/sparkpipe-model-resident-%s-%ld.sock",name,(long)getpid()) > 0);
	unlink(path);
	listener = socket(AF_UNIX,SOCK_STREAM,0);
	assert(listener >= 0);
	memset(&address,0,sizeof(address));
	address.sun_family = AF_UNIX;
	memcpy(address.sun_path,path,strlen(path) + 1u);
	assert(bind(listener,(const struct sockaddr *)&address,sizeof(address)) == 0);
	assert(listen(listener,1) == 0);
	return(listener);
}

static int32_t TestModelResidentAcceptHello(
	int32_t listener,
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *limits,
	SparkModelResidentIpcHelloAck *ack)
{
	SparkModelResidentIpcHello hello;
	int32_t peer = accept(listener,0,0);
	if ( peer < 0 || read(peer,&hello,sizeof(hello)) != (ssize_t)sizeof(hello) ||
		SparkModelResidentIpcInitializeHelloAck(ack,hello.header.message_id,SPARK_STATUS_OK,hello.rank_index,hello.stage_index,7u,
			hello.session_epoch,descriptor,limits,4096u) != SPARK_STATUS_OK ||
		write(peer,ack,sizeof(*ack)) != (ssize_t)sizeof(*ack) )
		_exit(2);
	return(peer);
}

static SparkModelResidentClient *TestModelResidentConnectTo(
	const char *path,
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *limits,
	TestModelResidentState *state)
{
	SparkModelResidentClientConfiguration configuration;
	SparkModelResidentEndpoint endpoint;
	SparkModelResidentClient *client = 0;
	memset(&endpoint,0,sizeof(endpoint));
	endpoint.abi_version = SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION;
	endpoint.descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
	endpoint.kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX;
	endpoint.unix_socket_path = path;
	memset(state,0,sizeof(*state));
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_MODEL_RESIDENT_CLIENT_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_MODEL_RESIDENT_CLIENT_CONFIGURATION_BYTES;
	configuration.connect_timeout_ms = 1000u;
	configuration.runtime_limits = *limits;
	configuration.endpoint = endpoint;
	configuration.adapter_descriptor = descriptor;
	configuration.submit_result_function = TestModelResidentResult;
	configuration.submit_result_context = state;
	configuration.completion_function = TestModelResidentCompletion;
	configuration.completion_context = state;
	assert(SparkModelResidentClientConnect(&configuration,&client) == SPARK_STATUS_OK);
	return(client);
}

static void TestModelResidentMalformedStreamDrops(
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *limits)
{
	SparkModelResidentClientView view;
	SparkModelResidentClient *client;
	TestModelResidentState state;
	char path[108];
	int32_t listener,child_status;
	pid_t server;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t attempt;
	listener = TestModelResidentListen(path,sizeof(path),"bad");
	server = TestChildGuardFork();
	assert(server >= 0);
	if ( server == 0 )
	{
		SparkModelResidentIpcHelloAck ack;
		SparkModelResidentIpcHeader bad;
		int32_t peer = TestModelResidentAcceptHello(listener,descriptor,limits,&ack);
		bad = ack.header;
		bad.message_bytes = 1u;
		if ( write(peer,&bad,sizeof(bad)) != (ssize_t)sizeof(bad) )
			_exit(3);
		sleep(3);
		_exit(0);
	}
	close(listener);
	client = TestModelResidentConnectTo(path,descriptor,limits,&state);
	for (attempt=0u; attempt<200u && status == SPARK_STATUS_OK; attempt++)
	{
		struct timespec wait = {0,5000000};
		status = SparkModelResidentClientProgress(client,8u);
		if ( status == SPARK_STATUS_OK )
			nanosleep(&wait,0);
	}
	assert(status == SPARK_STATUS_SCHEMA_ERROR);
	assert(SparkModelResidentClientGetView(client,&view) == SPARK_STATUS_OK);
	assert(view.connected == 0u);
	SparkModelResidentClientDestroy(client);
	assert(kill(server,SIGKILL) == 0 || errno == ESRCH);
	assert(waitpid(server,&child_status,0) == server);
	unlink(path);
	printf("PASS a malformed message from the resident fails with its own status and drops the session at once\n");
}

static void TestModelResidentBufferedMessageStaysRunnable(
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *limits,
	uint32_t bad_message_bytes)
{
	SparkModelResidentClientPollDescriptor poll_descriptor;
	SparkModelResidentStatusReport report;
	SparkModelResidentClientView view;
	SparkModelResidentClient *client;
	TestModelResidentState state;
	struct pollfd readable;
	char path[108];
	int32_t listener,child_status;
	pid_t server;
	uint32_t attempt;
	listener = TestModelResidentListen(path,sizeof(path),"buffered");
	server = TestChildGuardFork();
	assert(server >= 0);
	if ( server == 0 )
	{
		SparkModelResidentIpcHelloAck ack;
		SparkModelResidentIpcStatusRequest request;
		SparkModelResidentIpcStatusReport reply;
		SparkModelResidentIpcHeader bad;
		SparkModelServingAdapterSnapshot snapshot;
		uint8_t burst[sizeof(SparkModelResidentIpcStatusReport) + sizeof(SparkModelResidentIpcHeader)];
		struct timespec gap = {0,50000000};
		int32_t peer = TestModelResidentAcceptHello(listener,descriptor,limits,&ack);
		memset(&snapshot,0,sizeof(snapshot));
		snapshot.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
		snapshot.descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_SNAPSHOT_BYTES;
		if ( read(peer,&request,sizeof(request)) != (ssize_t)sizeof(request) ||
			SparkModelResidentIpcInitializeStatusReport(&reply,&request,SPARK_STATUS_OK,ack.client_generation,ack.rank_index,ack.stage_index,(uint32_t)getpid(),&snapshot) != SPARK_STATUS_OK ||
			write(peer,&reply,10u) != 10 )
			_exit(3);
		nanosleep(&gap,0);
		if ( write(peer,(const uint8_t *)&reply + 10u,sizeof(reply) - 10u) != (ssize_t)(sizeof(reply) - 10u) ||
			read(peer,&request,sizeof(request)) != (ssize_t)sizeof(request) ||
			SparkModelResidentIpcInitializeStatusReport(&reply,&request,SPARK_STATUS_OK,ack.client_generation,ack.rank_index,ack.stage_index,(uint32_t)getpid(),&snapshot) != SPARK_STATUS_OK )
			_exit(4);
		bad = reply.header;
		bad.message_bytes = bad_message_bytes;
		memcpy(burst,&reply,sizeof(reply));
		memcpy(burst + sizeof(reply),&bad,sizeof(bad));
		if ( write(peer,burst,sizeof(burst)) != (ssize_t)sizeof(burst) )
			_exit(5);
		sleep(3);
		_exit(0);
	}
	close(listener);
	client = TestModelResidentConnectTo(path,descriptor,limits,&state);
	assert(SparkModelResidentClientRequestStatus(client) == SPARK_STATUS_OK);
	memset(&report,0,sizeof(report));
	for (attempt=0u; attempt<400u && report.generation == 0u; attempt++)
	{
		struct timespec wait = {0,5000000};
		assert(SparkModelResidentClientProgress(client,8u) == SPARK_STATUS_OK);
		assert(SparkModelResidentClientGetStatus(client,&report) == SPARK_STATUS_OK);
		if ( report.generation == 0u )
			nanosleep(&wait,0);
	}
	assert(report.generation == 1u && report.residentd_pid == (uint32_t)server);
	assert(SparkModelResidentClientNextProgressNs(client) == 0u && SparkModelResidentClientNeedsProgress(client) == 0u);
	assert(SparkModelResidentClientRequestStatus(client) == SPARK_STATUS_OK);
	assert(SparkModelResidentClientGetPollDescriptor(client,&poll_descriptor) == SPARK_STATUS_OK);
	readable.fd = poll_descriptor.fd;
	readable.events = POLLIN;
	readable.revents = 0;
	assert(poll(&readable,1u,2000) == 1);
	assert(SparkModelResidentClientProgress(client,1u) == SPARK_STATUS_OK);
	assert(SparkModelResidentClientGetStatus(client,&report) == SPARK_STATUS_OK && report.generation == 2u);
	readable.revents = 0;
	assert(poll(&readable,1u,0) == 0);
	assert(SparkModelResidentClientNextProgressNs(client) == 1u && SparkModelResidentClientNeedsProgress(client) == 1u);
	assert(SparkModelResidentClientProgress(client,8u) == SPARK_STATUS_SCHEMA_ERROR);
	assert(SparkModelResidentClientGetView(client,&view) == SPARK_STATUS_OK && view.connected == 0u);
	SparkModelResidentClientDestroy(client);
	assert(kill(server,SIGKILL) == 0 || errno == ESRCH);
	assert(waitpid(server,&child_status,0) == server);
	unlink(path);
	printf("PASS a message of %u bytes that arrives behind another stays buffered, keeps the client runnable with its socket drained, and is processed next\n",bad_message_bytes);
}

int main(void)
{
	SparkModelServingAdapterDynamicLibrary adapter;
	SparkModelResidentDeployment deployment;
	SparkModelResidentEndpoint endpoints[TEST_MODEL_RESIDENT_RANK_COUNT];
	SparkModelResidentClientConfiguration configuration;
	SparkModelResidentClientView view;
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[2];
	SparkModelResidentClient *client;
	TestModelResidentState state;
	struct timespec delay;
	uint32_t tokens[2],row_lanes[2];
	uint64_t positions[2],sequences[2];
	const SparkModelResidentDeploymentNode *node;
	char sock_dir[64];
	char deployment_path[108];
	char socket_path[108];
	char rank_path[108];
	pid_t child;
	uint32_t rank,attempt,status_count;
	int32_t child_status;
	SparkStatus status;
	delay.tv_sec = 0;
	delay.tv_nsec = 2000000;
	memset(endpoints,0,sizeof(endpoints));
	assert(snprintf(sock_dir,sizeof(sock_dir),"/tmp/sp-resd-rc-%ld",(long)getpid()) > 0);
	(void)mkdir(sock_dir,0700);
	assert(chmod(sock_dir,0700) == 0);
	assert(snprintf(socket_path,sizeof(socket_path),"%s/rank0.sock",sock_dir) > 0);
	assert(snprintf(deployment_path,sizeof(deployment_path),
		"/tmp/sparkpipe-model-resident-d1-%ld.json",
		(long)getpid()) > 0);
	for (rank=0u; rank<TEST_MODEL_RESIDENT_RANK_COUNT; rank++)
	{
		endpoints[rank].abi_version = SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION;
		endpoints[rank].descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
		endpoints[rank].kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX;
		if ( rank == 0u )
		{
			endpoints[rank].unix_socket_path = socket_path;
			continue;
		}
		assert(snprintf(rank_path,sizeof(rank_path),"%s-%u",socket_path,rank) > 0);
		endpoints[rank].unix_socket_path = strdup(rank_path);
		assert(endpoints[rank].unix_socket_path != 0);
	}
	unlink(socket_path);
	TestModelResidentWriteDeployment(deployment_path,endpoints);
	SparkModelResidentDeploymentReset(&deployment);
	assert(SparkModelResidentDeploymentLoad(deployment_path,&deployment) == SPARK_STATUS_OK);
	node = SparkModelResidentDeploymentFindRank(&deployment,0u);
	assert(node != 0);
	child = TestModelResidentStart(deployment_path,0u);
	TestModelResidentWaitForSocket(socket_path);
	assert(SparkModelServingAdapterLoadInterfaceFromSharedObject(TEST_MODEL_SERVING_ADAPTER_PATH,SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HIDDEN_TRANSPORT,&adapter) == SPARK_STATUS_OK);
	TestModelResidentMalformedStreamDrops(adapter.adapter_interface.descriptor,&deployment.runtime_limits);
	TestModelResidentBufferedMessageStaysRunnable(adapter.adapter_interface.descriptor,&deployment.runtime_limits,1u);
	TestModelResidentBufferedMessageStaysRunnable(adapter.adapter_interface.descriptor,&deployment.runtime_limits,0u);
	TestModelResidentBufferedMessageStaysRunnable(adapter.adapter_interface.descriptor,&deployment.runtime_limits,UINT32_MAX);
	memset(&state,0,sizeof(state));
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_MODEL_RESIDENT_CLIENT_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_MODEL_RESIDENT_CLIENT_CONFIGURATION_BYTES;
	configuration.rank_index = 0u;
	configuration.stage_index = 0u;
	configuration.connect_timeout_ms = 1000u;
	configuration.runtime_limits = deployment.runtime_limits;
	configuration.endpoint = node->control_endpoint;
	configuration.adapter_descriptor = adapter.adapter_interface.descriptor;
	configuration.submit_result_function = TestModelResidentResult;
	configuration.submit_result_context = &state;
	configuration.completion_function = TestModelResidentCompletion;
	configuration.completion_context = &state;
	client = 0;
	assert(SparkModelResidentClientConnect(&configuration,&client) == SPARK_STATUS_OK);
	TestModelResidentBuildDecode(&submission,lanes,tokens,row_lanes,positions,sequences,501u);
	assert(SparkModelResidentClientPrepare(client,&submission) == SPARK_STATUS_OK);
	TestModelResidentWaitForResult(client,&state,1u);
	assert(state.result_status == SPARK_STATUS_OK);
	assert(SparkModelResidentClientCommit(client,501u) == SPARK_STATUS_OK);
	TestModelResidentWaitForCompletion(client,&state,1u);
	assert(state.completion.submission_id == 501u);
	assert(SparkModelResidentClientGetView(client,&view) == SPARK_STATUS_OK);
	uint64_t previous_generation = view.client_generation;
	SparkModelResidentClientFailStop(client);
	status = SPARK_STATUS_IO_ERROR;
	for (attempt=0u; attempt<TEST_MODEL_RESIDENT_RECONNECT_ATTEMPTS; attempt++)
	{
		status = SparkModelResidentClientProgress(client,8u);
		if ( status == SPARK_STATUS_OK )
			break;
		nanosleep(&delay,0);
	}
	assert(status == SPARK_STATUS_OK);
	assert(kill(child,0) == 0);
	assert(SparkModelResidentClientGetView(client,&view) == SPARK_STATUS_OK);
	assert(view.connected != 0u && view.client_generation != previous_generation);
	TestModelResidentBuildDecode(&submission,lanes,tokens,row_lanes,positions,sequences,502u);
	assert(SparkModelResidentClientPrepare(client,&submission) == SPARK_STATUS_OK);
	TestModelResidentWaitForResult(client,&state,2u);
	assert(state.result_status == SPARK_STATUS_OK);
	assert(SparkModelResidentClientCommit(client,502u) == SPARK_STATUS_OK);
	TestModelResidentWaitForCompletion(client,&state,2u);
	assert(state.completion.submission_id == 502u);
	assert(kill(child,SIGKILL) == 0);
	assert(waitpid(child,&child_status,0) == child);
	assert(WIFSIGNALED(child_status) && WTERMSIG(child_status) == SIGKILL);
	status = SPARK_STATUS_OK;
	status_count = 0u;
	while ( status == SPARK_STATUS_OK && status_count < 100u )
	{
		status = SparkModelResidentClientProgress(client,8u);
		status_count++;
	}
	assert(status != SPARK_STATUS_OK);
	assert(SparkModelResidentClientGetView(client,&view) == SPARK_STATUS_OK);
	assert(view.connected == 0u);
	unlink(socket_path);
	{
		struct timespec poll_delay = {0,50000000};
		uint32_t open_before = TestModelResidentOpenFds(),polls;
		for (polls=0u; polls<40u; polls++)
		{
			assert(SparkModelResidentClientProgress(client,8u) != SPARK_STATUS_OK);
			nanosleep(&poll_delay,0);
		}
		assert(TestModelResidentOpenFds() <= open_before + 1u);
	}
	child = TestModelResidentStart(deployment_path,0u);
	TestModelResidentWaitForSocket(socket_path);
	status = SPARK_STATUS_IO_ERROR;
	for (attempt=0u; attempt<TEST_MODEL_RESIDENT_RECONNECT_ATTEMPTS; attempt++)
	{
		status = SparkModelResidentClientProgress(client,8u);
		if ( status == SPARK_STATUS_OK )
			break;
		nanosleep(&delay,0);
	}
	assert(status == SPARK_STATUS_OK);
	assert(SparkModelResidentClientGetView(client,&view) == SPARK_STATUS_OK);
	assert(view.connected == 1u);
	TestModelResidentBuildDecode(&submission,lanes,tokens,row_lanes,positions,sequences,503u);
	assert(SparkModelResidentClientPrepare(client,&submission) == SPARK_STATUS_OK);
	TestModelResidentWaitForResult(client,&state,3u);
	assert(state.result_status == SPARK_STATUS_OK);
	assert(state.result_submission_id == 503u);
	assert(SparkModelResidentClientCommit(client,503u) == SPARK_STATUS_OK);
	TestModelResidentWaitForCompletion(client,&state,3u);
	assert(state.completion.submission_id == 503u);
	SparkModelResidentClientDestroy(client);
	SparkModelServingAdapterUnloadInterface(&adapter);
	assert(kill(child,SIGTERM) == 0);
	assert(waitpid(child,&child_status,0) == child);
	assert(WIFEXITED(child_status));
	assert(WEXITSTATUS(child_status) == 0);
	SparkModelResidentDeploymentDestroy(&deployment);
	for (rank=0u; rank<TEST_MODEL_RESIDENT_RANK_COUNT; rank++)
	{
		if ( rank == 0u )
		{
			unlink(socket_path);
			continue;
		}
		unlink(endpoints[rank].unix_socket_path);
		free((void *)endpoints[rank].unix_socket_path);
	}
	unlink(deployment_path);
	(void)rmdir(sock_dir);
	return(0);
}
