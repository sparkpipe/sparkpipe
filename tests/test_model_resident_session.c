#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "sparkpipe/spark_gpu.h"

static uint32_t TestStreamCalls;
static uint32_t TestStreamFailure;
static SparkGpuError TestCreateStream(SparkGpuStream *stream,unsigned int flags)
{
	TestStreamCalls++;
	if ( TestStreamCalls == TestStreamFailure )
		return(SPARK_GPU_ERROR_MEMORY_ALLOCATION);
	return(SparkGpuStreamCreateWithFlags(stream,flags));
}

static SparkGpuError TestCreatePriorityStream(SparkGpuStream *stream,unsigned int flags,int priority)
{
	TestStreamCalls++;
	if ( TestStreamCalls == TestStreamFailure )
		return(SPARK_GPU_ERROR_MEMORY_ALLOCATION);
	return(SparkGpuStreamCreateWithPriority(stream,flags,priority));
}

#define main SparkModelResidentdProgramMain
#define SparkGpuStreamCreateWithFlags TestCreateStream
#define SparkGpuStreamCreateWithPriority TestCreatePriorityStream
#include "../node/model_residentd.c"
#define SparkModelResidentdStop resd_stop_flag
#define SparkModelResidentdSetNonblocking resd_set_nonblocking
#define SparkModelResidentdAllocateCuda resd_alloc_cuda
#define SparkModelResidentdWake resd_wake
#define SparkModelResidentdQueueRawLocked resd_queue_raw_locked
#define SparkModelResidentdCloseClient resd_close_client
#define SparkModelResidentdDetachClient resd_detach_client
static SparkStatus resd_adopt_candidate(
    SparkModelResidentdRuntime *r, const SparkModelResidentIpcHello *h)
{
    memcpy(r->cand_in[0], h, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
    return resd_adopt_cand(r, 0u);
}

#define SparkModelResidentdAdoptCandidate resd_adopt_candidate
#define SparkModelResidentdProcessMessage resd_process_message
#define SparkModelResidentdWriteClient resd_write_client
#define SparkModelResidentdCloseFailedRouteLocked resd_close_failed_locked
#define SparkModelResidentdReportStuckRoutes resd_report_stuck
#define SparkModelResidentdProgressReset resd_progress_reset
#define SparkModelResidentdRun resd_run
#undef SparkGpuStreamCreateWithPriority
#undef SparkGpuStreamCreateWithFlags
#undef main

typedef struct TestSession
{
	SparkModelResidentdRuntime runtime;
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelResidentdSequenceSlot slot;
	SparkModelResidentdRoute route;
	SparkModelServingLane lane;
	SparkModelResidentdOutput outputs[4];
	uint8_t messages[4][65536];
	uint32_t reset_calls;
	uint32_t resolve_calls;
	uint32_t last_resolution;
	uint32_t submit_calls;
	SparkStatus reset_status;
	SparkStatus progress_status;
} TestSession;

static SparkStatus TestReset(void *context,uint64_t generation)
{
	TestSession *test = context;
	assert(generation == test->runtime.client.pending_client_reset);
	test->reset_calls++;
	return(test->reset_status);
}

static SparkStatus TestResolvePrefetch(void *context,const SparkModelServingSubmission *submission,uint32_t resolution)
{
	TestSession *test = context;
	assert(submission != 0);
	test->resolve_calls++;
	test->last_resolution = resolution;
	return(SPARK_STATUS_OK);
}

static SparkStatus TestSubmit(void *context,const SparkModelServingSubmission *submission)
{
	TestSession *test = context;
	assert(submission != 0);
	test->submit_calls++;
	return(SPARK_STATUS_OK);
}

static SparkStatus TestProgress(void *context,uint32_t maximum_steps)
{
	TestSession *test = context;
	assert(maximum_steps != 0u);
	SparkModelResidentdStop = 1;
	return(test->progress_status);
}

static void TestInitialize(TestSession *test)
{
	memset(test,0,sizeof(*test));
	SparkModelResidentdRuntime *runtime = &test->runtime;
	SparkModelServingAdapterDescriptor *descriptor = &test->descriptor;
	assert(pthread_mutex_init(&runtime->mutex,0) == 0);
	atomic_init(&runtime->failed_status,SPARK_STATUS_OK);
	runtime->client.fd = runtime->candidate_fd = runtime->listen_fd = -1;
	runtime->extra_cand_fds[0] = runtime->extra_cand_fds[1] = runtime->extra_cand_fds[2] = -1;
	runtime->wake_read_fd = runtime->wake_write_fd = -1;
	runtime->client.generation = 7u;
	runtime->client.session_epoch = 100u;
	runtime->client.hello_complete = 1u;
	runtime->client.last_message_id = 42u;
	runtime->client.output = test->outputs;
	runtime->client.output_capacity = 4u;
	runtime->client.output_message_capacity = sizeof(test->messages[0]);
	for (uint32_t index=0u; index<4u; index++)
		test->outputs[index].message = test->messages[index];
	runtime->sequence_slots = &test->slot;
	runtime->runtime_limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	runtime->runtime_limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	runtime->runtime_limits.max_inflight_submission_count = 1u;
	runtime->adapter_max_sequence_positions = 4096u;
	runtime->runtime_limits.max_active_sequence_count = 1u;
	runtime->runtime_limits.max_input_row_count = 1u;
	runtime->runtime_limits.resident_sequence_capacity = 1u;
	runtime->runtime_limits.kv_logical_page_capacity = 1u;
	runtime->runtime_limits.kv_physical_page_capacity = 1u;
	runtime->runtime_limits.output_vocabulary = 32000u;
	descriptor->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	descriptor->descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_BYTES;
	descriptor->cache_block_token_count = 4u;
	descriptor->capability_flags = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH;
	descriptor->stage_count = 1u;
	descriptor->layer_count = 1u;
	descriptor->stage_layer_counts[0] = 1u;
	descriptor->boundary_format = SPARK_MODEL_SERVING_BOUNDARY_FORMAT_BF16;
	descriptor->boundary_element_count = 32u;
	descriptor->boundary_element_bytes = 2u;
	descriptor->linear_weight_codec = SPARK_WEIGHT_CODEC_BF16;
	descriptor->expert_weight_codec = SPARK_WEIGHT_CODEC_INT8;
	descriptor->kv_cache_codec = SPARK_WEIGHT_CODEC_BF16;
	descriptor->max_inflight_submission_count = 1u;
	descriptor->max_active_sequence_count = 1u;
	descriptor->max_input_row_count = 1u;
	descriptor->max_resident_sequence_count = 1u;
	descriptor->max_output_token_count = 1u;
	descriptor->adapter_id = "test.adapter";
	descriptor->model_id = "test/model";
	descriptor->model_revision = "revision-1";
	descriptor->driver_program_name = "decode";
	descriptor->artifact_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
	runtime->adapter_library.adapter_interface.descriptor = descriptor;
	runtime->adapter_library.adapter_interface.reset = TestReset;
	runtime->adapter_library.adapter_interface.progress = TestProgress;
	runtime->adapter_library.adapter_interface.resolve_prefetch = TestResolvePrefetch;
	runtime->adapter_library.adapter_interface.submit = TestSubmit;
	runtime->adapter_state = test;
}

static int TestAdopt(TestSession *test)
{
	int sockets[2];
	SparkModelResidentIpcHello hello;
	assert(socketpair(AF_UNIX,SOCK_STREAM,0,sockets) == 0);
	assert(SparkModelResidentdSetNonblocking(sockets[0]) == 0);
	test->runtime.candidate_fd = sockets[0];
	assert(SparkModelResidentIpcInitializeHello(&hello,1u,0u,0u,101u,
		&test->descriptor) == SPARK_STATUS_OK);
	assert(SparkModelResidentdAdoptCandidate(&test->runtime,&hello) == SPARK_STATUS_OK);
	return(sockets[1]);
}

static void TestReadHello(TestSession *test,int peer)
{
	SparkModelResidentIpcHelloAck ack;
	assert(SparkModelResidentdWriteClient(&test->runtime) == SPARK_STATUS_OK);
	assert(read(peer,&ack,sizeof(ack)) == sizeof(ack));
	assert(SparkModelResidentIpcValidateHelloAck(&ack,sizeof(ack),1u,0u,0u,
		101u,&test->descriptor,&test->runtime.runtime_limits) == SPARK_STATUS_OK);
	assert(ack.status == SPARK_STATUS_OK && ack.client_generation == 8u);
}

static void TestPartialReplyIsNotReplayed(void)
{
	TestSession test;
	int old[2],size=1024;
	TestInitialize(&test);
	assert(socketpair(AF_UNIX,SOCK_STREAM,0,old) == 0);
	assert(SparkModelResidentdSetNonblocking(old[0]) == 0);
	assert(setsockopt(old[0],SOL_SOCKET,SO_SNDBUF,&size,sizeof(size)) == 0);
	test.runtime.client.fd = old[0];
	memset(test.messages[1],0x5a,sizeof(test.messages[1]));
	assert(SparkModelResidentdQueueRawLocked(&test.runtime,test.messages[1],
		sizeof(test.messages[1])) == SPARK_STATUS_OK);
	assert(SparkModelResidentdWriteClient(&test.runtime) == SPARK_STATUS_OK);
	assert(test.outputs[0].sent_bytes != 0u);
	assert(test.outputs[0].sent_bytes < test.outputs[0].message_bytes);
	SparkModelResidentdDetachClient(&test.runtime);
	assert(test.runtime.client.output_count == 0u);
	int peer = TestAdopt(&test);
	assert(test.runtime.client.output_count == 0u);
	assert(test.runtime.client.hello_complete == 0u);
	assert(SparkModelResidentdProgressReset(&test.runtime) == SPARK_STATUS_OK);
	assert(test.reset_calls == 1u);
	TestReadHello(&test,peer);
	assert(test.runtime.client.last_message_id == 1u);
	close(old[1]);
	close(peer);
	SparkModelResidentdCloseClient(&test.runtime);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
}

static void TestHelloReportsSubmissionFloor(void)
{
	TestSession test;
	SparkModelResidentIpcHelloAck ack;
	int peer;
	TestInitialize(&test);
	test.runtime.client.last_submission_id = 1000737u;
	test.runtime.submission_id_floor = 1000737u;
	SparkModelResidentdCloseClient(&test.runtime);
	assert(test.runtime.client.last_submission_id == 0u);
	assert(test.runtime.submission_id_floor == 1000737u);
	peer = TestAdopt(&test);
	assert(SparkModelResidentdProgressReset(&test.runtime) == SPARK_STATUS_OK);
	assert(SparkModelResidentdWriteClient(&test.runtime) == SPARK_STATUS_OK);
	assert(read(peer,&ack,sizeof(ack)) == sizeof(ack));
	assert(SparkModelResidentIpcValidateHelloAck(&ack,sizeof(ack),1u,0u,0u,
		101u,&test.descriptor,&test.runtime.runtime_limits) == SPARK_STATUS_OK);
	assert(ack.status == SPARK_STATUS_OK && ack.submission_id_floor == 1000737u);
	close(peer);
	SparkModelResidentdCloseClient(&test.runtime);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
}

static void TestCompetingClientPreservesOwner(void)
{
	TestSession test;
	SparkModelResidentIpcHello hello;
	SparkModelResidentIpcHelloAck ack;
	int owner[2],candidate[2];
	uint8_t byte = 0;
	TestInitialize(&test);
	assert(socketpair(AF_UNIX,SOCK_STREAM,0,owner) == 0);
	assert(socketpair(AF_UNIX,SOCK_STREAM,0,candidate) == 0);
	assert(SparkModelResidentdSetNonblocking(candidate[0]) == 0);
	test.runtime.client.fd = owner[0];
	test.runtime.candidate_fd = candidate[0];
	test.runtime.routes = &test.route;
	test.runtime.route_capacity = 1u;
	test.route.active = 1u;
	test.route.client_generation = 7u;
	test.slot.lease.lease_client_generation = 7u;
	assert(SparkModelResidentdQueueRawLocked(&test.runtime,&byte,1u) == SPARK_STATUS_OK);
	assert(SparkModelResidentIpcInitializeHello(&hello,1u,0u,0u,101u,
		&test.descriptor) == SPARK_STATUS_OK);
	assert(SparkModelResidentdAdoptCandidate(&test.runtime,&hello) == SPARK_STATUS_BUSY);
	assert(read(candidate[1],&ack,sizeof(ack)) == sizeof(ack));
	assert(SparkModelResidentIpcValidateHelloAck(&ack,sizeof(ack),1u,0u,0u,
		101u,&test.descriptor,&test.runtime.runtime_limits) == SPARK_STATUS_OK);
	assert(ack.status == SPARK_STATUS_BUSY);
	assert(read(candidate[1],&byte,1u) == 0);
	assert(test.runtime.client.fd == owner[0]);
	assert(test.runtime.client.generation == 7u && test.runtime.client.session_epoch == 100u);
	assert(test.runtime.client.hello_complete == 1u && test.runtime.client.pending_client_reset == 0u);
	assert(test.runtime.client.output_count == 1u && test.runtime.client.last_message_id == 42u);
	assert(test.route.active == 1u && test.route.abandoned == 0u);
	assert(test.slot.lease.lease_client_generation == 7u && test.reset_calls == 0u);
	assert(SparkModelResidentdWriteClient(&test.runtime) == SPARK_STATUS_OK);
	assert(read(owner[1],&byte,1u) == 1 && byte == 0u);
	close(candidate[1]);
	close(owner[1]);
	SparkModelResidentdDetachClient(&test.runtime);
	test.route.active = 0u;
	int replacement = TestAdopt(&test);
	assert(SparkModelResidentdProgressReset(&test.runtime) == SPARK_STATUS_OK);
	TestReadHello(&test,replacement);
	close(replacement);
	SparkModelResidentdCloseClient(&test.runtime);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
}

static void TestResetWaitsForOwnedRoute(void)
{
	TestSession test;
	TestInitialize(&test);
	test.runtime.routes = &test.route;
	test.runtime.route_capacity = 1u;
	test.route.active = 1u;
	test.route.active_since_ns = 1u;
	test.route.client_generation = 7u;
	test.route.state = SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER;
	test.route.resident_slots_claimed = 1u;
	test.route.submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	test.route.submission.active_sequence_count = 1u;
	test.route.submission.lanes = &test.lane;
	test.lane.request_id = 20u;
	test.lane.request_generation = 1u;
	test.lane.sequence_id = 30u;
	test.slot.active_owner = 1u;
	int peer = TestAdopt(&test);
	assert(test.route.active != 0u && test.route.abandoned != 0u);
	assert(test.slot.active_owner == 1u && test.route.resident_slots_claimed == 1u);
	SparkModelResidentdReportStuckRoutes(&test.runtime);
	assert(test.route.active != 0u && test.slot.active_owner == 1u);
	assert(SparkModelResidentdProgressReset(&test.runtime) == SPARK_STATUS_OK);
	assert(test.reset_calls == 0u && test.runtime.client.output_count == 0u);
	SparkModelResidentIpcHeader submit = {0};
	submit.kind = SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE;
	submit.message_id = 2u;
	assert(SparkModelResidentdProcessMessage(&test.runtime,&submit,sizeof(submit)) == SPARK_STATUS_SCHEMA_ERROR);
	test.route.state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
	assert(SparkModelResidentdFinishRoute(&test.runtime,&test.route) == SPARK_STATUS_OK);
	assert(test.route.active == 0u && test.slot.active_owner == 0u);
	test.reset_status = SPARK_STATUS_BUSY;
	assert(SparkModelResidentdProgressReset(&test.runtime) == SPARK_STATUS_OK);
	assert(test.runtime.client.hello_complete == 0u && test.runtime.client.output_count == 0u);
	test.reset_status = SPARK_STATUS_IO_ERROR;
	assert(SparkModelResidentdProgressReset(&test.runtime) == SPARK_STATUS_IO_ERROR);
	assert(test.runtime.client.pending_client_reset != 0u);
	assert(test.runtime.client.hello_complete == 0u && test.runtime.client.output_count == 0u);
	assert(atomic_load(&test.runtime.failed_status) == SPARK_STATUS_IO_ERROR);
	close(peer);
	SparkModelResidentdCloseClient(&test.runtime);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
}

static void TestFatalProgressExits(void)
{
	TestSession test;
	TestInitialize(&test);
	test.progress_status = SPARK_STATUS_IO_ERROR;
	SparkModelResidentdStop = 0;
	assert(SparkModelResidentdRun(&test.runtime) == SPARK_STATUS_IO_ERROR);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
	TestInitialize(&test);
	test.progress_status = SPARK_STATUS_BUSY;
	SparkModelResidentdStop = 0;
	assert(SparkModelResidentdOpenWakePipe(&test.runtime) == SPARK_STATUS_OK);
	SparkModelResidentdWake(&test.runtime);
	assert(SparkModelResidentdRun(&test.runtime) == SPARK_STATUS_OK);
	close(test.runtime.wake_read_fd);
	close(test.runtime.wake_write_fd);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
	SparkModelResidentdStop = 0;
}

static void TestDisconnectDoesNotRaiseSigpipe(void)
{
	TestSession test;
	int sockets[2];
	uint8_t message = 1u;
	TestInitialize(&test);
	assert(socketpair(AF_UNIX,SOCK_STREAM,0,sockets) == 0);
	assert(SparkModelResidentConfigureSocket(sockets[0]) == SPARK_STATUS_OK);
	test.runtime.client.fd = sockets[0];
	close(sockets[1]);
	assert(SparkModelResidentdQueueRawLocked(&test.runtime,&message,sizeof(message)) == SPARK_STATUS_OK);
	assert(SparkModelResidentdWriteClient(&test.runtime) == SPARK_STATUS_IO_ERROR);
	SparkModelResidentdDetachClient(&test.runtime);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
}

static void TestTcpOptions(void)
{
	int fd = socket(AF_INET,SOCK_STREAM,0);
	assert(fd >= 0);
	assert(SparkModelResidentConfigureTcp(fd) == SPARK_STATUS_OK);
	assert(SparkModelResidentConfigureTcp(-1) == SPARK_STATUS_IO_ERROR);
	close(fd);
}

static void TestCudaStartupFailureNamesStream(void)
{
	for (uint32_t failing=1u; failing<=2u; failing++)
	{
		SparkModelResidentdRuntime runtime;
		FILE *log = tmpfile();
		int saved = dup(STDERR_FILENO);
		char text[1024] = {0};
		assert(log != 0 && saved >= 0);
		memset(&runtime,0,sizeof(runtime));
		runtime.rank_plan.rank_index = 4u;
		runtime.rank_plan.stage_index = 4u;
		TestStreamCalls = 0u;
		TestStreamFailure = failing;
		assert(dup2(fileno(log),STDERR_FILENO) >= 0);
		assert(SparkModelResidentdAllocateCuda(&runtime,SPARK_MODEL_RESIDENTD_MEMORY_MAPPED_HOST) == SPARK_STATUS_INTERNAL_ERROR);
		fflush(stderr);
		assert(dup2(saved,STDERR_FILENO) >= 0);
		close(saved);
		rewind(log);
		assert(fread(text,1,sizeof(text)-1u,log) > 0u);
		fclose(log);
		assert(strstr(text,failing == 1u ? "stream=execution" : "stream=transport") != 0);
		assert(strstr(text,"rank=4 stage=4 cuda_error=2 detail=") != 0);
		assert(TestStreamCalls == failing);
		assert(runtime.transport_stream == 0);
		if ( runtime.execution_stream != 0 )
			assert(SparkGpuStreamDestroy(runtime.execution_stream) == SPARK_GPU_SUCCESS);
	}
	TestStreamFailure = 0u;
}

static void TestFailedRouteSettlesRanSlots(void)
{
	static const uint32_t kinds[3] = { SPARK_MODEL_SERVING_WORK_KIND_PREFILL, SPARK_MODEL_SERVING_WORK_KIND_PREFILL, SPARK_MODEL_SERVING_WORK_KIND_RELEASE };
	static const uint32_t ran[3] = { 1u, 0u, 1u },bound_before[3] = { 0u, 0u, 1u },bound_after[3] = { 1u, 0u, 0u };
	TestSession test;
	uint32_t index;
	for (index=0u; index<3u; index++)
	{
		TestInitialize(&test);
		test.runtime.routes = &test.route;
		test.runtime.route_capacity = 1u;
		test.route.active = 1u;
		test.route.state = SPARK_MODEL_RESIDENTD_ROUTE_FAILED;
		test.route.failure_status = SPARK_STATUS_IO_ERROR;
		test.route.resident_slots_claimed = 1u;
		test.route.driver_completed = ran[index];
		test.route.submission.work_kind = kinds[index];
		test.route.submission.active_sequence_count = 1u;
		test.route.submission.lanes = &test.lane;
		test.lane.request_id = 20u;
		test.lane.request_generation = 1u;
		test.lane.sequence_id = 30u;
		test.slot.active_owner = 1u;
		test.slot.bound = bound_before[index];
		test.slot.request_id = bound_before[index] != 0u ? 20u : 0u;
		test.slot.request_generation = bound_before[index];
		test.slot.sequence_id = bound_before[index] != 0u ? 30u : 0u;
		assert(SparkModelResidentdCloseFailedRouteLocked(&test.runtime,&test.route,SPARK_STATUS_OK) == SPARK_STATUS_OK);
		assert(test.route.active == 0u && test.slot.active_owner == 0u && test.route.resident_slots_claimed == 0u);
		assert(test.slot.bound == bound_after[index]);
		assert(test.slot.request_id == (bound_after[index] != 0u ? 20u : 0u) && test.slot.sequence_id == (bound_after[index] != 0u ? 30u : 0u));
		assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
	}
}

static void TestSetupCommittedRoute(TestSession *test,uint32_t state,uint64_t deadline_ns,uint32_t abandoned)
{
	TestInitialize(test);
	test->runtime.routes = &test->route;
	test->runtime.route_capacity = 1u;
	test->route.slot_index = 0u;
	test->route.active = 1u;
	test->route.state = state;
	test->route.abandoned = abandoned;
	test->route.result_queued = 1u;
	test->route.client_generation = test->runtime.client.generation;
	test->route.submission_id = 55u;
	test->route.submission.submission_id = 55u;
	test->route.submission.deadline_time_ns = deadline_ns;
	test->route.input_packet.sequence_id = 30u;
	test->route.input_packet.token_index = 4u;
	test->route.input_packet.active_sequence_count = 1u;
	test->route.input_packet.bytes_per_sequence = 64u;
	assert(SparkModelResidentdEnqueueCommittedLocked(&test->runtime,&test->route) == SPARK_STATUS_OK);
}

static void TestCancelledAndExpiredRoutesAbortPreparedCache(void)
{
	TestSession test;
	SparkHiddenTransportCompletion completion;
	SparkModelResidentdAdapterBudget budget;
	memset(&completion,0,sizeof(completion));
	completion.status = SPARK_STATUS_OK;
	completion.sequence_id = 30u;
	completion.token_index = 4u;
	completion.active_sequence_count = 1u;
	completion.transfer_bytes = 64u;
	TestSetupCommittedRoute(&test,SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT,1u,0u);
	assert(SparkModelResidentdApplyTransportCompletionLocked(&test.runtime,&completion,1u) == SPARK_STATUS_OK);
	assert(test.route.state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED);
	assert(SparkModelResidentdFinalizeFailedRoute(&test.runtime,&test.route) == SPARK_STATUS_OK);
	assert(test.resolve_calls == 1u && test.last_resolution == SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
	assert(test.route.active == 0u && test.route.committed_fifo_queued == 0u);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
	TestSetupCommittedRoute(&test,SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT,1u,0u);
	test.route.deadline_expired = 1u;
	test.route.deadline_completion_queued = 1u;
	assert(SparkModelResidentdApplyTransportCompletionLocked(&test.runtime,&completion,1u) == SPARK_STATUS_OK);
	assert(test.route.state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED);
	assert(SparkModelResidentdFinalizeFailedRoute(&test.runtime,&test.route) == SPARK_STATUS_OK);
	assert(test.resolve_calls == 1u && test.last_resolution == SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
	assert(test.route.active == 0u && test.route.committed_fifo_queued == 0u);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
	TestSetupCommittedRoute(&test,SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT,1u,0u);
	memset(&budget,0,sizeof(budget));
	budget.allowed = 1u;
	assert(SparkModelResidentdProgressRoute(&test.runtime,&test.route,&budget) == SPARK_STATUS_OK);
	assert(test.resolve_calls == 1u && test.last_resolution == SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
	assert(test.route.active == 0u && test.route.committed_fifo_queued == 0u);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
	TestSetupCommittedRoute(&test,SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER,0u,1u);
	memset(&budget,0,sizeof(budget));
	budget.allowed = 1u;
	assert(SparkModelResidentdProgressRoute(&test.runtime,&test.route,&budget) == SPARK_STATUS_OK);
	assert(test.submit_calls == 0u && test.resolve_calls == 1u && test.last_resolution == SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
	assert(test.route.active == 0u && test.route.committed_fifo_queued == 0u);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
	TestSetupCommittedRoute(&test,SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION,0u,0u);
	test.route.deadline_expired = 1u;
	test.route.deadline_completion_queued = 1u;
	assert(SparkModelResidentdFinishRoute(&test.runtime,&test.route) == SPARK_STATUS_OK);
	assert(test.route.active != 0u && test.route.state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED);
	assert(SparkModelResidentdFinalizeFailedRoute(&test.runtime,&test.route) == SPARK_STATUS_OK);
	assert(test.resolve_calls == 1u && test.last_resolution == SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT);
	assert(test.route.active == 0u && test.route.committed_fifo_queued == 0u);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
}

static int TestDialUnix(const char *socket_path)
{
	struct sockaddr_un addr;
	int fd = socket(AF_UNIX,SOCK_STREAM,0);
	assert(fd >= 0);
	memset(&addr,0,sizeof(addr));
	addr.sun_family = AF_UNIX;
	memcpy(addr.sun_path,socket_path,strlen(socket_path) + 1u);
	assert(connect(fd,(const struct sockaddr *)&addr,sizeof(addr)) == 0);
	return(fd);
}

static void TestRt13UnixSocketAndHandshakeSlots(void)
{
	TestSession test;
	SparkModelResidentIpcHello hello;
	struct stat st;
	char base_dir[] = "/tmp/spark-rt13-XXXXXX";
	char good_dir[128],bad_dir[128],link_dir[128];
	char good_sock[160],bad_sock[160],link_sock[160];
	int stall[4],legit;
	uint8_t eof_byte = 0u;
	assert(mkdtemp(base_dir) != 0);
	assert(snprintf(good_dir,sizeof(good_dir),"%s/good",base_dir) > 0);
	assert(snprintf(bad_dir,sizeof(bad_dir),"%s/bad",base_dir) > 0);
	assert(snprintf(link_dir,sizeof(link_dir),"%s/link",base_dir) > 0);
	assert(mkdir(good_dir,0700) == 0 && chmod(good_dir,0700) == 0);
	assert(mkdir(bad_dir,0700) == 0 && chmod(bad_dir,0777) == 0);
	assert(symlink(good_dir,link_dir) == 0);
	assert(snprintf(good_sock,sizeof(good_sock),"%s/resd.sock",good_dir) > 0);
	assert(snprintf(bad_sock,sizeof(bad_sock),"%s/resd.sock",bad_dir) > 0);
	assert(snprintf(link_sock,sizeof(link_sock),"%s/resd.sock",link_dir) > 0);
	TestInitialize(&test);
	assert(resd_open_unix_listen(&test.runtime,bad_sock) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(chmod(bad_dir,0720) == 0);
	assert(resd_open_unix_listen(&test.runtime,bad_sock) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(chmod(bad_dir,0750) == 0);
	assert(resd_open_unix_listen(&test.runtime,bad_sock) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(resd_open_unix_listen(&test.runtime,link_sock) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(resd_open_unix_listen(&test.runtime,good_sock) == SPARK_STATUS_OK);
	assert(resd_open_wake_pipe(&test.runtime) == SPARK_STATUS_OK);
	assert((fcntl(test.runtime.listen_fd,F_GETFD,0) & FD_CLOEXEC) != 0);
	assert((fcntl(test.runtime.wake_read_fd,F_GETFD,0) & FD_CLOEXEC) != 0);
	assert((fcntl(test.runtime.wake_write_fd,F_GETFD,0) & FD_CLOEXEC) != 0);
	assert(lstat(good_sock,&st) == 0 && S_ISSOCK(st.st_mode));
	assert((st.st_mode & 0777) == 0600);
	test.runtime.control_endpoint_kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX;
	SparkModelResidentdDetachClient(&test.runtime);
	for (uint32_t i=0u; i<3u; i++)
	{
		stall[i] = TestDialUnix(good_sock);
		resd_accept_client(&test.runtime);
	}
	assert(test.runtime.candidate_fd >= 0);
	assert(test.runtime.extra_cand_fds[0] >= 0 && test.runtime.extra_cand_fds[1] >= 0);
	assert(test.runtime.extra_cand_fds[2] == -1 && resd_has_cand_slot(&test.runtime) == 1u);
	assert((fcntl(test.runtime.candidate_fd,F_GETFD,0) & FD_CLOEXEC) != 0);
	assert((fcntl(test.runtime.extra_cand_fds[0],F_GETFD,0) & FD_CLOEXEC) != 0);
	assert((fcntl(test.runtime.extra_cand_fds[1],F_GETFD,0) & FD_CLOEXEC) != 0);
	legit = TestDialUnix(good_sock);
	resd_accept_client(&test.runtime);
	assert(test.runtime.extra_cand_fds[2] >= 0);
	assert(SparkModelResidentIpcInitializeHello(&hello,1u,0u,0u,101u,&test.descriptor) == SPARK_STATUS_OK);
	assert(write(legit,&hello,sizeof(hello)) == (ssize_t)sizeof(hello));
	resd_read_extra_cand(&test.runtime,2u);
	assert(test.runtime.extra_cand_fds[2] == -1 && test.runtime.client.fd >= 0);
	assert(SparkModelResidentdProgressReset(&test.runtime) == SPARK_STATUS_OK);
	TestReadHello(&test,legit);
	stall[3] = TestDialUnix(good_sock);
	resd_accept_client(&test.runtime);
	assert(resd_has_cand_slot(&test.runtime) == 0u);
	resd_expire_cands(&test.runtime,SparkMonotonicNs() + RESD_CAND_TIMEOUT_NS + 1u);
	assert(resd_any_cand_open(&test.runtime) == 0u && resd_has_cand_slot(&test.runtime) == 1u);
	for (uint32_t i=0u; i<4u; i++)
	{
		assert(read(stall[i],&eof_byte,1u) == 0);
		close(stall[i]);
	}
	close(legit);
	SparkModelResidentdCloseClient(&test.runtime);
	close(test.runtime.listen_fd);
	close(test.runtime.wake_read_fd);
	close(test.runtime.wake_write_fd);
	unlink(good_sock);
	unlink(link_dir);
	rmdir(bad_dir);
	rmdir(good_dir);
	rmdir(base_dir);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
}

static void TestRt13ZeroByteFloodAndSafeUnlink(void)
{
	TestSession test;
	SparkModelResidentIpcHello hello;
	SparkModelResidentdConfiguration cfg;
	struct pollfd pfds[16];
	struct stat st;
	char base_dir[] = "/tmp/spark-rt13b-XXXXXX";
	char sock_path[160], reg_path[160];
	int32_t partial_peer, zero_peers[3], legit, reg_fd;
	uint32_t pcount = 0u;
	uint8_t eof_byte = 0u;
	assert(mkdtemp(base_dir) != 0 && chmod(base_dir, 0700) == 0);
	assert(snprintf(sock_path, sizeof(sock_path), "%s/resd.sock", base_dir) > 0);
	assert(snprintf(reg_path, sizeof(reg_path), "%s/not_a_sock", base_dir) > 0);
	TestInitialize(&test);
	assert(resd_open_unix_listen(&test.runtime, sock_path) == SPARK_STATUS_OK);
	assert(resd_open_wake_pipe(&test.runtime) == SPARK_STATUS_OK);
	test.runtime.control_endpoint_kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX;
	SparkModelResidentdDetachClient(&test.runtime);
	assert(SparkModelResidentIpcInitializeHello(&hello, 1u, 0u, 0u, 101u, &test.descriptor) == SPARK_STATUS_OK);
	partial_peer = TestDialUnix(sock_path);
	resd_accept_client(&test.runtime);
	assert(write(partial_peer, &hello, 8u) == 8);
	resd_read_cand_slot(&test.runtime, 0u);
	assert(test.runtime.cand_bytes[0] == 8u);
	for (uint32_t i = 0u; i < 3u; i++) {
		zero_peers[i] = TestDialUnix(sock_path);
		resd_accept_client(&test.runtime);
		test.runtime.cand_since[1u + i] += (uint64_t)i + 1u;
	}
	assert(resd_has_cand_slot(&test.runtime) == 0u && resd_can_accept_cand(&test.runtime) == 1u);
	assert(resd_build_poll_fds(&test.runtime, pfds, 16u, &pcount) == SPARK_STATUS_OK);
	assert((pfds[0].events & POLLIN) != 0);
	legit = TestDialUnix(sock_path);
	resd_accept_client(&test.runtime);
	assert(test.runtime.cand_bytes[0] == 8u && read(zero_peers[0], &eof_byte, 1u) == 0);
	assert(write(legit, &hello, sizeof(hello)) == (ssize_t)sizeof(hello));
	resd_read_cand_slot(&test.runtime, 1u);
	assert(test.runtime.client.fd >= 0);
	assert(SparkModelResidentdProgressReset(&test.runtime) == SPARK_STATUS_OK);
	TestReadHello(&test, legit);
	close(partial_peer);
	for (uint32_t i = 0u; i < 3u; i++) close(zero_peers[i]);
	close(legit);
	reg_fd = open(reg_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
	assert(reg_fd >= 0 && close(reg_fd) == 0);
	memset(&cfg, 0, sizeof(cfg));
	cfg.socket_path = reg_path;
	assert(resd_unlink_stale_unix(cfg.socket_path) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(lstat(reg_path, &st) == 0 && S_ISREG(st.st_mode));
	assert(resd_unlink_stale_unix(sock_path) == SPARK_STATUS_OK);
	assert(lstat(sock_path, &st) != 0);
	unlink(reg_path);
	SparkModelResidentdCloseClient(&test.runtime);
	resd_close_cand_fds(&test.runtime);
	close(test.runtime.listen_fd);
	close(test.runtime.wake_read_fd);
	close(test.runtime.wake_write_fd);
	rmdir(base_dir);
	assert(pthread_mutex_destroy(&test.runtime.mutex) == 0);
}

int main(void)
{
	TestRt13UnixSocketAndHandshakeSlots();
	TestRt13ZeroByteFloodAndSafeUnlink();
	TestCudaStartupFailureNamesStream();
	TestCompetingClientPreservesOwner();
	TestHelloReportsSubmissionFloor();
	TestPartialReplyIsNotReplayed();
	TestResetWaitsForOwnedRoute();
	TestFailedRouteSettlesRanSlots();
	TestCancelledAndExpiredRoutesAbortPreparedCache();
	TestFatalProgressExits();
	TestTcpOptions();
	TestDisconnectDoesNotRaiseSigpipe();
	return(0);
}
