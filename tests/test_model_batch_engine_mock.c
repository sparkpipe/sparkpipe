#include <arpa/inet.h>
#include <assert.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <time.h>

#include "fixtures/model_resident_deployment_fixture.h"
#include "mock_model_resident_client.h"
#include "sparkpipe/spark_speculation_frame.h"
#include "sparkpipe/spark_model_batch_engine.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_model_resident_deployment.h"

#ifndef TEST_MODEL_SERVING_ADAPTER_PATH
#define TEST_MODEL_SERVING_ADAPTER_PATH ""
#endif
#ifndef TEST_MODEL_RESIDENT_TRANSPORT_PATH
#define TEST_MODEL_RESIDENT_TRANSPORT_PATH ""
#endif
#ifndef TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_PATH
#define TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_PATH ""
#endif
#ifndef TEST_MODEL_SERVING_SPECULATIVE_INLINE_PATH
#define TEST_MODEL_SERVING_SPECULATIVE_INLINE_PATH ""
#endif
#ifndef TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_PATH
#define TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_PATH ""
#endif
#ifndef TEST_MODEL_SERVING_SPECULATIVE_VERIFY_PATH
#define TEST_MODEL_SERVING_SPECULATIVE_VERIFY_PATH ""
#endif
#ifndef TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_PATH
#define TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_PATH ""
#endif

#define TEST_RANKS 3u
#define TEST_MAX_REQUESTS 8u

static uint32_t test_failures;
static uint32_t test_checks;

#define CHECK(cond, name) do { \
		test_checks++; \
		if ( !(cond) ) { \
			test_failures++; \
			fprintf(stderr,"FAIL %s:%d %s\n",__FILE__,__LINE__,name); \
		} \
	} while (0)

typedef struct TestBatchState
{
	uint32_t token_events[TEST_MAX_REQUESTS + 1u];
	uint32_t completed_events[TEST_MAX_REQUESTS + 1u];
	uint32_t error_events[TEST_MAX_REQUESTS + 1u];
	uint32_t cancelled_events[TEST_MAX_REQUESTS + 1u];
	uint32_t total_terminals;
	uint32_t cached_tokens[TEST_MAX_REQUESTS + 1u];
	uint32_t matched_tokens[TEST_MAX_REQUESTS + 1u];
	uint64_t restore_wait_ns[TEST_MAX_REQUESTS + 1u];
	uint64_t background_wait_ns[TEST_MAX_REQUESTS + 1u];
	uint32_t stale_recomputes[TEST_MAX_REQUESTS + 1u];
	uint64_t accepted_ns[TEST_MAX_REQUESTS + 1u];
	uint64_t first_dispatch_ns[TEST_MAX_REQUESTS + 1u];
	uint64_t first_token_ns[TEST_MAX_REQUESTS + 1u];
	uint32_t token_event_order;
	uint32_t first_token_order[TEST_MAX_REQUESTS + 1u];
	uint32_t second_token_order[TEST_MAX_REQUESTS + 1u];
	uint32_t logprob_matches[TEST_MAX_REQUESTS + 1u];
	uint32_t logprob_events[TEST_MAX_REQUESTS + 1u];
	uint32_t token_ids[TEST_MAX_REQUESTS + 1u][128];
} TestBatchState;

static void TestBatchEvent(void *context, const SparkModelBatchEvent *event)
{
	TestBatchState *s = (TestBatchState *)context;
	uint64_t id = event->request_id;
	if ( id > TEST_MAX_REQUESTS )
		return;
	if ( event->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_ACCEPTED )
		s->accepted_ns[id] = event->monotonic_ns;
	if ( event->kind == SPARK_MODEL_BATCH_EVENT_TOKEN )
	{
		s->token_event_order++;
		if ( s->token_events[id] == 0u )
			s->first_token_order[id] = s->token_event_order;
		if ( s->token_events[id] == 1u )
			s->second_token_order[id] = s->token_event_order;
		if ( s->token_events[id] < 128u )
			s->token_ids[id][s->token_events[id]] = event->token_id;
		if ( s->token_events[id]++ == 0u )
			s->first_token_ns[id] = event->monotonic_ns;
		s->cached_tokens[id] = event->cached_prompt_token_count;
		s->first_dispatch_ns[id] = event->first_dispatch_ns;
		if ( event->logprob_count != 0u )
			s->logprob_events[id]++;
		if ( event->logprob_count == 3u && event->logprobs[0].token == event->token_id && event->logprobs[0].logprob == -0.25f &&
			event->logprobs[1].token == 1001u && event->logprobs[1].logprob == -0.5f && event->logprobs[2].token == 1002u )
			s->logprob_matches[id]++;
	}
	s->stale_recomputes[id] = event->stale_prefix_recompute_count;
	s->matched_tokens[id] = event->matched_prompt_token_count;
	s->restore_wait_ns[id] = event->restore_wait_ns;
	s->background_wait_ns[id] = event->background_wait_ns;
	if ( event->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED )
	{
		s->completed_events[id]++;
		s->total_terminals++;
	}
	if ( event->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED )
		s->cancelled_events[id]++;
	if ( event->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED ||
	     event->kind == SPARK_MODEL_BATCH_EVENT_ERROR )
	{
		s->error_events[id]++;
		s->total_terminals++;
	}
}

static const char *const TestTransportHosts[TEST_RANKS] =
{
	"mock-stage-a","mock-stage-b","mock-stage-c"
};

static void TestWriteDeployment(const char *path, const char *runtime_root, const char *adapter_path)
{
	TestModelResidentDeploymentFixture fixture;
	const char *runtime_roots[TEST_RANKS];
	uint32_t stage_indices[TEST_RANKS];
	SparkModelResidentEndpoint endpoints[TEST_RANKS];
	uint32_t rank;
	for (rank=0u; rank<TEST_RANKS; rank++)
	{
		runtime_roots[rank] = runtime_root;
		stage_indices[rank] = rank;
		memset(&endpoints[rank],0,sizeof(endpoints[rank]));
		endpoints[rank].abi_version = SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION;
		endpoints[rank].descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
		endpoints[rank].kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP;
		endpoints[rank].tcp_host = TestTransportHosts[rank];
		endpoints[rank].tcp_port = (uint32_t)(59100u + rank);
	}
	memset(&fixture,0,sizeof(fixture));
	fixture.adapter_shared_object_path = adapter_path;
	fixture.driver_shared_object_path = adapter_path;
	fixture.driver_program_name = "resident_decode";
	fixture.transport_shared_object_path = TEST_MODEL_RESIDENT_TRANSPORT_PATH;
	fixture.transport_mode = "host-rdma";
	fixture.node_target = "test.model.serving.target";
	fixture.adapter_configuration_path = "tests/fixtures/model_serving_adapter_config.json";
	fixture.runtime_roots = runtime_roots;
	fixture.transport_hosts = TestTransportHosts;
	fixture.stage_indices = stage_indices;
	fixture.control_endpoints = endpoints;
	fixture.runtime_limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	fixture.runtime_limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	fixture.runtime_limits.max_inflight_submission_count = 4u;
	fixture.runtime_limits.max_active_sequence_count = 8u;
	fixture.runtime_limits.max_input_row_count = 256u;
	fixture.runtime_limits.resident_sequence_capacity = 32u;
	fixture.runtime_limits.kv_logical_page_capacity = 256u;
	fixture.runtime_limits.kv_physical_page_capacity = 256u;
	fixture.runtime_limits.output_vocabulary = TEST_MODEL_RESIDENT_OUTPUT_VOCABULARY;
	fixture.control_port_base = 59200u;
	fixture.node_count = TEST_RANKS;
	fixture.coordinator_rank_index = 0u;
	assert(TestModelResidentDeploymentWrite(path,&fixture) == 0);
}

static uint32_t TestKeepPrefixIndex;
static uint32_t TestDraftsDisabled;
static const char *TestPeerPrefixIndex;

static const char *TestPrefixIndexPath(void)
{
	static char path[1024];
	char directory[900];
	if ( path[0] == '\0' )
	{
		assert(getcwd(directory,sizeof(directory)) != 0);
		(void)snprintf(path,sizeof(path),"%s/build/engine-mock-%d",directory,(int)getpid());
		(void)mkdir(path,0700);
		(void)snprintf(path,sizeof(path),"%s/build/engine-mock-%d/prefix_index.spi",directory,(int)getpid());
	}
	return(path);
}

static void TestConfigure(SparkModelBatchEngineConfiguration *configuration,const SparkModelResidentDeployment *deployment,TestBatchState *state,const char *runtime_root,uint32_t prefill_rows,uint32_t request_capacity,uint32_t flags)
{
	memset(configuration,0,sizeof(*configuration));
	configuration->abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	configuration->descriptor_bytes = sizeof(*configuration);
	configuration->flags = flags;
	configuration->connect_timeout_ms = 1000u;
	configuration->request_capacity = request_capacity;
	configuration->max_context_tokens = 256u;
	configuration->max_prefill_rows_per_submission = prefill_rows;
	configuration->maximum_messages_per_rank_per_progress = 8u;
	configuration->inflight_budget_ns = SPARK_MODEL_BATCH_ENGINE_DEFAULT_INFLIGHT_BUDGET_NS;
	configuration->deployment = deployment;
	configuration->runtime_root = runtime_root;
	configuration->prefix_index_path = TestPrefixIndexPath();
	if ( TestKeepPrefixIndex == 0u )
		(void)unlink(configuration->prefix_index_path);
	if ( TestPeerPrefixIndex != 0 )
	{
		configuration->peer_prefix_index_paths = &TestPeerPrefixIndex;
		configuration->peer_prefix_index_count = 1u;
	}
	configuration->event_function = TestBatchEvent;
	configuration->event_context = state;
}

static SparkModelBatchEngine *TestConnectFlags(const SparkModelResidentDeployment *deployment,TestBatchState *state,const char *runtime_root,uint32_t prefill_rows,uint32_t request_capacity,uint32_t flags)
{
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchEngine *engine;
	SparkStatus status;
	TestConfigure(&configuration,deployment,state,runtime_root,prefill_rows,request_capacity,flags);
	engine = 0;
	status = SparkModelBatchEngineConnect(&configuration,&engine);
	CHECK(status == SPARK_STATUS_OK, "batch engine connect");
	return(engine);
}

static SparkModelBatchEngine *TestConnectRows(const SparkModelResidentDeployment *deployment,TestBatchState *state,const char *runtime_root,uint32_t prefill_rows)
{
	return(TestConnectFlags(deployment,state,runtime_root,prefill_rows,8u,0u));
}

static SparkModelBatchEngine *TestConnect(const SparkModelResidentDeployment *deployment,TestBatchState *state,const char *runtime_root)
{
	return(TestConnectRows(deployment,state,runtime_root,4u));
}

static SparkStatus TestSubmitPriority(SparkModelBatchEngine *engine,uint64_t request_id,uint64_t sequence_id,uint32_t budget,const uint32_t *prompt,uint32_t prompt_count,uint32_t priority,SparkModelBatchRequestHandle *handle)
{
	SparkModelBatchSubmitRequest request;
	memset(&request,0,sizeof(request));
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = priority;
	request.top_p = 1.0f;
	request.request_id = request_id;
	request.sequence_id = sequence_id;
	request.prompt_token_ids = prompt;
	request.prompt_token_count = prompt_count;
	request.output_token_budget = budget;
	request.drafts_disabled = TestDraftsDisabled;
	*handle = 0;
	return(SparkModelBatchEngineSubmit(engine,&request,handle));
}

static SparkStatus TestSubmitPromptStatus(SparkModelBatchEngine *engine,uint64_t request_id,uint64_t sequence_id,uint32_t budget,const uint32_t *prompt,uint32_t prompt_count)
{
	SparkModelBatchRequestHandle handle;
	return(TestSubmitPriority(engine,request_id,sequence_id,budget,prompt,prompt_count,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handle));
}

static void TestSubmitPrompt(SparkModelBatchEngine *engine, uint64_t request_id, uint64_t sequence_id, uint32_t budget,const uint32_t *prompt,uint32_t prompt_count)
{
	CHECK(TestSubmitPromptStatus(engine,request_id,sequence_id,budget,prompt,prompt_count) == SPARK_STATUS_OK, "submit request");
}

static void TestSubmit(SparkModelBatchEngine *engine, uint64_t request_id, uint64_t sequence_id, uint32_t budget)
{
	static const uint32_t prompt[4] = {11u,12u,13u,14u};
	TestSubmitPrompt(engine,request_id,sequence_id,budget,prompt,4u);
}

static void TestPause(SparkModelBatchEngine *engine)
{
	SparkModelResidentClientPollDescriptor descriptors[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS];
	struct pollfd fds[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS];
	uint32_t count = 0u,index;
	if ( SparkModelBatchEngineGetPollDescriptors(engine,descriptors,SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS,&count) != SPARK_STATUS_OK )
		count = 0u;
	for (index=0u; index<count; index++)
	{
		fds[index].fd = descriptors[index].fd;
		fds[index].events = (short)(((descriptors[index].events & SPARK_MODEL_RESIDENT_CLIENT_POLL_READ) != 0u ? POLLIN : 0) |
			((descriptors[index].events & SPARK_MODEL_RESIDENT_CLIENT_POLL_WRITE) != 0u ? POLLOUT : 0));
		fds[index].revents = 0;
	}
	(void)poll(fds,count,1);
}

static void TestDrive(SparkModelBatchEngine *engine, uint32_t steps)
{
	uint32_t step;
	for (step=0u; step<steps; step++)
	{
		(void)SparkModelBatchEngineProgress(engine, 8u);
		(void)MockResidentClientDriveAll();
		TestPause(engine);
	}
}

static void TestDriveUntilTerminal(SparkModelBatchEngine *engine, TestBatchState *state, uint32_t terminals, uint32_t max_steps)
{
	uint32_t step;
	for (step=0u; step<max_steps && state->total_terminals < terminals; step++)
	{
		(void)SparkModelBatchEngineProgress(engine, 8u);
		(void)MockResidentClientDriveAll();
		TestPause(engine);
	}
}

static void TestScenarioSubmissionFloor(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	uint64_t lowest;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetSubmissionFloor(1u,1000737u);
	TestSubmit(engine,1u,900u,2u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	lowest = MockResidentClientTakeLowestSubmissionId();
	CHECK(state.completed_events[1] == 1u && lowest > 1000737u && lowest != UINT64_MAX,
		"submission floor: an engine numbers every submission above the highest id a rank reports, as after another client used the rank");
	MockResidentClientSetSubmissionFloor(2u,5000000u);
	TestSubmit(engine,2u,901u,2u);
	TestDriveUntilTerminal(engine,&state,2u,400u);
	lowest = MockResidentClientTakeLowestSubmissionId();
	CHECK(state.completed_events[2] == 1u && lowest > 5000000u && lowest != UINT64_MAX,
		"submission floor: a rank that reports a higher id inside the session lifts the numbering at once");
	MockResidentClientSetSubmissionFloor(1u,10u);
	MockResidentClientSetSubmissionFloor(2u,10u);
	TestSubmit(engine,3u,902u,2u);
	TestDriveUntilTerminal(engine,&state,3u,400u);
	lowest = MockResidentClientTakeLowestSubmissionId();
	CHECK(state.completed_events[3] == 1u && lowest > 5000000u && lowest != UINT64_MAX && SparkModelBatchEnginePeekSubmissionId(engine) > 5000000u,
		"submission floor: lower floors never pull the numbering back");
	MockResidentClientSetSubmissionFloor(0u,9000000u);
	SparkModelBatchEngineSeedSubmissionId(engine,1000000u);
	CHECK(SparkModelBatchEnginePeekSubmissionId(engine) == 9000000u,
		"submission floor: seeding the numbering below a rank's floor lands on the floor, so the caller's log names the id that will be used");
	SparkModelBatchEngineSeedSubmissionId(engine,9500000u);
	CHECK(SparkModelBatchEnginePeekSubmissionId(engine) == 9500000u,"submission floor: a seed above every floor is taken as given");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioHappyPath(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	TestSubmit(engine,1u,500u,2u);
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK( state.token_events[1] != 0u,
		"happy: the request produced tokens through the full stack");
	CHECK( state.completed_events[1] == 1u && state.error_events[1] == 0u,
		"happy: the request completed cleanly");
	CHECK( SparkModelBatchEngineFreeSlotTokenWords(engine) == 0u,
		"happy: a finished request leaves no prompt or generated tokens and no lookup chain in its slot");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioDeploymentPositionLimit(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t prompt[4] = {11u,12u,13u,14u};
	SparkModelResidentDeployment limited;
	TestBatchState state;
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	limited = *deployment;
	limited.max_sequence_positions = 8u;
	engine = TestConnect(&limited,&state,runtime_root);
	if ( engine == 0 )
		return;
	CHECK(TestSubmitPromptStatus(engine,2u,502u,5u,prompt,4u) == SPARK_STATUS_CAPACITY_EXCEEDED,"positions: a budget past the deployment's positions is refused at admission");
	CHECK(TestSubmitPromptStatus(engine,3u,503u,4u,prompt,4u) == SPARK_STATUS_OK,"positions: a budget ending at the deployment's positions is admitted");
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	CHECK(state.completed_events[3] == 1u && state.error_events[3] == 0u && state.token_events[3] == 4u,"positions: the admitted request completes with its whole budget");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRankDiesMidDecode(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	uint32_t step,tokens_before;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	TestSubmit(engine,1u,500u,4u);
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	for (step=0u; step<400u && state.token_events[1] == 0u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine, 8u);
		(void)MockResidentClientDriveAll();
		usleep(1000);
	}
	CHECK( state.token_events[1] != 0u, "chaos: prefill produced a token before the kill");
	tokens_before = state.token_events[1];
	MockResidentClientDisconnect(1u);
	TestDriveUntilTerminal(engine,&state,1u,2000u);
	CHECK( state.completed_events[1] == 0u && state.error_events[1] == 1u,
		"disconnect: started stream fails exactly once");
	CHECK( state.token_events[1] == tokens_before,
		"disconnect: emitted tokens are never replayed");
	{
		SparkModelBatchEngineView view;
		CHECK( SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK &&
			view.inflight_submission_count == 0u &&
			view.pipeline.active_transaction_count == 0u,
			"disconnect: old submissions and transactions retire before reuse");
	}
	TestSubmit(engine,2u,501u,2u);
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK( state.completed_events[2] == 1u && state.error_events[2] == 0u,
		"chaos: a fresh request completes after the recovery");
	SparkModelBatchEngineDestroy(engine);
}

static uint32_t TestWaitLane(SparkModelBatchEngine *engine,uint64_t request_id,uint64_t position,SparkModelServingLane *lane)
{
	for (uint32_t step = 0u; step < 2000u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		if ( MockResidentClientLastLane(0u,lane) != 0u &&
		     lane->request_id == request_id && lane->sequence_position == position )
			return(1u);
		(void)MockResidentClientDriveAll();
		usleep(1000);
	}
	return(0u);
}

static void TestScenarioCachedPrefixSessionReset(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t prompt[8] = {11u,12u,13u,14u,15u,16u,17u,18u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane canonical = {0},cached = {0},rebuilt = {0};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,1u,500u,1u);
	CHECK(TestWaitLane(engine,1u,0u,&canonical) != 0u &&
		canonical.cache_publish_token_count == 4u,
		"prefix reset: capture canonical first block identity");
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u,"prefix reset: warm request completes");
	TestSubmitPrompt(engine,2u,501u,1u,prompt,8u);
	CHECK(TestWaitLane(engine,2u,4u,&cached) != 0u &&
		cached.cache_prefix_token_count == 4u &&
		(cached.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u,
		"prefix reset: next request actually uses cached prefix");
	CHECK(state.token_events[2] == 0u,"prefix reset: session dies before emitted token");
	MockResidentClientDisconnect(1u);
	CHECK(TestWaitLane(engine,2u,4u,&rebuilt) != 0u &&
		rebuilt.cache_prefix_token_count == 4u && (rebuilt.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u,
		"prefix reset: the kept prefix index sends the first block as a prefix after the session change");
	CHECK(memcmp(&canonical.cache_publish_identity,&rebuilt.cache_prefix_identity,
		sizeof(canonical.cache_publish_identity)) == 0,
		"prefix reset: the kept prefix identity equals the canonical prompt digest");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.error_events[2] == 0u &&
		state.token_events[2] == 1u,"prefix reset: recovered request completes exactly once");
	SparkModelBatchEngineDestroy(engine);
}

static void TestCacheState(SparkModelBatchEngine *engine,const uint32_t *prompt,const SparkModelServingCacheIdentity *identity)
{
	static const uint32_t unknown[8] = {91u,92u,93u,94u,95u,96u,97u,98u};
	SparkModelServingCacheProbe whole = {4u,4u,4u,4u,4u},parked = {4u,0u,4u,0u,0u};
	SparkModelBatchCacheState found;
	uint32_t rank,asked = 0u;
	for (rank=0u; rank<TEST_RANKS; rank++)
		MockResidentClientSetCacheProbe(rank,rank == 1u ? &parked : &whole,0u);
	CHECK(SparkModelBatchEngineCacheStateBegin(engine,unknown,8u,0,&found) == SPARK_STATUS_OK && found.matched_token_count == 0u && found.rank_count == 0u &&
		found.prompt_token_count == 8u,"cache state: a prompt the index does not know is answered at once, with nothing matched and no rank asked");
	CHECK(SparkModelBatchEngineCacheStateBegin(engine,prompt,8u,0,&found) == SPARK_STATUS_PENDING && found.matched_token_count == 4u && found.resume_token_count == 4u &&
		found.probed_token_count == 4u && found.rank_count == TEST_RANKS && memcmp(&found.identity,identity,sizeof(found.identity)) == 0,
		"cache state: a known prompt reports the index's match and resume point and asks every rank about that prefix by its identity");
	for (rank=0u; rank<TEST_RANKS; rank++)
		asked += MockResidentClientCalls(rank,MOCK_CALL_CACHE_PROBE);
	CHECK(asked == TEST_RANKS,"cache state: each rank is asked once");
	CHECK(SparkModelBatchEngineCacheStateBegin(engine,prompt,8u,0,&found) == SPARK_STATUS_BUSY,"cache state: a second question waits for the first");
	CHECK(SparkModelBatchEngineCacheStatePoll(engine,&found) == SPARK_STATUS_OK && found.reported_rank_count == TEST_RANKS && found.held_token_count == 4u &&
		found.resident_token_count == 0u && found.saved_token_count == 4u && found.state_token_count == 0u && found.read_token_count == 0u &&
		found.failed_rank_count == 0u,
		"cache state: the answer is the least any rank holds, has resident, has saved, can resume from and has had read");
	MockResidentClientSetCacheProbeStatus(0u,SPARK_STATUS_UNSUPPORTED);
	CHECK(SparkModelBatchEngineCacheStateBegin(engine,0,4u,identity,&found) == SPARK_STATUS_PENDING &&
		SparkModelBatchEngineCacheStatePoll(engine,&found) == SPARK_STATUS_OK && found.reported_rank_count == TEST_RANKS && found.failed_rank_count == 1u &&
		found.held_token_count == 0u && found.saved_token_count == 0u,
		"cache state: a rank that could not answer is counted as failed, and what it cannot vouch for reads as nothing");
	MockResidentClientSetCacheProbeStatus(0u,SPARK_STATUS_OK);
	MockResidentClientSetCacheProbe(2u,&whole,1u);
	CHECK(SparkModelBatchEngineCacheStateBegin(engine,0,4u,identity,&found) == SPARK_STATUS_PENDING && found.prompt_token_count == 0u && found.probed_token_count == 4u,
		"cache state: a prefix can be asked about by its identity alone");
	CHECK(SparkModelBatchEngineCacheStatePoll(engine,&found) == SPARK_STATUS_PENDING && found.reported_rank_count == TEST_RANKS - 1u,
		"cache state: a rank that has not answered leaves the state pending, with the ranks that did counted");
	SparkModelBatchEngineCacheStateEnd(engine);
	CHECK(SparkModelBatchEngineCacheStatePoll(engine,&found) == SPARK_STATUS_NOT_FOUND,"cache state: an ended question is forgotten");
	CHECK(SparkModelBatchEngineCacheStateBegin(engine,0,0u,identity,&found) == SPARK_STATUS_INVALID_ARGUMENT &&
		SparkModelBatchEngineCacheStateBegin(engine,prompt,8u,identity,&found) == SPARK_STATUS_INVALID_ARGUMENT,"cache state: a question names token ids or an identity, not both");
}

static void TestScenarioWaitBehindBackgroundWave(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment one = *deployment;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchRequestHandle handle;
	struct timespec start,now;
	uint64_t elapsed_ns;
	uint32_t background[16],interactive[4] = {801u,802u,803u,804u},index;
	for (index=0u; index<16u; index++)
		background[index] = 700u + index;
	one.runtime_limits.max_inflight_submission_count = 1u;
	MockResidentClientReset();
	engine = TestConnectRows(&one,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetPrefillDelay(150000u);
	CHECK(TestSubmitPriority(engine,1u,760u,1u,background,16u,SPARK_MODEL_BATCH_PRIORITY_BACKGROUND,&handle) == SPARK_STATUS_OK,"background wave: the background request is admitted");
	(void)SparkModelBatchEngineProgress(engine,8u);
	usleep(5000);
	clock_gettime(CLOCK_MONOTONIC,&start);
	CHECK(TestSubmitPriority(engine,2u,761u,1u,interactive,4u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handle) == SPARK_STATUS_OK,"background wave: an interactive request arrives during the wave");
	TestDriveUntilTerminal(engine,&state,2u,40000u);
	clock_gettime(CLOCK_MONOTONIC,&now);
	elapsed_ns = (uint64_t)(now.tv_sec - start.tv_sec) * UINT64_C(1000000000) + (uint64_t)now.tv_nsec - (uint64_t)start.tv_nsec;
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u,"background wave: both requests complete");
	CHECK(state.background_wait_ns[2] >= UINT64_C(10000000) && state.background_wait_ns[2] <= elapsed_ns && state.background_wait_ns[1] == 0u,
		"background wave: an interactive request that could not be dispatched until a background wave returned reports that wait, which is no longer than the request took, and the background request reports none");
	MockResidentClientSetPrefillDelay(0u);
	SparkModelBatchEngineDestroy(engine);
	memset(&state,0,sizeof(state));
	one.runtime_limits.max_inflight_submission_count = 2u;
	MockResidentClientReset();
	engine = TestConnectRows(&one,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetSerial(1u);
	MockResidentClientSetPrefillDelay(150000u);
	CHECK(TestSubmitPriority(engine,1u,762u,1u,background,16u,SPARK_MODEL_BATCH_PRIORITY_BACKGROUND,&handle) == SPARK_STATUS_OK,"background wave at the ranks: the background request is admitted");
	(void)SparkModelBatchEngineProgress(engine,8u);
	usleep(5000);
	clock_gettime(CLOCK_MONOTONIC,&start);
	CHECK(TestSubmitPriority(engine,2u,763u,1u,interactive,4u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handle) == SPARK_STATUS_OK,"background wave at the ranks: an interactive request arrives during the wave");
	TestDriveUntilTerminal(engine,&state,2u,40000u);
	clock_gettime(CLOCK_MONOTONIC,&now);
	elapsed_ns = (uint64_t)(now.tv_sec - start.tv_sec) * UINT64_C(1000000000) + (uint64_t)now.tv_nsec - (uint64_t)start.tv_nsec;
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u,"background wave at the ranks: both requests complete");
	CHECK(state.background_wait_ns[2] >= UINT64_C(100000000) && state.background_wait_ns[2] <= elapsed_ns && elapsed_ns - state.background_wait_ns[2] >= UINT64_C(300000000) &&
		state.background_wait_ns[1] == 0u,
		"background wave at the ranks: an interactive request dispatched while background waves were still running, on ranks that serve one wave at a time, reports the time until those waves returned and none of its own waves' time, and the background request reports none");
	MockResidentClientSetPrefillDelay(0u);
	MockResidentClientSetSerial(0u);
	SparkModelBatchEngineDestroy(engine);
	memset(&state,0,sizeof(state));
	MockResidentClientReset();
	engine = TestConnectRows(&one,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetPrefillDelay(150000u);
	CHECK(TestSubmitPriority(engine,1u,764u,1u,background,16u,SPARK_MODEL_BATCH_PRIORITY_BACKGROUND,&handle) == SPARK_STATUS_OK,"background wave beside it: the background request is admitted");
	(void)SparkModelBatchEngineProgress(engine,8u);
	usleep(5000);
	CHECK(TestSubmitPriority(engine,2u,765u,1u,interactive,4u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handle) == SPARK_STATUS_OK,"background wave beside it: an interactive request arrives during the wave");
	TestDriveUntilTerminal(engine,&state,2u,40000u);
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u,"background wave beside it: both requests complete");
	CHECK(state.background_wait_ns[2] <= UINT64_C(50000000) && state.background_wait_ns[1] == 0u,
		"background wave beside it: on ranks that serve the two waves side by side, a request whose waves took no longer than the ranks' own work on them reports no wait behind the background wave");
	MockResidentClientSetPrefillDelay(0u);
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioPrefixIndexSurvivesRestart(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t prompt[8] = {11u,12u,13u,14u,15u,16u,17u,18u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	SparkModelServingLane canonical = {0},restored = {0};
	struct stat info;
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,1u,500u,1u);
	CHECK(TestWaitLane(engine,1u,0u,&canonical) != 0u && canonical.cache_publish_token_count == 4u,"index restart: the first engine publishes the first block");
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u,"index restart: the first engine completes the warm request");
	CHECK(SparkModelBatchEngineDestroy(engine) == SPARK_STATUS_OK,"index restart: the first engine is destroyed");
	CHECK(stat(TestPrefixIndexPath(),&info) == 0 && info.st_size > 0,"index restart: destroy wrote the prefix index file");
	memset(&state,0,sizeof(state));
	MockResidentClientReset();
	TestKeepPrefixIndex = 1u;
	engine = TestConnect(deployment,&state,runtime_root);
	TestKeepPrefixIndex = 0u;
	if ( engine == 0 )
		return;
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.prefix_index_loaded_record_count == 1u && view.prefix_index_refused_count == 0u,"index restart: the second engine loads one record");
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,2u,501u,1u,prompt,8u);
	CHECK(TestWaitLane(engine,2u,4u,&restored) != 0u && restored.cache_prefix_token_count == 4u &&
		(restored.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u &&
		memcmp(&canonical.cache_publish_identity,&restored.cache_prefix_identity,sizeof(canonical.cache_publish_identity)) == 0,
		"index restart: the restarted engine sends the saved block as a prefix lane");
	{
		uint32_t rank,hints = 0u;
		for (rank=0u; rank<TEST_RANKS; rank++)
			hints += MockResidentClientCalls(rank,MOCK_CALL_CACHE_HINT) == 1u ? 1u : 0u;
		CHECK(hints == TEST_RANKS,"index restart: the engine hints the queued prefix to every rank once so restores start before dispatch");
	}
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.cached_tokens[2] == 4u,"index restart: the request completes with four cached prompt tokens");
	CHECK(state.matched_tokens[2] == 4u && state.restore_wait_ns[2] == 0u && state.background_wait_ns[2] == 0u,
		"index restart: the request's events carry the tokens the index matched, and no restore or background wait when there was none");
	TestCacheState(engine,prompt,&canonical.cache_publish_identity);
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioPeerPrefixIndex(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t prompt[8] = {11u,12u,13u,14u,15u,16u,17u,18u};
	static char peer[512];
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	SparkModelServingLane canonical = {0},imported = {0};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,1u,600u,1u);
	CHECK(TestWaitLane(engine,1u,0u,&canonical) != 0u && canonical.cache_publish_token_count == 4u,"peer index: the peer engine publishes the first block");
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(SparkModelBatchEngineDestroy(engine) == SPARK_STATUS_OK,"peer index: the peer engine is destroyed and saves its index");
	(void)snprintf(peer,sizeof(peer),"%s.peer",TestPrefixIndexPath());
	CHECK(rename(TestPrefixIndexPath(),peer) == 0,"peer index: the peer's index file moves to its own path");
	memset(&state,0,sizeof(state));
	MockResidentClientReset();
	{
		SparkModelBatchEngineConfiguration configuration;
		TestPeerPrefixIndex = TestPrefixIndexPath();
		TestConfigure(&configuration,deployment,&state,runtime_root,4u,8u,0u);
		engine = 0;
		CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_INVALID_ARGUMENT && engine == 0,"peer index: an engine refuses its own index as a peer");
	}
	TestPeerPrefixIndex = peer;
	engine = TestConnect(deployment,&state,runtime_root);
	TestPeerPrefixIndex = 0;
	if ( engine == 0 )
		return;
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.prefix_index_loaded_record_count == 0u,"peer index: the engine's own index is empty");
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,2u,601u,1u,prompt,8u);
	CHECK(TestWaitLane(engine,2u,4u,&imported) != 0u && SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK &&
		view.peer_prefix_imported_record_count == 1u && view.peer_prefix_import_count == 1u,"peer index: the engine imports the peer's committed block before it schedules the prompt");
	CHECK(imported.cache_prefix_token_count == 4u &&
		(imported.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u &&
		memcmp(&canonical.cache_publish_identity,&imported.cache_prefix_identity,sizeof(canonical.cache_publish_identity)) == 0,
		"peer index: the engine sends the peer's block as a prefix lane, for the shared KV window to serve");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.cached_tokens[2] == 4u,"peer index: the request completes with four cached prompt tokens");
	SparkModelBatchEngineDestroy(engine);
	(void)unlink(peer);
}

static void TestScenarioPrefixIndexRemovesStaleTemporaries(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	char stale[4200],live[4200];
	FILE *file;
	pid_t child = fork();
	if ( child == 0 )
		_exit(0);
	CHECK(child > 0 && waitpid(child,0,0) == child,"index temporaries: a finished writer process exists");
	(void)snprintf(stale,sizeof(stale),"%s.tmp-%d",TestPrefixIndexPath(),(int)child);
	(void)snprintf(live,sizeof(live),"%s.tmp-%d",TestPrefixIndexPath(),(int)getppid());
	file = fopen(stale,"w");
	CHECK(file != 0 && fputs("partial",file) >= 0 && fclose(file) == 0,"index temporaries: a dead writer's temporary is written");
	file = fopen(live,"w");
	CHECK(file != 0 && fputs("partial",file) >= 0 && fclose(file) == 0,"index temporaries: a live writer's temporary is written");
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	CHECK(access(stale,F_OK) != 0 && access(live,F_OK) == 0,"index temporaries: start removes a dead writer's temporary and keeps a live writer's");
	SparkModelBatchEngineDestroy(engine);
	(void)unlink(live);
}

static void TestScenarioPrefixIndexRefusesCorruptFile(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	SparkModelServingLane lane = {0};
	uint8_t byte = 0u;
	FILE *file;
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,1u,500u,1u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	SparkModelBatchEngineDestroy(engine);
	file = fopen(TestPrefixIndexPath(),"r+b");
	CHECK(file != 0,"index corrupt: the index file exists");
	if ( file == 0 )
		return;
	CHECK(fseek(file,-1L,SEEK_END) == 0 && fread(&byte,1u,1u,file) == 1u,"index corrupt: read the last record byte");
	byte ^= 0x5au;
	CHECK(fseek(file,-1L,SEEK_END) == 0 && fwrite(&byte,1u,1u,file) == 1u,"index corrupt: flip the last record byte");
	fclose(file);
	memset(&state,0,sizeof(state));
	MockResidentClientReset();
	TestKeepPrefixIndex = 1u;
	engine = TestConnect(deployment,&state,runtime_root);
	TestKeepPrefixIndex = 0u;
	if ( engine == 0 )
		return;
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.prefix_index_refused_count == 1u && view.prefix_index_loaded_record_count == 0u,"index corrupt: the digest mismatch refuses the file");
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,2u,501u,1u);
	CHECK(TestWaitLane(engine,2u,0u,&lane) != 0u && (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) == 0u,"index corrupt: no prefix lane comes from a refused file");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u,"index corrupt: the request completes");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioStatusReport(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingAdapterSnapshot snapshot;
	SparkModelResidentStatusReport report;
	uint32_t step;
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	(void)SparkModelBatchEngineProgress(engine,1u);
	CHECK(MockResidentClientCalls(TEST_RANKS - 1u,MOCK_CALL_STATUS_REQUEST) == 0u,"status: no status request before the first interval");
	CHECK(SparkModelBatchEngineNextProgressNs(engine) == 0u,"status: polling adds no wake-up deadline");
	for (step=0u; step<120u && MockResidentClientCalls(TEST_RANKS - 1u,MOCK_CALL_STATUS_REQUEST) == 0u; step++)
	{
		struct timespec delay = {0,10000000};
		(void)nanosleep(&delay,0);
		(void)SparkModelBatchEngineProgress(engine,1u);
	}
	CHECK(MockResidentClientCalls(TEST_RANKS - 1u,MOCK_CALL_STATUS_REQUEST) > 0u,"status: progress requests rank status after one interval");
	memset(&snapshot,0,sizeof(snapshot));
	snapshot.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	snapshot.descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_SNAPSHOT_BYTES;
	snapshot.kv_store.attached = 1u;
	snapshot.kv_store.restore_count = 7u;
	MockResidentClientDeliverStatus(TEST_RANKS - 1u,&snapshot);
	CHECK(SparkModelBatchEngineGetRankStatus(engine,TEST_RANKS - 1u,&report) == SPARK_STATUS_OK && report.generation == 1u &&
		report.adapter_snapshot.kv_store.attached == 1u && report.adapter_snapshot.kv_store.restore_count == 7u,"status: the engine returns the delivered report");
	CHECK(SparkModelBatchEngineGetRankStatus(engine,0u,&report) == SPARK_STATUS_OK && report.generation == 0u,"status: a rank with no report reads generation zero");
	CHECK(SparkModelBatchEngineGetRankStatus(engine,TEST_RANKS,&report) == SPARK_STATUS_NOT_FOUND,"status: an unknown rank is not found");
	SparkModelBatchEngineDestroy(engine);
}

static uint32_t TestWaitFirstRequestLane(SparkModelBatchEngine *engine,uint64_t request_id,SparkModelServingLane *lane)
{
	for (uint32_t step=0u; step<2000u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		if ( MockResidentClientLastLane(0u,lane) != 0u && lane->request_id == request_id )
			return(1u);
		(void)MockResidentClientDriveAll();
		usleep(1000);
	}
	return(0u);
}

static void TestScenarioPartialPrefixAppend(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0},prefix = {0};
	uint32_t tokens[65],divergent[65];
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	for (uint32_t i=0u; i<65u; i++)
		tokens[i] = divergent[i] = 11u + i;
	divergent[63] += 100u;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,500u,1u,tokens,63u);
	CHECK(TestWaitLane(engine,1u,60u,&prefix) != 0u &&
		prefix.cache_publish_token_count == 63u,"partial: publish exact 63-token checkpoint");
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && state.token_events[1] == 1u,
		"partial: canonical prefix completes exactly once");
	TestSubmitPrompt(engine,2u,501u,2u,tokens,64u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u &&
		lane.sequence_position == 63u && lane.context_token_count == 64u &&
		lane.cache_prefix_token_count == 63u && lane.cache_publish_token_count == 64u &&
		memcmp(&lane.cache_prefix_identity,&prefix.cache_publish_identity,
			sizeof(lane.cache_prefix_identity)) == 0,
		"partial: required hit appends token 64 without replaying cached tokens");
	CHECK(TestWaitLane(engine,2u,64u,&lane) != 0u &&
		lane.context_token_count == 65u && lane.cache_publish_token_count == 65u,
		"partial: next decode publishes token 65 across the page boundary");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.token_events[2] == 2u &&
		state.cached_tokens[2] == 63u,"partial: output oracle records exact required hit");
	TestSubmitPrompt(engine,3u,502u,1u,divergent,65u);
	CHECK(TestWaitFirstRequestLane(engine,3u,&lane) != 0u &&
		lane.sequence_position == 63u && lane.cache_prefix_token_count == 63u &&
		lane.input_token_id == divergent[63],
		"partial: divergent append reuses immutable 63-token source");
	TestDriveUntilTerminal(engine,&state,3u,400u);
	CHECK(state.completed_events[3] == 1u && state.cached_tokens[3] == 63u,
		"partial: divergent append completes from required hit");
	TestSubmitPrompt(engine,4u,503u,1u,tokens,65u);
	CHECK(TestWaitFirstRequestLane(engine,4u,&lane) != 0u &&
		lane.sequence_position == 64u && lane.cache_prefix_token_count == 64u,
		"partial: original full-page branch remains reusable");
	TestDriveUntilTerminal(engine,&state,4u,400u);
	CHECK(state.completed_events[4] == 1u && state.cached_tokens[4] == 64u,
		"partial: full-page baseline completes without replay");
	SparkModelBatchEngineDestroy(engine);
}

static uint32_t TestLaneLogFind(uint64_t request_id,uint64_t position,uint32_t flags,SparkModelServingLane *found)
{
	SparkModelServingLane lane;
	uint32_t index;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
		if ( lane.request_id == request_id && lane.sequence_position == position && lane.flags == flags )
		{
			*found = lane;
			return(1u);
		}
	return(0u);
}

static SparkModelBatchEngine *TestConnectCapturingLog(const SparkModelResidentDeployment *deployment,TestBatchState *state,const char *runtime_root,char *log,size_t log_bytes)
{
	SparkModelBatchEngine *engine;
	FILE *capture;
	size_t read_bytes;
	int saved;
	log[0] = '\0';
	capture = tmpfile();
	CHECK(capture != 0,"cache mode log: capture file opens");
	if ( capture == 0 )
		return(TestConnect(deployment,state,runtime_root));
	fflush(stderr);
	saved = dup(2);
	(void)dup2(fileno(capture),2);
	engine = TestConnect(deployment,state,runtime_root);
	fflush(stderr);
	(void)dup2(saved,2);
	close(saved);
	rewind(capture);
	read_bytes = fread(log,1u,log_bytes - 1u,capture);
	log[read_bytes] = '\0';
	fclose(capture);
	return(engine);
}

static void TestScenarioAdapterRefused(const SparkModelResidentDeployment *deployment,const char *runtime_root,const char *name)
{
	TestBatchState state = {0};
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	engine = 0;
	TestConfigure(&configuration,deployment,&state,runtime_root,4u,8u,0u);
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_UNSUPPORTED && engine == 0,name);
}

static void TestScenarioSpeculationOffPublishesDecodeCheckpoint(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0},published = {0};
	uint32_t prompt[4] = {11u,12u,13u,14u};
	uint32_t extended[9] = {11u,12u,13u,14u,1000u,1000u,1000u,1000u,31u};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetTokenStart(1000u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,720u,6u,prompt,4u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u && state.token_events[1] == 6u,"speculation off: the request completes one token per frame");
	CHECK(TestLaneLogFind(1u,7u,SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH,&published) != 0u && published.cache_publish_token_count == 8u,"speculation off: the boundary decode lane publishes inline");
	TestSubmitPrompt(engine,2u,721u,1u,extended,9u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.cache_prefix_token_count == 8u && lane.sequence_position == 8u && memcmp(&lane.cache_prefix_identity,&published.cache_publish_identity,sizeof(lane.cache_prefix_identity)) == 0,"speculation off: a later prompt reuses the generated decode block");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.cached_tokens[2] == 8u,"speculation off: the extending request reports the decode checkpoint");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioSpeculativePublishAdapterDefers(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0},published = {0};
	uint32_t prompt[4] = {11u,12u,13u,14u};
	uint32_t extended[9] = {11u,12u,13u,14u,1000u,1000u,1000u,1000u,31u};
	char log[4096];
	MockResidentClientReset();
	engine = TestConnectCapturingLog(deployment,&state,runtime_root,log,sizeof(log));
	if ( engine == 0 )
		return;
	CHECK(strstr(log,"adapter=test.model.serving.adapter.speculative-deferred.v1 decode_checkpoints=deferred") != 0,"speculative deferred: startup names the adapter's cache mode");
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetTokenStart(1000u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,730u,6u,prompt,4u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u && state.token_events[1] == 6u,"speculative deferred: the request completes");
	CHECK(TestLaneLogFind(1u,7u,SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN,&lane) != 0u && lane.cache_publish_token_count == 0u,"speculative deferred: the boundary decode lane carries no inline checkpoint");
	CHECK(TestLaneLogFind(1u,8u,SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH,&published) != 0u && published.context_token_count == 8u && published.cache_publish_token_count == 8u,"speculative deferred: a publish frame names the boundary checkpoint");
	TestSubmitPrompt(engine,2u,731u,1u,extended,9u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.cache_prefix_token_count == 8u && memcmp(&lane.cache_prefix_identity,&published.cache_publish_identity,sizeof(lane.cache_prefix_identity)) == 0,"speculative deferred: the deferred checkpoint is reusable");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.cached_tokens[2] == 8u,"speculative deferred: the extending request reports the deferred checkpoint");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioChainPublishesFinalCheckpoint(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0},published = {0};
	uint32_t prompt[8] = {11u,12u,13u,14u,1000u,1000u,1001u,1002u};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetTokenStart(1000u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,600u,4u,prompt,4u);
	CHECK(TestWaitLane(engine,1u,4u,&lane) != 0u && lane.cache_publish_token_count == 0u,
		"chain: intermediate decode has no requested checkpoint");
	MockResidentClientSetAutoTokens(3u);
	CHECK(TestWaitLane(engine,1u,7u,&published) != 0u && published.flags == SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH && published.context_token_count == 7u && published.cache_publish_token_count == 7u,
		"chain: zero-row publication names actual processed context before release");
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && state.token_events[1] == 4u,
		"chain: three returned tokens do not imply three checkpoints");
	MockResidentClientSetAutoTokens(1u);
	TestSubmitPrompt(engine,2u,601u,1u,prompt,8u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u &&
		lane.sequence_position == 7u && lane.cache_prefix_token_count == 7u && lane.input_token_id == prompt[7] &&
		memcmp(&lane.cache_prefix_identity,&published.cache_publish_identity,sizeof(lane.cache_prefix_identity)) == 0,
		"chain: final processed checkpoint is published before release");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.cached_tokens[2] == 7u,
		"chain: required hit consumes final checkpoint without replay");
	TestSubmitPrompt(engine,3u,602u,1u,prompt,6u);
	CHECK(TestWaitFirstRequestLane(engine,3u,&lane) != 0u && lane.cache_prefix_token_count == 4u,
		"chain: final publication does not invent intermediate recurrent checkpoints");
	TestDriveUntilTerminal(engine,&state,3u,400u);
	CHECK(state.completed_events[3] == 1u && state.cached_tokens[3] == 4u,
		"chain: unavailable intermediate state is an explicit miss");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioChainPublishesAtBlockBoundary(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0},published = {0};
	uint32_t prompt[9] = {11u,12u,13u,14u,1000u,1000u,1001u,1000u,1001u};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetTokenStart(1000u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,620u,8u,prompt,4u);
	CHECK(TestWaitLane(engine,1u,4u,&lane) != 0u && (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) == 0u,"chain block: the first decode frame carries no checkpoint");
	MockResidentClientSetAutoTokens(2u);
	CHECK(TestWaitLane(engine,1u,6u,&lane) != 0u && (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) != 0u && (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) == 0u && lane.cache_publish_token_count == 0u,"chain block: a chain that ends inside a block decodes on without a publish frame");
	CHECK(TestWaitLane(engine,1u,8u,&published) != 0u && published.flags == SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH && published.context_token_count == 8u && published.cache_publish_token_count == 8u,"chain block: a chain that reaches the block boundary publishes it");
	MockResidentClientSetAutoTokens(3u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u && state.token_events[1] == 8u,"chain block: every chained token is emitted once");
	MockResidentClientSetAutoTokens(1u);
	TestSubmitPrompt(engine,2u,621u,1u,prompt,9u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.sequence_position == 8u && lane.cache_prefix_token_count == 8u && memcmp(&lane.cache_prefix_identity,&published.cache_publish_identity,sizeof(lane.cache_prefix_identity)) == 0,"chain block: the boundary checkpoint is reusable");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.cached_tokens[2] == 8u,"chain block: a required hit consumes the boundary checkpoint");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioGeneratedCheckpointIdentity(const SparkModelResidentDeployment *deployment,const char *runtime_root,uint32_t chain)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t prefix[5] = {11u,12u,13u,14u,15u};
	uint32_t divergent[12] = {11u,12u,13u,14u,15u,21u,22u,23u,24u,25u,26u,27u};
	uint32_t extended[9] = {11u,12u,13u,14u,15u,1000u,1000u,chain == 1u ? 1000u : 1001u,31u};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetTokenStart(1000u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,640u,4u,prefix,5u);
	CHECK(TestWaitLane(engine,1u,5u,&lane) != 0u,"generated identity: prefill emits before decode");
	MockResidentClientSetAutoTokens(chain);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && state.token_events[1] == 4u,"generated identity: the source request completes");
	MockResidentClientSetAutoTokens(1u);
	TestSubmitPrompt(engine,2u,641u,1u,divergent,12u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.cache_prefix_token_count == 5u && lane.sequence_position == 5u && lane.input_token_id == divergent[5],"generated identity: a prompt that diverges from the generated tokens reuses only the shared prompt");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.cached_tokens[2] == 5u,"generated identity: the divergent request reports the shared prompt only");
	TestSubmitPrompt(engine,3u,642u,1u,extended,9u);
	CHECK(TestWaitFirstRequestLane(engine,3u,&lane) != 0u && lane.cache_prefix_token_count == 8u && lane.sequence_position == 8u && lane.input_token_id == extended[8],"generated identity: a prompt that repeats the generated tokens reuses the generated checkpoint");
	TestDriveUntilTerminal(engine,&state,3u,400u);
	CHECK(state.completed_events[3] == 1u && state.cached_tokens[3] == 8u,"generated identity: the extending request reports the generated checkpoint");
	SparkModelBatchEngineDestroy(engine);
}

static uint32_t TestPrefillChunksAreCanonical(uint64_t request_id,uint32_t block,uint32_t prompt_count)
{
	SparkModelServingLane lane;
	uint32_t index,chunks;
	chunks = 0u;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
	{
		if ( lane.request_id != request_id || lane.context_token_count <= lane.sequence_position || lane.context_token_count > prompt_count )
			continue;
		if ( lane.sequence_position % block != 0u || (lane.context_token_count % block != 0u && lane.context_token_count != prompt_count) )
			return(0u);
		chunks++;
	}
	return(chunks);
}

static void TestScenarioCanonicalPrefillChunks(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	uint32_t longer[8] = {11u,12u,13u,14u,15u,16u,17u,18u};
	uint32_t shorter[3] = {21u,22u,23u};
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,6u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,650u,1u,longer,8u);
	TestSubmitPrompt(engine,2u,651u,1u,shorter,3u);
	TestDriveUntilTerminal(engine,&state,2u,800u);
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u,"canonical chunks: both prompts complete");
	CHECK(TestPrefillChunksAreCanonical(1u,4u,8u) == 2u,"canonical chunks: a prompt sharing the row budget still prefills whole blocks");
	CHECK(TestPrefillChunksAreCanonical(2u,4u,3u) == 1u,"canonical chunks: a short prompt prefills in one chunk");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioSharedPrefillRows(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment limited = *deployment;
	uint32_t longer[3] = {31u,32u,33u};
	uint32_t first[1] = {41u},second[3] = {51u,52u,53u};
	uint32_t pass,submissions[2] = {0u,0u},rows[2] = {0u,0u};
	for (pass=0u; pass<2u; pass++)
	{
		TestBatchState state = {0};
		SparkModelBatchEngine *engine;
		uint32_t base = 660u + 10u * pass;
		limited.max_shared_input_row_count = pass == 0u ? 0u : 4u;
		MockResidentClientReset();
		engine = TestConnectRows(&limited,&state,runtime_root,8u);
		if ( engine == 0 )
			return;
		MockResidentClientSetAutoTokens(1u);
		MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
		TestSubmitPrompt(engine,1u,base,1u,longer,3u);
		TestSubmitPrompt(engine,2u,base + 1u,1u,first,1u);
		TestSubmitPrompt(engine,3u,base + 2u,1u,second,3u);
		TestDriveUntilTerminal(engine,&state,3u,800u);
		CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u && state.completed_events[3] == 1u,
			"shared rows: every prompt completes with and without a shared-wave limit");
		MockResidentClientTakePrefillShared(&submissions[pass],&rows[pass]);
		SparkModelBatchEngineDestroy(engine);
	}
	CHECK(submissions[0] != 0u && rows[0] > 4u,"shared rows: without a limit, one prefill wave carries several prompts past the shared size");
	CHECK(submissions[1] != 0u && rows[1] <= 4u,"shared rows: a wave carrying several prompts stays within the shared limit, while one prompt alone may use the full budget");
}

static void TestScenarioStreamedPrefillDefers(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment streamed = *deployment;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane;
	uint32_t prompt[11] = {61u,62u,63u,64u,65u,66u,67u,68u,69u,70u,71u};
	uint32_t other[3] = {81u,82u,83u};
	uint32_t index,deferred_rows = 0u,deferred_publish = 0u,deferred_stateful = 0u,deferred_shared = 0u,final_seen = 0u,final_index = 0u,interleaved = 0u,first_index = UINT32_MAX;
	streamed.streamed_prefill_min_tokens = 8u;
	MockResidentClientReset();
	engine = TestConnectRows(&streamed,&state,runtime_root,6u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,690u,1u,prompt,11u);
	TestSubmitPrompt(engine,2u,691u,1u,other,3u);
	TestDriveUntilTerminal(engine,&state,2u,800u);
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u,"streamed prefill: the long prompt and a short one both complete");
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
	{
		const uint32_t deferred = (MockResidentClientLaneSubmissionFlags(index) & SPARK_MODEL_SERVING_SUBMISSION_FLAG_DEFER) != 0u ? 1u : 0u;
		if ( lane.request_id == 1u && deferred != 0u )
		{
			first_index = first_index == UINT32_MAX ? index : first_index;
			deferred_rows += lane.context_token_count - (uint32_t)lane.sequence_position;
			deferred_publish += (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u ? 1u : 0u;
			deferred_stateful += (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u && (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) == 0u ? 1u : 0u;
			continue;
		}
		if ( lane.request_id == 1u && lane.sequence_position == 10u && final_seen == 0u )
		{
			final_seen = 1u;
			final_index = index;
			CHECK((lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u && lane.cache_publish_token_count == 11u,
				"streamed prefill: the first wave after the deferred tokens publishes the whole prompt");
		}
		if ( lane.request_id == 2u && first_index != UINT32_MAX && final_seen == 0u )
			interleaved++;
		if ( lane.request_id != 1u && deferred != 0u )
			deferred_shared++;
	}
	CHECK(deferred_rows == 10u,"streamed prefill: positions 0..10 go out as deferred waves (every prompt token but the last, which runs as the final wave)");
	CHECK(deferred_publish != 0u && deferred_stateful == 0u,"streamed prefill: deferred waves seal and publish their blocks without state (the streamed prefill writes the pages before any other request may run)");
	CHECK(deferred_shared == 0u && interleaved == 0u,"streamed prefill: no other request's rows ride in or between the deferred waves");
	CHECK(final_seen != 0u && final_index > first_index,"streamed prefill: the final wave runs normally after the deferred ones");
	SparkModelBatchEngineDestroy(engine);
}

static uint32_t TestLaneLogCount(void)
{
	SparkModelServingLane lane;
	uint32_t count = 0u;
	while ( MockResidentClientLaneLog(count,&lane) != 0u )
		count++;
	return(count);
}

static uint32_t TestLaneKindCount(uint64_t request_id,uint32_t work_kind,uint32_t from,uint32_t to)
{
	SparkModelServingLane lane;
	uint32_t index,count = 0u;
	for (index=from; index<to && MockResidentClientLaneLog(index,&lane) != 0u; index++)
		if ( lane.request_id == request_id && MockResidentClientLaneWorkKind(index) == work_kind )
			count++;
	return(count);
}

static uint32_t TestBackgroundOnlySubmissions(uint32_t from,uint32_t to,uint64_t interactive_first,uint32_t work_kind)
{
	SparkModelServingLane lane;
	uint32_t index,count = 0u,submission = UINT32_MAX,interactive = 0u,background = 0u;
	for (index=from; index<=to; index++)
	{
		uint32_t present = index < to && MockResidentClientLaneLog(index,&lane) != 0u ? 1u : 0u;
		if ( present == 0u || MockResidentClientLaneSubmission(index) != submission )
		{
			if ( submission != UINT32_MAX && background != 0u && interactive == 0u )
				count++;
			if ( present == 0u )
				break;
			submission = MockResidentClientLaneSubmission(index);
			interactive = 0u;
			background = 0u;
		}
		if ( MockResidentClientLaneWorkKind(index) != work_kind )
			continue;
		if ( lane.request_id >= interactive_first )
			interactive++;
		else
			background++;
	}
	return(count);
}

static void TestScenarioInteractiveFirst(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment four = *deployment;
	TestBatchState state;
	SparkModelBatchEngine *engine;
	SparkModelBatchRequestHandle handle;
	SparkModelServingLane lane;
	uint32_t script[96],prompt[16],index,step,mark,end,first_after,background_before = 0u,tokens_match = 1u;
	for (index=0u; index<96u; index++)
		script[index] = 300u + index;
	memcpy(prompt,script,sizeof(prompt));
	memset(&state,0,sizeof(state));
	four.runtime_limits.resident_sequence_capacity = 4u;
	four.runtime_limits.max_active_sequence_count = 4u;
	MockResidentClientReset();
	engine = TestConnectRows(&four,&state,runtime_root,4u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetScript(script,96u);
	for (index=1u; index<=4u; index++)
		CHECK(TestSubmitPriority(engine,index,720u + index,12u,prompt,16u,SPARK_MODEL_BATCH_PRIORITY_BACKGROUND,&handle) == SPARK_STATUS_OK,"interactive first: a background request is admitted");
	TestDrive(engine,1u);
	mark = TestLaneLogCount();
	CHECK(TestLaneKindCount(1u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,0u,mark) != 0u && TestLaneKindCount(2u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,0u,mark) != 0u &&
		TestLaneKindCount(3u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,0u,mark) == 0u && TestLaneKindCount(4u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,0u,mark) == 0u,
		"interactive first: four background requests on four sequences bind two, so two sequences stay free for interactive use");
	CHECK(TestLaneKindCount(1u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,0u,mark) < 4u,"interactive first: the background prompt is split into waves and is between waves when interactive work arrives");
	CHECK(TestSubmitPriority(engine,5u,730u,4u,prompt,16u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handle) == SPARK_STATUS_OK &&
		TestSubmitPriority(engine,6u,731u,4u,prompt,16u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handle) == SPARK_STATUS_OK,"interactive first: two interactive requests are admitted");
	end = UINT32_MAX;
	for (step=0u; step<4000u && state.total_terminals < 6u; step++)
	{
		uint32_t before = TestLaneLogCount();
		TestDrive(engine,1u);
		if ( end == UINT32_MAX && state.token_events[5] == 4u && state.token_events[6] == 4u )
			end = before;
		if ( state.completed_events[1] == 0u && state.completed_events[2] == 0u )
			background_before += TestLaneKindCount(3u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,mark,TestLaneLogCount()) + TestLaneKindCount(4u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,mark,TestLaneLogCount());
	}
	CHECK(end != UINT32_MAX && state.completed_events[5] == 1u && state.completed_events[6] == 1u,"interactive first: both interactive requests complete");
	end = end != UINT32_MAX ? end : TestLaneLogCount();
	first_after = MockResidentClientLaneLog(mark,&lane) != 0u ? MockResidentClientLaneSubmission(mark) : UINT32_MAX;
	CHECK(first_after != UINT32_MAX && MockResidentClientLaneWorkKind(mark) == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && lane.request_id >= 5u,
		"interactive first: the first submission after the interactive arrival is its prefill wave, on a kept sequence, ahead of every background wave");
	for (index=1u; index<=4u; index++)
		CHECK(TestLaneKindCount(index,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,mark,end) == 0u,"interactive first: background prefill yields between waves while interactive work runs");
	CHECK(TestBackgroundOnlySubmissions(mark,end,5u,SPARK_MODEL_SERVING_WORK_KIND_DECODE) == 0u && TestBackgroundOnlySubmissions(mark,end,5u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL) == 0u,
		"interactive first: no submission carrying only background work runs while interactive work is queued or in flight");
	CHECK(background_before == 0u,"interactive first: the waiting background requests bind no sequence while two background requests hold theirs");
	for (index=1u; index<=4u; index++)
		CHECK(state.completed_events[index] == 1u && state.token_events[index] == 12u && state.error_events[index] == 0u,"interactive first: every background request still completes once interactive load stops");
	for (index=0u; index<4u; index++)
		tokens_match &= state.token_ids[1][index] == state.token_ids[5][index] && state.token_ids[5][index] == script[16u + index] ? 1u : 0u;
	CHECK(tokens_match != 0u,"interactive first: greedy output is the same whatever the request's class");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioBackgroundNeverStreams(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment streamed = *deployment;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchRequestHandle handle;
	uint32_t prompt[11] = {61u,62u,63u,64u,65u,66u,67u,68u,69u,70u,71u};
	uint32_t index,deferred = 0u,waves = 0u,end;
	streamed.streamed_prefill_min_tokens = 8u;
	MockResidentClientReset();
	engine = TestConnectRows(&streamed,&state,runtime_root,4u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	CHECK(TestSubmitPriority(engine,1u,740u,1u,prompt,11u,SPARK_MODEL_BATCH_PRIORITY_BACKGROUND,&handle) == SPARK_STATUS_OK,"background streaming: submit");
	TestDriveUntilTerminal(engine,&state,1u,800u);
	end = TestLaneLogCount();
	for (index=0u; index<end; index++)
	{
		deferred += (MockResidentClientLaneSubmissionFlags(index) & SPARK_MODEL_SERVING_SUBMISSION_FLAG_DEFER) != 0u ? 1u : 0u;
		waves += MockResidentClientLaneWorkKind(index) == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ? 1u : 0u;
	}
	CHECK(state.completed_events[1] == 1u && deferred == 0u && waves >= 3u,
		"background streaming: a long background prompt never takes the streamed prefill, which cannot yield, and runs as waves that can");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioCancelBetweenWavesFreesSequence(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment four = *deployment;
	TestBatchState state;
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	SparkModelBatchRequestHandle handles[5];
	uint32_t prompt[16],index,step,mark,cancel_mark,victim_waves,waiting_steps = UINT32_MAX;
	for (index=0u; index<16u; index++)
		prompt[index] = 500u + index;
	memset(&state,0,sizeof(state));
	four.runtime_limits.resident_sequence_capacity = 4u;
	four.runtime_limits.max_active_sequence_count = 4u;
	MockResidentClientReset();
	engine = TestConnectRows(&four,&state,runtime_root,4u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	for (index=0u; index<4u; index++)
		CHECK(TestSubmitPriority(engine,index + 1u,750u + index,64u,prompt,16u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handles[index]) == SPARK_STATUS_OK,"cancel between waves: a request fills a sequence");
	TestDrive(engine,1u);
	CHECK(TestSubmitPriority(engine,5u,760u,4u,prompt,16u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handles[4]) == SPARK_STATUS_OK,"cancel between waves: a fifth request waits for a sequence");
	(void)SparkModelBatchEngineProgress(engine,8u);
	mark = TestLaneLogCount();
	{
		SparkStatus cancelled = SparkModelBatchEngineCancel(engine,handles[0]);
		CHECK(cancelled == SPARK_STATUS_PENDING || cancelled == SPARK_STATUS_OK,"cancel between waves: the engine takes a cancel during the victim's prefill, in a wave or between two");
	}
	cancel_mark = TestLaneLogCount();
	for (step=0u; step<20u && waiting_steps == UINT32_MAX; step++)
	{
		(void)MockResidentClientDriveAll();
		(void)SparkModelBatchEngineProgress(engine,8u);
		if ( TestLaneKindCount(5u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,cancel_mark,TestLaneLogCount()) != 0u )
			waiting_steps = step + 1u;
	}
	victim_waves = TestLaneKindCount(1u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,mark,TestLaneLogCount());
	CHECK(state.cancelled_events[1] == 1u && state.token_events[1] == 0u && victim_waves == 0u,
		"cancel between waves: the victim's next prefill wave never runs; the engine cancels it at the wave boundary with no tokens");
	CHECK(waiting_steps <= 3u,"cancel between waves: the waiting request starts its prefill on the freed sequence within the wave end, one release and one dispatch");
	TestDriveUntilTerminal(engine,&state,5u,4000u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.cancelled_request_count == 1u && view.completed_request_count == 4u,"cancel between waves: the others complete");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioStreamedSpanBudget(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment streamed = *deployment;
	SparkModelBatchEngineConfiguration configuration;
	TestBatchState state;
	SparkModelBatchEngine *engine = 0;
	struct timespec start,now;
	uint64_t elapsed_ns = 0u;
	uint32_t prompt[104],index;
	for (index=0u; index<104u; index++)
		prompt[index] = 100u + index;
	streamed.streamed_prefill_min_tokens = 8u;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	TestConfigure(&configuration,&streamed,&state,runtime_root,6u,8u,0u);
	configuration.inflight_budget_ns = SPARK_MODEL_BATCH_ENGINE_MIN_INFLIGHT_BUDGET_NS;
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK,"streamed span budget: connect");
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetPrefillDelay(1500000u);
	TestSubmitPrompt(engine,1u,692u,1u,prompt,104u);
	clock_gettime(CLOCK_MONOTONIC,&start);
	while ( state.total_terminals == 0u && elapsed_ns < UINT64_C(8000000000) )
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveAll();
		usleep(2000);
		clock_gettime(CLOCK_MONOTONIC,&now);
		elapsed_ns = (uint64_t)(now.tv_sec - start.tv_sec) * UINT64_C(1000000000) + (uint64_t)now.tv_nsec - (uint64_t)start.tv_nsec;
	}
	MockResidentClientSetPrefillDelay(0u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u && elapsed_ns >= SPARK_MODEL_BATCH_ENGINE_MIN_INFLIGHT_BUDGET_NS,
		"streamed span budget: the wave that runs a 100-token streamed span may stay in flight past the 1 s budget (it gets 10 ms per streamed token on top) and completes");
	SparkModelBatchEngineDestroy(engine);
}

static uint32_t TestCoordinatorFrames(void)
{
	return(MockResidentClientCalls(0u,MOCK_CALL_SUBMIT) + MockResidentClientCalls(0u,MOCK_CALL_PREPARE) + MockResidentClientCalls(0u,MOCK_CALL_CONTINUE));
}

static void TestScenarioSingleTokenEosPublishesTail(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t frames;
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetTokenStart(1000u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,1u,630u,8u);
	CHECK(TestWaitLane(engine,1u,4u,&lane) != 0u,"single EOS: a decode frame follows prefill");
	frames = TestCoordinatorFrames();
	MockResidentClientSetTokenStart(154820u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	TestDrive(engine,8u);
	CHECK(state.completed_events[1] == 1u && state.token_events[1] == 2u && TestCoordinatorFrames() == frames + 2u,"single EOS: a reply that stops on EOS mid-block publishes its partial block before the release");
	SparkModelBatchEngineDestroy(engine);
}

static SparkStatus TestSubmitStops(SparkModelBatchEngine *engine,uint64_t request_id,uint64_t sequence_id,uint32_t budget,const uint32_t *stops,uint32_t stop_count)
{
	static const uint32_t prompt[4] = {11u,12u,13u,14u};
	SparkModelBatchSubmitRequest request;
	SparkModelBatchRequestHandle handle = 0;
	memset(&request,0,sizeof(request));
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.top_p = 1.0f;
	request.request_id = request_id;
	request.sequence_id = sequence_id;
	request.prompt_token_ids = prompt;
	request.prompt_token_count = 4u;
	request.output_token_budget = budget;
	request.drafts_disabled = TestDraftsDisabled;
	request.stop_token_count = stop_count;
	request.stop_token_ids = stops;
	return(SparkModelBatchEngineSubmit(engine,&request,&handle));
}

static void TestScenarioRequestStopPublishesTail(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t stops[SPARK_MODEL_BATCH_ENGINE_MAX_REQUEST_STOP_TOKEN_COUNT + 1u] = {2000u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t frames;
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	CHECK(TestSubmitStops(engine,9u,639u,8u,stops,SPARK_MODEL_BATCH_ENGINE_MAX_REQUEST_STOP_TOKEN_COUNT + 1u) == SPARK_STATUS_INVALID_ARGUMENT &&
		TestSubmitStops(engine,9u,639u,8u,0,1u) == SPARK_STATUS_INVALID_ARGUMENT,"request stop: a stop list longer than the engine holds, or a count without ids, is refused");
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetTokenStart(1000u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	CHECK(TestSubmitStops(engine,1u,631u,8u,stops,1u) == SPARK_STATUS_OK,"request stop: submit with one stop token");
	CHECK(TestWaitLane(engine,1u,4u,&lane) != 0u,"request stop: a decode frame follows prefill");
	frames = TestCoordinatorFrames();
	MockResidentClientSetTokenStart(2000u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	TestDrive(engine,8u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u && state.token_events[1] == 2u && TestCoordinatorFrames() == frames + 2u,
		"request stop: a reply that stops on one of its request's stop tokens completes like EOS and publishes its partial block before the release");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioChainEosCheckpoint(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t prompt[8] = {11u,12u,13u,14u,154819u,154819u,154820u,154821u};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 ) return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetTokenStart(154819u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,610u,4u,prompt,4u);
	CHECK(TestWaitLane(engine,1u,4u,&lane) != 0u,"chain EOS: prefill emits before decode chain");
	MockResidentClientSetAutoTokens(3u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u && state.token_events[1] == 3u,
		"chain EOS: early output stop completes without pretending to rewind resident state");
	MockResidentClientSetAutoTokens(1u);
	TestSubmitPrompt(engine,2u,611u,1u,prompt,8u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.cache_prefix_token_count == 4u,
		"chain EOS: truncated emitted token count is never indexed as a checkpoint");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.cached_tokens[2] == 4u,"chain EOS: subsequent request uses valid prefill checkpoint");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioSamplingValidation(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchSubmitRequest request = {0};
	SparkModelBatchRequestHandle handle = 0u;
	uint32_t prompt[2] = {11u,12u};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.top_p = 1.0f;
	request.request_id = request.sequence_id = 1u;
	request.prompt_token_ids = prompt;
	request.prompt_token_count = 2u;
	request.output_token_budget = 2u;
	request.temperature = 2.5f;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_INVALID_ARGUMENT,"sampling: temperature above the maximum is rejected");
	request.temperature = 0.0f;
	request.seed = 5u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_INVALID_ARGUMENT,"sampling: a greedy request carries no seed");
	request.temperature = 0.00001f;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_INVALID_ARGUMENT,"sampling: temperature below the minimum is rejected");
	request.seed = 0u;
	request.temperature = 0.0f;
	request.top_p = 0.5f;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_INVALID_ARGUMENT,"sampling: a greedy request carries no top-p");
	request.top_p = 1.0f;
	request.top_k = 3u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_INVALID_ARGUMENT,"sampling: a greedy request carries no top-k");
	request.top_k = 0u;
	request.temperature = 0.7f;
	request.seed = 5u;
	request.top_p = 0.0f;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_INVALID_ARGUMENT,"sampling: top-p must be above zero");
	request.top_p = 1.5f;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_INVALID_ARGUMENT,"sampling: top-p above one is rejected");
	request.top_p = 1.0f;
	request.top_k = SPARK_SAMPLING_MAX_TOP_K + 1u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_INVALID_ARGUMENT,"sampling: top-k above the maximum is rejected");
	request.top_k = 0u;
	request.logprobs = SPARK_SAMPLING_MAX_LOGPROBS + 1u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_INVALID_ARGUMENT,"sampling: more than twenty top logprobs are rejected");
	request.logprobs = 0u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK && handle != 0u,"sampling: a seeded request is admitted by a sampling adapter");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioChainBoundWhilePrefillWaits(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	uint32_t prompt[2] = {11u,12u},other[2] = {21u,22u},chained,yielded,steps;
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,950u,24u,prompt,2u);
	for (steps=0u; steps<200u && state.token_events[1] < 2u; steps++)
		TestDrive(engine,1u);
	chained = MockResidentClientTakeMaxTokensPerSequence();
	TestSubmitPrompt(engine,2u,951u,24u,other,2u);
	(void)SparkModelBatchEngineProgress(engine,8u);
	yielded = MockResidentClientTakeMaxTokensPerSequence();
	TestDriveUntilTerminal(engine,&state,2u,800u);
	printf("chain bound: lone chain %u steps, chain built while a prefill waits %u steps\n",chained,yielded);
	CHECK(chained > 1u,"chain bound: a lone decoding request chains several tokens per step");
	CHECK(yielded >= 1u && yielded <= 2u,"chain bound: a decode wave built while an admissible prefill waits runs at most two steps, the draft planner's twice-a-step bound");
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u,"chain bound: both requests complete");
	SparkModelBatchEngineDestroy(engine);
}

static SparkModelBatchEngine *TestConnectPrefillCap(
	const SparkModelResidentDeployment *deployment,
	TestBatchState *state,
	const char *runtime_root,
	uint32_t max_rows,
	uint32_t concurrent_rows)
{
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchEngine *engine = 0;
	TestConfigure(&configuration,deployment,state,runtime_root,max_rows,8u,0u);
	configuration.max_concurrent_prefill_rows = concurrent_rows;
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK,"concurrent prefill cap: connect");
	return(engine);
}

static void TestCountInterleavedDecodeBetweenPrefills(
	uint64_t decode_id,
	uint64_t prefill_id,
	uint32_t from,
	uint32_t *out_prefill_waves,
	uint32_t *out_mid_decodes)
{
	SparkModelServingLane lane;
	uint32_t index,first_p = UINT32_MAX,last_p = 0u,waves = 0u,mid = 0u;
	for (index=from; MockResidentClientLaneLog(index,&lane) != 0u; index++)
	{
		if ( lane.request_id == prefill_id && MockResidentClientLaneWorkKind(index) == SPARK_MODEL_SERVING_WORK_KIND_PREFILL )
		{
			if ( first_p == UINT32_MAX )
				first_p = index;
			last_p = index;
			waves++;
		}
	}
	for (index=first_p != UINT32_MAX ? first_p + 1u : 0u; first_p != UINT32_MAX && index<last_p; index++)
		if ( MockResidentClientLaneLog(index,&lane) != 0u && lane.request_id == decode_id &&
			MockResidentClientLaneWorkKind(index) == SPARK_MODEL_SERVING_WORK_KIND_DECODE )
			mid++;
	*out_prefill_waves = waves;
	*out_mid_decodes = mid;
}

static void TestConcurrentPrefillSoloFullWave(
	const SparkModelResidentDeployment *deployment,
	const char *runtime_root,
	const uint32_t *prompt128)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	engine = TestConnectPrefillCap(deployment,&state,runtime_root,128u,32u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,980u,1u,prompt128,128u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && TestLaneKindCount(1u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL,0u,TestLaneLogCount()) == 1u,
		"concurrent prefill cap: with zero active decode streams, a 128-token prompt uses the full 128-row prefill budget in one wave");
	SparkModelBatchEngineDestroy(engine);
}

static void TestConcurrentPrefillInterleavesDecode(
	const SparkModelResidentDeployment *deployment,
	const char *runtime_root,
	const uint32_t *short_prompt,
	const uint32_t *cold_prompt,
	uint32_t cold_tokens,
	uint32_t max_rows,
	uint32_t concurrent_rows,
	uint32_t expected_waves)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	uint32_t steps,mark,waves = 0u,mid = 0u;
	MockResidentClientReset();
	engine = TestConnectPrefillCap(deployment,&state,runtime_root,max_rows,concurrent_rows);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,981u + concurrent_rows,20u,short_prompt,8u);
	for (steps=0u; steps<200u && state.token_events[1] < 1u; steps++)
		TestDrive(engine,1u);
	mark = TestLaneLogCount();
	TestSubmitPrompt(engine,2u,982u + concurrent_rows,2u,cold_prompt,cold_tokens);
	TestDriveUntilTerminal(engine,&state,2u,800u);
	TestCountInterleavedDecodeBetweenPrefills(1u,2u,mark,&waves,&mid);
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u && waves == expected_waves && mid >= 1u,
		"concurrent prefill cap: while an active decode stream runs, cold prefill chunks at concurrent limit and interleaves decode");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioConcurrentPrefillYieldsToDecode(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelBatchEngineConfiguration bad_cfg;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine = 0;
	uint32_t solo_prompt[128],short_prompt[8],cold_prompt[128],block_prompt[16],index;
	for (index=0u; index<128u; index++)
	{
		solo_prompt[index] = 1000u + index;
		cold_prompt[index] = 2000u + index;
	}
	for (index=0u; index<16u; index++)
		block_prompt[index] = 3000u + index;
	for (index=0u; index<8u; index++)
		short_prompt[index] = 4000u + index;
	TestConcurrentPrefillSoloFullWave(deployment,runtime_root,solo_prompt);
	TestConcurrentPrefillInterleavesDecode(deployment,runtime_root,short_prompt,cold_prompt,128u,128u,32u,4u);
	TestConcurrentPrefillInterleavesDecode(deployment,runtime_root,short_prompt,block_prompt,16u,64u,2u,4u);
	TestConfigure(&bad_cfg,deployment,&state,runtime_root,128u,8u,0u);
	bad_cfg.max_concurrent_prefill_rows = 129u;
	CHECK(SparkModelBatchEngineConnect(&bad_cfg,&engine) == SPARK_STATUS_INVALID_ARGUMENT && engine == 0,
		"concurrent prefill cap: max_concurrent_prefill_rows above max_prefill_rows_per_submission is rejected");
}

static void TestScenarioChainTimeBound(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	uint32_t prompt[4] = {11u,12u,13u,14u},other[4] = {21u,22u,23u,24u},unmeasured,measured;
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetStepDelay(300000u);
	TestSubmitPrompt(engine,1u,960u,10u,prompt,4u);
	TestDriveUntilTerminal(engine,&state,1u,8000u);
	unmeasured = MockResidentClientTakeMaxTokensPerSequence();
	TestSubmitPrompt(engine,2u,961u,10u,other,4u);
	TestDriveUntilTerminal(engine,&state,2u,8000u);
	measured = MockResidentClientTakeMaxTokensPerSequence();
	MockResidentClientSetStepDelay(0u);
	printf("chain bound: longest chain %u steps before decode steps are measured, %u after they measure 300 ms\n",unmeasured,measured);
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u && state.token_events[2] == 10u,"chain bound: both requests complete with every token");
	CHECK(unmeasured > 3u,"chain bound: before any decode step is measured, a lone request chains the adapter's full chain");
	CHECK(measured > 1u && measured <= 3u,"chain bound: once decode steps measure 300 ms, a chain holds at most the 3 steps that fit in 1 s, so a stop token wastes at most 1 s of steps");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioAdapterContextLimit(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	uint32_t prompt[2] = {11u,12u};
	MockResidentClientReset();
	MockResidentClientSetMaxSequencePositions(0u,64u);
	MockResidentClientSetMaxSequencePositions(TEST_RANKS - 1u,40u);
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	TestDrive(engine,3u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.context_limit == 40u,"context limit: the engine takes the smallest adapter limit across ranks");
	CHECK(TestSubmitPromptStatus(engine,1u,951u,39u,prompt,2u) == SPARK_STATUS_CAPACITY_EXCEEDED,"context limit: a request past the smallest adapter limit is refused at admission");
	CHECK(TestSubmitPromptStatus(engine,2u,952u,38u,prompt,2u) == SPARK_STATUS_OK,"context limit: a request that fits the smallest adapter limit is admitted");
	MockResidentClientSetMaxSequencePositions(TEST_RANKS - 1u,0u);
	TestDrive(engine,3u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.context_limit == 64u,"context limit: the limit follows the ranks' current adapters");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioTruncatedChains(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchSubmitRequest request = {0};
	SparkModelBatchRequestHandle handle = 0u;
	uint32_t prompt[2] = {11u,12u};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.request_id = 1u;
	request.sequence_id = 911u;
	request.prompt_token_ids = prompt;
	request.prompt_token_count = 2u;
	request.output_token_budget = 4u;
	request.temperature = 0.7f;
	request.seed = 9u;
	request.top_p = 0.9f;
	request.top_k = 5u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK,"chains: a sampled request with top-p and top-k is admitted");
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && state.token_events[1] == 4u && MockResidentClientTakeMaxTokensPerSequence() > 1u,
		"chains: a top-p and top-k lane without logprobs chains decode steps on a chaining adapter");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioLogprobs(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchSubmitRequest request = {0};
	SparkModelBatchRequestHandle handle = 0u;
	uint32_t prompt[2] = {11u,12u};
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,901u,4u,prompt,2u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u && MockResidentClientTakeMaxTokensPerSequence() > 1u && state.logprob_events[1] == 0u,"logprobs: a plain request chains decode steps and carries no logprobs");
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	MockResidentClientSetLogprobs(3u,0u);
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.request_id = 2u;
	request.sequence_id = 902u;
	request.prompt_token_ids = prompt;
	request.prompt_token_count = 2u;
	request.output_token_budget = 4u;
	request.temperature = 0.7f;
	request.seed = 9u;
	request.top_p = 0.9f;
	request.top_k = 5u;
	request.logprobs = 3u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK,"logprobs: a sampled request with top-p, top-k and logprobs is admitted");
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.token_events[2] == 4u,"logprobs: the request completes with its four tokens");
	CHECK(state.logprob_matches[2] == 4u,"logprobs: every token event carries three entries led by the emitted token");
	CHECK(MockResidentClientTakeMaxTokensPerSequence() == 1u,"logprobs: a logprob lane decodes one token per step on a chaining adapter");
	MockResidentClientSetLogprobs(3u,7u);
	request.request_id = 3u;
	request.sequence_id = 903u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK,"logprobs: a second logprob request is admitted");
	TestDriveUntilTerminal(engine,&state,3u,400u);
	CHECK(state.error_events[3] == 1u && state.token_events[3] == 0u,"logprobs: entries that do not lead with the emitted token fail the request");
	CHECK(SparkModelBatchEngineReopenAdmission(engine) == SPARK_STATUS_VALIDATION_FAILED,"latch: a protocol failure stays latched while the rank session is unchanged");
	request.request_id = 4u;
	request.sequence_id = 904u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) != SPARK_STATUS_OK,"latch: a latched engine admits nothing");
	MockResidentClientKill(1u);
	TestDrive(engine,5u);
	MockResidentClientRevive(1u);
	TestDrive(engine,50u);
	CHECK(SparkModelBatchEngineReopenAdmission(engine) == SPARK_STATUS_OK,"latch: a new rank session clears the latched failure");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioPartialCopyCapacity(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment bounded = *deployment;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchSubmitRequest request = {0};
	SparkModelBatchRequestHandle handle = 0u;
	uint32_t prompt[4] = {11u,12u,13u,14u};
	MockResidentClientReset();
	bounded.runtime_limits.max_active_sequence_count = 1u;
	bounded.runtime_limits.kv_physical_page_capacity = 1u;
	bounded.runtime_limits.output_vocabulary = TEST_MODEL_RESIDENT_OUTPUT_VOCABULARY;
	engine = TestConnect(&bounded,&state,runtime_root);
	if ( engine == 0 )
		return;
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.top_p = 1.0f;
	request.request_id = request.sequence_id = 1u;
	request.prompt_token_ids = prompt;
	request.prompt_token_count = 3u;
	request.output_token_budget = 2u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_CAPACITY_EXCEEDED && handle == 0u,
		"partial capacity: immutable prompt append requires a copy page");
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,701u,1u,prompt,3u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(state.completed_events[1] == 1u,"partial capacity: seed fits one page");
	TestSubmitPrompt(engine,2u,702u,1u,prompt,4u);
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.token_events[2] == 1u && state.cached_tokens[2] == 0u,
		"partial capacity: a mid-block hit whose copy page does not fit falls back to its whole blocks and recomputes the rest");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioMeasurements(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t prompt[8] = {11u,12u,13u,14u,15u,16u,17u,18u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	MockResidentClientReset();
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,800u,1u,prompt,4u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.prefix_miss_count == 1u && view.prefix_hit_count == 0u && view.first_token_count == 1u,"measure: a cold prompt counts one miss and one first token");
	CHECK(view.ttft_ns_total != 0u && view.ttft_ns_total == view.ttft_ns_maximum && view.queue_ns_total + view.prefill_ns_total == view.ttft_ns_total,"measure: queue and prefill split the first-token latency");
	CHECK(state.first_dispatch_ns[1] >= state.accepted_ns[1] && state.first_token_ns[1] >= state.first_dispatch_ns[1] && state.accepted_ns[1] != 0u,"measure: the token event carries the request's first dispatch time");
	TestSubmitPrompt(engine,2u,801u,1u,prompt,8u);
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.prefix_hit_count == 1u && view.prefix_hit_token_count == 4u && view.prefix_miss_count == 1u && view.first_token_count == 2u,"measure: a shared prefix counts one hit with its cached tokens");
	CHECK(view.rejected_lane_count == 0u && view.rejected_submission_count_by_status[SPARK_STATUS_BUSY] == 0u,"measure: an unrejected run counts no rejections");
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_BUSY);
	TestSubmitPrompt(engine,3u,802u,1u,prompt,3u);
	TestDrive(engine,20u);
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_OK);
	TestDriveUntilTerminal(engine,&state,3u,400u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.rejected_submission_count_by_status[SPARK_STATUS_BUSY] != 0u && view.rejected_lane_count == view.rejected_submission_count_by_status[SPARK_STATUS_BUSY] && view.stale_prefix_recompute_count == 0u,"measure: a BUSY rank counts its rejected waves by status");
	CHECK(state.completed_events[3] == 1u && view.prefix_miss_count == 2u && view.first_token_count == 3u,"measure: retried waves count the prefix outcome once");
	CHECK(state.first_dispatch_ns[3] >= state.accepted_ns[3] + UINT64_C(10000000),"measure: BUSY retry time before admission is booked as queue, not prefill");
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_EVICT_DENIED);
	TestSubmitPrompt(engine,4u,803u,1u,prompt,3u);
	TestDrive(engine,20u);
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_OK);
	TestDriveUntilTerminal(engine,&state,4u,400u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.rejected_submission_count_by_status[SPARK_STATUS_EVICT_DENIED] != 0u &&
		state.completed_events[4] == 1u,"measure: a wave a rank's weightd could not make room for is retried like BUSY and completes");
	SparkModelBatchEngineDestroy(engine);
}

static uint32_t TestFindLane(uint64_t request_id,uint64_t position,uint32_t prefix_tokens,SparkModelServingLane *found)
{
	SparkModelServingLane lane;
	uint32_t index;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
		if ( lane.request_id == request_id && lane.sequence_position == position && lane.cache_prefix_token_count == prefix_tokens )
		{
			*found = lane;
			return(1u);
		}
	return(0u);
}

static void TestScenarioStalePrefixRecomputes(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t prompt[8] = {11u,12u,13u,14u,15u,16u,17u,18u},plain_a[3] = {31u,32u,33u},plain_b[3] = {41u,42u,43u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	SparkModelServingLane canonical = {0},stale = {0},rebuilt = {0},reused = {0};
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,900u,1u,prompt,4u);
	CHECK(TestWaitLane(engine,1u,0u,&canonical) != 0u && canonical.cache_publish_token_count == 4u,"stale: capture the canonical first block identity");
	TestDriveUntilTerminal(engine,&state,1u,400u);
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_NOT_FOUND,1u);
	TestSubmitPrompt(engine,2u,901u,1u,prompt,8u);
	TestSubmitPrompt(engine,3u,902u,1u,plain_a,3u);
	TestSubmitPrompt(engine,4u,903u,1u,plain_b,3u);
	TestDriveUntilTerminal(engine,&state,4u,800u);
	CHECK(state.completed_events[2] == 1u && state.completed_events[3] == 1u && state.completed_events[4] == 1u && state.error_events[2] + state.error_events[3] + state.error_events[4] == 0u,"stale: a stale prefix hint fails no lane of its wave");
	CHECK(state.token_events[2] == 1u && state.token_events[3] == 1u && state.token_events[4] == 1u,"stale: every lane of the rejected wave emits its token exactly once");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.rejected_submission_count_by_status[SPARK_STATUS_NOT_FOUND] == 1u && view.rejected_lane_count == 3u && view.stale_prefix_recompute_count == 1u,"stale: one rejected wave of three lanes recomputes one prefix");
	CHECK(state.stale_recomputes[2] == 1u && state.stale_recomputes[3] == 0u && state.stale_recomputes[4] == 0u && state.cached_tokens[2] == 0u,"stale: only the prefix lane is reset and reports no cached tokens");
	CHECK(TestFindLane(2u,4u,4u,&stale) != 0u && (stale.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u,"stale: the rejected lane carried the cached prefix");
	{
		SparkModelServingCacheIdentity first_block = {0};
		CHECK(TestFindLane(2u,0u,0u,&rebuilt) != 0u && (rebuilt.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) == 0u && rebuilt.cache_publish_token_count == 8u &&
			rebuilt.cache_block_identity_count == 1u && MockResidentClientIdentityLog(rebuilt.cache_block_identity_first,&first_block) != 0u &&
			memcmp(&first_block,&canonical.cache_publish_identity,sizeof(canonical.cache_publish_identity)) == 0,"stale: the recompute starts at position zero and republishes the canonical block inside its span");
	}
	TestSubmitPrompt(engine,5u,904u,1u,prompt,8u);
	TestDriveUntilTerminal(engine,&state,5u,400u);
	CHECK(state.completed_events[5] == 1u && state.cached_tokens[5] == 4u && TestFindLane(5u,4u,4u,&reused) != 0u && memcmp(&reused.cache_prefix_identity,&canonical.cache_publish_identity,sizeof(canonical.cache_publish_identity)) == 0,"stale: the republished block serves the next hit");
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_BUSY,1u);
	TestSubmitPrompt(engine,6u,905u,1u,prompt,8u);
	TestDriveUntilTerminal(engine,&state,6u,400u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.rejected_submission_count_by_status[SPARK_STATUS_BUSY] == 1u && view.stale_prefix_recompute_count == 1u,"stale: BUSY keeps its backoff retry and recomputes nothing");
	CHECK(state.completed_events[6] == 1u && state.cached_tokens[6] == 4u && state.stale_recomputes[6] == 0u,"stale: a BUSY-rejected hit still completes from its prefix");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioStalePrefixIsolatesLanes(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t prompt_a[8] = {11u,12u,13u,14u,15u,16u,17u,18u},prompt_b[8] = {51u,52u,53u,54u,55u,56u,57u,58u},plain[3] = {61u,62u,63u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	SparkModelServingLane lane = {0};
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,920u,1u,prompt_a,4u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	TestSubmitPrompt(engine,2u,921u,1u,prompt_b,4u);
	TestDriveUntilTerminal(engine,&state,2u,400u);
	MockResidentClientScriptStalePrefixRequest(1u,3u);
	TestSubmitPrompt(engine,3u,922u,1u,prompt_a,8u);
	TestSubmitPrompt(engine,4u,923u,1u,prompt_b,8u);
	TestSubmitPrompt(engine,5u,924u,1u,plain,3u);
	TestDriveUntilTerminal(engine,&state,5u,800u);
	MockResidentClientScriptStalePrefixRequest(1u,0u);
	CHECK(state.completed_events[3] == 1u && state.completed_events[4] == 1u && state.completed_events[5] == 1u && state.error_events[3] + state.error_events[4] + state.error_events[5] == 0u,"stale isolate: every lane of a wave with two prefix lanes completes");
	CHECK(state.stale_recomputes[3] == 1u && state.cached_tokens[3] == 0u,"stale isolate: the stale prefix lane alone is recomputed");
	CHECK(state.stale_recomputes[4] == 0u && state.cached_tokens[4] == 4u && TestFindLane(4u,4u,4u,&lane) != 0u,"stale isolate: the valid prefix lane keeps its prefix");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.stale_prefix_recompute_count == 1u && view.stale_prefix_isolation_count == 1u && view.rejected_submission_count_by_status[SPARK_STATUS_NOT_FOUND] == 2u,"stale isolate: one isolation, then one single-lane NOT_FOUND tombstones exactly one prefix");
	CHECK(view.prefix_hit_count == 1u && view.prefix_miss_count == 4u,"stale isolate: hits count only admitted prefix waves");
	TestSubmitPrompt(engine,6u,925u,1u,prompt_b,8u);
	TestDriveUntilTerminal(engine,&state,6u,400u);
	CHECK(state.completed_events[6] == 1u && state.cached_tokens[6] == 4u,"stale isolate: the untouched prefix still serves the next hit");
	SparkModelBatchEngineDestroy(engine);
}

static uint32_t TestLaneLogEdge(uint64_t request_id,uint32_t last)
{
	SparkModelServingLane lane;
	uint32_t index,found = UINT32_MAX;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
		if ( lane.request_id == request_id && (found == UINT32_MAX || last != 0u) )
			found = index;
	return(found);
}

static void TestScenarioSharedPrefixReservation(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment bounded = *deployment;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t shared_a[18],shared_b[18],other[12],whole[36],index;
	for (index=0u; index<16u; index++)
		shared_a[index] = shared_b[index] = 100u + index;
	shared_a[16] = 201u;
	shared_a[17] = 202u;
	shared_b[16] = 211u;
	shared_b[17] = 212u;
	for (index=0u; index<12u; index++)
		other[index] = 300u + index;
	for (index=0u; index<36u; index++)
		whole[index] = 400u + index;
	MockResidentClientReset();
	bounded.runtime_limits.kv_physical_page_capacity = 9u;
	bounded.runtime_limits.output_vocabulary = TEST_MODEL_RESIDENT_OUTPUT_VOCABULARY;
	engine = TestConnectRows(&bounded,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,960u,1u,shared_a,16u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	TestSubmitPrompt(engine,2u,961u,4u,shared_a,18u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u,"shared reservation: the first sharer of the cached prefix is bound and holds its pages");
	TestSubmitPrompt(engine,3u,962u,8u,shared_b,18u);
	TestDriveUntilTerminal(engine,&state,2u,800u);
	CHECK(state.completed_events[2] == 1u && state.cached_tokens[2] == 16u,"shared reservation: the holder reuses the cached 16-token prefix");
	CHECK(TestLaneLogEdge(3u,0u) < TestLaneLogEdge(2u,1u),"shared reservation: the second request is bound beside the first, reserving 6 + 3 of 9 pages, where charging its whole prompt (6 + 7) would wait for the first to finish");
	TestSubmitPrompt(engine,4u,963u,1u,other,12u);
	TestDriveUntilTerminal(engine,&state,4u,800u);
	CHECK(state.completed_events[3] == 1u && state.cached_tokens[3] == 16u && state.completed_events[4] == 1u && state.error_events[3] + state.error_events[4] == 0u,"shared reservation: the sharer reuses the same prefix and it and a later request complete");
	CHECK(TestLaneLogEdge(4u,0u) > TestLaneLogEdge(3u,1u),"shared reservation: when the holder finishes first the sharer inherits the shared pages, so a 3-page request waits (7 + 3 > 9)");
	TestSubmitPrompt(engine,5u,964u,1u,whole,36u);
	TestDriveUntilTerminal(engine,&state,5u,800u);
	CHECK(state.completed_events[5] == 1u,"shared reservation: every page is returned, so a request needing all 9 pages is admitted");
	TestSubmitPrompt(engine,6u,965u,4u,shared_a,18u);
	CHECK(TestWaitFirstRequestLane(engine,6u,&lane) != 0u,"shared reservation: a new holder of the cached prefix is bound");
	MockResidentClientScriptStalePrefixRequest(1u,7u);
	TestSubmitPrompt(engine,7u,966u,8u,shared_b,18u);
	TestDriveUntilTerminal(engine,&state,7u,800u);
	MockResidentClientScriptStalePrefixRequest(1u,0u);
	CHECK(state.completed_events[6] == 1u && state.error_events[6] == 0u,"shared reservation: the holder completes when a sharer's prefix turns stale");
	CHECK(state.error_events[7] == 1u && state.token_events[7] == 0u && state.stale_recomputes[7] == 1u,"shared reservation: a sharer whose shared prefix is gone and whose own copy does not fit beside the holder (6 + 7 > 9) fails instead of overcommitting the pages");
	TestSubmitPrompt(engine,8u,967u,1u,whole,36u);
	TestDriveUntilTerminal(engine,&state,8u,800u);
	CHECK(state.completed_events[8] == 1u,"shared reservation: the failed sharer returns its pages too");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioSharedMidBlockPrefixDecode(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment bounded = *deployment;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	uint32_t seed[18],first[20],second[20],index,decode_lanes;
	for (index=0u; index<18u; index++)
		seed[index] = first[index] = second[index] = 700u + index;
	first[18] = 801u;
	first[19] = 802u;
	second[18] = 811u;
	second[19] = 812u;
	MockResidentClientReset();
	bounded.runtime_limits.kv_physical_page_capacity = 10u;
	bounded.runtime_limits.output_vocabulary = TEST_MODEL_RESIDENT_OUTPUT_VOCABULARY;
	engine = TestConnectRows(&bounded,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,970u,1u,seed,18u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	(void)MockResidentClientTakeMaxDecodeLanes();
	TestSubmitPrompt(engine,2u,971u,6u,first,20u);
	TestSubmitPrompt(engine,3u,972u,6u,second,20u);
	TestDriveUntilTerminal(engine,&state,3u,800u);
	decode_lanes = MockResidentClientTakeMaxDecodeLanes();
	CHECK(state.completed_events[2] == 1u && state.completed_events[3] == 1u && state.error_events[2] + state.error_events[3] == 0u &&
		state.cached_tokens[2] == 18u && state.cached_tokens[3] == 18u,"shared mid-block prefix: both requests resume from the cached 18 tokens, four whole blocks and a copied tail, and complete");
	CHECK(decode_lanes == 2u,"shared mid-block prefix: the two requests decode in one wave, the four shared blocks counted once (4 + 3 + 3 of 10 pages), where charging each its whole context (7 + 7) would decode them one at a time");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioSharedBlocksAcrossChains(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment bounded = *deployment;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	uint32_t document[16],first[20],second[20],index,decode_lanes;
	for (index=0u; index<16u; index++)
		document[index] = first[index] = second[index] = 1400u + index;
	first[16] = 1501u;
	first[17] = 1502u;
	first[18] = 1503u;
	first[19] = 1504u;
	second[16] = 1601u;
	second[17] = 1602u;
	second[18] = 1603u;
	second[19] = 1604u;
	MockResidentClientReset();
	bounded.runtime_limits.kv_physical_page_capacity = 10u;
	bounded.runtime_limits.output_vocabulary = TEST_MODEL_RESIDENT_OUTPUT_VOCABULARY;
	engine = TestConnectRows(&bounded,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,980u,1u,document,16u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	TestSubmitPrompt(engine,2u,981u,1u,first,18u);
	TestDriveUntilTerminal(engine,&state,2u,400u);
	TestSubmitPrompt(engine,3u,982u,1u,second,18u);
	TestDriveUntilTerminal(engine,&state,3u,400u);
	(void)MockResidentClientTakeMaxDecodeLanes();
	TestSubmitPrompt(engine,4u,983u,6u,first,20u);
	TestSubmitPrompt(engine,5u,984u,6u,second,20u);
	TestDriveUntilTerminal(engine,&state,5u,800u);
	decode_lanes = MockResidentClientTakeMaxDecodeLanes();
	CHECK(state.completed_events[4] == 1u && state.completed_events[5] == 1u && state.error_events[4] + state.error_events[5] == 0u &&
		state.cached_tokens[4] == 18u && state.cached_tokens[5] == 18u,"shared blocks across chains: each turn resumes from its own cached 18-token turn and completes");
	CHECK(decode_lanes == 2u,"shared blocks across chains: two turns whose cached prefixes differ but hold the same four document blocks decode in one wave (4 + 3 + 3 of 10 pages); matching whole prefixes would charge each its 7 pages and decode them one at a time");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioVerificationFailureIsFatal(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t prompt[8] = {11u,12u,13u,14u,15u,16u,17u,18u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,930u,1u,prompt,4u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_VALIDATION_FAILED,1u);
	TestSubmitPrompt(engine,2u,931u,1u,prompt,8u);
	TestDriveUntilTerminal(engine,&state,2u,400u);
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_OK,0u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.stale_prefix_recompute_count == 0u && view.rejected_submission_count_by_status[SPARK_STATUS_VALIDATION_FAILED] == 1u,"validation: VALIDATION_FAILED is never treated as a stale prefix");
	CHECK(state.error_events[2] == 1u && state.completed_events[2] == 0u && state.stale_recomputes[2] == 0u,"validation: the request fails loudly instead of recomputing");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioStalePrefixTerminates(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t prompt[13] = {11u,12u,13u,14u,15u,16u,17u,18u,19u,20u,21u,22u,23u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	SparkModelServingLane lane = {0};
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,16u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,910u,1u,prompt,12u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_NOT_FOUND,10u);
	TestSubmitPrompt(engine,2u,911u,1u,prompt,13u);
	TestDriveUntilTerminal(engine,&state,2u,800u);
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_OK,0u);
	CHECK(state.completed_events[2] == 1u && state.error_events[2] == 0u && state.token_events[2] == 1u,"stale chain: a request whose every cached block is stale still completes once");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.stale_prefix_recompute_count == 3u && state.stale_recomputes[2] == 3u && view.rejected_submission_count_by_status[SPARK_STATUS_NOT_FOUND] == 3u,"stale chain: recomputes stop within the prompt's block count");
	CHECK(TestFindLane(2u,12u,12u,&lane) != 0u && TestFindLane(2u,8u,8u,&lane) != 0u && TestFindLane(2u,4u,4u,&lane) != 0u && TestFindLane(2u,0u,0u,&lane) != 0u,"stale chain: each retry drops exactly the deepest stale block");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRankReturnsDuringProgress(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	TestSubmit(engine,1u,500u,3u);
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientKill(1u);
	TestDrive(engine,20u);
	CHECK( state.total_terminals == 0u,
		"session: a dead rank holds the request without failing it");
	MockResidentClientReviveAfter(1u,1u);
	TestDriveUntilTerminal(engine,&state,1u,2000u);
	CHECK( state.completed_events[1] == 1u && state.error_events[1] == 0u,
		"session: a rank that returns during the engine's own pipeline progress starts a new session before anything is dispatched, and the request completes");
	CHECK( SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.failed_status == SPARK_STATUS_OK,
		"session: the engine is not failed after the rank returned");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRankKilledAndRevived(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	TestSubmit(engine,1u,500u,3u);
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	/* The rank is dead from the start (residentd down, agent respawning). */
	MockResidentClientKill(1u);
	TestDrive(engine,50u);
	CHECK( state.total_terminals == 0u,
		"chaos: a dead rank holds the request without failing it");
	MockResidentClientRevive(1u);
	TestDriveUntilTerminal(engine,&state,1u,2000u);
	CHECK( state.completed_events[1] == 1u && state.error_events[1] == 0u,
		"chaos: request completed once the killed rank revived");
	SparkModelBatchEngineDestroy(engine);
}

/* A rank answering BUSY is transient backpressure, not a fault: the
 * pipeline must NOT fail-stop (that reconnects every rank and resets every
 * engine session, killing all in-flight chains fleet-wide). The request
 * retries and completes; no rank ever reconnects. */
static void TestScenarioBusyRestoreDeadline(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchEngine *engine = 0;
	struct timespec start,now;
	uint64_t elapsed_ns = 0u;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	TestConfigure(&configuration,deployment,&state,runtime_root,4u,8u,0u);
	configuration.inflight_budget_ns = SPARK_MODEL_BATCH_ENGINE_MIN_INFLIGHT_BUDGET_NS;
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK,"busy deadline: connect");
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_BUSY);
	TestSubmit(engine,1u,510u,2u);
	clock_gettime(CLOCK_MONOTONIC,&start);
	while ( state.total_terminals == 0u && elapsed_ns < UINT64_C(5000000000) )
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveAll();
		usleep(5000);
		clock_gettime(CLOCK_MONOTONIC,&now);
		elapsed_ns = (uint64_t)(now.tv_sec - start.tv_sec) * UINT64_C(1000000000) + (uint64_t)now.tv_nsec - (uint64_t)start.tv_nsec;
	}
	CHECK(state.error_events[1] == 1u && elapsed_ns >= SPARK_MODEL_BATCH_ENGINE_MIN_INFLIGHT_BUDGET_NS && elapsed_ns < UINT64_C(5000000000),
		"busy deadline: a rank that stays BUSY fails the request once the in-flight budget passes, not after a retry count");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioPendingRestoreRetries(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine = 0;
	struct timespec start,now;
	uint64_t elapsed_ns = 0u;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	TestConfigure(&configuration,deployment,&state,runtime_root,4u,8u,0u);
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK,"pending restore: connect");
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientScriptSubmitStatusOnce(1u,SPARK_STATUS_PENDING);
	TestSubmit(engine,1u,520u,2u);
	clock_gettime(CLOCK_MONOTONIC,&start);
	while ( state.total_terminals == 0u && elapsed_ns < UINT64_C(5000000000) )
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveAll();
		usleep(1000);
		clock_gettime(CLOCK_MONOTONIC,&now);
		elapsed_ns = (uint64_t)(now.tv_sec - start.tv_sec) * UINT64_C(1000000000) + (uint64_t)now.tv_nsec - (uint64_t)start.tv_nsec;
	}
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u,"pending restore: a rank answering PENDING while it restores is retried and the request completes");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.rejected_submission_count_by_status[SPARK_STATUS_PENDING] == 1u,"pending restore: the PENDING answer is counted once");
	CHECK(state.restore_wait_ns[1] >= UINT64_C(1000000) && state.background_wait_ns[1] == 0u,
		"pending restore: the time from the refused wave to the admitted one is the request's restore wait");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRankBusyBackpressure(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	uint32_t step;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_BUSY);
	TestSubmit(engine,1u,500u,2u);
	for (step=0u; step<50u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine, 8u);
		(void)MockResidentClientDriveAll();
		usleep(2000);
	}
	CHECK( state.total_terminals == 0u,
		"busy: a BUSY rank holds the request without failing it");
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_OK);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	{
		SparkModelBatchEngineView view;
		if ( SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK )
			fprintf(stderr,"DBG busy-end live=%u tokens=%u terminals=%u active_txn=%u submitted=%llu completed=%llu admitted=%llu rejected=%llu\n",
				(unsigned)view.live_request_count,(unsigned)state.token_events[1],
				(unsigned)state.total_terminals,
				(unsigned)view.pipeline.active_transaction_count,
				(unsigned long long)view.pipeline.submitted_count,
				(unsigned long long)view.pipeline.completed_count,
				(unsigned long long)view.pipeline.admitted_count,
				(unsigned long long)view.pipeline.rejected_count);
	}
	CHECK( state.completed_events[1] == 1u && state.error_events[1] == 0u,
		"busy: the request completes once the rank drains");
	{
		uint32_t rank;
		uint32_t reconnected = 0u;
		for (rank=0u; rank<TEST_RANKS; rank++)
			if ( MockResidentClientGeneration(rank) != 1u )
				reconnected = 1u;
		CHECK( reconnected == 0u,
			"busy: no rank reconnected — no pipeline fail-stop on backpressure");
	}
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioInflightExpiryHoldsSlot(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	static const uint32_t prompt[4] = {11u,12u,13u,14u};
	TestBatchState state;
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine = 0;
	uint64_t ids[TEST_RANKS];
	struct timespec start,now;
	uint64_t elapsed_ns = 0u;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	TestConfigure(&configuration,deployment,&state,runtime_root,4u,1u,0u);
	configuration.inflight_budget_ns = SPARK_MODEL_BATCH_ENGINE_MIN_INFLIGHT_BUDGET_NS;
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK,"inflight expiry: connect");
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,1u,530u,2u);
	for (uint32_t step=0u; step<20u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveResults();
		(void)MockResidentClientDriveDecisions();
	}
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
	{
		ids[rank] = MockResidentClientPendingEvent(rank,MOCK_EVENT_COMPLETION,0u);
		CHECK(ids[rank] != 0u,"inflight expiry: the submission is in flight on every rank");
	}
	clock_gettime(CLOCK_MONOTONIC,&start);
	while ( state.error_events[1] == 0u && elapsed_ns < UINT64_C(5000000000) )
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveResults();
		(void)MockResidentClientDriveDecisions();
		usleep(5000);
		clock_gettime(CLOCK_MONOTONIC,&now);
		elapsed_ns = (uint64_t)(now.tv_sec - start.tv_sec) * UINT64_C(1000000000) + (uint64_t)now.tv_nsec - (uint64_t)start.tv_nsec;
	}
	CHECK(state.error_events[1] == 1u,"inflight expiry: the client is failed once the in-flight budget passes");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.live_request_count == 1u,
		"inflight expiry: the request slot stays held while its submission is still in flight");
	CHECK(TestSubmitPromptStatus(engine,2u,531u,2u,prompt,4u) == SPARK_STATUS_BUSY,
		"inflight expiry: a new request cannot take the only slot while it is held");
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
		CHECK(MockResidentClientDeliverEvent(rank,ids[rank],MOCK_EVENT_COMPLETION,SPARK_STATUS_OK,1u) != 0u,
			"inflight expiry: deliver the late completion");
	TestDrive(engine,200u);
	CHECK(state.token_events[1] == 0u && state.error_events[1] == 1u && state.completed_events[1] == 0u,
		"inflight expiry: the late completion emits no token and no second terminal to the expired client");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.live_request_count == 0u,
		"inflight expiry: the slot is released once the submission completes");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioBusyAdmittedPrefillReleases(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	static const uint32_t prompt[4] = {11u,12u,13u,14u};
	TestBatchState state;
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchSubmitRequest request;
	SparkModelBatchRequestHandle handle = 0u;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine = 0;
	uint64_t ids[TEST_RANKS];
	uint32_t releases_before = 0u;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	TestConfigure(&configuration,deployment,&state,runtime_root,4u,1u,0u);
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK,"busy admitted prefill: connect");
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	memset(&request,0,sizeof(request));
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.top_p = 1.0f;
	request.request_id = 1u;
	request.sequence_id = 540u;
	request.prompt_token_ids = prompt;
	request.prompt_token_count = 4u;
	request.output_token_budget = 2u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK,"busy admitted prefill: submit");
	for (uint32_t step=0u; step<20u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveResults();
		(void)MockResidentClientDriveDecisions();
	}
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
	{
		ids[rank] = MockResidentClientPendingEvent(rank,MOCK_EVENT_COMPLETION,0u);
		CHECK(ids[rank] != 0u,"busy admitted prefill: every rank admitted the prefill");
		releases_before += MockResidentClientReleaseSubmissions(rank);
	}
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
		CHECK(MockResidentClientDeliverEvent(rank,ids[rank],MOCK_EVENT_COMPLETION,SPARK_STATUS_BUSY,1u) != 0u,
			"busy admitted prefill: the admitted prefill completes BUSY");
	(void)SparkModelBatchEngineProgress(engine,8u);
	CHECK(SparkModelBatchEngineCancel(engine,handle) == SPARK_STATUS_OK,"busy admitted prefill: cancel while the retry waits");
	TestDrive(engine,200u);
	{
		uint32_t releases_after = 0u;
		for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
			releases_after += MockResidentClientReleaseSubmissions(rank);
		CHECK(releases_after > releases_before,
			"busy admitted prefill: a cancel after an admitted BUSY prefill releases the sequence on the ranks");
	}
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.live_request_count == 0u,
		"busy admitted prefill: the slot is free after the release");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioCancelledInflightPrefillBusy(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	static const uint32_t prompt[4] = {21u,22u,23u,24u};
	TestBatchState state;
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchSubmitRequest request;
	SparkModelBatchRequestHandle handle = 0u;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine = 0;
	uint64_t ids[TEST_RANKS];
	uint32_t submits_before = 0u,releases_before = 0u,submits_after = 0u,releases_after = 0u;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	TestConfigure(&configuration,deployment,&state,runtime_root,4u,1u,0u);
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK,"cancelled busy prefill: connect");
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	memset(&request,0,sizeof(request));
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.top_p = 1.0f;
	request.request_id = 1u;
	request.sequence_id = 560u;
	request.prompt_token_ids = prompt;
	request.prompt_token_count = 4u;
	request.output_token_budget = 2u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK,"cancelled busy prefill: submit");
	for (uint32_t step=0u; step<20u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveResults();
		(void)MockResidentClientDriveDecisions();
	}
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
	{
		ids[rank] = MockResidentClientPendingEvent(rank,MOCK_EVENT_COMPLETION,0u);
		CHECK(ids[rank] != 0u,"cancelled busy prefill: every rank admitted the prefill");
	}
	CHECK(SparkModelBatchEngineCancel(engine,handle) == SPARK_STATUS_PENDING,"cancelled busy prefill: a cancel while the prefill is in flight is pending");
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
	{
		submits_before += MockResidentClientCalls(rank,MOCK_CALL_SUBMIT) + MockResidentClientCalls(rank,MOCK_CALL_PREPARE);
		releases_before += MockResidentClientReleaseSubmissions(rank);
	}
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
		CHECK(MockResidentClientDeliverEvent(rank,ids[rank],MOCK_EVENT_COMPLETION,SPARK_STATUS_BUSY,1u) != 0u,
			"cancelled busy prefill: the admitted prefill completes BUSY");
	TestDriveUntilTerminal(engine,&state,1u,400u);
	TestDrive(engine,50u);
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
	{
		submits_after += MockResidentClientCalls(rank,MOCK_CALL_SUBMIT) + MockResidentClientCalls(rank,MOCK_CALL_PREPARE);
		releases_after += MockResidentClientReleaseSubmissions(rank);
	}
	CHECK(state.cancelled_events[1] == 1u && state.error_events[1] == 1u && state.completed_events[1] == 0u && state.token_events[1] == 0u,
		"cancelled busy prefill: the client gets exactly one CANCELLED and no tokens");
	CHECK(submits_after - submits_before == releases_after - releases_before && releases_after > releases_before,
		"cancelled busy prefill: the cancelled prefill is not submitted again; only its release is");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.live_request_count == 0u && view.inflight_submission_count == 0u,
		"cancelled busy prefill: the slot is free after the release");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioPartiallyAdmittedPrefillReleases(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	uint64_t ids[TEST_RANKS];
	uint32_t releases[TEST_RANKS];
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,1u,560u,2u);
	for (uint32_t step=0u; step<20u; step++)
		(void)SparkModelBatchEngineProgress(engine,8u);
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
	{
		ids[rank] = MockResidentClientPendingEvent(rank,MOCK_EVENT_RESULT,0u);
		releases[rank] = MockResidentClientReleaseSubmissions(rank);
		CHECK(ids[rank] != 0u,"partial admission: the prefill waits for its result on every rank");
	}
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
		CHECK(MockResidentClientDeliverEvent(rank,ids[rank],MOCK_EVENT_RESULT,rank == 1u ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK,1u) != 0u,
			"partial admission: rank 1 fails the prefill result, the others admit it");
	TestDrive(engine,200u);
	CHECK(state.error_events[1] == 1u && state.completed_events[1] == 0u,"partial admission: the request fails once");
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
		CHECK(MockResidentClientReleaseSubmissions(rank) == releases[rank] + 1u,
			"partial admission: the failed prefill is released on every rank, since some of them admitted it");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.live_request_count == 0u,
		"partial admission: the request slot is free after the release");
	TestSubmit(engine,2u,561u,2u);
	TestDriveUntilTerminal(engine,&state,2u,400u);
	CHECK(state.completed_events[2] == 1u && state.error_events[2] == 0u,"partial admission: the next request on the slot completes");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioCompletionBeforeResult(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine = 0;
	SparkModelServingCompletion completion;
	uint64_t ids[TEST_RANKS];
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	TestConfigure(&configuration,deployment,&state,runtime_root,4u,1u,0u);
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK,"early completion: connect");
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,1u,550u,2u);
	for (uint32_t step=0u; step<20u; step++)
		(void)SparkModelBatchEngineProgress(engine,8u);
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
	{
		ids[rank] = MockResidentClientPendingEvent(rank,MOCK_EVENT_RESULT,0u);
		CHECK(ids[rank] != 0u,"early completion: the prefill waits for its result on every rank");
	}
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
	{
		memset(&completion,0,sizeof(completion));
		completion.submission_id = ids[rank];
		completion.status = SPARK_STATUS_OK;
		MockResidentClientFireCompletion(rank,&completion);
	}
	for (uint32_t step=0u; step<50u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		usleep(1000);
	}
	CHECK(state.error_events[1] == 1u,"early completion: the client of the broken submission gets one terminal error");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.inflight_submission_count == 0u && view.live_request_count == 0u,
		"early completion: the broken submission and its request slot are released");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioDriverIoError(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 ) return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmit(engine,1u,500u,2u);
	for (uint32_t step=0u; step<20u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveResults();
		(void)MockResidentClientDriveDecisions();
	}
	for (uint32_t rank=0u; rank<TEST_RANKS; rank++)
	{
		uint64_t id=MockResidentClientPendingEvent(rank,MOCK_EVENT_COMPLETION,0u);
		CHECK(id != 0u,"driver IO fixture reached committed work");
		CHECK(MockResidentClientDeliverEvent(rank,id,MOCK_EVENT_COMPLETION,
			rank == 1u ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK,1u) != 0u,
			"deliver real completion status from each rank");
	}
	TestDrive(engine,200u);
	CHECK(state.error_events[1] == 1u && state.completed_events[1] == 0u && state.token_events[1] == 0u,
		"a driver IO error terminates the request instead of resubmitting inference");
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.live_request_count == 0u,
		"failed driver request releases its request slot");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioEosEarlyStop(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	TestSubmit(engine,1u,500u,8u);
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetTokenStart(154820u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestDriveUntilTerminal(engine,&state,1u,400u);
	CHECK( state.token_events[1] == 1u,
		"eos: generation stopped at the EOS token instead of the budget");
	CHECK( state.completed_events[1] == 1u && state.error_events[1] == 0u,
		"eos: the request completed cleanly on EOS");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioTwoRequestsRankDies(const SparkModelResidentDeployment *deployment, const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	TestSubmit(engine,1u,500u,3u);
	TestSubmit(engine,2u,501u,3u);
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestDrive(engine,20u);
	MockResidentClientKill(0u);
	TestDrive(engine,30u);
	MockResidentClientRevive(0u);
	TestDriveUntilTerminal(engine,&state,2u,2000u);
	CHECK( state.completed_events[1] == 1u && state.error_events[1] == 0u,
		"chaos: first concurrent request completed across the rank death");
	CHECK( state.completed_events[2] == 1u && state.error_events[2] == 0u,
		"chaos: second concurrent request completed across the rank death");
	SparkModelBatchEngineDestroy(engine);
}

static uint64_t TestNowNs(void)
{
	struct timespec now;
	assert(clock_gettime(CLOCK_MONOTONIC,&now) == 0);
	return((uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec);
}

static void TestScenarioEventDeadlines(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state;
	SparkModelBatchEngine *engine;
	uint64_t deadline,now;
	uint32_t step;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnect(deployment,&state,runtime_root);
	if ( engine == 0 )
		return;
	CHECK(SparkModelBatchEngineNextProgressNs(engine) == 0u,"idle engine has no polling deadline");
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_BUSY);
	TestSubmit(engine,1u,901u,2u);
	CHECK(SparkModelBatchEngineNextProgressNs(engine) == 1u,"new submission is immediately runnable");
	CHECK(SparkModelBatchEngineProgress(engine,8u) == SPARK_STATUS_OK,"dispatch for deadline test");
	CHECK(SparkModelBatchEngineNextProgressNs(engine) > TestNowNs() + UINT64_C(1000000000),"inflight math waits for socket completion or actual timeout");
	deadline = 0u;
	for (step=0u; step<16u; step++)
	{
		(void)MockResidentClientDriveAll();
		CHECK(SparkModelBatchEngineProgress(engine,8u) == SPARK_STATUS_OK,"prepare rejection drains for retry");
		now = TestNowNs();
		deadline = SparkModelBatchEngineNextProgressNs(engine);
		if ( deadline > now && deadline - now <= UINT64_C(320000000) )
			break;
	}
	CHECK(step < 16u,"BUSY advertises a finite retry deadline without polling");
	if ( step < 16u )
	{
		struct timespec delay;
		uint64_t remaining = deadline - now + UINT64_C(1000000);
		delay.tv_sec = (time_t)(remaining / UINT64_C(1000000000));
		delay.tv_nsec = (long)(remaining % UINT64_C(1000000000));
		CHECK(SparkModelBatchEngineNextProgressNs(engine) == deadline,"reading readiness does not extend retry time");
		MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_OK);
		nanosleep(&delay,0);
		TestDriveUntilTerminal(engine,&state,1u,400u);
		CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u,"deadline wake resumes and completes request");
		CHECK(SparkModelBatchEngineProgress(engine,8u) == SPARK_STATUS_OK,"drain terminal progress");
		CHECK(SparkModelBatchEngineNextProgressNs(engine) == 0u,"drained engine returns to event-only wait");
	}
	SparkModelBatchEngineDestroy(engine);
}

static void TestLoadVariantDeployment(const char *runtime_root,const char *name,const char *adapter_path,char *path,size_t path_bytes,SparkModelResidentDeployment *deployment)
{
	(void)snprintf(path,path_bytes,"%s/mock-batch-deployment-%s.json",runtime_root,name);
	TestWriteDeployment(path,runtime_root,adapter_path);
	assert(SparkModelResidentDeploymentLoad(path,deployment) == SPARK_STATUS_OK);
	deployment->eos_token_count = 1u;
	deployment->eos_token_ids[0] = 154820u;
}

static uint32_t TestLongestPrefillChunk(uint64_t request_id,uint32_t prompt_count)
{
	SparkModelServingLane lane;
	uint32_t index,longest = 0u;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
		if ( lane.request_id == request_id && lane.context_token_count > lane.sequence_position && lane.context_token_count <= prompt_count &&
			lane.context_token_count - lane.sequence_position > longest )
			longest = lane.context_token_count - lane.sequence_position;
	return(longest);
}

static uint32_t TestPrefillBlockIdentities(uint64_t request_id,const uint32_t *prompt,uint32_t block,uint32_t prompt_count)
{
	SparkModelServingLane lane;
	SparkModelServingCacheIdentity logged;
	SparkSha256Context context;
	uint8_t expected[32];
	uint32_t index,identity,boundary,checked;
	checked = 0u;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
	{
		if ( lane.request_id != request_id || lane.context_token_count <= lane.sequence_position || lane.context_token_count > prompt_count )
			continue;
		if ( lane.cache_block_identity_count != (lane.context_token_count - 1u) / block - (uint32_t)lane.sequence_position / block )
			return(UINT32_MAX);
		for (identity=0u; identity<lane.cache_block_identity_count; identity++)
		{
			boundary = ((uint32_t)lane.sequence_position / block + 1u + identity) * block;
			SparkSha256Initialize(&context);
			SparkSha256Update(&context,prompt,(size_t)boundary * sizeof(prompt[0]));
			SparkSha256Finalize(&context,expected);
			if ( MockResidentClientIdentityLog(lane.cache_block_identity_first + identity,&logged) == 0u || memcmp(logged.sha256,expected,sizeof(expected)) != 0 )
				return(UINT32_MAX);
			checked++;
		}
	}
	return(checked);
}

static uint32_t TestPrefillSpans(uint64_t request_id,uint32_t prompt_count,uint32_t *spans,uint32_t capacity)
{
	SparkModelServingLane lane;
	uint32_t index,count = 0u;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u && count<capacity; index++)
		if ( lane.request_id == request_id && lane.context_token_count > lane.sequence_position && lane.context_token_count <= prompt_count )
			spans[count++] = lane.context_token_count - lane.sequence_position;
	return(count);
}

static void TestScenarioCapacityRefusedPrefill(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t expected[6] = {8u,4u,4u,4u,4u,2u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	uint32_t prompt[18],spans[16],count,index;
	for (index=0u; index<18u; index++)
		prompt[index] = 50u + index;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,670u,1u,prompt,18u);
	MockResidentClientScriptSubmitStatusOnce(1u,SPARK_STATUS_CAPACITY_EXCEEDED);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	count = TestPrefillSpans(1u,18u,spans,16u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u && SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK &&
		view.rejected_submission_count_by_status[SPARK_STATUS_CAPACITY_EXCEEDED] == 1u,"capacity refusal: a refused multi-block prefill is requeued and the request completes");
	CHECK(count == 6u && memcmp(spans,expected,sizeof(expected)) == 0,"capacity refusal: the requeued prefill continues in spans half the refused size, still on block boundaries");
	TestSubmitPrompt(engine,2u,671u,1u,prompt,3u);
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_CAPACITY_EXCEEDED);
	TestDriveUntilTerminal(engine,&state,2u,800u);
	MockResidentClientScriptSubmitStatus(1u,SPARK_STATUS_OK);
	CHECK(state.error_events[2] == 1u && state.token_events[2] == 0u,"capacity refusal: a refused span of one block or less fails the request instead of retrying forever");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioMultiBlockPrefill(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	uint32_t prompt[18],index;
	for (index=0u; index<18u; index++)
		prompt[index] = 30u + index;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,660u,1u,prompt,18u);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	CHECK(state.completed_events[1] == 1u,"multi-block prefill: the prompt completes");
	CHECK(TestPrefillChunksAreCanonical(1u,4u,18u) == 3u && TestLongestPrefillChunk(1u,18u) == 8u,"multi-block prefill: every adapter gets lanes spanning whole cache blocks up to the row budget, ending on a block boundary or the prompt end");
	CHECK(TestPrefillBlockIdentities(1u,prompt,4u,18u) == 2u,"multi-block prefill: each block boundary inside a span carries the identity of the prompt prefix it closes");
	SparkModelBatchEngineDestroy(engine);
}

static uint32_t TestPrefillPublishes(uint64_t request_id,uint32_t prompt_count,uint32_t *ends,uint32_t *stateful,uint32_t capacity)
{
	SparkModelServingLane lane;
	uint32_t index,count = 0u;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u && count<capacity; index++)
		if ( lane.request_id == request_id && lane.context_token_count > lane.sequence_position && lane.context_token_count <= prompt_count &&
			(lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u )
		{
			ends[count] = lane.cache_publish_token_count;
			stateful[count++] = (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) == 0u ? 1u : 0u;
		}
	return(count);
}

static uint32_t TestRowTargets(uint64_t request_id,uint32_t prompt_count,uint32_t *targets,uint32_t capacity,uint32_t *decode_exact)
{
	SparkModelServingLane lane;
	uint32_t index,count = 0u;
	*decode_exact = 1u;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
	{
		if ( lane.request_id != request_id || lane.context_token_count <= lane.sequence_position )
			continue;
		if ( lane.context_token_count <= prompt_count && count < capacity )
			targets[count++] = lane.state_target_token_count;
		else if ( lane.context_token_count > prompt_count && lane.state_target_token_count != lane.context_token_count )
			*decode_exact = 0u;
	}
	return(count);
}

static SparkStatus TestSubmitWithCachePoints(SparkModelBatchEngine *engine,uint64_t request_id,uint64_t sequence_id,const uint32_t *prompt,uint32_t prompt_count,
	const uint32_t *points,uint32_t point_count)
{
	SparkModelBatchSubmitRequest request;
	SparkModelBatchRequestHandle handle = 0;
	memset(&request,0,sizeof(request));
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.top_p = 1.0f;
	request.request_id = request_id;
	request.sequence_id = sequence_id;
	request.prompt_token_ids = prompt;
	request.prompt_token_count = prompt_count;
	request.output_token_budget = 1u;
	request.drafts_disabled = TestDraftsDisabled;
	request.cache_point_count = point_count;
	memcpy(request.cache_points,points,(size_t)point_count * sizeof(points[0]));
	return(SparkModelBatchEngineSubmit(engine,&request,&handle));
}

static void TestScenarioDeclaredCachePoint(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t points[2] = {10u,18u},backwards[2] = {9u,5u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t first[18],second[18],ends[8],stateful[8],count,index,kept_at_block = 0u;
	for (index=0u; index<18u; index++)
		first[index] = second[index] = 700u + index;
	second[10] = 9u;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	CHECK(TestSubmitWithCachePoints(engine,2u,791u,first,18u,backwards,2u) == SPARK_STATUS_INVALID_ARGUMENT,"declared cache point: points out of order are refused");
	CHECK(TestSubmitWithCachePoints(engine,3u,792u,first,18u,points,2u) == SPARK_STATUS_OK,
		"declared cache point: a prompt may name where its shared prefix ends, and a point at its end is ignored, since that state is kept anyway");
	TestDriveUntilTerminal(engine,&state,3u,800u);
	count = TestPrefillPublishes(3u,18u,ends,stateful,8u);
	for (index=0u; index<count; index++)
		kept_at_block |= ends[index] == 8u && stateful[index] != 0u ? 1u : 0u;
	CHECK(kept_at_block != 0u,"declared cache point: a prefill wave ends at the block boundary below the point and its publish keeps the state");
	TestSubmitPrompt(engine,4u,793u,1u,second,18u);
	CHECK(TestWaitFirstRequestLane(engine,4u,&lane) != 0u && lane.cache_prefix_token_count == 8u,
		"declared cache point: a prompt that shares the prefix but diverges before the stride resumes at the point instead of recomputing");
	TestDriveUntilTerminal(engine,&state,4u,800u);
	CHECK(state.error_events[3] == 0u && state.error_events[4] == 0u && state.completed_events[4] == 1u,"declared cache point: both requests complete");
	{
		SparkModelBatchSubmitRequest warm = {0};
		SparkModelBatchRequestHandle handle = {0};
		uint32_t third[22],warm_ends[8],warm_stateful[8],warm_count,split_at_16 = 0u;
		for (index=0u; index<22u; index++)
			third[index] = index < 12u ? first[index] : 900u + index;
		warm.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
		warm.descriptor_bytes = sizeof(warm);
		warm.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
		warm.top_p = 1.0f;
		warm.request_id = 5u;
		warm.sequence_id = 794u;
		warm.prompt_token_ids = third;
		warm.prompt_token_count = 22u;
		warm.output_token_budget = 1u;
		warm.drafts_disabled = TestDraftsDisabled;
		warm.cache_point_count = 1u;
		warm.cache_points[0] = 16u;
		warm.cache_point_min_advance = 8u;
		CHECK(SparkModelBatchEngineSubmit(engine,&warm,&handle) == SPARK_STATUS_OK,
			"declared cache point: warm follow-up with soft min_advance submits");
		TestDriveUntilTerminal(engine,&state,5u,800u);
		warm_count = TestPrefillPublishes(5u,22u,warm_ends,warm_stateful,8u);
		for (index=0u; index<warm_count; index++)
			split_at_16 |= warm_ends[index] == 16u && warm_stateful[index] != 0u ? 1u : 0u;
		CHECK(state.error_events[5] == 0u && state.completed_events[5] == 1u && state.cached_tokens[5] == 12u && split_at_16 == 0u,
			"declared cache point: soft chat checkpoint within min_advance of resumed prefix does not force an extra prefill split");
	}
	{
		SparkModelBatchSubmitRequest soft = {0};
		SparkModelBatchRequestHandle handle = {0};
		uint32_t cold[16],ext[18],soft_ends[8],soft_stateful[8],soft_count,kept_at_13 = 0u;
		for (index=0u; index<16u; index++)
			cold[index] = 1100u + index;
		for (index=0u; index<18u; index++)
			ext[index] = index < 14u ? cold[index] : 1400u + index;
		soft.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
		soft.descriptor_bytes = sizeof(soft);
		soft.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
		soft.top_p = 1.0f;
		soft.request_id = 6u;
		soft.sequence_id = 795u;
		soft.prompt_token_ids = cold;
		soft.prompt_token_count = 16u;
		soft.output_token_budget = 1u;
		soft.drafts_disabled = TestDraftsDisabled;
		soft.cache_point_count = 1u;
		soft.cache_points[0] = 13u;
		soft.cache_point_min_advance = 8u;
		CHECK(SparkModelBatchEngineSubmit(engine,&soft,&handle) == SPARK_STATUS_OK,
			"declared cache point: cold prompt with sub-block soft chat checkpoint submits");
		TestDriveUntilTerminal(engine,&state,6u,800u);
		soft_count = TestPrefillPublishes(6u,16u,soft_ends,soft_stateful,8u);
		for (index=0u; index<soft_count; index++)
			kept_at_13 |= soft_ends[index] == 13u && soft_stateful[index] != 0u ? 1u : 0u;
		CHECK(state.error_events[6] == 0u && state.completed_events[6] == 1u && kept_at_13 != 0u,
			"declared cache point: sub-block soft chat checkpoint publishes stateful resume point without rounding down to block boundary");
		TestSubmitPrompt(engine,7u,796u,1u,cold,16u);
		CHECK(TestWaitFirstRequestLane(engine,7u,&lane) != 0u && lane.cache_prefix_token_count == 15u,
			"declared cache point: exact replay still resumes at prompt checkpoint when sub-block soft chat point sits in same block");
		TestDriveUntilTerminal(engine,&state,7u,800u);
		TestSubmitPrompt(engine,8u,797u,1u,ext,18u);
		CHECK(TestWaitFirstRequestLane(engine,8u,&lane) != 0u && lane.cache_prefix_token_count == 13u,
			"declared cache point: extended follow-up resumes at exact sub-block soft chat checkpoint instead of block floor");
		TestDriveUntilTerminal(engine,&state,8u,800u);
		CHECK(state.error_events[7] == 0u && state.completed_events[7] == 1u &&
			state.error_events[8] == 0u && state.completed_events[8] == 1u,
			"declared cache point: exact and extended follow-ups after sub-block soft chat checkpoint both complete");
	}
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRecurrentAutoBranchCheckpoint(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t turn1[11],turn2[11],turn3[11],ends[8],stateful[8],count,index,kept_at_8 = 0u;
	for (index=0u; index<11u; index++)
		turn1[index] = turn2[index] = turn3[index] = 800u + index;
	turn2[9] = 900u;
	turn3[9] = 901u;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,850u,1u,turn1,11u);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	count = TestPrefillPublishes(1u,11u,ends,stateful,8u);
	for (index=0u; index<count; index++)
		kept_at_8 |= ends[index] == 8u && stateful[index] != 0u ? 1u : 0u;
	CHECK(kept_at_8 == 0u,"auto branch checkpoint: cold single-turn prompt adds no extra checkpoint before prompt end");
	TestSubmitPrompt(engine,2u,851u,1u,turn2,11u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.cache_prefix_token_count == 0u,
		"auto branch checkpoint: first branch before stride recomputes from 0");
	TestDriveUntilTerminal(engine,&state,2u,800u);
	count = TestPrefillPublishes(2u,11u,ends,stateful,8u);
	for (index=0u; index<count; index++)
		kept_at_8 |= ends[index] == 8u && stateful[index] != 0u ? 1u : 0u;
	CHECK(kept_at_8 != 0u,"auto branch checkpoint: first branch automatically checkpoints its block-aligned shared prefix");
	TestSubmitPrompt(engine,3u,852u,1u,turn3,11u);
	CHECK(TestWaitFirstRequestLane(engine,3u,&lane) != 0u && lane.cache_prefix_token_count == 8u,
		"auto branch checkpoint: subsequent branch immediately resumes at the auto-checkpointed branch boundary");
	TestDriveUntilTerminal(engine,&state,3u,800u);
	CHECK(state.error_events[1] == 0u && state.error_events[2] == 0u && state.error_events[3] == 0u &&
		state.completed_events[3] == 1u && state.cached_tokens[3] == 8u,
		"auto branch checkpoint: all three turns complete and turn 3 reports 8 cached tokens");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRecurrentCheckpoints(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t expected_spans[4] = {8u,4u,5u,1u},expected_ends[4] = {8u,12u,17u,18u},expected_stateful[4] = {0u,1u,1u,0u};
	static const uint32_t expected_targets[4] = {12u,12u,17u,18u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t prompt[18],diverge_late[18],diverge_early[18],extended[26],spans[8],ends[8],stateful[8],targets[8],count,index,decode_exact;
	for (index=0u; index<18u; index++)
		prompt[index] = diverge_late[index] = diverge_early[index] = 300u + index;
	diverge_late[14] = 9u;
	diverge_early[10] = 9u;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,690u,6u,prompt,18u);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u && state.token_events[1] == 6u,"recurrent checkpoints: a deferred-publication decode across a block boundary completes");
	count = TestPrefillSpans(1u,18u,spans,8u);
	CHECK(state.completed_events[1] == 1u && count == 4u && memcmp(spans,expected_spans,sizeof(expected_spans)) == 0,"recurrent checkpoints: prefill spans stop at the checkpoint stride and one token before the prompt end, so the last wave is one row");
	count = TestPrefillPublishes(1u,18u,ends,stateful,8u);
	CHECK(count == 4u && memcmp(ends,expected_ends,sizeof(expected_ends)) == 0 && memcmp(stateful,expected_stateful,sizeof(expected_stateful)) == 0,"recurrent checkpoints: every wave end is published but only the stride and the token before the prompt end keep state");
	count = TestRowTargets(1u,18u,targets,8u,&decode_exact);
	CHECK(count == 4u && memcmp(targets,expected_targets,sizeof(expected_targets)) == 0 && decode_exact != 0u,"recurrent checkpoints: each prefill lane names the next position whose state is kept or the prompt end, and decode lanes name their own context");
	TestSubmitPrompt(engine,2u,691u,1u,prompt,18u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.cache_prefix_token_count == 17u,"recurrent checkpoints: a repeated prompt resumes one token before its end");
	TestDriveUntilTerminal(engine,&state,2u,800u);
	TestSubmitPrompt(engine,3u,692u,1u,diverge_late,18u);
	CHECK(TestWaitFirstRequestLane(engine,3u,&lane) != 0u && lane.cache_prefix_token_count == 12u,"recurrent checkpoints: a prompt that diverges after the stride resumes at the stride checkpoint");
	TestDriveUntilTerminal(engine,&state,3u,800u);
	for (index=0u; index<8u; index++)
		extended[18u + index] = 600u + index;
	memcpy(extended,prompt,sizeof(prompt));
	TestSubmitPrompt(engine,5u,694u,1u,extended,26u);
	CHECK(TestWaitFirstRequestLane(engine,5u,&lane) != 0u && lane.cache_prefix_token_count == 17u,"recurrent checkpoints: a prompt that extends a published one resumes exactly at its last checkpoint, inside the partial block");
	TestDriveUntilTerminal(engine,&state,4u,800u);
	TestSubmitPrompt(engine,4u,693u,1u,diverge_early,18u);
	CHECK(TestWaitFirstRequestLane(engine,4u,&lane) != 0u && lane.cache_prefix_token_count == 0u && (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) == 0u,"recurrent checkpoints: shared blocks without a checkpoint are recomputed instead of resumed");
	TestDriveUntilTerminal(engine,&state,5u,800u);
	CHECK(state.error_events[1] == 0u && state.error_events[2] == 0u && state.error_events[3] == 0u && state.error_events[4] == 0u && state.error_events[5] == 0u,"recurrent checkpoints: no request fails, including the stateless publishes at each request end");
	{
		uint32_t aligned[20],aligned_extended[24];
		for (index=0u; index<20u; index++)
			aligned[index] = aligned_extended[index] = 700u + index;
		for (index=20u; index<24u; index++)
			aligned_extended[index] = 900u + index;
		TestSubmitPrompt(engine,6u,695u,3u,aligned,20u);
		TestDriveUntilTerminal(engine,&state,6u,800u);
		TestSubmitPrompt(engine,7u,696u,1u,aligned_extended,24u);
		CHECK(TestWaitFirstRequestLane(engine,7u,&lane) != 0u && lane.cache_prefix_token_count == 19u,"recurrent checkpoints: a prompt that extends a block-aligned published prompt resumes one token before that prompt's end, inside its last full block");
		TestDriveUntilTerminal(engine,&state,7u,800u);
		CHECK(state.error_events[6] == 0u && state.error_events[7] == 0u && state.completed_events[7] == 1u,"recurrent checkpoints: the block-aligned prompt and its extension complete");
	}
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioWarmSingleWaveNoPromptSplit(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t cold[18],warm_short[23],warm_long[38],spans[8],ends[8],stateful[8],count,index;
	for (index=0u; index<18u; index++)
		cold[index] = warm_short[index] = warm_long[index] = 1400u + index;
	for (index=18u; index<23u; index++)
		warm_short[index] = 1500u + index;
	for (index=18u; index<38u; index++)
		warm_long[index] = 1600u + index;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,32u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,710u,1u,cold,18u);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u,"warm single wave: cold prompt completes");
	TestSubmitPrompt(engine,2u,711u,1u,cold,18u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.cache_prefix_token_count == 17u,"warm single wave: exact repeat still resumes at prompt - 1");
	TestDriveUntilTerminal(engine,&state,2u,800u);
	TestSubmitPrompt(engine,3u,712u,1u,warm_short,23u);
	CHECK(TestWaitFirstRequestLane(engine,3u,&lane) != 0u && lane.cache_prefix_token_count == 17u,"warm single wave: short warm follow-up resumes at prompt - 1");
	TestDriveUntilTerminal(engine,&state,3u,800u);
	count = TestPrefillSpans(3u,23u,spans,8u);
	CHECK(count == 1u && spans[0] == 6u,"warm single wave: short warm follow-up runs in one single wave without a one-row tail split");
	count = TestPrefillPublishes(3u,23u,ends,stateful,8u);
	CHECK(count == 1u && ends[0] == 23u && stateful[0] == 0u,"warm single wave: short warm follow-up publishes prompt end without blocking TTFT on state capture");
	TestSubmitPrompt(engine,4u,713u,1u,warm_long,38u);
	CHECK(TestWaitFirstRequestLane(engine,4u,&lane) != 0u && lane.cache_prefix_token_count == 17u,"warm single wave: long warm follow-up resumes at prompt - 1");
	TestDriveUntilTerminal(engine,&state,4u,800u);
	count = TestPrefillPublishes(4u,38u,ends,stateful,8u);
	CHECK(count >= 2u && ends[count - 2u] == 37u && stateful[count - 2u] == 1u && ends[count - 1u] == 38u,
		"warm single wave: long warm follow-up past 4 blocks still lands a stateful prompt - 1 checkpoint");
	CHECK(state.error_events[1] == 0u && state.error_events[2] == 0u && state.error_events[3] == 0u && state.error_events[4] == 0u,
		"warm single wave: all four requests complete without error");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRecurrentStreamedCheckpoint(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t expected_ends[2] = {17u,18u},expected_stateful[2] = {1u,0u};
	SparkModelResidentDeployment streamed = *deployment;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t prompt[18],ends[8],stateful[8],index,count = 0u,deferred_rows = 0u,deferred_stateful = 0u,after_rows = 0u;
	for (index=0u; index<18u; index++)
		prompt[index] = 400u + index;
	streamed.streamed_prefill_min_tokens = 8u;
	MockResidentClientReset();
	engine = TestConnectRows(&streamed,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,697u,1u,prompt,18u);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u,"recurrent streamed prefill: the prompt completes");
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
	{
		if ( lane.request_id != 1u || lane.context_token_count <= lane.sequence_position || lane.context_token_count > 18u )
			continue;
		if ( (MockResidentClientLaneSubmissionFlags(index) & SPARK_MODEL_SERVING_SUBMISSION_FLAG_DEFER) != 0u )
		{
			deferred_rows += lane.context_token_count - (uint32_t)lane.sequence_position;
			deferred_stateful += (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u && (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) == 0u ? 1u : 0u;
			continue;
		}
		after_rows += lane.context_token_count - (uint32_t)lane.sequence_position;
		if ( (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u && count < 8u )
		{
			ends[count] = lane.cache_publish_token_count;
			stateful[count++] = (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) == 0u ? 1u : 0u;
		}
	}
	CHECK(deferred_rows == 16u && deferred_stateful == 0u,"recurrent streamed prefill: the deferral stops one token before the prompt checkpoint and its publishes carry no state");
	CHECK(after_rows == 2u && count == 2u && memcmp(ends,expected_ends,sizeof(expected_ends)) == 0 && memcmp(stateful,expected_stateful,sizeof(expected_stateful)) == 0,
		"recurrent streamed prefill: a one-row wave lands the prompt checkpoint with state, then the last token runs as the final wave");
	TestSubmitPrompt(engine,2u,698u,1u,prompt,18u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.cache_prefix_token_count == 17u,"recurrent streamed prefill: a repeated prompt resumes one token before its end");
	TestDriveUntilTerminal(engine,&state,2u,800u);
	CHECK(state.completed_events[2] == 1u && state.error_events[2] == 0u,"recurrent streamed prefill: the repeated prompt completes");
	{
		uint32_t unaligned[21];
		for (index=0u; index<21u; index++)
			unaligned[index] = 500u + index;
		TestSubmitPrompt(engine,3u,699u,1u,unaligned,21u);
		TestDriveUntilTerminal(engine,&state,3u,800u);
		CHECK(state.completed_events[3] == 1u && state.error_events[3] == 0u && TestPrefillBlockIdentities(3u,unaligned,4u,21u) == 2u,
			"recurrent streamed prefill: a deferral that ends inside a block publishes its last wave, so every block that wave seals carries its identity");
		TestSubmitPrompt(engine,4u,700u,1u,unaligned,21u);
		CHECK(TestWaitFirstRequestLane(engine,4u,&lane) != 0u && lane.cache_prefix_token_count == 20u,
			"recurrent streamed prefill: a repeated prompt whose deferral ended inside a block resumes one token before its end");
		TestDriveUntilTerminal(engine,&state,4u,800u);
	}
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRecurrentStreamedStaleResume(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	SparkModelResidentDeployment streamed = *deployment;
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t prompt[18],index,deferred_rows = 0u,wave_rows = 0u;
	for (index=0u; index<18u; index++)
		prompt[index] = 600u + index;
	streamed.streamed_prefill_min_tokens = 8u;
	MockResidentClientReset();
	engine = TestConnectRows(&streamed,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,701u,1u,prompt,18u);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_NOT_FOUND,1u);
	TestSubmitPrompt(engine,2u,702u,1u,prompt,18u);
	TestDriveUntilTerminal(engine,&state,2u,800u);
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_OK,0u);
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
	{
		if ( lane.request_id != 2u || lane.context_token_count <= lane.sequence_position || lane.context_token_count > 18u )
			continue;
		if ( (MockResidentClientLaneSubmissionFlags(index) & SPARK_MODEL_SERVING_SUBMISSION_FLAG_DEFER) != 0u )
			deferred_rows += lane.context_token_count - (uint32_t)lane.sequence_position;
		else
			wave_rows += lane.context_token_count - (uint32_t)lane.sequence_position;
	}
	CHECK(state.completed_events[2] == 1u && state.error_events[2] == 0u && state.stale_recomputes[2] == 1u,"recurrent streamed stale resume: a prompt checkpoint the ranks no longer hold costs one retry and the request completes");
	CHECK(deferred_rows == 16u && wave_rows == 3u,"recurrent streamed stale resume: the retry from token 0 decides the streamed prefill again, so the prompt goes to the streamed prefill rather than to waves (one row from the refused resume, then the checkpoint and the last token)");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRecurrentStaleResume(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelBatchEngineView view;
	SparkModelServingLane lane = {0};
	uint32_t prompt[18],index;
	for (index=0u; index<18u; index++)
		prompt[index] = 500u + index;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,695u,1u,prompt,18u);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_NOT_FOUND,1u);
	TestSubmitPrompt(engine,2u,696u,1u,prompt,18u);
	TestDriveUntilTerminal(engine,&state,2u,800u);
	MockResidentClientScriptPrefixResult(1u,SPARK_STATUS_OK,0u);
	CHECK(state.completed_events[2] == 1u && state.error_events[2] == 0u && state.stale_recomputes[2] == 1u,"recurrent stale resume: a resume point the ranks no longer hold costs one retry and the request completes");
	CHECK(TestFindLane(2u,17u,17u,&lane) != 0u && TestFindLane(2u,12u,12u,&lane) != 0u && TestFindLane(2u,0u,0u,&lane) == 0u,"recurrent stale resume: the retry resumes at the previous checkpoint instead of recomputing the prompt");
	TestSubmitPrompt(engine,3u,697u,1u,prompt,18u);
	CHECK(TestWaitFirstRequestLane(engine,3u,&lane) != 0u && lane.cache_prefix_token_count == 17u,"recurrent stale resume: the recomputed checkpoint is a resume point again, so no block of the chain was cut");
	TestDriveUntilTerminal(engine,&state,3u,800u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.stale_prefix_recompute_count == 1u && state.error_events[3] == 0u,"recurrent stale resume: one stale resume point is one recompute");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioReplyCheckpoint(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t prompt[18],follow[30],index,reply;
	for (index=0u; index<18u; index++)
		prompt[index] = 400u + index;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,790u,4u,prompt,18u);
	TestDriveUntilTerminal(engine,&state,1u,800u);
	reply = state.token_events[1];
	CHECK(state.completed_events[1] == 1u && state.error_events[1] == 0u && reply == 4u,"reply checkpoint: a four-token reply completes");
	memcpy(follow,prompt,sizeof(prompt));
	for (index=0u; index<reply; index++)
		follow[18u + index] = state.token_ids[1][index];
	for (index=18u + reply; index<30u; index++)
		follow[index] = 700u + index;
	TestSubmitPrompt(engine,2u,791u,1u,follow,30u);
	CHECK(TestWaitFirstRequestLane(engine,2u,&lane) != 0u && lane.cache_prefix_token_count == 17u + reply,"reply checkpoint: a follow-up that carries the reply resumes after every computed token of the reply, partial last block included, not at the previous prompt's checkpoint");
	TestDriveUntilTerminal(engine,&state,2u,800u);
	CHECK(state.error_events[2] == 0u && state.completed_events[2] == 1u,"reply checkpoint: the follow-up completes");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioResumeSuperseded(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static const uint32_t blocks[5] = {1u,2u,4u,5u,7u};
	static const uint32_t probes[3] = {10u,14u,22u},expected[3] = {0u,12u,20u};
	TestBatchState state = {0};
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane = {0};
	uint32_t chat[29],probe[29],index,turn,resumed = 1u;
	for (index=0u; index<29u; index++)
		chat[index] = 1200u + index;
	MockResidentClientReset();
	engine = TestConnectRows(deployment,&state,runtime_root,10u);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	for (turn=0u; turn<5u; turn++)
	{
		TestSubmitPrompt(engine,1u + turn,1300u + turn,1u,chat,4u * blocks[turn] + 1u);
		TestDriveUntilTerminal(engine,&state,1u + turn,800u);
	}
	CHECK(state.completed_events[5] == 1u && state.error_events[1] + state.error_events[2] + state.error_events[3] + state.error_events[4] + state.error_events[5] == 0u,"superseded resume: five turns of one chat complete, each publishing the state one token before its prompt end");
	for (index=0u; index<3u; index++)
	{
		memcpy(probe,chat,sizeof(chat));
		probe[probes[index]] = 9u;
		TestSubmitPrompt(engine,6u + index,1310u + index,1u,probe,probes[index] + 2u);
		resumed &= TestWaitFirstRequestLane(engine,6u + index,&lane) != 0u && lane.cache_prefix_token_count == expected[index] ? 1u : 0u;
		TestDriveUntilTerminal(engine,&state,6u + index,800u);
	}
	CHECK(resumed != 0u && state.error_events[6] + state.error_events[7] + state.error_events[8] == 0u,"superseded resume: the states at 4 and 8 lie four or more block-aligned states back on the chain, so the engine stops offering them, as the ranks drop them; the stride state at 12 and the newer 20 still resume");
	SparkModelBatchEngineDestroy(engine);
	{
		static const uint32_t early_blocks[3] = {1u,2u,4u};
		const uint64_t base_ns = TestNowNs() + UINT64_C(600000000000);
		SparkModelResidentDeployment bounded = *deployment;
		SparkModelBatchSubmitRequest req = {0};
		SparkModelBatchRequestHandle handle = 0u;
		uint32_t long_chat[36],long_probe[36];
		for (index=0u; index<36u; index++)
			long_chat[index] = long_probe[index] = 1500u + index;
		long_probe[18] = 9u;
		bounded.runtime_limits.kv_physical_page_capacity = 10u;
		MockResidentClientReset();
		memset(&state,0,sizeof(state));
		engine = TestConnectRows(&bounded,&state,runtime_root,10u);
		if ( engine != 0 )
		{
			MockResidentClientSetAutoTokens(1u);
			MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
			for (turn=0u; turn<3u; turn++)
			{
				TestSubmitPrompt(engine,1u + turn,1320u + turn,1u,long_chat,4u * early_blocks[turn] + 1u);
				TestDriveUntilTerminal(engine,&state,1u + turn,800u);
			}
			req.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
			req.descriptor_bytes = sizeof(req);
			req.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
			req.top_p = 1.0f;
			req.output_token_budget = 1u;
			req.prompt_token_ids = long_chat;
			req.request_id = 4u;
			req.sequence_id = 1323u;
			req.prompt_token_count = 21u;
			req.deadline_ns = base_ns + 1u;
			CHECK(SparkModelBatchEngineSubmit(engine,&req,&handle) == SPARK_STATUS_OK,"superseded queued refresh: submit turn 4");
			TestSubmitPrompt(engine,7u,1326u,1u,long_probe,36u);
			(void)SparkModelBatchEngineProgress(engine,1u);
			req.request_id = 5u;
			req.sequence_id = 1324u;
			req.prompt_token_count = 29u;
			req.deadline_ns = base_ns + 2u;
			CHECK(SparkModelBatchEngineSubmit(engine,&req,&handle) == SPARK_STATUS_OK,"superseded queued refresh: submit turn 5");
			req.request_id = 6u;
			req.sequence_id = 1325u;
			req.prompt_token_count = 33u;
			req.deadline_ns = base_ns + 3u;
			CHECK(SparkModelBatchEngineSubmit(engine,&req,&handle) == SPARK_STATUS_OK,"superseded queued refresh: submit turn 6");
			CHECK(TestWaitFirstRequestLane(engine,7u,&lane) != 0u && lane.cache_prefix_token_count == 12u,
				"superseded queued refresh: an unbound queued request whose matched resume point was superseded refreshes to the surviving checkpoint before dispatch");
			TestDriveUntilTerminal(engine,&state,7u,1200u);
			CHECK(state.completed_events[7] == 1u && state.error_events[7] == 0u && state.cached_tokens[7] == 12u && state.stale_recomputes[7] == 0u,
				"superseded queued refresh: the refreshed request completes from the surviving checkpoint with zero stale recomputes");
			SparkModelBatchEngineDestroy(engine);
		}
	}
}

static void TestScenarioLookupVerify(const SparkModelResidentDeployment *deployment,const SparkModelResidentDeployment *plain_deployment,const char *runtime_root);
static void TestScenarioLookupVerifyMixedLanes(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioBatchVerify(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioSharedVerifyEndsOnBlock(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioModelDrafts(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioModelDraftsYieldToPrefill(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioDraftWaitFreesEngine(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioDraftNeverAnswers(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioDraftWaitCancelled(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioDraftTwoLanes(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioDraftMultiLanes(const SparkModelResidentDeployment *deployment,const char *runtime_root,uint32_t lanes);
static void TestScenarioDraftBatchCancelSafety(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioDraftBatchProfitabilityGate(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioTreeVerify(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioLongVerify(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestScenarioRejectedVerifyDrafts(const SparkModelResidentDeployment *deployment,const char *runtime_root);
static void TestRunLongVerify(const SparkModelResidentDeployment *deployment,const char *runtime_root,const uint32_t *script,uint32_t prompt,uint32_t budget,
	TestBatchState *state,SparkModelBatchEngineView *view,uint32_t *verify_submissions,uint32_t *verify_rows,uint32_t *max_stride,uint32_t *continues);
static void TestScenarioE6SpecOptimizations(const SparkModelResidentDeployment *deployment,const SparkModelResidentDeployment *long_deployment,const char *runtime_root);
static void TestScenarioE5P0BatchSpecB8(const SparkModelResidentDeployment *deployment,const SparkModelResidentDeployment *long_deployment,const char *runtime_root);

static void TestScenarioAdapterCacheModes(const char *runtime_root)
{
	SparkModelResidentDeployment deployment;
	char path[512];
	TestLoadVariantDeployment(runtime_root,"without-prefix-reuse",TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_PATH,path,sizeof(path),&deployment);
	TestScenarioAdapterRefused(&deployment,runtime_root,"required cache: an adapter that cannot restore cached prefixes is refused at connect");
	SparkModelResidentDeploymentReset(&deployment);
	(void)unlink(path);
	TestLoadVariantDeployment(runtime_root,"speculative-inline",TEST_MODEL_SERVING_SPECULATIVE_INLINE_PATH,path,sizeof(path),&deployment);
	TestScenarioAdapterRefused(&deployment,runtime_root,"required cache: a speculating adapter that cannot publish decode checkpoints is refused at connect");
	SparkModelResidentDeploymentReset(&deployment);
	(void)unlink(path);
	TestLoadVariantDeployment(runtime_root,"inline-checkpoints",TEST_MODEL_SERVING_ADAPTER_PATH,path,sizeof(path),&deployment);
	TestScenarioSpeculationOffPublishesDecodeCheckpoint(&deployment,runtime_root);
	SparkModelResidentDeploymentReset(&deployment);
	(void)unlink(path);
	TestLoadVariantDeployment(runtime_root,"speculative-deferred",TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_PATH,path,sizeof(path),&deployment);
	TestScenarioSpeculativePublishAdapterDefers(&deployment,runtime_root);
	SparkModelResidentDeploymentReset(&deployment);
	(void)unlink(path);
	{
		SparkModelResidentDeployment plain;
		char plain_path[512];
		TestLoadVariantDeployment(runtime_root,"speculative-verify",TEST_MODEL_SERVING_SPECULATIVE_VERIFY_PATH,path,sizeof(path),&deployment);
		TestLoadVariantDeployment(runtime_root,"plain-decode",TEST_MODEL_SERVING_ADAPTER_PATH,plain_path,sizeof(plain_path),&plain);
		TestScenarioLookupVerify(&deployment,&plain,runtime_root);
		TestScenarioLookupVerifyMixedLanes(&deployment,runtime_root);
		TestScenarioBatchVerify(&deployment,runtime_root);
		TestScenarioSharedVerifyEndsOnBlock(&deployment,runtime_root);
		TestScenarioModelDrafts(&deployment,runtime_root);
		TestScenarioModelDraftsYieldToPrefill(&deployment,runtime_root);
		TestScenarioDraftWaitFreesEngine(&deployment,runtime_root);
		TestScenarioDraftNeverAnswers(&deployment,runtime_root);
		TestScenarioDraftWaitCancelled(&deployment,runtime_root);
		TestScenarioDraftTwoLanes(&deployment,runtime_root);
		TestScenarioDraftMultiLanes(&deployment,runtime_root,4u);
		TestScenarioDraftMultiLanes(&deployment,runtime_root,8u);
		TestScenarioDraftBatchCancelSafety(&deployment,runtime_root);
		TestScenarioDraftBatchProfitabilityGate(&deployment,runtime_root);
		TestScenarioTreeVerify(&deployment,runtime_root);
		{
			SparkModelResidentDeployment long_verify;
			char long_path[512];
			TestLoadVariantDeployment(runtime_root,"e6-long-verify",TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_PATH,long_path,sizeof(long_path),&long_verify);
			TestScenarioE6SpecOptimizations(&deployment,&long_verify,runtime_root);
			TestScenarioE5P0BatchSpecB8(&deployment,&long_verify,runtime_root);
			SparkModelResidentDeploymentReset(&long_verify);
			(void)unlink(long_path);
		}
		SparkModelResidentDeploymentReset(&plain);
		(void)unlink(plain_path);
		SparkModelResidentDeploymentReset(&deployment);
		(void)unlink(path);
	}
	TestLoadVariantDeployment(runtime_root,"speculative-long-verify",TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_PATH,path,sizeof(path),&deployment);
	TestScenarioLongVerify(&deployment,runtime_root);
	TestScenarioRejectedVerifyDrafts(&deployment,runtime_root);
	SparkModelResidentDeploymentReset(&deployment);
	(void)unlink(path);
	TestLoadVariantDeployment(runtime_root,"recurrent-checkpoints",TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_PATH,path,sizeof(path),&deployment);
	TestScenarioRecurrentCheckpoints(&deployment,runtime_root);
	TestScenarioWarmSingleWaveNoPromptSplit(&deployment,runtime_root);
	TestScenarioDeclaredCachePoint(&deployment,runtime_root);
	TestScenarioRecurrentAutoBranchCheckpoint(&deployment,runtime_root);
	TestScenarioRecurrentStreamedCheckpoint(&deployment,runtime_root);
	TestScenarioRecurrentStreamedStaleResume(&deployment,runtime_root);
	TestScenarioRecurrentStaleResume(&deployment,runtime_root);
	TestScenarioReplyCheckpoint(&deployment,runtime_root);
	TestScenarioResumeSuperseded(&deployment,runtime_root);
	SparkModelResidentDeploymentReset(&deployment);
	(void)unlink(path);
	TestLoadVariantDeployment(runtime_root,"multi-block-prefill",TEST_MODEL_SERVING_ADAPTER_PATH,path,sizeof(path),&deployment);
	TestScenarioMultiBlockPrefill(&deployment,runtime_root);
	TestScenarioCapacityRefusedPrefill(&deployment,runtime_root);
	SparkModelResidentDeploymentReset(&deployment);
	(void)unlink(path);
}

static uint32_t TestScriptedOutputMatches(const TestBatchState *state,uint64_t request_id,const uint32_t *script,uint32_t prompt_count,uint32_t expected_count)
{
	uint32_t index;
	if ( state->token_events[request_id] != expected_count )
		return(0u);
	for (index=0u; index<expected_count; index++)
		if ( state->token_ids[request_id][index] != script[prompt_count + index] )
			return(0u);
	return(1u);
}

static uint32_t TestLaneInputsFollowScript(uint64_t request_id,const uint32_t *script,uint32_t script_count)
{
	SparkModelServingLane lane;
	uint32_t index,checked = 0u;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
	{
		if ( lane.request_id != request_id || (lane.flags & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) == 0u || lane.sequence_position < 44u )
			continue;
		if ( lane.sequence_position >= script_count || lane.input_token_id != script[lane.sequence_position] )
			return(0u);
		checked++;
	}
	return(checked);
}

static void TestRunScript(const SparkModelResidentDeployment *deployment,const char *runtime_root,const uint32_t *script,uint32_t script_count,uint32_t prompt_count,uint32_t budget,TestBatchState *state,SparkModelBatchEngineView *view,uint32_t *verify_submissions,uint32_t *verify_rows)
{
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	memset(state,0,sizeof(*state));
	engine = TestConnectFlags(deployment,state,runtime_root,32u,8u,0u);
	if ( engine == 0 )
		return;
	MockResidentClientSetScript(script,script_count);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,900u,budget,script,prompt_count);
	TestDriveUntilTerminal(engine,state,1u,2000u);
	memset(view,0,sizeof(*view));
	CHECK(SparkModelBatchEngineGetView(engine,view) == SPARK_STATUS_OK,"lookup: engine view");
	MockResidentClientTakeVerifyStats(verify_submissions,verify_rows);
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioLookupVerify(const SparkModelResidentDeployment *deployment,const SparkModelResidentDeployment *plain_deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows,plain_submissions,plain_rows;
	SparkModelBatchEngineView view,plain_view;
	TestBatchState state,plain_state;
	for (index=0u; index<40u; index++)
		script[index] = 1000u + (index * 7u) % 97u;
	for (index=40u; index<44u; index++)
		script[index] = 2000u + index;
	for (index=44u; index<256u; index++)
		script[index] = script[(index - 44u) % 40u];
	TestRunScript(deployment,runtime_root,script,256u,44u,80u,&state,&view,&submissions,&rows);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u,"lookup: an edit-style request emits exactly the model's greedy stream");
	CHECK(submissions != 0u && rows > submissions && view.speculative_verify_lane_count != 0u,"lookup: a repeated passage is verified in multi-row waves");
	CHECK(view.speculative_accepted_token_count * 2u > view.speculative_draft_token_count && view.speculative_accepted_token_count >= 30u,"lookup: drafts from the repeated passage are accepted");
	CHECK(TestLaneInputsFollowScript(1u,script,256u) != 0u,"lookup: every decode lane's input token is a committed model token");
	TestDraftsDisabled = 1u;
	TestRunScript(deployment,runtime_root,script,256u,44u,80u,&plain_state,&plain_view,&plain_submissions,&plain_rows);
	TestDraftsDisabled = 0u;
	CHECK(plain_state.completed_events[1] == 1u && TestScriptedOutputMatches(&plain_state,1u,script,44u,80u) != 0u && plain_submissions == 0u &&
		plain_view.speculative_draft_token_count == 0u && plain_view.speculative_verify_lane_count == 0u,"lookup: a request that turns speculation off decodes the same greedy stream with no drafts and no verify waves on a verifying adapter");
	TestRunScript(plain_deployment,runtime_root,script,256u,44u,80u,&plain_state,&plain_view,&plain_submissions,&plain_rows);
	CHECK(TestScriptedOutputMatches(&plain_state,1u,script,44u,80u) != 0u && plain_submissions == 0u && plain_view.speculative_draft_token_count == 0u,"lookup: an adapter without verify decodes the same stream with no verify waves");
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	TestRunScript(deployment,runtime_root,script,256u,44u,40u,&state,&view,&submissions,&rows);
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,40u) != 0u && submissions == 0u && view.speculative_draft_token_count == 0u,"lookup: a prompt with no repeated suffix issues no verify rows");
	for (index=0u; index<40u; index++)
		script[index] = 1000u + (index * 7u) % 97u;
	for (index=40u; index<44u; index++)
		script[index] = 2000u + index;
	for (index=44u; index<256u; index++)
		script[index] = script[(index - 44u) % 40u];
	for (index=60u; index<256u; index+=9u)
		script[index] = 5000u + index;
	TestRunScript(deployment,runtime_root,script,256u,44u,90u,&state,&view,&submissions,&rows);
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,90u) != 0u,"lookup: an edit that diverges from its source still emits exactly the greedy stream");
	CHECK(view.speculative_accepted_token_count < view.speculative_draft_token_count && view.speculative_accepted_token_count != 0u,"lookup: drafts past a divergence are rejected and earlier ones accepted");
	CHECK(TestLaneInputsFollowScript(1u,script,256u) != 0u,"lookup: a rejected draft never becomes a lane's input");
	for (index=44u; index<256u; index++)
		script[index] = script[(index - 44u) % 40u];
	TestRunScript(deployment,runtime_root,script,256u,44u,23u,&state,&view,&submissions,&rows);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,23u) != 0u,"lookup: drafts never run past the output budget");
	script[44u + 30u] = 154820u;
	TestRunScript(deployment,runtime_root,script,256u,44u,80u,&state,&view,&submissions,&rows);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,31u) != 0u,"lookup: a stop token inside accepted drafts ends the request there");
}

#define TEST_DRAFT_CORRECT 0u
#define TEST_DRAFT_LOW 1u
#define TEST_DRAFT_WRONG 2u
#define TEST_DRAFT_UNAVAILABLE 3u
#define TEST_DRAFT_CLOSE 4u
#define TEST_DRAFT_FIRST 5u
#define TEST_DRAFT_TREE 6u
#define TEST_DRAFT_HANG 7u
#define TEST_DRAFT_TREE_ALT_CONF 8u

typedef struct TestDraftServer
{
	int listener;
	uint32_t port;
	uint32_t mode;
	uint32_t delay_us;
	const uint32_t *script;
	uint32_t script_count;
	uint32_t requests;
	uint32_t bad_requests;
	uint32_t connections;
	uint32_t stop;
	pthread_t thread;
} TestDraftServer;

static uint32_t TestDraftRead(int fd,uint8_t *data,size_t bytes)
{
	size_t got = 0u;
	while ( got < bytes )
	{
		const ssize_t part = recv(fd,data + got,bytes - got,0);
		if ( part <= 0 )
			return(0u);
		got += (size_t)part;
	}
	return(1u);
}

static uint32_t TestDraftU32(const uint8_t *data)
{
	return((uint32_t)data[0] | ((uint32_t)data[1] << 8u) | ((uint32_t)data[2] << 16u) | ((uint32_t)data[3] << 24u));
}

static uint64_t TestDraftU64(const uint8_t *data)
{
	return((uint64_t)TestDraftU32(data) | ((uint64_t)TestDraftU32(data + 4u) << 32u));
}

static void TestDraftPut32(uint8_t **cursor,uint32_t value)
{
	memcpy(*cursor,&value,sizeof(value));
	*cursor += sizeof(value);
}

static void TestDraftServe(TestDraftServer *server,int fd)
{
	static uint8_t committed[4u * 4096u];
	uint8_t header[120],reply[28u + 17u * 20u + 48u],*cursor;
	for (;;)
	{
		uint64_t sequence,generation,position;
		uint32_t anchor,count,depth,nodes = 0u,status = 0u,index;
		if ( TestDraftRead(fd,header,sizeof(header)) == 0u )
			return;
		sequence = TestDraftU64(header + 44u);
		generation = TestDraftU64(header + 52u);
		position = TestDraftU64(header + 60u);
		anchor = TestDraftU32(header + 68u);
		count = TestDraftU32(header + 72u);
		depth = TestDraftU32(header + 80u);
		if ( count > sizeof(committed) / 4u || TestDraftRead(fd,committed,(size_t)count * 4u) == 0u )
			return;
		server->requests++;
		if ( memcmp(header,"DFT3",4u) != 0 || TestDraftU32(header + 4u) != 2u || (TestDraftU32(header + 8u) & 2u) == 0u ||
			strncmp((const char *)header + 12u,"test-target",32u) != 0 || count != position + 1u || position >= server->script_count ||
			anchor != server->script[position] || TestDraftU32(header + 76u) != 0u || depth == 0u || depth > 7u )
			server->bad_requests++;
		for (index=0u; index<count && index<server->script_count; index++)
			if ( TestDraftU32(committed + 4u * index) != server->script[index] )
			{
				server->bad_requests++;
				break;
			}
		if ( server->mode == TEST_DRAFT_CLOSE )
			return;
		if ( server->mode == TEST_DRAFT_HANG )
		{
			while ( recv(fd,committed,sizeof(committed),0) > 0 )
				;
			return;
		}
		if ( server->delay_us != 0u )
			usleep(server->delay_us);
		cursor = reply;
		memcpy(cursor,"DFT3",4u);
		cursor += 4u;
		if ( server->mode == TEST_DRAFT_UNAVAILABLE )
			status = 4u;
		else
			nodes = 1u + depth + (server->mode == TEST_DRAFT_TREE || server->mode == TEST_DRAFT_TREE_ALT_CONF ? depth : 0u);
		TestDraftPut32(&cursor,status);
		TestDraftPut32(&cursor,nodes);
		memcpy(cursor,&sequence,8u);
		cursor += 8u;
		memcpy(cursor,&generation,8u);
		cursor += 8u;
		for (index=0u; index<nodes; index++)
		{
			const uint32_t alternate = index > depth ? 1u : 0u;
			const uint32_t level = alternate != 0u ? index - depth : index;
			const uint64_t at = position + level;
			const uint32_t trunk_wrong = (server->mode == TEST_DRAFT_TREE && (position % 2u) != 0u) ||
				(server->mode == TEST_DRAFT_TREE_ALT_CONF && (position % 3u) == 0u) ? 1u : 0u;
			const uint32_t wrong = server->mode == TEST_DRAFT_WRONG || (server->mode == TEST_DRAFT_FIRST && index >= 2u) ||
				((server->mode == TEST_DRAFT_TREE || server->mode == TEST_DRAFT_TREE_ALT_CONF) && index != 0u && alternate == trunk_wrong) ? 1u : 0u;
			const uint32_t token = index == 0u ? anchor : at < server->script_count ? server->script[at] + wrong : 7u;
			const float score = index == 0u ? 1.0f : server->mode == TEST_DRAFT_LOW ? 0.1f :
				server->mode == TEST_DRAFT_TREE_ALT_CONF ? (alternate != 0u ? (level == 1u ? 0.25f : 0.85f) : 0.65f) :
				alternate != 0u ? 0.8f : 0.9f;
			TestDraftPut32(&cursor,token);
			TestDraftPut32(&cursor,index == 0u ? UINT32_MAX : alternate != 0u && level == 1u ? 0u : index - 1u);
			TestDraftPut32(&cursor,level);
			TestDraftPut32(&cursor,2u);
			memcpy(cursor,&score,4u);
			cursor += 4u;
		}
		memset(cursor,0,48u);
		cursor += 48u;
#ifdef MSG_NOSIGNAL
		if ( send(fd,reply,(size_t)(cursor - reply),MSG_NOSIGNAL) != (ssize_t)(cursor - reply) )
#else
		if ( send(fd,reply,(size_t)(cursor - reply),0) != (ssize_t)(cursor - reply) )
#endif
			return;
	}
}

static void *TestDraftThread(void *argument)
{
	TestDraftServer *server = (TestDraftServer *)argument;
	while ( server->stop == 0u )
	{
		const int fd = accept(server->listener,0,0);
		if ( fd < 0 )
			break;
		if ( server->stop != 0u )
		{
			(void)close(fd);
			break;
		}
#ifdef SO_NOSIGPIPE
		{
			int nosig = 1;
			(void)setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&nosig,(socklen_t)sizeof(nosig));
		}
#endif
		server->connections++;
		TestDraftServe(server,fd);
		(void)close(fd);
	}
	return(0);
}

static uint32_t TestDraftStart(TestDraftServer *server,uint32_t mode,const uint32_t *script,uint32_t script_count)
{
	struct sockaddr_in address;
	socklen_t bytes = (socklen_t)sizeof(address);
	memset(server,0,sizeof(*server));
	server->mode = mode;
	server->script = script;
	server->script_count = script_count;
	server->listener = socket(AF_INET,SOCK_STREAM,0);
	memset(&address,0,sizeof(address));
	address.sin_family = AF_INET;
	address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if ( server->listener < 0 || bind(server->listener,(const struct sockaddr *)&address,bytes) != 0 || listen(server->listener,4) != 0 ||
		getsockname(server->listener,(struct sockaddr *)&address,&bytes) != 0 )
		return(0u);
	server->port = ntohs(address.sin_port);
	return(pthread_create(&server->thread,0,TestDraftThread,server) == 0 ? 1u : 0u);
}

static void TestDraftStop(TestDraftServer *server)
{
	struct sockaddr_in address;
	const int wake = socket(AF_INET,SOCK_STREAM,0);
	server->stop = 1u;
	memset(&address,0,sizeof(address));
	address.sin_family = AF_INET;
	address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	address.sin_port = htons(server->port);
	if ( wake >= 0 )
	{
		(void)connect(wake,(const struct sockaddr *)&address,(socklen_t)sizeof(address));
		(void)close(wake);
	}
	(void)pthread_join(server->thread,0);
	(void)close(server->listener);
}

static uint32_t TestHistoryMatch(const uint32_t *script,uint32_t position)
{
	uint32_t end,length,best = 0u;
	for (end=0u; end<position; end++)
	{
		for (length=0u; length<64u && length<=end && script[end - length] == script[position - length]; length++)
			;
		if ( length > best )
			best = length;
	}
	return(best);
}

static uint32_t TestModelFramesPastDepth(const uint32_t *script,uint32_t depth,uint32_t *short_match_frames)
{
	uint32_t index,position,rows,past = 0u;
	*short_match_frames = 0u;
	for (index=0u; MockResidentClientVerifyFrame(index,&position,&rows) != 0u; index++)
		if ( TestHistoryMatch(script,position) < 8u )
		{
			(*short_match_frames)++;
			if ( rows > depth + 1u )
				past++;
		}
	return(past);
}

static void TestRunModelDrafts(const SparkModelResidentDeployment *deployment,const char *runtime_root,uint32_t mode,const uint32_t *script,uint32_t budget,
	TestBatchState *state,SparkModelBatchEngineView *view,uint32_t *verify_submissions,uint32_t *verify_rows,TestDraftServer *server)
{
	SparkModelResidentDeployment drafted = *deployment;
	static char host[] = "127.0.0.1";
	CHECK(TestDraftStart(server,mode,script,256u) != 0u,"model drafts: a stub draft server listens");
	drafted.draft_server.host = host;
	drafted.draft_server.port = server->port;
	strcpy(drafted.draft_server.target_model,"test-target");
	drafted.draft_server.depth = 4u;
	drafted.draft_server.wait_ms = 50u;
	drafted.draft_server.min_confidence = 0.05f;
	MockResidentClientSetStepDelay(2000u);
	TestRunScript(&drafted,runtime_root,script,256u,44u,budget,state,view,verify_submissions,verify_rows);
	MockResidentClientSetStepDelay(0u);
	TestDraftStop(server);
}

static void TestScenarioModelDrafts(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows,short_frames;
	SparkModelBatchEngineView view;
	TestBatchState state;
	TestDraftServer server;
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_CORRECT,script,80u,&state,&view,&submissions,&rows,&server);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u,"model drafts: a stream with no repeats emits exactly the model's greedy stream");
	CHECK(TestModelFramesPastDepth(script,4u,&short_frames) == 0u && short_frames != 0u,
		"model drafts: with no earlier passage to continue, a model frame never runs past the drafter's depth");
	CHECK(submissions != 0u && rows > submissions && view.speculative_accepted_token_count >= 40u,"model drafts: confident drafts are verified in multi-row frames and accepted");
	CHECK(server.requests != 0u && server.bad_requests == 0u,"model drafts: each request names the target, the anchor and every committed token");
	CHECK(TestLaneInputsFollowScript(1u,script,256u) != 0u,"model drafts: every decode lane's input token is a committed model token");
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_LOW,script,40u,&state,&view,&submissions,&rows,&server);
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,40u) != 0u && submissions == 0u && server.requests != 0u,"model drafts: drafts below the confidence cut are never verified");
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_WRONG,script,40u,&state,&view,&submissions,&rows,&server);
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,40u) != 0u && submissions != 0u && view.speculative_accepted_token_count == 0u,
		"model drafts: wrong drafts are rejected and the stream stays exact");
	CHECK(submissions <= 3u && server.requests >= submissions + 3u,"model drafts: confident drafts that keep failing stop being verified once their acceptance is learned");
	CHECK(TestLaneInputsFollowScript(1u,script,256u) != 0u,"model drafts: a rejected model draft never becomes a lane's input");
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_FIRST,script,80u,&state,&view,&submissions,&rows,&server);
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u && submissions >= 20u && view.speculative_accepted_token_count * 2u + 8u >= submissions * 2u,
		"model drafts: a draft whose first token is right keeps that token in every frame");
	CHECK(rows <= 2u * submissions + 12u,
		"model drafts: confident deep drafts that fail stop being verified while the first draft that holds keeps its row");
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_UNAVAILABLE,script,40u,&state,&view,&submissions,&rows,&server);
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,40u) != 0u && submissions == 0u && server.requests == 1u,
		"model drafts: an unavailable answer backs the request off model drafts, so the next 64 tokens ask no drafter");
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_UNAVAILABLE,script,80u,&state,&view,&submissions,&rows,&server);
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u && submissions == 0u && server.requests == 2u,
		"model drafts: after the backoff the engine asks again, and a second unavailable answer doubles the backoff");
	MockResidentClientSetVerifyRowCost(21u);
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_CORRECT,script,80u,&state,&view,&submissions,&rows,&server);
	MockResidentClientSetVerifyRowCost(1u);
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u && submissions != 0u && submissions <= 10u && server.requests == submissions,
		"model drafts: frames that turn out slower than chains back the request off to chains, with no draft requests during the backoff");
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_CLOSE,script,40u,&state,&view,&submissions,&rows,&server);
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,40u) != 0u && submissions == 0u && server.requests == 3u,
		"model drafts: a failed draft request backs off only its own request, 8 tokens then doubling, and decoding continues");
	{
		SparkModelResidentDeployment drafted = *deployment;
		static char host[] = "127.0.0.1";
		struct sockaddr_in address;
		socklen_t bytes = (socklen_t)sizeof(address);
		int closed = socket(AF_INET,SOCK_STREAM,0);
		memset(&address,0,sizeof(address));
		address.sin_family = AF_INET;
		address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		CHECK(closed >= 0 && bind(closed,(const struct sockaddr *)&address,bytes) == 0 && getsockname(closed,(struct sockaddr *)&address,&bytes) == 0,
			"model drafts: a bound port with no listener stands in for a draft server that is down");
		drafted.draft_server.host = host;
		drafted.draft_server.port = ntohs(address.sin_port);
		strcpy(drafted.draft_server.target_model,"test-target");
		drafted.draft_server.depth = 4u;
		drafted.draft_server.wait_ms = 50u;
		drafted.draft_server.min_confidence = 0.05f;
		memset(&state,0,sizeof(state));
		TestRunScript(&drafted,runtime_root,script,256u,44u,40u,&state,&view,&submissions,&rows);
		CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,40u) != 0u && submissions == 0u,
			"model drafts: an engine whose draft server is down at start still starts and emits exactly the model's greedy stream");
		(void)close(closed);
	}
	for (index=0u; index<40u; index++)
		script[index] = 1000u + (index * 7u) % 97u;
	for (index=40u; index<50u; index++)
		script[index] = 6000u + index;
	for (index=50u; index<80u; index++)
		script[index] = script[index - 40u];
	for (index=80u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_CORRECT,script,60u,&state,&view,&submissions,&rows,&server);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,60u) != 0u,
		"model drafts: an edit that resumes an earlier passage after an insertion emits exactly the model's greedy stream");
	CHECK(TestModelFramesPastDepth(script,4u,&short_frames) != 0u,
		"model drafts: a model draft that completes an earlier passage carries the passage's continuation in the same frame");
	CHECK(view.speculative_accepted_token_count >= 40u && TestLaneInputsFollowScript(1u,script,256u) != 0u,
		"model drafts: the carried continuation is accepted and only committed tokens become lane inputs");
}

static uint32_t TestVerifyFrameCount(void)
{
	uint32_t index,position,rows;
	for (index=0u; MockResidentClientVerifyFrame(index,&position,&rows) != 0u; index++)
		;
	return(index);
}

static uint32_t TestPendingSubmissions(void)
{
	uint32_t rank,pending = 0u;
	for (rank=0u; rank<TEST_RANKS; rank++)
		pending += MockResidentClientPendingCount(rank);
	return(pending);
}

static uint32_t TestDraftWaiting(SparkModelBatchEngine *engine)
{
	SparkModelResidentClientPollDescriptor descriptors[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS];
	uint32_t count = 0u;
	if ( SparkModelBatchEngineGetPollDescriptors(engine,descriptors,SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS,&count) != SPARK_STATUS_OK )
		return(0u);
	return(count == TEST_RANKS + 1u && descriptors[TEST_RANKS].fd >= 0 && descriptors[TEST_RANKS].events != 0u ? 1u : 0u);
}

static uint32_t TestModelDraftFrameAt(const SparkModelResidentDeployment *deployment,const char *runtime_root,const uint32_t *script,uint32_t trigger,uint32_t prefill_waits,
	TestBatchState *state)
{
	SparkModelResidentDeployment drafted = *deployment;
	static char host[] = "127.0.0.1";
	static uint32_t other[192];
	SparkModelBatchEngine *engine;
	TestDraftServer server;
	uint32_t steps,first,stride,mark = 0u,waves = 0u,mid = 0u,position = 0u,rows = 0u;
	for (steps=0u; steps<192u; steps++)
		other[steps] = 7000u + steps;
	CHECK(TestDraftStart(&server,TEST_DRAFT_CORRECT,script,256u) != 0u,"model drafts yield: a stub draft server listens");
	drafted.draft_server.host = host;
	drafted.draft_server.port = server.port;
	strcpy(drafted.draft_server.target_model,"test-target");
	drafted.draft_server.depth = 4u;
	drafted.draft_server.wait_ms = 50u;
	drafted.draft_server.min_confidence = 0.05f;
	MockResidentClientReset();
	memset(state,0,sizeof(*state));
	engine = prefill_waits == 2u ? TestConnectPrefillCap(&drafted,state,runtime_root,128u,32u) : TestConnectFlags(&drafted,state,runtime_root,32u,8u,0u);
	if ( engine == 0 )
	{
		TestDraftStop(&server);
		return(0u);
	}
	MockResidentClientSetScript(script,256u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetStepDelay(2000u);
	MockResidentClientSetVerifyRowCost(3u);
	TestSubmitPrompt(engine,1u,900u,60u,script,44u);
	for (steps=0u; steps<2000u && state->token_events[1] < trigger; steps++)
		TestDrive(engine,1u);
	for (steps=0u; steps<200u && TestPendingSubmissions() != 0u; steps++)
	{
		(void)MockResidentClientDriveAll();
		usleep(1000);
	}
	if ( prefill_waits == 2u )
	{
		mark = TestLaneLogCount();
		TestSubmitPrompt(engine,2u,901u,2u,other,192u);
		(void)SparkModelBatchEngineProgress(engine,1u);
		for (steps=0u; steps<200u && TestPendingSubmissions() != 0u; steps++)
		{
			(void)MockResidentClientDriveAll();
			usleep(1000);
		}
	}
	first = TestVerifyFrameCount();
	(void)MockResidentClientTakeMaxTokensPerSequence();
	(void)MockResidentClientTakeVerifyMaxStride();
	if ( prefill_waits == 1u )
	{
		TestSubmitPrompt(engine,2u,901u,2u,other,100u);
		TestSubmitPrompt(engine,3u,902u,2u,other + 50u,50u);
	}
	if ( prefill_waits == 2u )
	{
		(void)SparkModelBatchEngineProgress(engine,1u);
		if ( TestVerifyFrameCount() == first && TestDraftWaiting(engine) != 0u )
		{
			SparkModelResidentClientPollDescriptor descriptors[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS];
			uint32_t count = 0u;
			for (steps=0u; steps<200u && TestPendingSubmissions() != 0u; steps++)
			{
				(void)MockResidentClientDriveAll();
				usleep(1000);
			}
			if ( SparkModelBatchEngineGetPollDescriptors(engine,descriptors,SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS,&count) == SPARK_STATUS_OK &&
				count == TEST_RANKS + 1u && descriptors[TEST_RANKS].fd >= 0 )
			{
				struct pollfd pfd = { descriptors[TEST_RANKS].fd, POLLIN, 0 };
				(void)poll(&pfd,1,50);
			}
			(void)SparkModelBatchEngineProgress(engine,1u);
		}
	}
	else
		(void)SparkModelBatchEngineProgress(engine,8u);
	rows = MockResidentClientTakeMaxTokensPerSequence();
	stride = MockResidentClientTakeVerifyMaxStride();
	if ( stride > rows )
		rows = stride;
	if ( TestVerifyFrameCount() > first )
		(void)MockResidentClientVerifyFrame(first,&position,&rows);
	TestDriveUntilTerminal(engine,state,prefill_waits == 1u ? 3u : prefill_waits == 2u ? 2u : 1u,4000u);
	if ( prefill_waits == 2u )
	{
		TestCountInterleavedDecodeBetweenPrefills(1u,2u,mark,&waves,&mid);
		CHECK(waves == 6u && mid >= 1u,"model drafts yield: one 192-token cold prefill chunks into six 32-row waves and interleaves speculative decode");
	}
	MockResidentClientSetStepDelay(0u);
	MockResidentClientSetVerifyRowCost(1u);
	SparkModelBatchEngineDestroy(engine);
	TestDraftStop(&server);
	return(rows);
}

static void TestScenarioModelDraftsYieldToPrefill(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],pure_script[256],index,trigger,alone = 0u,waiting = 0u,continuing = 0u,pure_continuing = 0u;
	TestBatchState state;
	for (index=0u; index<40u; index++)
		script[index] = 1000u + (index * 7u) % 97u;
	for (index=40u; index<50u; index++)
		script[index] = 6000u + index;
	for (index=50u; index<80u; index++)
		script[index] = script[index - 40u];
	for (index=80u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	for (index=0u; index<256u; index++)
		pure_script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	for (trigger=8u; trigger<16u && alone <= 3u; trigger++)
		alone = TestModelDraftFrameAt(deployment,runtime_root,script,trigger,0u,&state);
	trigger--;
	CHECK(alone > 3u && TestScriptedOutputMatches(&state,1u,script,44u,60u) != 0u,
		"model drafts yield: with nothing waiting, a model draft that completes an earlier passage runs a frame that costs more than two single steps");
	waiting = TestModelDraftFrameAt(deployment,runtime_root,script,trigger,1u,&state);
	CHECK(waiting != 0u && waiting <= 3u,
		"model drafts yield: the decode planned while a second prefill waits behind the first one's chunk stays within twice a single step's cost");
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u && state.completed_events[3] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,60u) != 0u,
		"model drafts yield: every request completes and the drafted stream stays exact");
	continuing = TestModelDraftFrameAt(deployment,runtime_root,script,trigger,2u,&state);
	CHECK(continuing > 3u && continuing == alone && state.completed_events[1] == 1u && state.completed_events[2] == 1u &&
		TestScriptedOutputMatches(&state,1u,script,44u,60u) != 0u,
		"model drafts yield: continuation chunks 2..N of one in-progress prefill keep full verify stride matching alone");
	pure_continuing = TestModelDraftFrameAt(deployment,runtime_root,pure_script,15u,2u,&state);
	CHECK(pure_continuing > 3u && state.completed_events[1] == 1u && state.completed_events[2] == 1u &&
		TestScriptedOutputMatches(&state,1u,pure_script,44u,60u) != 0u,
		"model drafts yield: pure neural model drafts achieve multi-row verify stride (> 3) across continuation chunks 2..N of one cold prefill");
}

static uint32_t TestLanesLogged(uint32_t work_kind,uint64_t sequence_id)
{
	SparkModelServingLane lane;
	uint32_t index,count = 0u;
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
		if ( MockResidentClientLaneWorkKind(index) == work_kind && lane.sequence_id == sequence_id )
			count++;
	return(count);
}

static uint64_t TestMonotonicNs(void)
{
	struct timespec now;
	(void)clock_gettime(CLOCK_MONOTONIC,&now);
	return((uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec);
}

static SparkModelBatchEngine *TestDraftedEngine(const SparkModelResidentDeployment *deployment,const char *runtime_root,TestBatchState *state,TestDraftServer *server,
	uint32_t mode,uint32_t delay_us,const uint32_t *script)
{
	static SparkModelResidentDeployment drafted;
	static char host[] = "127.0.0.1";
	SparkModelBatchEngine *engine;
	drafted = *deployment;
	MockResidentClientReset();
	memset(state,0,sizeof(*state));
	CHECK(TestDraftStart(server,mode,script,256u) != 0u,"draft wait: a stub draft server listens");
	server->delay_us = delay_us;
	drafted.draft_server.host = host;
	drafted.draft_server.port = server->port;
	strcpy(drafted.draft_server.target_model,"test-target");
	drafted.draft_server.depth = 4u;
	drafted.draft_server.wait_ms = 50u;
	drafted.draft_server.min_confidence = 0.05f;
	engine = TestConnectFlags(&drafted,state,runtime_root,32u,8u,0u);
	MockResidentClientSetScript(script,256u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetStepDelay(2000u);
	return(engine);
}

static uint32_t TestDriveUntilDraftWait(SparkModelBatchEngine *engine,const TestDraftServer *server)
{
	const uint32_t asked = server->requests;
	uint32_t step;
	for (step=0u; step<2000u && TestDraftWaiting(engine) == 0u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		if ( TestDraftWaiting(engine) != 0u )
			break;
		(void)MockResidentClientDriveAll();
		TestPause(engine);
	}
	for (step=0u; step<2000u && server->requests == asked && TestDraftWaiting(engine) != 0u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		usleep(100);
	}
	return(server->requests == asked + 1u ? TestDraftWaiting(engine) : 0u);
}

static void TestScenarioDraftWaitFreesEngine(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	static uint32_t other[100];
	uint32_t script[256],index,submissions,rows,decode_lanes,verify_frames,step;
	uint64_t asked_ns,next_ns;
	SparkModelBatchEngine *engine;
	TestBatchState state;
	TestDraftServer server;
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	for (index=0u; index<100u; index++)
		other[index] = 7000u + index;
	engine = TestDraftedEngine(deployment,runtime_root,&state,&server,TEST_DRAFT_CORRECT,40000u,script);
	if ( engine == 0 )
	{
		TestDraftStop(&server);
		return;
	}
	TestSubmitPrompt(engine,1u,900u,40u,script,44u);
	CHECK(TestDriveUntilDraftWait(engine,&server) != 0u,"draft wait: a decode frame that asks the drafter leaves the ask open and shows its socket to the poll loop");
	asked_ns = TestMonotonicNs();
	decode_lanes = TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_DECODE,900u);
	verify_frames = TestVerifyFrameCount();
	next_ns = SparkModelBatchEngineNextProgressNs(engine);
	CHECK(next_ns != 0u && next_ns <= asked_ns + UINT64_C(150000000),"draft wait: the engine's next deadline is the ask's time limit, the drafter's wait plus the slack");
	TestSubmitPrompt(engine,2u,901u,2u,other,100u);
	(void)SparkModelBatchEngineProgress(engine,8u);
	CHECK(TestDraftWaiting(engine) != 0u && server.requests == 1u,"draft wait: the frame keeps waiting for the one answer it asked for and asks no second time");
	CHECK(TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_PREFILL,901u) != 0u,"draft wait: a prompt that arrives during the wait is prefilled at once");
	CHECK(TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_DECODE,900u) == decode_lanes && TestVerifyFrameCount() == verify_frames,
		"draft wait: the waiting request is not decoded before its answer arrives");
	for (step=0u; step<8u; step++)
	{
		(void)MockResidentClientDriveAll();
		(void)SparkModelBatchEngineProgress(engine,8u);
	}
	CHECK(TestMonotonicNs() - asked_ns < UINT64_C(40000000) && TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_PREFILL,901u) > 1u,
		"draft wait: the other prompt's prefill waves complete and follow each other inside the drafter's 40 ms");
	CHECK(TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_DECODE,900u) == decode_lanes,"draft wait: progress without an answer builds no frame for the waiting request");
	TestDriveUntilTerminal(engine,&state,2u,4000u);
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,40u) != 0u,
		"draft wait: both requests complete and the drafted stream is exactly the model's greedy stream");
	CHECK(submissions != 0u && rows > submissions && TestVerifyFrameCount() > verify_frames && server.bad_requests == 0u && server.connections == 1u,
		"draft wait: the answer is verified in a multi-row frame once it arrives, over the one connection");
	CHECK(TestLaneInputsFollowScript(1u,script,256u) != 0u,"draft wait: every decode lane's input token is a committed model token");
	MockResidentClientSetStepDelay(0u);
	SparkModelBatchEngineDestroy(engine);
	TestDraftStop(&server);
}

static void TestScenarioDraftNeverAnswers(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows,step,decode_lanes;
	uint64_t asked_ns,elapsed_ns;
	SparkModelBatchEngine *engine;
	TestBatchState state;
	TestDraftServer server;
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	engine = TestDraftedEngine(deployment,runtime_root,&state,&server,TEST_DRAFT_HANG,0u,script);
	if ( engine == 0 )
	{
		TestDraftStop(&server);
		return;
	}
	TestSubmitPrompt(engine,1u,900u,24u,script,44u);
	CHECK(TestDriveUntilDraftWait(engine,&server) != 0u,"silent drafter: the first decode frame asks and waits");
	asked_ns = TestMonotonicNs();
	decode_lanes = TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_DECODE,900u);
	for (step=0u; step<20u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveAll();
		usleep(1000);
	}
	CHECK(TestDraftWaiting(engine) != 0u && TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_DECODE,900u) == decode_lanes && state.error_events[1] == 0u,
		"silent drafter: inside the time limit the frame waits and the engine keeps turning");
	for (step=0u; step<4000u && TestDraftWaiting(engine) != 0u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveAll();
		TestPause(engine);
	}
	elapsed_ns = TestMonotonicNs() - asked_ns;
	CHECK(TestDraftWaiting(engine) == 0u && elapsed_ns >= UINT64_C(120000000) && elapsed_ns < UINT64_C(1000000000),
		"silent drafter: the ask ends at its time limit, the drafter's 50 ms wait plus 100 ms");
	TestDriveUntilTerminal(engine,&state,1u,4000u);
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,24u) != 0u && submissions == 0u,
		"silent drafter: the request decodes without drafts and emits exactly the model's greedy stream");
	CHECK(server.requests == 2u && server.connections == 2u,
		"silent drafter: a timed-out ask drops its connection and backs the request off 8 tokens, so 24 tokens ask twice");
	MockResidentClientSetStepDelay(0u);
	SparkModelBatchEngineDestroy(engine);
	TestDraftStop(&server);
}

static void TestScenarioDraftWaitCancelled(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows,decode_lanes;
	SparkModelBatchRequestHandle handle = 0u;
	SparkModelBatchEngine *engine;
	TestBatchState state;
	TestDraftServer server;
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	engine = TestDraftedEngine(deployment,runtime_root,&state,&server,TEST_DRAFT_CORRECT,40000u,script);
	if ( engine == 0 )
	{
		TestDraftStop(&server);
		return;
	}
	CHECK(TestSubmitPriority(engine,1u,900u,40u,script,44u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handle) == SPARK_STATUS_OK,"cancelled wait: submit request");
	CHECK(TestDriveUntilDraftWait(engine,&server) != 0u,"cancelled wait: the decode frame asks and waits");
	decode_lanes = TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_DECODE,900u);
	CHECK(SparkModelBatchEngineCancel(engine,handle) == SPARK_STATUS_OK,"cancelled wait: a request that waits for its draft is cancelled at once, with nothing in flight");
	(void)SparkModelBatchEngineProgress(engine,8u);
	CHECK(TestDraftWaiting(engine) == 0u,"cancelled wait: the engine drops the ask of a request that left");
	TestDriveUntilTerminal(engine,&state,1u,4000u);
	CHECK(state.cancelled_events[1] == 1u && state.completed_events[1] == 0u && TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_DECODE,900u) == decode_lanes,
		"cancelled wait: the request ends cancelled and is never decoded again");
	server.delay_us = 0u;
	TestSubmitPrompt(engine,2u,901u,40u,script,44u);
	TestDriveUntilTerminal(engine,&state,2u,4000u);
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	CHECK(state.completed_events[2] == 1u && TestScriptedOutputMatches(&state,2u,script,44u,40u) != 0u && submissions != 0u && rows > submissions,
		"cancelled wait: the next request drafts over a new connection and emits exactly the model's greedy stream");
	CHECK(server.connections == 2u && server.bad_requests == 0u,"cancelled wait: the dropped ask cost one connection and no later answer is taken for another request");
	MockResidentClientSetStepDelay(0u);
	SparkModelBatchEngineDestroy(engine);
	TestDraftStop(&server);
}

static void TestScenarioDraftTwoLanes(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows,shared;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine;
	TestBatchState state;
	TestDraftServer server;
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	engine = TestDraftedEngine(deployment,runtime_root,&state,&server,TEST_DRAFT_CORRECT,0u,script);
	if ( engine == 0 )
	{
		TestDraftStop(&server);
		return;
	}
	TestSubmitPrompt(engine,1u,930u,60u,script,44u);
	TestSubmitPrompt(engine,2u,931u,60u,script,50u);
	TestDriveUntilTerminal(engine,&state,2u,6000u);
	memset(&view,0,sizeof(view));
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"two drafted lanes: engine view");
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	shared = MockResidentClientTakeVerifyShared();
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,60u) != 0u &&
		TestScriptedOutputMatches(&state,2u,script,50u,60u) != 0u,"two drafted lanes: both requests emit exactly the model's greedy stream");
	CHECK(shared != 0u && rows > 2u * submissions,"two drafted lanes: frames shared by the two requests carry model drafts");
	CHECK(view.speculative_draft_token_count != 0u && view.speculative_accepted_token_count == view.speculative_draft_token_count && server.bad_requests == 0u,
		"two drafted lanes: asked one after the other, each request's answer is planned into its own lane and every draft is kept");
	CHECK(server.requests >= 2u * shared && server.connections == 1u,"two drafted lanes: a shared frame asks once per lane over the one connection");
	MockResidentClientSetStepDelay(0u);
	SparkModelBatchEngineDestroy(engine);
	TestDraftStop(&server);
}

static void TestScenarioDraftMultiLanes(const SparkModelResidentDeployment *deployment,const char *runtime_root,uint32_t lanes)
{
	static SparkModelResidentDeployment drafted;
	static char host[] = "127.0.0.1";
	uint32_t script[256],index,submissions,rows,shared,max_lanes,all_exact = 1u;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine;
	TestBatchState state;
	TestDraftServer server;
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	drafted = *deployment;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	CHECK(TestDraftStart(&server,TEST_DRAFT_CORRECT,script,256u) != 0u,"multi-lane neural draft: a stub draft server listens");
	drafted.draft_server.host = host;
	drafted.draft_server.port = server.port;
	strcpy(drafted.draft_server.target_model,"test-target");
	drafted.draft_server.depth = 4u;
	drafted.draft_server.wait_ms = 50u;
	drafted.draft_server.min_confidence = 0.05f;
	engine = TestConnectFlags(&drafted,&state,runtime_root,256u,8u,0u);
	if ( engine == 0 )
	{
		TestDraftStop(&server);
		return;
	}
	MockResidentClientSetScript(script,256u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetStepDelay(2000u);
	if ( lanes > 4u )
	{
		MockResidentClientSetVerifyRowCost(0u);
		MockResidentClientSetPrefillDelay(200000u);
		TestSubmitPrompt(engine,16u,999u,16u,script,44u);
		TestDriveUntilTerminal(engine,&state,1u,4000u);
		MockResidentClientSetPrefillDelay(0u);
		memset(&state,0,sizeof(state));
		MockResidentClientTakeVerifyStats(&submissions,&rows);
		(void)MockResidentClientTakeVerifyShared();
		(void)MockResidentClientTakeMaxDecodeLanes();
	}
	for (index=1u; index<=lanes; index++)
		TestSubmitPrompt(engine,index,940u + index,60u,script,24u);
	for (index=1u; index<=lanes; index++)
		TestDriveUntilTerminal(engine,&state,index,8000u);
	memset(&view,0,sizeof(view));
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"multi-lane neural draft: engine view");
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	shared = MockResidentClientTakeVerifyShared();
	max_lanes = MockResidentClientTakeMaxDecodeLanes();
	for (index=1u; index<=lanes; index++)
		if ( state.completed_events[index] != 1u || state.error_events[index] != 0u ||
			TestScriptedOutputMatches(&state,index,script,24u,60u) == 0u ||
			TestLaneInputsFollowScript(index,script,256u) == 0u )
			all_exact = 0u;
	CHECK(all_exact != 0u,"multi-lane neural draft: every lane emits exact greedy output with committed inputs");
	CHECK(max_lanes == lanes && shared != 0u && rows > lanes * submissions,
		"multi-lane neural draft: shared decode frames reach full lane width and carry neural drafts");
	CHECK(view.speculative_draft_token_count != 0u && view.speculative_accepted_token_count == view.speculative_draft_token_count &&
		server.bad_requests == 0u,"multi-lane neural draft: all pipelined model drafts are verified and accepted");
	CHECK(server.requests >= view.speculative_verify_lane_count && server.requests >= lanes && server.connections == 1u,
		"multi-lane neural draft: all lanes pipeline over one persistent draft connection");
	MockResidentClientSetVerifyRowCost(1u);
	MockResidentClientSetStepDelay(0u);
	SparkModelBatchEngineDestroy(engine);
	TestDraftStop(&server);
}

static void TestScenarioDraftBatchCancelSafety(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows,shared,cancelled_decodes,step;
	SparkModelBatchRequestHandle handles[4];
	SparkModelBatchEngine *engine;
	TestBatchState state;
	TestDraftServer server;
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	engine = TestDraftedEngine(deployment,runtime_root,&state,&server,TEST_DRAFT_CORRECT,5000u,script);
	if ( engine == 0 )
	{
		TestDraftStop(&server);
		return;
	}
	MockResidentClientSetStepDelay(15000u);
	MockResidentClientSetVerifyRowCost(0u);
	for (index=0u; index<4u; index++)
		CHECK(TestSubmitPriority(engine,index + 1u,960u + index,24u,script,44u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handles[index]) == SPARK_STATUS_OK,
			"batch cancel safety: submit lane");
	for (step=0u; step<4000u && TestDraftWaiting(engine) == 0u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		if ( TestDraftWaiting(engine) != 0u )
			break;
		(void)MockResidentClientDriveAll();
		TestPause(engine);
	}
	CHECK(TestDraftWaiting(engine) != 0u,"batch cancel safety: four-lane batch enters pipelined draft wait");
	cancelled_decodes = TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_DECODE,961u);
	CHECK(SparkModelBatchEngineCancel(engine,handles[1]) == SPARK_STATUS_OK,"batch cancel safety: cancel one lane mid-wait");
	(void)SparkModelBatchEngineProgress(engine,8u);
	CHECK(TestDraftWaiting(engine) != 0u,"batch cancel safety: surviving lanes keep waiting on the open draft pipeline");
	server.delay_us = 0u;
	for (index=1u; index<=4u; index++)
		TestDriveUntilTerminal(engine,&state,index,6000u);
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	shared = MockResidentClientTakeVerifyShared();
	CHECK(state.cancelled_events[2] == 1u && state.completed_events[2] == 0u &&
		TestLanesLogged(SPARK_MODEL_SERVING_WORK_KIND_DECODE,961u) == cancelled_decodes,
		"batch cancel safety: cancelled lane terminates cleanly without further decode");
	CHECK(state.completed_events[1] == 1u && state.completed_events[3] == 1u && state.completed_events[4] == 1u &&
		TestScriptedOutputMatches(&state,1u,script,44u,24u) != 0u &&
		TestScriptedOutputMatches(&state,3u,script,44u,24u) != 0u &&
		TestScriptedOutputMatches(&state,4u,script,44u,24u) != 0u,
		"batch cancel safety: surviving lanes emit exact greedy output");
	CHECK(shared != 0u && submissions != 0u && rows > submissions && server.connections == 1u && server.bad_requests == 0u,
		"batch cancel safety: surviving lanes verify drafts over the same single connection");
	server.delay_us = 40000u;
	for (index=0u; index<4u; index++)
		CHECK(TestSubmitPriority(engine,index + 5u,970u + index,24u,script,44u,SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE,&handles[index]) == SPARK_STATUS_OK,
			"batch cancel safety: submit second wave");
	for (step=0u; step<4000u && TestDraftWaiting(engine) == 0u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		if ( TestDraftWaiting(engine) != 0u )
			break;
		(void)MockResidentClientDriveAll();
		TestPause(engine);
	}
	CHECK(TestDraftWaiting(engine) != 0u,"batch cancel safety: second wave enters pipelined draft wait");
	for (index=0u; index<4u; index++)
		CHECK(SparkModelBatchEngineCancel(engine,handles[index]) == SPARK_STATUS_OK,"batch cancel safety: cancel all waiting lanes");
	(void)SparkModelBatchEngineProgress(engine,8u);
	CHECK(TestDraftWaiting(engine) == 0u,"batch cancel safety: cancelling all waiting lanes drops the draft pipeline immediately");
	for (index=5u; index<=8u; index++)
		TestDriveUntilTerminal(engine,&state,index,4000u);
	MockResidentClientSetVerifyRowCost(1u);
	MockResidentClientSetStepDelay(0u);
	SparkModelBatchEngineDestroy(engine);
	TestDraftStop(&server);
}

static void TestScenarioDraftBatchProfitabilityGate(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows,all_exact = 1u;
	SparkModelBatchEngine *engine;
	TestBatchState state;
	TestDraftServer server;
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	engine = TestDraftedEngine(deployment,runtime_root,&state,&server,TEST_DRAFT_CORRECT,15000u,script);
	if ( engine == 0 )
	{
		TestDraftStop(&server);
		return;
	}
	for (index=1u; index<=8u; index++)
		TestSubmitPrompt(engine,index,980u + index,24u,script,44u);
	for (index=1u; index<=8u; index++)
		TestDriveUntilTerminal(engine,&state,index,8000u);
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	for (index=1u; index<=8u; index++)
		if ( state.completed_events[index] != 1u || state.error_events[index] != 0u ||
			TestScriptedOutputMatches(&state,index,script,44u,24u) == 0u )
			all_exact = 0u;
	CHECK(all_exact != 0u,"batch profitability gate: every lane emits exact greedy output when drafts are too slow");
	CHECK(submissions == 0u && server.requests <= 16u && server.bad_requests == 0u,
		"batch profitability gate: slow 8-lane drafts are declined and pre-gated without repeated wasted bursts");
	MockResidentClientSetStepDelay(0u);
	SparkModelBatchEngineDestroy(engine);
	TestDraftStop(&server);
}

static void TestScenarioTreeVerify(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows,tree_frames,branches;
	SparkModelBatchEngineView view;
	TestBatchState state;
	TestDraftServer server;
	for (index=0u; index<20u; index++)
		script[index] = 1000u + index * 3u;
	for (index=20u; index<32u; index++)
		script[index] = script[index - 20u];
	for (index=32u; index<40u; index++)
		script[index] = 7000u + index;
	for (index=40u; index<44u; index++)
		script[index] = 2000u + index;
	for (index=44u; index<256u; index++)
		script[index] = script[(index - 44u) % 20u];
	TestRunScript(deployment,runtime_root,script,256u,44u,80u,&state,&view,&submissions,&rows);
	MockResidentClientTakeVerifyTrees(&tree_frames,&branches);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u,"tree verify: an output that follows the older of two matching passages emits exactly the greedy stream");
	CHECK(tree_frames != 0u && branches != 0u && view.speculative_tree_frame_count == tree_frames,"tree verify: lookup alternates that diverge from the trunk are verified as branches of one frame");
	CHECK(view.speculative_tree_branch_frame_count == view.speculative_tree_frame_count,"tree verify: every tree frame is counted as one that verified branch rows");
	CHECK(view.speculative_tree_branch_accepted_count != 0u,"tree verify: a frame whose trunk is wrong accepts the branch that is right");
	CHECK(TestLaneInputsFollowScript(1u,script,256u) != 0u,"tree verify: every decode lane's input token is a committed model token");
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	{
		SparkModelResidentDeployment drafted = *deployment;
		static char host[] = "127.0.0.1";
		SparkModelBatchEngine *engine;
		uint32_t emitted,prefix = 1u;
		CHECK(TestDraftStart(&server,TEST_DRAFT_TREE,script,256u) != 0u,"tree verify: a stub draft server with alternates listens");
		drafted.draft_server.host = host;
		drafted.draft_server.port = server.port;
		strcpy(drafted.draft_server.target_model,"test-target");
		drafted.draft_server.depth = 4u;
		drafted.draft_server.wait_ms = 50u;
		drafted.draft_server.min_confidence = 0.05f;
		MockResidentClientReset();
		memset(&state,0,sizeof(state));
		engine = TestConnectFlags(&drafted,&state,runtime_root,32u,8u,0u);
		if ( engine != 0 )
		{
			MockResidentClientSetScript(script,256u);
			MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
			MockResidentClientSetVerifyCorrupt(1u);
			TestSubmitPrompt(engine,1u,900u,80u,script,44u);
			TestDriveUntilTerminal(engine,&state,1u,2000u);
			MockResidentClientSetVerifyCorrupt(0u);
			MockResidentClientTakeVerifyTrees(&tree_frames,&branches);
			emitted = state.token_events[1] < 128u ? state.token_events[1] : 128u;
			for (index=0u; index<emitted; index++)
				if ( state.token_ids[1][index] != script[44u + index] )
					prefix = 0u;
			CHECK(tree_frames == 1u && state.completed_events[1] == 0u && state.error_events[1] == 1u && emitted < 80u && prefix != 0u,
				"tree verify: a completion whose kept tokens are not a root path of the tree fails the request before any wrong token is emitted");
			SparkModelBatchEngineDestroy(engine);
		}
		TestDraftStop(&server);
	}
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	TestRunModelDrafts(deployment,runtime_root,TEST_DRAFT_TREE,script,80u,&state,&view,&submissions,&rows,&server);
	MockResidentClientTakeVerifyTrees(&tree_frames,&branches);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u,"tree verify: model drafts with alternates emit exactly the greedy stream");
	CHECK(tree_frames != 0u && branches != 0u && server.bad_requests == 0u,"tree verify: a draft reply carrying alternates is verified as a tree frame");
	CHECK(view.speculative_tree_branch_accepted_count != 0u && view.speculative_accepted_token_count >= 40u,
		"tree verify: when the drafter's first choice is wrong the frame accepts its alternate");
	CHECK(TestLaneInputsFollowScript(1u,script,256u) != 0u,"tree verify: a rejected sibling never becomes a lane's input");
}

static void TestRunLongVerify(const SparkModelResidentDeployment *deployment,const char *runtime_root,const uint32_t *script,uint32_t prompt,uint32_t budget,
	TestBatchState *state,SparkModelBatchEngineView *view,uint32_t *verify_submissions,uint32_t *verify_rows,uint32_t *max_stride,uint32_t *continues);

typedef struct TestE6B16State
{
	const uint32_t *script;
	uint32_t prompt;
	uint32_t token_events[17];
	uint32_t completed_events[17];
	uint32_t error_events[17];
	uint32_t mismatches;
	uint32_t total_terminals;
} TestE6B16State;

static void TestE6B16Event(void *context,const SparkModelBatchEvent *event)
{
	TestE6B16State *s = (TestE6B16State *)context;
	const uint64_t id = event->request_id;
	if ( id == 0u || id > 16u )
		return;
	if ( event->kind == SPARK_MODEL_BATCH_EVENT_TOKEN )
	{
		if ( event->token_id != s->script[s->prompt + s->token_events[id]] )
			s->mismatches++;
		s->token_events[id]++;
	}
	else if ( event->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED )
	{
		s->completed_events[id]++;
		s->total_terminals++;
	}
	else if ( event->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED || event->kind == SPARK_MODEL_BATCH_EVENT_ERROR )
	{
		s->error_events[id]++;
		s->total_terminals++;
	}
}

static void TestScenarioE6SpecOptimizations(
	const SparkModelResidentDeployment *deployment,
	const SparkModelResidentDeployment *long_deployment,
	const char *runtime_root)
{
	uint32_t script[512],weak_prompt[64],index,submissions,rows,tree_frames,branches,stride,continues;
	SparkModelBatchEngineView view;
	TestBatchState state;
	TestDraftServer server;
	SparkModelBatchEngine *engine;
	for (index=0u; index<256u; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	{
		SparkModelResidentDeployment drafted = *deployment;
		static char host[] = "127.0.0.1";
		CHECK(TestDraftStart(&server,TEST_DRAFT_TREE_ALT_CONF,script,256u) != 0u,"e6 neural tree: stub draft server listens");
		drafted.draft_server.host = host;
		drafted.draft_server.port = server.port;
		strcpy(drafted.draft_server.target_model,"test-target");
		drafted.draft_server.depth = 4u;
		drafted.draft_server.wait_ms = 50u;
		drafted.draft_server.min_confidence = 0.35f;
		MockResidentClientReset();
		memset(&state,0,sizeof(state));
		engine = TestConnectFlags(&drafted,&state,runtime_root,32u,8u,0u);
		if ( engine != 0 )
		{
			MockResidentClientSetScript(script,256u);
			MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
			MockResidentClientSetStepDelay(2000u);
			MockResidentClientSetVerifyRowCost(0u);
			TestSubmitPrompt(engine,1u,990u,80u,script,44u);
			TestDriveUntilTerminal(engine,&state,1u,4000u);
			memset(&view,0,sizeof(view));
			CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e6 neural tree: engine view");
			MockResidentClientTakeVerifyStats(&submissions,&rows);
			MockResidentClientTakeVerifyTrees(&tree_frames,&branches);
			CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u && TestLaneInputsFollowScript(1u,script,256u) != 0u,
				"e6 neural tree: exact greedy stream with realistic min_confidence=0.35");
			CHECK(tree_frames >= 10u && view.speculative_tree_branch_accepted_count >= 10u && view.speculative_accepted_token_count >= 40u,
				"e6 neural tree: alternate branches below trunk min_confidence=0.35 are verified and accepted");
			fprintf(stderr,"E6-BENCH neural_tree tree_frames=%u branches=%u branch_kept=%llu accepted=%llu drafted=%llu submissions=%u rows=%u\n",
				tree_frames,branches,(unsigned long long)view.speculative_tree_branch_accepted_count,
				(unsigned long long)view.speculative_accepted_token_count,(unsigned long long)view.speculative_draft_token_count,submissions,rows);
			MockResidentClientSetVerifyRowCost(1u);
			MockResidentClientSetStepDelay(0u);
			SparkModelBatchEngineDestroy(engine);
		}
		TestDraftStop(&server);
	}
	{
		uint32_t warmup[256],pos = 0u,rep;
		const uint32_t prefix[8] = { 110u, 111u, 112u, 113u, 114u, 115u, 116u, 117u };
		for (index=0u; index<40u; index++)
			warmup[index] = 1000u + (index * 7u) % 97u;
		for (index=40u; index<44u; index++)
			warmup[index] = 2000u + index;
		for (index=44u; index<256u; index++)
			warmup[index] = warmup[(index - 44u) % 40u];
		for (index=0u; index<8u; index++)
			script[pos++] = prefix[index];
		for (index=0u; index<10u; index++)
			script[pos++] = 2100u + index;
		for (rep=0u; rep<6u; rep++)
		{
			for (index=0u; index<8u; index++)
				script[pos++] = prefix[index];
			for (index=0u; index<8u; index++)
				script[pos++] = 4100u + index;
		}
		for (index=0u; index<10u; index++)
			script[pos++] = 9000u + index;
		{
			const uint32_t prompt = pos;
			while ( pos < 256u )
			{
				for (index=0u; index<8u && pos<256u; index++)
					script[pos++] = prefix[index];
				for (index=0u; index<10u && pos<256u; index++)
					script[pos++] = 2100u + index;
			}
			MockResidentClientReset();
			memset(&state,0,sizeof(state));
			engine = TestConnectFlags(long_deployment,&state,runtime_root,256u,8u,0u);
			if ( engine != 0 )
			{
				uint64_t before_kept,before_acc,before_draft;
				MockResidentClientSetScript(warmup,256u);
				MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
				TestSubmitPrompt(engine,1u,991u,40u,warmup,44u);
				TestDriveUntilTerminal(engine,&state,1u,4000u);
				memset(&view,0,sizeof(view));
				CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e6 lookup tree: warmup view");
				before_kept = view.speculative_tree_branch_accepted_count;
				before_acc = view.speculative_accepted_token_count;
				before_draft = view.speculative_draft_token_count;
				MockResidentClientTakeVerifyStats(&submissions,&rows);
				MockResidentClientTakeVerifyTrees(&tree_frames,&branches);
				MockResidentClientSetScript(script,256u);
				TestSubmitPrompt(engine,2u,992u,80u,script,prompt);
				TestDriveUntilTerminal(engine,&state,2u,4000u);
				memset(&view,0,sizeof(view));
				CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e6 lookup tree: engine view");
				MockResidentClientTakeVerifyStats(&submissions,&rows);
				MockResidentClientTakeVerifyTrees(&tree_frames,&branches);
				CHECK(state.completed_events[2] == 1u && TestScriptedOutputMatches(&state,2u,script,prompt,80u) != 0u,
					"e6 lookup tree: exact greedy stream with 6 duplicate recent occurrences above older diverging match");
				CHECK(tree_frames != 0u && view.speculative_tree_branch_accepted_count > before_kept,
					"e6 lookup tree: 7th ranked older occurrence beyond 6 duplicates is verified and accepted as a tree branch");
				fprintf(stderr,"E6-BENCH lookup_tree tree_frames=%u branches=%u branch_kept=%llu accepted=%llu drafted=%llu submissions=%u rows=%u\n",
					tree_frames,branches,(unsigned long long)(view.speculative_tree_branch_accepted_count - before_kept),
					(unsigned long long)(view.speculative_accepted_token_count - before_acc),
					(unsigned long long)(view.speculative_draft_token_count - before_draft),submissions,rows);
				SparkModelBatchEngineDestroy(engine);
			}
		}
	}
	{
		uint32_t prose[256],code[256],p;
		for (index=0u; index<256u; index++)
			prose[index] = 10000u + index * 13u;
		for (p=0u; p<10u; p++)
		{
			const uint32_t base = p * 10u;
			prose[base] = 501u;
			prose[base + 1u] = 502u;
			prose[base + 2u] = 503u;
			prose[base + 3u] = 20000u + p * 7u;
		}
		for (p=0u; p<12u; p++)
		{
			const uint32_t base = 126u + p * 8u;
			if ( base + 3u < 256u )
			{
				prose[base] = 501u;
				prose[base + 1u] = 502u;
				prose[base + 2u] = 503u;
				prose[base + 3u] = 30000u + p * 7u;
			}
		}
		for (index=0u; index<256u; index++)
			code[index] = 40000u + index * 17u;
		for (p=0u; p<4u; p++)
		{
			const uint32_t base = p * 16u;
			for (index=0u; index<10u; index++)
				code[base + index] = 600u + p * 20u + index;
		}
		for (p=0u; p<8u; p++)
		{
			const uint32_t base = 104u + p * 16u;
			const uint32_t pat = p % 4u;
			for (index=0u; index<10u && base + index < 256u; index++)
				code[base + index] = 600u + pat * 20u + index;
		}
		MockResidentClientReset();
		memset(&state,0,sizeof(state));
		engine = TestConnectFlags(deployment,&state,runtime_root,32u,8u,0u);
		if ( engine != 0 )
		{
			uint32_t prose_subs,prose_rows,code_subs,code_rows;
			uint64_t prose_drafted,prose_accepted,code_drafted,code_accepted;
			MockResidentClientSetScript(prose,256u);
			MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
			MockResidentClientSetRowCost(800u);
			TestSubmitPrompt(engine,1u,993u,96u,prose,124u);
			TestDriveUntilTerminal(engine,&state,1u,4000u);
			memset(&view,0,sizeof(view));
			CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e6 short match: prose view");
			MockResidentClientTakeVerifyStats(&prose_subs,&prose_rows);
			prose_drafted = view.speculative_draft_token_count;
			prose_accepted = view.speculative_accepted_token_count;
			CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,prose,124u,96u) != 0u,
				"e6 short match: noisy 3-gram prose exact greedy stream");
			CHECK(prose_subs <= 4u && prose_drafted <= 8u,"e6 short match: noisy 3-gram prose self-limits verify overhead");
			MockResidentClientSetScript(code,256u);
			TestSubmitPrompt(engine,2u,994u,120u,code,100u);
			TestDriveUntilTerminal(engine,&state,2u,4000u);
			memset(&view,0,sizeof(view));
			CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e6 short match: code view");
			MockResidentClientTakeVerifyStats(&code_subs,&code_rows);
			code_drafted = view.speculative_draft_token_count - prose_drafted;
			code_accepted = view.speculative_accepted_token_count - prose_accepted;
			CHECK(state.completed_events[2] == 1u && TestScriptedOutputMatches(&state,2u,code,100u,120u) != 0u,
				"e6 short match: 5-token code matches exact greedy stream after noisy 3-gram prose");
			CHECK(code_accepted >= 20u,"e6 short match: 5-token code class stays active after 3-gram prose class shuts off");
			fprintf(stderr,"E6-BENCH prose_vs_code prose_subs=%u prose_drafted=%llu prose_accepted=%llu code_subs=%u code_drafted=%llu code_accepted=%llu\n",
				prose_subs,(unsigned long long)prose_drafted,(unsigned long long)prose_accepted,
				code_subs,(unsigned long long)code_drafted,(unsigned long long)code_accepted);
			SparkModelBatchEngineDestroy(engine);
		}
	}
	{
		for (index=0u; index<512u; index++)
			script[index] = 700u + (index % 4u);
		TestRunLongVerify(long_deployment,runtime_root,script,48u,120u,&state,&view,&submissions,&rows,&stride,&continues);
		CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,48u,120u) != 0u,
			"e6 lz77 overlap: period-4 repeating pattern exact greedy stream");
		CHECK(stride >= 16u && submissions <= 10u && view.speculative_accepted_token_count >= 100u &&
			view.speculative_accepted_token_count == view.speculative_draft_token_count,
			"e6 lz77 overlap: short-period repeat drafts wide overlapping frames beyond distance=4");
		fprintf(stderr,"E6-BENCH lz77_period4 submissions=%u rows=%u stride=%u accepted=%llu drafted=%llu\n",
			submissions,rows,stride,(unsigned long long)view.speculative_accepted_token_count,(unsigned long long)view.speculative_draft_token_count);
	}
	{
		uint32_t shared;
		for (index=0u; index<40u; index++)
			script[index] = 1000u + (index * 7u) % 97u;
		for (index=40u; index<44u; index++)
			script[index] = 2000u + index;
		for (index=44u; index<256u; index++)
			script[index] = script[(index - 44u) % 40u];
		for (index=0u; index<44u; index++)
			weak_prompt[index] = 50000u + index * 19u;
		for (index=0u; index<32u; index+=8u)
		{
			weak_prompt[index] = script[index];
			weak_prompt[index + 1u] = script[index + 1u];
			weak_prompt[index + 2u] = script[index + 2u];
			weak_prompt[index + 3u] = 60000u + index;
		}
		weak_prompt[43] = script[43];
		MockResidentClientReset();
		memset(&state,0,sizeof(state));
		engine = TestConnectFlags(deployment,&state,runtime_root,32u,8u,0u);
		if ( engine != 0 )
		{
			MockResidentClientSetScript(script,256u);
			MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
			MockResidentClientSetRowCost(400u);
			for (index=1u; index<=2u; index++)
				TestSubmitPrompt(engine,index,950u + index,80u,script,44u);
			for (index=3u; index<=8u; index++)
				TestSubmitPrompt(engine,index,950u + index,80u,weak_prompt,44u);
			for (index=1u; index<=8u; index++)
				TestDriveUntilTerminal(engine,&state,index,8000u);
			memset(&view,0,sizeof(view));
			CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e6 hetero b8: engine view");
			MockResidentClientTakeVerifyStats(&submissions,&rows);
			shared = MockResidentClientTakeVerifyShared();
			for (index=1u; index<=8u; index++)
				CHECK(state.completed_events[index] == 1u && state.error_events[index] == 0u && TestScriptedOutputMatches(&state,index,script,44u,80u) != 0u,
					"e6 hetero b8: every lane emits exact greedy stream");
			CHECK(shared != 0u && view.speculative_accepted_token_count >= 260u &&
				view.speculative_accepted_token_count * 10u >= view.speculative_draft_token_count * 9u,
				"e6 hetero b8: survival-ranked allocation achieves high accepted count and >=90% draft efficiency");
			fprintf(stderr,"E6-BENCH hetero_b8 shared=%u submissions=%u rows=%u accepted=%llu drafted=%llu\n",
				shared,submissions,rows,(unsigned long long)view.speculative_accepted_token_count,(unsigned long long)view.speculative_draft_token_count);
			SparkModelBatchEngineDestroy(engine);
		}
	}
	{
		SparkModelResidentDeployment high = *deployment;
		SparkModelBatchEngineConfiguration configuration;
		TestE6B16State b16;
		uint32_t shared,max_lanes,step,all_ok = 1u;
		for (index=0u; index<40u; index++)
			script[index] = 1000u + (index * 7u) % 97u;
		for (index=40u; index<44u; index++)
			script[index] = 2000u + index;
		for (index=44u; index<256u; index++)
			script[index] = script[(index - 44u) % 40u];
		MockResidentClientReset();
		memset(&b16,0,sizeof(b16));
		b16.script = script;
		b16.prompt = 44u;
		high.runtime_limits.max_active_sequence_count = 16u;
		high.runtime_limits.resident_sequence_capacity = 16u;
		high.runtime_limits.max_input_row_count = 256u;
		high.runtime_limits.kv_logical_page_capacity = 256u;
		high.runtime_limits.kv_physical_page_capacity = 256u;
		TestConfigure(&configuration,&high,0,runtime_root,256u,16u,0u);
		configuration.event_function = TestE6B16Event;
		configuration.event_context = &b16;
		engine = 0;
		CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK && engine != 0,"e6 batch b16: engine connects at 16 lanes");
		if ( engine != 0 )
		{
			MockResidentClientSetScript(script,256u);
			MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
			for (index=1u; index<=16u; index++)
				TestSubmitPrompt(engine,index,960u + index,60u,script,44u);
			for (step=0u; step<12000u && b16.total_terminals < 16u; step++)
			{
				(void)SparkModelBatchEngineProgress(engine,8u);
				(void)MockResidentClientDriveAll();
				TestPause(engine);
			}
			memset(&view,0,sizeof(view));
			CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e6 batch b16: engine view");
			MockResidentClientTakeVerifyStats(&submissions,&rows);
			shared = MockResidentClientTakeVerifyShared();
			max_lanes = MockResidentClientTakeMaxDecodeLanes();
			for (index=1u; index<=16u; index++)
				if ( b16.completed_events[index] != 1u || b16.error_events[index] != 0u || b16.token_events[index] != 60u )
					all_ok = 0u;
			CHECK(all_ok != 0u && b16.mismatches == 0u,"e6 batch b16: all 16 lanes complete with exact greedy output");
			CHECK(max_lanes == 16u && shared != 0u && view.speculative_accepted_token_count >= 300u,
				"e6 batch b16: sixteen concurrent lookup lanes share survival-ranked verify frames");
			fprintf(stderr,"E6-BENCH batch_b16 max_lanes=%u shared=%u submissions=%u rows=%u accepted=%llu drafted=%llu\n",
				max_lanes,shared,submissions,rows,(unsigned long long)view.speculative_accepted_token_count,(unsigned long long)view.speculative_draft_token_count);
			SparkModelBatchEngineDestroy(engine);
		}
	}
}
static void TestScenarioE5P0BatchSpecB8(
	const SparkModelResidentDeployment *deployment,
	const SparkModelResidentDeployment *long_deployment,
	const char *runtime_root)
{
	uint32_t script[512],index,submissions,rows,shared,frames,f,pos,frows,max_rows = 0u,distinct = 0u;
	uint8_t seen[257];
	SparkModelBatchEngineView view;
	TestBatchState state;
	SparkModelBatchEngine *engine;
	for (index=0u; index<40u; index++)
		script[index] = 1000u + (index * 7u) % 97u;
	for (index=40u; index<44u; index++)
		script[index] = 2000u + index;
	for (index=44u; index<512u; index++)
		script[index] = script[(index - 44u) % 40u];
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	memset(seen,0,sizeof(seen));
	engine = TestConnectFlags(long_deployment,&state,runtime_root,256u,8u,0u);
	if ( engine != 0 )
	{
		MockResidentClientSetScript(script,512u);
		MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
		MockResidentClientSetStepDelay(2000u);
		MockResidentClientSetVerifyRowCost(0u);
		for (index=1u; index<=8u; index++)
			TestSubmitPrompt(engine,index,970u + index,96u,script,44u);
		for (index=1u; index<=8u; index++)
			TestDriveUntilTerminal(engine,&state,index,10000u);
		memset(&view,0,sizeof(view));
		CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e5-p0 b8 buckets: engine view");
		MockResidentClientTakeVerifyStats(&submissions,&rows);
		shared = MockResidentClientTakeVerifyShared();
		for (frames=0u; MockResidentClientVerifyFrame(frames,&pos,&frows) != 0u; frames++)
		{
			if ( frows > max_rows )
				max_rows = frows;
			if ( frows <= 256u && seen[frows] == 0u )
			{
				seen[frows] = 1u;
				distinct++;
			}
		}
		for (index=1u; index<=8u; index++)
			CHECK(state.completed_events[index] == 1u && state.error_events[index] == 0u && TestScriptedOutputMatches(&state,index,script,44u,96u) != 0u,
				"e5-p0 b8 buckets: every lane emits exact greedy output");
		CHECK(shared != 0u && max_rows <= 64u && distinct <= 6u && view.speculative_accepted_token_count >= 320u,
			"e5-p0 b8 buckets: multi-lane verify stays within 64-row graph cap with <=6 distinct row shapes");
		fprintf(stderr,"E5P0-BENCH b8_buckets shared=%u frames=%u max_rows=%u distinct_shapes=%u accepted=%llu drafted=%llu\n",
			shared,frames,max_rows,distinct,(unsigned long long)view.speculative_accepted_token_count,
			(unsigned long long)view.speculative_draft_token_count);
		MockResidentClientSetVerifyRowCost(1u);
		MockResidentClientSetStepDelay(0u);
		SparkModelBatchEngineDestroy(engine);
	}
	{
		static SparkModelResidentDeployment drafted;
		static char host[] = "127.0.0.1";
		TestDraftServer server;
		uint64_t before_acc;
		uint32_t all_exact = 1u;
		for (index=0u; index<256u; index++)
			script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
		drafted = *deployment;
		MockResidentClientReset();
		memset(&state,0,sizeof(state));
		CHECK(TestDraftStart(&server,TEST_DRAFT_CORRECT,script,256u) != 0u,"e5-p0 b8 wait: draft server listens");
		server.delay_us = 15000u;
		drafted.draft_server.host = host;
		drafted.draft_server.port = server.port;
		strcpy(drafted.draft_server.target_model,"test-target");
		drafted.draft_server.depth = 4u;
		drafted.draft_server.wait_ms = 50u;
		drafted.draft_server.min_confidence = 0.05f;
		engine = TestConnectFlags(&drafted,&state,runtime_root,256u,8u,0u);
		if ( engine != 0 )
		{
			MockResidentClientSetScript(script,256u);
			MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
			MockResidentClientSetStepDelay(5000u);
			MockResidentClientSetVerifyRowCost(0u);
			TestSubmitPrompt(engine,16u,980u,40u,script,24u);
			TestDriveUntilTerminal(engine,&state,1u,6000u);
			memset(&view,0,sizeof(view));
			CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e5-p0 b8 wait: warmup view");
			before_acc = view.speculative_accepted_token_count;
			server.delay_us = 0u;
			memset(&state,0,sizeof(state));
			MockResidentClientTakeVerifyStats(&submissions,&rows);
			(void)MockResidentClientTakeVerifyShared();
			for (index=1u; index<=8u; index++)
				TestSubmitPrompt(engine,index,980u + index,60u,script,24u);
			for (index=1u; index<=8u; index++)
				TestDriveUntilTerminal(engine,&state,index,10000u);
			memset(&view,0,sizeof(view));
			CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"e5-p0 b8 wait: batch view");
			MockResidentClientTakeVerifyStats(&submissions,&rows);
			shared = MockResidentClientTakeVerifyShared();
			for (index=1u; index<=8u; index++)
				if ( state.completed_events[index] == 0u || state.error_events[index] != 0u ||
					TestScriptedOutputMatches(&state,index,script,24u,60u) == 0u )
					all_exact = 0u;
			CHECK(all_exact != 0u,"e5-p0 b8 wait: all 8 neural lanes emit exact greedy output");
			CHECK(shared != 0u && view.speculative_accepted_token_count - before_acc >= 200u && server.connections == 1u && server.bad_requests == 0u,
				"e5-p0 b8 wait: slow B1 warmup does not falsely block B8 pipelined neural speculation");
			fprintf(stderr,"E5P0-BENCH b8_neural_wait shared=%u accepted=%llu conns=%u\n",
				shared,(unsigned long long)(view.speculative_accepted_token_count - before_acc),server.connections);
			MockResidentClientSetVerifyRowCost(1u);
			MockResidentClientSetStepDelay(0u);
			SparkModelBatchEngineDestroy(engine);
		}
		TestDraftStop(&server);
	}
	(void)f;
}

static void TestScenarioLookupVerifyMixedLanes(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows;
	SparkModelBatchRequestHandle handle;
	SparkModelBatchSubmitRequest request;
	SparkModelBatchEngine *engine;
	TestBatchState state;
	for (index=0u; index<40u; index++)
		script[index] = 1000u + (index * 7u) % 97u;
	for (index=40u; index<44u; index++)
		script[index] = 2000u + index;
	for (index=44u; index<256u; index++)
		script[index] = script[(index - 44u) % 40u];
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnectFlags(deployment,&state,runtime_root,32u,8u,0u);
	if ( engine == 0 )
		return;
	MockResidentClientSetScript(script,256u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,910u,60u,script,44u);
	memset(&request,0,sizeof(request));
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.request_id = 2u;
	request.sequence_id = 911u;
	request.prompt_token_ids = script;
	request.prompt_token_count = 44u;
	request.output_token_budget = 60u;
	request.temperature = 0.7f;
	request.seed = 5u;
	request.top_p = 1.0f;
	handle = 0u;
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK,"lookup mixed: sampled request admitted");
	TestDriveUntilTerminal(engine,&state,2u,3000u);
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u,"lookup mixed: both requests complete");
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,60u) != 0u && TestScriptedOutputMatches(&state,2u,script,44u,60u) != 0u,"lookup mixed: greedy and sampled lanes both emit the model stream");
	CHECK(TestLaneInputsFollowScript(2u,script,256u) != 0u,"lookup mixed: every sampled-lane input is a committed model token");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioBatchVerify(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[256],index,submissions,rows,shared;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine;
	TestBatchState state;
	for (index=0u; index<40u; index++)
		script[index] = 1000u + (index * 7u) % 97u;
	for (index=40u; index<44u; index++)
		script[index] = 2000u + index;
	for (index=44u; index<256u; index++)
		script[index] = script[(index - 44u) % 40u];
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnectFlags(deployment,&state,runtime_root,32u,8u,0u);
	if ( engine == 0 )
		return;
	MockResidentClientSetScript(script,256u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,920u,80u,script,44u);
	TestSubmitPrompt(engine,2u,921u,80u,script,44u);
	TestDriveUntilTerminal(engine,&state,1u,3000u);
	TestDriveUntilTerminal(engine,&state,2u,3000u);
	memset(&view,0,sizeof(view));
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"batch verify: engine view");
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	shared = MockResidentClientTakeVerifyShared();
	{
		uint32_t tree_frames,branches;
		MockResidentClientTakeVerifyTrees(&tree_frames,&branches);
		CHECK(tree_frames == 0u,"batch verify: frames shared by two lanes stay chains");
	}
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u,"batch verify: both requests complete");
	CHECK(TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u && TestScriptedOutputMatches(&state,2u,script,44u,80u) != 0u,"batch verify: both requests emit exactly the model's greedy stream");
	CHECK(shared != 0u && rows > 2u * submissions,"batch verify: two decoding requests share verify frames, each with drafts");
	CHECK(submissions < 80u && view.speculative_accepted_token_count >= 60u,"batch verify: accepted drafts let the pair finish in fewer frames than tokens");
	CHECK(TestLaneInputsFollowScript(1u,script,256u) != 0u && TestLaneInputsFollowScript(2u,script,256u) != 0u,"batch verify: every lane input in a shared frame is a committed model token");
	SparkModelBatchEngineDestroy(engine);
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnectFlags(deployment,&state,runtime_root,32u,8u,0u);
	if ( engine == 0 )
		return;
	MockResidentClientSetScript(script,256u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,922u,80u,script,44u);
	TestDraftsDisabled = 1u;
	TestSubmitPrompt(engine,2u,923u,80u,script,44u);
	TestDraftsDisabled = 0u;
	TestDriveUntilTerminal(engine,&state,1u,3000u);
	TestDriveUntilTerminal(engine,&state,2u,3000u);
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	shared = MockResidentClientTakeVerifyShared();
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u && state.error_events[1] == 0u && state.error_events[2] == 0u,"batch verify: a drafting request and one with speculation off both complete when they share verify frames");
	CHECK(shared != 0u && TestScriptedOutputMatches(&state,1u,script,44u,80u) != 0u && TestScriptedOutputMatches(&state,2u,script,44u,80u) != 0u,"batch verify: a lane with no drafts rides shared verify frames across cache block boundaries and both emit the greedy stream");
	SparkModelBatchEngineDestroy(engine);
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnectFlags(deployment,&state,runtime_root,32u,8u,0u);
	if ( engine == 0 )
		return;
	MockResidentClientSetScript(script,256u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,930u,80u,script,44u);
	TestDriveUntilTerminal(engine,&state,1u,3000u);
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	(void)MockResidentClientTakeVerifyShared();
	(void)MockResidentClientTakeMaxDecodeLanes();
	for (index=2u; index<=7u; index++)
		TestSubmitPrompt(engine,index,930u + index,80u,script,44u);
	for (index=2u; index<=7u; index++)
		TestDriveUntilTerminal(engine,&state,index,6000u);
	memset(&view,0,sizeof(view));
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"batch verify 6-lane: engine view");
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	shared = MockResidentClientTakeVerifyShared();
	for (index=2u; index<=7u; index++)
		CHECK(state.completed_events[index] == 1u && state.error_events[index] == 0u && TestScriptedOutputMatches(&state,index,script,44u,80u) != 0u && TestLaneInputsFollowScript(index,script,256u) != 0u,"batch verify 6-lane: every lane completes with exact greedy output and committed inputs");
	CHECK(MockResidentClientTakeMaxDecodeLanes() == 6u && shared != 0u && rows > 6u * submissions && view.speculative_accepted_token_count >= 120u,"batch verify 6-lane: six concurrent decoding requests share lookup verify frames and accept drafts");
	SparkModelBatchEngineDestroy(engine);
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnectFlags(deployment,&state,runtime_root,256u,8u,0u);
	if ( engine == 0 )
		return;
	MockResidentClientSetScript(script,256u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	MockResidentClientSetStepDelay(2000u);
	MockResidentClientSetVerifyRowCost(0u);
	MockResidentClientSetPrefillDelay(200000u);
	TestSubmitPrompt(engine,16u,940u,80u,script,44u);
	TestDriveUntilTerminal(engine,&state,1u,4000u);
	MockResidentClientSetPrefillDelay(0u);
	memset(&state,0,sizeof(state));
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	(void)MockResidentClientTakeVerifyShared();
	(void)MockResidentClientTakeMaxDecodeLanes();
	for (index=1u; index<=8u; index++)
		TestSubmitPrompt(engine,index,940u + index,80u,script,44u);
	for (index=1u; index<=8u; index++)
		TestDriveUntilTerminal(engine,&state,index,8000u);
	memset(&view,0,sizeof(view));
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"batch verify 8-lane: engine view");
	MockResidentClientTakeVerifyStats(&submissions,&rows);
	shared = MockResidentClientTakeVerifyShared();
	for (index=1u; index<=8u; index++)
		CHECK(state.completed_events[index] == 1u && state.error_events[index] == 0u && TestScriptedOutputMatches(&state,index,script,44u,80u) != 0u && TestLaneInputsFollowScript(index,script,256u) != 0u,"batch verify 8-lane: every lane completes with exact greedy output and committed inputs");
	CHECK(MockResidentClientTakeMaxDecodeLanes() == 8u && shared != 0u && rows > 8u * submissions && view.speculative_accepted_token_count >= 240u,"batch verify 8-lane: cold-start prefill outlier does not block eight concurrent lookup verify lanes");
	MockResidentClientSetVerifyRowCost(1u);
	MockResidentClientSetStepDelay(0u);
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioSharedVerifyEndsOnBlock(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	const uint32_t prompt = 44u,budget = 37u,block = 16u,end = prompt + budget - 1u;
	uint32_t script[256],index,last_decode = UINT32_MAX,republished = 0u;
	SparkModelServingLane lane,last;
	SparkModelBatchEngine *engine;
	TestBatchState state;
	for (index=0u; index<40u; index++)
		script[index] = 1000u + (index * 7u) % 97u;
	for (index=40u; index<prompt; index++)
		script[index] = 2000u + index;
	for (index=prompt; index<256u; index++)
		script[index] = script[(index - prompt) % 40u];
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	memset(&last,0,sizeof(last));
	engine = TestConnectFlags(deployment,&state,runtime_root,32u,8u,0u);
	if ( engine == 0 )
		return;
	MockResidentClientSetScript(script,256u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,930u,200u,script,prompt);
	TestDraftsDisabled = 1u;
	TestSubmitPrompt(engine,2u,931u,budget,script,prompt);
	TestDraftsDisabled = 0u;
	TestDriveUntilTerminal(engine,&state,2u,3000u);
	for (index=0u; MockResidentClientLaneLog(index,&lane) != 0u; index++)
	{
		if ( lane.request_id != 2u )
			continue;
		if ( MockResidentClientLaneWorkKind(index) == SPARK_MODEL_SERVING_WORK_KIND_DECODE )
		{
			last_decode = index;
			last = lane;
		}
		if ( MockResidentClientLaneWorkKind(index) == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH && lane.cache_publish_token_count == end )
			republished++;
	}
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u && state.error_events[1] == 0u && state.error_events[2] == 0u,
		"verify ends on block: both requests complete");
	CHECK(TestScriptedOutputMatches(&state,2u,script,prompt,budget) != 0u,"verify ends on block: the speculation-off request emits the greedy stream");
	CHECK(end % block == 0u && last_decode != UINT32_MAX && (MockResidentClientLaneSubmissionFlags(last_decode) & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u &&
		last.sequence_position + 1u == end && last.context_token_count == end,
		"verify ends on block: the speculation-off request's last token comes from a shared verify frame whose kept length ends a cache block");
	CHECK(republished == 0u,"verify ends on block: the engine records the block the verify frame sealed and sends no publish for it after the reply ends");
	SparkModelBatchEngineDestroy(engine);
}

static void TestLongVerifyScript(uint32_t *script,uint32_t count,uint32_t passage,uint32_t prompt)
{
	uint32_t index;
	for (index=0u; index<passage; index++)
		script[index] = 3000u + (index * 37u + index * index * 11u) % 4093u;
	for (index=passage; index<prompt; index++)
		script[index] = 9000u + index;
	for (index=prompt; index<count; index++)
		script[index] = script[(index - prompt) % passage];
}

static void TestRunLongVerify(const SparkModelResidentDeployment *deployment,const char *runtime_root,const uint32_t *script,uint32_t prompt,uint32_t budget,
	TestBatchState *state,SparkModelBatchEngineView *view,uint32_t *submissions,uint32_t *rows,uint32_t *stride,uint32_t *continues)
{
	SparkModelBatchEngine *engine;
	MockResidentClientReset();
	memset(state,0,sizeof(*state));
	engine = TestConnectFlags(deployment,state,runtime_root,256u,8u,0u);
	if ( engine == 0 )
		return;
	MockResidentClientSetScript(script,512u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,920u,budget,script,prompt);
	TestDriveUntilTerminal(engine,state,1u,4000u);
	memset(view,0,sizeof(*view));
	CHECK(SparkModelBatchEngineGetView(engine,view) == SPARK_STATUS_OK,"long verify: engine view");
	MockResidentClientTakeVerifyStats(submissions,rows);
	*stride = MockResidentClientTakeVerifyMaxStride();
	*continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	MockResidentClientSetVerifyCorrupt(0u);
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioRejectedVerifyDrafts(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[512],step,position,rows,frames,rank,held = 0u;
	uint64_t ids[TEST_RANKS];
	SparkModelBatchSubmitRequest request;
	SparkModelBatchRequestHandle handle = 0u;
	SparkModelBatchEngineView view;
	SparkModelBatchEngine *engine;
	SparkModelServingLane lane;
	TestBatchState state;
	struct timespec now;
	TestLongVerifyScript(script,512u,120u,124u);
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnectFlags(deployment,&state,runtime_root,32u,8u,0u);
	if ( engine == 0 )
		return;
	MockResidentClientSetScript(script,512u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,2u,951u,120u,script,124u);
	for (step=0u; step<2000u && MockResidentClientVerifyFrame(0u,&position,&rows) == 0u; step++)
		TestDrive(engine,1u);
	TestDrive(engine,1u);
	for (frames=0u; MockResidentClientVerifyFrame(frames,&position,&rows) != 0u; frames++)
		;
	CHECK(frames != 0u && state.completed_events[2] == 0u,"rejected verify: the first request drafts alone");
	for (step=0u; step<20u && MockResidentClientVerifyFrame(frames,&position,&rows) == 0u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveResults();
		(void)MockResidentClientDriveDecisions();
	}
	CHECK(MockResidentClientVerifyFrame(frames,&position,&rows) != 0u && rows > 1u,"rejected verify: its next verify frame carries drafts");
	for (rank=0u; rank<TEST_RANKS; rank++)
	{
		ids[rank] = MockResidentClientPendingEvent(rank,MOCK_EVENT_COMPLETION,0u);
		CHECK(ids[rank] != 0u,"rejected verify: every rank holds the verify frame");
	}
	for (rank=0u; rank<TEST_RANKS; rank++)
		CHECK(MockResidentClientDeliverEvent(rank,ids[rank],MOCK_EVENT_COMPLETION,SPARK_STATUS_BUSY,1u) != 0u,"rejected verify: every rank answers the verify frame BUSY");
	(void)SparkModelBatchEngineProgress(engine,8u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.rejected_submission_count_by_status[SPARK_STATUS_BUSY] == 1u,"rejected verify: the frame is rejected BUSY and requeued");
	clock_gettime(CLOCK_MONOTONIC,&now);
	memset(&request,0,sizeof(request));
	request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	request.descriptor_bytes = sizeof(request);
	request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	request.top_p = 1.0f;
	request.request_id = 1u;
	request.sequence_id = 950u;
	request.prompt_token_ids = script;
	request.prompt_token_count = 154u;
	request.output_token_budget = 100u;
	request.deadline_ns = (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec + UINT64_C(600000000000);
	CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK,"rejected verify: a second request copying the passage, ordered first by its deadline");
	(void)MockResidentClientTakeVerifyShared();
	for (step=0u; step<200u && held == 0u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveResults();
		(void)MockResidentClientDriveDecisions();
		if ( MockResidentClientLastLane(0u,&lane) != 0u && lane.request_id == 1u && lane.context_token_count == 154u )
			held = 1u;
		else
			(void)MockResidentClientDriveCompletions();
	}
	CHECK(held != 0u && state.token_events[1] == 0u,"rejected verify: the second request's last prefill wave is held inside the first request's backoff");
	usleep(30000);
	(void)MockResidentClientDriveCompletions();
	for (frames=0u; MockResidentClientVerifyFrame(frames,&position,&rows) != 0u; frames++)
		;
	for (step=0u; step<20u && MockResidentClientVerifyFrame(frames,&position,&rows) == 0u; step++)
	{
		(void)SparkModelBatchEngineProgress(engine,8u);
		(void)MockResidentClientDriveResults();
		(void)MockResidentClientDriveDecisions();
	}
	CHECK(MockResidentClientVerifyFrame(frames,&position,&rows) != 0u && MockResidentClientTakeVerifyShared() == 1u,"rejected verify: both requests share the next verify frame");
	for (rank=0u; rank<TEST_RANKS; rank++)
	{
		ids[rank] = MockResidentClientPendingEvent(rank,MOCK_EVENT_COMPLETION,0u);
		CHECK(ids[rank] != 0u && MockResidentClientPendingEvent(rank,MOCK_EVENT_COMPLETION,1u) == 0u,"rejected verify: every rank holds only the shared frame");
	}
	for (rank=0u; rank<TEST_RANKS; rank++)
		CHECK(MockResidentClientDeliverEvent(rank,ids[rank],MOCK_EVENT_COMPLETION,SPARK_STATUS_BUSY,1u) != 0u,"rejected verify: every rank answers the shared frame BUSY");
	(void)SparkModelBatchEngineProgress(engine,8u);
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.rejected_submission_count_by_status[SPARK_STATUS_BUSY] == 2u,"rejected verify: the shared frame is rejected BUSY and both requests are requeued");
	usleep(30000);
	TestDriveUntilTerminal(engine,&state,2u,4000u);
	CHECK(MockResidentClientTakeVerifyShared() != 0u,"rejected verify: after the backoff both requests share verify frames");
	memset(&view,0,sizeof(view));
	CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK && view.failed_status == SPARK_STATUS_OK,"rejected verify: the engine is still serving");
	CHECK(state.completed_events[1] == 1u && state.completed_events[2] == 1u && state.error_events[1] == 0u && state.error_events[2] == 0u,"rejected verify: both requests complete");
	CHECK(TestScriptedOutputMatches(&state,1u,script,154u,100u) != 0u && TestScriptedOutputMatches(&state,2u,script,124u,120u) != 0u,"rejected verify: both emit exactly the greedy stream");
	SparkModelBatchEngineDestroy(engine);
}

static void TestScenarioLongVerify(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	uint32_t script[512],submissions,rows,stride,continues,index;
	SparkModelBatchEngineView view;
	TestBatchState state;
	TestLongVerifyScript(script,512u,120u,124u);
	TestRunLongVerify(deployment,runtime_root,script,124u,120u,&state,&view,&submissions,&rows,&stride,&continues);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,124u,120u) != 0u,"long verify: a whole-file copy emits exactly the model's greedy stream");
	CHECK(stride > SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE + 1u && rows > 4u * submissions,"long verify: a long copy is verified in frames longer than a decode chain");
	CHECK(view.speculative_accepted_token_count >= 90u && view.speculative_accepted_token_count == view.speculative_draft_token_count,"long verify: every draft of an exact copy is kept");
	CHECK(submissions != 0u && continues >= submissions,"long verify: every frame after a verify continues on the lease");
	CHECK(TestLaneInputsFollowScript(1u,script,512u) != 0u,"long verify: every decode lane's input token is a committed model token");
	for (index=124u + 30u; index<512u; index+=45u)
		script[index] = 6000u + index;
	TestRunLongVerify(deployment,runtime_root,script,124u,120u,&state,&view,&submissions,&rows,&stride,&continues);
	CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,124u,120u) != 0u,"long verify: an edited copy emits exactly the greedy stream");
	CHECK(view.speculative_accepted_token_count < view.speculative_draft_token_count && view.speculative_accepted_token_count >= 60u,"long verify: drafts past an edit are rejected and the rest kept");
	CHECK(submissions != 0u && continues >= submissions,"long verify: the lease holds after a rejecting verify");
	CHECK(TestLaneInputsFollowScript(1u,script,512u) != 0u,"long verify: a rejected draft never becomes a lane's input");
	TestLongVerifyScript(script,512u,120u,124u);
	MockResidentClientReset();
	{
		SparkModelBatchSubmitRequest request;
		SparkModelBatchRequestHandle handle = 0u;
		SparkModelBatchEngine *engine;
		memset(&state,0,sizeof(state));
		engine = TestConnectFlags(deployment,&state,runtime_root,256u,8u,0u);
		if ( engine == 0 )
			return;
		MockResidentClientSetScript(script,512u);
		MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
		memset(&request,0,sizeof(request));
		request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
		request.descriptor_bytes = sizeof(request);
		request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
		request.request_id = 1u;
		request.sequence_id = 922u;
		request.prompt_token_ids = script;
		request.prompt_token_count = 124u;
		request.output_token_budget = 120u;
		request.temperature = 1.0f;
		request.top_p = 0.95f;
		request.seed = 7u;
		CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK,"long verify: a sampled request is admitted");
		TestDriveUntilTerminal(engine,&state,1u,4000u);
		memset(&view,0,sizeof(view));
		CHECK(SparkModelBatchEngineGetView(engine,&view) == SPARK_STATUS_OK,"long verify: engine view");
		CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,124u,120u) != 0u && view.speculative_accepted_token_count >= 90u,
			"long verify: a sampled request drafts from its history and emits exactly the model's sampled stream");
		SparkModelBatchEngineDestroy(engine);
	}
	{
		uint32_t pass,strides[3];
		for (pass=0u; pass<3u; pass++)
		{
			SparkModelBatchSubmitRequest request;
			SparkModelBatchRequestHandle handle = 0u;
			SparkModelBatchEngine *engine;
			MockResidentClientReset();
			memset(&state,0,sizeof(state));
			engine = TestConnectFlags(deployment,&state,runtime_root,256u,8u,0u);
			if ( engine == 0 )
				return;
			MockResidentClientSetScript(script,512u);
			MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
			MockResidentClientSetRowCost(pass == 0u ? 250u : 10000u);
			if ( pass == 2u )
			{
				memset(&request,0,sizeof(request));
				request.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
				request.descriptor_bytes = sizeof(request);
				request.request_id = 2u;
				request.sequence_id = 924u;
				request.prompt_token_ids = script;
				request.prompt_token_count = 124u;
				request.output_token_budget = 1u;
				request.top_p = 1.0f;
				request.priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE + 1u;
				CHECK(SparkModelBatchEngineSubmit(engine,&request,&handle) == SPARK_STATUS_OK,"long verify: a foreground request is admitted");
				TestDriveUntilTerminal(engine,&state,1u,4000u);
			}
			TestSubmitPrompt(engine,1u,923u,120u,script,124u);
			TestDriveUntilTerminal(engine,&state,1u + (pass == 2u ? 1u : 0u),4000u);
			CHECK(state.completed_events[1] == 1u && TestScriptedOutputMatches(&state,1u,script,124u,120u) != 0u,"long verify: a copy at either priority emits exactly the greedy stream");
			strides[pass] = MockResidentClientTakeVerifyMaxStride();
			SparkModelBatchEngineDestroy(engine);
		}
		CHECK(strides[0] > 32u,"long verify: a memory-bound copy at default priority scales past 32-row frames");
		CHECK(strides[1] != 0u && strides[1] <= SPARK_SPECULATION_FRAME_PROBE_DRAFTS + 1u,"long verify: steep per-row verify cost keeps frame stride V-efficient");
		CHECK(strides[2] != 0u && strides[2] <= SPARK_SPECULATION_FRAME_PROBE_DRAFTS + 1u,"long verify: a request below a served foreground priority keeps its frames priced within eight chained tokens");
	}
	script[124u + 40u] = 6100u;
	MockResidentClientReset();
	{
		SparkModelBatchEngine *engine;
		uint32_t emitted,prefix = 1u;
		memset(&state,0,sizeof(state));
		engine = TestConnectFlags(deployment,&state,runtime_root,256u,8u,0u);
		if ( engine == 0 )
			return;
		MockResidentClientSetScript(script,512u);
		MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
		MockResidentClientSetVerifyCorrupt(1u);
		TestSubmitPrompt(engine,1u,921u,120u,script,124u);
		TestDriveUntilTerminal(engine,&state,1u,4000u);
		MockResidentClientSetVerifyCorrupt(0u);
		emitted = state.token_events[1] < 128u ? state.token_events[1] : 128u;
		for (index=0u; index<emitted; index++)
			if ( state.token_ids[1][index] != script[124u + index] )
				prefix = 0u;
		CHECK(state.completed_events[1] == 0u && state.error_events[1] == 1u && emitted < 120u && prefix != 0u,
			"long verify: a node kept count that disagrees with the drafts fails the request and emits no wrong token");
		(void)SparkModelBatchEngineDestroy(engine);
	}
}

static void TestScenarioDecodeAfterPrefill(const SparkModelResidentDeployment *deployment,const char *runtime_root)
{
	TestBatchState state = {0};
	SparkModelBatchEngineConfiguration configuration;
	SparkModelBatchEngine *engine;
	uint32_t prompt[16] = {11u,12u,13u,14u,15u,16u,17u,18u,19u,20u,21u,22u,23u,24u,25u,26u};
	uint32_t index,last_first,first_second;
#ifndef DEBUG
	MockResidentClientReset();
	engine = 0;
	TestConfigure(&configuration,deployment,&state,runtime_root,4u,8u,SPARK_MODEL_BATCH_ENGINE_FLAG_DECODE_AFTER_PREFILL);
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_INVALID_ARGUMENT && engine == 0,"decode after prefill: a release engine refuses the DEBUG measurement barrier");
	return;
#endif
	MockResidentClientReset();
	engine = TestConnectFlags(deployment,&state,runtime_root,4u,8u,SPARK_MODEL_BATCH_ENGINE_FLAG_DECODE_AFTER_PREFILL);
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	TestSubmitPrompt(engine,1u,701u,3u,prompt,4u);
	for (index=2u; index<=6u; index++)
		TestSubmitPrompt(engine,index,700u + index,3u,prompt,16u);
	TestDriveUntilTerminal(engine,&state,6u,4000u);
	last_first = 0u;
	first_second = UINT32_MAX;
	for (index=1u; index<=6u; index++)
	{
		CHECK(state.completed_events[index] == 1u && state.token_events[index] == 3u,"decode after prefill: every request completes its budget");
		last_first = state.first_token_order[index] > last_first ? state.first_token_order[index] : last_first;
		first_second = state.second_token_order[index] < first_second ? state.second_token_order[index] : first_second;
	}
	CHECK(last_first != 0u && last_first < first_second,"decode after prefill: no request decodes before every prompt has its first token");
	SparkModelBatchEngineDestroy(engine);
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = TestConnectFlags(deployment,&state,runtime_root,4u,40u,SPARK_MODEL_BATCH_ENGINE_FLAG_DECODE_AFTER_PREFILL);
	if ( engine == 0 )
		return;
	for (index=1u; index<=32u; index++)
		CHECK(TestSubmitPromptStatus(engine,index,800u + index,3u,prompt,8u) == SPARK_STATUS_OK,"decode after prefill: requests up to the resident capacity are admitted");
	CHECK(TestSubmitPromptStatus(engine,33u,833u,3u,prompt,8u) == SPARK_STATUS_CAPACITY_EXCEEDED,"decode after prefill: a request past the resident capacity is refused before it can deadlock the barrier");
	SparkModelBatchEngineDestroy(engine);
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	engine = 0;
	TestConfigure(&configuration,deployment,&state,runtime_root,4u,8u,UINT32_C(0x00000002));
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_INVALID_ARGUMENT && engine == 0,"decode after prefill: an unknown engine flag is refused");
}

typedef struct TestHighBatchState
{
	uint32_t token_events[65];
	uint32_t completed_events[65];
	uint32_t error_events[65];
	uint32_t total_terminals;
	uint32_t total_errors;
} TestHighBatchState;

static void TestHighBatchEvent(void *context, const SparkModelBatchEvent *event)
{
	TestHighBatchState *s = (TestHighBatchState *)context;
	uint64_t id = event->request_id;
	if ( id == 0u || id > 64u )
		return;
	if ( event->kind == SPARK_MODEL_BATCH_EVENT_TOKEN )
		s->token_events[id]++;
	else if ( event->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED )
	{
		s->completed_events[id]++;
		s->total_terminals++;
	}
	else if ( event->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED ||
		event->kind == SPARK_MODEL_BATCH_EVENT_ERROR )
	{
		s->error_events[id]++;
		s->total_errors++;
		s->total_terminals++;
	}
}

static void TestScenarioHighConcurrencyBatch(const SparkModelResidentDeployment *deployment, const char *runtime_root, uint32_t batch)
{
	SparkModelResidentDeployment high;
	SparkModelBatchEngineConfiguration configuration;
	TestHighBatchState state;
	SparkSpeculationFrameModel frame_model;
	SparkModelBatchEngine *engine;
	uint32_t prompt[4], index, step, max_decode_lanes, ok_tokens = 1u;
	MockResidentClientReset();
	memset(&state,0,sizeof(state));
	memset(&frame_model,0,sizeof(frame_model));
	high = *deployment;
	high.runtime_limits.max_active_sequence_count = batch;
	high.runtime_limits.resident_sequence_capacity = batch;
	high.runtime_limits.max_input_row_count = 256u;
	high.runtime_limits.kv_logical_page_capacity = 256u;
	high.runtime_limits.kv_physical_page_capacity = 256u;
	TestConfigure(&configuration,&high,0,runtime_root,256u,batch,0u);
	configuration.event_function = TestHighBatchEvent;
	configuration.event_context = &state;
	engine = 0;
	CHECK(SparkModelBatchEngineConnect(&configuration,&engine) == SPARK_STATUS_OK && engine != 0,
		"high concurrency: batch engine connects at requested concurrency");
	if ( engine == 0 )
		return;
	MockResidentClientSetAutoTokens(1u);
	MockResidentClientSetFinalRank(TEST_RANKS - 1u,1u);
	for (index=1u; index<=batch; index++)
	{
		prompt[0] = 100u + index;
		prompt[1] = 200u + index;
		prompt[2] = 300u + index;
		prompt[3] = 400u + index;
		TestSubmitPrompt(engine,index,9000u + index,4u,prompt,4u);
	}
	for (step=0u; step<4000u && state.total_terminals < batch; step++)
	{
		(void)SparkModelBatchEngineProgress(engine, 8u);
		(void)MockResidentClientDriveAll();
		TestPause(engine);
	}
	max_decode_lanes = MockResidentClientTakeMaxDecodeLanes();
	for (index=1u; index<=batch; index++)
		if ( state.completed_events[index] != 1u || state.token_events[index] != 4u || state.error_events[index] != 0u )
			ok_tokens = 0u;
	CHECK(state.total_terminals == batch && state.total_errors == 0u && ok_tokens != 0u,
		"high concurrency: every concurrent request finishes all budgeted tokens with zero errors");
	CHECK(max_decode_lanes == batch,
		"high concurrency: decode wave reaches full configured concurrency");
	SparkSpeculationFrameObserveBatchStep(&frame_model,batch,1u,2048u,100000000ull);
	CHECK(SparkSpeculationFrameBatchStepCost(&frame_model,batch,2048u) > 0.0f,
		"high concurrency: batch step latency model tracks concurrency up to 64");
	SparkModelBatchEngineDestroy(engine);
}

int main(void)
{
	SparkModelResidentDeployment deployment;
	char path[512];
	char runtime_root[256];

	assert(getcwd(runtime_root,sizeof(runtime_root)) != 0);
	(void)snprintf(path,sizeof(path),"%s/mock-batch-deployment.json",runtime_root);
	TestWriteDeployment(path,runtime_root,TEST_MODEL_SERVING_ADAPTER_PATH);
	assert(SparkModelResidentDeploymentLoad(path,&deployment) == SPARK_STATUS_OK);
	deployment.eos_token_count = 1u;
	deployment.eos_token_ids[0] = 154820u;

	char *coordinator_root = deployment.nodes[0].runtime_root;
	deployment.nodes[0].runtime_root = "/remote-resident-only/runtime";
	TestScenarioHappyPath(&deployment,runtime_root);
	deployment.nodes[0].runtime_root = coordinator_root;
	TestScenarioEventDeadlines(&deployment,runtime_root);
	TestScenarioSubmissionFloor(&deployment,runtime_root);
	TestScenarioHappyPath(&deployment,runtime_root);
	TestScenarioDeploymentPositionLimit(&deployment,runtime_root);
	TestScenarioRankDiesMidDecode(&deployment,runtime_root);
	TestScenarioRankKilledAndRevived(&deployment,runtime_root);
	TestScenarioRankReturnsDuringProgress(&deployment,runtime_root);
	TestScenarioCachedPrefixSessionReset(&deployment,runtime_root);
	TestScenarioPrefixIndexSurvivesRestart(&deployment,runtime_root);
	TestScenarioPeerPrefixIndex(&deployment,runtime_root);
	TestScenarioPrefixIndexRefusesCorruptFile(&deployment,runtime_root);
	TestScenarioPrefixIndexRemovesStaleTemporaries(&deployment,runtime_root);
	TestScenarioStatusReport(&deployment,runtime_root);
	TestScenarioPartialPrefixAppend(&deployment,runtime_root);
	TestScenarioChainPublishesFinalCheckpoint(&deployment,runtime_root);
	TestScenarioChainPublishesAtBlockBoundary(&deployment,runtime_root);
	TestScenarioSingleTokenEosPublishesTail(&deployment,runtime_root);
	TestScenarioRequestStopPublishesTail(&deployment,runtime_root);
	TestScenarioChainEosCheckpoint(&deployment,runtime_root);
	TestScenarioGeneratedCheckpointIdentity(&deployment,runtime_root,1u);
	TestScenarioGeneratedCheckpointIdentity(&deployment,runtime_root,3u);
	TestScenarioCanonicalPrefillChunks(&deployment,runtime_root);
	TestScenarioSharedPrefillRows(&deployment,runtime_root);
	TestScenarioStreamedPrefillDefers(&deployment,runtime_root);
	TestScenarioStreamedSpanBudget(&deployment,runtime_root);
	TestScenarioInteractiveFirst(&deployment,runtime_root);
	TestScenarioBackgroundNeverStreams(&deployment,runtime_root);
	TestScenarioCancelBetweenWavesFreesSequence(&deployment,runtime_root);
	TestScenarioConcurrentPrefillYieldsToDecode(&deployment,runtime_root);
	TestScenarioChainTimeBound(&deployment,runtime_root);
	TestScenarioDecodeAfterPrefill(&deployment,runtime_root);
	TestScenarioPartialCopyCapacity(&deployment,runtime_root);
	TestScenarioSamplingValidation(&deployment,runtime_root);
	TestScenarioLogprobs(&deployment,runtime_root);
	TestScenarioTruncatedChains(&deployment,runtime_root);
	TestScenarioAdapterContextLimit(&deployment,runtime_root);
	TestScenarioChainBoundWhilePrefillWaits(&deployment,runtime_root);
	TestScenarioMeasurements(&deployment,runtime_root);
	TestScenarioStalePrefixRecomputes(&deployment,runtime_root);
	TestScenarioStalePrefixTerminates(&deployment,runtime_root);
	TestScenarioStalePrefixIsolatesLanes(&deployment,runtime_root);
	TestScenarioSharedPrefixReservation(&deployment,runtime_root);
	TestScenarioSharedMidBlockPrefixDecode(&deployment,runtime_root);
	TestScenarioSharedBlocksAcrossChains(&deployment,runtime_root);
	TestScenarioVerificationFailureIsFatal(&deployment,runtime_root);
	TestScenarioRankBusyBackpressure(&deployment,runtime_root);
	TestScenarioBusyRestoreDeadline(&deployment,runtime_root);
	TestScenarioPendingRestoreRetries(&deployment,runtime_root);
	TestScenarioWaitBehindBackgroundWave(&deployment,runtime_root);
	TestScenarioDriverIoError(&deployment,runtime_root);
	TestScenarioPartiallyAdmittedPrefillReleases(&deployment,runtime_root);
	TestScenarioInflightExpiryHoldsSlot(&deployment,runtime_root);
	TestScenarioBusyAdmittedPrefillReleases(&deployment,runtime_root);
	TestScenarioCancelledInflightPrefillBusy(&deployment,runtime_root);
	TestScenarioCompletionBeforeResult(&deployment,runtime_root);
	TestScenarioEosEarlyStop(&deployment,runtime_root);
	TestScenarioTwoRequestsRankDies(&deployment,runtime_root);
	TestScenarioAdapterCacheModes(runtime_root);
	TestScenarioHighConcurrencyBatch(&deployment,runtime_root,32u);
	TestScenarioHighConcurrencyBatch(&deployment,runtime_root,64u);

	SparkModelResidentDeploymentReset(&deployment);
	MockResidentClientReset();
	(void)unlink(path);

	fprintf(stderr,"%s: %u checks, %u failures\n",
		"test_model_batch_engine_mock", test_checks, test_failures);
	return( test_failures != 0u ? 1 : 0 );
}
