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

#include "test_model_batch_engine_mock_s1.h"
#include "test_model_batch_engine_mock_s2.h"
#include "test_model_batch_engine_mock_s3.h"
#include "test_model_batch_engine_mock_s4.h"
#include "test_model_batch_engine_mock_s5.h"
#include "test_model_batch_engine_mock_s6.h"
#include "test_model_batch_engine_mock_s7.h"
#include "test_model_batch_engine_mock_s8.h"
