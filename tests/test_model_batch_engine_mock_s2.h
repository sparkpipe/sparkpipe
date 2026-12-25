#pragma once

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
