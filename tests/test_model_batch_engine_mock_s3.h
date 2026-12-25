#pragma once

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
