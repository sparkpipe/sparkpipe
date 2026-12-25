#pragma once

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
