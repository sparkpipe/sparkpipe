#pragma once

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
