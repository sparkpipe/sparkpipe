#pragma once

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
