#pragma once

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
