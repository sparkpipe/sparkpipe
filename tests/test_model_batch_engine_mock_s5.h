#pragma once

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
