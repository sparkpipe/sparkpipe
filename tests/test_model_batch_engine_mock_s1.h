#pragma once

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
