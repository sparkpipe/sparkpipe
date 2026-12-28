#pragma once


static void mbe_pfx_idx_digest(const SparkModelBatchEngine * engine, uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
	const SparkModelServingAdapterDescriptor * descriptor = engine->adapter_descriptor;
	SparkPrefixIndexModelDigest(descriptor->adapter_id, descriptor->model_id, descriptor->model_revision, descriptor
		->artifact_sha256, digest);
}

static SparkStatus mbe_load_pfx_idx(SparkModelBatchEngine * engine) {
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	uint32_t count = 0u, imported = 0u, skipped = 0u, stale = 0u;
	const char * reason = 0;
	SparkStatus status;
	if (SparkPrefixIndexFileRemoveStale(engine->prefix_index_path, &stale) != SPARK_STATUS_OK)
	fprintf(stderr, "batch engine prefix index cannot scan for stale temporaries path=%s\n", engine->
		prefix_index_path);
	engine->prefix_index_scratch = (SparkPrefixCacheCommittedRecord *) mbe_alloc_buf(engine->
		prefix_cache_entry_capacity, sizeof (engine->prefix_index_scratch[0]));
	if (engine->prefix_index_scratch == 0) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	mbe_pfx_idx_digest(engine, digest);
	status = SparkPrefixIndexFileRead(engine->prefix_index_path, digest, engine->cache_block_token_count, engine->
		prefix_index_scratch, engine->prefix_cache_entry_capacity, &count, &reason);
	if (status == SPARK_STATUS_OK) status = SparkPrefixCacheImportCommitted(&engine->prefix_cache, engine->
		prefix_index_scratch, count, &imported, &skipped);
	else if (status != SPARK_STATUS_NOT_FOUND) {
		engine->prefix_index_refused_count++;
		fprintf(stderr, "batch engine prefix index refused path=%s reason=%s\n", engine->prefix_index_path, reason != 0
			? reason : "io");
	}
	if (status == SPARK_STATUS_OK) engine->prefix_index_loaded_record_count = imported;
	fprintf(stderr,
		"batch engine prefix index load path=%s records=%u imported=%u skipped=%u stale_temporaries_removed=%u status=%s\n",
		engine->prefix_index_path, count, imported, skipped, stale, SparkStatusToString(status));
	status = SparkPrefixIndexWriterStart(&engine->prefix_index_writer, engine->prefix_index_path, digest, engine->
		cache_block_token_count, engine->prefix_cache_entry_capacity);
	if (status != SPARK_STATUS_OK) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	engine->prefix_index_loaded = 1u;
	engine->next_status_ns = SparkMonotonicNs() + SPARK_MODEL_BATCH_STATUS_INTERVAL_NS;
	return SPARK_STATUS_OK;
}

static void mbe_save_pfx_idx(SparkModelBatchEngine * engine, uint64_t now_ns) {
	uint64_t start, elapsed;
	uint32_t count = 0u;
	if (engine->prefix_index_loaded == 0u || engine->prefix_index_dirty == 0u || SparkPrefixIndexWriterIdle(&engine->
		prefix_index_writer) == 0u) return;
	start = now_ns;
	if (SparkPrefixCacheExportCommitted(&engine->prefix_cache, SparkPrefixIndexWriterBuffer(&engine->
		prefix_index_writer), engine->prefix_cache_entry_capacity, &count) != SPARK_STATUS_OK)
	return;
	elapsed = SparkMonotonicNs() - start;
	if (elapsed > engine->prefix_index_export_ns_maximum) engine->prefix_index_export_ns_maximum = elapsed;
	engine->prefix_index_dirty = 0u;
	SparkPrefixIndexWriterSubmit(&engine->prefix_index_writer, count);
}
static SparkStatus mbe_open_dft_srv(const SparkModelResidentDeployment * deployment, SparkModelBatchEngine *
	engine) {
	const SparkModelResidentDraftServer * server = &deployment->draft_server;
	SparkDraftBridgeConfig config;
	SparkStatus status;
	if (server->host == 0) return SPARK_STATUS_OK;
	if (engine->verify_capable == 0u) {
		fprintf(stderr, "batch engine: draft server %s:%u configured but the adapter cannot verify drafts\n", server->
			host, server->port);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	memset(&config, 0, sizeof (config));
	config.abi_version = SPARK_DRAFT_BRIDGE_ABI_VERSION;
	config.descriptor_bytes = SPARK_DRAFT_BRIDGE_CONFIG_BYTES;
	config.host = server->host;
	config.port = server->port;
	memcpy(config.target_model, server->target_model, sizeof (config.target_model));
	config.max_committed_tokens = engine->max_context_tokens;
	config.max_nodes = SPARK_SPECULATION_TREE_FRAME_MAX_ROWS;
	config.connect_timeout_ms = SPARK_MODEL_BATCH_MODEL_DRAFT_CONNECT_MS;
	config.io_timeout_ms = server->wait_ms + SPARK_MODEL_BATCH_MODEL_DRAFT_IO_SLACK_MS;
	status = SparkDraftBridgeInitialize(&config, &engine->draft_bridge);
	if (status != SPARK_STATUS_OK) {
		fprintf(stderr, "batch engine: draft server %s:%u refused its configuration (status %" PRId32 ")\n", server->
			host, server->port, (int32_t) status);
		SPARK_RETURN(status);
	}
	engine->draft_depth = server->depth;
	engine->draft_wait_ms = server->wait_ms;
	engine->draft_min_confidence = server->min_confidence;
	engine->draft_rate_floor = server->draft_rate_floor > 0.0f ?
	server->draft_rate_floor : SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_FLOOR;
	fprintf(stderr,
		"batch engine: model drafts from %s:%u target %s depth %u wait %u ms confidence cut %.2f; lookup matches of %u "
		"or more keep the lookup draft\n",
	server->host, server->port, server->target_model, server->depth, server->wait_ms, (double) server->min_confidence,
		SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH);
	return SPARK_STATUS_OK;
}
static void mbe_copy_cfg_limits(const SparkModelBatchEngineConfiguration *cfg, SparkModelBatchEngine *eng)
{
	const SparkModelServingRuntimeLimits *lim = &cfg->deployment->runtime_limits;
	const uint32_t shr = cfg->deployment->max_shared_input_row_count;
	eng->request_capacity = cfg->request_capacity;
	eng->resident_sequence_capacity = lim->resident_sequence_capacity;
	eng->kv_logical_page_capacity = lim->kv_logical_page_capacity;
	eng->kv_physical_page_capacity = lim->kv_physical_page_capacity;
	eng->max_context_tokens = SparkModelBatchContextLimit(cfg);
	eng->context_tokens = eng->max_context_tokens;
	eng->inflight_budget_ns = cfg->inflight_budget_ns;
	eng->max_prefill_rows = cfg->max_prefill_rows_per_submission;
	eng->streamed_min_tokens = cfg->deployment->streamed_prefill_min_tokens;
	eng->deferring_slot = UINT32_MAX;
	eng->max_shared_prefill_rows = (shr != 0u && shr < eng->max_prefill_rows) ? shr : eng->max_prefill_rows;
	eng->max_active_sequence_count = lim->max_active_sequence_count;
	eng->max_ipc_block_identities = lim->max_input_row_count < SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT
		? lim->max_input_row_count : SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT;
	eng->scratch_row_capacity = eng->max_prefill_rows > eng->max_active_sequence_count
		? eng->max_prefill_rows : eng->max_active_sequence_count;
	eng->submission_capacity = lim->max_inflight_submission_count;
	eng->maximum_messages_per_rank = cfg->maximum_messages_per_rank_per_progress;
	eng->stop_token_count = cfg->stop_token_count;
	memcpy(eng->stop_token_ids, cfg->stop_token_ids, eng->stop_token_count * sizeof(uint32_t));
	memcpy(eng->stop_token_ids + eng->stop_token_count, cfg->deployment->eos_token_ids,
		cfg->deployment->eos_token_count * sizeof(uint32_t));
	eng->stop_token_count += cfg->deployment->eos_token_count;
	eng->event_function = cfg->event_function;
	eng->event_context = cfg->event_context;
	eng->admission_open = 1u;
	eng->decode_barrier_closed = (cfg->flags & SPARK_MODEL_BATCH_ENGINE_FLAG_DECODE_AFTER_PREFILL) != 0u ? 1u : 0u;
	eng->next_work_kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	eng->cache_publication_epoch = 1u;
}

static void mbe_setup_adapter_caps(const SparkModelBatchEngineConfiguration *cfg, SparkModelBatchEngine *eng)
{
	const uint32_t caps = eng->adapter_descriptor->capability_flags;
	eng->max_concurrent_prefill_rows = cfg->max_concurrent_prefill_rows != 0u
		? cfg->max_concurrent_prefill_rows : SPARK_MODEL_BATCH_ENGINE_DEFAULT_CONCURRENT_PREFILL_ROWS;
	if (eng->max_concurrent_prefill_rows < eng->cache_block_token_count)
		eng->max_concurrent_prefill_rows = eng->cache_block_token_count;
	if (eng->max_concurrent_prefill_rows > eng->max_prefill_rows)
		eng->max_concurrent_prefill_rows = eng->max_prefill_rows;
	eng->active_prefill_budget = eng->max_prefill_rows;
	eng->verify_capable = (caps & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) != 0u ? 1u : 0u;
	eng->tree_capable = (eng->verify_capable != 0u &&
		(caps & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY) != 0u &&
		eng->adapter_descriptor->tree_slot_grain != 0u) ? 1u : 0u;
	eng->tree_slot_grain = eng->tree_capable != 0u ? eng->adapter_descriptor->tree_slot_grain : 0u;
	if (eng->tree_capable != 0u) {
		fprintf(stderr, "batch engine: tree verify frames with up to %u branches, slot grain %u\n",
			SPARK_MODEL_BATCH_TREE_BRANCHES, eng->tree_slot_grain);
	}
}

static SparkStatus SparkModelBatchInitialize(const SparkModelBatchEngineConfiguration *cfg,
	SparkModelBatchEngine *eng)
{
	SparkStatus st;
	mbe_copy_cfg_limits(cfg, eng);
	if (eng->decode_barrier_closed != 0u) {
		fprintf(stderr, "batch engine DEBUG decode-after-prefill barrier armed: "
			"decode waits until every submitted prompt has finished prefill\n");
	}
	if (eng->max_prefill_rows > cfg->deployment->runtime_limits.max_input_row_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st = SparkModelBatchConnectPipeline(cfg, eng);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	eng->adapter_descriptor = SparkModelPipelineClientGetAdapterDescriptor(eng->pipeline);
	if (eng->adapter_descriptor == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	eng->cache_block_token_count = eng->adapter_descriptor->cache_block_token_count;
	if (eng->cache_block_token_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	mbe_setup_adapter_caps(cfg, eng);
	mbe_log_kv_mode(eng);
	st = mbe_open_dft_srv(cfg->deployment, eng);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	eng->pipeline_depth = SparkModelBatchSchedulerPipelineDepth(eng->adapter_descriptor->capability_flags,
		eng->adapter_descriptor->stage_count, eng->adapter_descriptor->parallel_group_size);
	eng->prefix_cache_entry_capacity = eng->kv_logical_page_capacity;
	eng->prefix_cache_binding_capacity = eng->kv_logical_page_capacity;
	st = SparkModelBatchAllocate(eng);
	if (eng->requests != 0 && eng->resident_slot_next != 0)
		mbe_init_free_list(eng);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	strcpy(eng->prefix_index_path, cfg->prefix_index_path);
	for (eng->peer_prefix_index_count = 0u; eng->peer_prefix_index_count < cfg->peer_prefix_index_count;
		eng->peer_prefix_index_count++)
		strcpy(eng->peer_prefix_index_paths[eng->peer_prefix_index_count],
			cfg->peer_prefix_index_paths[eng->peer_prefix_index_count]);
	return mbe_load_pfx_idx(eng);
}

SparkStatus SparkModelBatchEngineConnect(const SparkModelBatchEngineConfiguration * configuration,
	SparkModelBatchEngine * *engine_out) {
	SparkModelBatchEngine * engine;
	SparkStatus status;
	if (engine_out == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*engine_out = 0;
	status = SparkModelBatchValidateConfiguration(configuration);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	engine = (SparkModelBatchEngine *) mbe_alloc_buf(1u, sizeof (*engine));
	if (engine == 0) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = SparkModelBatchInitialize(configuration, engine);
	if (status != SPARK_STATUS_OK) {
		(void) SparkModelBatchEngineDestroy(engine);
		SPARK_RETURN(status);
	}
	*engine_out = engine;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelBatchEngineDestroy(SparkModelBatchEngine * engine) {
	SparkModelPipelineClientView pipeline_view;
	SparkStatus status;
	if (engine == 0) return (SPARK_STATUS_OK);
	if (engine->live_request_count != 0u || engine->inflight_submission_count != 0u) SPARK_FAIL(SPARK_STATUS_BUSY);
	if (engine->requests != 0 && engine->resident_slot_next != 0 && engine->free_resident_slot_count != engine->
		resident_sequence_capacity)
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (engine->pipeline != 0) {
		status = SparkModelPipelineClientGetView(engine->pipeline, &pipeline_view);
		if (status != SPARK_STATUS_OK || pipeline_view.active_transaction_count != 0u) return (status != SPARK_STATUS_OK
			? status : SPARK_STATUS_BUSY);
	}
	if (engine->prefix_index_loaded != 0u) {
		SparkPrefixIndexWriterWaitIdle(&engine->prefix_index_writer);
		engine->prefix_index_dirty = 1u;
		mbe_save_pfx_idx(engine, SparkMonotonicNs());
		SparkPrefixIndexWriterStop(&engine->prefix_index_writer);
		engine->prefix_index_loaded = 0u;
	}
	SparkDraftBridgeDestroy(engine->draft_bridge);
	engine->draft_bridge = 0;
	SparkModelPipelineClientDestroy(engine->pipeline);
	SparkModelBatchFreeBuffers(engine);
	mbe_free_buf(engine);
	return SPARK_STATUS_OK;
}

static uint32_t mbe_req_id_exists(const SparkModelBatchEngine * engine, uint64_t request_id, uint64_t sequence_id)
	{
	uint32_t index;
	for (index = SparkModelBatchNextLive(engine, 0u);
		 index < engine->request_capacity;
		 index = SparkModelBatchNextLive(engine, index + 1u))
	if (engine->requests[index].state != SPARK_MODEL_BATCH_REQUEST_FREE && (engine->requests[index].request_id ==
		request_id || engine->requests[index].sequence_id == sequence_id))
	return (1u);
	return (0u);
}

static SparkStatus mbe_check_sub_pts(const SparkModelBatchSubmitRequest *req)
{
	uint32_t pt;
	if (req->cache_point_count > SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (pt = 0u; pt < req->cache_point_count; pt++) {
		if (req->cache_points[pt] == 0u || (pt != 0u && req->cache_points[pt] <= req->cache_points[pt - 1u]))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mbe_check_sub_fields(const SparkModelBatchSubmitRequest *req)
{
	if (!SparkSamplingTemperatureValid(req->temperature) || (req->temperature == 0.0f && req->seed != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!req->request_id || !req->sequence_id || !req->prompt_token_ids)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!req->prompt_token_count || !req->output_token_budget)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (req->stop_token_count > SPARK_MODEL_BATCH_ENGINE_MAX_REQUEST_STOP_TOKEN_COUNT ||
		(req->stop_token_count != 0u && req->stop_token_ids == 0))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!SparkSamplingTopPValid(req->top_p) || req->top_k > SPARK_SAMPLING_MAX_TOP_K ||
		req->logprobs > SPARK_SAMPLING_MAX_LOGPROBS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (req->temperature == 0.0f && (req->top_p != 1.0f || req->top_k != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return mbe_check_sub_pts(req);
}

static SparkStatus mbe_check_sub_caps(const SparkModelBatchEngine *eng, const SparkModelBatchSubmitRequest *req)
{
	const uint32_t caps = eng->adapter_descriptor->capability_flags;
	if (req->temperature != 0.0f && (caps & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ((req->top_p != 1.0f || req->top_k != 0u) &&
		(caps & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING_TRUNCATION) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (req->logprobs != 0u && (caps & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (req->prompt_token_count > eng->context_tokens ||
		req->output_token_budget > eng->context_tokens - req->prompt_token_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (!SparkModelBatchSchedulerRequestFitsPageCapacity(eng->cache_block_token_count,
		eng->kv_physical_page_capacity, req->prompt_token_count, req->output_token_budget))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (mbe_req_id_exists(eng, req->request_id, req->sequence_id) != 0u)
		SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	return SPARK_STATUS_OK;
}

static SparkStatus SparkModelBatchValidateSubmit(const SparkModelBatchEngine *eng,
	const SparkModelBatchSubmitRequest *req)
{
	SparkStatus st;
	if (eng == 0 || req == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (req->abi_version != SPARK_MODEL_BATCH_ENGINE_ABI_VERSION ||
		req->descriptor_bytes != SPARK_MODEL_BATCH_SUBMIT_REQUEST_BYTES)
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	st = mbe_check_sub_fields(req);
	if (st != SPARK_STATUS_OK)
		return st;
	return mbe_check_sub_caps(eng, req);
}

static void mbe_load_req_cache_pts(const SparkModelBatchEngine *eng, const SparkModelBatchSubmitRequest *req,
	SparkModelBatchRequestState *st)
{
	const uint32_t blk = eng->cache_block_token_count;
	uint32_t pt;
	st->cache_point_count = 0u;
	st->cache_point_min_advance = req->cache_point_min_advance;
	if (eng->adapter_descriptor->cache_checkpoint_token_count == 0u)
		return;
	for (pt = 0u; pt < req->cache_point_count && req->cache_points[pt] < req->prompt_token_count; pt++) {
		const uint32_t raw_pt = req->cache_points[pt];
		const uint32_t min_al = raw_pt >= blk ? raw_pt : 0u;
		const uint32_t aligned = req->cache_point_min_advance != 0u ? min_al : (raw_pt / blk) * blk;
		if (aligned != 0u && (st->cache_point_count == 0u || aligned > st->cache_points[st->cache_point_count - 1u]))
			st->cache_points[st->cache_point_count++] = aligned;
	}
}

static uint32_t mbe_calc_prior_alpha(const SparkModelBatchEngine *eng)
{
	if (eng->verify_lane_count < 8u || eng->accepted_draft_token_count * 20u < 43u * eng->verify_lane_count)
		return 0u;
	return eng->accepted_draft_token_count >= 3u * eng->verify_lane_count ? 5u : 7u;
}

static void mbe_populate_req_slot(SparkModelBatchEngine *eng, uint32_t slot, const SparkModelBatchSubmitRequest *req,
	SparkModelBatchRequestState *st)
{
	st->generation++;
	if (st->generation == 0u)
		st->generation = 1u;
	st->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL;
	st->priority = req->priority;
	st->deadline_ns = req->deadline_ns;
	st->sampling = SparkSamplingRuleWith(req->temperature, req->seed, req->top_p, req->top_k, req->logprobs);
	st->drafts_disabled = req->drafts_disabled != 0u ? 1u : 0u;
	mbe_load_req_cache_pts(eng, req, st);
	st->stop_token_count = req->stop_token_count;
	if (req->stop_token_count != 0u)
		memcpy(st->stop_token_ids, req->stop_token_ids, (size_t)req->stop_token_count * sizeof(uint32_t));
	st->prompt_token_count = req->prompt_token_count;
	st->output_token_budget = req->output_token_budget;
	st->request_id = req->request_id;
	st->sequence_id = req->sequence_id;
	st->handle = SparkModelBatchMakeHandle(slot, st->generation);
	st->accepted_ns = SparkMonotonicNs();
	memcpy(SparkModelBatchRequestTokens(eng, slot), req->prompt_token_ids,
		(size_t)req->prompt_token_count * sizeof(uint32_t));
	st->draft_count = 0u;
	st->draft_tree = 0u;
	st->draft_trunk_rows = 0u;
	st->draft_class = 0u;
	st->draft_run_drafts = 0u;
	st->draft_proven = 0u;
	st->draft_rejected_source = UINT32_MAX;
	st->model_rate_tokens = 0.0f;
	st->model_rate_ns = 0.0f;
	st->model_rate_frames = 0.0f;
	st->model_wait_ns = 0.0f;
	st->trace_draft_wait_ns = 0.0f;
	st->trace_completed_ns = 0u;
	st->model_backoff_until = 0u;
	st->model_backoff_tokens = SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_TOKENS;
	st->batch_model_backoff_until = 0u;
	st->batch_model_backoff_tokens = 0u;
	memset(st->draft_hazards, 0, sizeof(st->draft_hazards));
	st->high_prior_alpha = mbe_calc_prior_alpha(eng);
}

static SparkStatus mbe_bind_req_lookup(SparkModelBatchEngine *eng, uint32_t slot, uint32_t prompt_cnt,
	SparkModelBatchRequestState *st)
{
	SparkStatus status;
	if (eng->verify_capable == 0u)
		return SPARK_STATUS_OK;
	status = SparkSpeculationLookupIndexBind(&st->lookup,
		&eng->lookup_heads[(uint64_t)slot * SPARK_MODEL_BATCH_LOOKUP_BUCKETS], SPARK_MODEL_BATCH_LOOKUP_BUCKETS,
		&eng->lookup_chain[(uint64_t)slot * eng->max_context_tokens], eng->max_context_tokens,
		SPARK_MODEL_BATCH_LOOKUP_GRAM);
	if (status == SPARK_STATUS_OK)
		status = SparkSpeculationLookupIndexAppend(&st->lookup, SparkModelBatchRequestTokens(eng, slot), prompt_cnt);
	if (status != SPARK_STATUS_OK) {
		const uint32_t gen = st->generation;
		SpBatchClearSlot(eng, slot, prompt_cnt, st->lookup.length, st->lookup.heads != 0 ? 1u : 0u);
		memset(st, 0, sizeof(*st));
		st->generation = gen;
		st->resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
		st->next_free_slot = eng->free_request_head;
		eng->free_request_head = slot;
		SPARK_RETURN(status);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelBatchEngineSubmit(SparkModelBatchEngine *eng, const SparkModelBatchSubmitRequest *req,
	SparkModelBatchRequestHandle *handle_out)
{
	SparkModelBatchRequestState *st;
	SparkStatus status;
	uint32_t slot;
	if (handle_out == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*handle_out = SPARK_MODEL_BATCH_ENGINE_INVALID_REQUEST_HANDLE;
	status = SparkModelBatchValidateSubmit(eng, req);
	if (status != SPARK_STATUS_OK)
		return status;
	if (eng->failed_status != SPARK_STATUS_OK)
		return (SparkStatus)eng->failed_status;
	if (eng->admission_open == 0u || eng->free_request_head == SPARK_MODEL_BATCH_NO_SLOT)
		return SPARK_STATUS_BUSY;
	if (eng->decode_barrier_closed != 0u && eng->live_request_count >= eng->resident_sequence_capacity)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	slot = eng->free_request_head;
	st = &eng->requests[slot];
	eng->free_request_head = st->next_free_slot;
	mbe_populate_req_slot(eng, slot, req, st);
	status = mbe_bind_req_lookup(eng, slot, req->prompt_token_count, st);
	if (status != SPARK_STATUS_OK)
		return status;
	SparkSha256Initialize(&st->cache_published_digest_context);
	SparkModelBatchMarkLive(eng, slot, 1u);
	eng->live_request_count++;
	if (req->priority > eng->served_priority)
		eng->served_priority = req->priority;
	eng->submitted_request_count++;
	eng->next_progress_ns = 1u;
	*handle_out = st->handle;
	SparkModelBatchEmit(eng, st, SPARK_MODEL_BATCH_EVENT_REQUEST_ACCEPTED, SPARK_STATUS_OK, 0u, 0u, 0, 0u);
	return SPARK_STATUS_OK;
}

static uint32_t mbe_req_state_inflight(uint32_t state)
{
	if (state == SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT || state == SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT)
		return 1u;
	if (state == SPARK_MODEL_BATCH_REQUEST_RELEASE_INFLIGHT || state == SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT)
		return 1u;
	return state == SPARK_MODEL_BATCH_REQUEST_COMPLETING ? 1u : 0u;
}

SparkStatus SparkModelBatchEngineCancel(SparkModelBatchEngine *eng, SparkModelBatchRequestHandle request_handle)
{
	SparkModelBatchRequestState *req = SparkModelBatchFindRequest(eng, request_handle);
	if (req == 0)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if (mbe_req_state_inflight(req->state) != 0u) {
		req->cancel_pending = 1u;
		SPARK_FAIL(SPARK_STATUS_PENDING);
	}
	if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE) {
		req->terminal_event_kind = SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED;
		req->terminal_status = SPARK_STATUS_OK;
		return SPARK_STATUS_OK;
	}
	SparkModelBatchQueueTerminal(eng, req, SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED, SPARK_STATUS_OK);
	return SPARK_STATUS_OK;
}

static uint32_t mbe_state_for_wk(uint32_t work_kind) {
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL) return (SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL);
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE) return (SPARK_MODEL_BATCH_REQUEST_READY_DECODE);
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH) return (SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH);
	return (SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE);
}

static uint32_t mbe_fly_state_for_wk(uint32_t work_kind) {
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL) return (SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT);
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE) return (SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT);
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH) return (SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT);
	return (SPARK_MODEL_BATCH_REQUEST_RELEASE_INFLIGHT);
}

static void mbe_insert_kv_point(SparkModelBatchRequestState * request, uint32_t point) {
	uint32_t index, shift;
	if (point == 0u || request->cache_point_count >= SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS) return;
	for (index = 0u; index < request->cache_point_count; index++) {
		if (request->cache_points[index] == point) return;
		if (request->cache_points[index] > point) break;
	}
	for (shift = request->cache_point_count;
		 shift > index;
		 shift--) request->cache_points[shift] = request->cache_points[shift - 1u];
		
	request->cache_points[index] = point;
	request->cache_point_count++;
}

static void mbe_evict_stale_queued_pfx(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req, uint32_t slot)
{
	if (req->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT || req->first_dispatch_ns != 0u)
		return;
	if (req->computed_prompt_token_count != req->cache_prefix_token_count || req->cache_prefix_token_count == 0u)
		return;
	if (eng->adapter_descriptor->cache_checkpoint_token_count == 0u ||
		req->cache_lookup_epoch == eng->cache_publication_epoch)
		return;
	if (SparkPrefixCacheResumeTokenCount(&eng->prefix_cache, SparkModelBatchRequestTokens(eng, slot),
		req->cache_prefix_token_count) == req->cache_prefix_token_count)
		return;
	(void)SparkPrefixCacheReleaseSequence(&eng->prefix_cache, req->sequence_id);
	req->computed_prompt_token_count = 0u;
	req->cache_prefix_token_count = 0u;
	req->cache_published_token_count = 0u;
	memset(&req->cache_prefix_identity, 0, sizeof(req->cache_prefix_identity));
	memset(&req->cache_published_identity, 0, sizeof(req->cache_published_identity));
	SparkSha256Initialize(&req->cache_published_digest_context);
	req->restore_hint_sent = 0u;
}

static uint32_t mbe_maybe_add_branch_pt(const SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	uint32_t matched, uint32_t resume)
{
	const uint32_t ckpt = eng->adapter_descriptor->cache_checkpoint_token_count;
	const uint32_t branch = (matched / eng->cache_block_token_count) * eng->cache_block_token_count;
	if (req->stale_prefix_recompute_count != 0u || matched + 1u >= req->prompt_token_count)
		return 0u;
	if (branch <= resume || branch + 1u >= req->prompt_token_count || branch % ckpt == 0u)
		return 0u;
	mbe_insert_kv_point(req, branch);
	return 1u;
}

static SparkStatus mbe_resolve_ckpt_lkp(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	uint32_t slot, SparkPrefixCacheLookup *lkp, uint32_t *branch_inserted)
{
	SparkStatus st;
	uint32_t resume;
	if (eng->adapter_descriptor->cache_checkpoint_token_count == 0u || lkp->matched_token_count == 0u)
		return SPARK_STATUS_OK;
	resume = SparkPrefixCacheResumeTokenCount(&eng->prefix_cache,
		SparkModelBatchRequestTokens(eng, slot), lkp->matched_token_count);
	if (resume == lkp->matched_token_count)
		return SPARK_STATUS_OK;
	*branch_inserted = mbe_maybe_add_branch_pt(eng, req, lkp->matched_token_count, resume);
	st = SparkPrefixCacheReleaseSequence(&eng->prefix_cache, req->sequence_id);
	memset(lkp, 0, sizeof(*lkp));
	if (st == SPARK_STATUS_OK && resume != 0u)
		st = SparkPrefixCacheLookupPrompt(&eng->prefix_cache, req->sequence_id,
			SparkModelBatchRequestTokens(eng, slot), resume + 1u, lkp);
	if (st == SPARK_STATUS_OK && lkp->matched_token_count != resume) {
		st = SparkPrefixCacheReleaseSequence(&eng->prefix_cache, req->sequence_id);
		memset(lkp, 0, sizeof(*lkp));
	}
	return st;
}

static void mbe_finish_queued_lkp(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req, uint32_t slot,
	const SparkPrefixCacheLookup *lkp, uint32_t branch_inserted)
{
	mbe_apply_pfx_lkp(eng, req, SparkModelBatchRequestTokens(eng, slot), lkp);
	if (branch_inserted == 0u && req->cache_point_min_advance != 0u && req->cache_prefix_token_count != 0u) {
		uint32_t kept = 0u;
		uint32_t pt;
		for (pt = 0u; pt < req->cache_point_count; pt++) {
			if (req->cache_points[pt] > req->cache_prefix_token_count &&
				req->cache_points[pt] - req->cache_prefix_token_count >= req->cache_point_min_advance)
				req->cache_points[kept++] = req->cache_points[pt];
		}
		req->cache_point_count = kept;
		req->cache_point_min_advance = 0u;
	}
	if (req->cache_prefix_token_count != 0u && req->restore_hint_sent == 0u) {
		req->restore_hint_sent = 1u;
		eng->restore_hint_count++;
		if (SparkModelPipelineClientCacheHint(eng->pipeline, &req->cache_prefix_identity,
			req->cache_prefix_token_count) != SPARK_STATUS_OK)
			eng->restore_hint_dropped_count++;
	}
}

static void mbe_sync_queued_pfx(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req)
{
	const uint32_t slot = (uint32_t)(req - eng->requests);
	const uint32_t blk = eng->cache_block_token_count;
	SparkPrefixCacheLookup lkp = { 0 };
	uint32_t branch_inserted = 0u;
	SparkStatus st;
	mbe_evict_stale_queued_pfx(eng, req, slot);
	if (req->computed_prompt_token_count != 0u || req->cache_lookup_epoch == eng->cache_publication_epoch)
		return;
	st = SparkPrefixCacheLookupPrompt(&eng->prefix_cache, req->sequence_id,
		SparkModelBatchRequestTokens(eng, slot), req->prompt_token_count, &lkp);
	if (st == SPARK_STATUS_OK && lkp.matched_token_count > req->cache_matched_token_count)
		req->cache_matched_token_count = lkp.matched_token_count;
	while (st == SPARK_STATUS_OK && lkp.matched_token_count % blk != 0u &&
		lkp.matched_token_count / blk + 2u > eng->kv_physical_page_capacity) {
		const uint32_t aligned = lkp.matched_token_count - lkp.matched_token_count % blk;
		memset(&lkp, 0, sizeof(lkp));
		if (aligned != 0u)
			st = SparkPrefixCacheLookupPrompt(&eng->prefix_cache, req->sequence_id,
				SparkModelBatchRequestTokens(eng, slot), aligned, &lkp);
	}
	if (st == SPARK_STATUS_OK)
		st = mbe_resolve_ckpt_lkp(eng, req, slot, &lkp, &branch_inserted);
	if (st == SPARK_STATUS_OK)
		mbe_finish_queued_lkp(eng, req, slot, &lkp, branch_inserted);
	else
		SparkModelBatchFailRequest(eng, req, st);
}

static uint32_t SparkModelBatchPromptCheckpoint(const SparkModelBatchEngine * engine, const
	SparkModelBatchRequestState * request) {
	uint32_t checkpoint;
	if (engine->adapter_descriptor->cache_checkpoint_token_count == 0u || request->prompt_token_count < 2u ||
	request->prompt_token_count - 1u < engine->cache_block_token_count) return (0u);
	checkpoint = request->prompt_token_count - 1u;
	if (request->cache_prefix_token_count != 0u && checkpoint > request->cache_prefix_token_count &&
	checkpoint - request->cache_prefix_token_count < SPARK_MODEL_BATCH_WARM_PROMPT_CHECKPOINT_BLOCKS * engine->
		cache_block_token_count) return (0u);
	return (checkpoint);
}

static uint32_t mbe_next_kv_point(const SparkModelBatchRequestState * request, uint32_t after) {
	for (uint32_t point = 0u; point < request->cache_point_count; point++)
	if (request->cache_points[point] > after) return (request->cache_points[point]);
	return (0u);
}
