#pragma once


static float mbe_mean_ver_kept(const SparkModelBatchSubmissionState *sub, const SparkModelServingCompletion *comp)
{
	uint32_t sum = 0u;
	uint32_t lane;
	if (sub->verify == 0u || sub->lane_count <= 1u)
		return 0.0f;
	for (lane = 0u; lane < sub->lane_count; lane++)
		sum += SparkModelServingCompletionKeptRows(comp, lane);
	return (float)sum / (float)sub->lane_count;
}

static SparkStatus mbe_accept_chain_toks(SparkModelBatchEngine *engine, SparkModelBatchRequestState *req,
	const SparkModelServingCompletion *comp, uint32_t lane)
{
	uint32_t step;
	for (step = 0u; step < comp->tokens_per_sequence; step++) {
		const uint32_t tidx = lane * comp->tokens_per_sequence + step;
		const SparkStatus st = SparkModelBatchAcceptToken(engine, req, comp, tidx);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		if (req->state != SPARK_MODEL_BATCH_REQUEST_READY_DECODE)
			break;
	}
	return SPARK_STATUS_OK;
}

static void mbe_queue_dec_publish(const SparkModelBatchEngine *engine, SparkModelBatchRequestState *req,
	uint32_t verify, uint32_t gen_before, uint32_t tps)
{
	const uint32_t emitted = req->generated_token_count - gen_before;
	const uint32_t ok_ver = (verify != 0u && emitted != 0u) ? 1u : 0u;
	const uint32_t ok_chn = (verify == 0u && emitted == tps) ? 1u : 0u;
	const uint32_t complete = ok_ver | ok_chn;
	const uint32_t ckpt = verify != 0u ? 0u : SparkModelBatchChainCheckpoint(engine, req, gen_before, tps);
	const uint32_t cap_pub =
		(engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) != 0u;
	const uint32_t end_pos = req->prompt_token_count + req->generated_token_count - 1u;
	const uint32_t has_unpub = end_pos > req->cache_published_token_count;
	if (!complete || !has_unpub)
		return;
	if ((ckpt != 0u || req->cache_deferred_publication != 0u) && cap_pub)
		req->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH;
	if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE &&
		req->terminal_event_kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED)
		req->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH;
}

static SparkStatus mbe_dec_done_lane(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *sub,
	const SparkModelServingCompletion *comp, uint32_t lane, float mean_kept)
{
	const uint32_t *req_slots = mbe_sub_req_slots(engine, sub);
	const uint32_t *draft_counts = mbe_sub_pre_cnts(engine, sub);
	SparkModelBatchRequestState *req = &engine->requests[req_slots[lane]];
	SparkStatus st;
	uint32_t gen_before;
	req->resident_bound = 1u;
	if (sub->verify == 0u && comp->tokens_per_sequence != 1u && req->cache_pending_token_count != 0u) {
		req->cache_pending_token_count = 0u;
		req->cache_decode_publication_closed = 1u;
	}
	st = mbe_pub_completed_pfx(engine, req, req_slots[lane], req->cache_pending_token_count);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	gen_before = req->generated_token_count;
	if (sub->verify != 0u) {
		st = mbe_accept_ver_lane(engine, req, comp, lane, draft_counts[lane], sub->lane_count, mean_kept);
		if (st == SPARK_STATUS_OK) {
			const uint32_t blk = engine->cache_block_token_count;
			const uint32_t pub_toks = ((req->prompt_token_count + req->generated_token_count - 1u) / blk) * blk;
			st = mbe_pub_completed_pfx(engine, req, req_slots[lane], pub_toks);
		}
	} else {
		st = mbe_accept_chain_toks(engine, req, comp, lane);
	}
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	mbe_queue_dec_publish(engine, req, sub->verify, gen_before, comp->tokens_per_sequence);
	return SPARK_STATUS_OK;
}

static SparkStatus mbe_handle_dec_done(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *submission,
	const SparkModelServingCompletion *completion)
{
	const float mean_kept = mbe_mean_ver_kept(submission, completion);
	uint32_t lane;
	for (lane = 0u; lane < submission->lane_count; lane++) {
		const SparkStatus st = mbe_dec_done_lane(engine, submission, completion, lane, mean_kept);
		if (st != SPARK_STATUS_OK)
			return st;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mbe_handle_pub_done(SparkModelBatchEngine * engine, SparkModelBatchSubmissionState * submission)
	{
	uint32_t lane, *request_slots = mbe_sub_req_slots(engine, submission);
	for (lane = 0u; lane < submission->lane_count; lane++) {
		SparkModelBatchRequestState * request = &engine->requests[request_slots[lane]];
		SparkStatus status = mbe_pub_completed_pfx(engine, request, request_slots[lane], request->
			cache_pending_token_count);
		if (status != SPARK_STATUS_OK) return (status);
		if (request->cancel_pending != 0u) SparkModelBatchQueueTerminal(engine, request,
			SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED, SPARK_STATUS_OK);
		else
		request->state = request->terminal_event_kind != 0u ? SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE :
			SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
	}
	return SPARK_STATUS_OK;
}

static void mbe_handle_rel_done(SparkModelBatchEngine * engine, SparkModelBatchSubmissionState * submission) {
	uint32_t * request_slots, lane;
	request_slots = mbe_sub_req_slots(engine, submission);
	for (lane = 0u; lane < submission->lane_count; lane++) {
		SparkModelBatchRequestState * request;
		request = &engine->requests[request_slots[lane]];
		request->resident_bound = 0u;
		if (request->cache_staged_token_count != 0u && request->cache_staged_token_count == request->
			cache_published_token_count) {
			if (SparkModelBatchMarkResume(engine, request, SparkModelBatchRequestTokens(engine, request_slots[lane]),
				request->cache_staged_token_count) == SPARK_STATUS_OK)
			engine->prefix_index_dirty = 1u;
			else {
				engine->cache_resume_unmarked_count++;
				fprintf(stderr, "batch_resume_unmarked request=%" PRIu64 " tokens=%u unmarked=%" PRIu64
					": a block of the reply chain is stale, so its last block is not a resume point\n",
				(uint64_t) request->request_id, request->cache_staged_token_count, (uint64_t) engine->
					cache_resume_unmarked_count);
			}
		}
		request->cache_staged_token_count = 0u;
		SparkModelBatchEmitTerminal(engine, request);
	}
}

static void SparkModelBatchSubmitResult(void * result_context, uint64_t submission_id, SparkStatus status) {
	SparkModelBatchEngine * engine;
	SparkModelBatchSubmissionState * submission;
	engine = (SparkModelBatchEngine *) result_context;
	submission = engine != 0 ? SparkModelBatchFindSubmission(engine, submission_id) : 0;
	if (submission == 0 || submission->result_received != 0u) {
		if (engine != 0 && submission == 0) fprintf(stderr, "batch result for unknown submission %" PRIu64
			" (session reset?) — ignoring\n", (uint64_t) submission_id);
		else if (engine != 0) {
			fprintf(stderr, "batch result received twice for submission %" PRIu64 " (first status %" PRId32 ", second %"
				PRId32 "): the pipeline client reports each result once, so the engine fails\n",
			(uint64_t) submission_id, (int32_t) submission->result_status, (int32_t) status);
			SparkModelBatchSetFailed(engine, SPARK_STATUS_SCHEMA_ERROR);
		}
		return;
	}
	submission->result_received = 1u;
	submission->result_status = status;
	submission->admitted = status == SPARK_STATUS_OK ? 1u : 0u;
}

static SparkStatus SparkModelBatchApplyCompletion(SparkModelBatchEngine * engine,
SparkModelBatchSubmissionState * submission, const SparkModelServingCompletion * completion) {
	if (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL) return (mbe_handle_pre_done(engine,
		submission, completion));
	if (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE) return (mbe_handle_dec_done(engine, submission,
		completion));
	if (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH) return (mbe_handle_pub_done(engine,
		submission));
	mbe_handle_rel_done(engine, submission);
	return SPARK_STATUS_OK;
}

static void SparkModelBatchRecordAdmission(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request,
	uint32_t work_kind);
static void SparkModelBatchObserveCost(SparkModelBatchEngine * engine, const SparkModelBatchSubmissionState *
	submission, const SparkModelServingCompletion * completion);
static void SparkModelBatchTraceStep(SparkModelBatchEngine * engine, const SparkModelBatchSubmissionState *
	submission, const SparkModelServingCompletion * completion);
static void mbe_rec_adm_lanes(SparkModelBatchEngine * engine, const SparkModelBatchSubmissionState * submission) {
	uint32_t * request_slots = mbe_sub_req_slots(engine, submission), lane;
	for (lane = 0u; lane < submission->lane_count; lane++) {
		SparkModelBatchRequestState * request = &engine->requests[request_slots[lane]];
		request->busy_since_ns = 0u;
		if (request->restore_since_ns != 0u && submission->dispatched_ns > request->restore_since_ns)
		request->restore_wait_ns += submission->dispatched_ns - request->restore_since_ns;
		request->restore_since_ns = 0u;
		SparkModelBatchRecordAdmission(engine, request, submission->work_kind);
	}
}

static uint32_t SparkModelBatchWaveKind(const SparkModelBatchSubmissionState * submission) {
	return (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL || submission->work_kind ==
		SPARK_MODEL_SERVING_WORK_KIND_DECODE ? 1u : 0u);
}

static uint32_t SparkModelBatchWaveInteractive(SparkModelBatchEngine * engine, const
	SparkModelBatchSubmissionState * submission) {
	const uint32_t * request_slots = mbe_sub_req_slots(engine, submission);
	uint32_t lane;
	for (lane = 0u; lane < submission->lane_count; lane++)
	if (SparkModelBatchInteractive(&engine->requests[request_slots[lane]]) != 0u) return (1u);
	return (0u);
}

static void SparkModelBatchBehindUntil(SparkModelBatchSubmissionState * submission, uint64_t now) {
	uint64_t from = submission->behind_until_ns > submission->dispatched_ns ? submission->behind_until_ns :
		submission->dispatched_ns;
	if (now > from) submission->behind_ns += now - from;
	submission->behind_until_ns = now;
}

static uint32_t mbe_is_older_bg_wave(SparkModelBatchEngine *engine,
	const SparkModelBatchSubmissionState *sub, const SparkModelBatchSubmissionState *wave)
{
	if (wave->active == 0u || wave == sub || wave->dispatched_ns > sub->dispatched_ns)
		return 0u;
	return (SparkModelBatchWaveKind(wave) != 0u && SparkModelBatchWaveInteractive(engine, wave) == 0u) ? 1u : 0u;
}

static void SparkModelBatchCreditBehind(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *submission,
	const SparkModelServingCompletion *completion)
{
	const uint32_t *req_slots = mbe_sub_req_slots(engine, submission);
	const uint64_t now = SparkMonotonicNs();
	uint64_t wall;
	uint64_t idle;
	uint32_t idx;
	if (SparkModelBatchWaveKind(submission) == 0u || SparkModelBatchWaveInteractive(engine, submission) == 0u)
		return;
	for (idx = 0u; idx < engine->submission_capacity; idx++) {
		if (mbe_is_older_bg_wave(engine, submission, &engine->submissions[idx]) != 0u) {
			SparkModelBatchBehindUntil(submission, now);
			break;
		}
	}
	wall = now > submission->dispatched_ns ? now - submission->dispatched_ns : 0u;
	idle = wall > completion->service_time_ns ? wall - completion->service_time_ns : 0u;
	if (submission->behind_ns < idle)
		idle = submission->behind_ns;
	for (idx = 0u; idle != 0u && idx < submission->lane_count; idx++) {
		SparkModelBatchRequestState *req = &engine->requests[req_slots[idx]];
		if (SparkModelBatchInteractive(req) != 0u && req->generated_token_count == 0u)
			req->background_wait_ns += idle;
	}
}

static void mbe_credit_fg_req(SparkModelBatchRequestState *waiting, uint64_t disp_ns, uint64_t now)
{
	uint64_t from;
	if (SparkModelBatchInteractive(waiting) == 0u || waiting->first_dispatch_ns != 0u)
		return;
	if (waiting->state != SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL)
		return;
	from = waiting->accepted_ns > disp_ns ? waiting->accepted_ns : disp_ns;
	if (waiting->background_wait_until_ns > from)
		from = waiting->background_wait_until_ns;
	if (now > from)
		waiting->background_wait_ns += now - from;
	waiting->background_wait_until_ns = now;
}

static void mbe_rec_bg_wait(SparkModelBatchEngine *engine, const SparkModelBatchSubmissionState *submission)
{
	const uint64_t now = SparkMonotonicNs();
	uint32_t idx;
	if (SparkModelBatchWaveKind(submission) == 0u || SparkModelBatchWaveInteractive(engine, submission) != 0u)
		return;
	for (idx = SparkModelBatchNextLive(engine, 0u); idx < engine->request_capacity;
		idx = SparkModelBatchNextLive(engine, idx + 1u))
		mbe_credit_fg_req(&engine->requests[idx], submission->dispatched_ns, now);
	for (idx = 0u; idx < engine->submission_capacity; idx++) {
		SparkModelBatchSubmissionState *behind = &engine->submissions[idx];
		if (behind->active != 0u && behind != submission &&
			behind->dispatched_ns >= submission->dispatched_ns && SparkModelBatchWaveKind(behind) != 0u)
			SparkModelBatchBehindUntil(behind, now);
	}
}

static void SparkModelBatchCompletion(void * completion_context, const SparkModelServingCompletion * completion) {
	SparkModelBatchEngine * engine;
	SparkModelBatchSubmissionState * submission;
	SparkStatus status;
	engine = (SparkModelBatchEngine *) completion_context;
	submission = engine != 0 && completion != 0 ? SparkModelBatchFindSubmission(engine, completion->submission_id) :
		0;
	if (submission == 0) {
		if (engine != 0)
		fprintf(stderr, "batch completion for unknown submission %" PRIu64 " (session reset?) — ignoring\n",
		completion != 0 ? (uint64_t) completion->submission_id : UINT64_C(0));
		return;
	}
	if (submission->result_received == 0u) {
		if (engine != 0) SparkModelBatchSetFailed(engine, SPARK_STATUS_SCHEMA_ERROR);
		return;
	}
	status = (SparkStatus) completion->status;
	mbe_rec_bg_wait(engine, submission);
	SparkModelBatchCreditBehind(engine, submission, completion);
	if (submission->admitted == 0u || status != SPARK_STATUS_OK) {
		status = submission->admitted == 0u ? (SparkStatus) submission->result_status : status;
		SparkModelBatchHandleRejected(engine, submission, status);
	} else {
		mbe_rec_adm_lanes(engine, submission);
		SparkModelBatchObserveCost(engine, submission, completion);
		SparkModelBatchTraceStep(engine, submission, completion);
		status = SparkModelBatchApplyCompletion(engine, submission, completion);
		if (status != SPARK_STATUS_OK) {
			SparkModelBatchSetFailed(engine, status);
			mbe_fail_sub_reqs(engine, submission, status);
		}
	}
	SparkModelBatchReleaseSubmission(engine, submission);
}

static SparkStatus mbe_check_idx_path(const char * path) {
	char parent[SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	struct stat info;
	if (path == 0 || path[0] != '/' || strlen(path) >= sizeof (parent)) {
		fprintf(stderr,
			"batch engine refused: prefix_index_path %s is missing, relative, or has no parent directory\n", path != 0 ?
			path : "(null)");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	strcpy(parent, path);
	if (stat(dirname(parent), &info) != 0 || S_ISDIR(info.st_mode) == 0) {
		fprintf(stderr,
			"batch engine refused: prefix_index_path %s is missing, relative, or has no parent directory\n", path);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mbe_check_u32_unique(const uint32_t *vals, uint32_t count)
{
	uint32_t l;
	uint32_t r;
	for (l = 0u; l < count; l++) {
		for (r = l + 1u; r < count; r++) {
			if (vals[l] == vals[r])
				SPARK_FAIL(SPARK_STATUS_DUPLICATE);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mbe_check_cfg_scalars(const SparkModelBatchEngineConfiguration *cfg)
{
	if ((cfg->flags & ~SPARK_MODEL_BATCH_ENGINE_KNOWN_FLAGS) != 0u || cfg->connect_timeout_ms == 0u ||
		cfg->request_capacity == 0u || cfg->max_context_tokens < 2u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cfg->max_prefill_rows_per_submission == 0u || cfg->maximum_messages_per_rank_per_progress == 0u ||
		cfg->inflight_budget_ns < SPARK_MODEL_BATCH_ENGINE_MIN_INFLIGHT_BUDGET_NS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cfg->stop_token_count > SPARK_MODEL_BATCH_ENGINE_MAX_STOP_TOKEN_COUNT || !cfg->deployment ||
		!cfg->runtime_root || !cfg->event_function)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cfg->peer_prefix_index_count > SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX ||
		(cfg->peer_prefix_index_count != 0u && cfg->peer_prefix_index_paths == 0) ||
		cfg->max_concurrent_prefill_rows > cfg->max_prefill_rows_per_submission)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return mbe_check_u32_unique(cfg->stop_token_ids, cfg->stop_token_count);
}

static SparkStatus mbe_check_cfg_deploy(const SparkModelResidentDeployment *dep)
{
	uint32_t i;
	if (dep->abi_version != SPARK_MODEL_RESIDENT_DEPLOYMENT_ABI_VERSION ||
		dep->descriptor_bytes != SPARK_MODEL_RESIDENT_DEPLOYMENT_BYTES)
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if (dep->eos_token_count == 0u || dep->eos_token_count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_EOS_TOKEN_COUNT)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for (i = 0u; i < dep->eos_token_count; i++) {
		const uint32_t tok = dep->eos_token_ids[i];
		if ((dep->tokenizer_vocabulary_size != 0u && tok >= dep->tokenizer_vocabulary_size) ||
			tok >= dep->runtime_limits.output_vocabulary)
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return mbe_check_u32_unique(dep->eos_token_ids, dep->eos_token_count);
}

static SparkStatus SparkModelBatchValidateConfiguration(const SparkModelBatchEngineConfiguration *cfg)
{
	SparkStatus st;
	uint32_t i;
	if (cfg == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cfg->abi_version != SPARK_MODEL_BATCH_ENGINE_ABI_VERSION ||
		cfg->descriptor_bytes != SPARK_MODEL_BATCH_ENGINE_CONFIGURATION_BYTES)
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	st = mbe_check_cfg_scalars(cfg);
	if (st != SPARK_STATUS_OK)
		return st;
	st = mbe_check_cfg_deploy(cfg->deployment);
	if (st != SPARK_STATUS_OK)
		return st;
	for (i = 0u; i < cfg->peer_prefix_index_count; i++) {
		if (mbe_check_idx_path(cfg->peer_prefix_index_paths[i]) != SPARK_STATUS_OK)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (cfg->prefix_index_path != 0 && strcmp(cfg->peer_prefix_index_paths[i], cfg->prefix_index_path) == 0) {
			fprintf(stderr, "batch engine refused: peer prefix index %s is this engine's own index\n",
				cfg->peer_prefix_index_paths[i]);
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	}
	return mbe_check_idx_path(cfg->prefix_index_path);
}

static void * mbe_alloc_buf(size_t count, size_t elem) {
	return calloc(count, elem);
}

static void mbe_free_buf(void * ptr) {
	free(ptr);
}

static void SparkModelBatchFreeBuffers(SparkModelBatchEngine * engine) {
	void * const ptrs[] = {
		engine->prefix_index_scratch, engine->scratch_prefill_counts, engine->scratch_request_slots,
		engine->scratch_request_order, engine->scratch_row_sequence_ids, engine->scratch_block_identities,
		engine->scratch_row_positions, engine->scratch_row_lane_indices, engine->scratch_token_ids,
		engine->scratch_row_slots, engine->scratch_row_parent_rows, engine->draft_node_storage, engine->draft_plan_scratch,
		engine->scratch_lanes, engine->reserved_blocks, engine->scratch_shared_blocks,
		engine->shared_block_users, engine->demand_block_marks, engine->prefix_cache_bindings, engine->
			prefix_cache_entries, engine->prefix_binding_sequence_hash_heads,
		engine->prefix_binding_lookup_hash_heads, engine->prefix_entry_hash_heads,
		engine->submission_prefill_counts, engine->submission_request_slots, engine->resident_slot_next,
		engine->request_token_storage, engine->lookup_heads, engine->lookup_chain, engine->submissions, engine->
			live_slots, engine->requests
	};
	for (size_t i = 0u; i < sizeof (ptrs) / sizeof (ptrs[0]);++ i) mbe_free_buf(ptrs[i]);
}

typedef struct MbeBufSpec {
	void **dst;
	size_t count;
	uint32_t elem;
} MbeBufSpec;

static SparkStatus mbe_run_buf_specs(const MbeBufSpec *specs, size_t n)
{
	for (size_t i = 0u; i < n; ++i) {
		*specs[i].dst = mbe_alloc_buf(specs[i].count, specs[i].elem);
		if (*specs[i].dst == 0)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static uint32_t mbe_calc_id_cap(const SparkModelBatchEngine *eng)
{
	const uint32_t tree_ids = SPARK_MODEL_BATCH_TREE_MAX_EXTENT / eng->cache_block_token_count + 2u;
	uint32_t cap = eng->scratch_row_capacity > tree_ids ? eng->scratch_row_capacity : tree_ids;
	if (SparkModelBatchMultiplyFits(eng->max_active_sequence_count, tree_ids) != 0u &&
		eng->max_active_sequence_count * tree_ids > cap)
		cap = eng->max_active_sequence_count * tree_ids;
	if (cap > SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT)
		cap = SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT;
	return eng->scratch_row_capacity > cap ? eng->scratch_row_capacity : cap;
}

static SparkStatus mbe_alloc_req_bufs(SparkModelBatchEngine *eng, uint32_t req_toks, uint32_t sub_lanes)
{
	const size_t dft_rows = (size_t)(SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE + 1u) * SPARK_SPECULATION_TREE_FRAME_MAX_ROWS;
	const MbeBufSpec specs[] = {
		{ (void **)&eng->requests, eng->request_capacity, sizeof(eng->requests[0]) },
		{ (void **)&eng->live_slots, (eng->request_capacity + 63u) / 64u, sizeof(eng->live_slots[0]) },
		{ (void **)&eng->submissions, eng->submission_capacity, sizeof(eng->submissions[0]) },
		{ (void **)&eng->request_token_storage, req_toks, sizeof(eng->request_token_storage[0]) },
		{ (void **)&eng->resident_slot_next, eng->resident_sequence_capacity, sizeof(eng->resident_slot_next[0]) },
		{ (void **)&eng->submission_request_slots, sub_lanes, sizeof(eng->submission_request_slots[0]) },
		{ (void **)&eng->submission_prefill_counts, sub_lanes, sizeof(eng->submission_prefill_counts[0]) },
		{ (void **)&eng->scratch_lanes, eng->max_active_sequence_count, sizeof(eng->scratch_lanes[0]) },
		{ (void **)&eng->scratch_token_ids, eng->scratch_row_capacity, sizeof(eng->scratch_token_ids[0]) },
		{ (void **)&eng->scratch_row_lane_indices, eng->scratch_row_capacity, sizeof(uint32_t) },
		{ (void **)&eng->scratch_row_positions, eng->scratch_row_capacity, sizeof(uint64_t) },
		{ (void **)&eng->scratch_row_sequence_ids, eng->scratch_row_capacity, sizeof(uint64_t) },
		{ (void **)&eng->scratch_row_slots, eng->scratch_row_capacity, sizeof(uint32_t) },
		{ (void **)&eng->scratch_row_parent_rows, eng->scratch_row_capacity, sizeof(uint32_t) },
		{ (void **)&eng->draft_node_storage, dft_rows, sizeof(eng->draft_node_storage[0]) },
		{ (void **)&eng->draft_plan_scratch, 1u, sizeof(*eng->draft_plan_scratch) }
	};
	return mbe_run_buf_specs(specs, sizeof(specs) / sizeof(specs[0]));
}

static SparkStatus mbe_alloc_kv_bufs(SparkModelBatchEngine *eng)
{
	const size_t res_blks = (size_t)eng->resident_sequence_capacity * eng->reserved_block_stride + 1u;
	const size_t ent_plus = (size_t)eng->prefix_cache_entry_capacity + 1u;
	const MbeBufSpec specs[] = {
		{ (void **)&eng->scratch_block_identities, eng->scratch_block_identity_capacity,
			sizeof(eng->scratch_block_identities[0]) },
		{ (void **)&eng->scratch_request_slots, eng->max_active_sequence_count, sizeof(uint32_t) },
		{ (void **)&eng->scratch_prefill_counts, eng->max_active_sequence_count, sizeof(uint32_t) },
		{ (void **)&eng->scratch_request_order, eng->request_capacity, sizeof(uint32_t) },
		{ (void **)&eng->reserved_blocks, res_blks, sizeof(uint32_t) },
		{ (void **)&eng->scratch_shared_blocks, eng->reserved_block_stride, sizeof(uint32_t) },
		{ (void **)&eng->shared_block_users, ent_plus, sizeof(uint32_t) },
		{ (void **)&eng->demand_block_marks, ent_plus, sizeof(uint32_t) },
		{ (void **)&eng->prefix_cache_entries, eng->prefix_cache_entry_capacity, sizeof(eng->prefix_cache_entries[0]) },
		{ (void **)&eng->prefix_cache_bindings, eng->prefix_cache_binding_capacity, sizeof(eng->prefix_cache_bindings[0]) },
		{ (void **)&eng->prefix_entry_hash_heads, eng->prefix_cache_entry_capacity, sizeof(uint32_t) },
		{ (void **)&eng->prefix_binding_lookup_hash_heads, eng->prefix_cache_binding_capacity, sizeof(uint32_t) },
		{ (void **)&eng->prefix_binding_sequence_hash_heads, eng->prefix_cache_binding_capacity, sizeof(uint32_t) }
	};
	return mbe_run_buf_specs(specs, sizeof(specs) / sizeof(specs[0]));
}

static SparkStatus SparkModelBatchAllocate(SparkModelBatchEngine *eng)
{
	SparkPrefixCacheConfiguration pc = { 0 };
	uint32_t req_toks;
	uint32_t sub_lanes;
	uint32_t ans;
	if (!SparkModelBatchMultiplyFits(eng->request_capacity, eng->max_context_tokens) ||
		!SparkModelBatchMultiplyFits(eng->submission_capacity, eng->max_active_sequence_count))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	req_toks = eng->request_capacity * eng->max_context_tokens;
	sub_lanes = eng->submission_capacity * eng->max_active_sequence_count;
	eng->scratch_block_identity_capacity = mbe_calc_id_cap(eng);
	eng->reserved_block_stride = eng->max_context_tokens / eng->cache_block_token_count + 1u;
	if (!SparkModelBatchMultiplyFits(eng->resident_sequence_capacity, eng->reserved_block_stride))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (mbe_alloc_req_bufs(eng, req_toks, sub_lanes) != SPARK_STATUS_OK || mbe_alloc_kv_bufs(eng) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (ans = 0u; ans < SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; ans++)
		eng->draft_answers[ans].nodes = eng->draft_node_storage + (size_t)ans * SPARK_SPECULATION_TREE_FRAME_MAX_ROWS;
	eng->draft_discard_nodes =
		eng->draft_node_storage + (size_t)SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE * SPARK_SPECULATION_TREE_FRAME_MAX_ROWS;
	eng->draft_nodes = eng->draft_node_storage;
	if (eng->verify_capable != 0u) {
		if (!SparkModelBatchMultiplyFits(eng->request_capacity, SPARK_MODEL_BATCH_LOOKUP_BUCKETS) ||
			eng->max_context_tokens <= SPARK_MODEL_BATCH_LOOKUP_GRAM)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		eng->lookup_heads = (uint32_t *)mbe_alloc_buf(
			(size_t)eng->request_capacity * SPARK_MODEL_BATCH_LOOKUP_BUCKETS, sizeof(uint32_t));
		eng->lookup_chain = (uint32_t *)mbe_alloc_buf(req_toks, sizeof(uint32_t));
		if (!eng->lookup_heads || !eng->lookup_chain)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	pc.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	pc.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	pc.block_token_count = eng->cache_block_token_count;
	pc.entry_count = eng->prefix_cache_entry_capacity;
	pc.logical_block_count = eng->prefix_cache_entry_capacity;
	pc.sequence_binding_count = eng->prefix_cache_binding_capacity;
	pc.entries = eng->prefix_cache_entries;
	pc.sequence_bindings = eng->prefix_cache_bindings;
	pc.entry_hash_bucket_count = eng->prefix_cache_entry_capacity;
	pc.binding_hash_bucket_count = eng->prefix_cache_binding_capacity;
	pc.entry_hash_bucket_heads = eng->prefix_entry_hash_heads;
	pc.binding_lookup_hash_bucket_heads = eng->prefix_binding_lookup_hash_heads;
	pc.binding_sequence_hash_bucket_heads = eng->prefix_binding_sequence_hash_heads;
	SPARK_RETURN(SparkPrefixCacheInitialize(&eng->prefix_cache, &pc));
}

static void mbe_init_free_list(SparkModelBatchEngine * engine) {
	uint32_t index;
	engine->free_request_head = 0u;
	for (index = 0u; index < engine->request_capacity; index++) {
		engine->requests[index].next_free_slot = index + 1u < engine->request_capacity ? index + 1u :
			SPARK_MODEL_BATCH_NO_SLOT;
		engine->requests[index].resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
	}
	engine->free_resident_slot_head = 0u;
	engine->free_resident_slot_count = engine->resident_sequence_capacity;
	engine->reserved_kv_page_count = 0u;
	engine->shared_block_count = 0u;
	for (index = 0u; index < engine->resident_sequence_capacity; index++)
	engine->resident_slot_next[index] = index + 1u < engine->resident_sequence_capacity ? index + 1u :
		SPARK_MODEL_BATCH_NO_SLOT;
}

static SparkStatus SparkModelBatchConnectPipeline(const SparkModelBatchEngineConfiguration * configuration,
	SparkModelBatchEngine * engine) {
	SparkModelPipelineClientConfiguration pipeline_configuration;
	memset(&pipeline_configuration, 0, sizeof (pipeline_configuration));
	pipeline_configuration.abi_version = SPARK_MODEL_PIPELINE_CLIENT_ABI_VERSION;
	pipeline_configuration.descriptor_bytes = SPARK_MODEL_PIPELINE_CLIENT_CONFIGURATION_BYTES;
	pipeline_configuration.connect_timeout_ms = configuration->connect_timeout_ms;
	pipeline_configuration.deployment = configuration->deployment;
	pipeline_configuration.runtime_root = configuration->runtime_root;
	pipeline_configuration.submit_result_function = SparkModelBatchSubmitResult;
	pipeline_configuration.submit_result_context = engine;
	pipeline_configuration.completion_function = SparkModelBatchCompletion;
	pipeline_configuration.completion_context = engine;
	pipeline_configuration.stage_completion_function = configuration->stage_completion_function;
	pipeline_configuration.stage_completion_context = configuration->stage_completion_context;
	return (SparkModelPipelineClientConnect(&pipeline_configuration, &engine->pipeline));
}

static uint32_t SparkModelBatchContextLimit(const SparkModelBatchEngineConfiguration * configuration) {
	uint32_t positions;
	positions = configuration->deployment->max_sequence_positions;
	return (positions != 0u && positions < configuration->max_context_tokens ? positions : configuration->
		max_context_tokens);
}

static uint32_t mbe_defers_dec_publication(const SparkModelBatchEngine * engine) {
	return ((engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) !=
		0u && engine->adapter_descriptor->max_speculative_token_count != 0u &&
	engine->verify_capable == 0u ? 1u : 0u);
}

static void mbe_log_kv_mode(const SparkModelBatchEngine * engine) {
	const char * decode_mode;
	decode_mode = "inline";
	if (mbe_defers_dec_publication(engine) != 0u) decode_mode = "deferred";
	fprintf(stderr, "batch engine adapter=%s decode_checkpoints=%s\n",
	engine->adapter_descriptor->adapter_id != 0 ? engine->adapter_descriptor->adapter_id : "unnamed", decode_mode);
}

static uint64_t mbe_slot_free_words(const SparkModelBatchEngine *eng, uint32_t slot)
{
	const uint32_t *tokens = &eng->request_token_storage[(uint64_t)slot * eng->max_context_tokens];
	uint64_t held = 0u;
	uint64_t idx;
	for (idx = 0u; idx < eng->max_context_tokens; idx++)
		held += tokens[idx] != 0u ? 1u : 0u;
	if (eng->lookup_chain != 0) {
		for (idx = 0u; idx < eng->max_context_tokens; idx++)
			held += eng->lookup_chain[(uint64_t)slot * eng->max_context_tokens + idx] != 0u ? 1u : 0u;
	}
	if (eng->lookup_heads != 0) {
		for (idx = 0u; idx < SPARK_MODEL_BATCH_LOOKUP_BUCKETS; idx++)
			held += eng->lookup_heads[(uint64_t)slot * SPARK_MODEL_BATCH_LOOKUP_BUCKETS + idx] != 0u ? 1u : 0u;
	}
	return held;
}

uint64_t SparkBatchFreeWords(const SparkModelBatchEngine *engine)
{
	uint64_t held = 0u;
	uint32_t slot;
	if (engine == 0)
		return 0u;
	for (slot = engine->free_request_head;
		slot != SPARK_MODEL_BATCH_NO_SLOT && slot < engine->request_capacity;
		slot = engine->requests[slot].next_free_slot)
		held += mbe_slot_free_words(engine, slot);
	return held;
}

static SparkStatus mbe_cache_probe_ident(SparkModelBatchEngine *eng, const uint32_t *prompt_ids,
	uint32_t tok_cnt, const SparkModelServingCacheIdentity *ident, SparkModelBatchCacheState *st)
{
	SparkPrefixCacheLookup lkp = { 0 };
	SparkSha256Context sha;
	SparkStatus rc;
	if (prompt_ids == 0) {
		st->identity = *ident;
		st->probed_token_count = tok_cnt;
		return SPARK_STATUS_PENDING;
	}
	st->prompt_token_count = tok_cnt;
	rc = SparkPrefixCacheProbePrompt(&eng->prefix_cache, UINT64_MAX, prompt_ids, tok_cnt, &lkp);
	if (rc != SPARK_STATUS_OK)
		SPARK_RETURN(rc);
	st->matched_token_count = lkp.matched_token_count;
	st->resume_token_count = (st->cache_checkpoint_token_count != 0u && lkp.matched_token_count != 0u)
		? SparkPrefixCacheResumeTokenCount(&eng->prefix_cache, prompt_ids, lkp.matched_token_count)
		: lkp.matched_token_count;
	if (lkp.matched_token_count == 0u)
		return SPARK_STATUS_OK;
	SparkSha256Initialize(&sha);
	SparkModelBatchDigestTokens(&sha, prompt_ids, lkp.matched_token_count);
	SparkModelBatchFinalizeIdentity(&sha, &st->identity);
	st->probed_token_count = lkp.matched_token_count;
	return SPARK_STATUS_PENDING;
}

SparkStatus SparkBatchCacheBegin(SparkModelBatchEngine *engine, const uint32_t *prompt_token_ids,
	uint32_t token_count, const SparkModelServingCacheIdentity *identity, SparkModelBatchCacheState *state)
{
	SparkModelResidentCacheProbeReport report;
	SparkModelPipelineClientView view;
	SparkStatus status;
	uint32_t rank;
	if (engine == 0 || state == 0 || token_count == 0u || (prompt_token_ids == 0) == (identity == 0))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (engine->probe_active != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	memset(state, 0, sizeof(*state));
	state->abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	state->descriptor_bytes = (uint32_t)sizeof(*state);
	state->cache_block_token_count = engine->cache_block_token_count;
	state->cache_checkpoint_token_count = engine->adapter_descriptor->cache_checkpoint_token_count;
	status = mbe_cache_probe_ident(engine, prompt_token_ids, token_count, identity, state);
	if (status != SPARK_STATUS_PENDING)
		return status;
	status = SparkModelPipelineClientGetView(engine->pipeline, &view);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	state->rank_count = view.rank_count;
	for (rank = 0u; rank < view.rank_count && rank < SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT; rank++) {
		engine->probe_generations[rank] =
			SparkModelPipelineClientGetRankCacheProbe(engine->pipeline, rank, &report) == SPARK_STATUS_OK
			? report.generation : 0u;
	}
	if (SparkModelPipelineClientCacheProbe(engine->pipeline, &state->identity, state->probed_token_count) !=
		SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	engine->probe_state = *state;
	engine->probe_active = 1u;
	return SPARK_STATUS_PENDING;
}

static uint32_t mbe_min_u32(uint32_t a, uint32_t b)
{
	return a < b ? a : b;
}

static uint32_t mbe_fold_rank_probe(const SparkModelBatchEngine *eng, const SparkModelBatchCacheState *probe,
	uint32_t rank, uint32_t mins[6])
{
	SparkModelResidentCacheProbeReport rep;
	if (SparkModelPipelineClientGetRankCacheProbe(eng->pipeline, rank, &rep) != SPARK_STATUS_OK)
		return 0u;
	if (rep.generation == eng->probe_generations[rank] || rep.token_count != probe->probed_token_count ||
		memcmp(&rep.identity, &probe->identity, sizeof(rep.identity)) != 0)
		return 0u;
	mins[0] += rep.status != (uint32_t)SPARK_STATUS_OK ? 1u : 0u;
	mins[1] = mbe_min_u32(rep.probe.held_token_count, mins[1]);
	mins[2] = mbe_min_u32(rep.probe.resident_token_count, mins[2]);
	mins[3] = mbe_min_u32(rep.probe.saved_token_count, mins[3]);
	mins[4] = mbe_min_u32(rep.probe.state_token_count, mins[4]);
	mins[5] = mbe_min_u32(rep.probe.read_token_count, mins[5]);
	return 1u;
}

SparkStatus SparkBatchCachePoll(SparkModelBatchEngine *engine, SparkModelBatchCacheState *state)
{
	SparkModelBatchCacheState *probe;
	uint32_t mins[6] = { 0u, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
	uint32_t reported = 0u;
	uint32_t rank;
	if (engine == 0 || state == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (engine->probe_active == 0u)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	probe = &engine->probe_state;
	for (rank = 0u; rank < probe->rank_count && rank < SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT; rank++)
		reported += mbe_fold_rank_probe(engine, probe, rank, mins);
	probe->reported_rank_count = reported;
	probe->failed_rank_count = mins[0];
	probe->held_token_count = reported != 0u ? mins[1] : 0u;
	probe->resident_token_count = reported != 0u ? mins[2] : 0u;
	probe->saved_token_count = reported != 0u ? mins[3] : 0u;
	probe->state_token_count = reported != 0u ? mins[4] : 0u;
	probe->read_token_count = reported != 0u ? mins[5] : 0u;
	*state = *probe;
	if (reported < probe->rank_count)
		return SPARK_STATUS_PENDING;
	engine->probe_active = 0u;
	return SPARK_STATUS_OK;
}

void SparkBatchCacheEnd(SparkModelBatchEngine * engine) {
	if (engine != 0) engine->probe_active = 0u;
}
