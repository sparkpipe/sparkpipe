#pragma once


static uint32_t mbe_bind_res_slot(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request) {
	uint32_t slot, pages = 0u, shared = 0u, fresh = 0u, index, *blocks;
	if (request->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT) return (1u);
	if (engine->free_resident_slot_head == SPARK_MODEL_BATCH_NO_SLOT || (SparkModelBatchInteractive(request) == 0u &&
		SparkModelBatchBackgroundRoom(engine) == 0u))
	return (0u);
	if (engine->kv_physical_page_capacity != 0u) {
		pages = SparkModelBatchReservationNeed(engine, request, &shared, &fresh);
		if (pages == UINT32_MAX || SparkModelBatchReservationFits(engine, pages, fresh) == 0u) return (0u);
		engine->reserved_kv_page_count += pages;
	}
	request->reserved_kv_page_count = pages;
	slot = engine->free_resident_slot_head;
	engine->free_resident_slot_head = engine->resident_slot_next[slot];
	engine->resident_slot_next[slot] = SPARK_MODEL_BATCH_NO_SLOT;
	engine->free_resident_slot_count--;
	request->resident_sequence_slot = slot;
	blocks = shared != 0u ? SparkModelBatchReservedBlocks(engine, slot) : 0;
	for (index = 0u; index < shared; index++) {
		blocks[index] = engine->scratch_shared_blocks[index];
		if (engine->shared_block_users[blocks[index]]++ == 0u) engine->shared_block_count++;
	}
	request->reserved_shared_block_count = shared;
	return (1u);
}

static void mbe_rel_res_slot(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request) {
	uint32_t slot;
	slot = request->resident_sequence_slot;
	if (slot == SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT) return;
	mbe_drop_shr_blks(engine, request);
	engine->reserved_kv_page_count -= request->reserved_kv_page_count;
	request->reserved_kv_page_count = 0u;
	engine->resident_slot_next[slot] = engine->free_resident_slot_head;
	engine->free_resident_slot_head = slot;
	engine->free_resident_slot_count++;
	request->resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
}

static void SparkModelBatchSetFailed(SparkModelBatchEngine * engine, SparkStatus status);
#include "model_batch_order_util.h"

static void SparkModelBatchFreeRequest(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request) {
	SparkStatus status;
	uint32_t slot, generation, used_tokens;
	slot = (uint32_t) (request - engine->requests);
	generation = request->generation;
	used_tokens = request->prompt_token_count + request->generated_token_count;
	SpBatchClearSlot(engine, slot, used_tokens, request->lookup.length, request->lookup.heads != 0 ? 1u : 0u);
	status = SparkPrefixCacheReleaseSequence(&engine->prefix_cache, request->sequence_id);
	if (status != SPARK_STATUS_OK && status != SPARK_STATUS_NOT_FOUND) {
		fprintf(stderr, "batch engine prefix index release failed sequence=%" PRIu64 " status=%" PRId32
			": the index no longer matches the driver caches\n",
		(uint64_t) request->sequence_id, (int32_t) status);
		SparkModelBatchSetFailed(engine, status);
	}
	mbe_rel_res_slot(engine, request);
	memset(request, 0, sizeof (*request));
	request->generation = generation;
	request->resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
	request->next_free_slot = engine->free_request_head;
	engine->free_request_head = slot;
	SparkModelBatchMarkLive(engine, slot, 0u);
	engine->live_request_count--;
	{
		uint32_t max_pri = 0u;
		uint32_t live = SparkModelBatchNextLive(engine, 0u);
		while (live < engine->request_capacity) {
			if (engine->requests[live].priority > max_pri)
			max_pri = engine->requests[live].priority;
			live = SparkModelBatchNextLive(engine, live + 1u);
		}
		engine->served_priority = max_pri;
	}
}

static void SparkModelBatchEmitTerminal(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request) {
	SparkModelBatchRequestState snapshot;
	uint32_t kind;
	SparkStatus status;
	snapshot = *request;
	kind = request->terminal_event_kind;
	status = (SparkStatus) request->terminal_status;
	SparkModelBatchFreeRequest(engine, request);
	if (kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED) engine->completed_request_count++;
	else if (kind == SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED)
	engine->cancelled_request_count++;
	if (snapshot.expired == 0u) SparkModelBatchEmit(engine, &snapshot, kind, status, 0u, 0u, 0, 0u);
}

static void SparkModelBatchQueueTerminal(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request,
	uint32_t kind, SparkStatus status) {
	request->terminal_event_kind = kind;
	request->terminal_status = status;
	if (engine->failed_status == SPARK_STATUS_OK && request->resident_bound != 0u) {
		request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE;
		return;
	}
	SparkModelBatchEmitTerminal(engine, request);
}

static uint32_t mbe_tok_is_stop(const SparkModelBatchEngine * engine, const SparkModelBatchRequestState * request,
	uint32_t token_id) {
	uint32_t index;
	for (index = 0u; index < engine->stop_token_count; index++)
	if (engine->stop_token_ids[index] == token_id) return (1u);
	for (index = 0u; index < request->stop_token_count; index++)
	if (request->stop_token_ids[index] == token_id) return (1u);
	return (0u);
}

static uint64_t SparkModelBatchElapsedNs(uint64_t start_ns, uint64_t end_ns) {
	return (start_ns != 0u && end_ns >= start_ns ? end_ns - start_ns : 0u);
}

static void mbe_rec_first_tok(SparkModelBatchEngine * engine, const SparkModelBatchRequestState * request) {
	uint64_t now_ns, ttft_ns;
	now_ns = SparkMonotonicNs();
	ttft_ns = SparkModelBatchElapsedNs(request->accepted_ns, now_ns);
	engine->first_token_count++;
	engine->queue_ns_total += SparkModelBatchElapsedNs(request->accepted_ns, request->first_dispatch_ns);
	engine->prefill_ns_total += SparkModelBatchElapsedNs(request->first_dispatch_ns, now_ns);
	engine->ttft_ns_total += ttft_ns;
	if (ttft_ns > engine->ttft_ns_maximum) engine->ttft_ns_maximum = ttft_ns;
}

static SparkStatus SparkModelBatchAcceptToken(SparkModelBatchEngine * engine,
SparkModelBatchRequestState * request, const SparkModelServingCompletion * completion, uint32_t token_index) {
	const SparkSamplingLogprob * logprobs = 0;
	uint32_t stop, token_id, *tokens;
	if (request->generated_token_count >= request->output_token_budget || request->prompt_token_count + request->
		generated_token_count >= engine->context_tokens)
	SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	token_id = completion->token_ids[token_index];
	if (request->sampling.logprobs != 0u) {
		if (completion->logprob_stride < request->sampling.logprobs || (uint64_t) (token_index + 1u) * completion->
			logprob_stride > completion->logprob_entry_count ||
		completion->logprobs[(size_t) token_index * completion->logprob_stride].token != token_id) SPARK_FAIL(
			SPARK_STATUS_VALIDATION_FAILED);
		logprobs = &completion->logprobs[(size_t) token_index * completion->logprob_stride];
	}
	tokens = SparkModelBatchRequestTokens(engine, (uint32_t) (request - engine->requests));
	tokens[request->prompt_token_count + request->generated_token_count] = token_id;
	request->generated_token_count++;
	if (engine->verify_capable != 0u) {
		SparkStatus status = SparkSpeculationLookupIndexAppend(&request->lookup, tokens, request->prompt_token_count +
			request->generated_token_count);
		if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	}
	engine->emitted_token_count++;
	if (request->generated_token_count == 1u) mbe_rec_first_tok(engine, request);
	stop = mbe_tok_is_stop(engine, request, token_id);
	request->state = SPARK_MODEL_BATCH_REQUEST_COMPLETING;
	if (request->expired == 0u)
	SparkModelBatchEmit(engine, request, SPARK_MODEL_BATCH_EVENT_TOKEN, SPARK_STATUS_OK, stop != 0u ?
		SPARK_MODEL_BATCH_EVENT_FLAG_STOP_TOKEN : 0u, token_id, logprobs, request->sampling.logprobs);
	if (request->cancel_pending != 0u) SparkModelBatchQueueTerminal(engine, request,
		SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED, SPARK_STATUS_OK);
	else if (stop != 0u || request->generated_token_count >= request->output_token_budget)
	SparkModelBatchQueueTerminal(engine, request, SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED, SPARK_STATUS_OK);
	else
	request->state = SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
	return SPARK_STATUS_OK;
}

static void SparkModelBatchSetFailed(SparkModelBatchEngine * engine, SparkStatus status) {
	if (engine->failed_status == SPARK_STATUS_OK) {
		engine->failed_status = status;
		engine->failed_session_fingerprint = engine->pipeline != 0 ? SparkModelPipelineClientSessionFingerprint(engine->
			pipeline) : 0u;
	}
	engine->admission_open = 0u;
}

static void SparkModelBatchFailRequest(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request,
	SparkStatus status) {
	SparkModelBatchQueueTerminal(engine, request, SPARK_MODEL_BATCH_EVENT_ERROR, status);
}

static void mbe_restore_rej_req(SparkModelBatchRequestState * request, uint32_t work_kind) {
	request->draft_count = 0u;
	request->model_draft_rows = 0u;
	request->draft_tree = 0u;
	request->draft_trunk_rows = 0u;
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL) request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL;
	else if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE)
	request->state = SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
	else if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH)
	request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH;
	else
	request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE;
}

static void mbe_fail_sub_reqs(SparkModelBatchEngine * engine, SparkModelBatchSubmissionState * submission,
	SparkStatus status) {
	uint32_t * request_slots, lane;
	request_slots = mbe_sub_req_slots(engine, submission);
	for (lane = 0u;
		 lane < submission->lane_count;
		 lane++) SparkModelBatchFailRequest(engine, &engine->requests[request_slots[lane]], status);
		
}

static uint32_t mbe_req_has_pfx(const SparkModelBatchRequestState * request) {
	return (request->cache_prefix_token_count != 0u && request->computed_prompt_token_count == request->
		cache_prefix_token_count && request->computed_prompt_token_count < request->prompt_token_count ? 1u : 0u);
}

static uint32_t mbe_wave_has_stale_pfx(SparkModelBatchEngine * engine, const SparkModelBatchSubmissionState *
	submission, SparkStatus status) {
	uint32_t lane, *request_slots;
	if (status != SPARK_STATUS_NOT_FOUND || submission->admitted != 0u || submission->work_kind !=
		SPARK_MODEL_SERVING_WORK_KIND_PREFILL) return (0u);
	request_slots = mbe_sub_req_slots(engine, submission);
	for (lane = 0u; lane < submission->lane_count; lane++)
	if (mbe_req_has_pfx(&engine->requests[request_slots[lane]]) != 0u) return (1u);
	return (0u);
}

static SparkStatus mbe_recomp_stale_pfx(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request) {
	SparkStatus status;
	const uint32_t * tokens = SparkModelBatchRequestTokens(engine, (uint32_t) (request - engine->requests));
	status = SparkPrefixCacheReleaseSequence(&engine->prefix_cache, request->sequence_id);
	if (status == SPARK_STATUS_OK && engine->adapter_descriptor->cache_checkpoint_token_count != 0u) {
		status = SparkPrefixCacheClearResume(&engine->prefix_cache, tokens, request->cache_prefix_token_count);
		fprintf(stderr, "batch_resume_cleared request=%" PRIu64
			" tokens=%u status=%s: the ranks no longer hold this resume point, so the request resumes at an earlier one\n",
		(uint64_t) request->request_id, request->cache_prefix_token_count, SparkStatusToString(status));
	} else if (status == SPARK_STATUS_OK)
	status = SparkPrefixCacheTombstonePrompt(&engine->prefix_cache, tokens, request->cache_prefix_token_count);
	if (status == SPARK_STATUS_OK) engine->prefix_index_dirty = 1u;
	if (status != SPARK_STATUS_OK && status != SPARK_STATUS_NOT_FOUND) SPARK_RETURN(status);
	request->computed_prompt_token_count = 0u;
	request->defer_decided = 0u;
	request->defer_end = 0u;
	request->cache_prefix_token_count = 0u;
	request->cache_published_token_count = 0u;
	request->cache_lookup_epoch = 0u;
	request->prefix_outcome_recorded = 0u;
	memset(&request->cache_prefix_identity, 0, sizeof (request->cache_prefix_identity));
	memset(&request->cache_published_identity, 0, sizeof (request->cache_published_identity));
	SparkSha256Initialize(&request->cache_published_digest_context);
	request->prefix_isolated = 0u;
	request->restore_hint_sent = 0u;
	request->stale_prefix_recompute_count++;
	engine->stale_prefix_recompute_count++;
	return SPARK_STATUS_OK;
}

static void mbe_restore_or_cancel(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request, const
	SparkModelBatchSubmissionState * submission) {
	if (request->cancel_pending != 0u && (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ||
	submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE)) {
		SparkModelBatchQueueTerminal(engine, request, SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED, SPARK_STATUS_OK);
		return;
	}
	mbe_restore_rej_req(request, submission->work_kind);
}

static void mbe_req_stale_wave(SparkModelBatchEngine * engine, SparkModelBatchSubmissionState * submission) {
	SparkModelBatchRequestState * request;
	uint32_t lane, *request_slots, fits, prefix_lanes = 0u;
	SparkStatus status;
	request_slots = mbe_sub_req_slots(engine, submission);
	for (lane = 0u;
		 lane < submission->lane_count;
		 lane++) prefix_lanes += mbe_req_has_pfx(&engine->requests[request_slots[lane]]);
		
	if (prefix_lanes > 1u) engine->stale_prefix_isolation_count++;
	for (lane = 0u; lane < submission->lane_count; lane++) {
		request = &engine->requests[request_slots[lane]];
		status = SPARK_STATUS_OK;
		fits = 1u;
		if (mbe_req_has_pfx(request) != 0u && prefix_lanes > 1u) request->prefix_isolated = 1u;
		else if (mbe_req_has_pfx(request) != 0u) {
			status = mbe_recomp_stale_pfx(engine, request);
			fits = status == SPARK_STATUS_OK ? SparkModelBatchUnshareReservation(engine, request) : 1u;
		}
		request->busy_retry_not_before_ns = 0u;
		if (fits == 0u) {
			fprintf(stderr, "batch_shared_prefix_lost request=%" PRIu64
				" reserved_pages=%u capacity=%u: the shared cached prefix is gone and this request's own copy does not fit "
				"beside the bound requests\n",
			(uint64_t) request->request_id, engine->reserved_kv_page_count, engine->kv_physical_page_capacity);
			SparkModelBatchFailRequest(engine, request, SPARK_STATUS_CAPACITY_EXCEEDED);
		} else if (status == SPARK_STATUS_OK)
		mbe_restore_or_cancel(engine, request, submission);
		else {
			SparkModelBatchSetFailed(engine, status);
			SparkModelBatchFailRequest(engine, request, status);
		}
	}
	engine->next_progress_ns = 1u;
}

static void SparkModelBatchAdmittedResidency(SparkModelBatchRequestState * request, const
	SparkModelBatchSubmissionState * submission) {
	if (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && submission->admitted != 0u) request->
		resident_bound = 1u;
}

static void SparkModelBatchRejectedResidency(SparkModelBatchRequestState * request, const
	SparkModelBatchSubmissionState * submission) {
	if (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE) request->resident_bound = 0u;
	else if (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL)
	request->resident_bound = 1u;
}

static uint32_t mbe_shrink_pre_span(const SparkModelBatchEngine * engine, SparkModelBatchRequestState * request,
	uint32_t refused_span) {
	uint32_t block_remaining = engine->cache_block_token_count -
	(request->computed_prompt_token_count % engine->cache_block_token_count);
	if (refused_span <= block_remaining) return (0u);
	request->prefill_span_limit = refused_span / 2u > block_remaining ? refused_span / 2u : block_remaining;
	return (1u);
}

static uint32_t mbe_rej_is_transient(SparkStatus status, uint32_t fleet_connected)
{
	if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING || status == SPARK_STATUS_EVICT_DENIED)
		return 1u;
	return (status == SPARK_STATUS_IO_ERROR && fleet_connected == 0u) ? 1u : 0u;
}

static void mbe_rej_backoff_req(SparkModelBatchRequestState *req, const SparkModelBatchSubmissionState *sub,
	SparkStatus status)
{
	const uint64_t now = SparkMonotonicNs();
	if (req->busy_since_ns == 0u)
		req->busy_since_ns = now;
	req->busy_restore_count++;
	if (status == SPARK_STATUS_PENDING && req->restore_since_ns == 0u)
		req->restore_since_ns = sub->dispatched_ns;
	if (status == SPARK_STATUS_PENDING)
		req->busy_retry_backoff_ms = SPARK_MODEL_BATCH_RESTORE_POLL_MS;
	else if (req->busy_retry_backoff_ms == 0u)
		req->busy_retry_backoff_ms = 10u;
	else if (req->busy_retry_backoff_ms < 200u)
		req->busy_retry_backoff_ms *= 2u;
	if (now != 0u)
		req->busy_retry_not_before_ns = now + (uint64_t)req->busy_retry_backoff_ms * UINT64_C(1000000);
}

static void mbe_rej_handle_lane(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *sub,
	SparkStatus status, uint32_t fleet_connected, uint32_t lane)
{
	const uint32_t *req_slots = mbe_sub_req_slots(engine, sub);
	const uint32_t *pre_cnts = mbe_sub_pre_cnts(engine, sub);
	SparkModelBatchRequestState *req = &engine->requests[req_slots[lane]];
	if (status == SPARK_STATUS_CAPACITY_EXCEEDED && sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL &&
		mbe_shrink_pre_span(engine, req, pre_cnts[lane]) != 0u) {
		fprintf(stderr, "batch_prefill_span_shrunk request=%" PRIu64 " span=%u limit=%u\n",
			(uint64_t)req->request_id, pre_cnts[lane], req->prefill_span_limit);
		req->busy_retry_not_before_ns = 0u;
		SparkModelBatchAdmittedResidency(req, sub);
		mbe_restore_or_cancel(engine, req, sub);
		return;
	}
	if (mbe_rej_is_transient(status, fleet_connected) != 0u &&
		(req->busy_since_ns == 0u || SparkMonotonicNs() - req->busy_since_ns < engine->inflight_budget_ns)) {
		mbe_rej_backoff_req(req, sub, status);
		SparkModelBatchAdmittedResidency(req, sub);
		mbe_restore_or_cancel(engine, req, sub);
		return;
	}
	if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING || status == SPARK_STATUS_EVICT_DENIED) {
		fprintf(stderr, "batch_retry_deadline request=%" PRIu64 " restores=%u waited_ns=%" PRIu64
			" budget_ns=%" PRIu64 "; failing\n", (uint64_t)req->request_id,
			(uint32_t)req->busy_restore_count, (uint64_t)(SparkMonotonicNs() - req->busy_since_ns),
			(uint64_t)engine->inflight_budget_ns);
	}
	SparkModelBatchRejectedResidency(req, sub);
	SparkModelBatchFailRequest(engine, req, status);
}

static void SparkModelBatchHandleRejected(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *submission,
	SparkStatus status)
{
	SparkModelPipelineClientView view;
	const uint32_t *req_slots = mbe_sub_req_slots(engine, submission);
	uint32_t fleet_ok;
	uint32_t lane;
	if ((uint32_t)status >= SPARK_MODEL_BATCH_ENGINE_STATUS_COUNTER_COUNT) {
		fprintf(stderr, "batch_rejected unknown status=%u submission=%" PRIu64 "\n",
			(uint32_t)status, (uint64_t)submission->submission_id);
		SparkModelBatchSetFailed(engine, SPARK_STATUS_SCHEMA_ERROR);
		mbe_fail_sub_reqs(engine, submission, SPARK_STATUS_SCHEMA_ERROR);
		return;
	}
	engine->rejected_submission_count_by_status[(uint32_t)status]++;
	engine->rejected_lane_count += submission->lane_count;
	fprintf(stderr, "batch_rejected status=%u kind=%u submission=%" PRIu64 " request=%" PRIu64 "\n",
		(uint32_t)status, submission->work_kind, (uint64_t)submission->submission_id,
		submission->lane_count != 0u ? (uint64_t)engine->requests[req_slots[0]].request_id : UINT64_C(0));
	if (mbe_wave_has_stale_pfx(engine, submission, status) != 0u) {
		mbe_req_stale_wave(engine, submission);
		return;
	}
	fleet_ok = (SparkModelPipelineClientGetView(engine->pipeline, &view) == SPARK_STATUS_OK &&
		view.connected_rank_count == view.rank_count) ? 1u : 0u;
	for (lane = 0u; lane < submission->lane_count; lane++)
		mbe_rej_handle_lane(engine, submission, status, fleet_ok, lane);
}

static SparkStatus SparkModelBatchMarkResume(SparkModelBatchEngine * engine, const SparkModelBatchRequestState *
	request, const uint32_t * tokens, uint32_t token_count) {
	uint32_t superseded = 0u;
	SparkStatus status;
	status = SparkPrefixCacheMarkResume(&engine->prefix_cache, tokens, token_count);
	if (status == SPARK_STATUS_OK && engine->adapter_descriptor->cache_checkpoint_token_count != 0u)
	status = SparkPrefixCacheSupersedeResume(&engine->prefix_cache, tokens, token_count,
		SPARK_KV_PAGE_CACHE_RECENT_STATES,
	engine->adapter_descriptor->cache_checkpoint_token_count, &superseded);
	if (superseded != 0u) {
		engine->cache_resume_superseded_count += superseded;
		engine->cache_publication_epoch++;
		if (engine->cache_publication_epoch == 0u) engine->cache_publication_epoch = 1u;
		fprintf(stderr, "batch_resume_superseded request=%" PRIu64 " tokens=%u superseded=%u total=%" PRIu64
			": the ranks keep only the newest %u states on a path and every checkpoint-aligned one, so older resume points "
			"on this path are no longer offered\n",
		(uint64_t) request->request_id, token_count, superseded, (uint64_t) engine->cache_resume_superseded_count,
			SPARK_KV_PAGE_CACHE_RECENT_STATES);
	}
	return (status);
}

static SparkStatus mbe_pub_completed_pfx(SparkModelBatchEngine * engine,
SparkModelBatchRequestState * request, uint32_t request_slot, uint32_t completed_token_count) {
	SparkPrefixCacheLookup committed;
	SparkStatus status;
	SparkSha256Context published_context;
	uint32_t * tokens;
	if (completed_token_count <= request->cache_published_token_count) return (SPARK_STATUS_OK);
	tokens = SparkModelBatchRequestTokens(engine, request_slot);
	published_context = request->cache_published_digest_context;
	SparkModelBatchDigestTokens(&published_context, &tokens[request->cache_published_token_count],
		completed_token_count - request->cache_published_token_count);
	status = SparkPrefixCacheCommitPromptAfter(&engine->prefix_cache, request->sequence_id, tokens,
	request->cache_published_token_count, completed_token_count, &committed);
	if (status == SPARK_STATUS_OK && request->cache_pending_resume != 0u && engine->adapter_descriptor->
		cache_checkpoint_token_count != 0u &&
	SparkModelBatchMarkResume(engine, request, tokens, completed_token_count) != SPARK_STATUS_OK) { engine->
		cache_resume_unmarked_count++;
		fprintf(stderr, "batch_resume_unmarked request=%" PRIu64 " tokens=%u unmarked=%" PRIu64
			": a block of the chain is stale, so this checkpoint is not a resume point\n",
		(uint64_t) request->request_id, completed_token_count, (uint64_t) engine->cache_resume_unmarked_count);
	}
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	if (request->cache_pending_resume != 0u) request->cache_staged_token_count = 0u;
	else if (request->cache_pending_staged != 0u)
	request->cache_staged_token_count = committed.matched_token_count == completed_token_count ?
		completed_token_count : 0u;
	engine->prefix_index_dirty = 1u;
	request->cache_published_token_count = committed.matched_token_count;
	request->cache_published_digest_context = published_context;
	SparkModelBatchFinalizeIdentity(&request->cache_published_digest_context, &request->cache_published_identity);
	engine->cache_publication_epoch++;
	if (engine->cache_publication_epoch == 0u) engine->cache_publication_epoch = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus mbe_handle_pre_done(SparkModelBatchEngine * engine,
SparkModelBatchSubmissionState * submission, const SparkModelServingCompletion * completion) {
	uint32_t * request_slots, *prefill_counts, lane;
	request_slots = mbe_sub_req_slots(engine, submission);
	prefill_counts = mbe_sub_pre_cnts(engine, submission);
	for (lane = 0u; lane < submission->lane_count; lane++) {
		SparkModelBatchRequestState * request;
		SparkStatus status;
		request = &engine->requests[request_slots[lane]];
		request->computed_prompt_token_count += prefill_counts[lane];
		request->resident_bound = 1u;
		status = mbe_pub_completed_pfx(engine, request, request_slots[lane], request->cache_pending_token_count);
		if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
		if (request->computed_prompt_token_count < request->prompt_token_count) {
			if (request->cancel_pending != 0u) SparkModelBatchQueueTerminal(engine, request,
				SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED, SPARK_STATUS_OK);
			else
			request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL;
		} else {
			status = SparkModelBatchAcceptToken(engine, request, completion, lane);
			if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t SparkModelBatchChainCheckpoint(const SparkModelBatchEngine * engine, const
	SparkModelBatchRequestState * request, uint32_t generated_before, uint32_t tokens_per_sequence) {
	uint32_t before = request->prompt_token_count + generated_before - 1u, after = request->prompt_token_count +
		request->generated_token_count - 1u;
	if (tokens_per_sequence < 2u) return (0u);
	return (request->state != SPARK_MODEL_BATCH_REQUEST_READY_DECODE || after / engine->cache_block_token_count >
		before / engine->cache_block_token_count ? 1u : 0u);
}

static void SparkModelBatchModelBackoff(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request) {
	if (request->model_backoff_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_TOKENS) request->model_backoff_tokens =
		SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_TOKENS;
	request->model_backoff_until = request->generated_token_count + request->model_backoff_tokens;
	if (request->model_backoff_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_MAX_TOKENS) request->
		model_backoff_tokens *= 2u;
	engine->model_draft_backoffs++;
}

static void mbe_mdl_bat_backoff(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request) {
	if (request->batch_model_backoff_tokens < 16u) request->batch_model_backoff_tokens = 16u;
	request->batch_model_backoff_until = request->generated_token_count + request->batch_model_backoff_tokens;
	if (request->batch_model_backoff_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_MAX_TOKENS) request->
		batch_model_backoff_tokens *= 2u;
	engine->model_draft_backoffs++;
}

static void mbe_mdl_dft_failed(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request) {
	if (request->model_failure_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_FAILURE_TOKENS) request->model_failure_tokens =
		SPARK_MODEL_BATCH_MODEL_DRAFT_FAILURE_TOKENS;
	request->model_backoff_until = request->generated_token_count + request->model_failure_tokens;
	if (request->model_failure_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_MAX_TOKENS) request->
		model_failure_tokens *= 2u;
	engine->model_draft_failures++;
	engine->model_draft_backoffs++;
}

static float mbe_probe_neighbor_cost(const SparkModelBatchEngine *engine, uint32_t lane_count, uint32_t dist,
	uint32_t context)
{
	float cost = 0.0f;
	if (lane_count + dist <= SPARK_MODEL_BATCH_VERIFY_LANES)
		cost = SparkSpeculationFrameBatchStepCost(&engine->frame_model, lane_count + dist, context);
	if (cost > 0.0f)
		return cost;
	if (dist < lane_count && lane_count - dist >= 2u)
		cost = SparkSpeculationFrameBatchStepCost(&engine->frame_model, lane_count - dist, context);
	return cost;
}

static float mbe_base_step_cost(const SparkModelBatchEngine *engine, uint32_t lane_count, uint32_t context)
{
	float token_ns = lane_count > 1u
		? SparkSpeculationFrameBatchStepCost(&engine->frame_model, lane_count, context) : 0.0f;
	uint32_t distance;
	if (token_ns > 0.0f)
		return token_ns;
	token_ns = SparkSpeculationFrameTokenCost(&engine->frame_model, context);
	if (token_ns > 0.0f || lane_count <= 1u)
		return token_ns;
	for (distance = 1u; distance < SPARK_MODEL_BATCH_VERIFY_LANES; distance++) {
		token_ns = mbe_probe_neighbor_cost(engine, lane_count, distance, context);
		if (token_ns > 0.0f)
			return token_ns;
	}
	return 0.0f;
}

static void mbe_obs_mdl_rate(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request, float kept,
uint64_t service_ns, uint32_t lane_count) {
	const uint32_t context = request->prompt_token_count + request->generated_token_count;
	const float token_ns = mbe_base_step_cost(engine, lane_count, context);
	if (service_ns == 0u || !(token_ns > 0.0f)) return;
	request->model_rate_tokens = request->model_rate_tokens * SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_DECAY + kept;
	request->model_rate_ns = request->model_rate_ns * SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_DECAY + ((float) service_ns
		+ request->model_wait_ns) / token_ns;
	request->model_rate_frames = request->model_rate_frames * SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_DECAY + 1.0f;
	if (request->model_rate_frames < SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_FRAMES) return;
	if (request->model_rate_tokens >= engine->draft_rate_floor * request->model_rate_ns) {
		request->model_backoff_tokens = SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_TOKENS;
		return;
	}
	SparkModelBatchModelBackoff(engine, request);
	request->model_rate_tokens *= 0.5f;
	request->model_rate_ns *= 0.5f;
	request->model_rate_frames *= 0.5f;
}

typedef struct MbeTreeObs {
	uint32_t cls[2u * SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t depth[2u * SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint8_t rej[2u * SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint16_t first_child[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint16_t next_sibling[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t count;
	uint32_t trunk_accepted;
} MbeTreeObs;

typedef struct MbeVerifyArg {
	const SparkModelServingCompletion *comp;
	uint32_t lane;
	uint32_t draft_count;
	uint32_t lane_count;
	float batch_mean_kept;
} MbeVerifyArg;

static SparkStatus mbe_accept_kept_toks(SparkModelBatchEngine *engine, SparkModelBatchRequestState *req,
	const SparkModelServingCompletion *comp, uint32_t base, uint32_t kept)
{
	SparkStatus st = SparkModelBatchAcceptToken(engine, req, comp, base);
	uint32_t row;
	for (row = 1u; st == SPARK_STATUS_OK && row < kept && req->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE; row++)
		st = SparkModelBatchAcceptToken(engine, req, comp, base + row);
	return st;
}

static void mbe_calib_mdl_depth(SparkModelBatchEngine *engine, const SparkModelBatchRequestState *req,
	uint32_t model_rows, uint32_t accepted)
{
	uint32_t row;
	for (row = 0u; row < SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH; row++) {
		const float pred = row < model_rows ? req->draft_path[row] : 0.0f;
		const float obs = (row < model_rows && accepted > row) ? 1.0f : 0.0f;
		engine->model_depth_predicted[row] =
			engine->model_depth_predicted[row] * SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY + pred;
		engine->model_depth_observed[row] =
			engine->model_depth_observed[row] * SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY + obs;
	}
}

static void mbe_note_trunk_bypass(const SparkModelBatchRequestState *req, MbeTreeObs *obs, uint32_t cur,
	uint32_t child, uint32_t depth)
{
	uint16_t it;
	if (child <= req->draft_trunk_rows)
		return;
	for (it = obs->first_child[cur]; it != UINT16_MAX; it = obs->next_sibling[it]) {
		if ((uint32_t)it <= req->draft_trunk_rows) {
			obs->cls[obs->count] = req->draft_node_classes[it];
			obs->depth[obs->count] = depth;
			obs->rej[obs->count++] = 1u;
			return;
		}
	}
}

static SparkStatus mbe_walk_tree_obs(const SparkModelBatchRequestState *req,
	const SparkModelServingCompletion *comp, uint32_t base, uint32_t kept, MbeTreeObs *obs)
{
	uint32_t cur = 0u;
	uint32_t step;
	uint16_t it;
	SpBatchTreeLinks(req->draft_parent_rows, req->draft_count, obs->first_child, obs->next_sibling);
	for (step = 0u; step + 1u < kept; step++) {
		const uint32_t child = SpBatchMatchChild(req->draft_tokens, obs->first_child, obs->next_sibling,
			cur, comp->token_ids[base + step]);
		if (child == SPARK_SPECULATION_TREE_FRAME_NO_ROW || child == UINT32_MAX - 1u)
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		obs->cls[obs->count] = req->draft_node_classes[child];
		obs->depth[obs->count] = step + 1u;
		obs->rej[obs->count++] = 0u;
		mbe_note_trunk_bypass(req, obs, cur, child, step + 1u);
		if (child <= req->draft_trunk_rows)
			obs->trunk_accepted++;
		cur = child;
	}
	for (it = obs->first_child[cur]; it != UINT16_MAX; it = obs->next_sibling[it]) {
		const uint32_t row = (uint32_t)it;
		if (req->draft_tokens[row - 1u] == comp->token_ids[base + kept - 1u])
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		if (row <= req->draft_trunk_rows || cur > req->draft_trunk_rows) {
			obs->cls[obs->count] = req->draft_node_classes[row];
			obs->depth[obs->count] = kept;
			obs->rej[obs->count++] = 1u;
		}
	}
	return SPARK_STATUS_OK;
}

static void mbe_apply_tree_hazards(SparkModelBatchEngine *engine, SparkModelBatchRequestState *req,
	const MbeTreeObs *obs)
{
	uint8_t touched[SPARK_SPECULATION_FRAME_CLASSES] = { 0 };
	uint32_t i;
	for (i = 0u; i < obs->count; i++) {
		const uint32_t c = obs->cls[i];
		if (c < SPARK_SPECULATION_FRAME_CLASSES && touched[c] == 0u) {
			touched[c] = 1u;
			SparkSpeculationHazardDecay(&engine->frame_model.classes[c], SPARK_SPECULATION_FRAME_ENGINE_DECAY);
			SparkSpeculationHazardDecay(&req->draft_hazards[c], SPARK_SPECULATION_FRAME_REQUEST_DECAY);
		}
	}
	for (i = 0u; i < obs->count; i++) {
		const uint32_t c = obs->cls[i];
		if (c < SPARK_SPECULATION_FRAME_CLASSES) {
			SparkSpeculationHazardObserveNode(&engine->frame_model.classes[c], obs->depth[i], obs->rej[i]);
			SparkSpeculationHazardObserveNode(&req->draft_hazards[c], obs->depth[i], obs->rej[i]);
		}
	}
}

static void mbe_finish_tree_mdl(SparkModelBatchEngine *engine, SparkModelBatchRequestState *req,
	const MbeVerifyArg *arg, uint32_t kept, uint32_t trunk_acc)
{
	const uint32_t mrows = req->model_draft_rows < req->draft_trunk_rows ? req->model_draft_rows : req->draft_trunk_rows;
	if (mrows == 0u) {
		if (kept - 1u > req->draft_proven)
			req->draft_proven = kept - 1u;
		req->draft_run_drafts = (trunk_acc == req->draft_trunk_rows && kept - 1u == trunk_acc)
			? req->draft_trunk_rows : 0u;
		req->draft_run_source = req->draft_source_end + kept;
		if (kept == 1u)
			req->draft_rejected_source = req->draft_source_end;
		return;
	}
	const uint32_t macc = trunk_acc < mrows ? trunk_acc : mrows;
	if (req->draft_trunk_rows > mrows && trunk_acc >= mrows) {
		engine->model_extension_frames++;
		engine->model_extension_tokens += req->draft_trunk_rows - mrows;
		engine->model_extension_accepted += trunk_acc - mrows;
	}
	engine->model_draft_frames++;
	engine->model_draft_tokens += mrows;
	engine->model_draft_accepted += macc;
	mbe_calib_mdl_depth(engine, req, mrows, trunk_acc);
	req->draft_run_drafts = 0u;
	if (macc > req->draft_proven)
		req->draft_proven = macc;
	mbe_obs_mdl_rate(engine, req, (float)kept, arg->comp->service_time_ns, arg->lane_count);
}

static SparkStatus mbe_accept_tree_impl(SparkModelBatchEngine *engine, SparkModelBatchRequestState *req,
	const MbeVerifyArg *arg)
{
	MbeTreeObs obs = { 0 };
	const uint32_t dc = arg->draft_count;
	const uint32_t bucket = SparkSpeculationFrameRowBucket(dc + 1u);
	uint32_t base;
	uint32_t kept;
	SparkStatus st;
	if (arg->comp->tokens_per_sequence < dc + 1u || dc != req->draft_count ||
		dc >= SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE)
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	base = arg->lane * arg->comp->tokens_per_sequence;
	kept = SparkModelServingCompletionKeptRows(arg->comp, arg->lane);
	if (kept == 0u || kept > dc + 1u)
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	st = mbe_walk_tree_obs(req, arg->comp, base, kept, &obs);
	if (st != SPARK_STATUS_OK)
		return st;
	st = mbe_accept_kept_toks(engine, req, arg->comp, base, kept);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	engine->verify_lane_count++;
	engine->tree_frames++;
	if (dc > req->draft_trunk_rows)
		engine->tree_branch_frames++;
	engine->frame_count[bucket]++;
	engine->frame_rows[bucket] += dc + 1u;
	engine->frame_kept[bucket] += kept;
	engine->draft_token_count += dc;
	engine->accepted_draft_token_count += kept - 1u;
	if (kept - 1u > obs.trunk_accepted)
		engine->tree_branch_accepted++;
	mbe_apply_tree_hazards(engine, req, &obs);
	mbe_finish_tree_mdl(engine, req, arg, kept, obs.trunk_accepted);
	req->draft_count = 0u;
	req->draft_tree = 0u;
	return SPARK_STATUS_OK;
}

static void mbe_finish_ver_mdl(SparkModelBatchEngine *engine, SparkModelBatchRequestState *req,
	const MbeVerifyArg *arg, uint32_t accepted, uint32_t kept)
{
	const uint32_t dc = arg->draft_count;
	const uint32_t mrows = req->model_draft_rows < dc ? req->model_draft_rows : dc;
	const uint32_t macc = accepted < mrows ? accepted : mrows;
	SparkSpeculationHazardObserve(&engine->frame_model.classes[req->draft_class], mrows, macc,
		SPARK_SPECULATION_FRAME_ENGINE_DECAY);
	SparkSpeculationHazardObserve(&req->draft_hazards[req->draft_class], mrows, macc,
		SPARK_SPECULATION_FRAME_REQUEST_DECAY);
	if (macc > req->draft_proven)
		req->draft_proven = macc;
	if (dc > mrows && accepted >= mrows) {
		const uint32_t sampled = req->sampling.inverse_temperature != 0.0f ? 1u : 0u;
		const uint32_t ext_cls = SparkSpeculationFrameClass(req->draft_match, sampled);
		SparkSpeculationHazardObserve(&engine->frame_model.classes[ext_cls], dc - mrows, accepted - mrows,
			SPARK_SPECULATION_FRAME_ENGINE_DECAY);
		SparkSpeculationHazardObserve(&req->draft_hazards[ext_cls], dc - mrows, accepted - mrows,
			SPARK_SPECULATION_FRAME_REQUEST_DECAY);
		engine->model_extension_frames++;
		engine->model_extension_tokens += dc - mrows;
		engine->model_extension_accepted += accepted - mrows;
	}
	engine->model_draft_frames++;
	engine->model_draft_tokens += mrows;
	engine->model_draft_accepted += macc;
	mbe_calib_mdl_depth(engine, req, mrows, accepted);
	req->draft_run_drafts = 0u;
	mbe_obs_mdl_rate(engine, req, arg->lane_count > 1u ? arg->batch_mean_kept : (float)kept,
		arg->comp->service_time_ns, arg->lane_count);
}

static void mbe_finish_ver_stats(SparkModelBatchEngine *engine, SparkModelBatchRequestState *req,
	const MbeVerifyArg *arg, uint32_t accepted, uint32_t kept)
{
	const uint32_t dc = arg->draft_count;
	const uint32_t bucket = SparkSpeculationFrameRowBucket(dc + 1u);
	engine->verify_lane_count++;
	engine->frame_count[bucket]++;
	engine->frame_rows[bucket] += dc + 1u;
	engine->frame_kept[bucket] += accepted + 1u;
	engine->draft_token_count += dc;
	engine->accepted_draft_token_count += accepted;
	if (SparkSpeculationFrameClassIsModel(req->draft_class) != 0u) {
		mbe_finish_ver_mdl(engine, req, arg, accepted, kept);
		return;
	}
	SparkSpeculationHazardObserve(&engine->frame_model.classes[req->draft_class], dc, accepted,
		SPARK_SPECULATION_FRAME_ENGINE_DECAY);
	SparkSpeculationHazardObserve(&req->draft_hazards[req->draft_class], dc, accepted,
		SPARK_SPECULATION_FRAME_REQUEST_DECAY);
	if (accepted > req->draft_proven)
		req->draft_proven = accepted;
	if (accepted == 0u)
		req->draft_rejected_source = req->draft_source_end;
	req->draft_run_drafts = accepted == dc ? dc : 0u;
	req->draft_run_source = req->draft_source_end + kept;
}

static SparkStatus mbe_accept_ver_impl(SparkModelBatchEngine *engine, SparkModelBatchRequestState *req,
	const MbeVerifyArg *arg)
{
	const uint32_t dc = arg->draft_count;
	uint32_t base;
	uint32_t kept;
	uint32_t accepted = 0u;
	SparkStatus st;
	if (req->draft_tree != 0u)
		return mbe_accept_tree_impl(engine, req, arg);
	if (arg->comp->tokens_per_sequence < dc + 1u || dc != req->draft_count)
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	base = arg->lane * arg->comp->tokens_per_sequence;
	kept = SparkModelServingCompletionKeptRows(arg->comp, arg->lane);
	while (accepted < dc && accepted + 1u < kept && req->draft_tokens[accepted] == arg->comp->token_ids[base + accepted])
		accepted++;
	if (kept == 0u || kept > dc + 1u || accepted + 1u != kept)
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if (kept <= dc && req->draft_tokens[kept - 1u] == arg->comp->token_ids[base + kept - 1u])
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	st = mbe_accept_kept_toks(engine, req, arg->comp, base, kept);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (dc != 0u)
		mbe_finish_ver_stats(engine, req, arg, accepted, kept);
	req->draft_count = 0u;
	return SPARK_STATUS_OK;
}

#define mbe_accept_ver_lane(eng, req, comp, ln, dc, lc, bmk) \
	mbe_accept_ver_impl((eng), (req), &(MbeVerifyArg){(comp), (ln), (dc), (lc), (bmk)})
