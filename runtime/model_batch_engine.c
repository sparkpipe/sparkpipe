#include "model_batch_engine_types.h"
#include "model_batch_engine_complete.h"
#include "model_batch_engine_setup.h"
#include "model_batch_engine_select.h"
#include "model_batch_engine_lanes.h"
#include "model_batch_engine_draft.h"
#include "model_batch_engine_batch.h"

static uint32_t mbe_kv_dmd_add(SparkModelBatchEngine * engine,
const SparkModelBatchRequestState * request, uint32_t context_token_count, uint32_t insert) {
	uint32_t additional, block_tokens, index, pages, shared, *blocks;
	block_tokens = engine->cache_block_token_count;
	if (block_tokens == 0u) return (UINT32_MAX);
	pages = context_token_count / block_tokens + (context_token_count % block_tokens != 0u);
	shared = request->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ? request->
		reserved_shared_block_count : 0u;
	if (shared > pages) return (UINT32_MAX);
	additional = pages - shared;
	blocks = shared != 0u ? SparkModelBatchReservedBlocks(engine, request->resident_sequence_slot) : 0;
	for (index = 0u; index < shared; index++)
	if (engine->demand_block_marks[blocks[index]] != engine->demand_block_epoch) {
		additional++;
		if (insert != 0u) engine->demand_block_marks[blocks[index]] = engine->demand_block_epoch;
	}
	return (additional);
}

static uint32_t mbe_kv_dmd_try_add(SparkModelBatchEngine * engine, SparkModelBatchCacheDemand * demand, const
	SparkModelBatchRequestState * request,
uint32_t context_token_count, uint32_t page_capacity) {
	uint32_t additional, committed;
	additional = SparkModelBatchCacheDemandAdditional(engine, request, context_token_count, 0u);
	if (additional == UINT32_MAX || SparkModelBatchSchedulerCacheDemandFits(page_capacity, demand->page_count,
		additional) == 0u) return (0u);
	committed = SparkModelBatchCacheDemandAdditional(engine, request, context_token_count, 1u);
	if (committed != additional) return (0u);
	demand->page_count += additional;
	return (1u);
}

static uint32_t mbe_build_fly_kv_dmd(SparkModelBatchEngine * engine, SparkModelBatchCacheDemand * demand) {
	SparkModelBatchRequestState * request;
	SparkModelBatchSubmissionState * submission;
	uint32_t context, index, lane, *prefill_counts, *request_slots;
	memset(demand, 0, sizeof (*demand));
	for (index = 0u; index < engine->submission_capacity; index++) {
		submission = &engine->submissions[index];
		if (submission->active == 0u || submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE) continue;
		request_slots = mbe_sub_req_slots(engine, submission);
		prefill_counts = mbe_sub_pre_cnts(engine, submission);
		for (lane = 0u; lane < submission->lane_count; lane++) {
			request = &engine->requests[request_slots[lane]];
			context = mbe_req_ctx_tok_cnt(engine, request, submission->work_kind, prefill_counts[lane]);
			if (mbe_kv_dmd_try_add(engine, demand, request, context, UINT32_MAX) == 0u) return (0u);
		}
	}
	return (1u);
}

static void mbe_sync_fly_kv_pagecnt(SparkModelBatchEngine * engine) {
	SparkModelBatchCacheDemand demand;
	if (engine->kv_physical_page_capacity == 0u) {
		engine->inflight_kv_page_count = 0u;
		return;
	}
	mbe_begin_kv_dmd(engine);
	engine->inflight_kv_page_count = mbe_build_fly_kv_dmd(engine, &demand) != 0u ? demand.page_count : UINT32_MAX;
}

static uint32_t mbe_maximum_lane_cnt(const SparkModelBatchEngine * engine, uint32_t work_kind) {
	uint32_t maximum;
	maximum = engine->max_active_sequence_count;
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && maximum > engine->max_prefill_rows) maximum = engine->
		max_prefill_rows;
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE || engine->kv_physical_page_capacity == 0u) return (
		maximum);
	return (SparkModelBatchSchedulerPlanCacheBoundLaneCount(maximum, engine->kv_physical_page_capacity, engine->
		inflight_kv_page_count));
}



static uint32_t mbe_state_is_fly(uint32_t st)
{
	if (st == SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT || st == SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT)
		return 1u;
	return (st == SPARK_MODEL_BATCH_REQUEST_RELEASE_INFLIGHT ||
		st == SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT) ? 1u : 0u;
}

static void mbe_obs_multi_cost(SparkModelBatchEngine *eng, const SparkModelBatchSubmissionState *sub, uint64_t ns)
{
	if (sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE)
		return;
	if (sub->verify == 0u && sub->rows == sub->lane_count)
		SparkSpeculationFrameObserveBatchStep(&eng->frame_model, sub->lane_count, sub->steps, sub->context, ns);
	else if (sub->verify != 0u)
		SparkSpeculationFrameObserveBatchFrame(&eng->frame_model, sub->lane_count, sub->rows, sub->context, ns);
}

static void SparkModelBatchObserveCost(SparkModelBatchEngine *eng,
	const SparkModelBatchSubmissionState *sub, const SparkModelServingCompletion *comp)
{
	const uint64_t ns = comp->service_time_ns;
	const float token_ns = SparkSpeculationFrameTokenCost(&eng->frame_model, sub->context);
	if (ns == 0u)
		return;
	if (sub->lane_count != 1u) {
		mbe_obs_multi_cost(eng, sub, ns);
		return;
	}
	if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && sub->verify != 0u) {
		const uint32_t bkt = SparkSpeculationFrameRowBucket(sub->rows);
		eng->frame_timed[bkt]++;
		eng->frame_ns[bkt] += ns;
		SparkSpeculationFrameObserveFrame(&eng->frame_model, sub->rows, sub->context, ns);
	} else if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && sub->rows == 1u) {
		SparkSpeculationFrameObserveChain(&eng->frame_model, sub->steps, sub->context, ns);
	} else if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && sub->clean != 0u &&
		eng->frame_timed[SparkSpeculationFrameRowBucket(sub->rows)] == 0u) {
		if (token_ns > 0.0f && (float)ns <= 2.0f * (float)sub->rows * token_ns)
			SparkSpeculationFrameObserveFrame(&eng->frame_model, sub->rows, sub->context, ns);
	}
}

static void SparkModelBatchTraceStep(SparkModelBatchEngine * engine, const SparkModelBatchSubmissionState *
	submission, const SparkModelServingCompletion * completion) {
	const char * kind;
	uint32_t kept;
	if (engine->verify_capable == 0u || submission->lane_count != 1u ||
	(submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE && submission->work_kind !=
		SPARK_MODEL_SERVING_WORK_KIND_PREFILL)) return;
	if (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL) {
		kind = "prefill";
		kept = submission->rows;
	} else if (submission->verify != 0u) {
		kind = "verify";
		kept = SparkModelServingCompletionKeptRows(completion, 0u);
	} else {
		kind = submission->steps > 1u ? "chain" : "single";
		kept = submission->steps;
	}
	fprintf(stderr, "batch_step kind=%s request=%" PRIu64
		" rows=%u steps=%u drafts=%u trunk=%u tree=%u kept=%u match=%u class=%u expect=%.2f predict_ms=%.2f service_ms=%.2f "
		"wall_ms=%.2f context=%u gap_ms=%.2f draft_wait_ms=%.2f\n",
	kind, (uint64_t) submission->trace_request_id, submission->rows, submission->steps, submission->trace_drafts,
		submission->trace_trunk, submission->tree, kept, submission->trace_match, submission->trace_class,
	(double) submission->trace_expected, (double) submission->trace_frame_ns / 1e6, (double) completion->
		service_time_ns / 1e6,
	(double) (SparkMonotonicNs() - submission->dispatched_ns) / 1e6, submission->context, (double) submission->
		trace_gap_ns / 1e6,
	(double) submission->trace_draft_wait_ns / 1e6);
	engine->requests[mbe_sub_req_slots(engine, submission)[0]].trace_completed_ns = SparkMonotonicNs();
}

static void mbe_rec_sub_trace(const SparkModelBatchEngine *eng, SparkModelBatchSubmissionState *st, uint64_t now_ns)
{
	const SparkModelBatchRequestState *tr = &eng->requests[eng->scratch_request_slots[0]];
	st->trace_request_id = tr->request_id;
	st->trace_drafts = st->verify != 0u ? eng->scratch_prefill_counts[0] : 0u;
	st->tree = st->verify != 0u ? tr->draft_tree : 0u;
	st->trace_trunk = st->tree != 0u ? tr->draft_trunk_rows : st->trace_drafts;
	st->trace_class = st->verify != 0u ? tr->draft_class : 0u;
	st->trace_match = st->verify != 0u ? tr->draft_match : 0u;
	st->trace_expected = st->verify != 0u ? tr->draft_expected : 0.0f;
	st->trace_frame_ns = st->verify != 0u ? tr->draft_frame_ns : 0.0f;
	st->trace_gap_ns = (tr->trace_completed_ns != 0u && now_ns > tr->trace_completed_ns)
		? (float)(now_ns - tr->trace_completed_ns) : 0.0f;
	st->trace_draft_wait_ns = tr->trace_draft_wait_ns;
}

static void SparkModelBatchRecordSubmission(SparkModelBatchEngine *eng, SparkModelBatchSubmissionState *state,
	uint32_t lane_count)
{
	uint32_t *rslots = mbe_sub_req_slots(eng, state);
	uint32_t *pcnts = mbe_sub_pre_cnts(eng, state);
	const uint64_t now_ns = SparkMonotonicNs();
	const uint32_t fly_st = mbe_fly_state_for_wk(state->work_kind);
	uint32_t lane;
	state->lane_count = lane_count;
	state->submission_id = eng->next_submission_id;
	mbe_rec_sub_trace(eng, state, now_ns);
	for (lane = 0u; lane < lane_count; lane++) {
		SparkModelBatchRequestState *req;
		rslots[lane] = eng->scratch_request_slots[lane];
		if (state->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE)
			mbe_rel_dft_ans(eng, rslots[lane]);
		pcnts[lane] = (state->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL || state->verify != 0u)
			? eng->scratch_prefill_counts[lane] : 0u;
		req = &eng->requests[rslots[lane]];
		req->state = fly_st;
		req->cache_pending_token_count = eng->scratch_lanes[lane].cache_publish_token_count;
		req->cache_pending_resume = (eng->scratch_lanes[lane].flags &
			(SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS)) ==
			SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH ? 1u : 0u;
		req->cache_pending_staged = (eng->scratch_lanes[lane].flags &
			SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED) != 0u ? 1u : 0u;
		req->busy_retry_backoff_ms = 0u;
		req->busy_retry_not_before_ns = 0u;
		req->inflight_since_ns = now_ns;
	}
	eng->inflight_submission_count++;
	eng->inflight_kv_page_count = eng->selected_kv_page_count;
}

static void mbe_note_pipe_fail(SparkModelBatchEngine *eng, SparkStatus status)
{
	if (status != SPARK_STATUS_BUSY)
		eng->consecutive_pipeline_failures++;
	if (eng->consecutive_pipeline_failures < 8u)
		return;
	fprintf(stderr, "batch circuit open: %u consecutive pipeline failures; dispatch suspended 15s\n",
		(uint32_t)eng->consecutive_pipeline_failures);
	eng->circuit_open_until_ns = SparkMonotonicNs() + UINT64_C(15000000000);
	eng->consecutive_pipeline_failures = 0u;
}

static void mbe_rollback_sub(SparkModelBatchEngine *eng, SparkModelBatchSubmissionState *st)
{
	eng->selection_pending = 0u;
	st->active = 0u;
	eng->next_submission_id--;
}

static SparkStatus SparkModelBatchDispatchKind(SparkModelBatchEngine *engine, uint32_t work_kind,
	uint32_t *dispatched_out)
{
	SparkModelBatchSubmissionState *state;
	SparkModelServingSubmission submission;
	SparkStatus status;
	uint32_t lane_count;
	uint64_t now_ns = SparkMonotonicNs();
	uint64_t dispatch_ns;
	uint64_t floor;
	*dispatched_out = 0u;
	if (engine->circuit_open_until_ns != 0u && now_ns < engine->circuit_open_until_ns) {
		engine->next_progress_ns = engine->circuit_open_until_ns;
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (SparkModelPipelineClientAllRanksReady(engine->pipeline) == 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	state = SparkModelBatchReserveSubmission(engine, work_kind);
	if (state == 0)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	floor = SparkModelPipelineClientSubmissionFloor(engine->pipeline);
	if (engine->next_submission_id < floor)
		engine->next_submission_id = floor;
	engine->next_submission_id++;
	if (engine->next_submission_id == 0u) {
		mbe_rollback_sub(engine, state);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	engine->selection_pending = 0u;
	engine->decode_awaits_draft = 0u;
	lane_count = SparkModelBatchBuildSubmission(engine, work_kind, &submission);
	if (engine->decode_awaits_draft != 0u) {
		mbe_rollback_sub(engine, state);
		return SPARK_STATUS_PENDING;
	}
	if (engine->failed_status != SPARK_STATUS_OK) {
		mbe_rollback_sub(engine, state);
		SPARK_RETURN((SparkStatus)engine->failed_status);
	}
	SparkModelBatchCommitSelection(engine);
	if (lane_count == 0u) {
		mbe_rollback_sub(engine, state);
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	dispatch_ns = SparkMonotonicNs();
	status = SparkModelPipelineClientSubmit(engine->pipeline, &submission);
	if (status != SPARK_STATUS_OK) {
		mbe_rollback_sub(engine, state);
		mbe_note_pipe_fail(engine, status);
		SPARK_RETURN(status);
	}
	engine->circuit_open_until_ns = 0u;
	engine->consecutive_pipeline_failures = 0u;
	state->verify = (submission.flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u ? 1u : 0u;
	SparkModelBatchRecordTiming(state, &submission, dispatch_ns);
	SparkModelBatchRecordSubmission(engine, state, lane_count);
	*dispatched_out = 1u;
	return SPARK_STATUS_OK;
}

typedef struct MbeAvailScan {
	uint32_t ub_pre;
	uint32_t ub_bg;
	uint32_t pend_pre;
	uint8_t pre_yields;
	uint8_t dec_yields;
} MbeAvailScan;

static void mbe_avail_pre_req(const SparkModelBatchRequestState *req, MbeAvailScan *sc, uint32_t avail[5])
{
	const uint32_t fg = SparkModelBatchInteractive(req);
	if (fg == 0u && sc->pre_yields != 0u)
		return;
	if (req->resident_sequence_slot == SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT) {
		if (sc->ub_pre == 0u || (fg == 0u && sc->ub_bg == 0u))
			return;
		sc->ub_pre--;
		if (fg == 0u)
			sc->ub_bg--;
	}
	const uint32_t rem = req->prompt_token_count - req->computed_prompt_token_count;
	const uint32_t cur = avail[SPARK_MODEL_SERVING_WORK_KIND_PREFILL];
	avail[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] = rem <= UINT32_MAX - cur ? cur + rem : UINT32_MAX;
}

static void mbe_avail_one_req(const SparkModelBatchRequestState *req, MbeAvailScan *sc, uint32_t avail[5])
{
	if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL ||
		req->state == SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT)
		sc->pend_pre++;
	if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL)
		mbe_avail_pre_req(req, sc, avail);
	else if (req->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE &&
		(SparkModelBatchInteractive(req) != 0u || sc->dec_yields == 0u))
		avail[SPARK_MODEL_SERVING_WORK_KIND_DECODE]++;
	else if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE)
		avail[SPARK_MODEL_SERVING_WORK_KIND_RELEASE]++;
	else if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH)
		avail[SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH]++;
}

static uint32_t mbe_scan_avail_wk(SparkModelBatchEngine *eng, uint32_t avail[5])
{
	MbeAvailScan sc = {
		eng->free_resident_slot_count,
		SparkModelBatchBackgroundRoom(eng),
		0u,
		(uint8_t)SparkModelBatchBackgroundYields(eng, SPARK_MODEL_SERVING_WORK_KIND_PREFILL),
		(uint8_t)SparkModelBatchBackgroundYields(eng, SPARK_MODEL_SERVING_WORK_KIND_DECODE)
	};
	uint32_t idx;
	memset(avail, 0, 5u * sizeof(avail[0]));
	for (idx = SparkModelBatchNextLive(eng, 0u); idx < eng->request_capacity;
		idx = SparkModelBatchNextLive(eng, idx + 1u))
		mbe_avail_one_req(&eng->requests[idx], &sc, avail);
	return sc.pend_pre;
}

static uint32_t mbe_pick_wk_kind(SparkModelBatchEngine *engine)
{
	uint32_t avail[5];
	uint32_t fly[5];
	uint32_t max_k[5] = { 0 };
	uint32_t min_k[5] = { 0 };
	uint32_t queued[5];
	uint32_t kind;
	const uint32_t pend_pre = mbe_scan_avail_wk(engine, avail);
	if (engine->decode_barrier_closed != 0u && pend_pre == 0u &&
		avail[SPARK_MODEL_SERVING_WORK_KIND_DECODE] != 0u) {
		engine->decode_barrier_closed = 0u;
		fprintf(stderr, "batch engine DEBUG decode-after-prefill barrier open: ready_decode=%u monotonic_ns=%" PRIu64 "\n",
			avail[SPARK_MODEL_SERVING_WORK_KIND_DECODE], (uint64_t)SparkMonotonicNs());
	}
	if (engine->decode_barrier_closed != 0u)
		avail[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = 0u;
	min_k[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] = 1u;
	min_k[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = 1u;
	min_k[SPARK_MODEL_SERVING_WORK_KIND_RELEASE] = 1u;
	mbe_cnt_ready_reqs(engine, queued);
	mbe_cnt_fly_subs(engine, fly);
	for (kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL; kind <= SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH; kind++) {
		max_k[kind] = mbe_maximum_lane_cnt(engine, kind);
		if (SparkModelBatchSchedulerPlanMixedLaneCount(queued, max_k, fly, kind,
			SparkModelBatchDispatchCapacity(engine)) == 0u)
			avail[kind] = 0u;
	}
	if (engine->pipeline_depth == 1u) {
		if (fly[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] != 0u)
			avail[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] = 0u;
		if (fly[SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH] != 0u)
			avail[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = 0u;
	}
	if (engine->decode_held != 0u || SparkModelBatchSchedulerDecodeWaveOpen(fly, engine->pipeline_depth) == 0u)
		avail[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = 0u;
	return SparkModelBatchSchedulerChooseWorkKind(avail, min_k, engine->admission_open,
		engine->inflight_submission_count, engine->submission_capacity,
		&engine->next_work_kind, engine->work_kind_bypass_counts);
}

static uint64_t SparkModelBatchInflightBudget(const SparkModelBatchEngine * engine, const
	SparkModelBatchRequestState * request) {
	if (request->defer_end == 0u || request->computed_prompt_token_count > request->defer_end) return (engine->
		inflight_budget_ns);
	return (engine->inflight_budget_ns + (uint64_t) request->defer_end *
		SPARK_MODEL_BATCH_ENGINE_STREAMED_INFLIGHT_NS_PER_TOKEN);
}

static void mbe_expire_stalled_reqs(SparkModelBatchEngine * engine) {
	struct timespec timestamp = { 0, 0 };
	uint64_t now = UINT64_C(0);
	uint32_t index, state;
	if (clock_gettime(CLOCK_MONOTONIC, &timestamp) == 0) now = (uint64_t) timestamp.tv_sec * UINT64_C(1000000000) + (
		uint64_t) timestamp.tv_nsec;
	if (now == UINT64_C(0)) return;
	for (index = SparkModelBatchNextLive(engine, 0u);
		 index < engine->request_capacity;
		 index = SparkModelBatchNextLive(engine, index + 1u)) {
		state = engine->requests[index].state;
		if (state != SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT && state != SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT)
			continue;
		if (engine->requests[index].inflight_since_ns == UINT64_C(0)) engine->requests[index].inflight_since_ns = now;
		else if (engine->requests[index].expired == 0u && now - engine->requests[index].inflight_since_ns >
		SparkModelBatchInflightBudget(engine, &engine->requests[index])) { fprintf(stderr,
			"batch request expired id=%" PRIu64
				" state=%u; the client gets BUSY now, the slot is released when its in-flight submission completes\n",
			(uint64_t) engine->requests[index].request_id, state);
			engine->requests[index].expired = 1u;
			engine->requests[index].cancel_pending = 1u;
			SparkModelBatchEmit(engine, &engine->requests[index], SPARK_MODEL_BATCH_EVENT_ERROR, SPARK_STATUS_BUSY, 0u, 0u,
				0, 0u);
		}
	}
}

static void mbe_fail_idle_reqs(SparkModelBatchEngine *engine, SparkStatus status)
{
	uint32_t idx;
	for (idx = SparkModelBatchNextLive(engine, 0u); idx < engine->request_capacity;
		idx = SparkModelBatchNextLive(engine, idx + 1u)) {
		const uint32_t st = engine->requests[idx].state;
		if (st != SPARK_MODEL_BATCH_REQUEST_FREE && mbe_state_is_fly(st) == 0u)
			SparkModelBatchFailRequest(engine, &engine->requests[idx], status);
	}
}

static void mbe_sync_ctx_lim(SparkModelBatchEngine *engine)
{
	SparkModelPipelineClientView view = { 0 };
	uint32_t idx;
	uint32_t limit;
	if (SparkModelPipelineClientGetView(engine->pipeline, &view) != SPARK_STATUS_OK ||
		view.max_sequence_positions == 0u)
		return;
	limit = view.max_sequence_positions < engine->max_context_tokens
		? view.max_sequence_positions : engine->max_context_tokens;
	if (limit == engine->context_tokens)
		return;
	engine->context_tokens = limit;
	fprintf(stderr, "batch engine context limit %u positions (smallest adapter limit %u, configured %u)\n",
		limit, view.max_sequence_positions, engine->max_context_tokens);
	for (idx = SparkModelBatchNextLive(engine, 0u); idx < engine->request_capacity;
		idx = SparkModelBatchNextLive(engine, idx + 1u)) {
		SparkModelBatchRequestState *req = &engine->requests[idx];
		if (req->state == SPARK_MODEL_BATCH_REQUEST_FREE || mbe_state_is_fly(req->state) != 0u)
			continue;
		if (req->prompt_token_count > limit || req->output_token_budget > limit - req->prompt_token_count)
			SparkModelBatchFailRequest(engine, req, SPARK_STATUS_CAPACITY_EXCEEDED);
	}
}

static SparkStatus mbe_keep_pfx_idx(SparkModelBatchEngine * engine) {
	uint32_t count = 0u, imported = 0u, skipped = 0u;
	SparkStatus status;
	if (engine->prefix_index_scratch != 0 && SparkPrefixCacheExportCommitted(&engine->prefix_cache, engine->
		prefix_index_scratch, engine->prefix_cache_entry_capacity, &count) != SPARK_STATUS_OK)
	count = 0u;
	status = SparkPrefixCacheReset(&engine->prefix_cache);
	if (status == SPARK_STATUS_OK && count != 0u)
	status = SparkPrefixCacheImportCommitted(&engine->prefix_cache, engine->prefix_index_scratch, count, &imported, &
		skipped);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	engine->prefix_index_reimported_record_count += imported;
	fprintf(stderr, "batch engine prefix index kept records=%u reimported=%u\n", count, imported);
	return SPARK_STATUS_OK;
}

static SparkStatus mbe_inval_eng_session(SparkModelBatchEngine * engine) {
	uint32_t index;
	if (engine->inflight_submission_count != 0u) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (index = SparkModelBatchNextLive(engine, 0u);
		 index < engine->request_capacity;
		 index = SparkModelBatchNextLive(engine, index + 1u)) {
		SparkModelBatchRequestState * request = &engine->requests[index];
		if (request->state == SPARK_MODEL_BATCH_REQUEST_FREE) continue;
		mbe_rel_res_slot(engine, request);
		request->resident_bound = 0u;
		if (request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE) {
			SparkModelBatchEmitTerminal(engine, request);
			continue;
		}
		if (request->cancel_pending != 0u) {
			SparkModelBatchQueueTerminal(engine, request, SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED, SPARK_STATUS_OK);
			continue;
		}
		if (request->generated_token_count != 0u) {
			SparkModelBatchFailRequest(engine, request, SPARK_STATUS_IO_ERROR);
			continue;
		}
		request->computed_prompt_token_count = 0u;
		request->defer_decided = 0u;
		request->defer_end = 0u;
		request->cache_prefix_token_count = 0u;
		request->cache_published_token_count = 0u;
		memset(&request->cache_published_identity, 0, sizeof(request->cache_published_identity));
		request->cache_lookup_epoch = 0u;
		request->prefix_outcome_recorded = 0u;
		SparkSha256Initialize(&request->cache_published_digest_context);
		request->busy_restore_count = 0u;
		request->inflight_since_ns = UINT64_C(0);
		request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL;
	}
	return (mbe_keep_pfx_idx(engine));
}

static void mbe_imp_one_peer(SparkModelBatchEngine *eng, const uint8_t *digest, uint32_t peer)
{
	struct stat info;
	uint32_t count = 0u;
	uint32_t imported = 0u;
	uint32_t skipped = 0u;
	const char *reason = 0;
	SparkStatus st;
	if (stat(eng->peer_prefix_index_paths[peer], &info) != 0)
		return;
	if (eng->peer_prefix_index_stamps[peer][0] == (uint64_t)info.st_ino &&
		eng->peer_prefix_index_stamps[peer][1] == (uint64_t)info.st_mtime &&
		eng->peer_prefix_index_stamps[peer][2] == (uint64_t)info.st_size)
		return;
	st = SparkPrefixIndexFileRead(eng->peer_prefix_index_paths[peer], digest, eng->cache_block_token_count,
		eng->prefix_index_scratch, eng->prefix_cache_entry_capacity, &count, &reason);
	if (st == SPARK_STATUS_OK)
		st = SparkPrefixCacheImportCommitted(&eng->prefix_cache, eng->prefix_index_scratch, count, &imported, &skipped);
	if (st != SPARK_STATUS_OK) {
		fprintf(stderr, "batch engine peer prefix index refused path=%s reason=%s status=%s\n",
			eng->peer_prefix_index_paths[peer], reason != 0 ? reason : "io", SparkStatusToString(st));
		return;
	}
	eng->peer_prefix_index_stamps[peer][0] = (uint64_t)info.st_ino;
	eng->peer_prefix_index_stamps[peer][1] = (uint64_t)info.st_mtime;
	eng->peer_prefix_index_stamps[peer][2] = (uint64_t)info.st_size;
	eng->peer_prefix_import_count++;
	eng->peer_prefix_imported_record_count += imported;
	if (imported != 0u) {
		eng->prefix_index_dirty = 1u;
		fprintf(stderr, "batch engine peer prefix index path=%s records=%u imported=%u skipped=%u\n",
			eng->peer_prefix_index_paths[peer], count, imported, skipped);
	}
}

static void mbe_imp_peer_pfxs(SparkModelBatchEngine *engine)
{
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	uint32_t peer;
	if (engine->prefix_index_loaded == 0u || engine->prefix_index_scratch == 0)
		return;
	mbe_pfx_idx_digest(engine, digest);
	for (peer = 0u; peer < engine->peer_prefix_index_count; peer++)
		mbe_imp_one_peer(engine, digest, peer);
}

static void mbe_fmt_mdl_dft_log(const SparkModelBatchEngine *eng, char *line, size_t cap, size_t used)
{
	if (eng->draft_bridge == 0 || used >= cap)
		return;
	const double w_ms = eng->model_draft_rounds != 0u
		? (double)eng->model_draft_wait_us / (double)eng->model_draft_rounds / 1e3 : 0.0;
	(void)snprintf(line + used, cap - used,
		" model rounds=%" PRIu64 " frames=%" PRIu64 " drafted=%" PRIu64 " kept_drafts=%" PRIu64
		" extended=%" PRIu64 " extension_drafts=%" PRIu64 " extension_kept=%" PRIu64
		" declined=%" PRIu64 " unavailable=%" PRIu64 " backoffs=%" PRIu64 " failed=%" PRIu64
		" abandoned=%" PRIu64 " wait_ms=%.2f",
		(uint64_t)eng->model_draft_rounds, (uint64_t)eng->model_draft_frames,
		(uint64_t)eng->model_draft_tokens, (uint64_t)eng->model_draft_accepted,
		(uint64_t)eng->model_extension_frames, (uint64_t)eng->model_extension_tokens,
		(uint64_t)eng->model_extension_accepted, (uint64_t)eng->model_draft_declined,
		(uint64_t)eng->model_draft_unavailable, (uint64_t)eng->model_draft_backoffs,
		(uint64_t)eng->model_draft_failures, (uint64_t)eng->model_draft_abandoned, w_ms);
}

static void SparkModelBatchLogFrames(SparkModelBatchEngine *engine)
{
	char line[1536];
	size_t used;
	uint32_t bkt;
	engine->frame_logged = engine->verify_lane_count;
	used = (size_t)snprintf(line, sizeof(line),
		"batch_speculation frames=%" PRIu64 " drafted=%" PRIu64 " kept_drafts=%" PRIu64
		" tree_frames=%" PRIu64 " tree_branch_frames=%" PRIu64 " tree_branch_kept=%" PRIu64
		" batch_frames=%" PRIu64 " batch_declined=%" PRIu64 " chain_token_ms=%.1f single_ms=%.1f buckets",
		(uint64_t)engine->verify_lane_count, (uint64_t)engine->draft_token_count,
		(uint64_t)engine->accepted_draft_token_count, (uint64_t)engine->tree_frames,
		(uint64_t)engine->tree_branch_frames, (uint64_t)engine->tree_branch_accepted,
		(uint64_t)engine->batch_verify_frames, (uint64_t)engine->batch_draft_declined,
		SparkSpeculationFrameTokenCost(&engine->frame_model, 2048u) / 1e6,
		SparkSpeculationFrameSingleCost(&engine->frame_model, 2048u) / 1e6);
	for (bkt = 0u; bkt < SPARK_SPECULATION_FRAME_ROW_BUCKETS && used < sizeof(line); bkt++) {
		if (engine->frame_count[bkt] == 0u)
			continue;
		const double t_ms = engine->frame_timed[bkt] != 0u
			? (double)engine->frame_ns[bkt] / (double)engine->frame_timed[bkt] / 1e6 : 0.0;
		used += (size_t)snprintf(line + used, sizeof(line) - used,
			" r%u:n=%" PRIu64 ",rows=%.1f,kept=%.1f,ms=%.1f",
			SparkSpeculationFrameRowBucketLimit(bkt), (uint64_t)engine->frame_count[bkt],
			(double)engine->frame_rows[bkt] / (double)engine->frame_count[bkt],
			(double)engine->frame_kept[bkt] / (double)engine->frame_count[bkt], t_ms);
	}
	mbe_fmt_mdl_dft_log(engine, line, sizeof(line), used);
	fprintf(stderr, "%s\n", line);
}

static void SparkModelBatchPeriodicWork(SparkModelBatchEngine * engine) {
	uint64_t now = SparkMonotonicNs();
	if (engine->peer_prefix_index_count != 0u && now >= engine->peer_prefix_next_import_ns) {
		mbe_imp_peer_pfxs(engine);
		engine->peer_prefix_next_import_ns = now + SPARK_MODEL_BATCH_PEER_PREFIX_INTERVAL_NS;
	}
	if (now >= engine->next_status_ns && (engine->live_request_count == 0u || engine->context_tokens == 0u || now >=
		engine->next_status_ns + 15u * SPARK_MODEL_BATCH_STATUS_INTERVAL_NS)) {
		if (engine->verify_lane_count >= engine->frame_logged + 64u) SparkModelBatchLogFrames(engine);
		(void) SparkModelPipelineClientRequestStatus(engine->pipeline);
		engine->next_status_ns = now + SPARK_MODEL_BATCH_STATUS_INTERVAL_NS;
	}
	if (now >= engine->prefix_index_next_save_ns && engine->prefix_index_dirty != 0u &&
	(engine->live_request_count == 0u || now >= engine->prefix_index_next_save_ns + 6u *
		SPARK_MODEL_BATCH_PREFIX_INDEX_SAVE_INTERVAL_NS)) {
		mbe_save_pfx_idx(engine, now);
		engine->prefix_index_next_save_ns = now + SPARK_MODEL_BATCH_PREFIX_INDEX_SAVE_INTERVAL_NS;
	}
}

static void SparkModelBatchObserveSession(SparkModelBatchEngine * engine) {
	const uint64_t session_fingerprint = SparkModelPipelineClientSessionFingerprint(engine->pipeline);
	SparkStatus status;
	if (engine->observed_control_generation == 0u) engine->observed_control_generation = session_fingerprint;
	if (session_fingerprint == engine->observed_control_generation) return;
	status = mbe_inval_eng_session(engine);
	if (status != SPARK_STATUS_OK) {
		if (engine->failed_status == SPARK_STATUS_OK)
		fprintf(stderr, "batch engine session changed %" PRIu64 " -> %" PRIu64
			" with %u submissions in flight; the engine fails\n",
		(uint64_t) engine->observed_control_generation, (uint64_t) session_fingerprint, engine->
			inflight_submission_count);
		SparkModelBatchSetFailed(engine, status);
		return;
	}
	fprintf(stderr, "batch engine session changed %" PRIu64 " -> %" PRIu64
		"; resident bindings and pipeline transactions invalidated\n",
	(uint64_t) engine->observed_control_generation, (uint64_t) session_fingerprint);
	engine->observed_control_generation = session_fingerprint;
}

static int32_t mbe_try_one_dispatch(SparkModelBatchEngine *eng, uint32_t *misses_io, SparkStatus *err_out)
{
	uint32_t bypass[5];
	uint32_t disp = 0u;
	const uint32_t rot = eng->next_work_kind;
	memcpy(bypass, eng->work_kind_bypass_counts, sizeof(bypass));
	const uint32_t kind = mbe_pick_wk_kind(eng);
	if (kind == 0u)
		return 0;
	const SparkStatus st = SparkModelBatchDispatchKind(eng, kind, &disp);
	if (st == SPARK_STATUS_PENDING) {
		eng->next_work_kind = rot;
		memcpy(eng->work_kind_bypass_counts, bypass, sizeof(bypass));
		eng->decode_held = 1u;
		return 2;
	}
	if (st == SPARK_STATUS_BUSY || st == SPARK_STATUS_IO_ERROR)
		return 0;
	if (st == SPARK_STATUS_NOT_FOUND) {
		(*misses_io)++;
		return 2;
	}
	if (st != SPARK_STATUS_OK) {
		SparkModelBatchSetFailed(eng, st);
		mbe_fail_idle_reqs(eng, st);
		*err_out = st;
		return -1;
	}
	*misses_io = 0u;
	return 1;
}

static SparkStatus mbe_pump_dispatches(SparkModelBatchEngine *eng, uint32_t max_new)
{
	SparkStatus err = SPARK_STATUS_OK;
	uint32_t step = 0u;
	uint32_t misses = 0u;
	while (step < max_new && eng->inflight_submission_count < SparkModelBatchDispatchCapacity(eng) && misses < 3u) {
		const int32_t rc = mbe_try_one_dispatch(eng, &misses, &err);
		if (rc < 0)
			SPARK_RETURN(err);
		if (rc == 0)
			break;
		if (rc == 1)
			step++;
	}
	if (step == max_new && eng->inflight_submission_count < SparkModelBatchDispatchCapacity(eng))
		eng->next_progress_ns = 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelBatchEngineProgress(SparkModelBatchEngine *engine, uint32_t maximum_new_submission_count)
{
	SparkStatus status;
	if (engine == 0 || maximum_new_submission_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	engine->next_progress_ns = 0u;
	engine->decode_held = 0u;
	SparkModelBatchCollectDraft(engine);
	(void)SparkModelPipelineClientRecover(engine->pipeline);
	SparkModelBatchObserveSession(engine);
	status = SparkModelPipelineClientProgress(engine->pipeline, engine->maximum_messages_per_rank);
	if (status != SPARK_STATUS_OK) {
		if (status != SPARK_STATUS_IO_ERROR) {
			SparkModelBatchSetFailed(engine, status);
			mbe_fail_idle_reqs(engine, status);
		}
		SPARK_RETURN(status);
	}
	SparkModelBatchObserveSession(engine);
	if (engine->failed_status != SPARK_STATUS_OK) {
		if (engine->failed_status != SPARK_STATUS_IO_ERROR)
			mbe_fail_idle_reqs(engine, (SparkStatus)engine->failed_status);
		return (SparkStatus)engine->failed_status;
	}
	mbe_sync_ctx_lim(engine);
	mbe_expire_stalled_reqs(engine);
	mbe_sync_fly_kv_pagecnt(engine);
	SparkModelBatchPeriodicWork(engine);
	return mbe_pump_dispatches(engine, maximum_new_submission_count);
}

SparkStatus SparkBatchCloseAdmit(SparkModelBatchEngine * engine) {
	if (engine == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	engine->admission_open = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkBatchReopenAdmit(SparkModelBatchEngine * engine) {
	if (engine == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (engine->failed_status != SPARK_STATUS_OK && engine->failed_status != SPARK_STATUS_IO_ERROR && engine->
		pipeline != 0 &&
	SparkModelPipelineClientSessionFingerprint(engine->pipeline) == engine->failed_session_fingerprint) return ((
		SparkStatus) engine->failed_status);
	engine->admission_open = 1u;
	engine->failed_status = SPARK_STATUS_OK;
	if (engine->pipeline != 0) (void) SparkModelPipelineClientRecover(engine->pipeline);
	return SPARK_STATUS_OK;
}

SparkStatus SparkBatchShutdown(SparkModelBatchEngine *engine)
{
	uint32_t idx;
	if (engine == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	engine->admission_open = 0u;
	for (idx = SparkModelBatchNextLive(engine, 0u); idx < engine->request_capacity;
		idx = SparkModelBatchNextLive(engine, idx + 1u)) {
		SparkModelBatchRequestState *req = &engine->requests[idx];
		if (req->state == SPARK_MODEL_BATCH_REQUEST_FREE)
			continue;
		if (mbe_state_is_fly(req->state) != 0u || req->state == SPARK_MODEL_BATCH_REQUEST_COMPLETING) {
			req->cancel_pending = 1u;
		} else if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE) {
			req->terminal_event_kind = SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED;
			req->terminal_status = SPARK_STATUS_OK;
		} else {
			SparkModelBatchQueueTerminal(engine, req, SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED, SPARK_STATUS_OK);
		}
	}
	return engine->live_request_count == 0u ? SPARK_STATUS_OK : SPARK_STATUS_PENDING;
}

SparkStatus SparkBatchPollFds(const SparkModelBatchEngine * engine,
SparkModelResidentClientPollDescriptor * descriptors, uint32_t descriptor_capacity, uint32_t *
	descriptor_count_out) {
	SparkStatus status;
	uint32_t events = 0u;
	int32_t fd = - 1;
	if (engine == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkModelPipelineClientGetPollDescriptors(engine->pipeline, descriptors, descriptor_capacity,
		descriptor_count_out);
	if (status != SPARK_STATUS_OK || engine->draft_ask_count == 0u || SparkDraftBridgePoll(engine->draft_bridge, &fd,
		&events, 0) == 0u || fd < 0) SPARK_RETURN(status);
	if (*descriptor_count_out >= descriptor_capacity) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(&descriptors[*descriptor_count_out], 0, sizeof (descriptors[0]));
	descriptors[*descriptor_count_out].abi_version = SPARK_MODEL_RESIDENT_CLIENT_ABI_VERSION;
	descriptors[*descriptor_count_out].descriptor_bytes = SPARK_MODEL_RESIDENT_CLIENT_POLL_DESCRIPTOR_BYTES;
	descriptors[*descriptor_count_out].fd = fd;
	descriptors[*descriptor_count_out].events = ((events & SPARK_DRAFT_BRIDGE_POLL_READ) != 0u ?
		SPARK_MODEL_RESIDENT_CLIENT_POLL_READ : 0u) |
	((events & SPARK_DRAFT_BRIDGE_POLL_WRITE) != 0u ? SPARK_MODEL_RESIDENT_CLIENT_POLL_WRITE : 0u);
	(*descriptor_count_out)++;
	return SPARK_STATUS_OK;
}

static void SparkModelBatchCountStates(const SparkModelBatchEngine * engine, SparkModelBatchEngineView * view) {
	uint32_t index;
	for (index = SparkModelBatchNextLive(engine, 0u);
		 index < engine->request_capacity;
		 index = SparkModelBatchNextLive(engine, index + 1u)) {
		if (engine->requests[index].state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL) view->queued_prefill_count++;
		if (engine->requests[index].state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE) view->ready_decode_count++;
	}
}

static void SparkModelBatchCopyMeasurements(const SparkModelBatchEngine * engine, SparkModelBatchEngineView * view)
	{
	memcpy(view->rejected_submission_count_by_status, engine->rejected_submission_count_by_status, sizeof (view->
		rejected_submission_count_by_status));
	view->rejected_lane_count = engine->rejected_lane_count;
	view->prefix_hit_count = engine->prefix_hit_count;
	view->prefix_miss_count = engine->prefix_miss_count;
	view->prefix_hit_token_count = engine->prefix_hit_token_count;
	view->stale_prefix_recompute_count = engine->stale_prefix_recompute_count;
	view->stale_prefix_isolation_count = engine->stale_prefix_isolation_count;
	view->first_token_count = engine->first_token_count;
	view->queue_ns_total = engine->queue_ns_total;
	view->prefill_ns_total = engine->prefill_ns_total;
	view->ttft_ns_total = engine->ttft_ns_total;
	view->ttft_ns_maximum = engine->ttft_ns_maximum;
}

void SparkBatchSeedId(SparkModelBatchEngine * engine, uint64_t next_submission_id) {
	uint64_t floor;
	if (engine == 0 || next_submission_id == 0u) return;
	if (next_submission_id > engine->next_submission_id) engine->next_submission_id = next_submission_id;
	floor = SparkModelPipelineClientSubmissionFloor(engine->pipeline);
	if (engine->next_submission_id < floor) engine->next_submission_id = floor;
}

uint64_t SparkBatchPeekId(const SparkModelBatchEngine * engine) {
	return (engine == 0 ? 0u : engine->next_submission_id);
}

uint64_t SparkBatchSessionFp(const SparkModelBatchEngine * engine) {
	return (engine == 0 ? 1u : SparkModelPipelineClientSessionFingerprint(engine->pipeline));
}

uint32_t SparkBatchRanksReady(const SparkModelBatchEngine * engine) {
	return (engine == 0 ? 0u : SparkModelPipelineClientAllRanksReady(engine->pipeline));
}

SparkStatus SparkBatchGetView(const SparkModelBatchEngine * engine, SparkModelBatchEngineView * view) {
	SparkStatus status;
	uint32_t index;
	if (engine == 0 || view == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(view, 0, sizeof (*view));
	view->abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	view->descriptor_bytes = SPARK_MODEL_BATCH_ENGINE_VIEW_BYTES;
	view->admission_open = engine->admission_open;
	view->request_capacity = engine->request_capacity;
	view->live_request_count = engine->live_request_count;
	view->inflight_submission_count = engine->inflight_submission_count;
	view->inflight_kv_lane_count = 0u;
	for (index = 0u; index < engine->submission_capacity; index++)
	if (engine->submissions[index].active != 0u && engine->submissions[index].work_kind !=
		SPARK_MODEL_SERVING_WORK_KIND_RELEASE)
	view->inflight_kv_lane_count += engine->submissions[index].lane_count;
	view->inflight_kv_page_count = engine->inflight_kv_page_count;
	view->kv_physical_page_capacity = engine->kv_physical_page_capacity;
	view->kv_logical_page_capacity = engine->kv_logical_page_capacity;
	view->failed_status = engine->failed_status;
	view->context_limit = engine->context_tokens;
	view->cache_block_token_count = engine->cache_block_token_count;
	view->submitted_request_count = engine->submitted_request_count;
	view->completed_request_count = engine->completed_request_count;
	view->cancelled_request_count = engine->cancelled_request_count;
	view->emitted_token_count = engine->emitted_token_count;
	SparkModelBatchCopyMeasurements(engine, view);
	SparkModelBatchCountStates(engine, view);
	SparkPrefixIndexWriterSample((SparkPrefixIndexWriter *) & engine->prefix_index_writer, &view->
		prefix_index_save_count, &view->prefix_index_save_failure_count, &view->prefix_index_write_ns_total, &view->
		prefix_index_write_ns_maximum);
	view->prefix_index_export_ns_maximum = engine->prefix_index_export_ns_maximum;
	view->prefix_index_loaded_record_count = engine->prefix_index_loaded_record_count;
	view->prefix_index_refused_count = engine->prefix_index_refused_count;
	view->prefix_index_reimported_record_count = engine->prefix_index_reimported_record_count;
	view->peer_prefix_import_count = engine->peer_prefix_import_count;
	view->peer_prefix_imported_record_count = engine->peer_prefix_imported_record_count;
	view->speculative_verify_lane_count = engine->verify_lane_count;
	view->speculative_draft_token_count = engine->draft_token_count;
	view->speculative_accepted_token_count = engine->accepted_draft_token_count;
	view->speculative_tree_frame_count = engine->tree_frames;
	view->speculative_tree_branch_frame_count = engine->tree_branch_frames;
	view->speculative_tree_branch_accepted_count = engine->tree_branch_accepted;
	status = SparkModelPipelineClientGetView(engine->pipeline, &view->pipeline);
	SPARK_RETURN(status);
}

SparkStatus SparkBatchRankStatus(const SparkModelBatchEngine * engine, uint32_t rank_index,
	SparkModelResidentStatusReport * report) {
	if (engine == 0 || report == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return (SparkModelPipelineClientGetRankStatus(engine->pipeline, rank_index, report));
}

const SparkModelServingAdapterDescriptor * SparkBatchGetAdapter(const SparkModelBatchEngine * engine) {
	return (engine != 0 ? engine->adapter_descriptor : 0);
}

static uint64_t mbe_wk_deadline_ns(const SparkModelBatchEngine * engine) {
	uint64_t deadline, candidate, budget;
	uint32_t index;
	deadline = SparkModelPipelineClientNextProgressNs(engine->pipeline);
	if (deadline != 0u) return (deadline);
	if (engine->failed_status != SPARK_STATUS_OK) return (0u);
	deadline = engine->next_progress_ns;
	for (index = SparkModelBatchNextLive(engine, 0u);
		 index < engine->request_capacity;
		 index = SparkModelBatchNextLive(engine, index + 1u)) {
		const SparkModelBatchRequestState * request = &engine->requests[index];
		if (request->state != SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT && request->state !=
			SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT) continue;
		budget = SparkModelBatchInflightBudget(engine, request);
		candidate = budget < UINT64_MAX - request->inflight_since_ns ? request->inflight_since_ns + budget + 1u :
			UINT64_MAX;
		if (deadline == 0u || candidate < deadline) deadline = candidate;
	}
	return (deadline);
}

uint64_t SparkBatchNextNs(const SparkModelBatchEngine * engine) {
	uint64_t deadline, draft = 0u;
	if (engine == 0) return (0u);
	deadline = mbe_wk_deadline_ns(engine);
	if (engine->draft_ask_count == 0u || SparkDraftBridgePoll(engine->draft_bridge, 0, 0, &draft) == 0u) return (
		deadline);
	if (draft == 0u) draft = 1u;
	return (deadline == 0u || draft < deadline ? draft : deadline);
}
