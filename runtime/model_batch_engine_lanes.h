#pragma once


static uint32_t mbe_is_kv_point(const SparkModelBatchRequestState * request, uint32_t token_count) {
	for (uint32_t point = 0u; point < request->cache_point_count; point++)
	if (request->cache_points[point] == token_count) return (1u);
	return (0u);
}

static uint32_t mbe_pub_keeps_state(const SparkModelBatchEngine * engine,
const SparkModelBatchRequestState * request, uint32_t publish_token_count, uint32_t work_kind) {
	uint32_t checkpoint = engine->adapter_descriptor->cache_checkpoint_token_count;
	if (checkpoint == 0u || publish_token_count % checkpoint == 0u) return (1u);
	return (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL &&
	(publish_token_count == SparkModelBatchPromptCheckpoint(engine, request) || mbe_is_kv_point(request,
		publish_token_count) != 0u) ? 1u : 0u);
}

static uint32_t SparkModelBatchDeferring(const SparkModelBatchRequestState * request) {
	return (request->defer_end > request->computed_prompt_token_count ? 1u : 0u);
}

static uint32_t mbe_has_active_dec(const SparkModelBatchEngine * engine) {
	uint32_t index, state;
	if (engine->decode_barrier_closed != 0u)
	return (0u);
	for (index = 0u; index < engine->request_capacity; index++) {
		state = engine->requests[index].state;
		if (state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE ||
		state == SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT ||
		state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH ||
		state == SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT)
		return (1u);
	}
	return (0u);
}

static uint32_t mbe_effective_pre_rows(const SparkModelBatchEngine * engine, const SparkModelBatchRequestState *
	request) {
	if ((request == 0 || SparkModelBatchDeferring(request) == 0u) &&
	mbe_has_active_dec(engine) != 0u)
	return (engine->max_concurrent_prefill_rows);
	return (engine->max_prefill_rows);
}

static uint32_t SparkModelBatchPrefillSpan(const SparkModelBatchEngine * engine, const SparkModelBatchRequestState
	* request) {
	uint32_t block_remaining, limit, max_rows, remaining, span;
	remaining = request->prompt_token_count - request->computed_prompt_token_count;
	block_remaining = engine->cache_block_token_count -
	(request->computed_prompt_token_count % engine->cache_block_token_count);
	max_rows = mbe_effective_pre_rows(engine, request);
	limit = request->prefill_span_limit != 0u && request->prefill_span_limit < max_rows ? request->prefill_span_limit
		: max_rows;
	span = block_remaining;
	if (limit > block_remaining) span += (limit - block_remaining) / engine->cache_block_token_count * engine->
		cache_block_token_count;
	span = remaining < span ? remaining : span;
	if (engine->adapter_descriptor->cache_checkpoint_token_count != 0u) {
		uint32_t computed = request->computed_prompt_token_count, checkpoint = engine->adapter_descriptor->
			cache_checkpoint_token_count;
		uint32_t prompt_checkpoint = SparkModelBatchPromptCheckpoint(engine, request), next = (computed / checkpoint +
			1u) * checkpoint;
		uint32_t declared = mbe_next_kv_point(request, computed);
		if (prompt_checkpoint > computed && prompt_checkpoint < computed + span) span = prompt_checkpoint - computed;
		if (declared != 0u && declared < computed + span) span = declared - computed;
		if (next < computed + span) span = next - computed;
	}
	if (SparkModelBatchDeferring(request) != 0u && span > request->defer_end - request->computed_prompt_token_count)
	span = request->defer_end - request->computed_prompt_token_count;
	return (span);
}

static uint32_t mbe_canonical_pre_span(const SparkModelBatchEngine * engine, const SparkModelBatchRequestState *
	request) {
	uint32_t span;
	span = SparkModelBatchPrefillSpan(engine, request);
	return (span < engine->max_prefill_rows ? span : engine->max_prefill_rows);
}

static uint32_t mbe_req_ctx_tok_cnt(const SparkModelBatchEngine * engine,
const SparkModelBatchRequestState * request, uint32_t work_kind, uint32_t prefill_count) {
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL)
	return (request->computed_prompt_token_count + (prefill_count != 0u ? prefill_count : mbe_canonical_pre_span(
		engine, request)));
	return (request->prompt_token_count + request->generated_token_count - (work_kind ==
		SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH ? 1u : 0u));
}

typedef struct MbeReadyTally {
	uint32_t unbound_fg;
	uint32_t unbound_bg;
	uint8_t pre_yields;
	uint8_t dec_yields;
} MbeReadyTally;

static void mbe_tally_one_ready(const SparkModelBatchRequestState *req, MbeReadyTally *t, uint32_t queued[5])
{
	const uint32_t fg = SparkModelBatchInteractive(req);
	if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL) {
		if (fg == 0u && t->pre_yields != 0u)
			return;
		if (req->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT)
			queued[SPARK_MODEL_SERVING_WORK_KIND_PREFILL]++;
		else if (fg != 0u)
			t->unbound_fg++;
		else
			t->unbound_bg++;
	} else if (req->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE) {
		if (fg != 0u || t->dec_yields == 0u)
			queued[SPARK_MODEL_SERVING_WORK_KIND_DECODE]++;
	} else if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE) {
		queued[SPARK_MODEL_SERVING_WORK_KIND_RELEASE]++;
	} else if (req->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH) {
		queued[SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH]++;
	}
}

static void mbe_cnt_ready_reqs(SparkModelBatchEngine *eng, uint32_t queued_by_kind[5])
{
	MbeReadyTally t = { 0 };
	uint32_t idx;
	uint32_t bg_room;
	uint32_t ub;
	memset(queued_by_kind, 0, 5u * sizeof(queued_by_kind[0]));
	t.pre_yields = (uint8_t)SparkModelBatchBackgroundYields(eng, SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
	t.dec_yields = (uint8_t)SparkModelBatchBackgroundYields(eng, SPARK_MODEL_SERVING_WORK_KIND_DECODE);
	for (idx = SparkModelBatchNextLive(eng, 0u); idx < eng->request_capacity;
		idx = SparkModelBatchNextLive(eng, idx + 1u))
		mbe_tally_one_ready(&eng->requests[idx], &t, queued_by_kind);
	bg_room = SparkModelBatchBackgroundRoom(eng);
	ub = t.unbound_fg + (t.unbound_bg < bg_room ? t.unbound_bg : bg_room);
	queued_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] +=
		ub < eng->free_resident_slot_count ? ub : eng->free_resident_slot_count;
}

static void mbe_cnt_fly_subs(const SparkModelBatchEngine * engine, uint32_t inflight_by_kind[5]) {
	uint32_t index, kind;
	memset(inflight_by_kind, 0, 5u * sizeof (inflight_by_kind[0]));
	for (index = 0u; index < engine->submission_capacity; index++) {
		kind = engine->submissions[index].work_kind;
		if (engine->submissions[index].active != 0u && engine->submissions[index].submission_id != 0u && kind >=
			SPARK_MODEL_SERVING_WORK_KIND_PREFILL && kind <= SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH)
		inflight_by_kind[kind]++;
	}
}

static uint32_t mbe_req_is_isolated(const SparkModelBatchRequestState * request, uint32_t work_kind) {
	return (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && ((request->prefix_isolated != 0u && mbe_req_has_pfx
		(request) != 0u) ||
	SparkModelBatchDeferring(request) != 0u) ? 1u : 0u);
}

static uint32_t SparkModelBatchDeferHolds(SparkModelBatchEngine * engine, uint32_t slot) {
	const SparkModelBatchRequestState * holder;
	if (engine->deferring_slot == UINT32_MAX) return (0u);
	holder = &engine->requests[engine->deferring_slot];
	if (holder->generation != engine->deferring_generation ||
	(holder->state != SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL && holder->state !=
		SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT)) { engine->deferring_slot = UINT32_MAX;
		return (0u);
	}
	return (slot != engine->deferring_slot ? 1u : 0u);
}

static void SparkModelBatchDecideDefer(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request,
	uint32_t slot) {
	uint32_t remaining, end;
	if (request->defer_decided != 0u || engine->streamed_min_tokens == 0u || SparkModelBatchInteractive(request) ==
		0u) return;
	request->defer_decided = 1u;
	remaining = request->prompt_token_count - request->computed_prompt_token_count;
	if (remaining < engine->streamed_min_tokens) return;
	end = SparkModelBatchPromptCheckpoint(engine, request) != 0u ? SparkModelBatchPromptCheckpoint(engine, request) -
		1u : request->prompt_token_count - 1u;
	if (request->cache_point_count != 0u) {
		uint32_t declared = mbe_next_kv_point(request, request->computed_prompt_token_count);
		if (declared != 0u && declared - 1u < end) end = declared - 1u;
	}
	if (end <= request->computed_prompt_token_count) return;
	request->defer_end = end;
	engine->deferring_slot = slot;
	engine->deferring_generation = request->generation;
	fprintf(stderr, "batch_streamed_prefill request=%" PRIu64
		" positions %u..%u of %u go to the streamed prefill, the rest as waves\n",
	(uint64_t) request->request_id, request->computed_prompt_token_count, request->defer_end, request->
		prompt_token_count);
}

static uint32_t SparkModelBatchLogprobStride(const SparkModelBatchEngine * engine, uint32_t selected) {
	uint32_t lane, stride = 0u;
	for (lane = 0u; lane < selected; lane++)
	if (engine->requests[engine->scratch_request_slots[lane]].sampling.logprobs > stride)
	stride = engine->requests[engine->scratch_request_slots[lane]].sampling.logprobs;
	return (stride);
}

static uint32_t mbe_needs_single_step(const SparkModelBatchEngine * engine, uint32_t selected) {
	uint32_t lane;
	for (lane = 0u; lane < selected; lane++)
	if (engine->requests[engine->scratch_request_slots[lane]].sampling.logprobs != 0u) return (1u);
	return (0u);
}

typedef struct MbeSelPass {
	SparkModelBatchCacheDemand *demand;
	uint32_t state;
	uint32_t work_kind;
	uint32_t lane_limit;
	uint32_t selection;
	uint32_t interactive;
	uint32_t max_pri;
	uint32_t *span_budget;
} MbeSelPass;

static uint32_t mbe_sel_matches_tier(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	const MbeSelPass *p)
{
	const uint32_t aged = req->scheduling_bypass_count >= eng->submission_capacity ? 1u : 0u;
	if (p->selection == SPARK_MODEL_BATCH_SELECT_AGED)
		return aged;
	if (p->selection == SPARK_MODEL_BATCH_SELECT_PRIORITY)
		return (aged == 0u && req->priority == p->max_pri) ? 1u : 0u;
	return (aged == 0u && req->priority != p->max_pri) ? 1u : 0u;
}

static uint32_t mbe_sel_held_by_timer(SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	uint32_t slot, uint64_t now_ns)
{
	if (SparkModelBatchDeferHolds(eng, slot) != 0u) {
		if (now_ns != 0u && (eng->next_progress_ns == 0u || eng->next_progress_ns > now_ns + SPARK_MODEL_BATCH_DEFER_POLL_NS))
			eng->next_progress_ns = now_ns + SPARK_MODEL_BATCH_DEFER_POLL_NS;
		return 1u;
	}
	if (req->busy_retry_not_before_ns != 0u && now_ns != 0u && now_ns < req->busy_retry_not_before_ns) {
		if (eng->next_progress_ns == 0u || req->busy_retry_not_before_ns < eng->next_progress_ns)
			eng->next_progress_ns = req->busy_retry_not_before_ns;
		return 1u;
	}
	return 0u;
}

static uint32_t mbe_sel_fits_budgets(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	const MbeSelPass *p, uint32_t selected, uint32_t stride)
{
	const uint32_t next_stride = req->sampling.logprobs > stride ? req->sampling.logprobs : stride;
	if (selected != 0u && mbe_req_is_isolated(req, p->work_kind) != 0u)
		return 0u;
	if ((uint64_t)(selected + 1u) * next_stride > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES)
		return 0u;
	if (p->span_budget == 0)
		return 1u;
	const uint32_t span = mbe_canonical_pre_span(eng, req);
	if (span > *p->span_budget)
		return 0u;
	if (selected != 0u && eng->active_prefill_budget - *p->span_budget + span > eng->max_shared_prefill_rows)
		return 0u;
	return 1u;
}

static uint32_t mbe_sel_admit_slot(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	const MbeSelPass *p)
{
	const uint32_t was_bound = req->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ? 1u : 0u;
	if (p->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && mbe_bind_res_slot(eng, req) == 0u)
		return 0u;
	if (p->demand != 0) {
		const uint32_t ctx = mbe_req_ctx_tok_cnt(eng, req, p->work_kind, 0u);
		if (mbe_kv_dmd_try_add(eng, p->demand, req, ctx, eng->kv_physical_page_capacity) == 0u) {
			if (was_bound == 0u)
				mbe_rel_res_slot(eng, req);
			return 0u;
		}
	}
	return 1u;
}

static uint32_t mbe_sel_prep_pre(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	const MbeSelPass *p, uint32_t slot, uint32_t sel)
{
	if (p->work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL)
		return 1u;
	mbe_sync_queued_pfx(eng, req);
	if (req->state != p->state)
		return 0u;
	if (sel == 0u)
		SparkModelBatchDecideDefer(eng, req, slot);
	return 1u;
}

static uint32_t mbe_sel_try_one(SparkModelBatchEngine *eng, const MbeSelPass *p, uint32_t slot,
	uint64_t now_ns, uint32_t *sel_io)
{
	SparkModelBatchRequestState *req = &eng->requests[slot];
	const uint32_t stride = SparkModelBatchLogprobStride(eng, *sel_io);
	if (req->state != p->state || SparkModelBatchInteractive(req) != p->interactive)
		return 1u;
	if (mbe_sel_held_by_timer(eng, req, slot, now_ns) != 0u || mbe_sel_matches_tier(eng, req, p) == 0u)
		return 1u;
	if (*sel_io != 0u && mbe_req_is_isolated(&eng->requests[eng->scratch_request_slots[0]], p->work_kind) != 0u)
		return 0u;
	if (mbe_sel_prep_pre(eng, req, p, slot, *sel_io) == 0u)
		return 1u;
	if (mbe_sel_fits_budgets(eng, req, p, *sel_io, stride) == 0u || mbe_sel_admit_slot(eng, req, p) == 0u)
		return 1u;
	eng->scratch_request_slots[(*sel_io)++] = slot;
	if (p->span_budget != 0) {
		*p->span_budget -= mbe_canonical_pre_span(eng, req);
		if (*p->span_budget == 0u)
			return 0u;
	}
	return 1u;
}

static uint32_t mbe_select_pass_impl(SparkModelBatchEngine *eng, const MbeSelPass *p, uint32_t selected)
{
	const uint64_t now_ns = SparkMonotonicNs();
	uint32_t i;
	for (i = 0u; i < eng->scratch_request_order_count && selected < p->lane_limit; i++) {
		if (mbe_sel_try_one(eng, p, eng->scratch_request_order[i], now_ns, &selected) == 0u)
			break;
	}
	return selected;
}

static void mbe_update_req_ages(SparkModelBatchEngine * engine, uint32_t state, uint32_t selected) {
	uint32_t index, lane;
	for (index = SparkModelBatchNextLive(engine, 0u);
		 index < engine->request_capacity;
		 index = SparkModelBatchNextLive(engine, index + 1u))
	if (engine->requests[index].state == state && engine->requests[index].scheduling_bypass_count != UINT32_MAX)
		engine->requests[index].scheduling_bypass_count++;
	for (lane = 0u;
		 lane < selected;
		 lane++) engine->requests[engine->scratch_request_slots[lane]].scheduling_bypass_count = 0u;
		
}

static void SparkModelBatchOrderRequests(SparkModelBatchEngine * engine, uint32_t state) {
	uint32_t pass, slot, end, count = 0u, out_of_order = 0u;
	uint64_t prev_key = 0u;
	for (pass = 0u; pass < 2u; pass++) {
		end = pass == 0u ? engine->request_capacity : engine->next_request_scan;
		for (slot = SparkModelBatchNextLive(engine, pass == 0u ? engine->next_request_scan : 0u);
			 slot < end;
			 slot = SparkModelBatchNextLive(engine, slot + 1u)) {
			uint64_t key;
			if (engine->requests[slot].state != state) continue;
			key = SparkModelBatchDeadlineKey(&engine->requests[slot]);
			if (count != 0u && key < prev_key) out_of_order = 1u;
			prev_key = key;
			engine->scratch_request_order[count++] = slot;
		}
	}
	if (out_of_order != 0u)
	SpBatchOrderSort(engine, engine->scratch_request_order, count);
	engine->scratch_request_order_count = count;
}

static uint32_t mbe_max_tier_pri(const SparkModelBatchEngine *eng, uint32_t state, uint32_t interactive)
{
	uint32_t max_p = 0u;
	uint32_t idx;
	for (idx = SparkModelBatchNextLive(eng, 0u); idx < eng->request_capacity;
		idx = SparkModelBatchNextLive(eng, idx + 1u)) {
		const SparkModelBatchRequestState *r = &eng->requests[idx];
		if (r->state == state && SparkModelBatchInteractive(r) == interactive) {
			if (r->scheduling_bypass_count < eng->submission_capacity && r->priority > max_p)
				max_p = r->priority;
		}
	}
	return max_p;
}

static uint32_t mbe_select_cls_impl(SparkModelBatchEngine *eng, MbeSelPass *p, uint32_t selected)
{
	p->max_pri = mbe_max_tier_pri(eng, p->state, p->interactive);
	p->selection = SPARK_MODEL_BATCH_SELECT_AGED;
	selected = mbe_select_pass_impl(eng, p, selected);
	p->selection = SPARK_MODEL_BATCH_SELECT_PRIORITY;
	selected = mbe_select_pass_impl(eng, p, selected);
	p->selection = SPARK_MODEL_BATCH_SELECT_FILL;
	return mbe_select_pass_impl(eng, p, selected);
}

#define SparkModelBatchSelectClass(eng, dmd, st, wk, lim, fg, sel, sb) \
	mbe_select_cls_impl((eng), &(MbeSelPass){(dmd), (st), (wk), (lim), 0u, (fg), 0u, (sb)}, (sel))

static uint32_t SparkModelBatchSelectRequests(SparkModelBatchEngine * engine, uint32_t work_kind) {
	SparkModelBatchCacheDemand cache_demand;
	SparkModelBatchCacheDemand * cache_demand_pointer;
	uint32_t inflight_by_kind[5], lane_limit, maximum_by_kind[5], queued_by_kind[5], selected, state,
		prefill_span_budget;
	state = mbe_state_for_wk(work_kind);
	mbe_cnt_ready_reqs(engine, queued_by_kind);
	mbe_cnt_fly_subs(engine, inflight_by_kind);
	if (queued_by_kind[work_kind] == 0u || engine->inflight_submission_count >= SparkModelBatchDispatchCapacity(
		engine)) return (0u);
	cache_demand_pointer = 0;
	if (work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE && engine->kv_physical_page_capacity != 0u) {
		mbe_begin_kv_dmd(engine);
		if (mbe_build_fly_kv_dmd(engine, &cache_demand) == 0u) return (0u);
		cache_demand_pointer = &cache_demand;
	}
	memset(maximum_by_kind, 0, sizeof (maximum_by_kind));
	maximum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] = mbe_maximum_lane_cnt(engine,
		SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
	maximum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = mbe_maximum_lane_cnt(engine,
		SPARK_MODEL_SERVING_WORK_KIND_DECODE);
	maximum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_RELEASE] = mbe_maximum_lane_cnt(engine,
		SPARK_MODEL_SERVING_WORK_KIND_RELEASE);
	maximum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH] = mbe_maximum_lane_cnt(engine,
		SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH);
	lane_limit = SparkModelBatchSchedulerPlanMixedLaneCount(queued_by_kind, maximum_by_kind, inflight_by_kind,
		work_kind, SparkModelBatchDispatchCapacity(engine));
	prefill_span_budget = mbe_effective_pre_rows(engine, 0);
	engine->active_prefill_budget = prefill_span_budget;
	SparkModelBatchOrderRequests(engine, state);
	selected = SparkModelBatchSelectClass(engine, cache_demand_pointer, state, work_kind, lane_limit, 1u, 0u,
	work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ? &prefill_span_budget : 0);
	if (SparkModelBatchBackgroundYields(engine, work_kind) == 0u)
	selected = SparkModelBatchSelectClass(engine, cache_demand_pointer, state, work_kind, lane_limit, 0u, selected,
	work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ? &prefill_span_budget : 0);
	engine->selection_pending = 1u;
	engine->selection_state = state;
	engine->selection_count = selected;
	engine->selected_kv_page_count = cache_demand_pointer != 0 ? cache_demand.page_count : engine->
		inflight_kv_page_count;
	return (selected);
}

static void SparkModelBatchCommitSelection(SparkModelBatchEngine * engine) {
	if (engine->selection_pending == 0u) return;
	engine->selection_pending = 0u;
	mbe_update_req_ages(engine, engine->selection_state, engine->selection_count);
	if (engine->selection_count != 0u) engine->next_request_scan = (engine->scratch_request_slots[engine->
		selection_count - 1u] + 1u) % engine->request_capacity;
}

static uint32_t mbe_assign_pre_cnts(SparkModelBatchEngine * engine, uint32_t lane_count) {
	uint32_t lane, total;
	total = 0u;
	for (lane = 0u; lane < lane_count; lane++) {
		engine->scratch_prefill_counts[lane] = mbe_canonical_pre_span(engine, &engine->requests[engine->
			scratch_request_slots[lane]]);
		total += engine->scratch_prefill_counts[lane];
	}
	return (total);
}

static void SparkModelBatchInitializeSubmission(SparkModelBatchEngine * engine, SparkModelServingSubmission *
	submission, uint32_t work_kind, uint32_t lane_count) {
	memset(submission, 0, sizeof (*submission));
	submission->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission->descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission->work_kind = work_kind;
	submission->submission_id = engine->next_submission_id;
	submission->request_id = engine->next_submission_id;
	submission->sequence_id = engine->next_submission_id;
	submission->control_generation = SparkModelPipelineClientControlGeneration(engine->pipeline);
	submission->transaction_id = engine->next_submission_id;
	submission->dispatch_generation = engine->next_submission_id;
	submission->request_generation = 1u;
	submission->step_generation = engine->next_submission_id;
	submission->residency.word0 = engine->next_submission_id;
	submission->residency.word1 = engine->next_submission_id ^ UINT64_C(0x535041524b504950);
	submission->residency.generation = engine->next_submission_id;
	submission->residency.owner = 1u;
	submission->active_sequence_count = lane_count;
	submission->lane_count = lane_count;
	submission->lanes = engine->scratch_lanes;
	engine->scratch_block_identity_count = 0u;
	submission->tokens_per_sequence = work_kind >= SPARK_MODEL_SERVING_WORK_KIND_RELEASE ? 0u : 1u;
}

typedef struct MbeDigestSpan {
	uint32_t position;
	uint32_t first;
	uint32_t end;
	const uint32_t *tokens;
	const uint32_t *drafts;
} MbeDigestSpan;

static void mbe_digest_frame_impl(SparkSha256Context *ctx, const MbeDigestSpan *sp)
{
	uint32_t first = sp->first;
	if (first <= sp->position && first < sp->end) {
		const uint32_t cend = sp->end < sp->position + 1u ? sp->end : sp->position + 1u;
		SparkModelBatchDigestTokens(ctx, &sp->tokens[first], cend - first);
		first = cend;
	}
	if (first < sp->end)
		SparkModelBatchDigestTokens(ctx, &sp->drafts[first - sp->position - 1u], sp->end - first);
}

#define SparkModelBatchDigestFrame(ctx, tok, pos, dft, f, e) \
	mbe_digest_frame_impl((ctx), &(MbeDigestSpan){(pos), (f), (e), (tok), (dft)})

static void SparkModelBatchVerifyIdentities(SparkModelBatchEngine * engine,
const SparkModelBatchRequestState * request, uint32_t request_slot, SparkModelServingLane * lane) {
	SparkSha256Context context = request->cache_published_digest_context;
	const uint32_t * tokens = SparkModelBatchRequestTokens(engine, request_slot);
	const uint32_t block = engine->cache_block_token_count, position = (uint32_t) lane->sequence_position;
	const uint32_t trunk_end = request->draft_tree != 0u ? position + 1u + request->draft_trunk_rows : lane->
		context_token_count;
	uint32_t digested = request->cache_published_token_count, boundary;
	for (boundary = (position / block + 1u) * block;
		 boundary <= lane->context_token_count;
		 boundary += block) {
		const uint32_t end = boundary < trunk_end ? boundary : trunk_end;
		if (end > digested) {
			SparkModelBatchDigestFrame(&context, tokens, position, request->draft_tokens, digested, end);
			digested = end;
		}
		if (boundary > trunk_end) SparkModelBatchDigestTokens(&context, &boundary, 1u);
		if (engine->scratch_block_identity_count >= mbe_eff_id_cap(engine)) {
			SparkModelBatchSetFailed(engine, SPARK_STATUS_CAPACITY_EXCEEDED);
			return;
		}
		SparkModelBatchFinalizeIdentity(&context, &engine->scratch_block_identities[engine->scratch_block_identity_count
			++]);
		lane->cache_block_identity_count++;
	}
}

static uint32_t SparkModelBatchStateTarget(const SparkModelBatchEngine * engine,
const SparkModelBatchRequestState * request, uint32_t context_token_count, uint32_t work_kind) {
	uint32_t checkpoint = engine->adapter_descriptor->cache_checkpoint_token_count, target = request->
		prompt_token_count, next, prompt;
	if (work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL || context_token_count >= target) return (
		context_token_count);
	if (checkpoint != 0u) {
		next = (context_token_count + checkpoint - 1u) / checkpoint * checkpoint;
		target = next < target ? next : target;
	}
	prompt = SparkModelBatchPromptCheckpoint(engine, request);
	if (prompt >= context_token_count && prompt < target) target = prompt;
	next = context_token_count != 0u ? mbe_next_kv_point(request, context_token_count - 1u) : mbe_next_kv_point(
		request, 0u);
	if (next != 0u && next < target) target = next;
	return (target);
}

typedef struct MbeLaneInit {
	uint32_t slot;
	uint64_t seq_pos;
	uint32_t ctx_toks;
	uint32_t input_tok;
	uint32_t flags;
	uint32_t work_kind;
} MbeLaneInit;

static uint32_t mbe_lane_should_pub(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	uint32_t ctx_toks, uint32_t wk)
{
	if (wk == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH || ctx_toks % eng->cache_block_token_count == 0u)
		return 1u;
	if (wk == SPARK_MODEL_SERVING_WORK_KIND_PREFILL) {
		if (ctx_toks == req->prompt_token_count || ctx_toks == (uint32_t)SparkModelBatchPromptCheckpoint(eng, req))
			return 1u;
		if (mbe_is_kv_point(req, ctx_toks) != 0u || ctx_toks == req->defer_end)
			return 1u;
	}
	return (wk == SPARK_MODEL_SERVING_WORK_KIND_DECODE &&
		req->generated_token_count + 1u == req->output_token_budget) ? 1u : 0u;
}

static void mbe_lane_emit_pub(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	SparkModelServingLane *lane, const MbeLaneInit *in)
{
	const uint32_t blk = eng->cache_block_token_count;
	const uint32_t pub_cnt = in->ctx_toks;
	SparkSha256Context pctx = req->cache_published_digest_context;
	const uint32_t *toks = SparkModelBatchRequestTokens(eng, in->slot);
	uint32_t dig = req->cache_published_token_count;
	uint32_t bnd;
	for (bnd = ((uint32_t)in->seq_pos / blk + 1u) * blk; bnd < pub_cnt; bnd += blk) {
		SparkModelBatchDigestTokens(&pctx, &toks[dig], bnd - dig);
		dig = bnd;
		if (eng->scratch_block_identity_count >= mbe_eff_id_cap(eng)) {
			SparkModelBatchSetFailed(eng, SPARK_STATUS_CAPACITY_EXCEEDED);
			return;
		}
		SparkModelBatchFinalizeIdentity(&pctx, &eng->scratch_block_identities[eng->scratch_block_identity_count++]);
		lane->cache_block_identity_count++;
	}
	SparkModelBatchDigestTokens(&pctx, &toks[dig], pub_cnt - dig);
	lane->flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH;
	if (mbe_pub_keeps_state(eng, req, pub_cnt, in->work_kind) == 0u ||
		(in->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && in->seq_pos < req->defer_end)) {
		lane->flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS;
		if (in->work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL)
			lane->flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED;
	}
	lane->cache_publish_token_count = pub_cnt;
	SparkModelBatchFinalizeIdentity(&pctx, &lane->cache_publish_identity);
}

static void mbe_init_lane_impl(SparkModelBatchEngine *eng, SparkModelServingLane *lane, const MbeLaneInit *in)
{
	SparkModelBatchRequestState *req = &eng->requests[in->slot];
	memset(lane, 0, sizeof(*lane));
	lane->request_id = req->request_id;
	lane->request_generation = req->generation;
	lane->step_generation = eng->next_submission_id;
	lane->sequence_id = req->sequence_id;
	lane->sequence_position = in->seq_pos;
	lane->resident_sequence_slot = req->resident_sequence_slot;
	lane->context_token_count = in->ctx_toks;
	lane->state_target_token_count = SparkModelBatchStateTarget(eng, req, in->ctx_toks, in->work_kind);
	lane->input_token_id = in->input_tok;
	lane->flags = in->flags;
	lane->cache_block_identity_first = eng->scratch_block_identity_count;
	if (SparkModelServingWorkKindUsesRows(in->work_kind) != 0u)
		lane->sampling = req->sampling;
	if (in->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE)
		return;
	if (mbe_req_has_pfx(req) != 0u) {
		lane->flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX;
		lane->cache_prefix_token_count = req->cache_prefix_token_count;
		lane->cache_prefix_identity = req->cache_prefix_identity;
	}
	if (in->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE &&
		(in->ctx_toks > in->seq_pos + 1u || eng->building_verify_frame != 0u)) {
		SparkModelBatchVerifyIdentities(eng, req, in->slot, lane);
		return;
	}
	if (in->ctx_toks > req->cache_published_token_count &&
		mbe_lane_should_pub(eng, req, in->ctx_toks, in->work_kind) != 0u)
		mbe_lane_emit_pub(eng, req, lane, in);
}

#define SparkModelBatchInitializeLane(eng, ln, sl, sp, ctx, tok, fl, wk) \
	mbe_init_lane_impl((eng), (ln), &(MbeLaneInit){(sl), (sp), (ctx), (tok), (fl), (wk)})

static void mbe_build_pre_rows(SparkModelBatchEngine * engine, SparkModelServingSubmission * submission, uint32_t
	lane_count) {
	uint32_t lane, row, source, slot, wave, maximum;
	maximum = 0u;
	for (lane = 0u; lane < lane_count; lane++) {
		SparkModelBatchRequestState * request;
		uint32_t * tokens;
		slot = engine->scratch_request_slots[lane];
		request = &engine->requests[slot];
		tokens = SparkModelBatchRequestTokens(engine, slot);
		SparkModelBatchInitializeLane(engine, &engine->scratch_lanes[lane], slot, request->computed_prompt_token_count,
			request->computed_prompt_token_count + engine->scratch_prefill_counts[lane], tokens[request->
			computed_prompt_token_count], request->computed_prompt_token_count + engine->scratch_prefill_counts[lane] ==
			request->prompt_token_count ? SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN : 0u,
			SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
		if (engine->scratch_prefill_counts[lane] > maximum) maximum = engine->scratch_prefill_counts[lane];
	}
	row = 0u;
	for (lane = 0u; lane < lane_count; lane++)
	for (wave = 0u;
	wave < engine->scratch_prefill_counts[lane];
	wave++) {
		SparkModelBatchRequestState * request;
		uint32_t * tokens;
		slot = engine->scratch_request_slots[lane];
		request = &engine->requests[slot];
		tokens = SparkModelBatchRequestTokens(engine, slot);
		source = request->computed_prompt_token_count + wave;
		engine->scratch_token_ids[row] = tokens[source];
		engine->scratch_row_lane_indices[row] = lane;
		engine->scratch_row_positions[row] = source;
		engine->scratch_row_sequence_ids[row] = request->sequence_id;
		row++;
	}
	submission->row_count = row;
	submission->token_count = row;
	submission->new_token_count = row;
}

typedef struct SparkModelBatchPlan {
	uint32_t lanes, draftable_lanes, base_rows, context, allow_model_drafts;
	float base_tokens, base_wait_ns, wave_wait_ns, cost_cap_ns;
}
SparkModelBatchPlan;

typedef struct MbeCostQuery {
	uint32_t rows;
	uint32_t context;
	float token_ns;
	float wait_ns;
} MbeCostQuery;

static float mbe_frame_cost_impl(const SparkModelBatchEngine *eng, const SparkModelBatchPlan *plan,
	const MbeCostQuery *q)
{
	const float cost = SparkSpeculationFrameBatchCost(&eng->frame_model, plan->lanes,
		plan->base_rows + q->rows, q->context);
	return (cost > q->token_ns ? cost : q->token_ns) + q->wait_ns;
}

#define mbe_plan_frame_cost(eng, pl, r, ctx, tns, wns) \
	mbe_frame_cost_impl((eng), (pl), &(MbeCostQuery){(r), (ctx), (tns), (wns)})

static uint32_t mbe_plan_over_cap(const SparkModelBatchEngine * engine, const SparkModelBatchPlan * plan, uint32_t
	rows, uint32_t context) {
	return (plan->cost_cap_ns != 0.0f && SparkSpeculationFrameBatchCost(&engine->frame_model, plan->lanes, plan->
		base_rows + rows, context) > plan->cost_cap_ns ? 1u : 0u);
}

static uint32_t SparkModelBatchPlanLimits(const SparkModelBatchEngine * engine, uint32_t lane_count, uint32_t *
	rows_left, uint32_t * draft_limit) {
	const uint32_t rows = engine->scratch_row_capacity < engine->adapter_descriptor->max_verify_row_count ? engine->
		scratch_row_capacity :
	engine->adapter_descriptor->max_verify_row_count;
	if (rows <= lane_count) return (0u);
	*rows_left = rows - lane_count;
	*draft_limit = SparkModelServingAdapterCompletionTokenCapacity(engine->adapter_descriptor) / lane_count - 1u;
	if (engine->adapter_descriptor->max_speculative_token_count < *draft_limit)
	*draft_limit = engine->adapter_descriptor->max_speculative_token_count;
	return (1u);
}

typedef struct MbeExtArg {
	const SparkModelBatchPlan *plan;
	const uint32_t *tokens;
	uint32_t position;
	uint32_t drafts;
	uint32_t limit;
	float all_accepted;
	float wait_ns;
} MbeExtArg;

static uint32_t mbe_ext_avail_cap(SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	const MbeExtArg *a, uint32_t src_end, uint32_t dist)
{
	const uint32_t s_lim = SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 1u;
	uint32_t avail = a->limit - a->drafts;
	uint32_t i;
	if (s_lim > a->drafts && s_lim - a->drafts < avail)
		avail = s_lim - a->drafts;
	if (SPARK_SPECULATION_FRAME_MAX_DRAFTS - a->drafts < avail)
		avail = SPARK_SPECULATION_FRAME_MAX_DRAFTS - a->drafts;
	for (i = 0u; i < avail; i++) {
		const uint32_t src = src_end + 1u + (i % dist);
		const uint32_t tok = src <= a->position ? a->tokens[src] : req->draft_tokens[src - (a->position + 1u)];
		if (mbe_tok_is_stop(eng, req, tok) != 0u)
			return i;
	}
	return avail;
}

static uint32_t mbe_ext_best_len(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	const MbeExtArg *a, const uint32_t av_mc[2], float *best_gain_out)
{
	const uint32_t ctx = a->position + 1u > a->plan->context ? a->position + 1u : a->plan->context;
	const float tok_ns = SparkSpeculationFrameTokenCost(&eng->frame_model, ctx);
	float cost = mbe_plan_frame_cost(eng, a->plan, a->drafts + 1u, ctx, tok_ns, a->wait_ns);
	float best_rate = cost > 0.0f ? (a->plan->base_tokens + req->draft_expected) / cost : 0.0f;
	float surv = 1.0f;
	float gain = 0.0f;
	uint32_t ext = 0u;
	uint32_t i;
	for (i = 1u; i <= av_mc[0] && mbe_plan_over_cap(eng, a->plan, a->drafts + i + 1u, ctx) == 0u; i++) {
		surv *= 1.0f - SparkSpeculationHazardAt(&eng->frame_model.classes[av_mc[1]],
			&req->draft_hazards[av_mc[1]], SparkSpeculationFrameDepthBucket(i));
		gain += surv;
		cost = mbe_plan_frame_cost(eng, a->plan, a->drafts + i + 1u, ctx, tok_ns, a->wait_ns);
		const float rate = cost > 0.0f
			? (a->plan->base_tokens + req->draft_expected + a->all_accepted * gain) / cost : 0.0f;
		if (rate > best_rate) {
			best_rate = rate;
			*best_gain_out = gain;
			ext = i;
		}
	}
	return ext;
}

static uint32_t mbe_ext_mdl_impl(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req, const MbeExtArg *a)
{
	SparkSpeculationLookupMatch match;
	const uint32_t ctx = a->position + 1u > a->plan->context ? a->position + 1u : a->plan->context;
	const uint32_t sampled = req->sampling.inverse_temperature != 0.0f ? 1u : 0u;
	float best_gain = 0.0f;
	uint32_t av_mc[2];
	uint32_t dist;
	uint32_t ext;
	uint32_t i;
	if (a->drafts >= a->limit || a->drafts >= SPARK_SPECULATION_FRAME_MAX_DRAFTS)
		return 0u;
	if (SparkSpeculationLookupIndexFindTail(&req->lookup, a->tokens, req->draft_tokens, a->drafts,
		SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH, SPARK_MODEL_BATCH_LOOKUP_CANDIDATES, &match) != SPARK_STATUS_OK ||
		match.match_length < SPARK_MODEL_BATCH_MODEL_DRAFT_EXT_MIN_LOOKUP_MATCH)
		return 0u;
	dist = a->position + a->drafts - match.source_end;
	if (dist == 0u)
		return 0u;
	av_mc[0] = mbe_ext_avail_cap(eng, req, a, match.source_end, dist);
	av_mc[1] = SparkSpeculationFrameClass(match.match_length, sampled);
	ext = mbe_ext_best_len(eng, req, a, av_mc, &best_gain);
	if (ext == 0u)
		return 0u;
	for (i = 0u; i < ext; i++) {
		const uint32_t src = match.source_end + 1u + (i % dist);
		req->draft_tokens[a->drafts + i] =
			src <= a->position ? a->tokens[src] : req->draft_tokens[src - (a->position + 1u)];
	}
	req->draft_count = a->drafts + ext;
	req->draft_match = match.match_length;
	req->draft_expected += a->all_accepted * best_gain;
	req->draft_frame_ns = SparkSpeculationFrameCost(&eng->frame_model, a->drafts + ext + 1u, ctx);
	return ext;
}

#define mbe_extend_mdl_dft(eng, pl, req, tok, pos, dft, lim, acc, wns) \
	mbe_ext_mdl_impl((eng), (req), &(MbeExtArg){(pl), (tok), (pos), (dft), (lim), (acc), (wns)})

static uint32_t SparkModelBatchDraftCurrent(const SparkModelBatchEngine * engine, uint32_t slot, uint64_t
	request_id, uint32_t generation, uint32_t position) {
	const SparkModelBatchRequestState * request = &engine->requests[slot];
	return (request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE && request->request_id == request_id && request
		->generation == generation &&
	request->prompt_token_count + request->generated_token_count == position + 1u ? 1u : 0u);
}

static SparkModelBatchDraftAnswer *mbe_find_dft_ans(SparkModelBatchEngine *eng,
	const SparkModelBatchRequestState *req, uint32_t slot, uint32_t position)
{
	uint32_t i;
	for (i = 0u; i < SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; i++) {
		SparkModelBatchDraftAnswer *ans = &eng->draft_answers[i];
		if (ans->held != 0u && ans->slot == slot && ans->position == position) {
			if (ans->request_id == req->request_id && ans->generation == req->generation)
				return ans;
		}
	}
	return 0;
}

static SparkModelBatchDraftAnswer * mbe_claim_dft_ans(SparkModelBatchEngine * engine, uint32_t slot) {
	SparkModelBatchDraftAnswer * chosen = 0;
	uint32_t index, rank, best = 0u;
	for (index = 0u; index < SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; index++) {
		SparkModelBatchDraftAnswer * answer = &engine->draft_answers[index];
		rank = answer->held == 0u ? 3u : answer->slot == slot ? 4u :
		SparkModelBatchDraftCurrent(engine, answer->slot, answer->request_id, answer->generation, answer->position) ==
			0u ? 2u : 1u;
		if (rank > best || (rank == best && answer->collected_ns < chosen->collected_ns)) {
			best = rank;
			chosen = answer;
		}
	}
	return (chosen);
}

static void mbe_rel_dft_ans(SparkModelBatchEngine * engine, uint32_t slot) {
	uint32_t index;
	for (index = 0u; index < SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; index++)
	if (engine->draft_answers[index].slot == slot) engine->draft_answers[index].held = 0u;
}
