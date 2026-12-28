#pragma once

static uint32_t mbe_verify_row_bucket_aligned(uint32_t lane_count, uint32_t total_rows) {
	static const uint16_t buckets[] = { 4u, 6u, 8u, 12u, 16u, 24u, 32u, 48u, 64u };
	uint32_t index;
	if (lane_count >= 4u && total_rows < 2u * lane_count) return (0u);
	for (index = 0u; index < sizeof (buckets) / sizeof (buckets[0]); index++)
	if (buckets[index] == total_rows) return (1u);
	return (0u);
}

static float mbe_estimate_bat_dft_waitns(const SparkModelBatchEngine * engine, uint32_t eligible) {
	if (engine->batch_draft_wait_ns > 0.0f && engine->batch_draft_wait_lanes > 0.0f) {
		float scale = (float) eligible / engine->batch_draft_wait_lanes;
		if (scale < 0.5f) scale = 0.5f;
		else if (scale > 2.0f)
		scale = 2.0f;
		return (engine->batch_draft_wait_ns * scale);
	}
	if (engine->model_draft_rounds != 0u) return ((float) engine->model_draft_wait_us * 1000.0f / (float) engine->
		model_draft_rounds);
	return (0.0f);
}

static void mbe_obs_bat_dft_wait(SparkModelBatchEngine * engine, float wave_wait_ns, uint32_t fetched) {
	if (!(wave_wait_ns > 0.0f) || fetched == 0u) return;
	if (engine->batch_draft_wait_ns == 0.0f) {
		engine->batch_draft_wait_ns = wave_wait_ns;
		engine->batch_draft_wait_lanes = (float) fetched;
		return;
	}
	engine->batch_draft_wait_ns += SPARK_MODEL_BATCH_DRAFT_WAIT_WEIGHT * (wave_wait_ns - engine->batch_draft_wait_ns);
	engine->batch_draft_wait_lanes += SPARK_MODEL_BATCH_DRAFT_WAIT_WEIGHT * ((float) fetched - engine->
		batch_draft_wait_lanes);
}

typedef struct MbeBatPref {
	uint32_t lane_count;
	uint32_t context;
	uint32_t draft_limit;
	uint32_t rows_left;
	uint32_t eligible;
	uint32_t lookup_ready;
	uint32_t open_asks;
	uint32_t lane_depth[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_pos[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint8_t needs_model[SPARK_MODEL_BATCH_VERIFY_LANES];
} MbeBatPref;

typedef struct MbeBatLaneArg {
	uint32_t lane;
	uint32_t slot;
	uint32_t position;
	uint32_t sampled;
	uint32_t limit;
	const uint32_t *tokens;
} MbeBatLaneArg;

typedef struct MbeBatBest {
	float score;
	float rate;
	uint32_t total;
	uint32_t used_model;
	uint8_t valid;
} MbeBatBest;

static void mbe_scan_bat_lane(SparkModelBatchEngine *eng, SparkModelBatchDraftPlanState *st,
	MbeBatPref *bp, uint32_t lane)
{
	const uint32_t slot = eng->scratch_request_slots[lane];
	const SparkModelBatchRequestState *req = &eng->requests[slot];
	const uint32_t *tokens = SparkModelBatchRequestTokens(eng, slot);
	const uint32_t cap = bp->draft_limit < bp->rows_left ? bp->draft_limit : bp->rows_left;
	uint32_t pos = 0u;
	const uint32_t lim = mbe_lane_dft_lim(eng, req, cap, &pos);
	if (lim == 0u || req->generated_token_count < req->model_backoff_until ||
		req->generated_token_count < req->batch_model_backoff_until)
		return;
	if (mbe_has_dft_ask(eng, req, slot, pos) != 0u)
		bp->open_asks = 1u;
	if (!(mbe_base_step_cost(eng, bp->lane_count, pos + 1u > bp->context ? pos + 1u : bp->context) > 0.0f))
		return;
	st->lane_lookup_checked[lane] = 1u;
	st->lane_lookup_found[lane] = (uint8_t)SparkModelBatchLookupFind(req, tokens, &st->lane_lookup[lane], 0, 0, 0u);
	const uint32_t min_m = bp->lane_count >= 8u
		? SPARK_MODEL_BATCH_MODEL_DRAFT_EXT_MIN_LOOKUP_MATCH
		: SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH;
	if (st->lane_lookup_found[lane] != 0u && st->lane_lookup[lane].match_length >= min_m) {
		bp->lookup_ready++;
		return;
	}
	const uint32_t depth = eng->draft_depth < lim ? eng->draft_depth : lim;
	if (depth == 0u)
		return;
	bp->needs_model[lane] = 1u;
	bp->lane_depth[lane] = depth;
	bp->lane_pos[lane] = pos;
	bp->eligible++;
}

static uint32_t mbe_wave_depth_ok(const SparkModelBatchEngine *eng, const MbeBatPref *bp,
	const float st_ww[2], uint32_t depth, float *rg_io)
{
	const uint32_t raw_r = bp->lane_count + bp->eligible * depth;
	const uint32_t rows = raw_r < SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS ? raw_r : SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS;
	const float f_ns = SparkSpeculationFrameBatchCost(&eng->frame_model, bp->lane_count, rows, bp->context);
	const float eff_ns = (f_ns > st_ww[0] ? f_ns : st_ww[0]) + st_ww[1];
	float rate;
	rg_io[0] = SparkSpeculationFrameReach(rg_io[0], 1.0f, eng->model_depth_observed[depth - 1u],
		eng->model_depth_predicted[depth - 1u], SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR);
	rg_io[1] += rg_io[0];
	rate = ((float)bp->lane_count + (float)bp->eligible * rg_io[1]) / eff_ns;
	if (bp->lane_count >= 8u)
		rate = SparkSpeculationFrameScore(rate, eff_ns, st_ww[0], bp->lane_count);
	return (f_ns > 0.0f && rate * st_ww[0] >= SPARK_SPECULATION_FRAME_MARGIN * (float)bp->lane_count) ? 1u : 0u;
}

static uint32_t mbe_bat_wave_worth(const SparkModelBatchEngine *eng, const MbeBatPref *bp)
{
	if (bp->open_asks != 0u || eng->draft_ask_count != 0u || !(eng->batch_draft_wait_ns > 0.0f))
		return 1u;
	const float wwait = mbe_estimate_bat_dft_waitns(eng, bp->eligible);
	const uint32_t dmax = (bp->lane_count >= 8u && eng->draft_depth > 2u) ? 2u : eng->draft_depth;
	float step_ns = mbe_base_step_cost(eng, bp->lane_count, bp->context);
	float rg[2] = { 1.0f, 0.0f };
	uint32_t d;
	if (step_ns == 0.0f)
		step_ns = SparkSpeculationFrameCost(&eng->frame_model, bp->lane_count, bp->context);
	if (!(step_ns > 0.0f))
		return 1u;
	for (d = 1u; d <= dmax; d++) {
		if (mbe_wave_depth_ok(eng, bp, (const float[2]){ step_ns, wwait }, d, rg) != 0u)
			return 1u;
	}
	return 0u;
}

static uint32_t mbe_enqueue_bat_lane(SparkModelBatchEngine *eng, const MbeBatPref *bp, uint32_t lane)
{
	const uint32_t slot = eng->scratch_request_slots[lane];
	const SparkModelBatchRequestState *req = &eng->requests[slot];
	uint32_t ncap;
	if (bp->needs_model[lane] == 0u || mbe_find_dft_ans(eng, req, slot, bp->lane_pos[lane]) != 0)
		return 0u;
	if (mbe_has_dft_ask(eng, req, slot, bp->lane_pos[lane]) != 0u ||
		eng->draft_ask_count >= SPARK_MODEL_BATCH_MODEL_DRAFT_LANES)
		return 0u;
	ncap = eng->tree_capable != 0u ? SPARK_SPECULATION_TREE_FRAME_MAX_ROWS : bp->lane_depth[lane] + 1u;
	SparkModelBatchAskDraft(eng, req, slot, SparkModelBatchRequestTokens(eng, slot),
		bp->lane_pos[lane], bp->lane_depth[lane], ncap);
	return 1u;
}

static uint32_t mbe_issue_bat_asks(SparkModelBatchEngine *eng, const MbeBatPref *bp)
{
	uint32_t lane;
	uint32_t enqueued = 0u;
	uint32_t waiting = 0u;
	SparkDraftBridgeBeginBatch(eng->draft_bridge);
	for (lane = 0u; lane < bp->lane_count; lane++)
		enqueued |= mbe_enqueue_bat_lane(eng, bp, lane);
	(void)SparkDraftBridgeFlushBatch(eng->draft_bridge);
	if (enqueued != 0u)
		SparkModelBatchCollectDraft(eng);
	for (lane = 0u; lane < bp->lane_count; lane++) {
		const uint32_t slot = eng->scratch_request_slots[lane];
		if (bp->needs_model[lane] != 0u && mbe_find_dft_ans(eng, &eng->requests[slot], slot, bp->lane_pos[lane]) == 0)
			waiting = 1u;
	}
	return waiting;
}

static uint32_t mbe_pref_bat_dfts(SparkModelBatchEngine *eng, SparkModelBatchDraftPlanState *st,
	MbeBatPref *bp, uint32_t *allow_model_drafts_out)
{
	uint32_t lane;
	*allow_model_drafts_out = 0u;
	if (eng->draft_bridge == 0 || bp->lane_count > SPARK_MODEL_BATCH_MODEL_DRAFT_LANES)
		return 1u;
	if (eng->draft_depth == 0u || bp->rows_left == 0u)
		return 1u;
	if (bp->lane_count >= 8u && mbe_base_step_cost(eng, bp->lane_count, bp->context) >= 10.0e6f)
		return 1u;
	SparkModelBatchCollectDraft(eng);
	for (lane = 0u; lane < bp->lane_count; lane++)
		mbe_scan_bat_lane(eng, st, bp, lane);
	if (bp->eligible == 0u || (bp->open_asks == 0u && bp->lookup_ready != 0u)) {
		if (bp->open_asks != 0u) {
			eng->decode_awaits_draft = 1u;
			return 0u;
		}
		return 1u;
	}
	if (mbe_bat_wave_worth(eng, bp) == 0u)
		return 1u;
	*allow_model_drafts_out = 1u;
	if (mbe_issue_bat_asks(eng, bp) != 0u) {
		eng->decode_awaits_draft = 1u;
		return 0u;
	}
	return 1u;
}

static uint32_t mbe_lkp_cap_lim(const SparkModelBatchRequestState *req, const SparkSpeculationHazard *ehaz,
	uint32_t mlen, uint32_t limit)
{
	uint32_t cap;
	if (req->draft_proven != 0u)
		cap = SPARK_SPECULATION_FRAME_GROWTH * req->draft_proven;
	else if (ehaz->frames != 0u)
		cap = 2u * mlen > 16u ? 2u * mlen : 16u;
	else
		cap = mlen >= SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH ? 16u : 4u;
	return cap < limit ? cap : limit;
}

static void mbe_prep_lkp_lane(SparkModelBatchEngine *eng, SparkModelBatchDraftPlanState *st,
	SparkModelBatchRequestState *req, const SparkSpeculationLookupMatch *match, const MbeBatLaneArg *la)
{
	const uint32_t dist = la->position - match->source_end;
	const uint32_t fcls = SparkSpeculationFrameClass(match->match_length, la->sampled);
	const SparkSpeculationHazard *ehaz = SparkSpeculationFrameClassHazard(&eng->frame_model, fcls,
		match->match_length >= 8u ? 1u : 0u);
	const SparkSpeculationHazard *rhaz = &req->draft_hazards[fcls];
	uint32_t limit = la->limit;
	uint32_t idx;
	uint32_t bkt;
	if (dist == 0u)
		return;
	for (idx = 0u; idx < limit; idx++) {
		if (mbe_tok_is_stop(eng, req, la->tokens[match->source_end + 1u + (idx % dist)]) != 0u) {
			limit = idx;
			break;
		}
	}
	limit = mbe_lkp_cap_lim(req, ehaz, match->match_length, limit);
	if (limit == 0u)
		return;
	const uint32_t fresh = (rhaz->frames == 0u && (match->match_length >= 8u || ehaz->frames < 4u) &&
		SparkSpeculationHazardAt(ehaz, rhaz, 0u) > SPARK_SPECULATION_FRAME_HAZARD_PRIOR) ? 1u : 0u;
	if (fresh != 0u && limit > 4u)
		limit = 4u;
	for (bkt = 0u; bkt < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS; bkt++)
		st->lane_hazard[la->lane][bkt] = SparkSpeculationHazardAt(fresh != 0u ? 0 : ehaz, rhaz, bkt);
	st->lane_kind[la->lane] = 1u;
	st->lane_cap[la->lane] = limit;
	st->lane_source_end[la->lane] = match->source_end;
	st->lane_distance[la->lane] = dist;
	st->lane_match[la->lane] = match->match_length;
	st->lane_class[la->lane] = fcls;
	st->next_survival[la->lane] = 1.0f - st->lane_hazard[la->lane][0];
}

static uint32_t mbe_ans_first_child(const SparkModelBatchDraftAnswer *ans, uint32_t parent, uint32_t depth)
{
	uint32_t child;
	for (child = parent + 1u; child < ans->node_count; child++) {
		if (ans->nodes[child].parent_index == parent && ans->nodes[child].depth == depth)
			return child;
	}
	return ans->node_count;
}

static void mbe_prep_mdl_tail(SparkModelBatchEngine *eng, SparkModelBatchDraftPlanState *st,
	SparkModelBatchRequestState *req, const MbeBatLaneArg *la, uint32_t mcnt)
{
	SparkSpeculationLookupMatch match;
	uint32_t ext_lim = la->limit - mcnt;
	uint32_t idx;
	uint32_t bkt;
	if (mcnt >= la->limit)
		return;
	if (SparkSpeculationLookupIndexFindTail(&req->lookup, la->tokens, st->model_tokens[la->lane], mcnt,
		SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH, SPARK_MODEL_BATCH_LOOKUP_CANDIDATES, &match) != SPARK_STATUS_OK ||
		match.match_length < SPARK_MODEL_BATCH_MODEL_DRAFT_EXT_MIN_LOOKUP_MATCH)
		return;
	const uint32_t ext_dist = la->position + mcnt - match.source_end;
	if (ext_dist == 0u)
		return;
	const uint32_t ext_cls = SparkSpeculationFrameClass(match.match_length, la->sampled);
	for (idx = 0u; idx < ext_lim; idx++) {
		const uint32_t src = match.source_end + 1u + (idx % ext_dist);
		const uint32_t tok = src <= la->position ? la->tokens[src] : st->model_tokens[la->lane][src - (la->position + 1u)];
		if (mbe_tok_is_stop(eng, req, tok) != 0u) {
			ext_lim = idx;
			break;
		}
	}
	if (ext_lim == 0u)
		return;
	for (bkt = 0u; bkt < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS; bkt++) {
		st->lane_hazard[la->lane][bkt] = SparkSpeculationHazardAt(
			&eng->frame_model.classes[ext_cls], &req->draft_hazards[ext_cls], bkt);
	}
	st->lane_source_end[la->lane] = match.source_end;
	st->lane_distance[la->lane] = ext_dist;
	st->lane_match[la->lane] = match.match_length;
	st->lane_cap[la->lane] = mcnt + ext_lim;
}

static void mbe_prep_mdl_lane(SparkModelBatchEngine *eng, SparkModelBatchDraftPlanState *st,
	SparkModelBatchRequestState *req, const MbeBatLaneArg *la)
{
	const SparkModelBatchDraftAnswer *ans = mbe_find_dft_ans(eng, req, la->slot, la->position);
	const uint32_t depth = eng->draft_depth < la->limit ? eng->draft_depth : la->limit;
	uint32_t node = 0u;
	uint32_t mcnt = 0u;
	uint32_t idx;
	float path = 1.0f;
	float reach = 1.0f;
	if (ans == 0 || ans->usable == 0u || depth == 0u)
		return;
	st->lane_model[la->lane] = 1u;
	st->fetched_model++;
	req->trace_draft_wait_ns = ans->wait_ns;
	if (ans->wait_ns > st->wave_wait_ns)
		st->wave_wait_ns = ans->wait_ns;
	for (idx = 1u; idx <= depth; idx++) {
		const uint32_t child = mbe_ans_first_child(ans, node, idx);
		if (child >= ans->node_count || !(ans->nodes[child].score >= eng->draft_min_confidence) ||
			mbe_tok_is_stop(eng, req, ans->nodes[child].token_id) != 0u)
			break;
		node = child;
		path *= ans->nodes[child].score < 1.0f ? ans->nodes[child].score : 1.0f;
		reach = SparkSpeculationFrameReach(reach, path, eng->model_depth_observed[idx - 1u],
			eng->model_depth_predicted[idx - 1u], SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR);
		st->model_tokens[la->lane][mcnt] = ans->nodes[child].token_id;
		st->model_path[la->lane][mcnt] = path;
		st->model_survival[la->lane][mcnt] = reach;
		mcnt++;
	}
	if (mcnt == 0u)
		return;
	st->lane_kind[la->lane] = 2u;
	st->lane_model_rows[la->lane] = mcnt;
	st->lane_cap[la->lane] = mcnt;
	st->lane_class[la->lane] = SparkSpeculationFrameModelClass(la->sampled);
	st->next_survival[la->lane] = st->model_survival[la->lane][0];
	mbe_prep_mdl_tail(eng, st, req, la, mcnt);
}

static void mbe_commit_lkp_lane(SparkModelBatchRequestState *req, const SparkModelBatchDraftPlanState *st,
	const uint32_t *tokens_ptr, uint32_t lane, float frame_ns)
{
	const uint32_t count = st->best_alloc[lane];
	uint32_t idx;
	for (idx = 0u; idx < count; idx++)
		req->draft_tokens[idx] = tokens_ptr[st->lane_source_end[lane] + 1u + (idx % st->lane_distance[lane])];
	req->draft_count = count;
	req->model_draft_rows = 0u;
	req->draft_class = st->lane_class[lane];
	req->draft_source_end = st->lane_source_end[lane];
	req->draft_match = st->lane_match[lane];
	req->draft_expected = 1.0f + st->best_lane_expected[lane];
	req->draft_frame_ns = frame_ns;
}

static void mbe_commit_mdl_lane(SparkModelBatchRequestState *req, const SparkModelBatchDraftPlanState *st,
	const uint32_t *tokens_ptr, uint32_t lane, float frame_ns)
{
	const uint32_t count = st->best_alloc[lane];
	const uint32_t m = count < st->lane_model_rows[lane] ? count : st->lane_model_rows[lane];
	uint32_t idx;
	for (idx = 0u; idx < m; idx++) {
		req->draft_tokens[idx] = st->model_tokens[lane][idx];
		req->draft_path[idx] = st->model_path[lane][idx];
	}
	for (idx = m; idx < count; idx++) {
		const uint32_t src = st->lane_source_end[lane] + 1u + ((idx - m) % st->lane_distance[lane]);
		req->draft_tokens[idx] = src <= st->lane_position[lane]
			? tokens_ptr[src] : st->model_tokens[lane][src - (st->lane_position[lane] + 1u)];
	}
	req->draft_count = count;
	req->model_draft_rows = m;
	req->draft_class = st->lane_class[lane];
	req->draft_source_end = st->lane_position[lane];
	req->draft_match = count > m ? st->lane_match[lane] : 0u;
	req->draft_expected = 1.0f + st->best_lane_expected[lane];
	req->draft_frame_ns = frame_ns;
	req->batch_model_backoff_tokens = 0u;
	if (st->wave_wait_ns > 0.0f)
		req->model_wait_ns = st->wave_wait_ns;
}

static uint32_t mbe_commit_bat_dfts(SparkModelBatchEngine *eng, const SparkModelBatchDraftPlanState *st,
	uint32_t lane_count, uint32_t best_used_model, float frame_ns)
{
	uint32_t lane;
	uint32_t stride = 1u;
	for (lane = 0u; lane < lane_count; lane++) {
		const uint32_t count = st->best_alloc[lane];
		const uint32_t slot = eng->scratch_request_slots[lane];
		SparkModelBatchRequestState *req = &eng->requests[slot];
		const uint32_t *tokens_ptr = SparkModelBatchRequestTokens(eng, slot);
		eng->scratch_prefill_counts[lane] = count;
		if (count == 0u) {
			if (best_used_model == 0u && st->lane_model[lane] != 0u && st->wave_wait_ns > 0.0f)
				mbe_mdl_bat_backoff(eng, req);
			continue;
		}
		if (st->lane_kind[lane] == 1u)
			mbe_commit_lkp_lane(req, st, tokens_ptr, lane, frame_ns);
		else
			mbe_commit_mdl_lane(req, st, tokens_ptr, lane, frame_ns);
		if (count + 1u > stride)
			stride = count + 1u;
	}
	eng->batch_verify_frames++;
	return stride;
}

static uint32_t mbe_bat_lane_beats(const SparkModelBatchDraftPlanState *st, const uint32_t ln_best_cnt[3],
	float raw_cost, float best_s)
{
	const uint32_t lane = ln_best_cnt[0];
	const uint32_t best = ln_best_cnt[1];
	if (st->alloc[lane] >= st->lane_cap[lane] || !(st->next_survival[lane] > 0.0f))
		return 0u;
	if (st->lane_cost_cap[lane] != 0.0f && raw_cost > st->lane_cost_cap[lane])
		return 0u;
	if (st->next_survival[lane] > best_s)
		return 1u;
	if (st->next_survival[lane] == best_s && best < ln_best_cnt[2] && st->alloc[lane] < st->alloc[best])
		return 1u;
	return 0u;
}

static uint32_t mbe_pick_bat_lane(SparkModelBatchDraftPlanState *st, uint32_t lane_count, float raw_cost,
	float *expected_io, uint32_t *used_model_io)
{
	float best_s = 0.0f;
	uint32_t best = lane_count;
	uint32_t lane;
	for (lane = 0u; lane < lane_count; lane++) {
		if (mbe_bat_lane_beats(st, (const uint32_t[3]){ lane, best, lane_count }, raw_cost, best_s) != 0u) {
			best_s = st->next_survival[lane];
			best = lane;
		}
	}
	if (best >= lane_count)
		return 0u;
	st->alloc[best]++;
	*expected_io += best_s;
	st->lane_expected[best] += best_s;
	if (st->lane_kind[best] == 2u && st->alloc[best] == 1u)
		(*used_model_io)++;
	if (st->alloc[best] >= st->lane_cap[best])
		st->next_survival[best] = 0.0f;
	else if (st->lane_kind[best] == 1u)
		st->next_survival[best] *= 1.0f - st->lane_hazard[best][SparkSpeculationFrameDepthBucket(st->alloc[best] + 1u)];
	else if (st->alloc[best] < st->lane_model_rows[best])
		st->next_survival[best] = st->model_survival[best][st->alloc[best]];
	else
		st->next_survival[best] *= 1.0f - st->lane_hazard[best][
			SparkSpeculationFrameDepthBucket(st->alloc[best] - st->lane_model_rows[best] + 1u)];
	return 1u;
}

static float mbe_bat_wait_ns(const SparkModelBatchEngine *eng, const SparkModelBatchDraftPlanState *st,
	uint32_t used_model)
{
	if (used_model == 0u)
		return 0.0f;
	return st->wave_wait_ns > 0.0f ? st->wave_wait_ns : mbe_estimate_bat_dft_waitns(eng, used_model);
}

static float mbe_bat_lane_cost_cap(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	uint32_t pos, uint32_t context, float cost_cap_ns)
{
	if (req->priority >= eng->served_priority)
		return 0.0f;
	const float chain = 8.0f * SparkSpeculationFrameTokenCost(&eng->frame_model,
		pos + 1u > context ? pos + 1u : context);
	if (chain != 0.0f && (cost_cap_ns == 0.0f || chain < cost_cap_ns))
		return chain;
	return 0.0f;
}

static uint32_t mbe_prep_one_bat_lane(SparkModelBatchEngine *eng, SparkModelBatchDraftPlanState *st,
	const uint32_t ln_cnt_cap_am[4], uint32_t context, float cost_cap_ns)
{
	const uint32_t lane = ln_cnt_cap_am[0];
	const uint32_t lane_count = ln_cnt_cap_am[1];
	const uint32_t allow_mdl = ln_cnt_cap_am[3];
	const uint32_t slot = eng->scratch_request_slots[lane];
	SparkModelBatchRequestState *req = &eng->requests[slot];
	const uint32_t *tokens_ptr = SparkModelBatchRequestTokens(eng, slot);
	const uint32_t sampled = req->sampling.inverse_temperature != 0.0f ? 1u : 0u;
	SparkSpeculationLookupMatch match;
	uint32_t pos = 0u;
	uint32_t limit;
	uint32_t has_match;
	req->draft_count = 0u;
	req->draft_tree = 0u;
	req->model_draft_rows = 0u;
	req->trace_draft_wait_ns = 0.0f;
	limit = mbe_lane_dft_lim(eng, req, ln_cnt_cap_am[2], &pos);
	if (limit == 0u)
		return 0u;
	if (limit > SPARK_SPECULATION_FRAME_MAX_DRAFTS)
		limit = SPARK_SPECULATION_FRAME_MAX_DRAFTS;
	st->lane_position[lane] = pos;
	st->lane_cost_cap[lane] = mbe_bat_lane_cost_cap(eng, req, pos, context, cost_cap_ns);
	if (st->lane_lookup_checked[lane] != 0u) {
		has_match = st->lane_lookup_found[lane];
		match = st->lane_lookup[lane];
	} else {
		has_match = SparkModelBatchLookupFind(req, tokens_ptr, &match, 0, 0, 0u);
	}
	const MbeBatLaneArg la = { lane, slot, pos, sampled, limit, tokens_ptr };
	const uint32_t min_m = lane_count >= 8u
		? SPARK_MODEL_BATCH_MODEL_DRAFT_EXT_MIN_LOOKUP_MATCH
		: SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH;
	if (has_match != 0u && (eng->draft_bridge == 0 || allow_mdl == 0u || match.match_length >= min_m))
		mbe_prep_lkp_lane(eng, st, req, &match, &la);
	else if (eng->draft_bridge != 0 && allow_mdl != 0u && lane_count <= SPARK_MODEL_BATCH_MODEL_DRAFT_LANES)
		mbe_prep_mdl_lane(eng, st, req, &la);
	return st->lane_cap[lane];
}

static void mbe_tail_bat_step(const SparkModelBatchEngine *eng, SparkModelBatchDraftPlanState *st,
	const uint32_t lc_ctx_ls_um[4], const float sn_exp[2], MbeBatBest *best)
{
	if (best->total != 0u || lc_ctx_ls_um[2] == 0u || lc_ctx_ls_um[2] >= lc_ctx_ls_um[0])
		return;
	const float raw = SparkSpeculationFrameBatchCost(&eng->frame_model, lc_ctx_ls_um[0],
		lc_ctx_ls_um[0] + lc_ctx_ls_um[2], lc_ctx_ls_um[1]);
	const float denom = (raw < sn_exp[0] ? sn_exp[0] : raw) + mbe_bat_wait_ns(eng, st, lc_ctx_ls_um[3]);
	if (!(raw > 0.0f) || !(denom > 0.0f))
		return;
	best->rate = sn_exp[1] / denom;
	best->total = lc_ctx_ls_um[2];
	best->used_model = lc_ctx_ls_um[3];
	best->valid = 1u;
	memcpy(st->best_alloc, st->alloc, sizeof(st->best_alloc));
	memcpy(st->best_lane_expected, st->lane_expected, sizeof(st->best_lane_expected));
}

static void mbe_eval_bat_step(const SparkModelBatchEngine *eng, SparkModelBatchDraftPlanState *st,
	const uint32_t lc_step_um[3], const float sn_raw_exp[3], MbeBatBest *best)
{
	const uint32_t lc = lc_step_um[0];
	if (mbe_verify_row_bucket_aligned(lc, lc + lc_step_um[1]) == 0u)
		return;
	const float cost = (sn_raw_exp[1] < sn_raw_exp[0] ? sn_raw_exp[0] : sn_raw_exp[1]) +
		mbe_bat_wait_ns(eng, st, lc_step_um[2]);
	const float rate = sn_raw_exp[2] / cost;
	if (rate * sn_raw_exp[0] < SPARK_SPECULATION_FRAME_MARGIN * (float)lc)
		return;
	const float sc = SparkSpeculationFrameScore(rate, cost, sn_raw_exp[0], lc);
	if (sc > best->score) {
		best->score = sc;
		best->rate = rate;
		best->total = lc_step_um[1];
		best->used_model = lc_step_um[2];
		best->valid = 1u;
		memcpy(st->best_alloc, st->alloc, sizeof(st->best_alloc));
		memcpy(st->best_lane_expected, st->lane_expected, sizeof(st->best_lane_expected));
	}
}

static void mbe_search_bat_alloc(const SparkModelBatchEngine *eng, SparkModelBatchDraftPlanState *st,
	const uint32_t lc_ctx_av[3], const float step_cap[2], MbeBatBest *best)
{
	const uint32_t lc = lc_ctx_av[0];
	float expected = (float)lc;
	uint32_t used_model = 0u;
	uint32_t last_step = 0u;
	uint32_t step;
	for (step = 1u; step <= lc_ctx_av[2]; step++) {
		const float raw = SparkSpeculationFrameBatchCost(&eng->frame_model, lc, lc + step, lc_ctx_av[1]);
		if (!(raw > 0.0f) || (step_cap[1] != 0.0f && raw > step_cap[1]))
			break;
		if (mbe_pick_bat_lane(st, lc, raw, &expected, &used_model) == 0u)
			break;
		last_step = step;
		mbe_eval_bat_step(eng, st, (const uint32_t[3]){ lc, step, used_model },
			(const float[3]){ step_cap[0], raw, expected }, best);
	}
	mbe_tail_bat_step(eng, st, (const uint32_t[4]){ lc, lc_ctx_av[1], last_step, used_model },
		(const float[2]){ step_cap[0], expected }, best);
}

static uint32_t mbe_decline_bat_mdl(SparkModelBatchEngine *eng, const SparkModelBatchDraftPlanState *st,
	uint32_t lane_count, uint32_t best_total)
{
	uint32_t lane;
	if (st->fetched_model != 0u) {
		for (lane = 0u; lane < lane_count; lane++) {
			if (st->lane_model[lane] != 0u)
				mbe_mdl_bat_backoff(eng, &eng->requests[eng->scratch_request_slots[lane]]);
		}
	}
	if (best_total != 0u)
		eng->batch_draft_declined++;
	return 1u;
}

static uint32_t mbe_init_bat_pref(const SparkModelBatchEngine *eng, uint32_t lane_count, MbeBatPref *bp)
{
	uint32_t rows_left;
	uint32_t draft_limit;
	uint32_t lane;
	if (SparkModelBatchPlanLimits(eng, lane_count, &rows_left, &draft_limit) == 0u)
		return 0u;
	if (lane_count < SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS && rows_left > SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS - lane_count)
		rows_left = SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS - lane_count;
	if (draft_limit > SPARK_SPECULATION_FRAME_PROBE_DRAFTS)
		draft_limit = SPARK_SPECULATION_FRAME_PROBE_DRAFTS;
	bp->lane_count = lane_count;
	bp->draft_limit = draft_limit;
	bp->rows_left = rows_left;
	for (lane = 0u; lane < lane_count; lane++) {
		const SparkModelBatchRequestState *req = &eng->requests[eng->scratch_request_slots[lane]];
		if (req->prompt_token_count + req->generated_token_count > bp->context)
			bp->context = req->prompt_token_count + req->generated_token_count;
	}
	return 1u;
}

static uint32_t mbe_cap_bat_avail(const SparkModelBatchEngine *eng, const MbeBatPref *bp,
	float step_ns, uint32_t avail)
{
	uint32_t rows_left = bp->rows_left;
	if (bp->lane_count >= 8u && eng->draft_bridge != 0 && step_ns >= 10.0e6f && rows_left > bp->lane_count)
		rows_left = bp->lane_count;
	if (avail > rows_left)
		avail = rows_left;
	if (SparkSpeculationFrameBatchObserved(&eng->frame_model, bp->lane_count, bp->context) == 0u &&
		avail > 3u * bp->lane_count)
		avail = 3u * bp->lane_count;
	return avail;
}

static uint32_t mbe_plan_bat_dfts(SparkModelBatchEngine *eng, uint32_t lane_count)
{
	SparkModelBatchDraftPlanState *st = eng->draft_plan_scratch;
	MbeBatPref bp = { 0 };
	MbeBatBest best = { 0 };
	uint32_t allow_mdl = 0u;
	uint32_t avail = 0u;
	uint32_t lane;
	float step_ns;
	float cost_cap_ns = 0.0f;
	if (st == 0 || mbe_init_bat_pref(eng, lane_count, &bp) == 0u)
		return 1u;
	memset(st, 0, sizeof(*st));
	if (mbe_pref_bat_dfts(eng, st, &bp, &allow_mdl) == 0u)
		return 1u;
	step_ns = mbe_base_step_cost(eng, lane_count, bp.context);
	if (step_ns == 0.0f)
		step_ns = SparkSpeculationFrameBatchCost(&eng->frame_model, lane_count, lane_count, bp.context);
	if (!(step_ns > 0.0f))
		return 1u;
	if (mbe_unst_pre_wait(eng) != 0u)
		cost_cap_ns = 2.0f * SparkSpeculationFrameBatchCost(&eng->frame_model, lane_count, lane_count, bp.context);
	const uint32_t lim_cap = bp.draft_limit < bp.rows_left ? bp.draft_limit : bp.rows_left;
	for (lane = 0u; lane < lane_count; lane++) {
		avail += mbe_prep_one_bat_lane(eng, st,
			(const uint32_t[4]){ lane, lane_count, lim_cap, allow_mdl }, bp.context, cost_cap_ns);
	}
	if (st->fetched_model != 0u && st->wave_wait_ns > 0.0f)
		mbe_obs_bat_dft_wait(eng, st->wave_wait_ns, st->fetched_model);
	avail = mbe_cap_bat_avail(eng, &bp, step_ns, avail);
	mbe_search_bat_alloc(eng, st, (const uint32_t[3]){ lane_count, bp.context, avail },
		(const float[2]){ step_ns, cost_cap_ns }, &best);
	if (best.total == 0u || best.rate * step_ns < SPARK_SPECULATION_FRAME_MARGIN * (float)lane_count)
		return mbe_decline_bat_mdl(eng, st, lane_count, best.total);
	const float f_ns = SparkSpeculationFrameBatchCost(&eng->frame_model, lane_count, lane_count + best.total, bp.context);
	return mbe_commit_bat_dfts(eng, st, lane_count, best.used_model, f_ns);
}

static uint32_t SparkModelBatchPlanDrafts(SparkModelBatchEngine * engine, uint32_t lane_count) {
	SparkModelBatchPlan plan;
	uint32_t lane, rows_left, draft_limit, slot, count;
	for (lane = 0u; lane < lane_count; lane++) {
		engine->scratch_prefill_counts[lane] = 0u;
		engine->requests[engine->scratch_request_slots[lane]].draft_count = 0u;
		engine->requests[engine->scratch_request_slots[lane]].model_draft_rows = 0u;
	}
	if (engine->verify_capable == 0u || lane_count > SPARK_MODEL_BATCH_VERIFY_LANES || engine->scratch_row_capacity <
		lane_count || mbe_needs_single_step(engine, lane_count) != 0u)
	return (1u);
	if (lane_count > 1u) return (mbe_plan_bat_dfts(engine, lane_count));
	if (SparkModelBatchPlanLimits(engine, 1u, &rows_left, &draft_limit) == 0u) return (1u);
	slot = engine->scratch_request_slots[0];
	memset(&plan, 0, sizeof (plan));
	plan.lanes = 1u;
	plan.allow_model_drafts = 1u;
	if (mbe_unst_pre_wait(engine) != 0u)
	plan.cost_cap_ns = 2.0f * SparkSpeculationFrameSingleCost(&engine->frame_model,
	engine->requests[slot].prompt_token_count + engine->requests[slot].generated_token_count);
	count = SparkModelBatchPlanDraft(engine, &plan, &engine->requests[slot], slot, draft_limit < rows_left ?
		draft_limit : rows_left);
	if (engine->decode_awaits_draft != 0u) return (1u);
	engine->scratch_prefill_counts[0] = count;
	return (count + 1u);
}

static void mbe_init_dec_lane(SparkModelBatchEngine *eng, const uint32_t ln_cnt_str[3],
	uint32_t tree_ctx, uint32_t *chain_io, uint32_t *ctx_io)
{
	const uint32_t lane = ln_cnt_str[0];
	const uint32_t slot = eng->scratch_request_slots[lane];
	SparkModelBatchRequestState *req = &eng->requests[slot];
	const uint32_t *tokens = SparkModelBatchRequestTokens(eng, slot);
	const uint32_t pos = req->prompt_token_count + req->generated_token_count - 1u;
	const uint32_t ctx_toks = tree_ctx != 0u ? tree_ctx : pos + 1u + eng->scratch_prefill_counts[lane];
	uint32_t rem = req->output_token_budget - req->generated_token_count;
	if (pos + 1u > *ctx_io)
		*ctx_io = pos + 1u;
	if (rem < *chain_io)
		*chain_io = rem;
	rem = eng->context_tokens - (req->prompt_token_count + req->generated_token_count);
	if (rem < *chain_io)
		*chain_io = rem;
	rem = eng->cache_block_token_count - (pos % eng->cache_block_token_count);
	if (rem < *chain_io)
		*chain_io = rem;
	SparkModelBatchInitializeLane(eng, &eng->scratch_lanes[lane], slot, pos, ctx_toks, tokens[pos],
		SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN, SPARK_MODEL_SERVING_WORK_KIND_DECODE);
	req->cache_deferred_publication = 0u;
	if ((eng->scratch_lanes[lane].flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) == 0u)
		return;
	if (req->cache_decode_publication_closed != 0u || ln_cnt_str[2] > 1u || mbe_defers_dec_publication(eng) != 0u) {
		req->cache_deferred_publication = req->cache_decode_publication_closed == 0u ? 1u : 0u;
		eng->scratch_lanes[lane].flags &= ~(SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH |
			SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED);
		eng->scratch_lanes[lane].cache_publish_token_count = 0u;
		memset(&eng->scratch_lanes[lane].cache_publish_identity, 0,
			sizeof(eng->scratch_lanes[lane].cache_publish_identity));
	} else if (eng->adapter_descriptor->cache_checkpoint_token_count != 0u && ln_cnt_str[1] > 8u) {
		eng->scratch_lanes[lane].flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS;
		eng->scratch_lanes[lane].flags &= ~SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED;
	}
}

static float mbe_dec_step_ns(const SparkModelBatchEngine *eng, uint32_t lane_count, uint32_t context,
	uint32_t chain)
{
	if (chain <= 1u)
		return 0.0f;
	if (lane_count > 1u)
		return SparkSpeculationFrameBatchStepCost(&eng->frame_model, lane_count, context);
	return SparkSpeculationFrameTokenCost(&eng->frame_model, context);
}

static uint32_t mbe_cap_dec_chain(SparkModelBatchEngine *eng, uint32_t lane_count, uint32_t context,
	uint32_t chain)
{
	const float step_ns = mbe_dec_step_ns(eng, lane_count, context, chain);
	if (step_ns > 0.0f && (float)chain * step_ns > SPARK_MODEL_BATCH_CHAIN_BUDGET_NS) {
		chain = step_ns >= SPARK_MODEL_BATCH_CHAIN_BUDGET_NS
			? 1u : (uint32_t)(SPARK_MODEL_BATCH_CHAIN_BUDGET_NS / step_ns);
	}
	if (chain > 1u && eng->verify_capable != 0u && lane_count == 1u && step_ns >= 50000000.0f) {
		const SparkModelBatchRequestState *req = &eng->requests[eng->scratch_request_slots[0]];
		if (req->drafts_disabled == 0u && req->lookup.length >= 16u)
			chain = 1u;
	}
	if (chain > 1u && lane_count > 1u && eng->pipeline_depth == 1u && step_ns >= 100000000.0f)
		chain = 1u;
	if (chain > SPARK_MODEL_BATCH_PREFILL_WAIT_CHAIN_STEPS && SparkModelBatchPrefillWaiting(eng) != 0u)
		chain = SPARK_MODEL_BATCH_PREFILL_WAIT_CHAIN_STEPS;
	return chain;
}

static uint32_t mbe_emit_dec_rows(SparkModelBatchEngine *eng, SparkModelServingSubmission *sub,
	const uint32_t lc_str_tree[3], const SparkSpeculationTreeLayout *layout)
{
	uint32_t row = 0u;
	uint32_t wave;
	uint32_t lane;
	if (lc_str_tree[2] != 0u) {
		const uint32_t slot = eng->scratch_request_slots[0];
		const SparkModelBatchRequestState *req = &eng->requests[slot];
		const uint32_t *tokens = SparkModelBatchRequestTokens(eng, slot);
		const uint32_t pos = req->prompt_token_count + req->generated_token_count - 1u;
		for (row = 0u; row <= req->draft_count; row++) {
			eng->scratch_token_ids[row] = row == 0u ? tokens[pos] : req->draft_tokens[row - 1u];
			eng->scratch_row_lane_indices[row] = 0u;
			eng->scratch_row_positions[row] = pos + layout->row[row].depth;
			eng->scratch_row_sequence_ids[row] = req->sequence_id;
			eng->scratch_row_slots[row] = layout->row[row].slot;
			eng->scratch_row_parent_rows[row] = req->draft_parent_rows[row];
		}
		sub->flags |= SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE;
		return row;
	}
	for (wave = 0u; wave < lc_str_tree[1]; wave++) {
		for (lane = 0u; lane < lc_str_tree[0]; lane++) {
			if (wave > eng->scratch_prefill_counts[lane])
				continue;
			const uint32_t slot = eng->scratch_request_slots[lane];
			const SparkModelBatchRequestState *req = &eng->requests[slot];
			const uint32_t *tokens = SparkModelBatchRequestTokens(eng, slot);
			const uint32_t pos = req->prompt_token_count + req->generated_token_count - 1u;
			eng->scratch_token_ids[row] = wave == 0u ? tokens[pos] : req->draft_tokens[wave - 1u];
			eng->scratch_row_lane_indices[row] = lane;
			eng->scratch_row_positions[row] = pos + wave;
			eng->scratch_row_sequence_ids[row] = req->sequence_id;
			row++;
		}
	}
	return row;
}

static uint32_t mbe_init_dec_chain_cap(const SparkModelBatchEngine *eng, uint32_t lane_count, uint32_t stride)
{
	uint32_t chain;
	if (stride != 1u)
		return 1u;
	if ((eng->adapter_descriptor->capability_flags &
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN) == 0u ||
		mbe_needs_single_step(eng, lane_count) != 0u)
		return 1u;
	chain = eng->adapter_descriptor->max_output_token_count / lane_count;
	if (chain == 0u)
		return 1u;
	if (chain > SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE)
		return SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE;
	return chain;
}

static void mbe_build_dec_rows(SparkModelBatchEngine *eng, SparkModelServingSubmission *sub, uint32_t lane_count)
{
	SparkSpeculationTreeLayout layout;
	uint32_t chain;
	uint32_t context = 0u;
	uint32_t tree = 0u;
	uint32_t lane;
	uint32_t row;
	const uint32_t stride = SparkModelBatchPlanDrafts(eng, lane_count);
	if (eng->decode_awaits_draft != 0u)
		return;
	eng->building_verify_frame = stride > 1u ? 1u : 0u;
	if (stride > 1u && lane_count == 1u && eng->requests[eng->scratch_request_slots[0]].draft_tree != 0u) {
		const uint32_t s0 = eng->scratch_request_slots[0];
		SparkModelBatchRequestState *req = &eng->requests[s0];
		const uint32_t pos = req->prompt_token_count + req->generated_token_count - 1u;
		if (SparkModelBatchTreeLayout(eng, req, SparkModelBatchRequestTokens(eng, s0), pos, &layout) == SPARK_STATUS_OK)
			tree = 1u;
		else
			req->draft_tree = 0u;
	}
	chain = mbe_init_dec_chain_cap(eng, lane_count, stride);
	for (lane = 0u; lane < lane_count; lane++) {
		mbe_init_dec_lane(eng, (const uint32_t[3]){ lane, lane_count, stride },
			tree != 0u ? layout.context : 0u, &chain, &context);
	}
	chain = mbe_cap_dec_chain(eng, lane_count, context, chain);
	row = mbe_emit_dec_rows(eng, sub, (const uint32_t[3]){ lane_count, stride, tree }, &layout);
	eng->building_verify_frame = 0u;
	sub->row_count = row;
	sub->token_count = row;
	sub->new_token_count = row;
	sub->tokens_per_sequence = stride > 1u ? stride : chain;
	if (stride > 1u)
		sub->flags |= SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY;
}

static void mbe_build_control_lanes(SparkModelBatchEngine * engine, uint32_t lane_count, uint32_t work_kind) {
	uint32_t lane, slot, position;
	for (lane = 0u; lane < lane_count; lane++) {
		SparkModelBatchRequestState * request;
		slot = engine->scratch_request_slots[lane];
		request = &engine->requests[slot];
		position = mbe_req_ctx_tok_cnt(engine, request, work_kind, 0u);
		SparkModelBatchInitializeLane(engine, &engine->scratch_lanes[lane], slot, position, position, 0u, 0u, work_kind);
	}
}

static void mbe_finish_sub_shape(SparkModelBatchEngine * engine, SparkModelServingSubmission * submission) {
	uint64_t latest = 0u;
	uint32_t lane, every;
	submission->token_ids = submission->row_count != 0u ? engine->scratch_token_ids : 0;
	submission->row_lane_indices = submission->row_count != 0u ? engine->scratch_row_lane_indices : 0;
	submission->row_positions = submission->row_count != 0u ? engine->scratch_row_positions : 0;
	submission->row_sequence_ids = submission->row_count != 0u ? engine->scratch_row_sequence_ids : 0;
	submission->row_slots = submission->row_count != 0u && (submission->flags &
		SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? engine->scratch_row_slots : 0;
	submission->row_parent_rows = submission->row_count != 0u && (submission->flags &
		SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? engine->scratch_row_parent_rows : 0;
	submission->cache_block_identity_count = engine->scratch_block_identity_count;
	submission->cache_block_identities = engine->scratch_block_identity_count != 0u ? engine->
		scratch_block_identities : 0;
	every = submission->lane_count != 0u && (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ||
		submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE) ? 1u : 0u;
	for (lane = 0u; lane < submission->lane_count; lane++) {
		const SparkModelBatchRequestState * request = &engine->requests[engine->scratch_request_slots[lane]];
		if (request->priority > submission->priority) submission->priority = request->priority;
		if (request->deadline_ns == 0u) every = 0u;
		else if (request->deadline_ns > latest)
		latest = request->deadline_ns;
	}
	submission->deadline_time_ns = every != 0u ? latest : 0u;
}

static uint32_t SparkModelBatchBuildSubmission(SparkModelBatchEngine * engine, uint32_t work_kind,
	SparkModelServingSubmission * submission) {
	uint32_t lane_count;
	lane_count = SparkModelBatchSelectRequests(engine, work_kind);
	if (lane_count == 0u) return (0u);
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL) (void) mbe_assign_pre_cnts(engine, lane_count);
	SparkModelBatchInitializeSubmission(engine, submission, work_kind, lane_count);
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL) {
		mbe_build_pre_rows(engine, submission, lane_count);
		if (lane_count == 1u && SparkModelBatchDeferring(&engine->requests[engine->scratch_request_slots[0]]) != 0u)
		submission->flags |= SPARK_MODEL_SERVING_SUBMISSION_FLAG_DEFER;
	} else if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE)
	mbe_build_dec_rows(engine, submission, lane_count);
	else
	mbe_build_control_lanes(engine, lane_count, work_kind);
	mbe_finish_sub_shape(engine, submission);
	return (lane_count);
}

static void SparkModelBatchRecordAdmission(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request,
	uint32_t work_kind) {
	request->prefix_isolated = 0u;
	if (request->first_dispatch_ns == 0u) request->first_dispatch_ns = request->inflight_since_ns;
	if (work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL || request->prefix_outcome_recorded != 0u || request->
		computed_prompt_token_count != request->cache_prefix_token_count)
	return;
	request->prefix_outcome_recorded = 1u;
	if (request->cache_prefix_token_count == 0u) {
		engine->prefix_miss_count++;
		return;
	}
	engine->prefix_hit_count++;
	engine->prefix_hit_token_count += request->cache_prefix_token_count;
}

static void SparkModelBatchRecordTiming(SparkModelBatchSubmissionState * state, const SparkModelServingSubmission
	* submission, uint64_t dispatch_ns) {
	uint32_t lane;
	state->dispatched_ns = dispatch_ns;
	state->rows = submission->row_count;
	state->steps = submission->tokens_per_sequence;
	state->context = 0u;
	state->clean = submission->lane_count != 0u ? 1u : 0u;
	for (lane = 0u; lane < submission->lane_count; lane++) {
		if (submission->lanes[lane].context_token_count > state->context) state->context = submission->lanes[lane].
			context_token_count;
		if ((submission->lanes[lane].flags & (SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX |
			SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH)) != 0u) state->clean = 0u;
	}
}
