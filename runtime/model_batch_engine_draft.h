#pragma once


static SparkModelBatchDraftAsk * mbe_dft_ask_at(SparkModelBatchEngine * engine, uint32_t offset) {
	return (&engine->draft_asks[(engine->draft_ask_head + offset) % SPARK_MODEL_BATCH_MODEL_DRAFT_LANES]);
}

static uint32_t mbe_has_dft_ask(const SparkModelBatchEngine * engine, const SparkModelBatchRequestState * request,
	uint32_t slot, uint32_t position) {
	uint32_t offset;
	for (offset = 0u; offset < engine->draft_ask_count; offset++) {
		const SparkModelBatchDraftAsk * ask = &engine->draft_asks[(engine->draft_ask_head + offset) %
			SPARK_MODEL_BATCH_MODEL_DRAFT_LANES];
		if (ask->slot == slot && ask->request_id == request->request_id && ask->generation == request->generation && ask
			->position == position) return (1u);
	}
	return (0u);
}

static uint32_t mbe_any_dft_ask_current(const SparkModelBatchEngine * engine) {
	uint32_t offset;
	for (offset = 0u; offset < engine->draft_ask_count; offset++) {
		const SparkModelBatchDraftAsk * ask = &engine->draft_asks[(engine->draft_ask_head + offset) %
			SPARK_MODEL_BATCH_MODEL_DRAFT_LANES];
		if (SparkModelBatchDraftCurrent(engine, ask->slot, ask->request_id, ask->generation, ask->position) != 0u)
			return (1u);
	}
	return (0u);
}

static void mbe_pop_dft_ask(SparkModelBatchEngine * engine) {
	engine->draft_asks[engine->draft_ask_head].open = 0u;
	engine->draft_ask_head = (engine->draft_ask_head + 1u) % SPARK_MODEL_BATCH_MODEL_DRAFT_LANES;
	engine->draft_ask_count--;
}

typedef struct MbeSettleRes {
	SparkStatus status;
	uint32_t server_status;
	uint32_t node_count;
	uint8_t flags;
} MbeSettleRes;

static void mbe_settle_dft_impl(SparkModelBatchEngine *eng, const SparkModelBatchDraftAsk *ask,
	SparkModelBatchDraftAnswer *ans, const MbeSettleRes *res)
{
	const uint64_t now = SparkMonotonicNs();
	const uint64_t tick = (eng->draft_wave_tick_ns != 0u && now >= eng->draft_wave_tick_ns)
		? eng->draft_wave_tick_ns : ask->started_ns;
	const uint64_t wstart = (eng->draft_wave_started_ns != 0u && eng->draft_wave_started_ns <= ask->started_ns)
		? eng->draft_wave_started_ns : ask->started_ns;
	const uint64_t step_ns = now > tick ? now - tick : 0u;
	SparkModelBatchRequestState *req;
	eng->draft_wave_tick_ns = now;
	if (SparkModelBatchDraftCurrent(eng, ask->slot, ask->request_id, ask->generation, ask->position) == 0u) {
		eng->model_draft_abandoned++;
		return;
	}
	req = &eng->requests[ask->slot];
	eng->model_draft_rounds++;
	eng->model_draft_wait_us += step_ns / 1000u;
	req->model_wait_ns = (float)(now > wstart ? now - wstart : 0u);
	ans->held = 1u;
	ans->slot = ask->slot;
	ans->request_id = ask->request_id;
	ans->generation = ask->generation;
	ans->position = ask->position;
	ans->collected_ns = now;
	ans->node_count = res->status == SPARK_STATUS_OK ? res->node_count : 0u;
	ans->usable = res->status == SPARK_STATUS_OK ? 1u : 0u;
	ans->declined = 0u;
	ans->wait_ns = req->model_wait_ns;
	if (res->status == SPARK_STATUS_OK) {
		req->model_failure_tokens = 0u;
		return;
	}
	if (res->server_status == SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE) {
		eng->model_draft_unavailable++;
		SparkModelBatchModelBackoff(eng, req);
		return;
	}
	mbe_mdl_dft_failed(eng, req);
	fprintf(stderr, "batch_model_draft_failed status=%" PRId32 " server_status=%u request=%" PRIu64
		" next_tokens=%u failures=%" PRIu64 "\n", (int32_t)res->status, res->server_status,
		(uint64_t)req->request_id, req->model_failure_tokens, (uint64_t)eng->model_draft_failures);
}

#define SparkModelBatchSettleDraft(eng, ask, ans, st, sst, nc) \
	mbe_settle_dft_impl((eng), (ask), (ans), &(MbeSettleRes){(st), (sst), (nc), 0u})

static void mbe_drain_orphan_asks(SparkModelBatchEngine *eng, SparkStatus status)
{
	const SparkStatus orphan_st = status == SPARK_STATUS_OK ? SPARK_STATUS_IO_ERROR : status;
	while (eng->draft_ask_count != 0u) {
		const SparkModelBatchDraftAsk dropped = *mbe_dft_ask_at(eng, 0u);
		SparkModelBatchDraftAnswer *drop_ans = 0;
		mbe_pop_dft_ask(eng);
		if (SparkModelBatchDraftCurrent(eng, dropped.slot, dropped.request_id, dropped.generation, dropped.position) != 0u)
			drop_ans = mbe_claim_dft_ans(eng, dropped.slot);
		SparkModelBatchSettleDraft(eng, &dropped, drop_ans, orphan_st, 0u, 0u);
	}
}

static void SparkModelBatchCollectDraft(SparkModelBatchEngine *eng)
{
	while (eng->draft_ask_count != 0u) {
		SparkModelBatchDraftAsk ask;
		SparkModelBatchDraftAnswer *ans = 0;
		SparkDraftBridgeProposalInfo info = { 0 };
		SparkStatus st;
		uint32_t count = 0u;
		if (mbe_any_dft_ask_current(eng) == 0u) {
			SparkDraftBridgeCancel(eng->draft_bridge);
			eng->model_draft_abandoned += eng->draft_ask_count;
			eng->draft_ask_count = 0u;
			eng->draft_ask_head = 0u;
			break;
		}
		st = SparkDraftBridgeReply(eng->draft_bridge, eng->draft_discard_nodes, &count, &info);
		if (st == SPARK_STATUS_PENDING)
			return;
		ask = *mbe_dft_ask_at(eng, 0u);
		mbe_pop_dft_ask(eng);
		if (SparkModelBatchDraftCurrent(eng, ask.slot, ask.request_id, ask.generation, ask.position) != 0u) {
			ans = mbe_claim_dft_ans(eng, ask.slot);
			if (st == SPARK_STATUS_OK && count != 0u)
				memcpy(ans->nodes, eng->draft_discard_nodes, (size_t)count * sizeof(ans->nodes[0]));
		}
		SparkModelBatchSettleDraft(eng, &ask, ans, st, info.server_status, count);
		if (eng->draft_ask_count != 0u && SparkDraftBridgePoll(eng->draft_bridge, 0, 0, 0) == 0u)
			mbe_drain_orphan_asks(eng, st);
	}
	eng->draft_wave_started_ns = 0u;
	eng->draft_wave_tick_ns = 0u;
}

typedef struct MbeAskSpec {
	const uint32_t *tokens;
	uint32_t slot;
	uint32_t position;
	uint32_t depth;
	uint32_t node_cap;
} MbeAskSpec;

static void mbe_ask_dft_impl(SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	const MbeAskSpec *sp)
{
	const uint64_t now = SparkMonotonicNs();
	SparkModelBatchDraftAsk ask = {
		.request_id = req->request_id,
		.started_ns = now,
		.generation = req->generation,
		.slot = sp->slot,
		.position = sp->position,
		.open = 1u
	};
	SparkStatus st;
	if (eng->draft_ask_count >= SPARK_MODEL_BATCH_MODEL_DRAFT_LANES)
		return;
	st = SparkDraftBridgeEnqueueTree(eng->draft_bridge, SPARK_MODEL_BATCH_MODEL_DRAFT_SPECULATOR,
		req->sequence_id, req->generation, sp->position, sp->tokens[sp->position], sp->tokens, sp->position + 1u,
		0, 0u, sp->depth, eng->draft_wait_ms, sp->depth,
		req->sampling.inverse_temperature != 0.0f ? &req->sampling : 0, sp->node_cap);
	if (st != SPARK_STATUS_OK) {
		SparkModelBatchSettleDraft(eng, &ask, mbe_claim_dft_ans(eng, sp->slot), st, 0u, 0u);
		return;
	}
	if (eng->draft_ask_count == 0u) {
		eng->draft_wave_started_ns = now;
		eng->draft_wave_tick_ns = now;
	}
	*mbe_dft_ask_at(eng, eng->draft_ask_count) = ask;
	eng->draft_ask_count++;
}

#define SparkModelBatchAskDraft(eng, req, sl, tok, pos, dep, cap) \
	mbe_ask_dft_impl((eng), (req), &(MbeAskSpec){(tok), (sl), (pos), (dep), (cap)})

static SparkModelBatchDraftAnswer *mbe_obtain_dft_impl(SparkModelBatchEngine *eng,
	const SparkModelBatchRequestState *req, const MbeAskSpec *sp)
{
	SparkModelBatchCollectDraft(eng);
	if (mbe_find_dft_ans(eng, req, sp->slot, sp->position) == 0 &&
		mbe_has_dft_ask(eng, req, sp->slot, sp->position) == 0u &&
		eng->draft_ask_count < SPARK_MODEL_BATCH_MODEL_DRAFT_LANES) {
		mbe_ask_dft_impl(eng, req, sp);
		SparkModelBatchCollectDraft(eng);
	}
	return mbe_find_dft_ans(eng, req, sp->slot, sp->position);
}

#define SparkModelBatchObtainDraft(eng, req, sl, tok, pos, dep, cap) \
	mbe_obtain_dft_impl((eng), (req), &(MbeAskSpec){(tok), (sl), (pos), (dep), (cap)})

typedef struct MbeMdlTrunk {
	uint32_t drafts;
	uint8_t over_cap;
	float expected;
	float all_accepted;
	float wait_ns;
} MbeMdlTrunk;

static uint32_t mbe_mdl_step_over_cap(const SparkModelBatchEngine *eng, const SparkModelBatchPlan *plan,
	uint32_t batch_lanes, uint32_t idx, uint32_t ctx)
{
	if (batch_lanes != 0u) {
		if (plan->cost_cap_ns == 0.0f)
			return 0u;
		return SparkSpeculationFrameBatchCost(&eng->frame_model, plan->lanes,
			plan->lanes + batch_lanes * idx, ctx) > plan->cost_cap_ns ? 1u : 0u;
	}
	return mbe_plan_over_cap(eng, plan, idx + 1u, ctx);
}

static void mbe_mdl_step_cost_rate(const SparkModelBatchEngine *eng, const SparkModelBatchPlan *plan,
	const MbeCostQuery *cq, float drafted, float *cost_out)
{
	const uint32_t bl = (plan->lanes > 1u && plan->draftable_lanes > 1u) ? plan->draftable_lanes : 0u;
	if (bl != 0u) {
		const float raw = SparkSpeculationFrameBatchCost(&eng->frame_model, plan->lanes,
			plan->lanes + bl * cq->rows, cq->context);
		const float bwait = plan->wave_wait_ns > 0.0f ? plan->wave_wait_ns : (float)bl * cq->wait_ns;
		const float c = (raw > cq->token_ns ? raw : cq->token_ns) + bwait;
		cost_out[0] = c;
		cost_out[1] = c > 0.0f ? ((float)(plan->lanes - bl) + (float)bl * (1.0f + drafted)) / c : 0.0f;
		return;
	}
	const float c = mbe_plan_frame_cost(eng, plan, cq->rows + 1u, cq->context, cq->token_ns,
		plan->base_wait_ns + cq->wait_ns);
	cost_out[0] = c;
	cost_out[1] = c > 0.0f ? (plan->base_tokens + 1.0f + drafted) / c : 0.0f;
}

static void mbe_vet_mdl_trunk(const SparkModelBatchEngine *eng, const SparkModelBatchPlan *plan,
	const uint32_t bl_ctx[2], const float rate_tok_gain[3], MbeMdlTrunk *tr)
{
	if (rate_tok_gain[2] < SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_GAIN)
		tr->drafts = 0u;
	if (bl_ctx[0] != 0u) {
		const float pns = rate_tok_gain[1] > 0.0f ? rate_tok_gain[1]
			: SparkSpeculationFrameBatchCost(&eng->frame_model, plan->lanes, plan->lanes, bl_ctx[1]);
		if (pns > 0.0f && rate_tok_gain[0] * pns <= (float)plan->lanes)
			tr->drafts = 0u;
	} else if (plan->base_rows != 0u &&
		rate_tok_gain[0] * mbe_plan_frame_cost(eng, plan, 1u, bl_ctx[1], rate_tok_gain[1], plan->base_wait_ns) <=
			plan->base_tokens + 1.0f) {
		tr->drafts = 0u;
	}
}

static uint32_t mbe_trunk_child_ok(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	uint32_t child)
{
	if (child >= eng->draft_node_count)
		return 0u;
	if (!(eng->draft_nodes[child].score >= eng->draft_min_confidence))
		return 0u;
	return mbe_tok_is_stop(eng, req, eng->draft_nodes[child].token_id) == 0u ? 1u : 0u;
}

static void mbe_score_mdl_trunk(SparkModelBatchEngine *eng, const SparkModelBatchPlan *plan,
	SparkModelBatchRequestState *req, const uint32_t ctx_dep[2], MbeMdlTrunk *tr)
{
	uint16_t fchild[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	const uint32_t indexed = SpBatchNodeIndex(eng->draft_nodes, eng->draft_node_count, fchild,
		SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE);
	const uint32_t bl = (plan->lanes > 1u && plan->draftable_lanes > 1u) ? plan->draftable_lanes : 0u;
	const float tok_ns = mbe_base_step_cost(eng, plan->lanes, ctx_dep[0]);
	float rtg[3] = { 0.0f, tok_ns, 0.0f };
	float best_sc = 0.0f;
	float drafted = 0.0f;
	float path = 1.0f;
	float reach = 1.0f;
	uint32_t node = 0u;
	uint32_t idx;
	for (idx = 1u; idx <= ctx_dep[1]; idx++) {
		const uint32_t child = SpBatchFirstNode(eng, fchild, indexed, node, idx);
		float cr[2];
		if (mbe_trunk_child_ok(eng, req, child) == 0u)
			break;
		if (mbe_mdl_step_over_cap(eng, plan, bl, idx, ctx_dep[0]) != 0u) {
			tr->over_cap = 1u;
			break;
		}
		node = child;
		eng->draft_trunk_nodes[idx] = child;
		path *= eng->draft_nodes[child].score < 1.0f ? eng->draft_nodes[child].score : 1.0f;
		req->draft_path[idx - 1u] = path;
		reach = SparkSpeculationFrameReach(reach, path, eng->model_depth_observed[idx - 1u],
			eng->model_depth_predicted[idx - 1u], SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR);
		drafted += reach;
		req->draft_tokens[idx - 1u] = eng->draft_nodes[child].token_id;
		mbe_mdl_step_cost_rate(eng, plan, &(MbeCostQuery){idx, ctx_dep[0], tok_ns, tr->wait_ns}, drafted, cr);
		const float sc = SparkSpeculationFrameScore(cr[1], cr[0], tok_ns, plan->lanes);
		if (sc > best_sc) {
			best_sc = sc;
			rtg[0] = cr[1];
			rtg[2] = drafted;
			tr->drafts = idx;
			tr->expected = 1.0f + drafted;
			tr->all_accepted = reach;
		}
	}
	mbe_vet_mdl_trunk(eng, plan, (const uint32_t[2]){ bl, ctx_dep[0] }, rtg, tr);
}

static uint32_t mbe_decline_mdl_ans(SparkModelBatchEngine *eng, SparkModelBatchDraftAnswer *ans, uint32_t over_cap)
{
	uint32_t i;
	if (over_cap != 0u || ans->declined != 0u)
		return 0u;
	ans->declined = 1u;
	for (i = 0u; i < SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH; i++) {
		eng->model_depth_predicted[i] *= SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY;
		eng->model_depth_observed[i] *= SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY;
	}
	eng->model_draft_declined++;
	return 0u;
}

static uint32_t mbe_plan_mdl_impl(SparkModelBatchEngine *eng, const SparkModelBatchPlan *plan,
	SparkModelBatchRequestState *req, const MbeAskSpec *sp, uint32_t limit)
{
	const uint32_t depth = eng->draft_depth < limit ? eng->draft_depth : limit;
	const uint32_t ncap = eng->tree_capable != 0u ? SPARK_SPECULATION_TREE_FRAME_MAX_ROWS : depth + 1u;
	const uint32_t ctx = sp->position + 1u > plan->context ? sp->position + 1u : plan->context;
	SparkModelBatchDraftAnswer *ans;
	MbeMdlTrunk tr = { 0, 0, 1.0f, 0.0f, 0.0f };
	eng->draft_node_count = 0u;
	eng->draft_trunk_nodes[0] = 0u;
	ans = mbe_find_dft_ans(eng, req, sp->slot, sp->position);
	if (ans == 0) {
		if (depth == 0u || req->generated_token_count < req->model_backoff_until ||
			!(mbe_base_step_cost(eng, plan->lanes, ctx) > 0.0f))
			return 0u;
		ans = SparkModelBatchObtainDraft(eng, req, sp->slot, sp->tokens, sp->position, depth, ncap);
		if (ans == 0) {
			eng->decode_awaits_draft = 1u;
			return 0u;
		}
	}
	req->trace_draft_wait_ns = ans->wait_ns;
	if (ans->usable == 0u || depth == 0u)
		return 0u;
	eng->draft_nodes = ans->nodes;
	eng->draft_node_count = ans->node_count;
	tr.wait_ns = eng->model_draft_rounds != 0u
		? (float)eng->model_draft_wait_us * 1000.0f / (float)eng->model_draft_rounds : 0.0f;
	mbe_score_mdl_trunk(eng, plan, req, (const uint32_t[2]){ ctx, depth }, &tr);
	if (tr.drafts == 0u)
		return mbe_decline_mdl_ans(eng, ans, tr.over_cap);
	req->draft_count = tr.drafts;
	req->model_draft_rows = tr.drafts;
	req->draft_class = SparkSpeculationFrameModelClass(req->sampling.inverse_temperature != 0.0f ? 1u : 0u);
	req->draft_source_end = sp->position;
	req->draft_match = 0u;
	req->draft_expected = tr.expected;
	req->draft_frame_ns = SparkSpeculationFrameCost(&eng->frame_model, tr.drafts + 1u, sp->position + 1u);
	return tr.drafts + mbe_extend_mdl_dft(eng, plan, req, sp->tokens, sp->position, tr.drafts, limit,
		tr.all_accepted, plan->base_wait_ns + tr.wait_ns);
}

#define mbe_plan_mdl_dft(eng, pl, req, sl, tok, pos, lim) \
	mbe_plan_mdl_impl((eng), (pl), (req), &(MbeAskSpec){(tok), (sl), (pos), 0u, 0u}, (lim))

static SparkStatus SparkModelBatchTreeLayout(const SparkModelBatchEngine * engine, const
	SparkModelBatchRequestState * request, const uint32_t * tokens,
uint32_t position, SparkSpeculationTreeLayout * layout) {
	uint32_t node_tokens[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE], row;
	if (request->draft_count >= SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE) SPARK_FAIL(
		SPARK_STATUS_CAPACITY_EXCEEDED);
	node_tokens[0] = tokens[position];
	for (row = 1u;
		 row <= request->draft_count;
		 row++) node_tokens[row] = request->draft_tokens[row - 1u];
		
	return (SparkSpeculationTreeLayoutBuild(request->draft_parent_rows, node_tokens, request->draft_count + 1u,
		position, engine->tree_slot_grain, layout));
}

static uint32_t SparkModelBatchTreeFits(const SparkModelBatchEngine * engine, const SparkModelBatchRequestState *
	request, const uint32_t * tokens, uint32_t position) {
	SparkSpeculationTreeLayout layout;
	uint32_t first_b, id_need, id_lim;
	if (SparkModelBatchTreeLayout(engine, request, tokens, position, &layout) != SPARK_STATUS_OK) return (0u);
	first_b = (position / engine->cache_block_token_count + 1u) * engine->cache_block_token_count;
	id_need = layout.context >= first_b ? (layout.context - first_b) / engine->cache_block_token_count + 1u : 0u;
	id_lim = mbe_eff_id_cap(engine);
	return (layout.context <= engine->context_tokens &&
	layout.context - position - 1u <= SPARK_MODEL_BATCH_TREE_MAX_EXTENT &&
	id_need <= id_lim ? 1u : 0u);
}

static uint32_t mbe_tree_has_child_tok(const SparkModelBatchRequestState * request, uint32_t parent, uint32_t
	token) {
	uint32_t row;
	for (row = 1u; row <= request->draft_count; row++)
	if (request->draft_parent_rows[row] == parent && request->draft_tokens[row - 1u] == token) return (1u);
	return (0u);
}

typedef struct MbeBranchCtx {
	const SparkModelBatchPlan *plan;
	const uint32_t *tokens;
	const float *trunk_survival;
	uint32_t position;
	uint32_t context;
	uint32_t sampled;
	uint32_t model_rows;
	uint32_t branch_cap;
	uint32_t node_budget;
	float branch_min;
	float token_ns;
	float wait_ns;
} MbeBranchCtx;

typedef struct MbeBranchCand {
	const uint32_t *tokens;
	const float *survival;
	uint32_t parent_row;
	uint32_t fork_depth;
	uint32_t available;
	uint32_t frame_class;
} MbeBranchCand;

static uint32_t mbe_pick_br_len(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	const MbeBranchCtx *bc, const MbeBranchCand *cand, float *best_gain_out)
{
	const uint32_t saved = req->draft_count;
	uint32_t avail = cand->available;
	uint32_t chosen = 0u;
	uint32_t i;
	float gain = 0.0f;
	float cost;
	float best_rate;
	if (bc->node_budget - saved < avail)
		avail = bc->node_budget - saved;
	if (bc->branch_cap - cand->fork_depth + 1u < avail)
		avail = bc->branch_cap - cand->fork_depth + 1u;
	cost = mbe_plan_frame_cost(eng, bc->plan, saved + 1u, bc->context, bc->token_ns, bc->wait_ns);
	best_rate = cost > 0.0f
		? SparkSpeculationFrameScore((bc->plan->base_tokens + req->draft_expected) / cost,
			cost, bc->token_ns, bc->plan->lanes)
		: 0.0f;
	for (i = 1u; i <= avail && mbe_plan_over_cap(eng, bc->plan, saved + i + 1u, bc->context) == 0u; i++) {
		gain += cand->survival[i - 1u];
		cost = mbe_plan_frame_cost(eng, bc->plan, saved + i + 1u, bc->context, bc->token_ns, bc->wait_ns);
		const float sc = cost > 0.0f
			? SparkSpeculationFrameScore((bc->plan->base_tokens + req->draft_expected + gain) / cost, cost, bc->token_ns,
				bc->plan->lanes)
			: 0.0f;
		if (sc > best_rate) {
			best_rate = sc;
			*best_gain_out = gain;
			chosen = i;
		}
	}
	return chosen;
}

static uint32_t mbe_tree_add_br(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	const MbeBranchCtx *bc, const MbeBranchCand *cand)
{
	const uint32_t saved = req->draft_count;
	float best_gain = 0.0f;
	uint32_t chosen;
	uint32_t i;
	if (cand->available == 0u || saved >= bc->node_budget || cand->fork_depth > bc->branch_cap)
		return 0u;
	if (mbe_tree_has_child_tok(req, cand->parent_row, cand->tokens[0]) != 0u)
		return 0u;
	chosen = mbe_pick_br_len(eng, req, bc, cand, &best_gain);
	if (chosen == 0u || best_gain < SPARK_MODEL_BATCH_TREE_MIN_GAIN)
		return 0u;
	for (i = 0u; i < chosen; i++) {
		const uint32_t row = saved + 1u + i;
		req->draft_tokens[row - 1u] = cand->tokens[i];
		req->draft_parent_rows[row] = i == 0u ? cand->parent_row : row - 1u;
		req->draft_node_classes[row] = cand->frame_class;
	}
	req->draft_count = saved + chosen;
	if (SparkModelBatchTreeFits(eng, req, bc->tokens, bc->position) == 0u) {
		req->draft_count = saved;
		return 0u;
	}
	req->draft_expected += best_gain;
	req->draft_frame_ns = SparkSpeculationFrameCost(&eng->frame_model, req->draft_count + 1u, bc->context);
	return chosen;
}

static uint32_t mbe_trace_mdl_chain(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	const MbeBranchCtx *bc, const uint16_t *fchild, uint32_t start_node)
{
	const uint32_t depth = eng->draft_nodes[start_node].depth - 1u;
	const uint32_t indexed = eng->draft_node_count < SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE
		? eng->draft_node_count : SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE;
	uint32_t cur = start_node;
	uint32_t usable = 0u;
	while (usable < SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u &&
		depth + 1u + usable <= bc->branch_cap) {
		uint32_t child;
		usable++;
		child = SpBatchFirstNode(eng, fchild, indexed, cur, depth + 1u + usable);
		if (child >= eng->draft_node_count || !(eng->draft_nodes[child].score >= bc->branch_min) ||
			mbe_tok_is_stop(eng, req, eng->draft_nodes[child].token_id) != 0u)
			break;
		cur = child;
	}
	return usable;
}

static uint32_t mbe_valid_mdl_fork(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	const MbeBranchCtx *bc, uint32_t node)
{
	const uint32_t ndepth = eng->draft_nodes[node].depth;
	if (ndepth == 0u || ndepth > bc->model_rows)
		return 0u;
	if (eng->draft_nodes[node].parent_index != eng->draft_trunk_nodes[ndepth - 1u] ||
		node == eng->draft_trunk_nodes[ndepth])
		return 0u;
	if (!(eng->draft_nodes[node].score >= bc->branch_min) ||
		mbe_tok_is_stop(eng, req, eng->draft_nodes[node].token_id) != 0u)
		return 0u;
	return 1u;
}

static uint32_t mbe_try_one_mdl_br(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	const MbeBranchCtx *bc, const uint16_t *fchild, uint32_t node)
{
	float surv[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t btoks[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	const uint32_t indexed = eng->draft_node_count < SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE
		? eng->draft_node_count : SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE;
	uint32_t depth;
	uint32_t cur = node;
	uint32_t len;
	uint32_t i;
	float raw_path;
	float reach;
	if (mbe_valid_mdl_fork(eng, req, bc, node) == 0u)
		return 0u;
	depth = eng->draft_nodes[node].depth - 1u;
	len = mbe_trace_mdl_chain(eng, req, bc, fchild, node);
	raw_path = depth == 0u ? 1.0f : req->draft_path[depth - 1u];
	reach = bc->trunk_survival[depth];
	for (i = 0u; i < len; i++) {
		const uint32_t d = depth + 1u + i;
		const float sc = eng->draft_nodes[cur].score < 1.0f ? eng->draft_nodes[cur].score : 1.0f;
		btoks[i] = eng->draft_nodes[cur].token_id;
		raw_path *= sc;
		reach = d <= SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH
			? SparkSpeculationFrameReach(reach, raw_path, eng->model_depth_observed[d - 1u],
				eng->model_depth_predicted[d - 1u], SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR)
			: reach * sc;
		surv[i] = reach;
		if (i + 1u < len)
			cur = SpBatchFirstNode(eng, fchild, indexed, cur, depth + 2u + i);
	}
	return mbe_tree_add_br(eng, req, bc, &(MbeBranchCand){
		btoks, surv, depth, depth + 1u, len, SparkSpeculationFrameModelClass(bc->sampled)
	}) != 0u ? 1u : 0u;
}

static uint32_t mbe_plan_mdl_brs(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	const MbeBranchCtx *bc, uint32_t branches)
{
	uint16_t fchild[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t node;
	(void)SpBatchNodeIndex(eng->draft_nodes, eng->draft_node_count, fchild,
		SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE);
	for (node = 1u; node < eng->draft_node_count && branches < SPARK_MODEL_BATCH_TREE_BRANCHES; node++)
		branches += mbe_try_one_mdl_br(eng, req, bc, fchild, node);
	return branches;
}

typedef struct MbeRankedView {
	const SparkSpeculationLookupMatch *matches;
	uint32_t count;
	uint32_t valid;
	uint32_t depth_cap;
	uint32_t node_budget;
} MbeRankedView;

static void mbe_init_trunk_surv(const SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	const uint32_t tms[3], float *tsurv)
{
	uint32_t r;
	req->draft_parent_rows[0] = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
	tsurv[0] = 1.0f;
	for (r = 1u; r <= tms[0]; r++) {
		req->draft_parent_rows[r] = r - 1u;
		if (r <= tms[1]) {
			req->draft_node_classes[r] = SparkSpeculationFrameModelClass(tms[2]);
			tsurv[r] = SparkSpeculationFrameReach(tsurv[r - 1u], req->draft_path[r - 1u],
				eng->model_depth_observed[r - 1u], eng->model_depth_predicted[r - 1u],
				SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR);
		} else {
			const uint32_t cls = tms[1] != 0u
				? SparkSpeculationFrameClass(req->draft_match, tms[2]) : req->draft_class;
			const uint32_t didx = tms[1] != 0u ? r - tms[1] : r;
			const float f = 1.0f - SparkSpeculationHazardAt(&eng->frame_model.classes[cls],
				&req->draft_hazards[cls], SparkSpeculationFrameDepthBucket(didx));
			req->draft_node_classes[r] = cls;
			tsurv[r] = tsurv[r - 1u] * (f < 1.0f ? f : 1.0f);
		}
	}
}

static float mbe_lkp_br_surv0(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	const MbeBranchCtx *bc, const SparkSpeculationLookupMatch *m, const uint32_t fbc[3])
{
	const float sfork = 1.0f - SparkSpeculationHazardAt(&eng->frame_model.classes[fbc[2]],
		&req->draft_hazards[fbc[2]], SparkSpeculationFrameDepthBucket(fbc[0] + 1u));
	float path = (bc->trunk_survival[fbc[0]] - bc->trunk_survival[fbc[0] + 1u]) * sfork;
	if (bc->model_rows == 0u && req->draft_match != 0u && eng->frame_model.classes[fbc[2]].frames != 0u) {
		const float w = (float)m->match_length / (float)(req->draft_match + m->match_length);
		const float alt = bc->trunk_survival[fbc[0]] * w * sfork * 0.5f / (float)(fbc[1] + 1u);
		if (alt > path)
			path = alt;
		if (path > bc->trunk_survival[fbc[0]] * 0.5f)
			path = bc->trunk_survival[fbc[0]] * 0.5f;
	}
	return path;
}

static uint32_t mbe_try_one_lkp_br(SparkModelBatchEngine *eng, SparkModelBatchRequestState *req,
	const MbeBranchCtx *bc, const SparkSpeculationLookupMatch *m, uint32_t branches)
{
	float surv[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t btoks[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	const uint32_t trunk = req->draft_trunk_rows;
	const uint32_t dist = bc->position - m->source_end;
	const uint32_t fcls = SparkSpeculationFrameClass(m->match_length, bc->sampled);
	uint32_t fork = 0u;
	uint32_t usable;
	uint32_t i;
	float path;
	if (dist == 0u || m->match_length < 4u || (bc->model_rows == 0u && m->source_end == req->draft_source_end))
		return 0u;
	while (fork < trunk && bc->tokens[m->source_end + 1u + (fork % dist)] == req->draft_tokens[fork])
		fork++;
	if (fork >= trunk || fork + 1u > bc->branch_cap)
		return 0u;
	usable = bc->branch_cap - fork;
	for (i = 0u; i < usable; i++) {
		const uint32_t tok = bc->tokens[m->source_end + 1u + ((fork + i) % dist)];
		if (mbe_tok_is_stop(eng, req, tok) != 0u) {
			usable = i;
			break;
		}
		btoks[i] = tok;
	}
	if (usable == 0u)
		return 0u;
	path = mbe_lkp_br_surv0(eng, req, bc, m, (const uint32_t[3]){ fork, branches, fcls });
	surv[0] = path;
	for (i = 1u; i < usable; i++) {
		path *= 1.0f - SparkSpeculationHazardAt(&eng->frame_model.classes[fcls], &req->draft_hazards[fcls],
			SparkSpeculationFrameDepthBucket(fork + 1u + i));
		surv[i] = path;
	}
	return mbe_tree_add_br(eng, req, bc, &(MbeBranchCand){btoks, surv, fork, fork + 1u, usable, fcls}) != 0u ? 1u : 0u;
}

static uint32_t mbe_cap_br_nbud(float token_ns, uint32_t nbud)
{
	if (nbud > SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS - 1u)
		nbud = SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS - 1u;
	if (token_ns >= 8000000.0f && nbud > SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 1u)
		nbud = SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 1u;
	return nbud;
}

static uint32_t mbe_prep_br_ctx(const SparkModelBatchEngine *eng, const SparkModelBatchPlan *plan,
	SparkModelBatchRequestState *req, const MbeAskSpec *sp, MbeBranchCtx *bc)
{
	const uint32_t trunk = req->draft_count;
	const uint32_t sampled = req->sampling.inverse_temperature != 0.0f ? 1u : 0u;
	const uint32_t mrows = req->model_draft_rows < trunk ? req->model_draft_rows : trunk;
	const uint32_t blk = eng->cache_block_token_count;
	const uint32_t blk_rem = blk != 0u ? blk - sp->position % blk : 0u;
	const uint32_t ctx = sp->position + 1u > plan->context ? sp->position + 1u : plan->context;
	uint32_t nbud;
	req->draft_tree = 0u;
	req->draft_trunk_rows = trunk;
	if (trunk == 0u)
		return 0u;
	mbe_init_trunk_surv(eng, req, (const uint32_t[3]){ trunk, mrows, sampled }, (float *)bc->trunk_survival);
	bc->token_ns = SparkSpeculationFrameTokenCost(&eng->frame_model, ctx);
	nbud = mbe_cap_br_nbud(bc->token_ns, bc->node_budget);
	if (eng->tree_capable == 0u || plan->lanes != 1u || req->sampling.logprobs != 0u)
		return 0u;
	if (blk_rem < 3u || nbud <= trunk)
		return 0u;
	bc->plan = plan;
	bc->tokens = sp->tokens;
	bc->position = sp->position;
	bc->context = ctx;
	bc->sampled = sampled;
	bc->model_rows = mrows;
	if (blk_rem - 2u < bc->branch_cap)
		bc->branch_cap = blk_rem - 2u;
	bc->node_budget = nbud;
	bc->branch_min = SPARK_MODEL_BATCH_TREE_BRANCH_MIN_CONFIDENCE;
	if (eng->draft_min_confidence < bc->branch_min)
		bc->branch_min = eng->draft_min_confidence;
	bc->wait_ns = 0.0f;
	if (mrows != 0u && eng->model_draft_rounds != 0u)
		bc->wait_ns = (float)eng->model_draft_wait_us * 1000.0f / (float)eng->model_draft_rounds;
	return 1u;
}

static uint32_t mbe_plan_brs_impl(SparkModelBatchEngine *eng, const SparkModelBatchPlan *plan,
	SparkModelBatchRequestState *req, const MbeAskSpec *sp, const MbeRankedView *rv)
{
	SparkSpeculationLookupMatch local_m[SPARK_MODEL_BATCH_TREE_LOOKUP_ALTERNATES + 1u];
	float tsurv[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE + 1u];
	const uint32_t trunk = req->draft_count;
	const SparkSpeculationLookupMatch *act = local_m;
	uint32_t mcnt = 0u;
	uint32_t branches = 0u;
	uint32_t c;
	MbeBranchCtx bc = { 0 };
	bc.trunk_survival = tsurv;
	bc.branch_cap = rv->depth_cap;
	bc.node_budget = rv->node_budget;
	if (mbe_prep_br_ctx(eng, plan, req, sp, &bc) == 0u)
		return 0u;
	if (rv->valid != 0u) {
		act = rv->matches;
		mcnt = rv->count;
	} else if (SparkSpeculationLookupIndexFindRanked(&req->lookup, sp->tokens,
		SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH, SPARK_MODEL_BATCH_LOOKUP_CANDIDATES,
		local_m, SPARK_MODEL_BATCH_TREE_LOOKUP_ALTERNATES + 1u, &mcnt) != SPARK_STATUS_OK) {
		mcnt = 0u;
	}
	for (c = 0u; c < mcnt && branches < SPARK_MODEL_BATCH_TREE_BRANCHES; c++)
		branches += mbe_try_one_lkp_br(eng, req, &bc, &act[c], branches);
	branches = mbe_plan_mdl_brs(eng, req, &bc, branches);
	if (branches != 0u)
		req->draft_tree = 1u;
	return req->draft_count - trunk;
}

#define SparkModelBatchPlanBranches(eng, pl, req, tok, pos, dc, nb, rm, rc, rv) \
	mbe_plan_brs_impl((eng), (pl), (req), &(MbeAskSpec){(tok), 0u, (pos), 0u, 0u}, \
		&(MbeRankedView){(rm), (rc), (rv), (dc), (nb)})

static uint32_t mbe_lane_dft_lim(const SparkModelBatchEngine * engine,
const SparkModelBatchRequestState * request, uint32_t draft_limit, uint32_t * position_out) {
	uint32_t position, limit, checkpoint_remaining;
	if (engine->verify_capable == 0u || request->sampling.logprobs != 0u || request->drafts_disabled != 0u ||
		draft_limit == 0u) return (0u);
	position = request->prompt_token_count + request->generated_token_count - 1u;
	limit = draft_limit;
	if (request->output_token_budget - request->generated_token_count - 1u < limit) limit = request->
		output_token_budget - request->generated_token_count - 1u;
	if (engine->context_tokens < position + 2u) return (0u);
	if (engine->context_tokens - position - 2u < limit) limit = engine->context_tokens - position - 2u;
	if (engine->adapter_descriptor->cache_checkpoint_token_count != 0u) {
		checkpoint_remaining = engine->adapter_descriptor->cache_checkpoint_token_count - position % engine->
			adapter_descriptor->cache_checkpoint_token_count;
		if (checkpoint_remaining < 2u) return (0u);
		if (checkpoint_remaining - 2u < limit) limit = checkpoint_remaining - 2u;
	}
	if (position_out != 0)
	*position_out = position;
	return (limit);
}

typedef struct MbeLkpRankedOut {
	SparkSpeculationLookupMatch *ranked;
	uint32_t *count;
	uint8_t need;
} MbeLkpRankedOut;

static uint32_t mbe_lkp_find_impl(const SparkModelBatchRequestState *req, const uint32_t *tokens,
	SparkSpeculationLookupMatch *match_out, const MbeLkpRankedOut *ro)
{
	SparkSpeculationLookupMatch local[2];
	SparkSpeculationLookupMatch *buf = ro->need != 0u ? ro->ranked : local;
	const uint32_t cap = ro->need != 0u ? SPARK_MODEL_BATCH_TREE_LOOKUP_ALTERNATES + 1u : 2u;
	uint32_t cnt = 0u;
	uint32_t i;
	if (ro->need == 0u && req->draft_rejected_source == UINT32_MAX) {
		return SparkSpeculationLookupIndexFind(&req->lookup, tokens, SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH,
			SPARK_MODEL_BATCH_LOOKUP_CANDIDATES, match_out) == SPARK_STATUS_OK ? 1u : 0u;
	}
	if (SparkSpeculationLookupIndexFindRanked(&req->lookup, tokens, SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH,
		SPARK_MODEL_BATCH_LOOKUP_CANDIDATES, buf, cap, &cnt) != SPARK_STATUS_OK || cnt == 0u)
		return 0u;
	if (ro->count != 0)
		*ro->count = cnt;
	for (i = 0u; i < cnt; i++) {
		if (buf[i].source_end != req->draft_rejected_source) {
			*match_out = buf[i];
			return 1u;
		}
	}
	return 0u;
}

#define SparkModelBatchLookupFind(req, tok, out, rnk, cnt, need) \
	mbe_lkp_find_impl((req), (tok), (out), &(MbeLkpRankedOut){(rnk), (cnt), (uint8_t)(need)})

static uint32_t mbe_scan_back_gram(const uint32_t *tokens, uint32_t pos, const uint32_t ml_fl_cp[3],
	uint32_t *limit_io, SparkSpeculationLookupMatch *match)
{
	uint32_t scan;
	for (scan = pos - 1u;; scan--) {
		if (tokens[scan] == tokens[pos] && (ml_fl_cp[0] == 1u || tokens[scan - 1u] == tokens[pos - 1u])) {
			match->source_end = scan;
			match->match_length = ml_fl_cp[0];
			if (*limit_io > ml_fl_cp[2])
				*limit_io = ml_fl_cp[2];
			return 1u;
		}
		if (scan == ml_fl_cp[1])
			break;
	}
	return 0u;
}

static uint32_t mbe_scan_short_gram(const SparkModelBatchEngine *eng, const uint32_t *tokens,
	uint32_t pos, uint32_t *limit_io, SparkSpeculationLookupMatch *match)
{
	const float tcost = SparkSpeculationFrameTokenCost(&eng->frame_model, pos + 1u);
	const uint32_t fl2 = pos > 4096u ? pos - 4096u : 1u;
	const uint32_t fl1 = pos > 512u ? pos - 512u : 0u;
	if (eng->draft_bridge != 0 || pos < 3u || !(tcost >= 50.0e6f))
		return 0u;
	if (mbe_scan_back_gram(tokens, pos, (const uint32_t[3]){ 2u, fl2, 4u }, limit_io, match) != 0u)
		return 1u;
	if (!(tcost >= 100.0e6f))
		return 0u;
	return mbe_scan_back_gram(tokens, pos, (const uint32_t[3]){ 1u, fl1, 1u }, limit_io, match);
}

static uint32_t mbe_calc_run_min(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	uint32_t src_end, uint32_t limit, uint32_t ctx)
{
	const uint32_t rcap = limit < 16u ? limit : 16u;
	const uint32_t dbl = 2u * req->draft_run_drafts < rcap ? 2u * req->draft_run_drafts : rcap;
	const uint32_t thresh = eng->model_draft_frames == 0u ? 8u : 4u;
	const float max_ratio = req->draft_run_drafts <= thresh ? 3.2f : SPARK_MODEL_BATCH_RUN_DOUBLE_MAX_RATIO;
	float c_ns;
	float d_ns;
	if (req->draft_run_drafts == 0u || src_end != req->draft_run_source || dbl == 0u)
		return 0u;
	c_ns = SparkSpeculationFrameTokenCost(&eng->frame_model, ctx);
	d_ns = SparkSpeculationFrameCost(&eng->frame_model, dbl + 1u, ctx);
	if (c_ns == 0.0f || d_ns == 0.0f || d_ns <= max_ratio * c_ns)
		return dbl;
	return 0u;
}

static uint32_t mbe_choose_lkp_frame(SparkModelBatchEngine *eng, const SparkModelBatchPlan *plan,
	SparkModelBatchRequestState *req, const SparkSpeculationLookupMatch *match, uint32_t pos_lim[2])
{
	const uint32_t pos = pos_lim[0];
	uint32_t limit = pos_lim[1];
	const uint32_t slot = (uint32_t)(req - eng->requests);
	const uint32_t *tokens = SparkModelBatchRequestTokens(eng, slot);
	const uint32_t dist = pos - match->source_end;
	SparkSpeculationFrameRequest frame = { 0 };
	SparkSpeculationFrameChoice choice;
	uint32_t i;
	if (dist == 0u)
		return 0u;
	for (i = 0u; i < limit; i++) {
		if (mbe_tok_is_stop(eng, req, tokens[match->source_end + 1u + (i % dist)]) != 0u) {
			limit = i;
			break;
		}
	}
	if (limit == 0u)
		return 0u;
	frame.feasible = limit;
	frame.lanes = plan->lanes;
	frame.base_rows = plan->base_rows;
	frame.base_tokens = plan->base_tokens;
	frame.proven_drafts = req->draft_proven;
	frame.context = pos + 1u > plan->context ? pos + 1u : plan->context;
	frame.minimum = mbe_calc_run_min(eng, req, match->source_end, limit, frame.context);
	frame.match_length = match->match_length;
	frame.sampled = req->sampling.inverse_temperature != 0.0f ? 1u : 0u;
	frame.cost_cap_ns = plan->cost_cap_ns;
	req->draft_class = SparkSpeculationFrameClass(frame.match_length, frame.sampled);
	SparkSpeculationFrameChoose(&eng->frame_model, &req->draft_hazards[req->draft_class], &frame, &choice);
	if (choice.drafts == 0u)
		return 0u;
	for (i = 0u; i < choice.drafts; i++)
		req->draft_tokens[i] = tokens[match->source_end + 1u + (i % dist)];
	req->draft_count = choice.drafts;
	req->draft_source_end = match->source_end;
	req->draft_match = match->match_length;
	req->draft_expected = choice.expected_tokens;
	req->draft_frame_ns = choice.frame_ns;
	return choice.drafts;
}

static void mbe_cap_bg_plan(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	uint32_t pos, SparkModelBatchPlan *plan)
{
	if (req->priority >= eng->served_priority)
		return;
	const uint32_t cctx = pos + 1u > plan->context ? pos + 1u : plan->context;
	const float chain = 8.0f * SparkSpeculationFrameTokenCost(&eng->frame_model, cctx);
	if (chain != 0.0f && (plan->cost_cap_ns == 0.0f || chain < plan->cost_cap_ns))
		plan->cost_cap_ns = chain;
}

static void mbe_apply_prior_cap(const SparkModelBatchEngine *eng, const SparkModelBatchRequestState *req,
	uint32_t lanes, uint32_t pos, uint32_t caps[3])
{
	if (lanes != 1u || req->high_prior_alpha == 0u)
		return;
	if (!(SparkSpeculationFrameTokenCost(&eng->frame_model, pos + 1u) >= 10.0e6f))
		return;
	const uint32_t cap = req->high_prior_alpha;
	if (caps[0] > cap)
		caps[0] = cap;
	if (caps[1] > cap)
		caps[1] = cap;
	if (caps[2] > cap)
		caps[2] = cap;
}

static uint32_t SparkModelBatchPlanDraft(SparkModelBatchEngine *eng, const SparkModelBatchPlan *shared,
	SparkModelBatchRequestState *req, uint32_t slot, uint32_t draft_limit)
{
	SparkSpeculationLookupMatch match;
	SparkSpeculationLookupMatch ranked[SPARK_MODEL_BATCH_TREE_LOOKUP_ALTERNATES + 1u];
	SparkModelBatchPlan plan = *shared;
	const uint32_t *tokens = SparkModelBatchRequestTokens(eng, slot);
	uint32_t pos = 0u;
	uint32_t caps[3];
	uint32_t rcnt = 0u;
	uint32_t rvalid;
	uint32_t found;
	req->draft_count = 0u;
	req->draft_tree = 0u;
	req->trace_draft_wait_ns = 0.0f;
	caps[0] = mbe_lane_dft_lim(eng, req, draft_limit, &pos);
	if (caps[0] == 0u)
		return 0u;
	caps[1] = caps[0];
	caps[2] = draft_limit;
	mbe_cap_bg_plan(eng, req, pos, &plan);
	rvalid = (eng->tree_capable != 0u && plan.lanes == 1u && req->sampling.logprobs == 0u) ? 1u : 0u;
	found = SparkModelBatchLookupFind(req, tokens, &match, ranked, &rcnt, rvalid);
	if (found == 0u && plan.lanes == 1u)
		found = mbe_scan_short_gram(eng, tokens, pos, &caps[0], &match);
	if (found == 0u || (eng->draft_bridge != 0 && match.match_length < SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH)) {
		const uint32_t can_mdl = (eng->draft_bridge != 0 && plan.allow_model_drafts != 0u &&
			plan.lanes <= SPARK_MODEL_BATCH_MODEL_DRAFT_LANES) ? 1u : 0u;
		const uint32_t cnt = can_mdl != 0u ? mbe_plan_mdl_dft(eng, &plan, req, slot, tokens, pos, caps[0]) : 0u;
		return cnt != 0u
			? cnt + SparkModelBatchPlanBranches(eng, &plan, req, tokens, pos, caps[1], caps[2], ranked, rcnt, rvalid)
			: 0u;
	}
	mbe_apply_prior_cap(eng, req, plan.lanes, pos, caps);
	uint32_t pl[2] = { pos, caps[0] };
	const uint32_t ch = mbe_choose_lkp_frame(eng, &plan, req, &match, pl);
	return ch != 0u
		? ch + SparkModelBatchPlanBranches(eng, &plan, req, tokens, pos, caps[1], caps[2], ranked, rcnt, rvalid)
		: 0u;
}
