#ifndef SPARKPIPE_STAGE_SERVING_ROWS_H
#define SPARKPIPE_STAGE_SERVING_ROWS_H

#include "stage_serving_config.h"

typedef struct StageServingCompleteArgs {
	const SparkModelServingSubmission *submission;
	uint32_t rows, active, steps, distribution_count, logprob_stride;
	const uint32_t *kept;
	const SparkSamplingLogprob *distribution_logprobs;
	uint64_t started_ns;
} StageServingCompleteArgs;

static uint32_t StageServingSlotSeen(uint64_t *seen, uint32_t words, uint32_t slot)
{
	uint32_t w = slot >> 6;
	uint64_t bit = UINT64_C(1) << (slot & 63u);
	if (w >= words)
		return 2u;
	if (seen[w] & bit)
		return 1u;
	seen[w] |= bit;
	return 0u;
}

static uint32_t StageServingSlotDup(uint64_t *seen, uint32_t words,
	const SparkModelServingLane *lanes, uint32_t lane, uint32_t slot)
{
	if (words <= 64u)
		return StageServingSlotSeen(seen, words, slot) ? 1u : 0u;
	for (uint32_t i = 0u; i < lane; ++i) {
		if (lanes[i].resident_sequence_slot == slot)
			return 1u;
	}
	return 0u;
}

static SparkStatus StageServingReleaseSlots(const SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t *slots)
{
	uint64_t seen[64] = {0};
	uint32_t cnt = sub->active_sequence_count, rcap = StageServingResidentCap(s);
	uint32_t words = (rcap + 63u) >> 6;
	if (sub->row_count || cnt > SPARK_STAGE_SERVING_MAX_LANES || cnt > rcap)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cnt && (!sub->lanes || sub->lane_count < cnt))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t i = 0u; i < cnt; ++i) {
		uint32_t slot = sub->lanes[i].resident_sequence_slot;
		if (slot >= rcap || StageServingSlotDup(seen, words, sub->lanes, i, slot))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (slots)
			slots[i] = slot;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingValidateSubmission(void *adapter_state,
	const SparkModelServingSubmission *sub)
{
	SparkStageServingState *s = adapter_state;
	if (!s || !sub || sub->control_generation < atomic_load_explicit(&s->reset_generation, memory_order_acquire))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!SparkModelServingWorkKindUsesRows(sub->work_kind)) {
		if (sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE &&
			sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH)
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		return StageServingReleaseSlots(s, sub, 0);
	}
	if (!sub->row_count || sub->row_count > s->max_rows)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (!sub->row_sequence_ids || !sub->lanes || sub->lane_count < sub->active_sequence_count)
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if (sub->row_count > s->max_shared_rows &&
		(sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL || sub->active_sequence_count != 1u))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static void StageServingCompletionHeader(const SparkModelServingSubmission *s,
	uint32_t accepted, SparkModelServingCompletion *c)
{
	*c = (SparkModelServingCompletion){
		.abi_version = s->abi_version, .descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES,
		.submission_id = s->submission_id, .request_id = s->request_id,
		.sequence_id = s->sequence_id, .sequence_position = s->sequence_position,
		.control_generation = s->control_generation, .transaction_id = s->transaction_id,
		.dispatch_generation = s->dispatch_generation, .request_generation = s->request_generation,
		.step_generation = s->step_generation, .residency = s->residency,
		.accepted_token_count = accepted
	};
}

static SparkStatus StageServingGroupTree(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t rows, uint32_t lanes)
{
	SparkSpeculationTreeLayout lay;
	uint32_t *slots = StageServingSlotsHost(s), *par = StageServingParentHost(s);
	uint32_t *fork = StageServingMetaWords(s, STAGE_SERVING_SMALL_FORK_OFF, &s->fork_host);
	uint32_t *off = StageServingMetaWords(s, STAGE_SERVING_SMALL_OFFSET_OFF, &s->offset_host);
	uint32_t *loads = StageServingMetaWords(s, STAGE_SERVING_SMALL_LOADS_OFF, &s->loads_host);
	uint32_t *saves = StageServingMetaWords(s, STAGE_SERVING_SMALL_SAVES_OFF, &s->saves_host);
	if (lanes != 1u || !sub->row_parent_rows || !sub->row_slots || !sub->token_ids)
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if (rows > SPARK_SPECULATION_TREE_FRAME_MAX_ROWS ||
		SparkSpeculationTreeLayoutBuild(sub->row_parent_rows, sub->token_ids, rows,
			(uint32_t)sub->lanes[0].sequence_position, s->model->tree_slot_grain, &lay) ||
		SparkSpeculationTreeLayoutMatches(&lay, sub->row_positions, sub->row_slots, rows))
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	for (uint32_t i = 0u; i < rows; ++i) {
		uint32_t p = sub->row_parent_rows[i];
		slots[i] = lay.row[i].slot;
		fork[i] = lay.row[i].fork_position;
		off[i] = lay.row[i].slot_offset;
		par[i] = p;
		loads[i] = (i && lay.row[i].branch != lay.row[p].branch) ? lay.row[i].branch : 0u;
		saves[i] = 0u;
	}
	for (uint32_t i = 1u; i < rows; ++i) {
		if (loads[i])
			saves[sub->row_parent_rows[i]] |= 1u << (loads[i] - 1u);
	}
	StageServingContextHost(s)[StageServingSeqslotHost(s)[0]] = lay.context;
	s->tree_frame = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingAssignLaneSlots(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t lanes)
{
	uint64_t seen[64] = {0};
	uint32_t *tgt = StageServingWords(&s->target_host), *slots = StageServingSeqslotHost(s);
	uint32_t rcap = StageServingResidentCap(s), words = (rcap + 63u) >> 6;
	for (uint32_t i = 0u; i < lanes; ++i) {
		uint32_t slot = sub->lanes ? sub->lanes[i].resident_sequence_slot : i;
		uint32_t dup = sub->lanes ? StageServingSlotDup(seen, words, sub->lanes, i, slot) : 0u;
		slots[i] = slot;
		tgt[i] = sub->lanes ? sub->lanes[i].state_target_token_count : 0u;
		if (slot >= rcap || dup)
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingScatterRows(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t rows, uint32_t lanes)
{
	uint32_t *pos = StageServingPosHost(s), *ctx = StageServingContextHost(s);
	uint32_t *rslot = StageServingStateHost(s), *beg = StageServingRunsHost(s);
	uint32_t *ord = StageServingOrderHost(s), *slots = StageServingSeqslotHost(s);
	uint32_t cur[SPARK_STAGE_SERVING_MAX_LANES];
	uint32_t idx = (sub->lanes && sub->row_lane_indices) ? 1u : 0u;
	for (uint32_t i = 0u; i < rows; ++i) {
		uint32_t l = idx ? sub->row_lane_indices[i] : i;
		if (l >= lanes || sub->row_positions[i] >= UINT32_MAX)
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		pos[i] = (uint32_t)sub->row_positions[i];
		rslot[i] = slots[l];
		if (pos[i] + 1u > ctx[slots[l]])
			ctx[slots[l]] = pos[i] + 1u;
		beg[l + 1u]++;
	}
	for (uint32_t l = 0u; l < lanes; ++l) {
		if (!beg[l + 1u])
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		beg[l + 1u] += beg[l];
		cur[l] = beg[l];
	}
	for (uint32_t i = 0u; i < rows; ++i)
		ord[cur[idx ? sub->row_lane_indices[i] : i]++] = i;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingGroupRows(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t rows, uint32_t *active_out)
{
	uint32_t cap = s->runner_config.max_active_sequence_count, rcap = StageServingResidentCap(s);
	uint32_t lanes = sub->lanes ? sub->active_sequence_count : rows;
	if (!rows || rows > s->max_rows || !lanes || lanes > rows)
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if (lanes > cap || lanes > SPARK_STAGE_SERVING_MAX_LANES || !sub->row_positions)
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	s->small_frame = (rows <= STAGE_SERVING_SMALL_ROWS && rcap <= STAGE_SERVING_SMALL_LANES &&
		s->small_meta_host.host && s->small_meta_device.device) ? 1u : 0u;
	memset(StageServingContextHost(s), 0, (uint64_t)rcap * sizeof(uint32_t));
	memset(StageServingRunsHost(s), 0, ((uint64_t)lanes + 1u) * sizeof(uint32_t));
	if (StageServingAssignLaneSlots(s, sub, lanes) || StageServingScatterRows(s, sub, rows, lanes))
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	s->tree_frame = 0u;
	if (sub->lanes && (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) &&
		StageServingGroupTree(s, sub, rows, lanes))
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	*active_out = lanes;
	return SPARK_STATUS_OK;
}

static void StageServingContinuityRows(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t rows, uint32_t active)
{
	const uint32_t *beg = StageServingRunsHost(s), *ord = StageServingOrderHost(s);
	const uint32_t *slots = StageServingSeqslotHost(s), *stbl = StageServingSlotsHost(s);
	const uint32_t *ctx = StageServingContextHost(s);
	uint32_t out = active;
	for (uint32_t l = 0u; l < active; ++l) {
		uint32_t r = ord[beg[l]];
		s->row_slots[l] = slots[l];
		s->row_sequence_ids[l] = sub->row_sequence_ids[r];
		s->row_positions[l] = s->tree_frame ? stbl[r] : sub->row_positions[r];
		s->lane_contexts[l] = s->tree_frame ? ctx[slots[l]] : 0u;
	}
	for (uint32_t l = 0u; l < active; ++l) {
		for (uint32_t c = beg[l] + 1u; c < beg[l + 1u] && out < rows; ++c, ++out) {
			uint32_t r = ord[c];
			s->row_slots[out] = slots[l];
			s->row_sequence_ids[out] = sub->row_sequence_ids[r];
			s->row_positions[out] = s->tree_frame ? stbl[r] : sub->row_positions[r];
		}
	}
}

static SparkStatus StageServingVerifySteps(const SparkStageServingState *s,
	const SparkModelServingSubmission *sub, const SparkModelDriverFrame *f, uint32_t active)
{
	if (!s->runner.owns_final_head || !SparkStageRunnerVerifyCapable(&s->runner) ||
		(uint64_t)active * sub->tokens_per_sequence > SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (s->tree_frame && (active != 1u || !SparkStageRunnerTreeVerifyCapable(&s->runner)))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	uint32_t bad = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
	for (uint32_t i = 0u; i < f->cache_lane_count; ++i) {
		uint32_t fl = f->cache_lanes[i].flags;
		if (!(fl & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY) || (fl & bad))
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingChainSteps(const SparkStageServingState *s,
	const SparkModelServingSubmission *sub, const SparkModelDriverFrame *f,
	uint32_t active, uint32_t *steps_out)
{
	if (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) {
		*steps_out = 1u;
		return StageServingVerifySteps(s, sub, f, active);
	}
	uint32_t rows = sub->row_count, steps = sub->tokens_per_sequence > 1u ? sub->tokens_per_sequence : 1u;
	*steps_out = steps;
	if (steps == 1u)
		return SPARK_STATUS_OK;
	if (sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE || rows != active)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ((uint64_t)rows * steps > s->max_rows || !s->runner.owns_final_head)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	uint32_t bad = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
	for (uint32_t i = 0u; i < f->cache_lane_count; ++i) {
		if (f->cache_lanes[i].flags & bad)
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	const uint32_t *pos = StageServingPosHost(s);
	uint32_t blk = StageServingDescriptor.cache_block_token_count;
	for (uint32_t i = 0u; i < rows; ++i) {
		if ((pos[i] % blk) + steps > blk)
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

static void StageServingWaveHost(SparkStageServingState *s, const uint64_t *m)
{
	SparkStageKvRecurrentCounters rc;
	for (uint32_t i = 0u; i < 5u; ++i)
		s->wave_host_ns[i] += m[i + 1u] - m[i];
	if (++s->wave_host_count < 16u)
		return;
	SparkStageKvBindingTakeRecurrentCounters(&s->kv, &rc);
	double d = s->wave_host_count * 1e6;
	fprintf(stderr, "STAGE-WAVE-HOST tag=%s rank=%u waves=%u admit=%.1f submit=%.1f sync=%.1f\n",
		s->model->module_tag, s->runner_config.tp_rank, s->wave_host_count,
		s->wave_host_ns[0] / d, s->wave_host_ns[1] / d, s->wave_host_ns[4] / d);
	memset(s->wave_host_ns, 0, sizeof(s->wave_host_ns));
	s->wave_host_count = 0u;
}

static void StageServingChainHost(SparkStageServingState *s, const uint64_t *m, uint32_t steps)
{
	for (uint32_t i = 0u; i < 5u; ++i)
		s->chain_host_ns[i] += m[i + 1u] - m[i];
	s->chain_host_steps += steps;
	if (++s->chain_host_count < 64u)
		return;
	double d = s->chain_host_count * 1e6;
	fprintf(stderr, "STAGE-CHAIN-HOST tag=%s rank=%u chains=%u mean_steps=%.1f admit_ms=%.2f submit_ms=%.2f\n",
		s->model->module_tag, s->runner_config.tp_rank, s->chain_host_count,
		(double)s->chain_host_steps / s->chain_host_count, s->chain_host_ns[0] / d, s->chain_host_ns[1] / d);
	memset(s->chain_host_ns, 0, sizeof(s->chain_host_ns));
	s->chain_host_steps = 0u;
	s->chain_host_count = 0u;
}

static void StageServingVerifyHost(SparkStageServingState *s, const uint64_t *m, uint64_t keep_ns, uint32_t rows)
{
	static const char *const names[4] = { "2-4", "5-8", "9-16", "17+" };
	uint32_t b = rows <= 4u ? 0u : (rows <= 8u ? 1u : (rows <= 16u ? 2u : 3u));
	uint64_t *ns = s->verify_host_ns[b];
	for (uint32_t i = 0u; i < 4u; ++i)
		ns[i] += m[i + 1u] - m[i];
	ns[4] += keep_ns;
	ns[5] += m[5] - m[4] - keep_ns;
	s->verify_host_rows[b] += rows;
	if (++s->verify_host_count[b] < 16u)
		return;
	double d = s->verify_host_count[b] * 1e6;
	fprintf(stderr, "STAGE-VERIFY-HOST tag=%s rank=%u rows=%s frames=%u keep_ms=%.2f finish_ms=%.2f\n",
		s->model->module_tag, s->runner_config.tp_rank, names[b], s->verify_host_count[b], ns[4] / d, ns[5] / d);
	memset(ns, 0, sizeof(s->verify_host_ns[b]));
	s->verify_host_rows[b] = 0u;
	s->verify_host_count[b] = 0u;
}

static void StageServingDispatchTree(const SparkStageServingState *s, SparkStageRunnerDispatch *d)
{
	d->tree = 1u;
	d->slots = StageServingMetaDev(s, STAGE_SERVING_SMALL_SLOTS_OFF, &s->slots_device);
	d->fork_positions = StageServingMetaDev(s, STAGE_SERVING_SMALL_FORK_OFF, &s->fork_device);
	d->slot_offsets = StageServingMetaDev(s, STAGE_SERVING_SMALL_OFFSET_OFF, &s->offset_device);
	d->parent_rows = StageServingMetaDev(s, STAGE_SERVING_SMALL_PARENT_OFF, &s->parent_device);
	d->state_loads = StageServingMetaDev(s, STAGE_SERVING_SMALL_LOADS_OFF, &s->loads_device);
	d->state_saves = StageServingMetaDev(s, STAGE_SERVING_SMALL_SAVES_OFF, &s->saves_device);
	d->host_slots = StageServingSlotsHost(s);
	d->host_parent_rows = StageServingParentHost(s);
}

static void StageServingBuildDispatch(const SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t active, uint32_t steps,
	SparkStageRunnerDispatch *d)
{
	const uint32_t *sh = StageServingStateHost(s), *ch = StageServingContextHost(s);
	uint32_t rcap = StageServingResidentCap(s);
	uint32_t gseq = active == 1u ? sh[0] : 0u;
	uint32_t pre = sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ? 1u : 0u;
	uint32_t vfl = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY)
		? SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY : 0u;
	uint32_t flags = pre ? SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL : vfl;
	if (pre && (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_DEFER))
		flags |= SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER;
	*d = (SparkStageRunnerDispatch){
		.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION, .descriptor_bytes = sizeof(*d),
		.flags = flags, .request_id = sub->request_id, .sequence_id = sub->sequence_id,
		.sequence_position = sub->sequence_position, .deadline_time_ns = sub->deadline_time_ns,
		.row_count = sub->row_count, .active_sequence_count = active, .token_ids = sub->token_ids,
		.positions = StageServingMetaDev(s, STAGE_SERVING_SMALL_POS_OFF, &s->positions_device),
		.context_length = StageServingMetaDev(s, STAGE_SERVING_SMALL_CTX_OFF, &s->context_device),
		.sequence_of_row = StageServingMetaDev(s, STAGE_SERVING_SMALL_STATE_OFF, &s->state_device),
		.sequence_row_begin = StageServingMetaDev(s, STAGE_SERVING_SMALL_RUNS_OFF, &s->runs_device),
		.sequence_row_indices = StageServingMetaDev(s, STAGE_SERVING_SMALL_ORDER_OFF, &s->order_device),
		.recurrent_index = StageServingMetaDev(s, STAGE_SERVING_SMALL_SEQSLOT_OFF, &s->seqslot_device),
		.gather_sequence = gseq,
		.gather_context = (active == 1u && gseq < rcap) ? ch[gseq] : 0u,
		.hidden_input_bf16 = sub->hidden_input_address, .hidden_input_bytes = sub->hidden_input_bytes,
		.hidden_output_bf16 = sub->hidden_output_address, .hidden_output_bytes = sub->hidden_output_bytes,
		.sideband_input = sub->boundary_sideband_input_address,
		.sideband_input_bytes = sub->boundary_sideband_input_bytes,
		.sideband_output = sub->boundary_sideband_output_address,
		.sideband_output_bytes = sub->boundary_sideband_output_bytes,
		.output_token_ids = StageServingAddress(&s->output_tokens),
		.output_scores = StageServingAddress(&s->output_scores), .chain_steps = steps,
		.host_positions = StageServingPosHost(s), .host_sequence_of_row = sh,
		.host_state_target = StageServingWords(&s->target_host)
	};
	if (s->tree_frame)
		StageServingDispatchTree(s, d);
}

static void StageServingFillVerifyTokens(const SparkStageServingState *s,
	const StageServingCompleteArgs *a, SparkModelServingCompletion *c)
{
	const uint32_t *runs = StageServingRunsHost(s), *ord = StageServingOrderHost(s);
	const uint32_t *th = StageServingWords(&s->tokens_host);
	uint32_t stride = a->submission->tokens_per_sequence;
	const uint32_t *src = s->tree_frame ? s->path_rows : ord;
	c->tokens_per_sequence = stride;
	c->token_count = a->active * stride;
	for (uint32_t i = 0u; i < a->active; ++i) {
		uint32_t base = s->tree_frame ? 0u : runs[i];
		for (uint32_t w = 0u; w < stride; ++w)
			c->token_ids[i * stride + w] = w < a->kept[i] ? th[src[base + w]] : SPARK_MODEL_SERVING_NO_TOKEN;
	}
}

static void StageServingFillCompleteTokens(const SparkStageServingState *s,
	const StageServingCompleteArgs *a, SparkModelServingCompletion *c)
{
	const uint32_t *runs = StageServingRunsHost(s), *ord = StageServingOrderHost(s);
	const uint32_t *th = StageServingWords(&s->tokens_host);
	c->completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS;
	if (a->kept) {
		StageServingFillVerifyTokens(s, a, c);
		return;
	}
	c->tokens_per_sequence = a->steps;
	c->token_count = a->active * a->steps;
	for (uint32_t i = 0u; i < a->active; ++i) {
		uint32_t tail = ord[runs[i + 1u] - 1u];
		for (uint32_t st = 0u; st < a->steps &&
			i * a->steps + st < SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT; ++st)
			c->token_ids[i * a->steps + st] = th[st * a->rows + tail];
	}
	c->logprob_stride = a->logprob_stride;
	c->logprob_entry_count = c->token_count * a->logprob_stride;
	for (uint32_t e = 0u; a->logprob_stride && e < a->distribution_count; ++e)
		memcpy(&c->logprobs[(uint64_t)s->distribution_lanes[e] * a->logprob_stride],
			&a->distribution_logprobs[(uint64_t)e * SPARK_SAMPLING_MAX_LOGPROBS],
			(uint64_t)s->distribution_rules[e].logprobs * sizeof(SparkSamplingLogprob));
}

static SparkStatus StageServingComplete(SparkStageServingState *s, const StageServingCompleteArgs *a)
{
	SparkModelServingCompletion c;
	uint64_t cap_ns = SparkStageRunnerTakeCaptureNs(&s->runner);
	uint64_t el_ns = SparkMonotonicNs() - a->started_ns;
	StageServingCompletionHeader(a->submission, a->rows, &c);
	if (cap_ns)
		c.service_time_ns = el_ns > cap_ns ? el_ns - cap_ns : 1u;
	if (s->runner.owns_final_head)
		StageServingFillCompleteTokens(s, a, &c);
	s->completion_function(s->completion_context, &c);
	return SPARK_STATUS_OK;
}

static void StageServingPublishHost(SparkStageServingState *s, uint64_t el_ns, uint32_t lanes)
{
	s->publish_host_ns += el_ns;
	s->publish_host_lanes += lanes;
	if (++s->publish_host_count < 16u)
		return;
	fprintf(stderr, "STAGE-PUBLISH-HOST tag=%s rank=%u publish_frames=%u publish_ms=%.2f\n",
		s->model->module_tag, s->runner_config.tp_rank, s->publish_host_count,
		(double)s->publish_host_ns / s->publish_host_count / 1e6);
	s->publish_host_ns = 0u;
	s->publish_host_lanes = 0u;
	s->publish_host_count = 0u;
}

static SparkStatus StageServingResetUnbound(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, const uint32_t *slots)
{
	uint32_t rst[SPARK_STAGE_SERVING_MAX_LANES], cnt = 0u;
	uint32_t rel = sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE ? 1u : 0u;
	for (uint32_t l = 0u; l < sub->active_sequence_count; ++l) {
		if (rel || !atomic_load_explicit(&s->kv.lane_bound[slots[l]], memory_order_acquire))
			rst[cnt++] = slots[l];
	}
	return cnt ? SparkStageRunnerResetSlots(&s->runner, rst, cnt) : SPARK_STATUS_OK;
}

static SparkStatus StageServingAddLaneDist(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t lane, uint32_t verify, uint32_t *cnt)
{
	const uint32_t *runs = StageServingRunsHost(s), *ord = StageServingOrderHost(s);
	if (!SparkSamplingRuleNeedsDistribution(&sub->lanes[lane].sampling))
		return SPARK_STATUS_OK;
	for (uint32_t c = verify ? runs[lane] : runs[lane + 1u] - 1u; c < runs[lane + 1u]; ++c) {
		if (*cnt >= SPARK_STAGE_SERVING_MAX_ROWS)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		s->distribution_rows[*cnt] = ord[c];
		s->distribution_positions[*cnt] = StageServingPosHost(s)[ord[c]];
		s->distribution_rules[*cnt] = sub->lanes[lane].sampling;
		s->distribution_lanes[(*cnt)++] = lane;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingBuildDistributions(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t active, uint32_t *cnt_out, uint32_t *stride_out)
{
	uint32_t verify = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) ? 1u : 0u;
	uint32_t cnt = 0u, stride = 0u;
	if (s->runner.owns_final_head && sub->lanes) {
		for (uint32_t l = 0u; l < active; ++l) {
			if (StageServingAddLaneDist(s, sub, l, verify, &cnt))
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			if (sub->lanes[l].sampling.logprobs > stride)
				stride = sub->lanes[l].sampling.logprobs;
		}
	}
	if (stride && (verify || sub->tokens_per_sequence > 1u || cnt > SPARK_STAGE_SERVING_MAX_LANES))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	*cnt_out = cnt;
	*stride_out = stride;
	return SPARK_STATUS_OK;
}

static void StageServingReleaseDeferredSaves(SparkStageServingState *s, uint32_t dflags,
	SparkStatus st, SparkStatus fin)
{
	if (!s->saves_held || (dflags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER))
		return;
	if (!st && !fin && !SparkStageKvBindingHoldSaves(&s->kv, 0u)) {
		s->saves_held = 0u;
		return;
	}
	s->streamed_failed = 1u;
	ServingLog(s, "deferred prefill wave failed; restart lane with KV wiped");
}

static void StageServingRecordTimings(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, const uint64_t *m, uint64_t keep_ns, uint32_t steps)
{
	if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL)
		StageServingWaveHost(s, m);
	else if (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY)
		StageServingVerifyHost(s, m, keep_ns, sub->row_count);
	else if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE)
		StageServingChainHost(s, m, steps);
}

#endif
