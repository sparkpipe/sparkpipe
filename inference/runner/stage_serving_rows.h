#ifndef SPARKPIPE_STAGE_SERVING_ROWS_H
#define SPARKPIPE_STAGE_SERVING_ROWS_H

#include "stage_serving_config.h"

typedef struct StageServingCompleteArgs {
	const SparkModelServingSubmission *submission;
	uint32_t rows;
	uint32_t active;
	uint32_t steps;
	const uint32_t *kept;
	uint32_t distribution_count;
	const SparkSamplingLogprob *distribution_logprobs;
	uint32_t logprob_stride;
	uint64_t started_ns;
} StageServingCompleteArgs;

typedef struct StageServingFinishArgs {
	uint32_t active;
	const uint32_t *lane_slots;
	uint8_t *bound;
	uint64_t *sequence_ids;
	uint64_t *next_positions;
	uint32_t extra_tokens;
	uint32_t verify;
	SparkStatus status;
} StageServingFinishArgs;

static uint32_t StageServingSlotSeen(uint64_t *seen, uint32_t words, uint32_t slot)
{
	const uint32_t word = slot >> 6;
	const uint64_t bit = UINT64_C(1) << (slot & 63u);
	if ( word >= words )
		return 2u;
	if ( (seen[word] & bit) != 0u )
		return 1u;
	seen[word] |= bit;
	return 0u;
}

static uint32_t StageServingSlotDup(uint64_t *seen, uint32_t words,
	const SparkModelServingLane *lanes, uint32_t lane, uint32_t slot)
{
	if ( words <= 64u )
		return StageServingSlotSeen(seen, words, slot) != 0u ? 1u : 0u;
	for ( uint32_t earlier = 0u; earlier < lane; ++earlier ) {
		if ( lanes[earlier].resident_sequence_slot == slot )
			return 1u;
	}
	return 0u;
}

static SparkStatus StageServingReleaseSlots(const SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t *slots)
{
	uint64_t seen[64] = {0};
	const uint32_t count = submission->active_sequence_count;
	const uint32_t capacity = state->runner_config.max_active_sequence_count;
	const uint32_t words = (capacity + 63u) >> 6;
	if ( submission->row_count != 0u || count > SPARK_STAGE_SERVING_MAX_LANES || count > capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( count != 0u && (submission->lanes == 0 || submission->lane_count < count) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t lane = 0u; lane < count; ++lane ) {
		const uint32_t slot = submission->lanes[lane].resident_sequence_slot;
		if ( slot >= capacity || StageServingSlotDup(seen, words, submission->lanes, lane, slot) != 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( slots != 0 )
			slots[lane] = slot;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingValidateSubmission(void *adapter_state,
	const SparkModelServingSubmission *submission)
{
	SparkStageServingState *state = (SparkStageServingState *)adapter_state;
	if ( state == 0 || submission == 0 ||
		submission->control_generation < atomic_load_explicit(&state->reset_generation, memory_order_acquire) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkModelServingWorkKindUsesRows(submission->work_kind) == 0u ) {
		if ( submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE &&
			submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		return StageServingReleaseSlots(state, submission, 0);
	}
	if ( submission->row_count == 0u || submission->row_count > state->max_rows )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( submission->row_sequence_ids == 0 || submission->lanes == 0 ||
		submission->lane_count < submission->active_sequence_count )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if ( submission->row_count > state->max_shared_rows &&
		(submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL ||
		submission->active_sequence_count != 1u) ) {
		fprintf(stderr, "%s adapter: refused a %u-row wave of %u sequences (kind %u): "
			"only a single-sequence prefill may exceed %u rows\n",
			state->model->module_tag, submission->row_count,
			submission->active_sequence_count, submission->work_kind, state->max_shared_rows);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static void StageServingCompletionHeader(const SparkModelServingSubmission *s,
	uint32_t accepted_token_count, SparkModelServingCompletion *c)
{
	*c = (SparkModelServingCompletion){
		.abi_version = s->abi_version, .descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES,
		.submission_id = s->submission_id, .request_id = s->request_id,
		.sequence_id = s->sequence_id, .sequence_position = s->sequence_position,
		.control_generation = s->control_generation, .transaction_id = s->transaction_id,
		.dispatch_generation = s->dispatch_generation, .request_generation = s->request_generation,
		.step_generation = s->step_generation, .residency = s->residency,
		.accepted_token_count = accepted_token_count
	};
}

static SparkStatus StageServingGroupTree(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t rows, uint32_t lanes)
{
	SparkSpeculationTreeLayout layout;
	uint32_t *slot_table = StageServingSlotsHost(state);
	uint32_t *parent = StageServingParentHost(state);
	uint32_t *fork = StageServingMetaWords(state, STAGE_SERVING_SMALL_FORK_OFF, &state->fork_host);
	uint32_t *offset = StageServingMetaWords(state, STAGE_SERVING_SMALL_OFFSET_OFF, &state->offset_host);
	uint32_t *loads = StageServingMetaWords(state, STAGE_SERVING_SMALL_LOADS_OFF, &state->loads_host);
	uint32_t *saves = StageServingMetaWords(state, STAGE_SERVING_SMALL_SAVES_OFF, &state->saves_host);
	if ( lanes != 1u || submission->row_parent_rows == 0 || submission->row_slots == 0 ||
		submission->token_ids == 0 )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if ( rows > SPARK_SPECULATION_TREE_FRAME_MAX_ROWS ||
		SparkSpeculationTreeLayoutBuild(submission->row_parent_rows, submission->token_ids, rows,
			(uint32_t)submission->lanes[0].sequence_position, state->model->tree_slot_grain, &layout) != SPARK_STATUS_OK ||
		SparkSpeculationTreeLayoutMatches(&layout, submission->row_positions,
			submission->row_slots, rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	for ( uint32_t i = 0u; i < rows; ++i ) {
		const uint32_t par = submission->row_parent_rows[i];
		slot_table[i] = layout.row[i].slot;
		fork[i] = layout.row[i].fork_position;
		offset[i] = layout.row[i].slot_offset;
		parent[i] = par;
		loads[i] = i != 0u && layout.row[i].branch != layout.row[par].branch ? layout.row[i].branch : 0u;
		saves[i] = 0u;
	}
	for ( uint32_t i = 1u; i < rows; ++i ) {
		if ( loads[i] != 0u )
			saves[submission->row_parent_rows[i]] |= 1u << (loads[i] - 1u);
	}
	StageServingContextHost(state)[StageServingSeqslotHost(state)[0]] = layout.context;
	state->tree_frame = 1u;
	return SPARK_STATUS_OK;
}

static uint32_t StageServingSlotDupLinear(const uint32_t *slots, uint32_t lane, uint32_t slot)
{
	for ( uint32_t i = 0u; i < lane; ++i ) {
		if ( slots[i] == slot )
			return 1u;
	}
	return 0u;
}

static SparkStatus StageServingAssignLaneSlots(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t lanes)
{
	uint64_t seen[64] = {0};
	uint32_t *target = StageServingWords(&state->target_host);
	uint32_t *slots = StageServingSeqslotHost(state);
	const uint32_t capacity = state->runner_config.max_active_sequence_count;
	const uint32_t words = (capacity + 63u) >> 6;
	for ( uint32_t lane = 0u; lane < lanes; ++lane ) {
		const uint32_t slot = submission->lanes != 0 ? submission->lanes[lane].resident_sequence_slot : lane;
		const uint32_t dup = words <= 64u
			? StageServingSlotSeen(seen, words, slot)
			: StageServingSlotDupLinear(slots, lane, slot);
		slots[lane] = slot;
		target[lane] = submission->lanes != 0 ? submission->lanes[lane].state_target_token_count : 0u;
		if ( slot >= capacity || dup != 0u )
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingScatterRows(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t rows, uint32_t lanes)
{
	uint32_t *positions = StageServingPosHost(state);
	uint32_t *context = StageServingContextHost(state);
	uint32_t *slot_of_row = StageServingStateHost(state);
	uint32_t *begin = StageServingRunsHost(state);
	uint32_t *order = StageServingOrderHost(state);
	const uint32_t *slots = StageServingSeqslotHost(state);
	uint32_t cursor[SPARK_STAGE_SERVING_MAX_LANES];
	const uint32_t has_idx = submission->lanes != 0 && submission->row_lane_indices != 0 ? 1u : 0u;
	for ( uint32_t i = 0u; i < rows; ++i ) {
		const uint32_t lane = has_idx != 0u ? submission->row_lane_indices[i] : i;
		if ( lane >= lanes || submission->row_positions[i] >= UINT32_MAX )
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		positions[i] = (uint32_t)submission->row_positions[i];
		slot_of_row[i] = slots[lane];
		if ( positions[i] + 1u > context[slots[lane]] )
			context[slots[lane]] = positions[i] + 1u;
		begin[lane + 1u]++;
	}
	for ( uint32_t lane = 0u; lane < lanes; ++lane ) {
		if ( begin[lane + 1u] == 0u )
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		begin[lane + 1u] += begin[lane];
		cursor[lane] = begin[lane];
	}
	for ( uint32_t i = 0u; i < rows; ++i ) {
		const uint32_t lane = has_idx != 0u ? submission->row_lane_indices[i] : i;
		order[cursor[lane]++] = i;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingGroupRows(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t rows, uint32_t *active_out)
{
	const uint32_t capacity = state->runner_config.max_active_sequence_count;
	const uint32_t lanes = submission->lanes != 0 ? submission->active_sequence_count : rows;
	if ( rows == 0u || rows > state->max_rows || lanes == 0u || lanes > rows )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if ( lanes > capacity || lanes > SPARK_STAGE_SERVING_MAX_LANES || submission->row_positions == 0 )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	state->small_frame = rows <= STAGE_SERVING_SMALL_ROWS && capacity <= STAGE_SERVING_SMALL_LANES &&
		state->small_meta_host.host != 0 && state->small_meta_device.device != 0u ? 1u : 0u;
	memset(StageServingContextHost(state), 0, (uint64_t)capacity * sizeof(uint32_t));
	memset(StageServingRunsHost(state), 0, ((uint64_t)lanes + 1u) * sizeof(uint32_t));
	if ( StageServingAssignLaneSlots(state, submission, lanes) != SPARK_STATUS_OK ||
		StageServingScatterRows(state, submission, rows, lanes) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	state->tree_frame = 0u;
	if ( submission->lanes != 0 && (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u &&
		StageServingGroupTree(state, submission, rows, lanes) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	*active_out = lanes;
	return SPARK_STATUS_OK;
}

static void StageServingContinuityRows(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t rows, uint32_t active)
{
	const uint32_t *begin = StageServingRunsHost(state);
	const uint32_t *order = StageServingOrderHost(state);
	const uint32_t *slots = StageServingSeqslotHost(state);
	const uint32_t *slot_table = StageServingSlotsHost(state);
	const uint32_t *context = StageServingContextHost(state);
	uint32_t out = active;
	for ( uint32_t lane = 0u; lane < active; ++lane ) {
		const uint32_t row = order[begin[lane]];
		state->row_slots[lane] = slots[lane];
		state->row_sequence_ids[lane] = submission->row_sequence_ids[row];
		state->row_positions[lane] = state->tree_frame != 0u ? slot_table[row] : submission->row_positions[row];
		state->lane_contexts[lane] = state->tree_frame != 0u ? context[slots[lane]] : 0u;
	}
	for ( uint32_t lane = 0u; lane < active; ++lane ) {
		for ( uint32_t cur = begin[lane] + 1u; cur < begin[lane + 1u] && out < rows; ++cur, ++out ) {
			const uint32_t row = order[cur];
			state->row_slots[out] = slots[lane];
			state->row_sequence_ids[out] = submission->row_sequence_ids[row];
			state->row_positions[out] = state->tree_frame != 0u ? slot_table[row] : submission->row_positions[row];
		}
	}
}

static SparkStatus StageServingFinish(SparkStageServingState *state, const StageServingFinishArgs *a)
{
	const SparkStageKvBindingCompletion completion = {
		.lane_count = a->active,
		.extra_tokens = a->status == SPARK_STATUS_OK ? a->extra_tokens : 0u,
		.verify = a->verify, .status = a->status, .resident_slots = a->lane_slots,
		.bound = a->bound, .sequence_ids = a->sequence_ids, .next_positions = a->next_positions
	};
	return SparkStageKvBindingFinishWait(&state->kv, 0u, &completion);
}

static SparkStatus StageServingVerifySteps(const SparkStageServingState *state,
	const SparkModelServingSubmission *submission, const SparkModelDriverFrame *frame, uint32_t active)
{
	if ( state->runner.owns_final_head == 0u || SparkStageRunnerVerifyCapable(&state->runner) == 0u ||
		(uint64_t)active * submission->tokens_per_sequence > SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( state->tree_frame != 0u && (active != 1u || SparkStageRunnerTreeVerifyCapable(&state->runner) == 0u) )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	for ( uint32_t index = 0u; index < frame->cache_lane_count; ++index ) {
		const uint32_t flags = frame->cache_lanes[index].flags;
		const uint32_t bad = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
		if ( (flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY) == 0u || (flags & bad) != 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingChainSteps(const SparkStageServingState *state,
	const SparkModelServingSubmission *submission, const SparkModelDriverFrame *frame,
	uint32_t active, uint32_t *steps_out)
{
	const uint32_t rows = submission->row_count;
	const uint32_t *positions = StageServingPosHost(state);
	const uint32_t block = StageServingDescriptor.cache_block_token_count;
	const uint32_t steps = submission->tokens_per_sequence > 1u ? submission->tokens_per_sequence : 1u;
	if ( (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u ) {
		*steps_out = 1u;
		return StageServingVerifySteps(state, submission, frame, active);
	}
	*steps_out = steps;
	if ( steps == 1u )
		return SPARK_STATUS_OK;
	if ( submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE || rows != active )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( (uint64_t)rows * steps > state->max_rows || state->runner.owns_final_head == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	for ( uint32_t index = 0u; index < frame->cache_lane_count; ++index ) {
		const uint32_t bad = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
		if ( (frame->cache_lanes[index].flags & bad) != 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	for ( uint32_t index = 0u; index < rows; ++index ) {
		if ( (positions[index] % block) + steps > block )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

static void StageServingWaveHost(SparkStageServingState *state, const uint64_t *marks)
{
	SparkStageKvRecurrentCounters states;
	for ( uint32_t phase = 0u; phase < 5u; ++phase )
		state->wave_host_ns[phase] += marks[phase + 1u] - marks[phase];
	if ( ++state->wave_host_count < 16u )
		return;
	SparkStageKvBindingTakeRecurrentCounters(&state->kv, &states);
	const double d = state->wave_host_count * 1e6;
	fprintf(stderr, "STAGE-WAVE-HOST tag=%s rank=%u prefill_waves=%u admit_ms=%.1f submit_ms=%.1f "
		"capture_ms=%.1f sync_ms=%.1f finish_ms=%.1f state_restores=%" PRIu64 " state_restore_skips=%" PRIu64 " "
		"state_restore_ms=%.1f state_captures=%" PRIu64 " state_capture_ms=%.1f\n",
		state->model->module_tag, state->runner_config.tp_rank, state->wave_host_count,
		state->wave_host_ns[0] / d, state->wave_host_ns[1] / d, state->wave_host_ns[2] / d,
		state->wave_host_ns[3] / d, state->wave_host_ns[4] / d, states.restores, states.restore_skips,
		(double)states.restore_ns / 1e6, states.captures, (double)states.capture_ns / 1e6);
	memset(state->wave_host_ns, 0, sizeof(state->wave_host_ns));
	state->wave_host_count = 0u;
}

static void StageServingChainHost(SparkStageServingState *state, const uint64_t *marks, uint32_t steps)
{
	for ( uint32_t phase = 0u; phase < 5u; ++phase )
		state->chain_host_ns[phase] += marks[phase + 1u] - marks[phase];
	state->chain_host_steps += steps;
	if ( ++state->chain_host_count < 64u )
		return;
	const double d = state->chain_host_count * 1e6;
	fprintf(stderr, "STAGE-CHAIN-HOST tag=%s rank=%u chains=%u mean_steps=%.1f admit_ms=%.2f "
		"submit_ms=%.2f capture_ms=%.2f sync_ms=%.2f finish_ms=%.2f\n",
		state->model->module_tag, state->runner_config.tp_rank, state->chain_host_count,
		(double)state->chain_host_steps / state->chain_host_count,
		state->chain_host_ns[0] / d, state->chain_host_ns[1] / d, state->chain_host_ns[2] / d,
		state->chain_host_ns[3] / d, state->chain_host_ns[4] / d);
	memset(state->chain_host_ns, 0, sizeof(state->chain_host_ns));
	state->chain_host_steps = 0u;
	state->chain_host_count = 0u;
}

static uint32_t StageServingVerifyBucket(uint32_t rows)
{
	if ( rows <= 4u )
		return 0u;
	if ( rows <= 8u )
		return 1u;
	return rows <= 16u ? 2u : 3u;
}

static void StageServingVerifyHost(SparkStageServingState *state, const uint64_t *marks,
	uint64_t keep_ns, uint32_t rows)
{
	static const char *const names[STAGE_SERVING_VERIFY_BUCKETS] = { "2-4", "5-8", "9-16", "17+" };
	const uint32_t bucket = StageServingVerifyBucket(rows);
	uint64_t *ns = state->verify_host_ns[bucket];
	for ( uint32_t phase = 0u; phase < 4u; ++phase )
		ns[phase] += marks[phase + 1u] - marks[phase];
	ns[4] += keep_ns;
	ns[5] += marks[5] - marks[4] - keep_ns;
	state->verify_host_rows[bucket] += rows;
	if ( ++state->verify_host_count[bucket] < 16u )
		return;
	const double d = state->verify_host_count[bucket] * 1e6;
	fprintf(stderr, "STAGE-VERIFY-HOST tag=%s rank=%u rows=%s frames=%u mean_rows=%.1f "
		"admit_ms=%.2f submit_ms=%.2f capture_ms=%.2f sync_ms=%.2f keep_ms=%.2f finish_ms=%.2f\n",
		state->model->module_tag, state->runner_config.tp_rank, names[bucket],
		state->verify_host_count[bucket],
		(double)state->verify_host_rows[bucket] / state->verify_host_count[bucket],
		ns[0] / d, ns[1] / d, ns[2] / d, ns[3] / d, ns[4] / d, ns[5] / d);
	memset(ns, 0, sizeof(state->verify_host_ns[bucket]));
	state->verify_host_rows[bucket] = 0u;
	state->verify_host_count[bucket] = 0u;
}

static void StageServingDispatchTree(const SparkStageServingState *state, SparkStageRunnerDispatch *dispatch)
{
	dispatch->tree = 1u;
	dispatch->slots = StageServingMetaDev(state, STAGE_SERVING_SMALL_SLOTS_OFF, &state->slots_device);
	dispatch->fork_positions = StageServingMetaDev(state, STAGE_SERVING_SMALL_FORK_OFF, &state->fork_device);
	dispatch->slot_offsets = StageServingMetaDev(state, STAGE_SERVING_SMALL_OFFSET_OFF, &state->offset_device);
	dispatch->parent_rows = StageServingMetaDev(state, STAGE_SERVING_SMALL_PARENT_OFF, &state->parent_device);
	dispatch->state_loads = StageServingMetaDev(state, STAGE_SERVING_SMALL_LOADS_OFF, &state->loads_device);
	dispatch->state_saves = StageServingMetaDev(state, STAGE_SERVING_SMALL_SAVES_OFF, &state->saves_device);
	dispatch->host_slots = StageServingSlotsHost(state);
	dispatch->host_parent_rows = StageServingParentHost(state);
}

static void StageServingBuildDispatch(const SparkStageServingState *state,
	const SparkModelServingSubmission *s, uint32_t active, uint32_t steps,
	SparkStageRunnerDispatch *dispatch)
{
	const uint32_t *state_host = StageServingStateHost(state);
	const uint32_t *context_host = StageServingContextHost(state);
	const uint32_t gather_seq = active == 1u ? state_host[0] : 0u;
	const uint32_t verify_flag = (s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u
		? SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY : 0u;
	uint32_t flags = s->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL
		? SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL : verify_flag;
	if ( s->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL &&
		(s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_DEFER) != 0u )
		flags |= SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER;
	*dispatch = (SparkStageRunnerDispatch){
		.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION, .descriptor_bytes = (uint32_t)sizeof(*dispatch),
		.flags = flags, .request_id = s->request_id, .sequence_id = s->sequence_id,
		.sequence_position = s->sequence_position, .deadline_time_ns = s->deadline_time_ns,
		.row_count = s->row_count, .active_sequence_count = active, .token_ids = s->token_ids,
		.positions = StageServingMetaDev(state, STAGE_SERVING_SMALL_POS_OFF, &state->positions_device),
		.context_length = StageServingMetaDev(state, STAGE_SERVING_SMALL_CTX_OFF, &state->context_device),
		.sequence_of_row = StageServingMetaDev(state, STAGE_SERVING_SMALL_STATE_OFF, &state->state_device),
		.sequence_row_begin = StageServingMetaDev(state, STAGE_SERVING_SMALL_RUNS_OFF, &state->runs_device),
		.sequence_row_indices = StageServingMetaDev(state, STAGE_SERVING_SMALL_ORDER_OFF, &state->order_device),
		.recurrent_index = StageServingMetaDev(state, STAGE_SERVING_SMALL_SEQSLOT_OFF, &state->seqslot_device),
		.gather_sequence = gather_seq,
		.gather_context = active == 1u && gather_seq < state->runner_config.max_active_sequence_count
			? context_host[gather_seq] : 0u,
		.hidden_input_bf16 = s->hidden_input_address, .hidden_input_bytes = s->hidden_input_bytes,
		.hidden_output_bf16 = s->hidden_output_address, .hidden_output_bytes = s->hidden_output_bytes,
		.sideband_input = s->boundary_sideband_input_address,
		.sideband_input_bytes = s->boundary_sideband_input_bytes,
		.sideband_output = s->boundary_sideband_output_address,
		.sideband_output_bytes = s->boundary_sideband_output_bytes,
		.output_token_ids = (uint32_t *)StageServingAddress(&state->output_tokens),
		.output_scores = (float *)StageServingAddress(&state->output_scores), .chain_steps = steps,
		.host_positions = StageServingPosHost(state), .host_sequence_of_row = state_host,
		.host_state_target = StageServingWords(&state->target_host)
	};
	if ( state->tree_frame != 0u )
		StageServingDispatchTree(state, dispatch);
}

static void StageServingFillVerifyTokens(const SparkStageServingState *state,
	const StageServingCompleteArgs *a, SparkModelServingCompletion *c)
{
	const uint32_t *runs = StageServingRunsHost(state);
	const uint32_t *order = StageServingOrderHost(state);
	const uint32_t *tokens_host = StageServingWords(&state->tokens_host);
	const uint32_t stride = a->submission->tokens_per_sequence;
	const uint32_t *src_rows = state->tree_frame != 0u ? state->path_rows : order;
	c->tokens_per_sequence = stride;
	c->token_count = a->active * stride;
	for ( uint32_t s = 0u; s < a->active; ++s ) {
		const uint32_t base = state->tree_frame != 0u ? 0u : runs[s];
		for ( uint32_t w = 0u; w < stride; ++w )
			c->token_ids[s * stride + w] = w < a->kept[s]
				? tokens_host[src_rows[base + w]] : SPARK_MODEL_SERVING_NO_TOKEN;
	}
}

static void StageServingFillCompleteTokens(const SparkStageServingState *state,
	const StageServingCompleteArgs *a, SparkModelServingCompletion *c)
{
	const uint32_t *runs = StageServingRunsHost(state);
	const uint32_t *order = StageServingOrderHost(state);
	const uint32_t *tokens_host = StageServingWords(&state->tokens_host);
	c->completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS;
	if ( a->kept != 0 ) {
		StageServingFillVerifyTokens(state, a, c);
		return;
	}
	c->tokens_per_sequence = a->steps;
	c->token_count = a->active * a->steps;
	for ( uint32_t s = 0u; s < a->active; ++s ) {
		const uint32_t tail = order[runs[s + 1u] - 1u];
		for ( uint32_t step = 0u; step < a->steps &&
			s * a->steps + step < SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT; ++step )
			c->token_ids[s * a->steps + step] = tokens_host[step * a->rows + tail];
	}
	c->logprob_stride = a->logprob_stride;
	c->logprob_entry_count = c->token_count * a->logprob_stride;
	for ( uint32_t e = 0u; a->logprob_stride != 0u && e < a->distribution_count; ++e ) {
		memcpy(&c->logprobs[(uint64_t)state->distribution_lanes[e] * a->logprob_stride],
			&a->distribution_logprobs[(uint64_t)e * SPARK_SAMPLING_MAX_LOGPROBS],
			(uint64_t)state->distribution_rules[e].logprobs * sizeof(SparkSamplingLogprob));
	}
}

static SparkStatus StageServingComplete(SparkStageServingState *state, const StageServingCompleteArgs *a)
{
	SparkModelServingCompletion completion;
	const uint64_t capture_ns = SparkStageRunnerTakeCaptureNs(&state->runner);
	const uint64_t elapsed_ns = SparkMonotonicNs() - a->started_ns;
	StageServingCompletionHeader(a->submission, a->rows, &completion);
	if ( capture_ns != 0u )
		completion.service_time_ns = elapsed_ns > capture_ns ? elapsed_ns - capture_ns : 1u;
	if ( state->runner.owns_final_head != 0u )
		StageServingFillCompleteTokens(state, a, &completion);
	state->completion_function(state->completion_context, &completion);
	return SPARK_STATUS_OK;
}


static void StageServingPublishHost(SparkStageServingState *state, uint64_t elapsed_ns, uint32_t lanes)
{
	state->publish_host_ns += elapsed_ns;
	state->publish_host_lanes += lanes;
	if ( ++state->publish_host_count < 16u )
		return;
	fprintf(stderr, "STAGE-PUBLISH-HOST tag=%s rank=%u publish_frames=%u mean_lanes=%.1f "
		"publish_ms=%.2f ms_per_lane=%.2f\n",
		state->model->module_tag, state->runner_config.tp_rank, state->publish_host_count,
		(double)state->publish_host_lanes / state->publish_host_count,
		(double)state->publish_host_ns / state->publish_host_count / 1e6,
		state->publish_host_lanes != 0u ? (double)state->publish_host_ns / state->publish_host_lanes / 1e6 : 0.0);
	state->publish_host_ns = 0u;
	state->publish_host_lanes = 0u;
	state->publish_host_count = 0u;
}

static SparkStatus StageServingResetUnbound(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, const uint32_t *slots)
{
	uint32_t reset_slots[SPARK_STAGE_SERVING_MAX_LANES];
	uint32_t count = 0u;
	const uint32_t rel = submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE ? 1u : 0u;
	for ( uint32_t lane = 0u; lane < submission->active_sequence_count; ++lane ) {
		if ( rel != 0u || atomic_load_explicit(&state->kv.lane_bound[slots[lane]], memory_order_acquire) == 0u )
			reset_slots[count++] = slots[lane];
	}
	return count != 0u ? SparkStageRunnerResetSlots(&state->runner, reset_slots, count) : SPARK_STATUS_OK;
}

static SparkStatus StageServingAddLaneDist(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t lane, uint32_t verify, uint32_t *dist_count)
{
	const uint32_t *runs = StageServingRunsHost(state);
	const uint32_t *order = StageServingOrderHost(state);
	if ( SparkSamplingRuleNeedsDistribution(&submission->lanes[lane].sampling) == 0u )
		return SPARK_STATUS_OK;
	for ( uint32_t cur = verify != 0u ? runs[lane] : runs[lane + 1u] - 1u; cur < runs[lane + 1u]; ++cur ) {
		if ( *dist_count >= SPARK_STAGE_SERVING_MAX_ROWS )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		state->distribution_rows[*dist_count] = order[cur];
		state->distribution_positions[*dist_count] = StageServingPosHost(state)[order[cur]];
		state->distribution_rules[*dist_count] = submission->lanes[lane].sampling;
		state->distribution_lanes[(*dist_count)++] = lane;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingBuildDistributions(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t active,
	uint32_t *dist_count_out, uint32_t *stride_out)
{
	const uint32_t verify = (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u ? 1u : 0u;
	uint32_t dist_count = 0u;
	uint32_t stride = 0u;
	if ( state->runner.owns_final_head != 0u && submission->lanes != 0 ) {
		for ( uint32_t lane = 0u; lane < active; ++lane ) {
			if ( StageServingAddLaneDist(state, submission, lane, verify, &dist_count) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			if ( submission->lanes[lane].sampling.logprobs > stride )
				stride = submission->lanes[lane].sampling.logprobs;
		}
	}
	if ( stride != 0u && (verify != 0u || submission->tokens_per_sequence > 1u ||
		dist_count > SPARK_STAGE_SERVING_MAX_LANES) )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	*dist_count_out = dist_count;
	*stride_out = stride;
	return SPARK_STATUS_OK;
}

static void StageServingReleaseDeferredSaves(SparkStageServingState *state, uint32_t dispatch_flags,
	SparkStatus status, SparkStatus finished)
{
	if ( state->saves_held == 0u || (dispatch_flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) != 0u )
		return;
	if ( status == SPARK_STATUS_OK && finished == SPARK_STATUS_OK &&
		SparkStageKvBindingHoldSaves(&state->kv, 0u) == SPARK_STATUS_OK ) {
		state->saves_held = 0u;
		return;
	}
	state->streamed_failed = 1u;
	fprintf(stderr, "%s adapter: the wave after deferred prefill tokens failed status=%" PRId32 "; "
		"their published blocks hold no KV, so this lane refuses work until it restarts with its KV wiped\n",
		state->model->module_tag, (int32_t)(status != SPARK_STATUS_OK ? status : finished));
}

static void StageServingRecordTimings(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, const uint64_t *marks,
	uint64_t keep_ns, uint32_t steps)
{
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL )
		StageServingWaveHost(state, marks);
	else if ( (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u )
		StageServingVerifyHost(state, marks, keep_ns, submission->row_count);
	else if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE )
		StageServingChainHost(state, marks, steps);
}

#endif
