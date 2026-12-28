#pragma once

#include "inference/runner/stage_runner_lanes.h"

static __thread LmWeightPrefetchGroup s_sr_fallback_prefetch[LM_WEIGHT_PREFETCH_GROUPS];

static uint32_t StageRunnerGraphSlotKey(const SparkStageRunnerStep *in)
{
	if ( in->graph_key == 0u )
		return 0u;
	if ( in->rows > in->sequences )
	{
		const uint32_t is_verify = (in->graph_key == 2u || in->commit == 0u) ? 1u : 0u;
		if ( in->sequences > 1u && in->tree == 0u && is_verify != 0u )
		{
			const uint32_t lanes = in->sequences <= STAGE_RUNNER_GRAPH_VERIFY_LANES
				? in->sequences : STAGE_RUNNER_GRAPH_VERIFY_LANES;
			return 2u + lanes;
		}
		if ( in->sequences == 1u && is_verify != 0u )
			return in->tree != 0u ? 3u : 2u;
	}
	return in->graph_key;
}

static uint32_t StageRunnerGraphSlot(
	uint32_t key, uint32_t rows, uint32_t sampled, uint32_t last_rows)
{
	const uint32_t band = (last_rows != 0u ? 2u : 0u) + (sampled != 0u ? 1u : 0u);
	return (band * STAGE_RUNNER_GRAPH_KEYS + key - 1u) * STAGE_RUNNER_GRAPH_ROWS + rows - 1u;
}

static uint32_t StageRunnerGraphCollectiveReady(const SparkStageRunnerState *state)
{
	if ( state->device_collective_created != 0 )
		return state->device_collective_deferred != 0u ? 1u : 0u;
	return state->tp_degree == 1u ? 1u : 0u;
}

static uint32_t SrGraphShapeValid(
	const SparkStageRunnerState *state, uint32_t key, uint32_t rows, uint32_t sequences,
	uint32_t commit)
{
	if ( key == 1u && rows == sequences )
		return 1u;
	const uint32_t k2_ok = (key == 2u && state->model_interface->graph_key != 0) ? 1u : 0u;
	const uint32_t k1_ver = (key == 1u && commit == 0u) ? 1u : 0u;
	return ((k2_ok != 0u || k1_ver != 0u) && rows > sequences) ? 1u : 0u;
}

#define SR_GRAPH_ELIGIBLE_SIG \
	const SparkStageRunnerState *state, const SparkStageRunner *runner, uint32_t key, \
	uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t tree, uint32_t last_rows_only
static uint32_t StageRunnerGraphEligible(SR_GRAPH_ELIGIBLE_SIG)
{
	if ( last_rows_only != 0u || rows > STAGE_RUNNER_GRAPH_ROWS )
		return 0u;
	if ( sequences == 0u || (sequences > 1u && tree != 0u && rows > sequences) )
		return 0u;
	if ( SrGraphShapeValid(state, key, rows, sequences, commit) == 0u )
		return 0u;
	if ( state->programs == 0u || state->graph_max_active == 0u )
		return 0u;
	if ( (state->resident == 0u && state->geometry.experts != 0u) ||
			StageRunnerGraphCollectiveReady(state) == 0u )
		return 0u;
	return (runner->owns_embedding != 0u &&
		runner->owns_final_head != 0u && state->head_weight != 0) ? 1u : 0u;
}

static void StageRunnerGraphIdentity(
	const SparkStageRunnerStep *in, uint32_t ignores_gather, SparkStageRunnerStep *identity)
{
	memcpy(identity, in, sizeof(*identity));
	identity->host_positions = 0;
	identity->host_sequence_of_row = 0;
	identity->host_slots = 0;
	identity->host_parent_rows = 0;
	if ( in->graph_key == 2u || in->commit == 0u || ignores_gather != 0u )
	{
		identity->gather_context = 0u;
		identity->gather_sequence = 0u;
	}
}

static void StageRunnerTapFree(SparkStageRunnerState *state)
{
	if ( state->tap_slab_host != 0 )
		(void)SparkGpuFreeHost(state->tap_slab_host);
	if ( state->tap_chain_host != 0 )
		(void)SparkGpuFreeHost(state->tap_chain_host);
	state->tap_slab_host = 0;
	state->tap_slab_device = 0;
	state->tap_chain_host = 0;
	state->tap_chain_device = 0;
	memset(&state->tap_plan, 0, sizeof(state->tap_plan));
	state->tap_final_entry = UINT32_MAX;
}

#define SR_DROP_PROG_SIG \
	SparkDeviceQueue *queue, SparkDeviceProgram **prog, uint32_t *active, \
	uint64_t *total_bytes, uint64_t *slot_bytes, uint64_t *last_use, \
	uint32_t slot, const char *tag
static void StageRunnerDropProgramSlot(SR_DROP_PROG_SIG)
{
	if ( *prog == 0 )
		return;
	const uint32_t wait_bad = (queue != 0 &&
		SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK) ? 1u : 0u;
	if ( wait_bad != 0u || SparkDeviceProgramDestroy(*prog) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "%s slot=%u %s: fatal, a decode program is still in use\n",
			tag, slot, SparkDeviceLastError()->text);
		abort();
	}
	*prog = 0;
	if ( *active != 0u )
		(*active)--;
	*total_bytes = *total_bytes >= *slot_bytes ? *total_bytes - *slot_bytes : 0u;
	*slot_bytes = 0u;
	*last_use = 0u;
}

static void StageRunnerProgramDrop(SparkStageRunnerState *state, uint32_t slot)
{
	StageRunnerDropProgramSlot(
		state->queue, &state->graph_program[slot], &state->graph_active_count,
		&state->graph_total_bytes, &state->graph_bytes[slot], &state->graph_last_use[slot],
		slot, "STAGE-PROGRAM-DESTROY-FAILED");
}

static void StageRunnerKeepProgramDrop(SparkStageRunnerState *state, uint32_t slot)
{
	StageRunnerDropProgramSlot(
		state->queue, &state->keep_graph_program[slot], &state->keep_graph_active_count,
		&state->keep_graph_total_bytes, &state->keep_graph_bytes[slot],
		&state->keep_graph_last_use[slot], slot, "STAGE-KEEP-PROGRAM-DESTROY-FAILED");
}

static void StageRunnerGraphDrop(SparkStageRunnerState *state)
{
	for ( uint32_t i = 0u; i < STAGE_RUNNER_GRAPH_SLOTS; ++i )
	{
		StageRunnerProgramDrop(state, i);
		state->graph_disabled[i] = 0u;
	}
	for ( uint32_t i = 0u; i < STAGE_RUNNER_KEEP_GRAPH_SLOTS; ++i )
	{
		StageRunnerKeepProgramDrop(state, i);
		state->keep_graph_disabled[i] = 0u;
		state->keep_graph_noop[i] = 0u;
	}
}

static LmWeightPrefetchGroup *SrAcquirePrefetchHost(SparkStageRunnerState *state, uint32_t slot)
{
	if ( state->prefetch_host_pool == 0 || state->prefetch_pool_used == 0 )
		return s_sr_fallback_prefetch;
	for ( uint32_t idx = 0u; idx < state->prefetch_pool_slots; ++idx )
	{
		if ( state->prefetch_pool_used[idx] == 0u )
		{
			state->prefetch_pool_used[idx] = 1u;
			state->prefetch_slot_index[slot] = idx;
			LmWeightPrefetchGroup *buf =
				state->prefetch_host_pool + (size_t)idx * LM_WEIGHT_PREFETCH_GROUPS;
			memset(buf, 0, (size_t)LM_WEIGHT_PREFETCH_GROUPS * sizeof(*buf));
			return buf;
		}
	}
	return 0;
}

static void SrReleasePrefetchHost(SparkStageRunnerState *state, uint32_t slot)
{
	if ( state->prefetch_host_pool != 0 && state->prefetch_pool_used != 0 )
	{
		const uint32_t idx = state->prefetch_slot_index[slot];
		if ( idx < state->prefetch_pool_slots )
			state->prefetch_pool_used[idx] = 0u;
		state->prefetch_slot_index[slot] = UINT32_MAX;
	}
}

static LmWeightPrefetchPlan *StageRunnerGraphPrefetch(SparkStageRunnerState *state, uint32_t slot)
{
	LmWeightPrefetchPlan *plan = &state->graph_prefetch[slot];
	if ( plan->device != 0 )
		return plan;
	plan->host = SrAcquirePrefetchHost(state, slot);
	const size_t bytes = (size_t)LM_WEIGHT_PREFETCH_GROUPS * sizeof(LmWeightPrefetchGroup);
	if ( plan->host == 0 || SparkGpuMalloc((void **)&plan->device, bytes) != SPARK_GPU_SUCCESS )
	{
		SrReleasePrefetchHost(state, slot);
		memset(plan, 0, sizeof(*plan));
		return 0;
	}
	plan->capacity = LM_WEIGHT_PREFETCH_GROUPS;
	return plan;
}

static void StageRunnerGraphPrefetchDrop(SparkStageRunnerState *state, uint32_t slot)
{
	LmWeightPrefetchPlan *plan = &state->graph_prefetch[slot];
	if ( plan->device != 0 )
		(void)SparkGpuFree(plan->device);
	SrReleasePrefetchHost(state, slot);
	memset(plan, 0, sizeof(*plan));
}

static void StageRunnerGraphPrefetchFree(SparkStageRunnerState *state)
{
	for ( uint32_t i = 0u; i < STAGE_RUNNER_GRAPH_SLOTS; ++i )
		StageRunnerGraphPrefetchDrop(state, i);
}

static uint32_t StageRunnerFindLruVictim(
	SparkDeviceProgram *const *programs, const uint64_t *last_use, uint32_t count, uint32_t keep_slot)
{
	uint32_t victim = count;
	uint64_t oldest = UINT64_MAX;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( i != keep_slot && programs[i] != 0 && last_use[i] < oldest )
		{
			oldest = last_use[i];
			victim = i;
		}
	}
	return victim;
}

static uint32_t StageRunnerGraphMemPressure(const SparkStageRunnerState *state)
{
	const uint64_t total = state->graph_total_bytes + state->keep_graph_total_bytes;
	if ( state->graph_max_bytes != 0u && total >= state->graph_max_bytes )
		return 1u;
	if ( state->tp_degree > 1u )
		return 0u;
	if ( state->graph_mem_floor_bytes != 0u )
	{
		const uint64_t avail = StageRunnerMemInfo(0);
		if ( avail != 0u && avail < state->graph_mem_floor_bytes )
			return 1u;
	}
	return 0u;
}

static void StageRunnerGraphEvictLru(SparkStageRunnerState *state, uint32_t keep_slot)
{
	while ( state->graph_max_active != 0u &&
			(state->graph_active_count >= state->graph_max_active ||
			 (state->graph_active_count > 1u && StageRunnerGraphMemPressure(state) != 0u)) )
	{
		const uint32_t victim = StageRunnerFindLruVictim(
			state->graph_program, state->graph_last_use, STAGE_RUNNER_GRAPH_SLOTS, keep_slot);
		if ( victim >= STAGE_RUNNER_GRAPH_SLOTS )
			break;
		fprintf(stderr,
			"STAGE-GRAPH-EVICT victim=%u active=%u max=%u bytes=%" PRIu64 " total_bytes=%" PRIu64 "\n",
			victim, state->graph_active_count, state->graph_max_active,
			state->graph_bytes[victim], state->graph_total_bytes + state->keep_graph_total_bytes);
		StageRunnerProgramDrop(state, victim);
		StageRunnerGraphPrefetchDrop(state, victim);
	}
	while ( state->keep_graph_active_count > 1u && StageRunnerGraphMemPressure(state) != 0u )
	{
		const uint32_t victim = StageRunnerFindLruVictim(
			state->keep_graph_program, state->keep_graph_last_use,
			STAGE_RUNNER_KEEP_GRAPH_SLOTS, STAGE_RUNNER_KEEP_GRAPH_SLOTS);
		if ( victim >= STAGE_RUNNER_KEEP_GRAPH_SLOTS )
			break;
		StageRunnerKeepProgramDrop(state, victim);
	}
}

static uint64_t StageRunnerGraphEstimateBytes(
	const SparkStageRunnerState *state, uint64_t avail_before, uint32_t nodes)
{
	const uint64_t est = (uint64_t)nodes * SKL2_ALLREDUCE_GRAPH_BYTES_NODE_FLOOR;
	if ( state->tp_degree > 1u )
		return est;
	const uint64_t avail_after = StageRunnerMemInfo(0);
	const uint64_t delta = avail_before > avail_after ? avail_before - avail_after : 0u;
	return delta > est ? delta : est;
}

static StageRunnerCaptureSnap SrSaveCaptureSnap(const SparkStageRunnerState *state)
{
	StageRunnerCaptureSnap snap;
	snap.ordinals[0] = state->tp_next_ordinal;
	snap.ordinals[1] = state->capture_ordinal;
	snap.sums[0] = state->wave_pair_sums;
	snap.sums[1] = state->wave_plain_sums;
	snap.fault_flags[0] = (uint8_t)state->tp_collective_failed;
	snap.fault_flags[1] = (uint8_t)state->copy_failed;
	return snap;
}

static void SrRollbackCaptureSnap(SparkStageRunnerState *state, const StageRunnerCaptureSnap *snap)
{
	state->tp_next_ordinal = snap->ordinals[0];
	state->capture_ordinal = snap->ordinals[1];
	state->wave_pair_sums = snap->sums[0];
	state->wave_plain_sums = snap->sums[1];
	state->tp_collective_failed = snap->fault_flags[0];
	state->copy_failed = snap->fault_flags[1];
}

static SparkStatus SrRecordStepProgram(
	SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerStep *in,
	uint32_t flags, LmWeightPrefetchPlan *prefetch)
{
	state->graph_capturing = 1u;
	state->capture_ordinal = state->tp_next_ordinal;
	LmWeightPrefetchArm(prefetch, state->stream);
	SparkStatus status = StageRunnerStepBody(state, runner, in, flags, state->stream);
	state->graph_capturing = 0u;
	return status;
}

static void SrCommitCapturedGraph(
	SparkStageRunnerState *state, const SparkStageRunnerStep *in, uint32_t slot, uint32_t flags,
	SparkDeviceProgram *program)
{
	state->graph_program[slot] = program;
	state->graph_active_count++;
	state->graph_last_use[slot] = ++state->graph_use_tick;
	StageRunnerMemoryMark(state, "graph", in->rows);
	StageRunnerGraphIdentity(in, state->geometry.graph_ignores_gather, &state->graph_input[slot]);
	state->graph_verify[slot] = (flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u ? 1u : 0u;
	state->graph_token_out[slot] = state->step_dispatch->output_token_ids;
	state->graph_score_out[slot] = state->step_dispatch->output_scores;
	state->graph_distribution_count[slot] = state->step_dispatch->distribution_count;
}

static void SrLogCapturedGraph(
	const SparkStageRunnerState *state, const LmWeightPrefetchPlan *prefetch,
	const SparkDeviceProgramInfo *info, uint32_t slot_key, uint32_t rows)
{
	uint64_t prefetch_bytes = 0u;
	for ( uint32_t g = 0u; g < prefetch->groups; ++g )
		prefetch_bytes += prefetch->host[g].total;
	const uint32_t slot = StageRunnerGraphSlot(
		slot_key, rows, StageRunnerStepSampled(state), 0u);
	fprintf(stderr,
		"STAGE-GRAPH-CAPTURE key=%u rows=%u nodes=%u kernels=%u"
		" prefetch_groups=%u prefetch_mib=%.1f prefetch_dropped=%u active_graphs=%u/%u"
		" graph_bytes=%" PRIu64 " graph_total_bytes=%" PRIu64 "\n",
		slot_key, rows, info->nodes, info->kernels, prefetch->groups,
		(double)prefetch_bytes / 1048576.0, prefetch->dropped,
		state->graph_active_count, state->graph_max_active,
		state->graph_bytes[slot], state->graph_total_bytes);
}

static SparkStatus SrCaptureDeviceProgram(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerStep *in, uint32_t flags, SparkDeviceProgram **program_out)
{
	const uint32_t slot = StageRunnerGraphSlot(
		StageRunnerGraphSlotKey(in), in->rows, StageRunnerStepSampled(state), in->last_rows_only);
	LmWeightPrefetchPlan *prefetch = StageRunnerGraphPrefetch(state, slot);
	if ( state->device_collective_created != 0 )
		SparkTpMeshFastHybridPreMap(state->stream);
	if ( prefetch == 0 )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	SparkStatus status = state->device_collective_created != 0
		? SparkTpDeviceCollectiveArmCapture(&state->device_collective) : SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK )
		status = SparkDeviceProgramRecord(state->queue, "stage runner decode step");
	if ( status == SPARK_STATUS_OK )
	{
		status = SrRecordStepProgram(state, runner, in, flags, prefetch);
		const SparkStatus finished = SparkDeviceProgramFinish(state->queue, program_out);
		if ( status == SPARK_STATUS_OK )
			status = finished;
		if ( LmWeightPrefetchDisarm(prefetch, status == SPARK_STATUS_OK ? 1u : 0u) != SPARK_GPU_SUCCESS &&
				status == SPARK_STATUS_OK )
			status = SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if ( state->device_collective_created != 0 )
		(void)SparkTpDeviceCollectiveDisarmCapture(&state->device_collective);
	return status;
}

static void StageRunnerGraphCapture(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerStep *in, uint32_t flags, SparkGpuStream stream)
{
	const uint64_t started = SparkMonotonicNs();
	const uint32_t slot_key = StageRunnerGraphSlotKey(in);
	const uint32_t slot = StageRunnerGraphSlot(
		slot_key, in->rows, StageRunnerStepSampled(state), in->last_rows_only);
	const StageRunnerCaptureSnap snap = SrSaveCaptureSnap(state);
	SparkDeviceProgram *program = 0;
	SparkDeviceProgramInfo info;
	(void)stream;
	StageRunnerGraphEvictLru(state, slot);
	const uint64_t avail_before = state->tp_degree > 1u ? 0u : StageRunnerMemInfo(0);
	memset(&info, 0, sizeof(info));
	SparkStatus status = SrCaptureDeviceProgram(state, runner, in, flags, &program);
	LmWeightPrefetchPlan *prefetch = state->graph_prefetch[slot].device != 0
		? &state->graph_prefetch[slot] : 0;
	state->tp_next_ordinal = snap.ordinals[0];
	if ( status == SPARK_STATUS_OK && program != 0 )
		status = SparkDeviceProgramGetInfo(program, &info);
	if ( status != SPARK_STATUS_OK || program == 0 || prefetch == 0 || prefetch->dropped != 0u )
	{
		const uint32_t dropped = prefetch != 0 ? prefetch->dropped : 0u;
		SrRollbackCaptureSnap(state, &snap);
		if ( program != 0 )
			(void)SparkDeviceProgramDestroy(program);
		StageRunnerGraphPrefetchDrop(state, slot);
		state->graph_disabled[slot] = 1u;
		fprintf(stderr,
			"STAGE-PROGRAM-RECORD-FALLBACK key=%u rows=%u slot=%u status=%" PRId32
			" device=%s prefetch_dropped=%u active_graphs=%u/%u\n",
			slot_key, in->rows, slot, (int32_t)status, SparkDeviceLastError()->text,
			dropped, state->graph_active_count, state->graph_max_active);
		return;
	}
	const uint64_t gb = StageRunnerGraphEstimateBytes(state, avail_before, info.nodes);
	state->graph_bytes[slot] = gb;
	state->graph_total_bytes += gb;
	SrCommitCapturedGraph(state, in, slot, flags, program);
	state->capture_ns += SparkMonotonicNs() - started;
	SrLogCapturedGraph(state, prefetch, &info, slot_key, in->rows);
}

static SparkStatus StageRunnerGraphLaunch(
	SparkStageRunnerState *state, SparkDeviceProgram *program, SparkGpuStream stream)
{
	SparkStatus status = state->device_collective_created != 0
		? SparkTpDeviceCollectiveGraphPreLaunch(&state->device_collective, stream)
		: SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK && state->device_collective_created != 0 )
		status = SparkTpDeviceCollectiveGraphCancelSeed(&state->device_collective, stream);
	const uint64_t started = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK )
		status = SparkDeviceProgramRun(program, state->queue, 0, 0u);
	state->timing_graph_ns += SparkMonotonicNs() - started;
	state->timing_graph_steps++;
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr, "STAGE-GRAPH-LAUNCH-FAILED status=%" PRId32 " %s\n",
			(int32_t)status, SparkDeviceLastError()->text);
		return status;
	}
	state->graph_launched = 1u;
	state->graph_launches++;
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerGraphSettleBegin(SparkStageRunnerState *state, SparkGpuStream stream)
{
	if ( state->graph_launched != 0u && state->device_collective_created != 0 )
		return SparkTpDeviceCollectiveGraphSettleBegin(&state->device_collective, (void *)stream);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerGraphSettleFinish(SparkStageRunnerState *state)
{
	uint64_t collective_error = 0u;
	if ( state->graph_launched == 0u )
		return SPARK_STATUS_OK;
	state->graph_launched = 0u;
	if ( state->device_collective_created == 0 )
		return SPARK_STATUS_OK;
	SparkStatus status = SparkTpDeviceCollectiveGraphSettleFinish(
		&state->device_collective, &collective_error);
	if ( status == SPARK_STATUS_OK && collective_error != 0u )
		status = SPARK_STATUS_IO_ERROR;
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr, "STAGE-GRAPH-FAILED status=%" PRId32 " collective_error=%" PRIu64 "\n",
			(int32_t)status, collective_error);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

static void SrLogArrivalTiming(SparkStageRunnerState *state, uint32_t rank, uint64_t steps)
{
	if ( state->timing_arrival_marked == 0u )
		return;
	char arrivals[16u * 12u];
	size_t used = 0u;
	arrivals[0] = '\0';
	for ( uint32_t peer = 0u; peer < 16u && used < sizeof(arrivals); ++peer )
	{
		const uint64_t delta = state->timing_wait.peer_arrival_ns[peer] -
			state->timing_arrival_mark.peer_arrival_ns[peer];
		used += (size_t)snprintf(
			arrivals + used, sizeof(arrivals) - used,
			"%s%" PRIu64, peer != 0u ? "," : "", delta / steps / 1000u);
	}
	const uint64_t first_us = (state->timing_wait.first_arrival_ns -
		state->timing_arrival_mark.first_arrival_ns) / steps / 1000u;
	fprintf(stderr, "STAGE-STEP-ARRIVAL rank=%u steps=%" PRIu64 " first_us=%" PRIu64 " peer_us=%s\n",
		rank, steps, first_us, arrivals);
	state->timing_arrival_mark.first_arrival_ns = state->timing_wait.first_arrival_ns;
	memcpy(state->timing_arrival_mark.peer_arrival_ns,
		state->timing_wait.peer_arrival_ns, sizeof(state->timing_wait.peer_arrival_ns));
}

static void StageRunnerTiming(
	SparkStageRunnerState *state, uint32_t rank, uint64_t submit_ns, uint32_t steps_run)
{
	SparkTpDeviceCollectiveHardwareTiming step;
	state->timing_submit_ns += submit_ns;
	state->timing_steps += steps_run;
	if ( state->device_collective_created != 0 &&
			SparkTpDeviceCollectiveHardwareStats(&state->device_collective, &step) == SPARK_STATUS_OK )
	{
		state->timing_wait.source_wait_ns += step.source_wait_ns;
		state->timing_wait.peer_wait_ns += step.peer_wait_ns;
		state->timing_wait.copy_ns += step.copy_ns;
		state->timing_wait.combine_ns += step.combine_ns;
		if ( state->timing_arrival_marked == 0u )
		{
			state->timing_arrival_mark = step;
			state->timing_arrival_marked = 1u;
		}
		state->timing_wait.first_arrival_ns = step.first_arrival_ns;
		memcpy(state->timing_wait.peer_arrival_ns, step.peer_arrival_ns, sizeof(step.peer_arrival_ns));
	}
	if ( state->timing_steps < 64u )
		return;
	const uint64_t steps = state->timing_steps;
	SrLogArrivalTiming(state, rank, steps);
	const uint64_t graph_us = state->timing_graph_steps != 0u
		? state->timing_graph_ns / state->timing_graph_steps / 1000u : 0u;
	fprintf(stderr,
		"STAGE-STEP-TIMING rank=%u steps=%" PRIu64 " graph_steps=%" PRIu64
		" pair_allreduce=%" PRIu64 " allreduce=%" PRIu64 " submit_us=%" PRIu64
		" graph_us=%" PRIu64 " source_wait_us=%" PRIu64 " peer_wait_us=%" PRIu64
		" copy_us=%" PRIu64 " combine_us=%" PRIu64 "\n",
		rank, steps, state->timing_graph_steps, state->timing_pair_sums, state->timing_plain_sums,
		state->timing_submit_ns / steps / 1000u, graph_us,
		state->timing_wait.source_wait_ns / steps / 1000u,
		state->timing_wait.peer_wait_ns / steps / 1000u,
		state->timing_wait.copy_ns / steps / 1000u,
		state->timing_wait.combine_ns / steps / 1000u);
	if ( state->model_interface->report != 0 )
		state->model_interface->report(state->model, rank);
	state->timing_steps = 0u;
	state->timing_graph_steps = 0u;
	state->timing_pair_sums = 0u;
	state->timing_plain_sums = 0u;
	state->timing_submit_ns = 0u;
	state->timing_graph_ns = 0u;
	state->timing_wait.source_wait_ns = 0u;
	state->timing_wait.peer_wait_ns = 0u;
	state->timing_wait.copy_ns = 0u;
	state->timing_wait.combine_ns = 0u;
}

static uint32_t SrGraphCacheStale(
	const SparkStageRunnerState *state, uint32_t slot,
	const SparkStageRunnerStep *identity, uint8_t verify)
{
	const SparkStageRunnerDispatch *d = state->step_dispatch;
	if ( memcmp(&state->graph_input[slot], identity, sizeof(*identity)) != 0 )
		return 1u;
	if ( state->graph_verify[slot] != verify )
		return 1u;
	if ( state->graph_token_out[slot] != d->output_token_ids ||
			state->graph_score_out[slot] != d->output_scores )
		return 1u;
	return state->graph_distribution_count[slot] != d->distribution_count ? 1u : 0u;
}

static int32_t SrTryGraphStep(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerStep *in, uint32_t flags, SparkStatus *status_out)
{
	const uint32_t slot_key = StageRunnerGraphSlotKey(in);
	if ( slot_key == 0u || slot_key > STAGE_RUNNER_GRAPH_KEYS || state->step_dispatch == 0 )
		return 0;
	if ( StageRunnerGraphEligible(
			state, runner, in->graph_key, in->rows, in->sequences,
			in->commit, in->tree, in->last_rows_only) == 0u )
		return 0;
	const uint32_t slot = StageRunnerGraphSlot(
		slot_key, in->rows, StageRunnerStepSampled(state), in->last_rows_only);
	if ( state->graph_disabled[slot] != 0u )
		return 0;
	SparkStageRunnerStep identity;
	const uint8_t verify = (flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u ? 1u : 0u;
	StageRunnerGraphIdentity(in, state->geometry.graph_ignores_gather, &identity);
	if ( state->graph_program[slot] != 0 &&
			SrGraphCacheStale(state, slot, &identity, verify) != 0u )
		StageRunnerProgramDrop(state, slot);
	if ( state->graph_program[slot] == 0 )
		StageRunnerGraphCapture(state, runner, in, flags, state->stream);
	if ( state->graph_program[slot] == 0 )
		return 0;
	state->graph_last_use[slot] = ++state->graph_use_tick;
	*status_out = StageRunnerGraphLaunch(state, state->graph_program[slot], state->stream);
	return 1;
}

static SparkStatus StageRunnerStep(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerStep *in, uint32_t flags, SparkGpuStream stream)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( state->embed_gather == 1u )
	{
		status = StageRunnerGatherEmbedding(state, stream);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	if ( SrTryGraphStep(state, runner, in, flags, &status) != 0 )
		return status;
	if ( in->graph_key != 0u && state->resident == 0u && state->geometry.experts != 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: fatal: decode step key=%u rows=%u before every expert group"
			" is resident; it would run eager at about 6x the cost, so warm the pack before serving\n",
			in->graph_key, in->rows);
		abort();
	}
	if ( in->graph_key > 1u )
	{
		SparkStageRunnerStep eager = *in;
		eager.graph_key = 0u;
		return StageRunnerStepBody(state, runner, &eager, flags, stream);
	}
	return StageRunnerStepBody(state, runner, in, flags, stream);
}

static void SrKeepGraphEvict(SparkStageRunnerState *state, uint32_t keep_slot)
{
	while ( state->keep_graph_active_count >= STAGE_RUNNER_KEEP_GRAPH_MAX_ACTIVE ||
			(state->keep_graph_active_count > 1u && StageRunnerGraphMemPressure(state) != 0u) )
	{
		const uint32_t victim = StageRunnerFindLruVictim(
			state->keep_graph_program, state->keep_graph_last_use,
			STAGE_RUNNER_KEEP_GRAPH_SLOTS, keep_slot);
		if ( victim >= STAGE_RUNNER_KEEP_GRAPH_SLOTS )
			break;
		StageRunnerKeepProgramDrop(state, victim);
	}
}

static SparkStatus SrCopyKeepMetadata(
	SparkStageRunnerState *state, const uint32_t *kept,
	const uint32_t *path_rows, const uint32_t *path_begin, uint32_t sequences)
{
	const uint32_t *kept_src = kept;
	if ( state->verify_kept_host != 0 )
	{
		memcpy(state->verify_kept_host, kept, (size_t)sequences * sizeof(uint32_t));
		kept_src = state->verify_kept_host;
	}
	if ( SparkGpuMemcpyAsync(
			state->verify_kept, kept_src, (uint64_t)sequences * sizeof(uint32_t),
			SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( path_rows == 0 )
		return SPARK_STATUS_OK;
	const uint32_t path_count = path_begin[sequences];
	const uint32_t *rows_src = path_rows;
	const uint32_t *begin_src = path_begin;
	if ( state->verify_path_rows_host != 0 && state->verify_path_begin_host != 0 )
	{
		memcpy(state->verify_path_rows_host, path_rows, (size_t)path_count * sizeof(uint32_t));
		memcpy(state->verify_path_begin_host, path_begin, ((size_t)sequences + 1u) * sizeof(uint32_t));
		rows_src = state->verify_path_rows_host;
		begin_src = state->verify_path_begin_host;
	}
	if ( SparkGpuMemcpyAsync(
			state->verify_path_rows, rows_src, (uint64_t)path_count * sizeof(uint32_t),
			SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(
				state->verify_path_begin, begin_src, ((uint64_t)sequences + 1u) * sizeof(uint32_t),
				SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus SrRecordKeepProgram(
	SparkStageRunnerState *state, const SparkStageRunnerStep *keep_step,
	const SparkStageRunnerStep *identity, uint32_t slot, uint32_t *handled_out)
{
	SparkDeviceProgram *program = 0;
	SparkDeviceProgramInfo info;
	*handled_out = 0u;
	SrKeepGraphEvict(state, slot);
	const uint64_t avail_before = state->tp_degree > 1u ? 0u : StageRunnerMemInfo(0);
	memset(&info, 0, sizeof(info));
	SparkStatus status = SparkDeviceProgramRecord(state->queue, "stage runner keep rows");
	if ( status == SPARK_STATUS_OK )
	{
		status = state->model_interface->keep_rows(
			state->model, keep_step, state->verify_kept, state->stream);
		const SparkStatus finished = SparkDeviceProgramFinish(state->queue, &program);
		if ( status != SPARK_STATUS_OK )
		{
			if ( program != 0 )
				(void)SparkDeviceProgramDestroy(program);
			*handled_out = 1u;
			return status;
		}
		status = finished;
	}
	if ( status == SPARK_STATUS_OK && program != 0 )
		status = SparkDeviceProgramGetInfo(program, &info);
	if ( status == SPARK_STATUS_OK && program != 0 )
	{
		*handled_out = 1u;
		if ( info.nodes == 0u )
		{
			(void)SparkDeviceProgramDestroy(program);
			state->keep_graph_noop[slot] = 1u;
			state->keep_graph_input[slot] = *identity;
			return SPARK_STATUS_OK;
		}
		const uint64_t kb = StageRunnerGraphEstimateBytes(state, avail_before, info.nodes);
		state->keep_graph_program[slot] = program;
		state->keep_graph_active_count++;
		state->keep_graph_bytes[slot] = kb;
		state->keep_graph_total_bytes += kb;
		state->keep_graph_input[slot] = *identity;
		state->keep_graph_last_use[slot] = ++state->keep_graph_use_tick;
		return SparkDeviceProgramRun(program, state->queue, 0, 0u);
	}
	if ( program != 0 )
		(void)SparkDeviceProgramDestroy(program);
	state->keep_graph_disabled[slot] = 1u;
	return SPARK_STATUS_OK;
}

static uint32_t SrKeepGraphEligible(
	const SparkStageRunnerState *state, const SparkStageRunnerStep *keep_step, uint32_t slot_key)
{
	if ( state->programs == 0u || state->graph_max_active == 0u || state->queue == 0 )
		return 0u;
	if ( slot_key == 0u || slot_key > STAGE_RUNNER_GRAPH_KEYS )
		return 0u;
	return (keep_step->rows != 0u && keep_step->rows <= STAGE_RUNNER_GRAPH_ROWS) ? 1u : 0u;
}

#define SR_KEEP_RUN_SIG \
	SparkStageRunnerState *state, const SparkStageRunnerStep *keep_step, \
	const uint32_t *kept, const uint32_t *path_rows, const uint32_t *path_begin, \
	uint32_t sequences
static SparkStatus StageRunnerKeepRun(SR_KEEP_RUN_SIG)
{
	const uint32_t slot_key = StageRunnerGraphSlotKey(keep_step);
	const uint32_t eligible = SrKeepGraphEligible(state, keep_step, slot_key);
	const uint32_t slot = eligible != 0u
		? (slot_key - 1u) * STAGE_RUNNER_GRAPH_ROWS + keep_step->rows - 1u : 0u;
	SparkStageRunnerStep identity;
	if ( eligible != 0u )
	{
		StageRunnerGraphIdentity(keep_step, 1u, &identity);
		if ( state->keep_graph_noop[slot] != 0u &&
				memcmp(&state->keep_graph_input[slot], &identity, sizeof(identity)) == 0 )
			return SPARK_STATUS_OK;
	}
	const SparkStatus copy_st = SrCopyKeepMetadata(state, kept, path_rows, path_begin, sequences);
	if ( copy_st != SPARK_STATUS_OK )
		return copy_st;
	if ( eligible != 0u && state->keep_graph_disabled[slot] == 0u )
	{
		if ( state->keep_graph_program[slot] != 0 &&
				memcmp(&state->keep_graph_input[slot], &identity, sizeof(identity)) != 0 )
			StageRunnerKeepProgramDrop(state, slot);
		if ( state->keep_graph_program[slot] != 0 )
		{
			state->keep_graph_last_use[slot] = ++state->keep_graph_use_tick;
			return SparkDeviceProgramRun(state->keep_graph_program[slot], state->queue, 0, 0u);
		}
		uint32_t handled = 0u;
		const SparkStatus rec_st = SrRecordKeepProgram(state, keep_step, &identity, slot, &handled);
		if ( handled != 0u )
			return rec_st;
	}
	return state->model_interface->keep_rows(state->model, keep_step, state->verify_kept, state->stream);
}
