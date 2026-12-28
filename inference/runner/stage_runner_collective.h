#pragma once

#include "inference/runner/stage_runner_types.h"

static void StageRunnerEmbedCompletion(
	void *context, const SparkTpDeviceCollectiveCompletion *completion)
{
	(void)context;
	(void)completion;
}

#define SR_SUBMISSION_INIT_SIG \
	SparkTpDeviceCollectiveSubmission *submission, uint32_t deferred, \
	const SparkStageRunnerState *state, SparkGpuStream stream, uint32_t active, \
	const void *local, void *full, uint64_t ordinal
static void StageRunnerSubmissionInit(SR_SUBMISSION_INIT_SIG)
{
	memset(submission, 0, sizeof(*submission));
	submission->abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
	submission->descriptor_bytes = sizeof(*submission);
	submission->active_sequence_count = active;
	submission->logical_sequence_count = state->logical_sequence_count;
	submission->flags = SPARK_TP_DEVICE_COLLECTIVE_SUBMISSION_STREAM_ORDERED_COMPLETION;
	submission->ordinal = ordinal;
	submission->local_device = local;
	submission->full_device = full;
	submission->cuda_stream = stream;
	submission->completion_function = deferred != 0u ? 0 : StageRunnerEmbedCompletion;
}

#define SR_ENQUEUE_GUARDED_SIG \
	SparkStageRunnerState *state, const SparkTpDeviceCollectiveSubmission *submission, \
	uint32_t operation, uint32_t stage, uint32_t allow_wire, uint32_t allow_2d
static SparkStatus StageRunnerEnqueueGuarded(SR_ENQUEUE_GUARDED_SIG)
{
	const uint32_t prev_wire = SparkTpMeshFastSetWireCodecAllowed(allow_wire);
	const uint32_t prev_2d = SparkTpMeshFastSetTwoDAllowed(allow_2d);
	SparkStatus status;
	if ( stage == SPARK_STAGE_RUNNER_ROUND_FINISH )
		status = SparkTpDeviceCollectiveFinish(&state->device_collective);
	else if ( stage == SPARK_STAGE_RUNNER_ROUND_BEGIN )
		status = SparkTpDeviceCollectiveBegin(&state->device_collective, submission, operation);
	else
		status = SparkTpDeviceCollectiveEnqueue(&state->device_collective, submission, operation);
	(void)SparkTpMeshFastSetTwoDAllowed(prev_2d);
	(void)SparkTpMeshFastSetWireCodecAllowed(prev_wire);
	return status;
}

static SparkStatus StageRunnerMeshReady(
	SparkStageRunnerState *state, uint32_t rank, uint32_t timeout_milli)
{
	const uint64_t started = SparkMonotonicNs();
	const uint64_t limit = (uint64_t)(timeout_milli ? timeout_milli : 300000u) * UINT64_C(1000000);
	const struct timespec pause = { 0, 20000000 };
	uint32_t waited = 0u;
	SparkStatus status = SparkTpDeviceCollectiveReady(&state->device_collective);
	while ( status == SPARK_STATUS_BUSY )
	{
		const uint64_t elapsed = SparkMonotonicNs() - started;
		if ( elapsed > limit )
		{
			fprintf(stderr, "MESH-ATTACH-TIMEOUT rank=%u waited_ms=%" PRIu64 ": weightd mesh not ready\n",
				rank, elapsed / UINT64_C(1000000));
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		waited = 1u;
		(void)nanosleep(&pause, 0);
		status = SparkTpDeviceCollectiveReady(&state->device_collective);
	}
	if ( status == SPARK_STATUS_OK && waited != 0u )
	{
		const uint64_t waited_ms = (SparkMonotonicNs() - started) / UINT64_C(1000000);
		fprintf(stderr, "MESH-READY rank=%u waited_ms=%" PRIu64 "\n", rank, waited_ms);
	}
	return status;
}

static SparkStatus StageRunnerVerifyCollectives(SparkStageRunnerState *state, SparkGpuStream stream)
{
	const SparkStatus status = state->device_collective_created != 0
		? SparkTpDeviceCollectiveVerifyDeferred(&state->device_collective, stream)
		: SPARK_STATUS_OK;
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr, "sparkpipe_stage_runner: deferred collective rounds failed status=%" PRId32 "\n",
			(int32_t)status);
	return status;
}

static SparkStatus StageRunnerTakeFailure(SparkStageRunnerState *state)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( state->copy_failed != 0u )
	{
		fprintf(stderr, "sparkpipe_stage_runner: a stream-ordered copy failed\n");
		status = SPARK_STATUS_IO_ERROR;
	}
	else if ( state->tp_collective_failed != 0u )
	{
		fprintf(stderr, "sparkpipe_stage_runner: a tensor-parallel collective failed\n");
		status = SPARK_STATUS_INTERNAL_ERROR;
	}
	state->copy_failed = 0u;
	state->tp_collective_failed = 0u;
	return status;
}

static uint32_t SrPrefillWireAllowed(const SparkStageRunnerState *state, uint32_t flags)
{
	const uint32_t mask = SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY;
	if ( (flags & mask) != SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL )
		return 0u;
	if ( state->logical_sequence_count == 1u )
		return state->rows >= 512u ? 3u : 0u;
	return state->logical_sequence_count > 8u ? 3u : 0u;
}

#define SR_SUM_OP_SIG \
	SparkStageRunnerState *state, uint32_t flags, uint32_t operation, \
	uint32_t stage, uint32_t rows, uint32_t row_elements
static uint32_t StageRunnerSumOperation(SR_SUM_OP_SIG)
{
	const uint32_t width = row_elements != 0u ? row_elements : state->geometry.hidden;
	const uint64_t elements = (uint64_t)rows * width;
	if ( SparkTpMeshFastWireCodec() != SPARK_TP_MESH_WIRE_CODEC_BF16 &&
			elements >= SPARK_TP_MESH_WIRE_MIN_ELEMENTS )
		return operation;
	const uint32_t mask = SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY;
	const uint32_t is_prefill = (flags & mask) == SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL ? 1u : 0u;
	const uint32_t can_pair = (operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16 &&
		stage == SPARK_STAGE_RUNNER_ROUND_ALL && is_prefill != 0u) ? 1u : 0u;
	if ( can_pair != 0u &&
			SparkTpDeviceCollectiveSupportsPairAllReduce(&state->device_collective, rows, row_elements) != 0u )
		return SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16;
	return operation;
}

static void StageRunnerCountSum(SparkStageRunnerState *state, uint32_t operation)
{
	if ( operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16 )
		state->wave_pair_sums++;
	if ( operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16 )
		state->wave_plain_sums++;
}

static void StageRunnerSumReport(SparkStageRunnerState *state, uint32_t flags, uint32_t rows)
{
#ifdef DEBUG
	if ( (flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u )
	{
		fprintf(stderr, "TP-ROUND rank=%u rows=%u pair_allreduce=%u allreduce=%u\n",
			state->tp_rank, rows, state->wave_pair_sums, state->wave_plain_sums);
	}
#else
	(void)flags;
	(void)rows;
#endif
	state->timing_pair_sums += state->wave_pair_sums;
	state->timing_plain_sums += state->wave_plain_sums;
	state->wave_pair_sums = 0u;
	state->wave_plain_sums = 0u;
}

static void StageRunnerSumSelection(SparkStageRunnerState *state, uint32_t max_rows)
{
	uint32_t rows = 1u;
	while ( rows <= max_rows &&
			SparkTpDeviceCollectiveSupportsPairAllReduce(&state->device_collective, rows, 0u) == 0u )
		++rows;
	fprintf(stderr,
		"TP-SUM-SELECTION rank=%u degree=%u rule=prefill-not-verify pair_allreduce_from_rows=%u max_rows=%u\n",
		state->tp_rank, state->tp_degree, rows <= max_rows ? rows : 0u, max_rows);
}

static SparkStatus StageRunnerReduceBf16(
	SparkStageRunnerState *state, SparkGpuStream stream, const uint16_t *device_values, uint32_t rows)
{
	SparkTpDeviceCollectiveSubmission submission;
	if ( state->device_collective_created == 0 )
		return state->tp_degree > 1u ? SPARK_STATUS_INTERNAL_ERROR : SPARK_STATUS_OK;
	const uint32_t operation = StageRunnerSumOperation(
		state, state->sum_flags, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		SPARK_STAGE_RUNNER_ROUND_ALL, rows, 0u);
	const uint32_t allow_wire = SrPrefillWireAllowed(state, state->sum_flags);
	StageRunnerSubmissionInit(
		&submission, state->device_collective_deferred, state, stream,
		rows, device_values, (void *)device_values, StageRunnerNextOrdinal(state));
	const SparkStatus status = StageRunnerEnqueueGuarded(
		state, &submission, operation, 0u, allow_wire, 0u);
	if ( status == SPARK_STATUS_OK )
		StageRunnerCountSum(state, operation);
	return status;
}

#define SR_SPLIT_SUM_SIG \
	const SparkStageRunnerState *state, uint32_t flags, uint32_t operation, \
	uint32_t stage, uint32_t rows, uint32_t row_elements
static uint32_t StageRunnerSplitSum(SR_SPLIT_SUM_SIG)
{
	if ( operation != SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16 ||
			stage != SPARK_STAGE_RUNNER_ROUND_ALL )
		return 0u;
	if ( state->sum_share == 0 || state->device_collective_deferred == 0u || state->tp_degree == 0u )
		return 0u;
	const uint32_t mask = SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY;
	if ( (flags & mask) != SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL )
		return 0u;
	const uint32_t width = row_elements != 0u ? row_elements : state->geometry.hidden;
	const uint64_t elements = (uint64_t)rows * width;
	if ( rows < STAGE_RUNNER_SPLIT_SUM_ROWS || rows % state->tp_degree != 0u )
		return 0u;
	if ( elements / state->tp_degree > state->sum_share_elements )
		return 0u;
	return SparkTpMeshScatterPipelined(
		elements, state->tp_degree, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u ? 1u : 0u;
}

#define SR_LONE_ROUND_SIG \
	SparkStageRunnerState *state, SparkDeviceQueue *queue, uint32_t operation, \
	uint32_t stage, uint32_t rows, uint32_t row_elements, const void *local, void *full
static SparkStatus StageRunnerLoneRound(SR_LONE_ROUND_SIG)
{
	const uint32_t width = row_elements != 0u ? row_elements : state->geometry.hidden;
	const uint64_t elements = (uint64_t)rows * width;
	uint64_t element_bytes = sizeof(uint16_t);
	if ( operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64 )
		element_bytes = sizeof(uint64_t);
	else if ( operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_F32 )
		element_bytes = sizeof(float);
	if ( stage == SPARK_STAGE_RUNNER_ROUND_FINISH || local == full || elements == 0u )
		return SPARK_STATUS_OK;
	if ( local == 0 || full == 0 ||
			SparkGpuMemcpyAsync(full, local, elements * element_bytes,
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, queue) != SPARK_GPU_SUCCESS )
	{
		state->tp_collective_failed = 1u;
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

#define SR_MESH_ROUND_SIG \
	SparkStageRunnerState *state, uint32_t flags, SparkDeviceQueue *queue, \
	uint32_t operation, uint32_t stage, uint32_t rows, uint32_t row_elements, \
	const void *local, void *full
static SparkStatus StageRunnerMeshRound(SR_MESH_ROUND_SIG)
{
	const uint32_t nw = (stage & SPARK_STAGE_RUNNER_ROUND_NO_WIRE) != 0u ? 1u : 0u;
	SparkTpDeviceCollectiveSubmission submission;
	stage &= ~SPARK_STAGE_RUNNER_ROUND_NO_WIRE;
	if ( state->device_collective_created == 0 && state->tp_degree == 1u )
		return StageRunnerLoneRound(state, queue, operation, stage, rows, row_elements, local, full);
	if ( state->device_collective_created == 0 )
	{
		state->tp_collective_failed = 1u;
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	operation = StageRunnerSumOperation(state, flags, operation, stage, rows, row_elements);
	if ( StageRunnerSplitSum(state, flags, operation, stage, rows, row_elements) != 0u )
	{
		SparkStatus split_st = StageRunnerMeshRound(
			state, flags, queue, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16,
			stage, rows, row_elements, local, state->sum_share);
		if ( split_st == SPARK_STATUS_OK )
		{
			split_st = StageRunnerMeshRound(
				state, flags, queue, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
				stage, rows / state->tp_degree, row_elements, state->sum_share, full);
		}
		return split_st;
	}
	const uint32_t allow_wire = (nw == 0u && stage == SPARK_STAGE_RUNNER_ROUND_ALL)
		? SrPrefillWireAllowed(state, flags) : 0u;
	if ( stage != SPARK_STAGE_RUNNER_ROUND_FINISH )
	{
		StageRunnerSubmissionInit(
			&submission, state->device_collective_deferred, state, queue,
			rows, local, full, StageRunnerNextOrdinal(state));
		submission.row_elements = row_elements;
	}
	const SparkStatus status = StageRunnerEnqueueGuarded(
		state, &submission, operation, stage, allow_wire, 0u);
	if ( status != SPARK_STATUS_OK )
		state->tp_collective_failed = 1u;
	else if ( stage != SPARK_STAGE_RUNNER_ROUND_FINISH )
		StageRunnerCountSum(state, operation);
	return status;
}

static SparkStatus StageRunnerMarkedRound(SR_MESH_ROUND_SIG)
{
	const uint32_t mark = (state->layer_marks != 0u &&
		state->round_marks < STAGE_RUNNER_ROUND_MARKS) ? 1u : 0u;
	if ( state->layer_marks != 0u && mark == 0u )
		state->round_unmarked++;
	if ( mark != 0u &&
			SparkGpuEventRecord(state->round_event[2u * state->round_marks], queue) != SPARK_GPU_SUCCESS )
		state->layer_marks = 0u;
	const SparkStatus status = StageRunnerMeshRound(
		state, flags, queue, operation, stage, rows, row_elements, local, full);
	if ( mark != 0u && state->layer_marks != 0u )
	{
		if ( SparkGpuEventRecord(state->round_event[2u * state->round_marks + 1u], queue) != SPARK_GPU_SUCCESS )
			state->layer_marks = 0u;
		else
			state->round_layer[state->round_marks++] = state->layer_mark_last + 1u;
	}
	return status;
}

#define SR_ROUND_SERVICE_SIG \
	void *context, SparkDeviceQueue *queue, uint32_t operation, uint32_t stage, \
	uint32_t rows, uint32_t row_elements, const void *local, void *full
static SparkStatus StageRunnerRoundService(SR_ROUND_SERVICE_SIG)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	return StageRunnerMarkedRound(
		state, state->sum_flags, queue, operation, stage, rows, row_elements, local, full);
}

static uint32_t StageRunnerPublishedService(void *context)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	return state->device_collective_created != 0
		? SparkTpDeviceCollectivePublished(&state->device_collective) : 0u;
}

static void StageRunnerFailService(void *context, SparkStatus status)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	if ( status == SPARK_STATUS_IO_ERROR )
		state->copy_failed = 1u;
	else
		state->tp_collective_failed = 1u;
}

static SparkStatus StageRunnerChainBegin(SparkStageRunnerState *state, uint64_t request_id)
{
	SparkStatus status = StageRunnerVerifyCollectives(state, state->stream);
	if ( status == SPARK_STATUS_OK && state->device_collective_created != 0 )
	{
		status = SparkTpDeviceCollectiveChainKeyQueue(
			&state->device_collective, request_id, (void *)state->stream);
	}
	return status;
}

static SparkStatus StageRunnerChainEnd(SparkStageRunnerState *state, SparkGpuStream stream)
{
	SparkStatus status = StageRunnerVerifyCollectives(state, stream);
	if ( status == SPARK_STATUS_OK && state->device_collective_created != 0 )
		status = SparkTpDeviceCollectiveEndChain(&state->device_collective, stream);
	return status;
}
