#pragma once

#include "inference/runner/stage_runner_head.h"

static SparkStatus StageRunnerExpertWeightsService(
	void *context, uint32_t layer, const uint32_t *group_row_offset_device,
	uint32_t routed_rows, const void **w1, const void **w2);
static SparkStatus SrWeightsAheadSvc(
	void *context, uint32_t layer, uint32_t routed_rows, const void **w1, const void **w2);

#define SR_LANE_WEIGHTS_SIG \
	void *c, uint32_t l, const uint32_t *g, uint32_t r, const void **w1, const void **w2
static SparkStatus StageRunnerLaneExpertWeights(SR_LANE_WEIGHTS_SIG)
{
	return StageRunnerExpertWeightsService(((StageRunnerLane *)c)->state, l, g, r, w1, w2);
}

static SparkStatus SrLaneWeightsAhead(
	void *c, uint32_t l, uint32_t r, const void **w1, const void **w2)
{
	return SrWeightsAheadSvc(((StageRunnerLane *)c)->state, l, r, w1, w2);
}

static uint32_t StageRunnerLanePublished(void *c)
{
	return StageRunnerPublishedService(((StageRunnerLane *)c)->state);
}

static void StageRunnerLaneLayerDone(void *c, uint32_t l)
{
	StageRunnerLane *lane = (StageRunnerLane *)c;
	if ( lane->index == 0u )
		StageRunnerLayerDoneService(lane->state, l);
}

static void StageRunnerLaneFail(void *context, SparkStatus status)
{
	StageRunnerLane *lane = (StageRunnerLane *)context;
	StageRunnerLanes *lanes = &lane->state->lanes;
	pthread_mutex_lock(&lanes->lock);
	StageRunnerFailService(lane->state, status);
	lanes->failed = 1u;
	pthread_cond_broadcast(&lanes->wake);
	pthread_mutex_unlock(&lanes->lock);
}

static SparkStatus StageRunnerLaneFollow(
	StageRunnerLanes *lanes, StageRunnerLane *lane, const StageRunnerLane *leader)
{
	while ( lanes->failed == 0u && leader->finished == 0u && leader->epoch < lane->epoch )
		pthread_cond_wait(&lanes->wake, &lanes->lock);
	if ( lanes->failed != 0u )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkGpuEvent wait_ev = leader->epoch < lane->epoch
		? leader->ready : leader->epoch_event[lane->epoch % STAGE_RUNNER_LANE_EPOCH_EVENTS];
	return SparkGpuStreamWaitEvent(lane->stream, wait_ev, 0u) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static uint32_t StageRunnerLaneTurn(const StageRunnerLane *lane, const StageRunnerLane *other)
{
	if ( lane->holding != 0u )
		return 1u;
	if ( other->holding != 0u )
		return 0u;
	if ( other->finished != 0u || other->epoch > lane->epoch )
		return 1u;
	if ( other->epoch < lane->epoch )
		return 0u;
	if ( other->group_rounds > lane->group_rounds )
		return 1u;
	return (other->group_rounds == lane->group_rounds && lane->index == 0u) ? 1u : 0u;
}

static void StageRunnerLaneRowState(void *context, uint32_t layer, uint32_t phase)
{
	StageRunnerLane *lane = (StageRunnerLane *)context;
	StageRunnerLanes *lanes = &lane->state->lanes;
	SparkStatus status = SPARK_STATUS_OK;
	(void)layer;
	if ( (lane->index == 0u) != (phase == SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN) )
		return;
	pthread_mutex_lock(&lanes->lock);
	lane->epoch++;
	lane->group_rounds = 0u;
	if ( lane->index == 0u )
	{
		const SparkGpuEvent ev = lane->epoch_event[lane->epoch % STAGE_RUNNER_LANE_EPOCH_EVENTS];
		if ( SparkGpuEventRecord(ev, lane->stream) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_IO_ERROR;
	}
	pthread_cond_broadcast(&lanes->wake);
	if ( status == SPARK_STATUS_OK && lane->index != 0u )
		status = StageRunnerLaneFollow(lanes, lane, &lanes->lane[0]);
	if ( status != SPARK_STATUS_OK )
	{
		StageRunnerFailService(lane->state, status);
		lanes->failed = 1u;
		pthread_cond_broadcast(&lanes->wake);
	}
	pthread_mutex_unlock(&lanes->lock);
}

static SparkStatus SrLaneSyncStream(SparkGpuStream src, SparkGpuStream dst, SparkGpuEvent ev)
{
	if ( SparkGpuEventRecord(ev, src) != SPARK_GPU_SUCCESS ||
			SparkGpuStreamWaitEvent(dst, ev, 0u) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	return SPARK_STATUS_OK;
}

static SparkStatus SrLaneWaitTurn(
	StageRunnerLanes *lanes, StageRunnerLane *lane, const StageRunnerLane *other, uint32_t sb)
{
	SparkStatus status = SPARK_STATUS_OK;
	while ( lanes->failed == 0u && StageRunnerLaneTurn(lane, other) == 0u )
		pthread_cond_wait(&lanes->wake, &lanes->lock);
	if ( lanes->failed != 0u )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( sb != SPARK_STAGE_RUNNER_ROUND_FINISH )
		status = SrLaneSyncStream(lane->stream, lane->state->stream, lane->ready);
	return status;
}

static SparkStatus SrCheckLaneRound(
	const StageRunnerLane *lane, SparkDeviceQueue *queue, uint32_t sb)
{
	if ( (SparkGpuStream)queue == lane->stream &&
			(sb == SPARK_STAGE_RUNNER_ROUND_FINISH) == (lane->holding != 0u) )
		return SPARK_STATUS_OK;
	fprintf(stderr,
		"sparkpipe_stage_runner: lane %u refused a stage %u round (holding %u) on its stream %s\n",
		lane->index, sb, lane->holding, (SparkGpuStream)queue == lane->stream ? "yes" : "no");
	return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus StageRunnerLaneRound(SR_ROUND_SERVICE_SIG)
{
	StageRunnerLane *lane = (StageRunnerLane *)context;
	SparkStageRunnerState *state = lane->state;
	StageRunnerLanes *lanes = &state->lanes;
	StageRunnerLane *other = &lanes->lane[lane->index ^ 1u];
	const uint32_t sb = stage & ~SPARK_STAGE_RUNNER_ROUND_NO_WIRE;
	SparkStatus status = SrCheckLaneRound(lane, queue, sb);
	pthread_mutex_lock(&lanes->lock);
	if ( status == SPARK_STATUS_OK )
		status = SrLaneWaitTurn(lanes, lane, other, sb);
	if ( status == SPARK_STATUS_OK )
	{
		status = StageRunnerMarkedRound(
			state, lane->sum_flags, state->stream, operation, stage, rows, row_elements, local, full);
	}
	lane->holding = (status == SPARK_STATUS_OK && sb == SPARK_STAGE_RUNNER_ROUND_BEGIN) ? 1u : 0u;
	if ( status == SPARK_STATUS_OK && lane->holding == 0u )
		status = SrLaneSyncStream(state->stream, lane->stream, lane->landed);
	if ( lane->holding == 0u )
	{
		lane->rounds++;
		lane->group_rounds++;
	}
	if ( status != SPARK_STATUS_OK )
		lanes->failed = 1u;
	pthread_cond_broadcast(&lanes->wake);
	pthread_mutex_unlock(&lanes->lock);
	return status;
}

static SparkStatus SrRunLayerLoop(
	const SparkStageRunnerModelInterface *table, void *model, void *frame,
	uint32_t layers, SparkGpuStream stream)
{
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t layer = 0u; layer < layers && status == SPARK_STATUS_OK; ++layer )
		status = table->layer(model, frame, layer, stream);
	if ( status == SPARK_STATUS_OK && table->wave_end != 0 )
		status = table->wave_end(model, frame, stream);
	return status;
}

static SparkStatus StageRunnerModelRun(
	SparkStageRunnerState *state, void *model, void *frame,
	const SparkStageRunnerStep *in, SparkGpuStream stream)
{
	const SparkStageRunnerModelInterface *table = state->model_interface;
	uint32_t more = 1u;
	if ( table->layer == 0 )
		return table->step(model, in, stream);
	SparkStatus status = table->begin(model, in, frame, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	do
	{
		if ( table->wave != 0 )
		{
			status = table->wave(model, frame, stream, &more);
			if ( status != SPARK_STATUS_OK || more == 0u )
				break;
		}
		status = SrRunLayerLoop(table, model, frame, state->geometry.layer_count, stream);
	} while ( status == SPARK_STATUS_OK && table->wave != 0 );
	return table->end(model, frame, status, stream);
}

static void StageRunnerLaneRun(StageRunnerLanes *lanes, StageRunnerLane *lane)
{
	SparkStatus status = StageRunnerModelRun(
		lane->state, lane->model, lane->frame, &lane->step, lane->stream);
	pthread_mutex_lock(&lanes->lock);
	if ( status == SPARK_STATUS_OK &&
			SparkGpuEventRecord(lane->ready, lane->stream) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_IO_ERROR;
	lane->status = status;
	lane->finished = 1u;
	if ( status != SPARK_STATUS_OK )
		lanes->failed = 1u;
	pthread_cond_broadcast(&lanes->wake);
	pthread_mutex_unlock(&lanes->lock);
}

static void *StageRunnerLaneWorker(void *argument)
{
	StageRunnerLanes *lanes = (StageRunnerLanes *)argument;
	uint64_t seen = 0u;
	(void)SparkGpuSetDevice(lanes->device);
	pthread_mutex_lock(&lanes->lock);
	for ( ;; )
	{
		while ( lanes->stop == 0u && lanes->job == seen )
			pthread_cond_wait(&lanes->wake, &lanes->lock);
		if ( lanes->stop != 0u )
			break;
		seen = lanes->job;
		pthread_mutex_unlock(&lanes->lock);
		StageRunnerLaneRun(lanes, &lanes->lane[1]);
		pthread_mutex_lock(&lanes->lock);
		lanes->job_done = seen;
		pthread_cond_broadcast(&lanes->wake);
	}
	pthread_mutex_unlock(&lanes->lock);
	return 0;
}

static void sr_destroy_one_lane(StageRunnerLane *lane)
{
	if ( lane->stream != 0 )
		(void)SparkGpuStreamDestroy(lane->stream);
	if ( lane->ready != 0 )
		(void)SparkGpuEventDestroy(lane->ready);
	if ( lane->landed != 0 )
		(void)SparkGpuEventDestroy(lane->landed);
	for ( uint32_t e = 0u; e < STAGE_RUNNER_LANE_EPOCH_EVENTS; ++e )
	{
		if ( lane->epoch_event[e] != 0 )
			(void)SparkGpuEventDestroy(lane->epoch_event[e]);
	}
	(void)SparkGpuFree(lane->row_begin);
	(void)SparkGpuFree(lane->context_length);
	sr_free_mem(lane->frame);
	lane->frame = 0;
}

static void sr_destroy_lanes(SparkStageRunnerState *state)
{
	StageRunnerLanes *lanes = &state->lanes;
	if ( lanes->created == 0u )
		return;
	if ( lanes->worker_started != 0u )
	{
		pthread_mutex_lock(&lanes->lock);
		lanes->stop = 1u;
		pthread_cond_broadcast(&lanes->wake);
		pthread_mutex_unlock(&lanes->lock);
		(void)pthread_join(lanes->worker, 0);
		lanes->worker_started = 0u;
	}
	for ( uint32_t i = 0u; i < SPARK_STAGE_RUNNER_LANES; ++i )
		sr_destroy_one_lane(&lanes->lane[i]);
	if ( lanes->fork != 0 )
		(void)SparkGpuEventDestroy(lanes->fork);
	if ( lanes->host_stage != 0 )
		(void)SparkGpuFreeHost(lanes->host_stage);
	pthread_cond_destroy(&lanes->wake);
	pthread_mutex_destroy(&lanes->lock);
	memset(lanes, 0, sizeof(*lanes));
}
#define StageRunnerDestroyLanes sr_destroy_lanes

static uint32_t StageRunnerLanesSplit(
	const SparkStageRunnerState *state, const SparkStageRunnerStep *in)
{
	const uint32_t first = in->rows / 2u / STAGE_RUNNER_LANE_ALIGN * STAGE_RUNNER_LANE_ALIGN;
	const uint32_t floor = state->model_interface->chunk_rows > STAGE_RUNNER_LANE_MIN_ROWS
		? state->model_interface->chunk_rows : STAGE_RUNNER_LANE_MIN_ROWS;
	const uint32_t meta_bad = (state->lanes.created == 0u || in->sequences != 1u ||
		in->last_rows_only == 0u) ? 1u : 0u;
	const uint32_t host_bad = (in->host_positions == 0 || in->host_sequence_of_row == 0) ? 1u : 0u;
	const uint32_t res_bad = (state->resident == 0u && state->geometry.experts != 0u) ? 1u : 0u;
	if ( meta_bad != 0u || host_bad != 0u || res_bad != 0u )
		return 0u;
	if ( first < floor || in->rows - first < floor ||
			in->host_sequence_of_row[0] >= state->lanes.context_entries )
		return 0u;
	for ( uint32_t i = 1u; i < in->rows; ++i )
	{
		if ( in->host_positions[i] != in->host_positions[0] + i ||
				in->host_sequence_of_row[i] != in->host_sequence_of_row[0] )
			return 0u;
	}
	return first;
}

static void SrAssignLaneSteps(
	SparkStageRunnerState *state, const SparkStageRunnerStep *in, uint32_t first, uint32_t flags)
{
	StageRunnerLanes *lanes = &state->lanes;
	StageRunnerLane *a = &lanes->lane[0];
	StageRunnerLane *b = &lanes->lane[1];
	const uint64_t offset = (uint64_t)first * state->geometry.hidden;
	a->sum_flags = flags;
	b->sum_flags = flags;
	a->step = *in;
	a->step.rows = first;
	a->step.context_length = a->context_length;
	a->step.sequence_row_begin = a->row_begin;
	a->step.gather_context = in->gather_context != 0u ? lanes->host_stage[4] : 0u;
	b->step = *in;
	b->step.rows = in->rows - first;
	b->step.dispatch_row_offset = in->dispatch_row_offset + first;
	b->step.hidden_bf16 = in->hidden_bf16 + offset;
	b->step.positions = in->positions + first;
	b->step.sequence_of_row = in->sequence_of_row + first;
	b->step.sequence_row_begin = b->row_begin;
	b->step.token_ids = in->token_ids != 0 ? in->token_ids + first : 0;
	b->step.host_positions = in->host_positions + first;
	b->step.host_sequence_of_row = in->host_sequence_of_row + first;
}

static SparkStatus SrStageLaneFork(
	SparkStageRunnerState *state, const SparkStageRunnerStep *in,
	uint32_t first, uint32_t flags, SparkGpuStream stream)
{
	StageRunnerLanes *lanes = &state->lanes;
	StageRunnerLane *a = &lanes->lane[0];
	StageRunnerLane *b = &lanes->lane[1];
	const uint32_t slot = in->host_sequence_of_row[0];
	lanes->host_stage[0] = 0u;
	lanes->host_stage[1] = first;
	lanes->host_stage[2] = 0u;
	lanes->host_stage[3] = in->rows - first;
	lanes->host_stage[4] = in->host_positions[first - 1u] + 1u;
	const SparkGpuError c0 = SparkGpuMemcpyAsync(
		a->row_begin, lanes->host_stage, 2u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream);
	const SparkGpuError c1 = SparkGpuMemcpyAsync(
		b->row_begin, lanes->host_stage + 2u, 2u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream);
	const SparkGpuError c2 = SparkGpuMemcpyAsync(
		a->context_length, in->context_length, (uint64_t)lanes->context_entries * sizeof(uint32_t),
		SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream);
	const SparkGpuError c3 = SparkGpuMemcpyAsync(
		a->context_length + slot, lanes->host_stage + 4u, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream);
	if ( c0 != SPARK_GPU_SUCCESS || c1 != SPARK_GPU_SUCCESS ||
			c2 != SPARK_GPU_SUCCESS || c3 != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( SparkGpuEventRecord(lanes->fork, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuStreamWaitEvent(a->stream, lanes->fork, 0u) != SPARK_GPU_SUCCESS ||
			SparkGpuStreamWaitEvent(b->stream, lanes->fork, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	SrAssignLaneSteps(state, in, first, flags);
	return SPARK_STATUS_OK;
}

static void SrResetLaneCounters(StageRunnerLanes *lanes)
{
	lanes->turn = 0u;
	lanes->failed = 0u;
	for ( uint32_t i = 0u; i < SPARK_STAGE_RUNNER_LANES; ++i )
	{
		lanes->lane[i].rounds = 0u;
		lanes->lane[i].epoch = 0u;
		lanes->lane[i].group_rounds = 0u;
		lanes->lane[i].holding = 0u;
		lanes->lane[i].finished = 0u;
		lanes->lane[i].status = SPARK_STATUS_OK;
	}
}

static SparkStatus SrFinishLanesWave(
	SparkStageRunnerState *state, const SparkStageRunnerStep *in, uint32_t first, SparkGpuStream stream)
{
	StageRunnerLanes *lanes = &state->lanes;
	StageRunnerLane *a = &lanes->lane[0];
	StageRunnerLane *b = &lanes->lane[1];
	SparkStatus status = a->status != SPARK_STATUS_OK ? a->status : b->status;
	if ( status == SPARK_STATUS_OK && (a->epoch != b->epoch || a->epoch == 0u) )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: %s lanes fenced %u and %u row-state phases;"
			" a lane step must fence each layer's row state once\n",
			state->model_interface->tag, a->epoch, b->epoch);
		status = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( status == SPARK_STATUS_OK &&
			(SparkGpuStreamWaitEvent(stream, a->ready, 0u) != SPARK_GPU_SUCCESS ||
			 SparkGpuStreamWaitEvent(stream, b->ready, 0u) != SPARK_GPU_SUCCESS) )
		status = SPARK_STATUS_IO_ERROR;
	if ( status == SPARK_STATUS_OK && lanes->waves++ == 0u )
	{
		fprintf(stderr,
			"STAGE-LANES rank=%u lanes=%u rows=%u split=%u+%u rounds=%u+%u fences=%u whole=%" PRIu64 "\n",
			state->tp_rank, SPARK_STAGE_RUNNER_LANES, in->rows, first, in->rows - first,
			a->rounds, b->rounds, a->epoch, lanes->whole);
	}
	return status;
}

static SparkStatus SrBindLaneModels(SparkStageRunnerState *state)
{
	StageRunnerLanes *lanes = &state->lanes;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < SPARK_STAGE_RUNNER_LANES && status == SPARK_STATUS_OK; ++i )
	{
		status = state->model_interface->lane(
			state->model, i, &lanes->lane[i].step, &lanes->lane[i].services, &lanes->lane[i].model);
	}
	return status;
}

static SparkStatus StageRunnerLanesStep(
	SparkStageRunnerState *state, const SparkStageRunnerStep *in,
	uint32_t first, uint32_t flags, SparkGpuStream stream)
{
	StageRunnerLanes *lanes = &state->lanes;
	SparkStatus status = SrStageLaneFork(state, in, first, flags, stream);
	if ( status == SPARK_STATUS_OK )
		status = SrBindLaneModels(state);
	if ( status == SPARK_STATUS_UNSUPPORTED )
	{
		lanes->whole++;
		return StageRunnerModelRun(state, state->model, state->step_frame, in, stream);
	}
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr, "sparkpipe_stage_runner: %s lane setup failed status=%" PRId32 "\n",
			state->model_interface->tag, (int32_t)status);
		return status;
	}
	pthread_mutex_lock(&lanes->lock);
	SrResetLaneCounters(lanes);
	lanes->job++;
	pthread_cond_broadcast(&lanes->wake);
	pthread_mutex_unlock(&lanes->lock);
	StageRunnerLaneRun(lanes, &lanes->lane[0]);
	pthread_mutex_lock(&lanes->lock);
	while ( lanes->job_done != lanes->job )
		pthread_cond_wait(&lanes->wake, &lanes->lock);
	pthread_mutex_unlock(&lanes->lock);
	return SrFinishLanesWave(state, in, first, stream);
}

static uint32_t StageRunnerStepSampled(const SparkStageRunnerState *state)
{
	return (state->step_dispatch != 0 && state->step_dispatch->distribution_count != 0u) ? 1u : 0u;
}

static SparkStatus SrCopyFinalTap(
	SparkStageRunnerState *state, const SparkStageRunnerStep *in, SparkGpuStream stream)
{
	if ( state->tap_slab_device == 0 || state->tap_final_entry == UINT32_MAX )
		return SPARK_STATUS_OK;
	const uint32_t tw = state->geometry.tap_width != 0u
		? state->geometry.tap_width : state->geometry.hidden;
	uint16_t *tap_dst = state->tap_slab_device + (uint64_t)state->tap_final_entry * tw;
	const SparkGpuError err = ALLREDUCE_SKL2_LAUNCH(
		ALLREDUCESKL2_stage_tap_copy_bf16, 0,
		(state->geometry.hidden + 255u) / 256u, in->rows, 1u, 256u, stream,
		SG_P(in->hidden_bf16), SG_P(tap_dst), SG_U32(in->rows),
		SG_U32(state->geometry.hidden), SG_U64(state->tap_plan.row_stride_elements));
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus SrRunFinalHead(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerStep *in, SparkGpuStream stream)
{
	if ( runner->owns_final_head == 0u || state->head_weight == 0 )
		return SPARK_STATUS_OK;
	const SparkStageRunnerDispatch *dispatch = state->step_dispatch;
	SparkStatus status = StageRunnerHeadArgmax(state, in, stream);
	if ( status == SPARK_STATUS_OK && dispatch != 0 && dispatch->distribution_count != 0u )
		status = StageRunnerDistribution(state, runner, dispatch, stream);
	if ( status != SPARK_STATUS_OK || dispatch == 0 )
		return status;
	const SparkGpuError err = ALLREDUCE_SKL2_LAUNCH(
		ALLREDUCESKL2_stage_store_outputs_u32_f32, 0,
		(in->rows + 255u) / 256u, 1u, 1u, 256u, stream,
		SG_P(dispatch->output_token_ids), SG_P(dispatch->output_scores),
		SG_P(state->output_token), SG_P(state->output_score),
		SG_P(state->chain_step_device), SG_U32(in->rows));
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus StageRunnerStepRun(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerStep *in, uint32_t flags, SparkGpuStream stream)
{
	SparkStatus status = runner->owns_embedding != 0u
		? StageRunnerEmbed(state, runner, in->rows, stream) : SPARK_STATUS_OK;
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint32_t first = StageRunnerLanesSplit(state, in);
	status = first != 0u
		? StageRunnerLanesStep(state, in, first, flags, stream)
		: StageRunnerModelRun(state, state->model, state->step_frame, in, stream);
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr, "sparkpipe_stage_runner: %s step failed status=%" PRId32 "\n",
			state->model_interface->tag, (int32_t)status);
		return status;
	}
	status = SrCopyFinalTap(state, in, stream);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	return SrRunFinalHead(state, runner, in, stream);
}

static SparkStatus StageRunnerStepBody(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerStep *in, uint32_t flags, SparkGpuStream stream)
{
	state->sum_flags = flags;
	const SparkStatus status = StageRunnerStepRun(state, runner, in, flags, stream);
	state->sum_flags = 0u;
	return status;
}
