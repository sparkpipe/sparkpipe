#include <inttypes.h>

static SparkStatus StageRunnerValidateChainArgs(const SparkStageRunner *runner,
	const SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch,
	uint32_t rows, uint32_t steps)
{
	if ( steps <= 1u )
		return SPARK_STATUS_OK;
	if ( state->tap_slab_device != 0 )
	{
		if ( steps > SPARK_STAGE_RUNNER_TAP_CHAIN_STEPS || rows > state->sequence_capacity )
		{
			fprintf(stderr,
				"sparkpipe_stage_runner: decode chain refused: steps=%u rows=%u "
				"exceed the tap chain area (%u steps x %u rows)\n",
				steps, rows, SPARK_STAGE_RUNNER_TAP_CHAIN_STEPS, state->sequence_capacity);
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
	}
	const uint32_t missing_io =
		runner->owns_embedding == 0u || runner->owns_final_head == 0u || state->head_weight == 0;
	const uint32_t bad_shape =
		rows != dispatch->active_sequence_count || (uint64_t)rows * steps > state->max_rows;
	const uint32_t missing_ctx = dispatch->positions == 0 || dispatch->context_length == 0;
	if ( missing_io != 0u || bad_shape != 0u || missing_ctx != 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: decode chain refused: steps=%u rows=%u lanes=%u distributions=%u\n",
			steps, rows, dispatch->active_sequence_count, dispatch->distribution_count);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerCheckHeadFlags(const SparkStageRunner *runner,
	const SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch, uint32_t rows)
{
	const uint32_t is_prefill = (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u;
	const uint32_t head_need =
		(is_prefill != 0u && dispatch->active_sequence_count < rows) ? dispatch->active_sequence_count : rows;
	if ( runner->owns_final_head != 0u && head_need > state->head_capacity )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: submit refused: the final head would run on %u rows and holds %u\n",
			head_need, state->head_capacity);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( (dispatch->flags & ~SPARK_STAGE_RUNNER_DISPATCH_KNOWN_FLAGS) != 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: submit refused: unknown dispatch flags 0x%x\n",
			dispatch->flags);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( runner->owns_final_head != 0u && runner->tp_degree > 1u && state->device_collective_created == 0 )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: submit refused: %u ranks share a head without a device collective\n",
			runner->tp_degree);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerValidateSubmitArgs(const SparkStageRunner *runner,
	SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch,
	uint32_t rows, uint32_t steps)
{
	if ( state->streamed_failure != SPARK_STATUS_OK )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: submit refused: a streamed prefill failed status=%d "
			"and its collective rounds may still be queued on this lane's stream; the lane must restart\n",
			(int32_t)state->streamed_failure);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	state->capture_ns = 0u;
	state->tap_last_steps = steps;
	state->tap_last_rows = rows;
	state->tap_first_row = 0u;
	const SparkStatus chain_status = StageRunnerValidateChainArgs(runner, state, dispatch, rows, steps);
	if ( chain_status != SPARK_STATUS_OK ) return chain_status;
	const uint32_t bad_rows = rows == 0u || rows > state->max_rows;
	const uint32_t bad_lanes = dispatch->active_sequence_count == 0u || dispatch->active_sequence_count > rows;
	const uint32_t missing_tokens = runner->owns_embedding != 0u && dispatch->token_ids == 0;
	if ( bad_rows != 0u || bad_lanes != 0u || missing_tokens != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return StageRunnerCheckHeadFlags(runner, state, dispatch, rows);
}

static SparkStatus StageRunnerValidateTreeVerify(SparkStageRunner *runner,
	const SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch)
{
	if ( dispatch->tree == 0u ) return SPARK_STATUS_OK;
	const uint32_t missing_verify = (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) == 0u;
	const uint32_t bad_cap =
		dispatch->active_sequence_count != 1u || SparkStageRunnerTreeVerifyCapable(runner) == 0u;
	const uint32_t missing_a =
		dispatch->slots == 0 || dispatch->fork_positions == 0 || dispatch->slot_offsets == 0;
	const uint32_t missing_b =
		dispatch->parent_rows == 0 || dispatch->state_loads == 0 || dispatch->state_saves == 0;
	const uint32_t missing_c = dispatch->host_slots == 0 || dispatch->host_parent_rows == 0;
	const uint32_t missing_ptrs = missing_a != 0u || missing_b != 0u || missing_c != 0u;
	if ( missing_verify != 0u || bad_cap != 0u || missing_ptrs != 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: tree verify refused: flags=0x%x lanes=%u tree_verify=%u\n",
			dispatch->flags, dispatch->active_sequence_count, state->geometry.tree_verify);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerValidateVerifyArgs(SparkStageRunner *runner,
	const SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch, uint32_t steps)
{
	if ( (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u )
	{
		const uint32_t bad_mode =
			steps != 1u || (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u;
		const uint32_t missing_head =
			runner->owns_embedding == 0u || runner->owns_final_head == 0u || state->head_weight == 0;
		const uint32_t keep_overflow =
			state->model_interface->keep_rows != 0
			&& dispatch->active_sequence_count > state->verify_kept_capacity;
		const uint32_t incapable = SparkStageRunnerVerifyCapable(runner) == 0u || keep_overflow != 0u;
		if ( bad_mode != 0u || missing_head != 0u || incapable != 0u )
		{
			const uint32_t keep_flag = state->model_interface->keep_rows != 0 ? 1u : 0u;
			fprintf(stderr,
				"sparkpipe_stage_runner: verify refused: steps=%u flags=0x%x head=%u "
				"recurrent_bytes=%" PRIu64 " keep_rows=%u\n",
				steps, dispatch->flags, runner->owns_final_head,
				(uint64_t)state->geometry.recurrent_bytes, keep_flag);
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		}
	}
	const SparkStatus tree_status = StageRunnerValidateTreeVerify(runner, state, dispatch);
	if ( tree_status != SPARK_STATUS_OK ) return tree_status;
	if ( state->geometry.kv_layer_count != 0u && state->kv_attached == 0u )
	{
		fprintf(stderr, "sparkpipe_stage_runner: submit refused: the KV binding pool is not attached\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerFlushDeferred(SparkStageRunner *runner,
	SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch)
{
	SparkStatus exchange_status = StageRunnerValidateDistribution(state, runner, dispatch);
	if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	exchange_status = StageRunnerCheckResident(state);
	if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	if ( state->deferred_active == 0u ) return SPARK_STATUS_OK;
	state->logical_sequence_count = dispatch->active_sequence_count;
	exchange_status = StageRunnerChainBegin(state, dispatch->request_id);
	if ( exchange_status == SPARK_STATUS_OK )
		exchange_status = StageRunnerRunDeferred(state, runner, dispatch);
	if ( exchange_status == SPARK_STATUS_OK )
		exchange_status = StageRunnerTakeFailure(state);
	if ( exchange_status == SPARK_STATUS_OK )
		exchange_status = StageRunnerChainEnd(state, state->stream);
	return exchange_status;
}

static SparkStatus StageRunnerStageTokens(SparkStageRunner *runner,
	SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch, uint32_t rows)
{
	SparkGpuStream stream = state->stream;
	SparkStatus exchange_status = StageRunnerChainBegin(state, dispatch->request_id);
	if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	state->dispatch_queued = 1u;
	state->rows = rows;
	state->head_last_rows = (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u ? 1u : 0u;
	state->logical_sequence_count = dispatch->active_sequence_count;
	if ( runner->owns_embedding != 0u )
	{
		memcpy(state->token_ids_host, dispatch->token_ids, (size_t)rows * sizeof(uint32_t));
		const uint64_t bytes = (uint64_t)rows * sizeof(*state->token_ids_device);
		if ( SparkGpuMemcpyAsync(state->token_ids_device, state->token_ids_host,
				bytes, SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return SPARK_STATUS_OK;
	}
	exchange_status = StageRunnerStageInput(state, dispatch, rows, stream);
	return exchange_status;
}

static SparkStatus StageRunnerAdvanceChainStep(SparkStageRunnerState *state,
	const SparkStageRunnerDispatch *dispatch, SparkStageRunnerStep *in,
	uint32_t step, uint32_t rows)
{
	in->host_positions = 0;
	in->host_sequence_of_row = 0;
	if ( state->model_interface->graph_key != 0
		&& state->model_interface->graph_key(state->model, in) != in->graph_key )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: decode chain refused at step %u: "
			"the model's graph key depends on host row metadata\n",
			step);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_chain_advance_u32, 0,
			(rows + 255u) / 256u, 1u, 1u, 256u, state->stream,
			SG_P(state->token_ids_device), SG_P(state->output_token),
			SG_P(dispatch->positions), SG_P(dispatch->context_length),
			SG_P(dispatch->sequence_of_row), SG_U32(rows),
			SG_P(state->chain_step_device), SG_P(state->distribution_positions),
			SG_U32(dispatch->distribution_count)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerCopyTapStep(
	SparkStageRunnerState *state, uint32_t step, uint32_t rows, uint32_t steps)
{
	if ( state->tap_slab_device == 0 || steps <= 1u ) return SPARK_STATUS_OK;
	const uint64_t elems = (uint64_t)rows * state->tap_plan.row_stride_elements;
	if ( SparkGpuMemcpyAsync(state->tap_chain_device + (uint64_t)step * elems,
			state->tap_slab_device, elems * sizeof(uint16_t),
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerOneChainStep(SparkStageRunner *runner,
	SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch,
	SparkStageRunnerStep *in, uint64_t *phase_marks)
{
	const uint32_t rows = state->rows;
	const uint32_t steps = state->tap_last_steps;
	SparkGpuStream stream = state->stream;
	SparkStatus status = StageRunnerStep(state, runner, in, dispatch->flags, stream);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerCopyTapStep(state, state->tap_first_row, rows, steps);
	phase_marks[2] = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerStepOutputs(state, runner, dispatch, stream, rows);
	phase_marks[3] = SparkMonotonicNs();
	if ( state->layer_marks != 0u && status == SPARK_STATUS_OK )
		StageRunnerLayerMarksEnd(state, runner->tp_rank);
	state->layer_marks = 0u;
	return status;
}

static SparkStatus StageRunnerRunChainSteps(SparkStageRunner *runner,
	SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch,
	SparkStageRunnerStep *in, uint64_t *phase_marks)
{
	const uint32_t rows = state->rows;
	const uint32_t steps = state->tap_last_steps;
	for ( uint32_t step = 0u; step < steps; ++step )
	{
		if ( step != 0u )
		{
			SparkStatus adv = StageRunnerAdvanceChainStep(state, dispatch, in, step, rows);
			if ( adv != SPARK_STATUS_OK ) return adv;
		}
		state->tap_first_row = step;
		SparkStatus st = StageRunnerOneChainStep(runner, state, dispatch, in, phase_marks);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	state->tap_first_row = 0u;
	return SPARK_STATUS_OK;
}

static void StageRunnerCopyHeadOutputs(const SparkStageRunner *runner,
	SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch, uint32_t rows)
{
	if ( runner->owns_final_head == 0u || state->head_weight == 0 ) return;
	SparkGpuStream stream = state->stream;
	if ( dispatch->completion_function != 0 )
	{
		const uint64_t tok_bytes = (uint64_t)rows * sizeof(uint32_t);
		if ( SparkGpuMemcpyAsync(state->output_token_host, state->output_token,
				tok_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS )
		{
			state->copy_failed = 1u;
			return;
		}
		const uint64_t score_bytes = (uint64_t)rows * sizeof(float);
		if ( SparkGpuMemcpyAsync(state->output_score_host, state->output_score,
				score_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS )
		{
			state->copy_failed = 1u;
			return;
		}
	}
	if ( dispatch->distribution_logprobs != 0 )
	{
		const uint64_t lp_bytes = (uint64_t)dispatch->distribution_count
			* SPARK_SAMPLING_MAX_LOGPROBS * sizeof(SparkSamplingLogprob);
		if ( SparkGpuMemcpyAsync(dispatch->distribution_logprobs, state->distribution_logprobs,
				lp_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS )
			state->copy_failed = 1u;
	}
}

static SparkStatus StageRunnerFinishSubmit(SparkStageRunner *runner,
	SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch,
	const SparkStageRunnerStep *in, uint64_t *phase_marks)
{
	SparkGpuStream stream = state->stream;
	const uint32_t rows = state->rows;
	const uint32_t steps = state->tap_last_steps;
	SparkStatus exchange_status = StageRunnerGraphSettleBegin(state, stream);
	if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	state->dispatch_queued = 0u;
	StageRunnerSumReport(state, dispatch->flags, rows);
	exchange_status = StageRunnerGraphSettleFinish(state);
	if ( exchange_status == SPARK_STATUS_OK )
		exchange_status = StageRunnerVerifyCollectives(state, stream);
	if ( exchange_status == SPARK_STATUS_OK )
		exchange_status = StageRunnerTakeFailure(state);
	if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	StageRunnerTiming(state, runner->tp_rank, SparkMonotonicNs() - phase_marks[0], steps);
	exchange_status = StageRunnerChainEnd(state, stream);
	phase_marks[4] = SparkMonotonicNs();
	if ( exchange_status == SPARK_STATUS_OK && rows > STAGE_RUNNER_WIDE_ROWS )
		StageRunnerPhases(state, runner->tp_rank, phase_marks);
	if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	if ( (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u )
	{
		state->verify_step = *in;
		state->verify_pending = 1u;
	}
	runner->stats.submitted_count++;
	runner->stats.completed_count++;
	if ( dispatch->completion_function != 0 )
	{
		if ( runner->owns_final_head == 0u )
			memset(state->output_token_host, 0, (uint64_t)rows * sizeof(*state->output_token_host));
		StageRunnerFireCompletion(dispatch, state->output_token_host, rows);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerPrepareChain(SparkStageRunnerState *state,
	const SparkStageRunnerDispatch *dispatch, uint32_t rows, uint32_t steps, uint64_t *phase_marks)
{
	state->wave_pair_sums = 0u;
	state->wave_plain_sums = 0u;
#ifdef DEBUG
	if ( steps == 1u && rows > STAGE_RUNNER_WIDE_ROWS )
		(void)StageRunnerLayerMarksBegin(state);
#else
	(void)rows;
#endif
	phase_marks[1] = SparkMonotonicNs();
	state->step_dispatch = dispatch;
	state->graph_launched = 0u;
	if ( state->chain_step_dirty != 0u )
	{
		const SparkGpuError rc =
			SparkGpuMemsetAsync(state->chain_step_device, 0, sizeof(uint32_t), state->stream);
		if ( rc != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		state->chain_step_dirty = 0u;
	}
	if ( steps > 1u ) state->chain_step_dirty = 1u;
	return StageRunnerDistributionUpload(state, dispatch, state->stream);
}
