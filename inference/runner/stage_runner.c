#define STAGE_RUNNER_GRAPH_MAX_ACTIVE_DEFAULT 32u
#define STAGE_RUNNER_GRAPH_MAX_BYTES_DEFAULT SKL2_ALLREDUCE_GRAPH_MAX_BYTES

#include "inference/runner/stage_runner_setup.h"

static SparkGpuError StageRunnerCopy(
	void *destination, const void *source, uint64_t bytes, SparkGpuStream stream)
{
	const SparkGpuError error = SparkGpuMemcpyAsync(
		destination, source, (size_t)bytes, SPARK_GPU_COPY_DEFAULT, stream);
	if ( error != SPARK_GPU_SUCCESS )
		return error;
	return SparkGpuStreamSynchronize(stream);
}

#define SR_COMBINE_GATHER_SIG \
	void *combine_context, void *destination_device, const void *const *source_devices, \
	uint32_t source_count, uint32_t active_sequence_count, uint32_t hidden_dimension, \
	SparkDeviceQueue *stream_handle
static SparkStatus SrCombineGatherBf16(SR_COMBINE_GATHER_SIG)
{
	StageRunnerRankSources sources;
	const uint64_t elems = (uint64_t)active_sequence_count * hidden_dimension;
	(void)combine_context;
	const uint32_t ptr_bad = (destination_device == 0 || source_devices == 0) ? 1u : 0u;
	const uint32_t cnt_bad = (source_count == 0u || source_count > STAGE_RUNNER_GATHER_SOURCES_MAX) ? 1u : 0u;
	if ( ptr_bad != 0u || cnt_bad != 0u || elems == 0u || elems > UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(&sources, 0, sizeof(sources));
	for ( uint32_t r = 0u; r < source_count; ++r )
	{
		if ( source_devices[r] == 0 )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		sources.rank[r] = (const uint16_t *)source_devices[r];
	}
	const SparkGpuError err = ALLREDUCE_SKL2_LAUNCH(
		ALLREDUCESKL2_runner_gather_stripes_bf16, 1,
		StageRunnerGrid256((uint32_t)elems), source_count, 1u, 256u, stream_handle,
		SG_V(sources), SG_P(destination_device), SG_U32(source_count), SG_U32((uint32_t)elems));
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus SrCombineRanksF32(SR_COMBINE_GATHER_SIG)
{
	const uint64_t elements = (uint64_t)active_sequence_count * hidden_dimension;
	(void)combine_context;
	const uint32_t ptr_bad = (destination_device == 0 || source_devices == 0) ? 1u : 0u;
	const uint32_t cnt_bad = (source_count == 0u || source_count > STAGE_RUNNER_GATHER_SOURCES_MAX) ? 1u : 0u;
	if ( ptr_bad != 0u || cnt_bad != 0u || elements == 0u || elements > UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t r = 0u; r < source_count; ++r )
	{
		if ( source_devices[r] == 0 )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const SparkGpuError err = SparkTpLaunchSumRanksF32(
		stream_handle, destination_device, source_devices, source_count, (uint32_t)elements);
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
#define StageRunnerCombineSumRanksF32 SrCombineRanksF32

#define SR_COMBINE_PAIR_SIG \
	void *combine_context, void *destination_device, const void *source_device, \
	uint32_t active_sequence_count, uint32_t hidden_dimension, SparkDeviceQueue *stream_handle
static SparkStatus StageRunnerCombineBf16(SR_COMBINE_PAIR_SIG)
{
	const uint64_t elements = (uint64_t)active_sequence_count * hidden_dimension;
	(void)combine_context;
	const uint32_t ptr_bad = (destination_device == 0 || source_device == 0) ? 1u : 0u;
	if ( ptr_bad != 0u || elements == 0u || elements > UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkGpuError err = ALLREDUCE_SKL2_LAUNCH(
		ALLREDUCESKL2_stage_combine_pair_bf16, 0,
		StageRunnerGrid256((uint32_t)elements), 1u, 1u, 256u, stream_handle,
		SG_P(source_device), SG_P(destination_device), SG_U32((uint32_t)elements));
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

#define SR_COMBINE_TP4_SIG \
	void *combine_context, void *destination_device, const void *const rank_devices[4], \
	uint32_t tp_rank, uint32_t active_sequence_count, uint32_t hidden_dimension, \
	SparkDeviceQueue *stream_handle
static SparkStatus SrCombineTp4Tree(SR_COMBINE_TP4_SIG)
{
	const uint64_t elements = (uint64_t)active_sequence_count * hidden_dimension;
	(void)combine_context;
	const uint32_t ptr_bad = (destination_device == 0 || rank_devices == 0 || tp_rank >= 4u) ? 1u : 0u;
	if ( ptr_bad != 0u || elements == 0u || elements > UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t r = 0u; r < 4u; ++r )
	{
		if ( rank_devices[r] == 0 )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const SparkGpuError err = ALLREDUCE_SKL2_LAUNCH(
		ALLREDUCESKL2_runner_combine_tp4_tree_bf16, 1,
		StageRunnerGrid256((uint32_t)elements), 1u, 1u, 256u, stream_handle,
		SG_P(rank_devices[0]), SG_P(rank_devices[1]),
		SG_P(rank_devices[2]), SG_P(rank_devices[3]),
		SG_P(destination_device), SG_U32((uint32_t)elements));
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus SrCombineU64Max(
	void *combine_context, uint64_t *destination_device, const uint64_t *source_device,
	uint32_t element_count, SparkDeviceQueue *stream_handle)
{
	(void)combine_context;
	if ( destination_device == 0 || source_device == 0 || element_count == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkGpuError err = ALLREDUCE_SKL2_LAUNCH(
		ALLREDUCESKL2_stage_combine_u64_max, 0,
		StageRunnerGrid256(element_count), 1u, 1u, 256u, stream_handle,
		SG_P(source_device), SG_P(destination_device), SG_U32(element_count));
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

#define SR_EXPERT_SVC_SIG \
	void *context, uint32_t layer, const uint32_t *group_row_offset_device, \
	uint32_t routed_rows, const void **w1, const void **w2
static SparkStatus StageRunnerExpertWeightsService(SR_EXPERT_SVC_SIG)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	uint32_t count = 0u;
	const uint32_t st_bad = (state == 0 || state->lazy_pack == 0 || state->lazy_pack->map == 0) ? 1u : 0u;
	const uint32_t arg_bad = (w1 == 0 || w2 == 0 || group_row_offset_device == 0) ? 1u : 0u;
	if ( st_bad != 0u || arg_bad != 0u || state->geometry.experts == 0u ||
			layer >= state->geometry.total_layers )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( state->resident != 0u )
	{
		*w1 = (const uint8_t *)state->resident_base + state->geometry.expert_w1_offset[layer];
		*w2 = (const uint8_t *)state->resident_base + state->geometry.expert_w2_offset[layer];
		return SPARK_STATUS_OK;
	}
	const uint64_t started = SparkMonotonicNs();
	if ( SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	SparkStatus status = SparkStageRunnerReleaseLease(state);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkGpuMemcpy(
			state->group_offset_host, group_row_offset_device,
			(state->geometry.experts + 1u) * sizeof(uint32_t),
			SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	status = SparkWeightdRouteKeys(
		layer, state->group_offset_host, state->geometry.experts,
		routed_rows, state->lease_keys, state->geometry.experts, &count);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerLeaseTensorBase(state, layer, state->lease_keys, &count);
	if ( status != SPARK_STATUS_OK )
		return status;
	SparkStageRunnerStrayAccount(state, state->lease_keys, count);
	status = SparkWeightdLeaseSetsAcquire(
		state->lease_sets, state->lazy_pack->map, 0u, state->lease_keys, count,
		SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS, &state->lease_address);
	if ( status != SPARK_STATUS_OK )
		return status;
	*w1 = (const uint8_t *)state->lease_address + state->geometry.expert_w1_offset[layer];
	*w2 = (const uint8_t *)state->lease_address + state->geometry.expert_w2_offset[layer];
	StageRunnerLeaseTiming(state, started, 0u, 0u);
	return SPARK_STATUS_OK;
}

static SparkStatus SrWeightsAheadSvc(
	void *context, uint32_t layer, uint32_t routed_rows, const void **w1, const void **w2)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	const uint32_t st_bad = (state == 0 || state->lazy_pack == 0 || state->lazy_pack->map == 0) ? 1u : 0u;
	const uint32_t arg_bad = (w1 == 0 || w2 == 0) ? 1u : 0u;
	if ( st_bad != 0u || arg_bad != 0u ||
			state->geometry.experts == 0u || layer >= state->geometry.total_layers )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( state->resident != 0u )
	{
		*w1 = (const uint8_t *)state->resident_base + state->geometry.expert_w1_offset[layer];
		*w2 = (const uint8_t *)state->resident_base + state->geometry.expert_w2_offset[layer];
		return SPARK_STATUS_OK;
	}
	if ( state->lease_ahead == 0u ||
			routed_rows < STAGE_RUNNER_LEASE_AHEAD_ROUTES * state->geometry.experts )
		return SPARK_STATUS_PENDING;
	const uint64_t started = SparkMonotonicNs();
	const uint32_t set = layer % STAGE_RUNNER_LEASE_SETS;
	SparkStatus status = SparkWeightdLeaseSetsRelease(
		state->lease_sets, state->lazy_pack->map, set, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint64_t waited = SparkMonotonicNs() - started;
	for ( uint32_t expert = 0u; expert < state->geometry.experts; ++expert )
	{
		state->lease_keys[expert].layer = layer;
		state->lease_keys[expert].expert = expert;
	}
	status = SparkWeightdLeaseSetsAcquire(
		state->lease_sets, state->lazy_pack->map, set, state->lease_keys,
		state->geometry.experts, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS, &state->lease_address);
	if ( status != SPARK_STATUS_OK )
		return status;
	*w1 = (const uint8_t *)state->lease_address + state->geometry.expert_w1_offset[layer];
	*w2 = (const uint8_t *)state->lease_address + state->geometry.expert_w2_offset[layer];
	StageRunnerLeaseTiming(state, started, waited, 1u);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerSeedIndices(
	SparkStageRunnerState *state, const SparkStageRunnerConfiguration *configuration)
{
	const uint32_t zero = 0u;
	const uint32_t one = 1u;
	if ( configuration->resident_sequence_capacity > configuration->max_active_sequence_count )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: resident_sequence_capacity %u exceeds the %u recurrent state slots\n",
			configuration->resident_sequence_capacity, configuration->max_active_sequence_count);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const SparkGpuError e0 = StageRunnerCopy(state->positions, &zero, sizeof(uint32_t), state->stream);
	const SparkGpuError e1 = StageRunnerCopy(state->context_length, &one, sizeof(uint32_t), state->stream);
	const SparkGpuError e2 = StageRunnerCopy(state->sequence_of_row, &zero, sizeof(uint32_t), state->stream);
	const SparkGpuError e3 = StageRunnerCopy(state->recurrent_index, &zero, sizeof(uint32_t), state->stream);
	if ( e0 != SPARK_GPU_SUCCESS || e1 != SPARK_GPU_SUCCESS ||
			e2 != SPARK_GPU_SUCCESS || e3 != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerAllocateDistribution(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerConfiguration *configuration);

static SparkStatus StageRunnerPrepareOutputs(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerConfiguration *configuration)
{
	SparkStatus status = StageRunnerSeedIndices(state, configuration);
	if ( status == SPARK_STATUS_OK &&
			(SparkGpuHostAlloc(
				(void **)&state->route_fault_host, sizeof(uint32_t),
				SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS ||
			 SparkGpuHostGetDevicePointer(
				(void **)&state->route_fault, state->route_fault_host, 0u) != SPARK_GPU_SUCCESS) )
		status = SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( status == SPARK_STATUS_OK )
		*(volatile uint32_t *)state->route_fault_host = 0u;
	return status != SPARK_STATUS_OK
		? status : StageRunnerAllocateDistribution(state, runner, configuration);
}

static SparkStatus SrFinishCollectiveAttach(
	SparkStageRunnerState *state, const SparkTpDeviceCollectiveConfig *device_config)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( state->lazy_pack != 0 && state->lazy_pack->attached.mesh_send_buffer_addr != 0u )
	{
		void *send_buf = (void *)(uintptr_t)state->lazy_pack->attached.mesh_send_buffer_addr;
		status = SparkTpDeviceCollectivePrepareReceiveBf16(
			&state->device_collective, send_buf, 0u, 0u, 0u, 0u);
		if ( status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY )
			fprintf(stderr, "sparkpipe_stage_runner: mesh attach err rank=%u (check weightd)\n",
				device_config->tp_rank);
	}
	if ( (status == SPARK_STATUS_OK || status == SPARK_STATUS_BUSY) &&
			state->device_collective_deferred != 0u )
		status = StageRunnerMeshReady(state, device_config->tp_rank, device_config->connect_timeout_milli);
	if ( status == SPARK_STATUS_OK && state->tp_degree >= STAGE_RUNNER_SPLIT_SUM_MIN_DEGREE )
	{
		state->sum_share_elements =
			(uint64_t)device_config->max_active_sequence_count * state->geometry.hidden / state->tp_degree;
		if ( state->sum_share_elements != 0u &&
				SparkGpuMalloc((void **)&state->sum_share,
					(size_t)state->sum_share_elements * sizeof(uint16_t)) != SPARK_GPU_SUCCESS )
		{
			state->sum_share = 0;
			state->sum_share_elements = 0u;
			status = SPARK_STATUS_CAPACITY_EXCEEDED;
		}
	}
	if ( status == SPARK_STATUS_OK )
		StageRunnerSumSelection(state, device_config->max_active_sequence_count);
	return status;
}

static SparkStatus StageRunnerCreateCollective(
	SparkStageRunnerState *state, const SparkStageRunnerConfiguration *configuration)
{
	if ( configuration->device_collective == 0 )
		return configuration->tp_degree > 1u ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_OK;
	if ( configuration->device_collective->local_hidden_dimension != state->geometry.hidden )
	{
		fprintf(stderr, "sparkpipe_stage_runner: device collective width %u != model hidden %u\n",
			configuration->device_collective->local_hidden_dimension, state->geometry.hidden);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkTpDeviceCollectiveConfig device_config = *configuration->device_collective;
	if ( device_config.backend_kind == SPARK_TP_DEVICE_COLLECTIVE_BACKEND_HIDDEN_TRANSPORT )
	{
		device_config.combine_bf16_function = StageRunnerCombineBf16;
		device_config.combine_tp4_bf16_function = SrCombineTp4Tree;
		device_config.combine_u64_max_function = SrCombineU64Max;
		device_config.combine_gather_bf16_function = SrCombineGatherBf16;
		device_config.combine_fused_bf16_function = StageRunnerCombineSumRanksF32;
		device_config.combine_context = state;
	}
	SparkStatus status = SparkTpDeviceCollectiveCreate(&device_config, &state->device_collective);
	if ( status != SPARK_STATUS_OK )
		return status;
	SparkTpMeshFastLaunchersInstall();
	state->device_collective_created = 1;
	state->device_collective_deferred =
		device_config.wait_mode == SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE ? 1u : 0u;
	return SrFinishCollectiveAttach(state, &device_config);
}

static SparkStatus sr_init_layer_marks(SparkStageRunnerState *state)
{
	state->mark_count = state->geometry.total_layers + 1u;
	state->layer_event = (SparkGpuEvent *)sr_alloc_zero(state->mark_count, sizeof(SparkGpuEvent));
	state->layer_host_ns = (uint64_t *)sr_alloc_zero(state->mark_count, sizeof(uint64_t));
	state->layer_gpu_ms = (double *)sr_alloc_zero(state->mark_count, sizeof(double));
	state->layer_enqueue_ms = (double *)sr_alloc_zero(state->mark_count, sizeof(double));
	state->layer_lag_ms = (double *)sr_alloc_zero(state->mark_count, sizeof(double));
	state->layer_round_ms = (double *)sr_alloc_zero(state->mark_count, sizeof(double));
	const uint32_t ev_bad = (state->layer_event == 0 || state->layer_host_ns == 0) ? 1u : 0u;
	const uint32_t ms_bad = (state->layer_gpu_ms == 0 || state->layer_enqueue_ms == 0) ? 1u : 0u;
	const uint32_t rd_bad = (state->layer_lag_ms == 0 || state->layer_round_ms == 0) ? 1u : 0u;
	if ( ev_bad != 0u || ms_bad != 0u || rd_bad != 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus SrAllocCoreDeviceBuffers(SparkStageRunnerState *state, uint64_t rows)
{
	const uint64_t hidden = state->geometry.hidden;
	const uint64_t head_rows = state->head_capacity;
	const uint64_t input_width = state->geometry.input_width > hidden
		? state->geometry.input_width : hidden;
	state->head_tiles = (state->vocab_slice_rows + LM_STAGE_HEAD_TILE - 1u) / LM_STAGE_HEAD_TILE;
	const StageRunnerGpuAllocSpec specs[] = {
		{ (void **)&state->hidden, rows * input_width * sizeof(uint16_t) },
		{ (void **)&state->head_normed, head_rows * hidden * sizeof(uint16_t) },
		{ (void **)&state->head_maxloc, head_rows * sizeof(uint64_t) },
		{ (void **)&state->head_candidate_token, head_rows * state->head_tiles * sizeof(uint32_t) },
		{ (void **)&state->head_candidate_score, head_rows * state->head_tiles * sizeof(float) },
		{ (void **)&state->output_token, rows * sizeof(uint32_t) },
		{ (void **)&state->output_score, rows * sizeof(float) },
		{ (void **)&state->head_hidden, head_rows * hidden * sizeof(uint16_t) },
		{ (void **)&state->head_token, head_rows * sizeof(uint32_t) },
		{ (void **)&state->head_score, head_rows * sizeof(float) },
		{ (void **)&state->positions, sizeof(uint32_t) },
		{ (void **)&state->token_ids_device, rows * sizeof(uint32_t) },
		{ (void **)&state->context_length, sizeof(uint32_t) },
		{ (void **)&state->sequence_of_row, sizeof(uint32_t) },
		{ (void **)&state->recurrent_index, sizeof(uint32_t) }
	};
	return StageRunnerGpuAllocList(specs, 15u) != 0
		? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
}

static SparkStatus StageRunnerCreateBuffers(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerConfiguration *configuration)
{
	const uint64_t rows = configuration->max_input_row_count;
	if ( SrAllocCoreDeviceBuffers(state, rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const SparkStatus status = StageRunnerPrepareOutputs(state, runner, configuration);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint64_t seqs = configuration->max_active_sequence_count;
	const uint64_t host_words = rows + seqs + (seqs + 1u) + rows;
	const SparkGpuError h0 = SparkGpuHostAlloc(
		(void **)&state->output_token_host, (size_t)rows * sizeof(uint32_t), SPARK_GPU_HOST_ALLOC_DEFAULT);
	const SparkGpuError h1 = SparkGpuHostAlloc(
		(void **)&state->output_score_host, (size_t)rows * sizeof(float), SPARK_GPU_HOST_ALLOC_DEFAULT);
	const SparkGpuError h2 = SparkGpuHostAlloc(
		(void **)&state->token_ids_host, (size_t)host_words * sizeof(uint32_t), SPARK_GPU_HOST_ALLOC_DEFAULT);
	if ( h0 != SPARK_GPU_SUCCESS || h1 != SPARK_GPU_SUCCESS || h2 != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkGpuMalloc((void **)&state->chain_step_device, sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			SparkGpuMemset(state->chain_step_device, 0, sizeof(uint32_t)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->verify_kept_host = state->token_ids_host + rows;
	state->verify_path_begin_host = state->verify_kept_host + seqs;
	state->verify_path_rows_host = state->verify_path_begin_host + seqs + 1u;
	state->chain_step_dirty = 0u;
	return sr_init_layer_marks(state);
}

static SparkStatus SrSizeDistChunks(
	SparkStageRunnerState *state, const SparkStageRunner *runner, uint64_t gather_rows)
{
	const uint64_t rows = state->head_capacity;
	const uint64_t slice = state->vocab_slice_rows;
	state->distribution_sub_rows = 1u;
	state->distribution_chunk_rows = (uint32_t)(rows < 32u ? rows : 32u);
	if ( runner->tp_degree <= 1u || state->device_collective_created == 0 )
		return SPARK_STATUS_OK;
	const uint32_t elements = 2u * (uint32_t)slice;
	uint32_t sub_rows = 1u;
	while ( sub_rows <= elements &&
			(elements % sub_rows != 0u || elements / sub_rows > state->geometry.hidden) )
		++sub_rows;
	state->distribution_sub_rows = sub_rows;
	if ( sub_rows > elements )
		state->distribution_chunk_rows = 0u;
	else if ( gather_rows / sub_rows < state->distribution_chunk_rows )
		state->distribution_chunk_rows = (uint32_t)(gather_rows / sub_rows);
	if ( state->distribution_chunk_rows == 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: distribution refused: a %" PRIu64
			"-token logit row needs %u collective rows and %" PRIu64 " are configured\n",
			slice, sub_rows, rows);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static int32_t SrAllocDistDeviceBuffers(SparkStageRunnerState *state, uint32_t tp_degree)
{
	const uint64_t rows = state->head_capacity;
	const uint64_t slice = state->vocab_slice_rows;
	const uint64_t hidden = state->geometry.hidden;
	const uint64_t full = tp_degree > 1u
		? (uint64_t)tp_degree * state->distribution_chunk_rows * slice : 0u;
	const StageRunnerGpuAllocSpec specs[] = {
		{ (void **)&state->distribution_rows, rows * sizeof(uint32_t) },
		{ (void **)&state->distribution_positions, rows * sizeof(uint32_t) },
		{ (void **)&state->distribution_rules, rows * sizeof(SparkRowSampling) },
		{ (void **)&state->distribution_logprobs, rows * SPARK_SAMPLING_MAX_LOGPROBS * sizeof(SparkSamplingLogprob) },
		{ (void **)&state->distribution_hidden, (uint64_t)state->distribution_chunk_rows * hidden * sizeof(uint16_t) },
		{ (void **)&state->distribution_normed, (uint64_t)state->distribution_chunk_rows * hidden * sizeof(uint16_t) },
		{ (void **)&state->distribution_logits, (uint64_t)state->distribution_chunk_rows * slice * sizeof(float) },
		{ (void **)&state->distribution_gathered, full * sizeof(float) }
	};
	return StageRunnerGpuAllocList(specs, 8u);
}

static SparkStatus StageRunnerAllocateDistribution(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerConfiguration *configuration)
{
	const uint64_t rows = state->head_capacity;
	const uint64_t slice = state->vocab_slice_rows;
	state->distribution_capacity = 0u;
	if ( runner->owns_final_head == 0u || state->head_weight == 0 )
		return SPARK_STATUS_OK;
	if ( slice == 0u || (uint64_t)state->vocab > slice * runner->tp_degree )
	{
		fprintf(stderr, "sparkpipe_stage_runner: distribution refused: vocab %u exceeds %u ranks of %" PRIu64 " head rows\n",
			state->vocab, runner->tp_degree, slice);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	const SparkStatus chunk_st = SrSizeDistChunks(state, runner, configuration->max_input_row_count);
	if ( chunk_st != SPARK_STATUS_OK )
		return chunk_st;
	const SparkGpuError h0 = SparkGpuHostAlloc(
		(void **)&state->distribution_rows_host, (size_t)rows * sizeof(uint32_t), SPARK_GPU_HOST_ALLOC_DEFAULT);
	const SparkGpuError h1 = SparkGpuHostAlloc(
		(void **)&state->distribution_positions_host, (size_t)rows * sizeof(uint32_t), SPARK_GPU_HOST_ALLOC_DEFAULT);
	const SparkGpuError h2 = SparkGpuHostAlloc(
		(void **)&state->distribution_rules_host, (size_t)rows * sizeof(SparkRowSampling), SPARK_GPU_HOST_ALLOC_DEFAULT);
	if ( SrAllocDistDeviceBuffers(state, runner->tp_degree) == 0 ||
			h0 != SPARK_GPU_SUCCESS || h1 != SPARK_GPU_SUCCESS || h2 != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->distribution_capacity = (uint32_t)rows;
	if ( state->model_interface->keep_rows != 0 )
	{
		const StageRunnerGpuAllocSpec vspecs[] = {
			{ (void **)&state->verify_kept, (uint64_t)configuration->max_active_sequence_count * sizeof(uint32_t) },
			{ (void **)&state->verify_path_rows, (uint64_t)configuration->max_input_row_count * sizeof(uint32_t) },
			{ (void **)&state->verify_path_begin, ((uint64_t)configuration->max_active_sequence_count + 1u) * sizeof(uint32_t) }
		};
		if ( StageRunnerGpuAllocList(vspecs, 3u) == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		state->verify_kept_capacity = configuration->max_active_sequence_count;
		state->verify_path_capacity = configuration->max_input_row_count;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus sr_init_one_lane(
	SparkStageRunnerState *state, StageRunnerLane *lane, uint32_t index, int32_t prio)
{
	lane->state = state;
	lane->index = index;
	lane->services.context = lane;
	lane->services.round = StageRunnerLaneRound;
	lane->services.published = StageRunnerLanePublished;
	lane->services.fail = StageRunnerLaneFail;
	lane->services.expert_weights = StageRunnerLaneExpertWeights;
	lane->services.expert_weights_ahead = SrLaneWeightsAhead;
	lane->services.layer_done = StageRunnerLaneLayerDone;
	lane->services.row_state = StageRunnerLaneRowState;
	if ( state->model_interface->layer != 0 )
	{
		lane->frame = sr_alloc_zero(1u, state->model_interface->frame_bytes);
		if ( lane->frame == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	const SparkGpuError s_err = SparkGpuStreamCreateWithPriority(
		&lane->stream, SPARK_GPU_STREAM_NON_BLOCKING, prio);
	const SparkGpuError r_err = SparkGpuEventCreateWithFlags(&lane->ready, SPARK_GPU_EVENT_DISABLE_TIMING);
	const SparkGpuError l_err = SparkGpuEventCreateWithFlags(&lane->landed, SPARK_GPU_EVENT_DISABLE_TIMING);
	if ( s_err != SPARK_GPU_SUCCESS || r_err != SPARK_GPU_SUCCESS || l_err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkGpuMalloc((void **)&lane->row_begin, 2u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			SparkGpuMalloc((void **)&lane->context_length,
				(size_t)state->lanes.context_entries * sizeof(uint32_t)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t e = 0u; e < STAGE_RUNNER_LANE_EPOCH_EVENTS; ++e )
	{
		if ( SparkGpuEventCreateWithFlags(&lane->epoch_event[e], SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerCreateLanes(SparkStageRunnerState *state)
{
	StageRunnerLanes *lanes = &state->lanes;
	int32_t least = 0;
	int32_t greatest = 0;
	if ( state->model_interface->lane == 0 ||
			state->device_collective_created == 0 || state->device_collective_deferred == 0u )
		return SPARK_STATUS_OK;
	if ( pthread_mutex_init(&lanes->lock, 0) != 0 )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( pthread_cond_init(&lanes->wake, 0) != 0 )
	{
		pthread_mutex_destroy(&lanes->lock);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	lanes->created = 1u;
	lanes->context_entries = state->sequence_capacity;
	const SparkGpuError d_err = SparkGpuGetDevice(&lanes->device);
	const SparkGpuError f_err = SparkGpuEventCreateWithFlags(&lanes->fork, SPARK_GPU_EVENT_DISABLE_TIMING);
	const SparkGpuError h_err = SparkGpuMallocHost((void **)&lanes->host_stage, 8u * sizeof(uint32_t));
	const SparkGpuError p_err = SparkGpuDeviceGetStreamPriorityRange(&least, &greatest);
	if ( d_err != SPARK_GPU_SUCCESS || f_err != SPARK_GPU_SUCCESS ||
			h_err != SPARK_GPU_SUCCESS || p_err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	const int32_t hi_prio = (greatest + 1 < least) ? (greatest + 1) : greatest;
	for ( uint32_t i = 0u; i < SPARK_STAGE_RUNNER_LANES; ++i )
	{
		const SparkStatus st = sr_init_one_lane(state, &lanes->lane[i], i, i != 0u ? least : hi_prio);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	if ( pthread_create(&lanes->worker, 0, StageRunnerLaneWorker, lanes) != 0 )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	lanes->worker_started = 1u;
	return SPARK_STATUS_OK;
}

static void sr_init_runner_fields(
	SparkStageRunner *runner, SparkStageRunnerState *state,
	const SparkStageRunnerConfiguration *cfg, const SparkStageRunnerModelInterface *model)
{
	uint64_t mem_total = 0u;
	state->tap_final_entry = UINT32_MAX;
	(void)StageRunnerMemInfo(&mem_total);
	state->graph_max_active = (uint32_t)StageRunnerEnvU64(
		"SPARK_STAGE_RUNNER_MAX_GRAPHS", STAGE_RUNNER_GRAPH_MAX_ACTIVE_DEFAULT, STAGE_RUNNER_GRAPH_SLOTS);
	state->graph_max_bytes = StageRunnerEnvU64(
		"SPARK_STAGE_RUNNER_MAX_GRAPH_BYTES", STAGE_RUNNER_GRAPH_MAX_BYTES_DEFAULT, UINT64_MAX);
	state->graph_mem_floor_bytes = StageRunnerEnvU64(
		"SPARK_STAGE_RUNNER_GRAPH_MEM_FLOOR_BYTES", mem_total / STAGE_RUNNER_GRAPH_MEM_FLOOR_DIV, UINT64_MAX);
	runner->abi_version = SPARK_STAGE_RUNNER_ABI_VERSION;
	runner->descriptor_bytes = SPARK_STAGE_RUNNER_BYTES;
	runner->flags = (cfg->flags & ~SPARK_STAGE_RUNNER_FLAG_OWN_PACK) | SparkStageRunnerImplementationFlags();
	runner->stage_index = cfg->stage_index;
	runner->stage_count = cfg->stage_count;
	runner->tp_degree = cfg->tp_degree;
	runner->tp_rank = cfg->tp_rank;
	runner->owns_embedding = (uint32_t)(cfg->stage_index == 0u);
	runner->owns_final_head = (uint32_t)(cfg->stage_index + 1u == cfg->stage_count);
	runner->private_state = state;
	runner->stats.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION;
	runner->stats.descriptor_bytes = (uint32_t)sizeof(SparkStageRunnerStats);
	state->model_interface = model;
	state->tp_rank = cfg->tp_rank;
	state->tp_degree = cfg->tp_degree;
	state->stream = (SparkGpuStream)cfg->execution_stream;
	state->max_rows = cfg->max_input_row_count;
	state->head_capacity = StageRunnerHeadCap(cfg->head_row_capacity, state->max_rows);
	state->max_context = cfg->resident_sequence_capacity;
	state->multiprocessors = StageRunnerSms(cfg->multiprocessors);
	state->sequence_capacity = cfg->max_active_sequence_count;
	state->services.context = state;
	state->services.round = StageRunnerRoundService;
	state->services.published = StageRunnerPublishedService;
	state->services.fail = StageRunnerFailService;
	state->services.expert_weights = StageRunnerExpertWeightsService;
	state->services.expert_weights_ahead = SrWeightsAheadSvc;
	state->services.layer_done = StageRunnerLayerDoneService;
	state->services.row_state = StageRunnerRowStateService;
}

static SparkStatus sr_init_open_model(
	SparkStageRunnerState *state, const SparkStageRunnerConfiguration *cfg,
	const SparkStageRunnerModelInterface *model)
{
	SparkStageRunnerModelOpen req;
	req.configuration = cfg;
	req.services = &state->services;
	req.stream = cfg->execution_stream;
	SparkStatus status = StageRunnerStartupMark(state, "begin");
	if ( status == SPARK_STATUS_OK )
		status = model->open(&req, &state->model, &state->geometry);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerStartupMark(state, "model_open");
	const uint32_t geom_bad = (state->geometry.hidden == 0u || state->geometry.vocab == 0u ||
		state->geometry.total_layers == 0u || state->geometry.hidden % 8u != 0u) ? 1u : 0u;
	if ( status == SPARK_STATUS_OK && geom_bad != 0u )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( status == SPARK_STATUS_OK && model->layer != 0 )
	{
		const uint32_t hooks_bad = (model->begin == 0 || model->end == 0 ||
			model->frame_bytes == 0u) ? 1u : 0u;
		if ( hooks_bad != 0u || (model->wave == 0) != (model->wave_end == 0) ||
				state->geometry.layer_count == 0u )
			return SPARK_STATUS_INVALID_ARGUMENT;
		state->step_frame = sr_alloc_zero(1u, model->frame_bytes);
		if ( state->step_frame == 0 )
			return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	return status;
}

static SparkStatus SrFinishRunnerStartup(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerConfiguration *configuration)
{
	SparkStatus status = StageRunnerCreateCollective(state, configuration);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerStartupMark(state, "collective");
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerCreateHead(state, runner);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerStartupMark(state, "head");
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerCreateBuffers(state, runner, configuration);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerStartupMark(state, "buffers");
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerCreateLanes(state);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerAdoptQueue(state);
	return status;
}

SparkStatus SparkStageRunnerInitialize(
	SparkStageRunner *runner, const SparkStageRunnerConfiguration *configuration,
	const SparkStageRunnerModelInterface *model)
{
	SparkStatus status = SrValidateInitConfig(runner, configuration, model);
	if ( status != SPARK_STATUS_OK )
		return status;
	memset(runner, 0, sizeof(*runner));
	SparkStageRunnerState *state = (SparkStageRunnerState *)sr_alloc_zero(1u, sizeof(*state));
	if ( state == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	sr_init_runner_fields(runner, state, configuration, model);
	status = sr_init_prefetch_and_deferred(state, runner);
	if ( status == SPARK_STATUS_OK )
		status = sr_init_open_model(state, configuration, model);
	if ( status == SPARK_STATUS_OK )
		status = SparkStageRunnerStrayLoad(state, configuration->stray_working_set_path);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerAttachWeights(state, configuration);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerStartupMark(state, "weights_attached");
	if ( status == SPARK_STATUS_OK )
	{
		status = model->bind(state->model, state->lazy_pack, &state->geometry);
		if ( status != SPARK_STATUS_OK )
			fprintf(stderr, "sparkpipe_stage_runner: %s weight bind failed status=%" PRId32 "\n",
				model->tag, (int32_t)status);
	}
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerStartupMark(state, "model_bound");
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerCreateLeases(state);
	if ( status == SPARK_STATUS_OK )
		status = SrValidateVocabShards(state, runner, configuration);
	if ( status == SPARK_STATUS_OK )
		status = SrFinishRunnerStartup(state, runner, configuration);
	if ( status != SPARK_STATUS_OK )
	{
		SparkStageRunnerDestroy(runner);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerStepOutputs(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerDispatch *current, SparkGpuStream stream, uint32_t rows)
{
	if ( (runner->owns_final_head != 0u && state->head_weight != 0) ||
			current->hidden_output_bf16 == 0 )
		return SPARK_STATUS_OK;
	const SparkStatus exchange_status = StageRunnerVerifyCollectives(state, stream);
	if ( exchange_status != SPARK_STATUS_OK )
		return exchange_status;
	const uint64_t h_bytes = (uint64_t)rows * state->geometry.hidden * sizeof(uint16_t);
	if ( StageRunnerCopy(current->hidden_output_bf16, state->hidden, h_bytes, stream) != SPARK_GPU_SUCCESS )
		state->copy_failed = 1u;
	if ( current->sideband_output == 0 )
		return SPARK_STATUS_OK;
	const uint64_t sb_bytes = (uint64_t)rows * state->geometry.sideband_bytes_per_row;
	if ( state->model_interface->sideband == 0 || current->sideband_output_bytes < sb_bytes )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return state->model_interface->sideband(
		state->model, 1u, state->hidden, current->sideband_output, sb_bytes, rows, stream);
}

static SparkStatus StageRunnerStageInput(
	SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch,
	uint32_t rows, SparkGpuStream stream)
{
	const uint32_t width = state->geometry.input_width != 0u
		? state->geometry.input_width : state->geometry.hidden;
	const uint64_t bytes = (uint64_t)rows * width * sizeof(uint16_t);
	if ( dispatch->hidden_input_bf16 == 0 ||
			(dispatch->hidden_input_bytes != 0u && dispatch->hidden_input_bytes < bytes) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( StageRunnerCopy(state->hidden, dispatch->hidden_input_bf16, bytes, stream) != SPARK_GPU_SUCCESS )
		state->copy_failed = 1u;
	if ( state->model_interface->sideband == 0 )
		return dispatch->sideband_input == 0 ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
	const uint64_t sb_bytes = (uint64_t)rows * state->geometry.sideband_bytes_per_row;
	if ( dispatch->sideband_input != 0 && dispatch->sideband_input_bytes < sb_bytes )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return state->model_interface->sideband(
		state->model, 0u, state->hidden, (void *)dispatch->sideband_input,
		dispatch->sideband_input != 0 ? sb_bytes : 0u, rows, stream);
}

#include "inference/runner/stage_runner_submit.h"

static SparkStatus StageRunnerSubmitBody(
	SparkStageRunner *runner, const SparkStageRunnerDispatch *dispatch)
{
	SparkStageRunnerStep in;
	uint64_t phase_marks[5];
	const uint64_t submit_started = SparkMonotonicNs();
	if ( runner == 0 || dispatch == 0 || runner->private_state == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	const uint32_t rows = dispatch->row_count;
	const uint32_t steps = dispatch->chain_steps > 1u ? dispatch->chain_steps : 1u;
	SparkStatus status = StageRunnerValidateSubmitArgs(runner, state, dispatch, rows, steps);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) != 0u )
	{
		status = StageRunnerDefer(runner, state, dispatch, rows);
		if ( status != SPARK_STATUS_OK )
			return status;
		runner->stats.submitted_count++;
		runner->stats.completed_count++;
		StageRunnerFireCompletion(dispatch, 0, rows);
		return SPARK_STATUS_OK;
	}
	state->verify_pending = 0u;
	status = StageRunnerValidateVerifyArgs(runner, state, dispatch, steps);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerFlushDeferred(runner, state, dispatch);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerStageTokens(runner, state, dispatch, rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	StageRunnerModelStep(state, runner, dispatch, rows, &in);
	if ( steps > 1u && in.graph_key == 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: decode chain refused: steps=%u and the model reads "
			"host row metadata for this step, which a chain step does not advance\n",
			steps);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	phase_marks[0] = submit_started;
	status = StageRunnerPrepareChain(state, dispatch, rows, steps, phase_marks);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerRunChainSteps(runner, state, dispatch, &in, phase_marks);
	if ( status != SPARK_STATUS_OK )
		return status;
	StageRunnerCopyHeadOutputs(runner, state, dispatch, rows);
	return StageRunnerFinishSubmit(runner, state, dispatch, &in, phase_marks);
}

static SparkStatus SrValidateTapEntries(
	const SparkStageRunnerState *state, const SparkStageRunnerTapEntry *entries,
	uint32_t entry_count, uint32_t *model_entries_out, uint32_t *final_entry_out)
{
	uint32_t model_entries = 0u;
	uint32_t final_entry = UINT32_MAX;
	for ( uint32_t i = 0u; i < entry_count; ++i )
	{
		for ( uint32_t o = 0u; o < i; ++o )
		{
			if ( entries[o].form == entries[i].form && entries[o].layer == entries[i].layer )
				SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		if ( entries[i].form == SPARK_STAGE_RUNNER_TAP_FORM_FINAL )
			final_entry = i;
		else if ( entries[i].form == SPARK_STAGE_RUNNER_TAP_FORM_OUTPUT &&
				entries[i].layer < state->geometry.total_layers )
			model_entries++;
		else
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( model_entries != 0u && state->model_interface->tap_plan == 0 )
	{
		fprintf(stderr, "sparkpipe_stage_runner: taps refused: %s exports no layer outputs\n",
			state->model_interface->tag);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	*model_entries_out = model_entries;
	*final_entry_out = final_entry;
	return SPARK_STATUS_OK;
}

static SparkStatus SrAllocTapSlabs(
	SparkStageRunnerState *state, uint64_t slab_bytes, uint64_t chain_bytes)
{
	const SparkGpuError a0 = SparkGpuHostAlloc(
		(void **)&state->tap_slab_host, (size_t)slab_bytes, SPARK_GPU_HOST_ALLOC_MAPPED);
	const SparkGpuError d0 = a0 == SPARK_GPU_SUCCESS
		? SparkGpuHostGetDevicePointer((void **)&state->tap_slab_device, state->tap_slab_host, 0)
		: a0;
	const SparkGpuError a1 = d0 == SPARK_GPU_SUCCESS
		? SparkGpuHostAlloc((void **)&state->tap_chain_host, (size_t)chain_bytes, SPARK_GPU_HOST_ALLOC_MAPPED)
		: d0;
	const SparkGpuError d1 = a1 == SPARK_GPU_SUCCESS
		? SparkGpuHostGetDevicePointer((void **)&state->tap_chain_device, state->tap_chain_host, 0)
		: a1;
	if ( d1 != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: taps refused: %" PRIu64 " + %" PRIu64
			" bytes of mapped host memory are not available\n",
			slab_bytes, chain_bytes);
		StageRunnerTapFree(state);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageRunnerSetTaps(
	SparkStageRunner *runner, const SparkStageRunnerTapEntry *entries,
	uint32_t entry_count, uint32_t capture)
{
	SparkStageRunnerTapPlan plan;
	uint32_t model_entries = 0u;
	uint32_t final_entry = UINT32_MAX;
	const uint32_t count_bad = (entry_count == 0u ||
		entry_count > SPARK_STAGE_RUNNER_TAP_MAX_ENTRIES) ? 1u : 0u;
	if ( runner == 0 || runner->private_state == 0 || entries == 0 || count_bad != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( StageRunnerCheckHealthy(state) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( state->tap_plan.entry_count != 0u )
	{
		fprintf(stderr, "sparkpipe_stage_runner: taps refused: a tap plan is already set\n");
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	SparkStatus status = SrValidateTapEntries(state, entries, entry_count, &model_entries, &final_entry);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint32_t tap_w = state->geometry.tap_width != 0u
		? state->geometry.tap_width : state->geometry.hidden;
	const uint64_t stride = (uint64_t)entry_count * tap_w;
	const uint64_t slab_bytes = (uint64_t)state->max_rows * stride * sizeof(uint16_t);
	const uint64_t chain_bytes =
		(uint64_t)SPARK_STAGE_RUNNER_TAP_CHAIN_STEPS * state->sequence_capacity * stride * sizeof(uint16_t);
	if ( capture != 0u )
	{
		status = SrAllocTapSlabs(state, slab_bytes, chain_bytes);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	memset(&plan, 0, sizeof(plan));
	plan.entry_count = entry_count;
	memcpy(plan.entries, entries, (size_t)entry_count * sizeof(entries[0]));
	plan.capture = capture != 0u ? 1u : 0u;
	plan.row_capacity = state->max_rows;
	plan.slab = state->tap_slab_device;
	plan.row_stride_elements = stride;
	plan.first_row = &state->tap_first_row;
	StageRunnerGraphDrop(state);
	if ( model_entries != 0u )
	{
		status = state->model_interface->tap_plan(state->model, &plan);
		if ( status != SPARK_STATUS_OK )
		{
			StageRunnerTapFree(state);
			return status;
		}
	}
	state->tap_plan = plan;
	state->tap_final_entry = final_entry;
	return SPARK_STATUS_OK;
}

#include "inference/runner/stage_runner_api.h"
