#pragma once

#include "inference/runner/stage_runner_collective.h"
#include "inference/runner/stage_runner_dist_util.h"

static SparkStatus SparkStageRunnerReleaseLease(SparkStageRunnerState *state);

#define SR_SAMPLE_DIST_SIG \
	SparkStageRunnerState *state, const float *logits, uint64_t shard_stride, \
	uint32_t row_stride, uint32_t shard_tokens, uint32_t first, uint32_t rows, \
	SparkGpuStream stream
static SparkStatus StageRunnerSampleDistribution(SR_SAMPLE_DIST_SIG)
{
	LmSampleVocab vocab;
	LmSampleRows sample;
	vocab.logits = logits;
	vocab.shard_stride = shard_stride;
	vocab.row_stride = row_stride;
	vocab.shard_tokens = shard_tokens;
	vocab.vocabulary = state->output_vocab;
	sample.rules = state->distribution_rules + first;
	sample.positions = state->distribution_positions + first;
	sample.source_rows = state->distribution_rows + first;
	sample.greedy_tokens = state->output_token;
	sample.logprob_rows = 0;
	sample.token_out = state->output_token;
	sample.logit_out = 0;
	sample.logprobs_out = state->distribution_logprobs + (uint64_t)first * SPARK_SAMPLING_MAX_LOGPROBS;
	sample.rows = rows;
	return LmSampleRowsLaunchPtr(&vocab, &sample, STAGE_RUNNER_SAMPLE_THREADS, stream) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus StageRunnerDistributionUpload(
	SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch, SparkGpuStream stream)
{
	const uint32_t count = dispatch->distribution_count;
	if ( count == 0u )
		return SPARK_STATUS_OK;
	memcpy(state->distribution_rows_host, dispatch->distribution_rows, (size_t)count * sizeof(uint32_t));
	memcpy(state->distribution_positions_host, dispatch->distribution_positions,
		(size_t)count * sizeof(uint32_t));
	memcpy(state->distribution_rules_host, dispatch->distribution_rules,
		(size_t)count * sizeof(SparkRowSampling));
	const SparkGpuError r_err = SparkGpuMemcpyAsync(
		state->distribution_rows, state->distribution_rows_host,
		(uint64_t)count * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream);
	const SparkGpuError p_err = SparkGpuMemcpyAsync(
		state->distribution_positions, state->distribution_positions_host,
		(uint64_t)count * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream);
	const SparkGpuError s_err = SparkGpuMemcpyAsync(
		state->distribution_rules, state->distribution_rules_host,
		(uint64_t)count * sizeof(SparkRowSampling), SPARK_GPU_COPY_HOST_TO_DEVICE, stream);
	if ( r_err != SPARK_GPU_SUCCESS || p_err != SPARK_GPU_SUCCESS || s_err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus SrLaunchDistLogits(
	SparkStageRunnerState *state, uint32_t first, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t slice = state->vocab_slice_rows;
	const uint32_t hidden = state->geometry.hidden;
	if ( LmStageRowsGather(
			state->distribution_rows + first, state->hidden,
			state->distribution_hidden, rows, hidden, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkGpuError norm_err = state->geometry.head_prenormed != 0u
		? SPARK_GPU_SUCCESS
		: LmStageRmsNormDispatch(
			state->geometry.head_norm_f32, state->geometry.head_norm_round_first, rows, stream,
			state->distribution_hidden, state->head_norm_weight,
			state->distribution_normed, hidden, state->geometry.rms_epsilon);
	const uint16_t *normed = state->geometry.head_prenormed != 0u
		? state->distribution_hidden : state->distribution_normed;
	if ( norm_err != SPARK_GPU_SUCCESS ||
			LmStageHeadLogitsRows(
				rows, slice, stream, normed, state->head_weight,
				state->distribution_logits, hidden, slice) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ||
			LmStageSoftcap(
				state->distribution_logits, (uint64_t)rows * slice,
				state->geometry.logit_softcap, state->geometry.logit_scale, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( state->model_interface->post_logits != 0 )
		return state->model_interface->post_logits(
			state->model, state->distribution_logits, (uint64_t)rows * slice, stream);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerDistribution(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerDispatch *dispatch, SparkGpuStream stream)
{
	const uint32_t count = dispatch->distribution_count;
	const uint32_t slice = state->vocab_slice_rows;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t first = 0u, rows = 0u; status == SPARK_STATUS_OK && first < count; first += rows )
	{
		rows = (count - first < state->distribution_chunk_rows)
			? (count - first) : state->distribution_chunk_rows;
		status = SrLaunchDistLogits(state, first, rows, stream);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( runner->tp_degree == 1u )
		{
			status = StageRunnerSampleDistribution(
				state, state->distribution_logits, (uint64_t)rows * slice,
				slice, slice, first, rows, stream);
		}
		else if ( state->device_collective_created != 0 )
		{
			SparkTpDeviceCollectiveSubmission submission;
			StageRunnerSubmissionInit(
				&submission, state->device_collective_deferred, state, stream,
				rows * state->distribution_sub_rows, state->distribution_logits,
				state->distribution_gathered, StageRunnerNextOrdinal(state));
			submission.row_elements = 2u * slice / state->distribution_sub_rows;
			status = StageRunnerEnqueueGuarded(
				state, &submission, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 0u, 0u, 0u);
			if ( status == SPARK_STATUS_OK )
			{
				status = StageRunnerSampleDistribution(
					state, state->distribution_gathered, (uint64_t)rows * slice,
					slice, slice, first, rows, stream);
			}
		}
		else
		{
			status = SPARK_STATUS_INTERNAL_ERROR;
		}
	}
	return status;
}

static SparkStatus StageRunnerCheckResident(SparkStageRunnerState *state)
{
	const void *pool = 0;
	uint32_t resident = 0u;
	if ( state->lazy_pack == 0 || state->lazy_pack->map == 0 || state->resident != 0u )
		return SPARK_STATUS_OK;
	SparkStatus status = SparkWeightdMapResident(
		state->lazy_pack->map, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS, &resident);
	if ( status == SPARK_STATUS_OK && resident != 0u )
		status = SparkWeightdMapPool(state->lazy_pack->map, &pool);
	if ( status != SPARK_STATUS_OK || resident == 0u )
		return status;
	if ( SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	status = SparkStageRunnerReleaseLease(state);
	if ( status != SPARK_STATUS_OK )
		return status;
	state->resident_base = pool;
	state->resident = 1u;
	fprintf(stderr,
		"STAGE-RESIDENT every expert group is present in a fixed pool: per-layer expert leases are off\n");
	return SPARK_STATUS_OK;
}

static void StageRunnerPhases(SparkStageRunnerState *state, uint32_t rank, const uint64_t *marks)
{
	for ( uint32_t p = 0u; p < 4u; ++p )
		state->phase_ns[p] += marks[p + 1u] - marks[p];
	if ( ++state->phase_waves < 16u )
		return;
	const double d = (double)state->phase_waves * 1e6;
	fprintf(stderr,
		"STAGE-SUBMIT-PHASES rank=%u waves=%u setup_ms=%.1f enqueue_ms=%.1f outputs_ms=%.1f chain_end_ms=%.1f\n",
		rank, state->phase_waves, state->phase_ns[0] / d, state->phase_ns[1] / d,
		state->phase_ns[2] / d, state->phase_ns[3] / d);
	memset(state->phase_ns, 0, sizeof(state->phase_ns));
	state->phase_waves = 0u;
}

static void StageRunnerLayerMark(SparkStageRunnerState *state, uint32_t index)
{
	if ( state->layer_marks == 0u || index >= state->mark_count )
		return;
	if ( SparkGpuEventRecord(state->layer_event[index], state->stream) != SPARK_GPU_SUCCESS )
	{
		state->layer_marks = 0u;
		return;
	}
	state->layer_host_ns[index] = SparkMonotonicNs();
	state->layer_mark_last = index;
}

static void StageRunnerLayerDoneService(void *context, uint32_t layer)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	if ( state != 0 && layer < state->geometry.total_layers )
		StageRunnerLayerMark(state, layer + 1u);
	if ( state == 0 || state->resident != 0u || state->lease_sets == 0 )
		return;
	for ( uint32_t set = 0u; set < STAGE_RUNNER_LEASE_SETS; ++set )
	{
		const SparkStatus status = SparkWeightdLeaseSetsRecord(
			state->lease_sets, state->lazy_pack->map, set);
		if ( status != SPARK_STATUS_OK )
		{
			fprintf(stderr,
				"sparkpipe_stage_runner: lease completion record failed set=%u status=%" PRId32
				" (retained for recovery)\n",
				set, (int32_t)status);
		}
	}
}

#ifdef DEBUG
static uint32_t StageRunnerLayerMarksBegin(SparkStageRunnerState *state)
{
	state->layer_marks = 0u;
	for ( ; state->layer_events_created < state->mark_count; ++state->layer_events_created )
	{
		if ( SparkGpuEventCreate(&state->layer_event[state->layer_events_created]) != SPARK_GPU_SUCCESS )
			return 0u;
	}
	for ( ; state->round_events_created < 2u * STAGE_RUNNER_ROUND_MARKS; ++state->round_events_created )
	{
		if ( SparkGpuEventCreate(&state->round_event[state->round_events_created]) != SPARK_GPU_SUCCESS )
			return 0u;
	}
	state->round_marks = 0u;
	state->layer_marks = 1u;
	state->layer_mark_last = 0u;
	memset(state->layer_host_ns, 0, (size_t)state->mark_count * sizeof(uint64_t));
	StageRunnerLayerMark(state, 0u);
	return state->layer_marks;
}
#endif

static int32_t SrAccumLayerTimings(SparkStageRunnerState *state, uint32_t last)
{
	float gpu = 0.0f;
	float since = 0.0f;
	for ( uint32_t idx = 1u; idx <= last; ++idx )
	{
		const SparkGpuError g_err = SparkGpuEventElapsedTime(
			&gpu, state->layer_event[idx - 1u], state->layer_event[idx]);
		const SparkGpuError s_err = SparkGpuEventElapsedTime(
			&since, state->layer_event[0], state->layer_event[idx]);
		if ( state->layer_host_ns[idx] == 0u || g_err != SPARK_GPU_SUCCESS || s_err != SPARK_GPU_SUCCESS )
			return 0;
		state->layer_gpu_ms[idx] += gpu;
		state->layer_enqueue_ms[idx] +=
			(double)(state->layer_host_ns[idx] - state->layer_host_ns[idx - 1u]) / 1e6;
		state->layer_lag_ms[idx] +=
			since - (double)(state->layer_host_ns[idx] - state->layer_host_ns[0]) / 1e6;
	}
	for ( uint32_t idx = 0u; idx < state->round_marks; ++idx )
	{
		if ( SparkGpuEventElapsedTime(
				&gpu, state->round_event[2u * idx], state->round_event[2u * idx + 1u]) == SPARK_GPU_SUCCESS &&
				state->round_layer[idx] < state->mark_count )
			state->layer_round_ms[state->round_layer[idx]] += gpu;
	}
	state->round_marks = 0u;
	state->layer_span_ms[0] += since;
	state->layer_span_ms[1] += (double)(state->layer_host_ns[last] - state->layer_host_ns[0]) / 1e6;
	return 1;
}

static void SrRankTopLayers(
	const SparkStageRunnerState *state, uint32_t last, uint32_t *top, uint32_t *starved_out)
{
	uint32_t starved = 0u;
	for ( uint32_t idx = 1u; idx <= last; ++idx )
	{
		for ( uint32_t ord = 0u; ord < 4u; ++ord )
		{
			if ( top[ord] == 0u || state->layer_gpu_ms[idx] > state->layer_gpu_ms[top[ord]] )
			{
				memmove(top + ord + 1u, top + ord, (3u - ord) * sizeof(top[0]));
				top[ord] = idx;
				break;
			}
		}
		if ( starved == 0u || state->layer_lag_ms[idx] < state->layer_lag_ms[starved] )
			starved = idx;
	}
	*starved_out = starved;
}

static void SrPrintLayerMs(
	const SparkStageRunnerState *state, const char *label,
	const double *vals, uint32_t rank, const char *fmt)
{
	fprintf(stderr, "\n%s rank=%u ms", label, rank);
	for ( uint32_t idx = 1u; idx <= state->layer_mark_last; ++idx )
	{
		fprintf(stderr, "%c", idx == 1u ? '=' : ',');
		fprintf(stderr, fmt, vals[idx] / state->layer_waves);
	}
}

static void StageRunnerLayerMarksEnd(SparkStageRunnerState *state, uint32_t rank)
{
	const uint32_t last = state->layer_mark_last;
	uint32_t top[4] = { 0u, 0u, 0u, 0u };
	uint32_t starved = 0u;
	state->layer_marks = 0u;
	if ( last == 0u || SparkGpuEventSynchronize(state->layer_event[last]) != SPARK_GPU_SUCCESS )
		return;
	if ( SrAccumLayerTimings(state, last) == 0 || ++state->layer_waves < 16u )
		return;
	SrRankTopLayers(state, last, top, &starved);
	const uint32_t waves = state->layer_waves;
	fprintf(stderr,
		"STAGE-LAYER-MARKS rank=%u waves=%u layers=%u gpu_span_ms=%.1f host_span_ms=%.1f"
		" lease_ms=%.1f lease_wait_ms=%.1f leases=%u ahead_layers=%u starved=%u:%.1f top",
		rank, waves, last, state->layer_span_ms[0] / waves, state->layer_span_ms[1] / waves,
		(double)state->lease_ns / 1e6 / waves, (double)state->lease_wait_ns / 1e6 / waves,
		state->lease_calls / waves, state->lease_ahead_layers / waves,
		starved - 1u, state->layer_lag_ms[starved] / waves);
	for ( uint32_t ord = 0u; ord < 4u && top[ord] != 0u; ++ord )
	{
		const uint32_t ti = top[ord];
		fprintf(stderr, " %u:%.1f/%.1f/%.1f", ti - 1u,
			state->layer_gpu_ms[ti] / waves, state->layer_enqueue_ms[ti] / waves,
			state->layer_lag_ms[ti] / waves);
	}
	SrPrintLayerMs(state, "STAGE-LAYER-GPU", state->layer_gpu_ms, rank, "%.0f");
	SrPrintLayerMs(state, "STAGE-LAYER-LAG", state->layer_lag_ms, rank, "%.0f");
	fprintf(stderr, "\nSTAGE-LAYER-ROUND rank=%u unmarked=%" PRIu64 " ms", rank, state->round_unmarked);
	for ( uint32_t idx = 1u; idx <= last; ++idx )
		fprintf(stderr, "%c%.1f", idx == 1u ? '=' : ',', state->layer_round_ms[idx] / waves);
	fprintf(stderr, "\n");
	const size_t mb = (size_t)state->mark_count * sizeof(double);
	memset(state->layer_round_ms, 0, mb);
	memset(state->layer_gpu_ms, 0, mb);
	memset(state->layer_enqueue_ms, 0, mb);
	memset(state->layer_lag_ms, 0, mb);
	memset(state->layer_span_ms, 0, sizeof(state->layer_span_ms));
	state->round_unmarked = 0u;
	state->layer_waves = 0u;
}

static SparkStatus StageRunnerGatherEmbedding(SparkStageRunnerState *state, SparkGpuStream stream)
{
	const uint64_t bytes = (uint64_t)state->vocab * state->geometry.hidden * sizeof(uint16_t);
	if ( state->embed_table == 0 &&
			SparkGpuMalloc((void **)&state->embed_table, (size_t)bytes) != SPARK_GPU_SUCCESS )
	{
		state->embed_table = 0;
		fprintf(stderr,
			"sparkpipe_stage_runner: %" PRIu64 " bytes for the gathered embedding table could not be allocated\n",
			bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	const SparkStatus status = StageRunnerMarkedRound(
		state, 0u, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		SPARK_STAGE_RUNNER_ROUND_ALL, state->geometry.embed_rows,
		state->geometry.hidden, state->embed_weight, state->embed_table);
	if ( status == SPARK_STATUS_OK )
		state->embed_gather = 2u;
	return status;
}

static SparkStatus StageRunnerEmbed(
	SparkStageRunnerState *state, const SparkStageRunner *runner, uint32_t rows, SparkGpuStream stream)
{
	if ( state->embed_gather == 2u )
	{
		const int32_t whole = LmStageEmbeddingWhole(
			state->embed_table, state->token_ids_device, state->hidden, rows,
			state->geometry.hidden, state->vocab, state->geometry.embed_alias_first,
			state->geometry.embed_alias_count, state->geometry.embed_alias_row, stream);
		return whole == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	const uint32_t rank_off = runner->tp_rank * state->vocab_slice_rows;
	const int32_t launched = state->geometry.embed_alias_count != 0u
		? LmStageEmbeddingAlias(
			state->embed_weight, state->token_ids_device, state->hidden, rows,
			state->geometry.hidden, rank_off, state->vocab_slice_rows,
			state->geometry.embed_alias_first, state->geometry.embed_alias_count,
			state->geometry.embed_alias_row, stream)
		: LmStageEmbedding(
			state->embed_weight, state->token_ids_device, state->hidden, rows,
			state->geometry.hidden, rank_off, state->vocab_slice_rows, stream);
	if ( launched != LM_LAUNCH_OK ||
			StageRunnerReduceBf16(state, stream, state->hidden, rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static void SrFillHeadTemplates(
	SparkStageRunnerState *state, const uint16_t *hidden, uint32_t *token, float *score,
	LmStageHeadRows *head)
{
	head->hidden_bf16 = hidden;
	head->normed_bf16 = state->geometry.head_prenormed != 0u ? (uint16_t *)hidden : state->head_normed;
	head->norm_weight = state->head_norm_weight;
	head->head_weight = state->head_weight;
	head->hidden = state->geometry.hidden;
	head->epsilon = state->geometry.rms_epsilon;
	head->norm_f32 = state->geometry.head_norm_f32;
	head->norm_round_first = state->geometry.head_norm_round_first;
	head->prenormed = state->geometry.head_prenormed;
	head->vocab_slice_rows = state->head_output_rows;
	head->rank_offset = state->tp_rank * state->vocab_slice_rows;
	head->candidate_score = state->head_candidate_score;
	head->candidate_token = state->head_candidate_token;
	head->output_token = token;
	head->output_score = score;
}

#define SR_HEAD_ROWS_SIG \
	SparkStageRunnerState *state, const uint16_t *hidden, uint32_t *token, \
	float *score, uint32_t rows, SparkGpuStream stream
static SparkStatus SrLaunchHeadChunks(SR_HEAD_ROWS_SIG)
{
	LmStageHeadRows head;
	LmStageHeadCertified certified;
	SrFillHeadTemplates(state, hidden, token, score, &head);
	certified.payload = state->head_certified_fp8_payload;
	certified.scale = state->head_certified_fp8_scale_f32;
	certified.norm = state->head_certified_fp8_norm_f32;
	certified.scratch = state->head_certified_scratch;
	certified.candidates = state->head_certified_candidates;
	certified.screened = state->head_screened_count;
	const uint32_t chunk_cap = state->head_scratch_capacity != 0u ? state->head_scratch_capacity : rows;
	for ( uint32_t first = 0u; first < rows; )
	{
		const uint32_t chunk = (rows - first < chunk_cap) ? (rows - first) : chunk_cap;
		head.hidden_bf16 = hidden + (uint64_t)first * head.hidden;
		head.normed_bf16 = state->geometry.head_prenormed != 0u
			? (uint16_t *)head.hidden_bf16 : state->head_normed;
		head.output_token = token + first;
		head.output_score = score + first;
		const int32_t rc = state->head_certified_fp8_payload != 0
			? LmStageHeadCertifiedSlicePtr(&head, &certified, chunk, stream)
			: LmStageHeadSlicePtr(&head, chunk, stream);
		if ( rc != LM_LAUNCH_OK )
		{
			fprintf(stderr, "sparkpipe_stage_runner: final head launch failed %" PRId32 "\n", rc);
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		first += chunk;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerHeadRows(SR_HEAD_ROWS_SIG)
{
	SparkTpDeviceCollectiveSubmission submission;
	const SparkStatus st = SrLaunchHeadChunks(state, hidden, token, score, rows, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( state->device_collective_created == 0 )
	{
		if ( LmStageSoftcap(
				score, rows, state->geometry.logit_softcap, state->geometry.logit_scale, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return state->model_interface->post_logits != 0
			? state->model_interface->post_logits(state->model, score, rows, stream)
			: SPARK_STATUS_OK;
	}
	if ( LmStageMaxlocPack(score, token, state->head_maxloc, rows, stream) != LM_LAUNCH_OK )
	{
		fprintf(stderr, "sparkpipe_stage_runner: head maxloc pack failed\n");
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	StageRunnerSubmissionInit(
		&submission, state->device_collective_deferred, state, stream,
		rows, state->head_maxloc, state->head_maxloc, StageRunnerNextOrdinal(state));
	if ( SparkTpDeviceCollectiveEnqueue(
			&state->device_collective, &submission,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "sparkpipe_stage_runner: head argmax collective enqueue failed\n");
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const int32_t unp = LmStageMaxlocUnpack(state->head_maxloc, token, score, rows, stream);
	const int32_t cap = LmStageSoftcap(
		score, rows, state->geometry.logit_softcap, state->geometry.logit_scale, stream);
	const SparkStatus post = state->model_interface->post_logits != 0
		? state->model_interface->post_logits(state->model, score, rows, stream)
		: SPARK_STATUS_OK;
	if ( unp != LM_LAUNCH_OK || cap != LM_LAUNCH_OK || post != SPARK_STATUS_OK )
	{
		fprintf(stderr, "sparkpipe_stage_runner: head maxloc unpack failed\n");
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerHeadArgmax(
	SparkStageRunnerState *state, const SparkStageRunnerStep *in, SparkGpuStream stream)
{
	const uint32_t rows = in->rows;
	const uint32_t sequences = in->sequences;
	const uint32_t no_scatter = state->head_last_rows == 0u || sequences >= rows ? 1u : 0u;
	if ( no_scatter != 0u || in->sequence_row_begin == 0 || in->sequence_row_indices == 0 )
		return StageRunnerHeadRows(state, state->hidden, state->output_token, state->output_score, rows, stream);
	if ( LmStageLastRowsGather(
			in->sequence_row_begin, in->sequence_row_indices, state->hidden,
			state->head_hidden, sequences, state->geometry.hidden, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus status = StageRunnerHeadRows(
		state, state->head_hidden, state->head_token, state->head_score, sequences, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	return LmStageLastRowsScatter(
		in->sequence_row_begin, in->sequence_row_indices, state->head_token, state->head_score,
		state->output_token, state->output_score, sequences, stream) == LM_LAUNCH_OK
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
