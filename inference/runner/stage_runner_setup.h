#pragma once

#include "inference/runner/stage_runner_weights.h"

static void StageRunnerRowStateService(void *context, uint32_t layer, uint32_t phase)
{
	(void)context;
	(void)layer;
	(void)phase;
}

static SparkStatus StageRunnerStartupMark(SparkStageRunnerState *state, const char *phase)
{
	char what[96];
	StageRunnerMemoryMark(state, phase, 0u);
	snprintf(what, sizeof(what), "rank %u startup after %s", state->tp_rank, phase);
	const SparkStatus status = SparkWeightdNodeMemoryAdmit(
		SPARK_WEIGHTD_MEMINFO_PATH, 0u, what, state->model_interface->weightd_model);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerAdoptQueue(SparkStageRunnerState *state)
{
	SparkStatus status = SparkDeviceInitialize(0);
	if ( status == SPARK_STATUS_DUPLICATE )
		status = SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK )
		status = SparkDeviceQueueAdopt(&state->queue, (void *)state->stream, "stage runner");
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: the device API cannot adopt the execution stream: %s %s\n",
			SparkDeviceLastError()->operation, SparkDeviceLastError()->text);
		return status;
	}
	const SparkDeviceProperties *properties = SparkDeviceGetProperties();
	state->programs = strcmp(properties->backend, "metal") != 0 ? 1u : 0u;
	if ( state->programs != 0u && (properties->properties & SPARK_DEVICE_PROPERTY_PROGRAMS) == 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: fatal: the %s device backend runs no programs,"
			" so decode steps would launch eagerly, which only the metal backend does by choice\n",
			properties->backend);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

static uint64_t StageRunnerEnvU64(const char *name, uint64_t fallback, uint64_t cap)
{
	const char *text = getenv(name);
	char *end = 0;
	if ( text == 0 || text[0] == '\0' )
		return fallback;
	errno = 0;
	const uint64_t parsed = (uint64_t)strtoull(text, &end, 10);
	if ( errno != 0 || end == text || *end != '\0' )
		return fallback;
	return parsed > cap ? cap : parsed;
}

static SparkStatus SrValidateInitConfig(
	const SparkStageRunner *runner, const SparkStageRunnerConfiguration *cfg,
	const SparkStageRunnerModelInterface *model)
{
	if ( runner == 0 || cfg == 0 || model == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( model->abi_version != SPARK_STAGE_RUNNER_MODEL_ABI_VERSION ||
			model->open == 0 || model->bind == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( model->close == 0 || model->step == 0 ||
			model->weightd_model == 0 || model->weightd_revision == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( cfg->abi_version != SPARK_STAGE_RUNNER_ABI_VERSION ||
			cfg->stage_count == 0u || cfg->stage_index >= cfg->stage_count ||
			cfg->rank_pack_path == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( cfg->max_active_sequence_count == 0u || cfg->max_input_row_count == 0u ||
			(cfg->tp_degree > 1u && cfg->device_collective == 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus SrValidateEmbedAlias(const SparkStageRunnerState *state)
{
	if ( state->geometry.embed_alias_count == 0u )
		return SPARK_STATUS_OK;
	const uint32_t af = state->geometry.embed_alias_first;
	const uint32_t ac = state->geometry.embed_alias_count;
	const uint32_t ar = state->geometry.embed_alias_row;
	const uint32_t span_bad = (af >= state->vocab || ac > state->vocab - af) ? 1u : 0u;
	if ( span_bad != 0u || ar >= state->vocab || ar - af < ac )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: embedding alias of %u ids from %u onto row %u does not fit vocab %u\n",
			ac, af, ar, state->vocab);
		return SPARK_STATUS_PARSE_ERROR;
	}
	return SPARK_STATUS_OK;
}

static uint32_t SrChooseVocabSlice(const SparkStageRunnerState *state)
{
	if ( state->geometry.head_rows != 0u )
		return state->geometry.head_rows;
	if ( state->geometry.embed_rows != 0u )
		return state->geometry.embed_rows;
	return state->vocab;
}

static SparkStatus SrValidateVocabShards(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerConfiguration *cfg)
{
	state->vocab = state->geometry.vocab;
	state->vocab_slice_rows = SrChooseVocabSlice(state);
	const uint32_t emb_bad = (runner->owns_embedding != 0u &&
		(state->geometry.embed_rows == 0u || state->geometry.embed_rows > state->vocab)) ? 1u : 0u;
	const uint32_t head_bad = (runner->owns_final_head != 0u &&
		(state->geometry.head_rows == 0u || state->geometry.head_rows > state->vocab)) ? 1u : 0u;
	const uint32_t disagree = (state->geometry.embed_rows != 0u && state->geometry.head_rows != 0u &&
		state->geometry.embed_rows != state->geometry.head_rows) ? 1u : 0u;
	if ( emb_bad != 0u || head_bad != 0u || disagree != 0u )
	{
		fprintf(stderr, "sparkpipe_stage_runner: vocab shard rows embed=%u head=%u vocab=%u do not agree\n",
			state->geometry.embed_rows, state->geometry.head_rows, state->vocab);
		return SPARK_STATUS_PARSE_ERROR;
	}
	const SparkStatus alias_st = SrValidateEmbedAlias(state);
	if ( alias_st != SPARK_STATUS_OK )
		return alias_st;
	const uint32_t rank_floor = state->tp_rank * state->vocab_slice_rows;
	if ( cfg->output_vocabulary == 0u || cfg->output_vocabulary > state->vocab ||
			(runner->owns_final_head != 0u && cfg->output_vocabulary <= rank_floor) )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: output vocabulary %u must be nonzero, within the model vocabulary %u"
			" and reach rank %u's head rows from %u\n",
			cfg->output_vocabulary, state->vocab, state->tp_rank, rank_floor);
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	const uint32_t do_gather = (state->geometry.embed_gather != 0u &&
		runner->owns_embedding != 0u && state->tp_degree > 1u) ? 1u : 0u;
	if ( do_gather != 0u && (uint64_t)state->geometry.embed_rows * state->tp_degree != state->vocab )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: gathering the embedding needs %u even shards"
			" of the %u-row vocabulary, not %u rows a rank\n",
			state->tp_degree, state->vocab, state->geometry.embed_rows);
		return SPARK_STATUS_PARSE_ERROR;
	}
	state->output_vocab = cfg->output_vocabulary;
	const uint32_t rem = state->output_vocab - rank_floor;
	state->head_output_rows = rem < state->vocab_slice_rows ? rem : state->vocab_slice_rows;
	state->embed_gather = do_gather;
	return SPARK_STATUS_OK;
}

static SparkStatus sr_init_prefetch_and_deferred(
	SparkStageRunnerState *state, const SparkStageRunner *runner)
{
	for ( uint32_t i = 0u; i < STAGE_RUNNER_GRAPH_SLOTS; ++i )
		state->prefetch_slot_index[i] = UINT32_MAX;
	const uint32_t slots = state->graph_max_active != 0u ? state->graph_max_active : 1u;
	state->prefetch_pool_slots = slots;
	state->prefetch_host_pool = (LmWeightPrefetchGroup *)sr_alloc_zero(
		(size_t)slots * LM_WEIGHT_PREFETCH_GROUPS, sizeof(LmWeightPrefetchGroup));
	state->prefetch_pool_used = (uint8_t *)sr_alloc_zero(slots, 1u);
	if ( state->prefetch_host_pool == 0 || state->prefetch_pool_used == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( state->model_interface->streamed_prefill != 0 && runner->owns_embedding != 0u )
	{
		uint64_t cap = state->max_context > STAGE_RUNNER_DEFERRED_MIN_CAP
			? state->max_context : STAGE_RUNNER_DEFERRED_MIN_CAP;
		const uint64_t row_floor = (uint64_t)state->max_rows * 16u;
		if ( row_floor > cap )
			cap = row_floor;
		if ( cap > UINT32_MAX )
			cap = UINT32_MAX;
		state->deferred_tokens = (uint32_t *)sr_alloc_zero((size_t)cap, sizeof(uint32_t));
		if ( state->deferred_tokens == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		state->deferred_capacity = (uint32_t)cap;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerCreateHead(SparkStageRunnerState *state, const SparkStageRunner *runner)
{
	const uint64_t shard_rows = state->vocab_slice_rows;
	const uint64_t dim = state->geometry.hidden;
	const uint64_t scratch_rows = state->head_capacity < 64u ? state->head_capacity : 64u;
	if ( StageRunnerSliceHead(state, runner) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( runner->owns_final_head == 0u )
		return SPARK_STATUS_OK;
	state->head_scratch_capacity = (uint32_t)scratch_rows;
	if ( (dim % 256u) != 0u )
		return SPARK_STATUS_OK;
	const StageRunnerGpuAllocSpec specs[] = {
		{ (void **)&state->head_certified_fp8_payload, shard_rows * dim },
		{ (void **)&state->head_certified_fp8_scale_f32, shard_rows * (dim / 32u) * sizeof(float) },
		{ (void **)&state->head_certified_fp8_norm_f32, shard_rows * (dim / 32u) * sizeof(float) },
		{ &state->head_certified_scratch, SparkHeadCertifiedFp8ScratchBytes(shard_rows, dim) * scratch_rows },
		{ (void **)&state->head_certified_candidates, SparkHeadCertifiedFp8CandidateBytes(shard_rows) * scratch_rows },
		{ (void **)&state->head_screened_count, sizeof(uint32_t) * scratch_rows }
	};
	if ( StageRunnerGpuAllocList(specs, 6u) == 0 )
	{
		fprintf(stderr, "sparkpipe_stage_runner: certified head buffers for %" PRIu64 " rows do not fit\n",
			shard_rows);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( SparkLmHostLaunchHeadCertifiedFp8Quantize(
			0, state->head_weight, state->head_certified_fp8_payload,
			state->head_certified_fp8_scale_f32, state->head_certified_fp8_norm_f32,
			(uint32_t)shard_rows, (uint32_t)dim) != SPARK_GPU_SUCCESS ||
			SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr, "sparkpipe_stage_runner: certified head quantize failed rows=%" PRIu64 "\n",
			shard_rows);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static uint32_t SrComputeSparseContext(
	const SparkStageRunnerState *state, const SparkStageRunnerDispatch *d, uint32_t rows)
{
	const uint32_t thresh = state->geometry.sparse_context_threshold;
	if ( thresh == 0u || thresh >= state->max_context || d->host_positions == 0 || rows == 0u )
		return state->max_context;
	uint64_t mp = 0u;
	const uint64_t cs = d->chain_steps > 1u ? d->chain_steps : 1u;
	for ( uint32_t r = 0u; r < rows; ++r )
	{
		if ( (uint64_t)d->host_positions[r] + cs > mp )
			mp = (uint64_t)d->host_positions[r] + cs;
		if ( d->tree != 0u && d->host_slots != 0 && (uint64_t)d->host_slots[r] + 1u > mp )
			mp = (uint64_t)d->host_slots[r] + 1u;
	}
	return mp <= thresh ? thresh : state->max_context;
}

static void StageRunnerModelStep(
	const SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerDispatch *d, uint32_t rows, SparkStageRunnerStep *in)
{
	memset(in, 0, sizeof(*in));
	in->hidden_bf16 = state->hidden;
	in->positions = d->positions;
	in->context_length = d->context_length;
	in->sequence_of_row = d->sequence_of_row;
	in->sequence_row_begin = d->sequence_row_begin;
	in->sequence_row_indices = d->sequence_row_indices;
	in->recurrent_index = d->recurrent_index;
	in->route_fault = state->route_fault;
	const uint32_t mask = SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY;
	in->gather_context = ((d->flags & mask) != 0u && d->active_sequence_count == 1u)
		? d->gather_context : 0u;
	in->gather_sequence = in->gather_context != 0u ? d->gather_sequence : 0u;
	in->rows = rows;
	in->sequences = d->active_sequence_count;
	in->commit = (d->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u ? 0u : 1u;
	in->context = SrComputeSparseContext(state, d, rows);
	in->multiprocessors = state->multiprocessors;
	in->last_rows_only = state->head_last_rows;
	in->every_row_hidden = (runner->owns_final_head == 0u || state->tap_final_entry != UINT32_MAX)
		? 1u : 0u;
	in->token_ids = state->token_ids_device;
	in->host_positions = d->host_positions;
	in->host_sequence_of_row = d->host_sequence_of_row;
	in->host_state_target = d->host_state_target;
	in->tree = d->tree;
	in->slots = d->tree != 0u ? d->slots : d->positions;
	in->fork_positions = d->fork_positions;
	in->slot_offsets = d->slot_offsets;
	in->parent_rows = d->parent_rows;
	in->state_loads = d->state_loads;
	in->state_saves = d->state_saves;
	in->host_slots = d->tree != 0u ? d->host_slots : d->host_positions;
	in->host_parent_rows = d->host_parent_rows;
	in->graph_key = state->model_interface->graph_key != 0
		? state->model_interface->graph_key(state->model, in) : 1u;
}

static void StageRunnerFireCompletion(
	const SparkStageRunnerDispatch *dispatch, const uint32_t *tokens, uint32_t rows)
{
	SparkModelDriverCompletion completion;
	if ( dispatch->completion_function == 0 )
		return;
	memset(&completion, 0, sizeof(completion));
	completion.request_id = dispatch->request_id;
	completion.sequence_id = dispatch->sequence_id;
	completion.sequence_position = dispatch->sequence_position;
	completion.accepted_token_count = rows;
	completion.token_count = rows;
	completion.tokens_per_sequence = 1u;
	completion.status = SPARK_STATUS_OK;
	if ( tokens != 0 )
	{
		for ( uint32_t i = 0u; i < rows && i < SPARK_MODEL_DRIVER_COMPLETION_TOKEN_CAPACITY; ++i )
			completion.token_ids[i] = tokens[i];
	}
	dispatch->completion_function(dispatch->completion_context, &completion);
}
