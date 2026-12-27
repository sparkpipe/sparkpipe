#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "stage_serving_rows.h"

static void StageServingDestroy(void *adapter_state);

typedef struct StageServingRecCopyReq {
	SparkDeviceQueue *queue;
	void *buffer;
	uint64_t bytes;
	uint32_t direction;
	uint32_t slot;
} StageServingRecCopyReq;

static SparkStatus StageServingRecurrentCopyImpl(SparkStageServingState *state,
	const StageServingRecCopyReq *req)
{
	if ( state == 0 || (req->queue != 0 && req->queue != SparkStageRunnerQueue(&state->runner)) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( req->direction != SPARK_STAGE_KV_RECURRENT_TO_BUFFER &&
		req->direction != SPARK_STAGE_KV_RECURRENT_FROM_BUFFER )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( req->queue == 0 ) {
		const SparkStatus flushed = StageServingFlushKeep(state, "keep");
		if ( flushed != SPARK_STATUS_OK )
			return flushed;
	}
	const uint32_t to_buf = req->direction == SPARK_STAGE_KV_RECURRENT_TO_BUFFER ? 1u : 0u;
	return SparkStageRunnerRecurrentCopy(&state->runner, to_buf, req->slot, req->buffer, req->bytes, req->queue);
}

#define StageServingRecCopyCb StageServingRecurrentCopy
#define STAGE_SERVING_REC_PARAMS void *ctx, uint32_t dir, uint32_t slot, void *buf, uint64_t bytes, SparkDeviceQueue *q
static SparkStatus StageServingRecCopyCb(STAGE_SERVING_REC_PARAMS);

static SparkStatus StageServingDriverAdmit(void *driver_instance,
	const SparkModelDriverAdmissionRequest *request, SparkModelDriverAdmissionDecision *decision)
{
	return SparkStageKvBindingAdmit(&((SparkStageServingState *)driver_instance)->kv, request, decision);
}

static const SparkModelDriverInterface StageServingDriver = {
	.abi_version = SPARK_MODEL_DRIVER_ABI_VERSION,
	.interface_bytes = (uint32_t)sizeof(SparkModelDriverInterface),
	.admit = StageServingDriverAdmit
};

static SparkStatus StageServingKvPoolHold(void *context, uint32_t hold)
{
	return SparkStageKvBindingHoldPoolGrowth(&((SparkStageServingState *)context)->kv, hold);
}

static SparkStatus StageServingInitKvConfig(SparkStageServingState *state,
	const SparkModelServingAdapterConfiguration *cfg, SparkStageKvConfiguration *kv)
{
	const SparkStageServingModel *model = state->model;
	const SparkModelServingAdapterDescriptor *desc = &StageServingDescriptor;
	const uint32_t own = StageServingOwnPack(state->implementation_flags);
	SparkStatus status;
	*kv = (SparkStageKvConfiguration){
		.module_tag = model->module_tag, .block_token_count = desc->cache_block_token_count,
		.region_count = 1u, .model_id = desc->model_id, .model_revision = desc->model_revision,
		.resident_sequence_capacity = state->runner_config.resident_sequence_capacity,
		.max_sequence_positions = state->runner_config.kv_pages_per_sequence * desc->cache_block_token_count,
		.max_input_row_count = state->max_rows,
		.logical_page_count = cfg->runtime_limits.kv_logical_page_capacity,
		.physical_page_count = cfg->runtime_limits.kv_physical_page_capacity, .pipeline_slot_count = 1u,
		.pool_source = own != 0u ? SPARK_STAGE_KV_POOL_SOURCE_DEVICE : SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD,
		.weightd_socket_path = own == 0u ? state->weightd_socket_path : 0,
		.backing_directory = cfg->kv_backing_directory, .backing_maximum_bytes = cfg->kv_backing_maximum_bytes,
		.snapshot_directory = cfg->kv_snapshot_directory, .ledger_path = cfg->kv_ledger_path,
		.expert_codec = desc->expert_weight_codec, .kv_codec = desc->kv_cache_codec
	};
	model->kv_layout(state->runner_config.tp_rank, state->runner_config.tp_degree, kv);
	if ( kv->region_count != SPARK_STAGE_KV_MAX_REGIONS )
		kv->region_count = 1u;
	kv->regions[0].layer_count = SparkStageRunnerKvLayerCount(&state->runner);
	kv->capacity_request.layer_count = kv->regions[0].layer_count;
	status = SparkStageRunnerPackIdentity(&state->runner, kv->pack_sha256, sizeof(kv->pack_sha256));
	if ( status != SPARK_STATUS_OK ) {
		fprintf(stderr, "%s kv binding refused: the runner reports no pack identity, so the KV layout has none\n",
			model->module_tag);
		SPARK_RETURN(status);
	}
	if ( SparkSha256HexToDigest(desc->artifact_sha256, kv->contract_sha256) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
	kv->recurrent.lane_bytes = SparkStageRunnerRecurrentBytes(&state->runner);
	if ( kv->recurrent.lane_bytes != 0u ) {
		kv->recurrent.copy = StageServingRecCopyCb;
		kv->recurrent.context = state;
		kv->recurrent.checkpoint_token_count = desc->cache_checkpoint_token_count;
		kv->recurrent.memory_bytes = state->state_memory_bytes;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingBindKv(SparkStageServingState *state,
	const SparkModelServingAdapterConfiguration *configuration)
{
	SparkStageKvConfiguration kv;
	SparkStatus status = StageServingInitKvConfig(state, configuration, &kv);
	if ( status != SPARK_STATUS_OK )
		return status;
	kv.driver_symbol = (const void *)&StageServingBindKv;
	status = SparkStageKvBindingInitialize(&state->kv, &kv);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	SparkStageRunnerKv attach = {
		.pool = state->kv.region_base[0], .layer_stride_bytes = state->kv.region_layer_stride_bytes[0],
		.layer_page_bytes = kv.regions[0].layer_page_bytes, .layer_count = kv.regions[0].layer_count,
		.page_table = state->kv.page_table, .page_table_stride = state->kv.pages_per_sequence,
		.pool_page_count = SparkStageKvPagesTotal(&state->kv),
		.sequence_count = state->kv.resident_sequence_capacity, .context_shard = state->kv.context_shard
	};
	if ( kv.region_count > 1u ) {
		attach.second_pool = state->kv.region_base[1];
		attach.second_layer_stride_bytes = state->kv.region_layer_stride_bytes[1];
		attach.second_layer_page_bytes = kv.regions[1].layer_page_bytes;
		attach.second_layer_count = kv.regions[1].layer_count;
	}
	return SparkStageRunnerAttachKv(&state->runner, &attach);
}

static SparkServingCacheAdmission StageServingCacheContext(SparkStageServingState *state,
	SparkModelDriverCacheLane *lanes)
{
	return (SparkServingCacheAdmission){
		.program_id = STAGE_SERVING_PROGRAM_ID, .lane_capacity = SPARK_STAGE_SERVING_MAX_LANES,
		.lanes = lanes, .driver = &StageServingDriver, .driver_instance = state, .adapter_state = state
	};
}

static SparkStatus StageServingPrepareContinuity(void *context)
{
	SparkStageServingContinuity *c = (SparkStageServingContinuity *)context;
	return SparkStageKvBindingContinuity(&c->state->kv, c->state->lane_states, c->rows, c->active,
		c->row_slots, c->row_sequence_ids, c->row_positions,
		c->state->tree_frame != 0u ? c->state->lane_contexts : 0,
		c->bound, c->sequence_ids, c->next_positions);
}

static void StageServingPublishCompletion(void *context, const SparkModelDriverCompletion *completion)
{
	SparkStageServingState *state = (SparkStageServingState *)context;
	state->publish_completion = *completion;
	state->publish_completed = 1u;
}

static void StageServingBuildFrame(const SparkStageServingState *state,
	const SparkModelServingSubmission *s, SparkModelDriverCacheLane *lanes,
	uint32_t lane_count, SparkModelDriverFrame *frame)
{
	*frame = (SparkModelDriverFrame){
		.program_id = STAGE_SERVING_PROGRAM_ID, .request_id = s->request_id, .sequence_id = s->sequence_id,
		.sequence_position = s->sequence_position, .deadline_time_ns = s->deadline_time_ns,
		.active_slot_count = s->active_sequence_count, .new_token_count = s->row_count,
		.tokens_per_sequence = s->tokens_per_sequence, .priority = s->priority,
		.flags = SparkModelServingSubmissionFrameFlags(s),
		.driver_dispatch_slot = SPARK_MODEL_DRIVER_INVALID_DISPATCH_SLOT,
		.execution_stream = state->runner_config.execution_stream, .residency = s->residency,
		.cache_lane_count = lane_count, .cache_lanes = lanes
	};
}

static SparkStatus StageServingAdmitFrame(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, SparkModelDriverFrame *frame)
{
	SparkModelDriverAdmissionRequest request;
	SparkModelDriverAdmissionDecision decision;
	uint32_t lane_count = 0u;
	SparkStatus status = SparkModelServingAdapterBuildDriverCacheLanes(submission,
		state->cache_lanes, SPARK_STAGE_SERVING_MAX_LANES, &lane_count);
	if ( status == SPARK_STATUS_OK && lane_count != submission->active_sequence_count )
		status = SPARK_STATUS_SCHEMA_ERROR;
	if ( status == SPARK_STATUS_OK )
		status = SparkAdmissionRequestFromSubmission(STAGE_SERVING_PROGRAM_ID, submission,
			state->cache_lanes, 0u, &request);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	StageServingBuildFrame(state, submission, state->cache_lanes, lane_count, frame);
	return SparkAdmissionEvaluateAndApply(&StageServingDriver, state, &request, frame, &decision);
}

static void StageServingBufferPlan(SparkStageServingState *state, SparkStageServingBuffer *plan)
{
	const uint64_t r = state->max_rows;
	const uint64_t l = state->runner_config.max_active_sequence_count;
	const uint64_t rb = r * sizeof(uint32_t);
	const uint64_t lb = l * sizeof(uint32_t);
	const uint64_t r1 = (r + 1u) * sizeof(uint32_t);
	const uint64_t sb = (uint64_t)STAGE_SERVING_SMALL_TOTAL_WORDS * sizeof(uint32_t);
	const SparkDeviceSpace H = SPARK_DEVICE_SPACE_HOST_PINNED;
	const SparkDeviceSpace D = SPARK_DEVICE_SPACE_DEVICE_PRIVATE;
	const SparkDeviceSpace P = SPARK_DEVICE_SPACE_HOST_PAGEABLE;
	const SparkStageServingBuffer plans[STAGE_SERVING_BUFFERS] = {
		{ &state->positions_host, H, rb }, { &state->context_host, H, lb }, { &state->state_host, H, rb },
		{ &state->positions_device, D, rb }, { &state->context_device, D, lb }, { &state->state_device, D, rb },
		{ &state->runs_host, H, r1 }, { &state->runs_device, D, r1 },
		{ &state->seqslot_host, H, rb }, { &state->target_host, P, rb },
		{ &state->seqslot_device, D, rb }, { &state->order_host, H, rb }, { &state->order_device, D, rb },
		{ &state->slots_host, H, rb }, { &state->slots_device, D, rb },
		{ &state->fork_host, H, rb }, { &state->fork_device, D, rb },
		{ &state->offset_host, H, rb }, { &state->offset_device, D, rb },
		{ &state->parent_host, H, rb }, { &state->parent_device, D, rb },
		{ &state->loads_host, H, rb }, { &state->loads_device, D, rb },
		{ &state->saves_host, H, rb }, { &state->saves_device, D, rb },
		{ &state->small_meta_host, H, sb }, { &state->small_meta_device, D, sb },
		{ &state->output_tokens, H, rb }, { &state->output_scores, D, rb },
		{ &state->tokens_host, H, (uint64_t)SPARK_STAGE_SERVING_MAX_ROWS * sizeof(uint32_t) }
	};
	memcpy(plan, plans, sizeof(plans));
}

static SparkStatus StageServingAllocate(SparkStageServingState *state)
{
	SparkStageServingBuffer plan[STAGE_SERVING_BUFFERS];
	SparkStatus status = SparkDeviceInitialize(0);
	if ( status == SPARK_STATUS_DUPLICATE )
		status = SPARK_STATUS_OK;
	StageServingBufferPlan(state, plan);
	for ( uint32_t index = 0u; status == SPARK_STATUS_OK && index < STAGE_SERVING_BUFFERS; ++index )
		status = SparkDeviceAllocate(plan[index].buffer, plan[index].space,
			plan[index].bytes, state->model->module_tag);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr, "%s adapter: device %s failed: %s\n", state->model->module_tag,
			SparkDeviceLastError()->operation, SparkDeviceLastError()->text);
	return status;
}

static SparkStatus StageServingCheckRowCaps(SparkStageServingState *state)
{
	const SparkStageServingModel *model = state->model;
	const uint32_t seqs = state->runner_config.max_active_sequence_count;
	const uint32_t vrows = StageServingDescriptor.max_verify_row_count;
	const uint32_t min_v = vrows < state->max_rows ? vrows : state->max_rows;
	state->max_rows = state->runner_config.max_input_row_count;
	if ( state->max_rows == 0u || state->max_rows > StageServingDescriptor.max_input_row_count ||
		seqs == 0u || seqs > StageServingDescriptor.max_active_sequence_count )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->max_shared_rows = state->runner_config.max_shared_row_count;
	if ( state->max_shared_rows == 0u || state->max_shared_rows > state->max_rows ||
		state->max_shared_rows < seqs || state->max_shared_rows < (vrows < state->max_rows ? vrows : min_v) ) {
		fprintf(stderr, "%s adapter: max_shared_rows %u must cover the sequences (%u) and "
			"verify rows (%u) and stay within max_rows %u\n",
			model->module_tag, state->max_shared_rows, seqs, vrows, state->max_rows);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	state->runner_config.head_row_capacity = seqs > vrows ? seqs : vrows;
	if ( state->runner_config.head_row_capacity > state->max_rows )
		state->runner_config.head_row_capacity = state->max_rows;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingInitialize(const SparkModelServingAdapterConfiguration *configuration,
	void **adapter_state)
{
	const SparkStageServingModel *model = StageServingBoundModel;
	SparkStageServingState *state;
	SparkStatus status;
	if ( configuration == 0 || adapter_state == 0 || model == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	state = (SparkStageServingState *)stage_serving_alloc_zero(1u, sizeof(*state));
	if ( state == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->model = model;
	state->implementation_flags = SparkStageRunnerImplementationFlags();
	state->tap_socket = -1;
	SparkStageModuleAtomicStateArrayInitialize(state->lane_states, SPARK_STAGE_SERVING_MAX_LANES);
	atomic_init(&state->reset_generation, 0u);
	status = StageServingLoadConfiguration(state, configuration);
	if ( status == SPARK_STATUS_OK )
		status = StageServingCheckRowCaps(state);
	if ( status != SPARK_STATUS_OK ) {
		StageServingDestroy(state);
		return status;
	}
	state->runner_config.output_vocabulary = configuration->runtime_limits.output_vocabulary;
	fprintf(stderr, "%s adapter: rows=%u shared_rows=%u head_rows=%u\n",
		model->module_tag, state->max_rows, state->max_shared_rows, state->runner_config.head_row_capacity);
	state->completion_function = configuration->completion_function;
	state->completion_context = configuration->completion_context;
	state->runner_config.kv_pool_hold = StageServingKvPoolHold;
	state->runner_config.kv_pool_context = state;
	status = StageServingAllocate(state);
	if ( status == SPARK_STATUS_OK )
		status = SparkStageRunnerInitialize(&state->runner, &state->runner_config, model->runner_model());
	if ( status == SPARK_STATUS_OK && model->tree_slot_grain != 0u &&
		model->tree_slot_grain != SparkStageRunnerTreeSlotGrain(&state->runner) ) {
		fprintf(stderr, "%s: the model's tree slot grain %u is not the runner's %u\n",
			model->module_tag, model->tree_slot_grain, SparkStageRunnerTreeSlotGrain(&state->runner));
		status = SPARK_STATUS_INVALID_ARGUMENT;
	}
	if ( status == SPARK_STATUS_OK )
		status = StageServingCheckOwnPack(state);
	if ( status == SPARK_STATUS_OK )
		status = StageServingOpenTaps(state);
	if ( status == SPARK_STATUS_OK )
		status = StageServingBindKv(state, configuration);
	if ( status != SPARK_STATUS_OK ) {
		StageServingDestroy(state);
		return status;
	}
	*adapter_state = state;
	return SPARK_STATUS_OK;
}

static void StageServingStopTapThread(SparkStageServingState *state)
{
	if ( state->tap_thread_live == 0u )
		return;
	pthread_mutex_lock(&state->tap_lock);
	state->tap_thread_stop = 1u;
	pthread_cond_signal(&state->tap_cond);
	pthread_mutex_unlock(&state->tap_lock);
	(void)pthread_join(state->tap_thread, 0);
	pthread_cond_destroy(&state->tap_cond);
	pthread_mutex_destroy(&state->tap_lock);
	state->tap_thread_live = 0u;
}

static void StageServingDestroy(void *adapter_state)
{
	SparkStageServingState *state = (SparkStageServingState *)adapter_state;
	SparkStageServingBuffer plan[STAGE_SERVING_BUFFERS];
	if ( state == 0 )
		return;
	if ( state->keep_pending != 0u && SparkStageRunnerQueue(&state->runner) != 0 )
		(void)StageServingFlushKeep(state, "destroy keep");
	SparkStageKvBindingDestroy(&state->kv);
	StageServingTapClose(state);
	StageServingStopTapThread(state);
	stage_serving_free_ptr(state->tap_buffer);
	stage_serving_free_ptr(state->tap_async_buf);
	stage_serving_free_ptr(state->tap_file);
	stage_serving_free_ptr(state->tap_stream);
	SparkStageRunnerDestroy(&state->runner);
	if ( state->lane_client != 0 ) {
		(void)SparkWeightdClientClose(state->lane_client);
		state->lane_client = 0;
	}
	StageServingBufferPlan(state, plan);
	for ( uint32_t index = 0u; index < STAGE_SERVING_BUFFERS; ++index ) {
		if ( plan[index].buffer->handle != 0u )
			(void)SparkDeviceFree(plan[index].buffer);
	}
	stage_serving_free_ptr(state->pack_path);
	stage_serving_free_ptr(state->stray_working_set_path);
	stage_serving_free_ptr(state->weightd_socket_path);
	stage_serving_free_ptr(state->streamed_partner_pack);
	stage_serving_free_ptr(state->streamed_fabric_device);
	stage_serving_free_ptr(state->streamed_pair_device);
	stage_serving_free_ptr(state);
}

static SparkStatus StageServingPublishNonRow(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, SparkModelDriverFrame *frame, const uint32_t *slots)
{
	const uint64_t publish_started = SparkMonotonicNs();
	SparkStatus status = StageServingFlushKeep(state, "publish keep");
	if ( status != SPARK_STATUS_OK )
		return status;
	frame->completion_function = StageServingPublishCompletion;
	frame->completion_context = state;
	state->publish_completed = 0u;
	status = SparkStageKvBindingPublishFrame(&state->kv, frame, state->lane_states);
	if ( status == SPARK_STATUS_OK && state->publish_completed == 0u )
		status = SPARK_STATUS_INTERNAL_ERROR;
	if ( status == SPARK_STATUS_OK && state->publish_completion.status != SPARK_STATUS_OK )
		status = state->publish_completion.status;
	if ( status == SPARK_STATUS_OK )
		status = StageServingResetUnbound(state, submission, slots);
	if ( status == SPARK_STATUS_OK )
		StageServingPublishHost(state, SparkMonotonicNs() - publish_started,
			submission->active_sequence_count);
	return status;
}

static SparkStatus StageServingSubmitNonRow(SparkStageServingState *state,
	const SparkModelServingSubmission *submission)
{
	SparkModelServingCompletion completion;
	SparkModelDriverFrame frame;
	uint32_t slots[SPARK_STAGE_SERVING_MAX_LANES];
	SparkStatus status = StageServingReleaseSlots(state, submission, slots);
	if ( status == SPARK_STATUS_OK )
		status = StageServingAdmitFrame(state, submission, &frame);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH ) {
		status = StageServingPublishNonRow(state, submission, &frame, slots);
	} else {
		status = StageServingFlushKeep(state, "release keep");
		if ( status == SPARK_STATUS_OK )
			status = SparkStageRunnerResetSlots(&state->runner, slots, submission->active_sequence_count);
	}
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( state->completion_function != 0 ) {
		StageServingCompletionHeader(submission, 0u, &completion);
		state->completion_function(state->completion_context, &completion);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingCopyInputs(SparkStageServingState *state, SparkDeviceQueue *queue,
	uint32_t rows, uint32_t active)
{
	if ( state->small_frame != 0u ) {
		const SparkDeviceRange destination = { &state->small_meta_device, 0u };
		const SparkDeviceRange source = { &state->small_meta_host, 0u };
		const uint64_t words = state->tree_frame != 0u
			? STAGE_SERVING_SMALL_TOTAL_WORDS : STAGE_SERVING_SMALL_BASE_WORDS;
		if ( SparkDeviceCopy(queue, destination, source, words * sizeof(uint32_t)) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return SPARK_STATUS_OK;
	}
	const uint64_t row_bytes = (uint64_t)rows * sizeof(uint32_t);
	const uint64_t lane_bytes = (uint64_t)active * sizeof(uint32_t);
	const uint64_t ctx_bytes = (uint64_t)state->runner_config.max_active_sequence_count * sizeof(uint32_t);
	const StageServingInputCopy inputs[] = {
		{ &state->positions_device, &state->positions_host, row_bytes },
		{ &state->context_device, &state->context_host, ctx_bytes },
		{ &state->state_device, &state->state_host, row_bytes },
		{ &state->runs_device, &state->runs_host, lane_bytes + sizeof(uint32_t) },
		{ &state->seqslot_device, &state->seqslot_host, lane_bytes },
		{ &state->order_device, &state->order_host, row_bytes },
		{ &state->slots_device, &state->slots_host, row_bytes },
		{ &state->fork_device, &state->fork_host, row_bytes },
		{ &state->offset_device, &state->offset_host, row_bytes },
		{ &state->parent_device, &state->parent_host, row_bytes },
		{ &state->loads_device, &state->loads_host, row_bytes },
		{ &state->saves_device, &state->saves_host, row_bytes },
	};
	const uint32_t count = state->tree_frame != 0u ? 12u : 6u;
	for ( uint32_t index = 0u; index < count; ++index ) {
		const SparkDeviceRange destination = { inputs[index].device, 0u };
		const SparkDeviceRange source = { inputs[index].host, 0u };
		if ( SparkDeviceCopy(queue, destination, source, inputs[index].bytes) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingReadTokens(SparkStageServingState *state, SparkDeviceQueue *queue,
	uint32_t rows, uint32_t steps, uint32_t *copied_async_out)
{
	const SparkDeviceRange tokens = { &state->tokens_host, 0u };
	const SparkDeviceRange output = { &state->output_tokens, 0u };
	const uint64_t bytes = (uint64_t)rows * steps * sizeof(uint32_t);
	*copied_async_out = 0u;
	if ( bytes > state->tokens_host.bytes )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( StageServingOwnPack(state->implementation_flags) == 0u && state->output_tokens.host != 0 ) {
		memcpy(state->tokens_host.host, state->output_tokens.host, (size_t)bytes);
		return SPARK_STATUS_OK;
	}
	if ( SparkDeviceCopy(queue, tokens, output, bytes) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	*copied_async_out = 1u;
	return SPARK_STATUS_OK;
}

static void StageServingVerifyKept(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t active, uint32_t *kept)
{
	const uint32_t *runs = StageServingRunsHost(state);
	const uint32_t *order = StageServingOrderHost(state);
	if ( state->tree_frame != 0u ) {
		kept[0] = SparkSpeculationTreeResolvePath(submission->row_parent_rows, submission->token_ids,
			StageServingWords(&state->tokens_host), submission->row_count, state->path_rows);
		state->path_begin[0] = 0u;
		state->path_begin[1] = kept[0];
		return;
	}
	for ( uint32_t s = 0u; s < active; ++s )
		kept[s] = SparkModelServingVerifyKeptRows(runs, order,
			StageServingWords(&state->tokens_host), submission->token_ids, s);
}

static SparkStatus StageServingResetFresh(SparkStageServingState *state, const uint32_t *slots,
	const uint8_t *bound, uint32_t active)
{
	uint32_t fresh[SPARK_STAGE_SERVING_MAX_LANES];
	uint32_t count = 0u;
	for ( uint32_t lane = 0u; lane < active; ++lane ) {
		if ( bound[lane] == 0u )
			fresh[count++] = slots[lane];
	}
	return count != 0u ? SparkStageRunnerResetSlots(&state->runner, fresh, count) : SPARK_STATUS_OK;
}

static uint32_t StageServingFrameNeedsCapture(const SparkStageServingState *state,
	const SparkModelDriverFrame *frame, uint32_t dispatch_flags)
{
	if ( (dispatch_flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) != 0u )
		return 0u;
	if ( SparkStageRunnerRecurrentBytes(&state->runner) == 0u )
		return 0u;
	for ( uint32_t lane = 0u; lane < frame->cache_lane_count; ++lane ) {
		if ( (frame->cache_lanes[lane].flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH) != 0u )
			return 1u;
	}
	return 0u;
}

static SparkStatus StageServingPostDispatch(SparkStageServingState *state,
	const SparkModelDriverFrame *frame, const SparkStageRunnerDispatch *dispatch,
	uint32_t active, SparkDeviceQueue *queue)
{
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t read_async = 0u;
	const uint32_t needs_capture = StageServingFrameNeedsCapture(state, frame, dispatch->flags);
	if ( (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) != 0u && state->saves_held == 0u ) {
		status = SparkStageKvBindingHoldSaves(&state->kv, 1u);
		state->saves_held = status == SPARK_STATUS_OK ? 1u : 0u;
	}
	if ( status == SPARK_STATUS_OK && needs_capture != 0u )
		status = SparkStageKvBindingRecurrentCapture(&state->kv, state->row_slots, active, queue);
	if ( status == SPARK_STATUS_OK && state->runner.owns_final_head != 0u )
		status = StageServingReadTokens(state, queue, dispatch->row_count, dispatch->chain_steps, &read_async);
	if ( status == SPARK_STATUS_OK && (read_async != 0u || needs_capture != 0u) )
		status = StageServingDeviceWait(state, queue, "step");
	if ( status == SPARK_STATUS_OK )
		status = SparkStageRunnerCheck(&state->runner);
	return status;
}

static SparkStatus StageServingRunVerifyKeep(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, uint32_t active, uint32_t *kept, uint64_t *keep_ns)
{
	const uint64_t keep_started = SparkMonotonicNs();
	SparkStatus status;
	StageServingVerifyKept(state, submission, active, kept);
	if ( state->tree_frame != 0u && kept[0] == 0u ) {
		status = SPARK_STATUS_VALIDATION_FAILED;
	} else if ( state->tree_frame != 0u ) {
		status = SparkStageRunnerKeepPath(&state->runner, state->path_rows, state->path_begin, kept, active);
	} else {
		status = SparkStageRunnerKeepRows(&state->runner, kept, active);
	}
	if ( status == SPARK_STATUS_OK )
		state->keep_pending = 1u;
	*keep_ns = SparkMonotonicNs() - keep_started;
	return status;
}

static void StageServingReconnectTap(SparkStageServingState *state)
{
	if ( state->tap_stream == 0 || state->tap_socket >= 0 || state->tap_count == 0u )
		return;
	if ( state->runner_config.tp_rank == state->tap_rank && SparkMonotonicNs() >= state->tap_retry_ns )
		(void)StageServingTapStreamConnect(state, STAGE_SERVING_TAP_RECONNECT_MS);
}

static void StageServingTapEmit(SparkStageServingState *state, const StageServingTapView *v)
{
	StageServingTapEmitView(state, v);
}

static SparkStatus StageServingPrecheckRow(SparkStageServingState *state,
	const SparkModelServingSubmission *submission, SparkModelDriverFrame *frame,
	uint32_t *active, uint32_t *steps)
{
	const uint32_t bad_lane = SparkModelServingVerifyPublishLane(submission);
	SparkStatus status;
	if ( bad_lane != UINT32_MAX ) {
		fprintf(stderr, "%s adapter: submit refused: lane %u of a verify frame publishes cache blocks, "
			"and its recurrent state would be captured before keep_rows\n",
			state->model->module_tag, bad_lane);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( state->streamed_failed != 0u ) {
		fprintf(stderr, "%s adapter: submit refused: a streamed prefill failed and left published blocks "
			"without KV; restart the lane with its KV wiped\n", state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	status = StageServingGroupRows(state, submission, submission->row_count, active);
	if ( status == SPARK_STATUS_OK )
		status = StageServingAdmitFrame(state, submission, frame);
	if ( status == SPARK_STATUS_OK )
		status = StageServingChainSteps(state, submission, frame, *active, steps);
	return status;
}

static SparkStatus StageServingPrepareQueue(SparkStageServingState *state, SparkDeviceQueue *queue,
	const uint8_t *bound, uint32_t active)
{
	SparkStatus status = SparkStageKvBindingFenceExecution(&state->kv, queue);
	if ( status == SPARK_STATUS_OK )
		status = StageServingResetFresh(state, state->row_slots, bound, active);
	if ( status == SPARK_STATUS_OK )
		status = SparkStageKvBindingRecurrentRestore(&state->kv, state->row_slots, active, queue);
	if ( status == SPARK_STATUS_OK )
		status = SparkStageKvBindingUploadPageTables(&state->kv, state->row_slots, active, queue);
	return status;
}

typedef struct StageServingStepRun {
	const SparkModelServingSubmission *submission;
	SparkModelDriverFrame frame;
	SparkStageRunnerDispatch dispatch;
	SparkSamplingLogprob dist_lp[SPARK_STAGE_SERVING_MAX_LANES * SPARK_SAMPLING_MAX_LOGPROBS];
	uint8_t bound[SPARK_STAGE_SERVING_MAX_LANES];
	uint64_t sequence_ids[SPARK_STAGE_SERVING_MAX_LANES];
	uint64_t next_positions[SPARK_STAGE_SERVING_MAX_LANES];
	uint64_t marks[6];
	uint64_t keep_ns;
	uint32_t kept[SPARK_STAGE_SERVING_MAX_LANES];
	uint32_t rows;
	uint32_t active;
	uint32_t dist_count;
	uint32_t lp_stride;
	uint32_t steps;
	uint32_t verify;
} StageServingStepRun;

static SparkStatus StageServingClaimStep(SparkStageServingState *state, StageServingStepRun *run)
{
	SparkStageServingContinuity cont = {
		state, run->rows, run->active, state->row_slots, state->row_sequence_ids,
		state->row_positions, run->bound, run->sequence_ids, run->next_positions
	};
	SparkStatus status = SparkStageModuleIndexSetClaimAndPrepare(state->lane_states,
		SPARK_STAGE_SERVING_MAX_LANES, state->row_slots, run->active, StageServingPrepareContinuity, &cont);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = SparkStageKvBindingClaim(&state->kv, &run->frame, run->active, state->row_slots,
		state->row_sequence_ids, state->row_positions, run->next_positions);
	if ( status != SPARK_STATUS_OK )
		SparkStageModuleIndexSetRelease(state->lane_states,
			SPARK_STAGE_SERVING_MAX_LANES, state->row_slots, run->active);
	return status;
}

static SparkStatus StageServingExecStep(SparkStageServingState *state, StageServingStepRun *run,
	SparkDeviceQueue *queue)
{
	StageServingBuildDispatch(state, run->submission, run->active, run->steps, &run->dispatch);
	run->dispatch.distribution_count = run->dist_count;
	run->dispatch.distribution_rows = state->distribution_rows;
	run->dispatch.distribution_positions = state->distribution_positions;
	run->dispatch.distribution_rules = state->distribution_rules;
	run->dispatch.distribution_logprobs = run->lp_stride != 0u ? run->dist_lp : 0;
	run->marks[1] = SparkMonotonicNs();
	SparkStatus status = SparkStageRunnerSubmit(&state->runner, &run->dispatch);
	if ( status == SPARK_STATUS_OK && (run->dispatch.flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) == 0u )
		state->keep_pending = 0u;
	run->marks[2] = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK )
		status = StageServingPostDispatch(state, &run->frame, &run->dispatch, run->active, queue);
	run->marks[3] = run->marks[2];
	run->marks[4] = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK && run->verify != 0u )
		status = StageServingRunVerifyKeep(state, run->submission, run->active, run->kept, &run->keep_ns);
	for ( uint32_t lane = 0u; status == SPARK_STATUS_OK && lane < run->active; ++lane )
		run->next_positions[lane] = run->verify != 0u
			? state->row_positions[lane] + run->kept[lane]
			: run->next_positions[lane] + run->steps - 1u;
	return status;
}

static SparkStatus StageServingFinishStep(SparkStageServingState *state, StageServingStepRun *run,
	SparkStatus status)
{
	if ( status == SPARK_STATUS_BUSY )
		status = SPARK_STATUS_IO_ERROR;
	const StageServingFinishArgs fin_args = {
		run->active, state->row_slots, run->bound, run->sequence_ids,
		run->next_positions, run->steps - 1u, run->verify, status
	};
	SparkStatus finished = StageServingFinish(state, &fin_args);
	if ( finished == SPARK_STATUS_BUSY )
		finished = SPARK_STATUS_IO_ERROR;
	StageServingReleaseDeferredSaves(state, run->dispatch.flags, status, finished);
	run->marks[5] = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK )
		StageServingRecordTimings(state, run->submission, run->marks, run->keep_ns, run->steps);
	SparkStageModuleIndexSetRelease(state->lane_states, SPARK_STAGE_SERVING_MAX_LANES,
		state->row_slots, run->active);
	if ( status != SPARK_STATUS_OK || finished != SPARK_STATUS_OK )
		return status != SPARK_STATUS_OK ? status : finished;
	if ( state->completion_function == 0 )
		return SPARK_STATUS_OK;
	const StageServingCompleteArgs comp = {
		run->submission, run->rows, run->active, run->steps,
		run->verify != 0u ? run->kept : 0, run->dist_count, run->dist_lp, run->lp_stride, run->marks[0]
	};
	return StageServingComplete(state, &comp);
}

static uint32_t StageServingCanEmitTap(const SparkStageServingState *state, SparkStatus status)
{
	if ( status != SPARK_STATUS_OK )
		return 0u;
	return StageServingTapOpen(state) != 0u && state->tap_full == 0u ? 1u : 0u;
}

static SparkStatus StageServingSubmit(void *adapter_state, const SparkModelServingSubmission *submission)
{
	SparkStageServingState *state = (SparkStageServingState *)adapter_state;
	StageServingStepRun run = { .submission = submission, .steps = 1u };
	SparkStatus status;
	SparkDeviceQueue *queue;
	run.marks[0] = SparkMonotonicNs();
	status = StageServingValidateSubmission(state, submission);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkModelServingWorkKindUsesRows(submission->work_kind) == 0u )
		return StageServingSubmitNonRow(state, submission);
	run.verify = (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u ? 1u : 0u;
	run.rows = submission->row_count;
	queue = SparkStageRunnerQueue(&state->runner);
	status = StageServingPrecheckRow(state, submission, &run.frame, &run.active, &run.steps);
	if ( status == SPARK_STATUS_OK )
		status = StageServingBuildDistributions(state, submission, run.active, &run.dist_count, &run.lp_stride);
	if ( status != SPARK_STATUS_OK )
		return status;
	StageServingContinuityRows(state, submission, run.rows, run.active);
	status = StageServingClaimStep(state, &run);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = StageServingPrepareQueue(state, queue, run.bound, run.active);
	if ( status == SPARK_STATUS_OK )
		status = StageServingCopyInputs(state, queue, run.rows, run.active);
	if ( status == SPARK_STATUS_OK )
		status = StageServingExecStep(state, &run, queue);
	if ( status == SPARK_STATUS_OK )
		StageServingReconnectTap(state);
	const StageServingTapView tap_view = {
		submission, run.rows, run.active, run.steps, run.verify != 0u ? run.kept : 0
	};
	const uint32_t tap_ready = StageServingCanEmitTap(state, status);
	if ( tap_ready != 0u && (run.dispatch.flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) == 0u )
		StageServingTapEmit(state, &tap_view);
	return StageServingFinishStep(state, &run, status);
}

static SparkStatus StageServingPrefetch(void *adapter_state,
	const SparkModelServingSubmission *submissions, uint32_t submission_count)
{
	SparkStageServingState *state = (SparkStageServingState *)adapter_state;
	if ( state == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkServingCacheAdmission cache = StageServingCacheContext(state, state->prefetch_lanes);
	cache.validate = StageServingValidateSubmission;
	return SparkServingCacheAdmissionRun(&cache, submissions, submission_count,
		SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
}

static SparkStatus StageServingCacheHint(void *adapter_state,
	const SparkModelServingCacheIdentity *identity, uint32_t token_count)
{
	SparkStageServingState *state = (SparkStageServingState *)adapter_state;
	if ( state == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkServingCacheAdmission cache = StageServingCacheContext(state, state->prefetch_lanes);
	return SparkServingCacheHintRun(&cache, identity, token_count);
}

static SparkStatus StageServingCacheProbe(void *adapter_state,
	const SparkModelServingCacheIdentity *identity, uint32_t token_count,
	SparkModelServingCacheProbe *probe)
{
	SparkStageServingState *state = (SparkStageServingState *)adapter_state;
	SparkModelDriverCacheProbe found;
	SparkStatus status;
	if ( state == 0 || probe == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkServingCacheAdmission cache = StageServingCacheContext(state, state->prefetch_lanes);
	status = SparkServingCacheProbeRun(&cache, identity, token_count, &found);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	probe->held_token_count = found.held_token_count;
	probe->resident_token_count = found.resident_token_count;
	probe->saved_token_count = found.saved_token_count;
	probe->state_token_count = found.state_token_count;
	probe->read_token_count = found.read_token_count;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingResolvePrefetch(void *adapter_state,
	const SparkModelServingSubmission *submission, uint32_t resolution)
{
	SparkStageServingState *state = (SparkStageServingState *)adapter_state;
	if ( state == 0 || (resolution != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT &&
		resolution != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkServingCacheAdmission cache = StageServingCacheContext(state, state->prefetch_lanes);
	cache.validate = StageServingValidateSubmission;
	const uint32_t flag = resolution == SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT
		? SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT : SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT;
	return SparkServingCacheAdmissionRun(&cache, submission, 1u, flag);
}

static SparkStatus StageServingProgress(void *s, uint32_t n)
{
	(void)s;
	(void)n;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingQuiesce(void *s, uint64_t d)
{
	(void)s;
	(void)d;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingSnapshot(void *adapter_state, SparkModelServingAdapterSnapshot *snapshot)
{
	SparkStageServingState *state = (SparkStageServingState *)adapter_state;
	SparkStageRunnerStats stats;
	if ( state == 0 || snapshot == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t block = StageServingDescriptor.cache_block_token_count;
	SparkStageRunnerGetStats(&state->runner, &stats);
	const uint32_t fatal = stats.lane_fatal != 0u || state->streamed_failed != 0u ||
		SparkDeviceFaulted() != 0u ? 1u : 0u;
	*snapshot = (SparkModelServingAdapterSnapshot){
		.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION,
		.descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_SNAPSHOT_BYTES,
		.available_submission_count = state->max_rows, .submitted_count = stats.submitted_count,
		.completed_count = stats.completed_count,
		.resident_sequence_count = SparkStageKvBindingResidentCount(&state->kv),
		.kv_token_capacity = (uint64_t)state->kv.logical_page_count * block,
		.max_sequence_positions = state->runner_config.kv_pages_per_sequence * block,
		.degraded_flags = fatal != 0u ? SPARK_MODEL_DRIVER_DEGRADED_LANE_FATAL : 0u
	};
	SparkStageKvBindingKvStoreCounters(&state->kv, &snapshot->kv_store);
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingReset(void *adapter_state, uint64_t control_generation)
{
	SparkStageServingState *state = (SparkStageServingState *)adapter_state;
	uint32_t slots[SPARK_STAGE_SERVING_MAX_LANES];
	uint32_t count;
	SparkStatus status;
	if ( state == 0 || state->kv.resident_sequence_capacity > SPARK_STAGE_SERVING_MAX_LANES )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( state->streamed_failed != 0u ) {
		fprintf(stderr, "%s reset refused: a streamed prefill failed and left published blocks without KV; "
			"a reset cannot clear them, so the lane exits and must restart with its KV wiped\n",
			state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( SparkStageKvBindingResetIsNew(&state->kv, control_generation) == 0u )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	count = state->kv.resident_sequence_capacity;
	for ( uint32_t slot = 0u; slot < count; ++slot )
		slots[slot] = slot;
	status = SparkStageModuleIndexSetClaim(state->lane_states, SPARK_STAGE_SERVING_MAX_LANES, slots, count);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	if ( StageServingDeviceWait(state, SparkStageRunnerQueue(&state->runner), "reset") != SPARK_STATUS_OK ||
		(state->kv.copy_queue != 0 &&
		StageServingDeviceWait(state, state->kv.copy_queue, "reset copy") != SPARK_STATUS_OK) ) {
		fprintf(stderr, "%s reset: execution stream failed; lanes stay claimed\n", state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	state->keep_pending = 0u;
	status = SparkStageRunnerResetSlots(&state->runner, slots, count);
	if ( status == SPARK_STATUS_OK )
		status = SparkStageKvBindingReset(&state->kv, control_generation);
	if ( status == SPARK_STATUS_OK )
		atomic_store_explicit(&state->reset_generation, control_generation, memory_order_release);
	SparkStageModuleIndexSetRelease(state->lane_states, SPARK_STAGE_SERVING_MAX_LANES, slots, count);
	SPARK_RETURN(status);
}

static SparkModelServingAdapterInterface StageServingInterface = {
	.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION,
	.interface_bytes = SPARK_MODEL_SERVING_ADAPTER_INTERFACE_BYTES,
	.initialize = StageServingInitialize, .destroy = StageServingDestroy,
	.validate_submission = StageServingValidateSubmission, .submit = StageServingSubmit,
	.prefetch = StageServingPrefetch, .cache_hint = StageServingCacheHint,
	.cache_probe = StageServingCacheProbe, .resolve_prefetch = StageServingResolvePrefetch,
	.progress = StageServingProgress, .quiesce = StageServingQuiesce,
	.snapshot = StageServingSnapshot, .reset = StageServingReset
};

static uint32_t StageServingModelValid(const SparkStageServingModel *m)
{
	if ( m == 0 || m->adapter_id == 0 || m->model_id == 0 || m->model_revision == 0 )
		return 0u;
	if ( m->program == 0 || m->contract_sha256 == 0 || m->module_tag == 0 )
		return 0u;
	if ( m->runner_model == 0 || m->kv_layout == 0 || m->collective_sequences == 0 )
		return 0u;
	if ( m->tp_degree == 0u || m->tp_degree > SPARK_MODEL_SERVING_ADAPTER_MAX_STAGE_COUNT )
		return 0u;
	if ( m->layer_count == 0u || m->hidden == 0u || m->cache_block_token_count == 0u )
		return 0u;
	if ( m->max_rows == 0u || m->max_rows > SPARK_STAGE_SERVING_MAX_ROWS || m->verify_rows > m->max_rows )
		return 0u;
	return m->speculative_tokens < SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE ? 1u : 0u;
}

static void StageServingDescribe(const SparkStageServingModel *m, SparkModelServingAdapterDescriptor *d)
{
	uint32_t caps = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING_TRUNCATION |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS;
	if ( m->speculative_tokens != 0u )
		caps |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATION;
	if ( m->verify_rows != 0u )
		caps |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY;
	if ( m->tree_slot_grain != 0u )
		caps |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY;
	*d = (SparkModelServingAdapterDescriptor){
		.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION,
		.descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_BYTES,
		.adapter_id = m->adapter_id, .model_id = m->model_id, .model_revision = m->model_revision,
		.driver_program_name = m->program, .artifact_sha256 = m->contract_sha256,
		.capability_flags = caps, .stage_count = m->tp_degree, .layer_count = m->layer_count,
		.boundary_format = SPARK_MODEL_SERVING_BOUNDARY_FORMAT_BF16,
		.boundary_element_count = m->hidden, .boundary_element_bytes = 2u,
		.linear_weight_codec = m->linear_weight_codec, .expert_weight_codec = m->expert_weight_codec,
		.kv_cache_codec = SPARK_WEIGHT_CODEC_BF16, .max_inflight_submission_count = 16u,
		.max_active_sequence_count = SPARK_STAGE_SERVING_MAX_LANES, .max_input_row_count = m->max_rows,
		.max_resident_sequence_count = SPARK_STAGE_SERVING_MAX_LANES,
		.max_output_token_count = SPARK_STAGE_SERVING_MAX_LANES * SPARK_STAGE_SERVING_CHAIN_TOKENS,
		.max_speculative_token_count = m->speculative_tokens, .minimum_efficient_submission_row_count = 1u,
		.cache_block_token_count = m->cache_block_token_count,
		.cache_checkpoint_token_count = m->cache_checkpoint_token_count,
		.max_verify_row_count = m->verify_rows, .tree_slot_grain = m->tree_slot_grain
	};
	for ( uint32_t stage = 0u; stage < m->tp_degree; ++stage )
		d->stage_layer_counts[stage] = m->layer_count;
}

const SparkModelServingAdapterDescriptor *SparkStageServingDescriptor(void)
{
	return StageServingBoundModel != 0 ? &StageServingDescriptor : 0;
}

const SparkModelServingAdapterInterface *SparkStageServingAdapterInterface(const SparkStageServingModel *model)
{
	if ( StageServingModelValid(model) == 0u || (StageServingBoundModel != 0 && StageServingBoundModel != model) )
		return 0;
	StageServingBoundModel = model;
	StageServingDescribe(model, &StageServingDescriptor);
	StageServingInterface.descriptor = &StageServingDescriptor;
	return &StageServingInterface;
}

static SparkStatus StageServingRecCopyCb(STAGE_SERVING_REC_PARAMS)
{
	const StageServingRecCopyReq req = { q, buf, bytes, dir, slot };
	return StageServingRecurrentCopyImpl((SparkStageServingState *)ctx, &req);
}
