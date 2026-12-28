#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "stage_serving_rows.h"

static void StageServingDestroy(void *adapter_state);

#define STAGE_SERVING_REC_PARAMS void *ctx, uint32_t dir, uint32_t slot, void *buf, uint64_t bytes, SparkDeviceQueue *q
static SparkStatus StageServingRecurrentCopy(STAGE_SERVING_REC_PARAMS)
{
	SparkStageServingState *s = ctx;
	if (!s || (q && q != SparkStageRunnerQueue(&s->runner)))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (dir != SPARK_STAGE_KV_RECURRENT_TO_BUFFER && dir != SPARK_STAGE_KV_RECURRENT_FROM_BUFFER)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!q) {
		SparkStatus fl = StageServingFlushKeep(s, "keep");
		if (fl)
			return fl;
	}
	uint32_t to_buf = dir == SPARK_STAGE_KV_RECURRENT_TO_BUFFER ? 1u : 0u;
	return SparkStageRunnerRecurrentCopy(&s->runner, to_buf, slot, buf, bytes, q);
}

static SparkStatus StageServingDriverAdmit(void *inst,
	const SparkModelDriverAdmissionRequest *req, SparkModelDriverAdmissionDecision *dec)
{
	return SparkStageKvBindingAdmit(&((SparkStageServingState *)inst)->kv, req, dec);
}

static const SparkModelDriverInterface StageServingDriver = {
	.abi_version = SPARK_MODEL_DRIVER_ABI_VERSION,
	.interface_bytes = sizeof(SparkModelDriverInterface),
	.admit = StageServingDriverAdmit
};

static SparkStatus StageServingKvPoolHold(void *ctx, uint32_t hold)
{
	return SparkStageKvBindingHoldPoolGrowth(&((SparkStageServingState *)ctx)->kv, hold);
}

static SparkStatus StageServingInitKvConfig(SparkStageServingState *s,
	const SparkModelServingAdapterConfiguration *cfg, SparkStageKvConfiguration *kv)
{
	const SparkModelServingAdapterDescriptor *d = &StageServingDescriptor;
	uint32_t own = StageServingOwnPack(s->implementation_flags);
	*kv = (SparkStageKvConfiguration){
		.module_tag = s->model->module_tag, .block_token_count = d->cache_block_token_count,
		.region_count = 1u, .model_id = d->model_id, .model_revision = d->model_revision,
		.resident_sequence_capacity = s->runner_config.resident_sequence_capacity,
		.max_sequence_positions = s->runner_config.kv_pages_per_sequence * d->cache_block_token_count,
		.max_input_row_count = s->max_rows,
		.logical_page_count = cfg->runtime_limits.kv_logical_page_capacity,
		.physical_page_count = cfg->runtime_limits.kv_physical_page_capacity, .pipeline_slot_count = 1u,
		.pool_source = own ? SPARK_STAGE_KV_POOL_SOURCE_DEVICE : SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD,
		.weightd_socket_path = !own ? s->weightd_socket_path : 0,
		.backing_directory = cfg->kv_backing_directory, .backing_maximum_bytes = cfg->kv_backing_maximum_bytes,
		.snapshot_directory = cfg->kv_snapshot_directory, .ledger_path = cfg->kv_ledger_path,
		.expert_codec = d->expert_weight_codec, .kv_codec = d->kv_cache_codec
	};
	s->model->kv_layout(s->runner_config.tp_rank, s->runner_config.tp_degree, kv);
	if (kv->region_count != SPARK_STAGE_KV_MAX_REGIONS)
		kv->region_count = 1u;
	kv->regions[0].layer_count = SparkStageRunnerKvLayerCount(&s->runner);
	kv->capacity_request.layer_count = kv->regions[0].layer_count;
	SparkStatus st = SparkStageRunnerPackIdentity(&s->runner, kv->pack_sha256, sizeof(kv->pack_sha256));
	if (st)
		SPARK_RETURN(st);
	if (SparkSha256HexToDigest(d->artifact_sha256, kv->contract_sha256))
		SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
	kv->recurrent.lane_bytes = SparkStageRunnerRecurrentBytes(&s->runner);
	if (kv->recurrent.lane_bytes) {
		kv->recurrent.copy = StageServingRecurrentCopy;
		kv->recurrent.context = s;
		kv->recurrent.checkpoint_token_count = d->cache_checkpoint_token_count;
		kv->recurrent.memory_bytes = s->state_memory_bytes;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingBindKv(SparkStageServingState *s,
	const SparkModelServingAdapterConfiguration *cfg)
{
	SparkStageKvConfiguration kv;
	SparkStatus st = StageServingInitKvConfig(s, cfg, &kv);
	if (st)
		return st;
	kv.driver_symbol = (const void *)&StageServingBindKv;
	st = SparkStageKvBindingInitialize(&s->kv, &kv);
	if (st)
		SPARK_RETURN(st);
	SparkStageRunnerKv att = {
		.pool = s->kv.region_base[0], .layer_stride_bytes = s->kv.region_layer_stride_bytes[0],
		.layer_page_bytes = kv.regions[0].layer_page_bytes, .layer_count = kv.regions[0].layer_count,
		.page_table = s->kv.page_table, .page_table_stride = s->kv.pages_per_sequence,
		.pool_page_count = SparkStageKvBindingAddressablePageCount(&s->kv),
		.sequence_count = s->kv.resident_sequence_capacity, .context_shard = s->kv.context_shard
	};
	if (kv.region_count > 1u) {
		att.second_pool = s->kv.region_base[1];
		att.second_layer_stride_bytes = s->kv.region_layer_stride_bytes[1];
		att.second_layer_page_bytes = kv.regions[1].layer_page_bytes;
		att.second_layer_count = kv.regions[1].layer_count;
	}
	return SparkStageRunnerAttachKv(&s->runner, &att);
}

static SparkServingCacheAdmission StageServingCacheContext(SparkStageServingState *s)
{
	return (SparkServingCacheAdmission){
		.program_id = STAGE_SERVING_PROGRAM_ID, .lane_capacity = SPARK_STAGE_SERVING_MAX_LANES,
		.lanes = s->prefetch_lanes, .driver = &StageServingDriver, .driver_instance = s,
		.adapter_state = s, .validate = StageServingValidateSubmission
	};
}

static SparkStatus StageServingPrepareContinuity(void *ctx)
{
	SparkStageServingContinuity *c = ctx;
	return SparkStageKvBindingContinuity(&c->state->kv, c->state->lane_states, c->rows, c->active,
		c->row_slots, c->row_sequence_ids, c->row_positions,
		c->state->tree_frame ? c->state->lane_contexts : 0,
		c->bound, c->sequence_ids, c->next_positions);
}

static void StageServingPublishCompletion(void *ctx, const SparkModelDriverCompletion *comp)
{
	SparkStageServingState *s = ctx;
	s->publish_completion = *comp;
	s->publish_completed = 1u;
}

static void StageServingBuildFrame(const SparkStageServingState *s,
	const SparkModelServingSubmission *sub, SparkModelDriverCacheLane *lanes,
	uint32_t cnt, SparkModelDriverFrame *f)
{
	*f = (SparkModelDriverFrame){
		.program_id = STAGE_SERVING_PROGRAM_ID, .request_id = sub->request_id, .sequence_id = sub->sequence_id,
		.sequence_position = sub->sequence_position, .deadline_time_ns = sub->deadline_time_ns,
		.active_slot_count = sub->active_sequence_count, .new_token_count = sub->row_count,
		.tokens_per_sequence = sub->tokens_per_sequence, .priority = sub->priority,
		.flags = SparkModelServingSubmissionFrameFlags(sub),
		.driver_dispatch_slot = SPARK_MODEL_DRIVER_INVALID_DISPATCH_SLOT,
		.execution_stream = s->runner_config.execution_stream, .residency = sub->residency,
		.cache_lane_count = cnt, .cache_lanes = lanes
	};
}

static SparkStatus StageServingAdmitFrame(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, SparkModelDriverFrame *f)
{
	SparkModelDriverAdmissionRequest req;
	SparkModelDriverAdmissionDecision dec;
	uint32_t cnt = 0u;
	SparkStatus st = SparkModelServingAdapterBuildDriverCacheLanes(
		sub, s->cache_lanes, SPARK_STAGE_SERVING_MAX_LANES, &cnt);
	if (!st && cnt != sub->active_sequence_count)
		st = SPARK_STATUS_SCHEMA_ERROR;
	if (!st)
		st = SparkAdmissionRequestFromSubmission(STAGE_SERVING_PROGRAM_ID, sub, s->cache_lanes, 0u, &req);
	if (st)
		SPARK_RETURN(st);
	StageServingBuildFrame(s, sub, s->cache_lanes, cnt, f);
	return SparkAdmissionEvaluateAndApply(&StageServingDriver, s, &req, f, &dec);
}

static void StageServingBufferPlan(SparkStageServingState *s, SparkStageServingBuffer *plan)
{
	uint64_t rb = (uint64_t)s->max_rows * 4u, cb = (uint64_t)StageServingResidentCap(s) * 4u;
	uint64_t sb = (uint64_t)STAGE_SERVING_SMALL_TOTAL_WORDS * 4u;
	SparkDeviceBuffer *pairs[22] = {
		&s->positions_host, &s->positions_device, &s->state_host, &s->state_device,
		&s->seqslot_host, &s->seqslot_device, &s->order_host, &s->order_device,
		&s->slots_host, &s->slots_device, &s->fork_host, &s->fork_device,
		&s->offset_host, &s->offset_device, &s->parent_host, &s->parent_device,
		&s->loads_host, &s->loads_device, &s->saves_host, &s->saves_device,
		&s->output_tokens, &s->output_scores
	};
	for (uint32_t i = 0u; i < 22u; ++i)
		plan[i] = (SparkStageServingBuffer){
			pairs[i], (i & 1u) ? SPARK_DEVICE_SPACE_DEVICE_PRIVATE : SPARK_DEVICE_SPACE_HOST_PINNED, rb
		};
	SparkStageServingBuffer tail[8] = {
		{ &s->context_host, SPARK_DEVICE_SPACE_HOST_PINNED, cb },
		{ &s->context_device, SPARK_DEVICE_SPACE_DEVICE_PRIVATE, cb },
		{ &s->runs_host, SPARK_DEVICE_SPACE_HOST_PINNED, rb + 4u },
		{ &s->runs_device, SPARK_DEVICE_SPACE_DEVICE_PRIVATE, rb + 4u },
		{ &s->target_host, SPARK_DEVICE_SPACE_HOST_PAGEABLE, rb },
		{ &s->small_meta_host, SPARK_DEVICE_SPACE_HOST_PINNED, sb },
		{ &s->small_meta_device, SPARK_DEVICE_SPACE_DEVICE_PRIVATE, sb },
		{ &s->tokens_host, SPARK_DEVICE_SPACE_HOST_PINNED, (uint64_t)SPARK_STAGE_SERVING_MAX_ROWS * 4u }
	};
	memcpy(plan + 22, tail, sizeof(tail));
}

static SparkStatus StageServingAllocate(SparkStageServingState *s)
{
	SparkStageServingBuffer plan[STAGE_SERVING_BUFFERS];
	SparkStatus st = SparkDeviceInitialize(0);
	if (st == SPARK_STATUS_DUPLICATE)
		st = SPARK_STATUS_OK;
	StageServingBufferPlan(s, plan);
	for (uint32_t i = 0u; !st && i < STAGE_SERVING_BUFFERS; ++i)
		st = SparkDeviceAllocate(plan[i].buffer, plan[i].space, plan[i].bytes, s->model->module_tag);
	return st;
}

static SparkStatus StageServingCheckRowCaps(SparkStageServingState *s)
{
	uint32_t seqs = s->runner_config.max_active_sequence_count;
	uint32_t rcap = s->runner_config.resident_sequence_capacity;
	uint32_t vrows = StageServingDescriptor.max_verify_row_count;
	s->max_rows = s->runner_config.max_input_row_count;
	if (!s->max_rows || s->max_rows > StageServingDescriptor.max_input_row_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (!seqs || seqs > StageServingDescriptor.max_active_sequence_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (!rcap || rcap > SPARK_STAGE_SERVING_MAX_LANES || seqs > rcap)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	uint32_t min_v = vrows < s->max_rows ? vrows : s->max_rows;
	s->max_shared_rows = s->runner_config.max_shared_row_count;
	if (!s->max_shared_rows || s->max_shared_rows > s->max_rows ||
		s->max_shared_rows < seqs || s->max_shared_rows < min_v)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	uint32_t hcap = seqs > vrows ? seqs : vrows;
	s->runner_config.head_row_capacity = hcap > s->max_rows ? s->max_rows : hcap;
	return SPARK_STATUS_OK;
}

static SparkStatus stage_serving_init(const SparkModelServingAdapterConfiguration *cfg, void **out)
{
	const SparkStageServingModel *m = StageServingBoundModel;
	if (!cfg || !out || !m)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageServingState *s = calloc(1u, sizeof(*s));
	if (!s)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->model = m;
	s->implementation_flags = SparkStageRunnerImplementationFlags();
	s->tap_socket = -1;
	SparkStageModuleAtomicStateArrayInitialize(s->lane_states, SPARK_STAGE_SERVING_MAX_LANES);
	atomic_init(&s->reset_generation, 0u);
	SparkStatus st = StageServingLoadConfiguration(s, cfg);
	if (!st)
		st = StageServingCheckRowCaps(s);
	if (st) {
		StageServingDestroy(s);
		return st;
	}
	s->runner_config.output_vocabulary = cfg->runtime_limits.output_vocabulary;
	s->completion_function = cfg->completion_function;
	s->completion_context = cfg->completion_context;
	s->runner_config.kv_pool_hold = StageServingKvPoolHold;
	s->runner_config.kv_pool_context = s;
	st = StageServingAllocate(s);
	if (!st)
		st = SparkStageRunnerInitialize(&s->runner, &s->runner_config, m->runner_model());
	if (!st && m->tree_slot_grain && m->tree_slot_grain != SparkStageRunnerTreeSlotGrain(&s->runner))
		st = SPARK_STATUS_INVALID_ARGUMENT;
	if (!st)
		st = StageServingCheckOwnPack(s);
	if (!st)
		st = stage_serving_open_taps(s);
	if (!st)
		st = StageServingBindKv(s, cfg);
	if (st) {
		StageServingDestroy(s);
		return st;
	}
	*out = s;
	return SPARK_STATUS_OK;
}

static void StageServingStopTapThread(SparkStageServingState *s)
{
	if (!s->tap_thread_live)
		return;
	pthread_mutex_lock(&s->tap_lock);
	s->tap_thread_stop = 1u;
	pthread_cond_signal(&s->tap_cond);
	pthread_mutex_unlock(&s->tap_lock);
	pthread_join(s->tap_thread, 0);
	pthread_cond_destroy(&s->tap_cond);
	pthread_mutex_destroy(&s->tap_lock);
	s->tap_thread_live = 0u;
}

static void stage_serving_destroy_owned(SparkStageServingState *s)
{
	void *ptrs[] = {
		s->tap_buffer, s->tap_async_buf, s->tap_file, s->tap_stream, s->pack_path,
		s->stray_working_set_path, s->weightd_socket_path, s->streamed_partner_pack,
		s->streamed_fabric_device, s->streamed_pair_device, s
	};
	for (uint32_t i = 0u; i < 11u; ++i)
		free(ptrs[i]);
}

static void StageServingDestroy(void *adapter_state)
{
	SparkStageServingState *s = adapter_state;
	SparkStageServingBuffer plan[STAGE_SERVING_BUFFERS];
	if (!s)
		return;
	if (s->keep_pending && SparkStageRunnerQueue(&s->runner))
		StageServingFlushKeep(s, "destroy keep");
	SparkStageKvBindingDestroy(&s->kv);
	StageServingTapClose(s);
	StageServingStopTapThread(s);
	SparkStageRunnerDestroy(&s->runner);
	if (s->lane_client) {
		SparkWeightdClientClose(s->lane_client);
		s->lane_client = 0;
	}
	StageServingBufferPlan(s, plan);
	for (uint32_t i = 0u; i < STAGE_SERVING_BUFFERS; ++i) {
		if (plan[i].buffer->handle)
			SparkDeviceFree(plan[i].buffer);
	}
	stage_serving_destroy_owned(s);
}

static SparkStatus StageServingPublishNonRow(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, SparkModelDriverFrame *f, const uint32_t *slots)
{
	uint64_t t0 = SparkMonotonicNs();
	SparkStatus st = StageServingFlushKeep(s, "publish keep");
	if (st)
		return st;
	f->completion_function = StageServingPublishCompletion;
	f->completion_context = s;
	s->publish_completed = 0u;
	st = SparkStageKvBindingPublishFrame(&s->kv, f, s->lane_states);
	if (!st && !s->publish_completed)
		st = SPARK_STATUS_INTERNAL_ERROR;
	if (!st && s->publish_completion.status)
		st = s->publish_completion.status;
	if (!st)
		st = StageServingResetUnbound(s, sub, slots);
	if (!st)
		StageServingPublishHost(s, SparkMonotonicNs() - t0, sub->active_sequence_count);
	return st;
}

static SparkStatus StageServingSubmitNonRow(SparkStageServingState *s,
	const SparkModelServingSubmission *sub)
{
	SparkModelServingCompletion comp;
	SparkModelDriverFrame f;
	uint32_t slots[SPARK_STAGE_SERVING_MAX_LANES];
	SparkStatus st = StageServingReleaseSlots(s, sub, slots);
	if (!st)
		st = StageServingAdmitFrame(s, sub, &f);
	if (st)
		return st;
	if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH) {
		st = StageServingPublishNonRow(s, sub, &f, slots);
	} else {
		st = StageServingFlushKeep(s, "release keep");
		if (!st)
			st = SparkStageRunnerResetSlots(&s->runner, slots, sub->active_sequence_count);
	}
	if (st)
		return st;
	if (s->completion_function) {
		StageServingCompletionHeader(sub, 0u, &comp);
		s->completion_function(s->completion_context, &comp);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingCopyInputs(SparkStageServingState *s, SparkDeviceQueue *q,
	uint32_t rows, uint32_t active)
{
	if (s->small_frame) {
		SparkDeviceRange dst = { &s->small_meta_device, 0u }, src = { &s->small_meta_host, 0u };
		uint64_t w = s->tree_frame ? STAGE_SERVING_SMALL_TOTAL_WORDS : STAGE_SERVING_SMALL_BASE_WORDS;
		if (SparkDeviceCopy(q, dst, src, w * sizeof(uint32_t)))
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return SPARK_STATUS_OK;
	}
	uint64_t rb = (uint64_t)rows * 4u, lb = (uint64_t)active * 4u;
	uint64_t cb = (uint64_t)StageServingResidentCap(s) * 4u;
	StageServingInputCopy in[] = {
		{ &s->positions_device, &s->positions_host, rb }, { &s->context_device, &s->context_host, cb },
		{ &s->state_device, &s->state_host, rb }, { &s->runs_device, &s->runs_host, lb + 4u },
		{ &s->seqslot_device, &s->seqslot_host, lb }, { &s->order_device, &s->order_host, rb },
		{ &s->slots_device, &s->slots_host, rb }, { &s->fork_device, &s->fork_host, rb },
		{ &s->offset_device, &s->offset_host, rb }, { &s->parent_device, &s->parent_host, rb },
		{ &s->loads_device, &s->loads_host, rb }, { &s->saves_device, &s->saves_host, rb }
	};
	uint32_t cnt = s->tree_frame ? 12u : 6u;
	for (uint32_t i = 0u; i < cnt; ++i) {
		SparkDeviceRange dst = { in[i].device, 0u }, src = { in[i].host, 0u };
		if (SparkDeviceCopy(q, dst, src, in[i].bytes))
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingReadTokens(SparkStageServingState *s, SparkDeviceQueue *q,
	uint32_t rows, uint32_t steps, uint32_t *async_out)
{
	uint64_t bytes = (uint64_t)rows * steps * 4u;
	*async_out = 0u;
	if (bytes > s->tokens_host.bytes)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (!StageServingOwnPack(s->implementation_flags) && s->output_tokens.host) {
		memcpy(s->tokens_host.host, s->output_tokens.host, (size_t)bytes);
		return SPARK_STATUS_OK;
	}
	SparkDeviceRange dst = { &s->tokens_host, 0u }, src = { &s->output_tokens, 0u };
	if (SparkDeviceCopy(q, dst, src, bytes))
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	*async_out = 1u;
	return SPARK_STATUS_OK;
}

static void StageServingVerifyKept(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t active, uint32_t *kept)
{
	if (s->tree_frame) {
		kept[0] = SparkSpeculationTreeResolvePath(sub->row_parent_rows, sub->token_ids,
			StageServingWords(&s->tokens_host), sub->row_count, s->path_rows);
		s->path_begin[0] = 0u;
		s->path_begin[1] = kept[0];
		return;
	}
	const uint32_t *runs = StageServingRunsHost(s), *ord = StageServingOrderHost(s);
	for (uint32_t i = 0u; i < active; ++i)
		kept[i] = SparkModelServingVerifyKeptRows(runs, ord, StageServingWords(&s->tokens_host), sub->token_ids, i);
}

static SparkStatus StageServingResetFresh(SparkStageServingState *s, const uint32_t *slots,
	const uint8_t *bound, uint32_t active)
{
	uint32_t fresh[SPARK_STAGE_SERVING_MAX_LANES], cnt = 0u;
	for (uint32_t l = 0u; l < active; ++l) {
		if (!bound[l])
			fresh[cnt++] = slots[l];
	}
	return cnt ? SparkStageRunnerResetSlots(&s->runner, fresh, cnt) : SPARK_STATUS_OK;
}

static uint32_t StageServingFrameNeedsCapture(const SparkStageServingState *s,
	const SparkModelDriverFrame *f, uint32_t dflags)
{
	if ((dflags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) || !SparkStageRunnerRecurrentBytes(&s->runner))
		return 0u;
	for (uint32_t l = 0u; l < f->cache_lane_count; ++l) {
		if (f->cache_lanes[l].flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH)
			return 1u;
	}
	return 0u;
}

static SparkStatus StageServingPostDispatch(SparkStageServingState *s,
	const SparkModelDriverFrame *f, const SparkStageRunnerDispatch *d,
	uint32_t active, SparkDeviceQueue *q)
{
	SparkStatus st = SPARK_STATUS_OK;
	uint32_t async = 0u, cap = StageServingFrameNeedsCapture(s, f, d->flags);
	if ((d->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) && !s->saves_held) {
		st = SparkStageKvBindingHoldSaves(&s->kv, 1u);
		s->saves_held = !st ? 1u : 0u;
	}
	if (!st && cap)
		st = SparkStageKvBindingRecurrentCapture(&s->kv, s->row_slots, active, q);
	if (!st && s->runner.owns_final_head)
		st = StageServingReadTokens(s, q, d->row_count, d->chain_steps, &async);
	if (!st && (async || cap))
		st = StageServingDeviceWait(s, q, "step");
	return !st ? SparkStageRunnerCheck(&s->runner) : st;
}

static SparkStatus StageServingRunVerifyKeep(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, uint32_t active, uint32_t *kept, uint64_t *keep_ns)
{
	uint64_t t0 = SparkMonotonicNs();
	StageServingVerifyKept(s, sub, active, kept);
	SparkStatus st = (s->tree_frame && !kept[0]) ? SPARK_STATUS_VALIDATION_FAILED
		: (s->tree_frame ? SparkStageRunnerKeepPath(&s->runner, s->path_rows, s->path_begin, kept, active)
			: SparkStageRunnerKeepRows(&s->runner, kept, active));
	if (!st)
		s->keep_pending = 1u;
	*keep_ns = SparkMonotonicNs() - t0;
	return st;
}

static void StageServingReconnectTap(SparkStageServingState *s)
{
	if (!s->tap_stream || s->tap_socket >= 0 || !s->tap_count)
		return;
	if (s->runner_config.tp_rank == s->tap_rank && SparkMonotonicNs() >= s->tap_retry_ns)
		StageServingTapStreamConnect(s, STAGE_SERVING_TAP_RECONNECT_MS);
}

static SparkStatus StageServingPrecheckRow(SparkStageServingState *s,
	const SparkModelServingSubmission *sub, SparkModelDriverFrame *f,
	uint32_t *active, uint32_t *steps)
{
	if (SparkModelServingVerifyPublishLane(sub) != UINT32_MAX)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (s->streamed_failed)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = StageServingGroupRows(s, sub, sub->row_count, active);
	if (!st)
		st = StageServingAdmitFrame(s, sub, f);
	if (!st)
		st = StageServingChainSteps(s, sub, f, *active, steps);
	return st;
}

static SparkStatus StageServingPrepareQueue(SparkStageServingState *s, SparkDeviceQueue *q,
	const uint8_t *bound, uint32_t active)
{
	SparkStatus st = SparkStageKvBindingFenceExecution(&s->kv, q);
	if (!st)
		st = StageServingResetFresh(s, s->row_slots, bound, active);
	if (!st)
		st = SparkStageKvBindingRecurrentRestore(&s->kv, s->row_slots, active, q);
	if (!st)
		st = SparkStageKvBindingUploadPageTables(&s->kv, s->row_slots, active, q);
	return st;
}

typedef struct StageServingStepRun {
	const SparkModelServingSubmission *submission;
	SparkModelDriverFrame frame;
	SparkStageRunnerDispatch dispatch;
	SparkSamplingLogprob dist_lp[SPARK_STAGE_SERVING_MAX_LANES * SPARK_SAMPLING_MAX_LOGPROBS];
	uint8_t bound[SPARK_STAGE_SERVING_MAX_LANES];
	uint64_t sequence_ids[SPARK_STAGE_SERVING_MAX_LANES], next_positions[SPARK_STAGE_SERVING_MAX_LANES];
	uint64_t marks[6], keep_ns;
	uint32_t kept[SPARK_STAGE_SERVING_MAX_LANES];
	uint32_t rows, active, dist_count, lp_stride, steps, verify;
} StageServingStepRun;

static SparkStatus StageServingClaimStep(SparkStageServingState *s, StageServingStepRun *r)
{
	SparkStageServingContinuity cont = {
		s, r->rows, r->active, s->row_slots, s->row_sequence_ids,
		s->row_positions, r->bound, r->sequence_ids, r->next_positions
	};
	SparkStatus st = SparkStageModuleIndexSetClaimAndPrepare(s->lane_states,
		SPARK_STAGE_SERVING_MAX_LANES, s->row_slots, r->active, StageServingPrepareContinuity, &cont);
	if (st)
		return st;
	st = SparkStageKvBindingClaim(&s->kv, &r->frame, r->active, s->row_slots,
		s->row_sequence_ids, s->row_positions, r->next_positions);
	if (st)
		SparkStageModuleIndexSetRelease(s->lane_states, SPARK_STAGE_SERVING_MAX_LANES, s->row_slots, r->active);
	return st;
}

static SparkStatus StageServingExecStep(SparkStageServingState *s, StageServingStepRun *r, SparkDeviceQueue *q)
{
	StageServingBuildDispatch(s, r->submission, r->active, r->steps, &r->dispatch);
	r->dispatch.distribution_count = r->dist_count;
	r->dispatch.distribution_rows = s->distribution_rows;
	r->dispatch.distribution_positions = s->distribution_positions;
	r->dispatch.distribution_rules = s->distribution_rules;
	r->dispatch.distribution_logprobs = r->lp_stride ? r->dist_lp : 0;
	r->marks[1] = SparkMonotonicNs();
	SparkStatus st = SparkStageRunnerSubmit(&s->runner, &r->dispatch);
	if (!st && !(r->dispatch.flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER))
		s->keep_pending = 0u;
	r->marks[2] = SparkMonotonicNs();
	if (!st)
		st = StageServingPostDispatch(s, &r->frame, &r->dispatch, r->active, q);
	r->marks[3] = r->marks[2];
	r->marks[4] = SparkMonotonicNs();
	if (!st && r->verify)
		st = StageServingRunVerifyKeep(s, r->submission, r->active, r->kept, &r->keep_ns);
	for (uint32_t l = 0u; !st && l < r->active; ++l)
		r->next_positions[l] = r->verify ? s->row_positions[l] + r->kept[l] : r->next_positions[l] + r->steps - 1u;
	return st;
}

static SparkStatus StageServingFinishStep(SparkStageServingState *s, StageServingStepRun *r, SparkStatus st)
{
	if (st == SPARK_STATUS_BUSY)
		st = SPARK_STATUS_IO_ERROR;
	SparkStageKvBindingCompletion kv_comp = {
		.lane_count = r->active, .extra_tokens = !st ? r->steps - 1u : 0u,
		.verify = r->verify, .status = st, .resident_slots = s->row_slots,
		.bound = r->bound, .sequence_ids = r->sequence_ids, .next_positions = r->next_positions
	};
	SparkStatus fin = SparkStageKvBindingFinishWait(&s->kv, 0u, &kv_comp);
	if (fin == SPARK_STATUS_BUSY)
		fin = SPARK_STATUS_IO_ERROR;
	StageServingReleaseDeferredSaves(s, r->dispatch.flags, st, fin);
	r->marks[5] = SparkMonotonicNs();
	if (!st)
		StageServingRecordTimings(s, r->submission, r->marks, r->keep_ns, r->steps);
	SparkStageModuleIndexSetRelease(s->lane_states, SPARK_STAGE_SERVING_MAX_LANES, s->row_slots, r->active);
	if (st || fin)
		return st ? st : fin;
	if (!s->completion_function)
		return SPARK_STATUS_OK;
	StageServingCompleteArgs comp = {
		r->submission, r->rows, r->active, r->steps, r->dist_count, r->lp_stride,
		r->verify ? r->kept : 0, r->dist_lp, r->marks[0]
	};
	return StageServingComplete(s, &comp);
}

static SparkStatus StageServingSubmit(void *adapter_state, const SparkModelServingSubmission *sub)
{
	SparkStageServingState *s = adapter_state;
	StageServingStepRun r = { .submission = sub, .steps = 1u };
	r.marks[0] = SparkMonotonicNs();
	SparkStatus st = StageServingValidateSubmission(s, sub);
	if (st)
		return st;
	if (!SparkModelServingWorkKindUsesRows(sub->work_kind))
		return StageServingSubmitNonRow(s, sub);
	r.verify = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) ? 1u : 0u;
	r.rows = sub->row_count;
	SparkDeviceQueue *q = SparkStageRunnerQueue(&s->runner);
	st = StageServingPrecheckRow(s, sub, &r.frame, &r.active, &r.steps);
	if (!st)
		st = StageServingBuildDistributions(s, sub, r.active, &r.dist_count, &r.lp_stride);
	if (st)
		return st;
	StageServingContinuityRows(s, sub, r.rows, r.active);
	st = StageServingClaimStep(s, &r);
	if (st)
		return st;
	st = StageServingPrepareQueue(s, q, r.bound, r.active);
	if (!st)
		st = StageServingCopyInputs(s, q, r.rows, r.active);
	if (!st)
		st = StageServingExecStep(s, &r, q);
	if (!st)
		StageServingReconnectTap(s);
	if (!st && StageServingTapOpen(s) && !s->tap_full && !(r.dispatch.flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER)) {
		StageServingTapView tv = { sub, r.rows, r.active, r.steps, r.verify ? r.kept : 0 };
		StageServingTapEmitView(s, &tv);
	}
	return StageServingFinishStep(s, &r, st);
}

static SparkStatus StageServingPrefetch(void *adapter_state,
	const SparkModelServingSubmission *subs, uint32_t cnt)
{
	SparkStageServingState *s = adapter_state;
	if (!s)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkServingCacheAdmission cache = StageServingCacheContext(s);
	return SparkServingCacheAdmissionRun(&cache, subs, cnt, SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
}

static SparkStatus StageServingCacheHint(void *adapter_state,
	const SparkModelServingCacheIdentity *id, uint32_t tok_cnt)
{
	SparkStageServingState *s = adapter_state;
	if (!s)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkServingCacheAdmission cache = StageServingCacheContext(s);
	return SparkServingCacheHintRun(&cache, id, tok_cnt);
}

static SparkStatus StageServingCacheProbe(void *adapter_state,
	const SparkModelServingCacheIdentity *id, uint32_t tok_cnt, SparkModelServingCacheProbe *probe)
{
	SparkStageServingState *s = adapter_state;
	SparkModelDriverCacheProbe found;
	if (!s || !probe)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkServingCacheAdmission cache = StageServingCacheContext(s);
	SparkStatus st = SparkServingCacheProbeRun(&cache, id, tok_cnt, &found);
	if (st)
		SPARK_RETURN(st);
	probe->held_token_count = found.held_token_count;
	probe->resident_token_count = found.resident_token_count;
	probe->saved_token_count = found.saved_token_count;
	probe->state_token_count = found.state_token_count;
	probe->read_token_count = found.read_token_count;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingResolvePrefetch(void *adapter_state,
	const SparkModelServingSubmission *sub, uint32_t res)
{
	SparkStageServingState *s = adapter_state;
	if (!s || (res != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT &&
		res != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkServingCacheAdmission cache = StageServingCacheContext(s);
	uint32_t fl = res == SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT
		? SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT : SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT;
	return SparkServingCacheAdmissionRun(&cache, sub, 1u, fl);
}

static SparkStatus StageServingProgress(void *s, uint32_t n)
{
	return (s || n) ? SPARK_STATUS_OK : SPARK_STATUS_OK;
}

static SparkStatus StageServingQuiesce(void *s, uint64_t d)
{
	return (s || d) ? SPARK_STATUS_OK : SPARK_STATUS_OK;
}

static SparkStatus StageServingSnapshot(void *adapter_state, SparkModelServingAdapterSnapshot *snap)
{
	SparkStageServingState *s = adapter_state;
	SparkStageRunnerStats stats;
	if (!s || !snap)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t blk = StageServingDescriptor.cache_block_token_count;
	SparkStageRunnerGetStats(&s->runner, &stats);
	uint32_t fatal = (stats.lane_fatal || s->streamed_failed || SparkDeviceFaulted()) ? 1u : 0u;
	*snap = (SparkModelServingAdapterSnapshot){
		.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION,
		.descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_SNAPSHOT_BYTES,
		.available_submission_count = s->max_rows, .submitted_count = stats.submitted_count,
		.completed_count = stats.completed_count,
		.resident_sequence_count = SparkStageKvBindingResidentCount(&s->kv),
		.kv_token_capacity = (uint64_t)s->kv.logical_page_count * blk,
		.max_sequence_positions = s->runner_config.kv_pages_per_sequence * blk,
		.degraded_flags = fatal ? SPARK_MODEL_DRIVER_DEGRADED_LANE_FATAL : 0u
	};
	SparkStageKvBindingKvStoreCounters(&s->kv, &snap->kv_store);
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingReset(void *adapter_state, uint64_t gen)
{
	SparkStageServingState *s = adapter_state;
	uint32_t slots[SPARK_STAGE_SERVING_MAX_LANES];
	if (!s || s->kv.resident_sequence_capacity > SPARK_STAGE_SERVING_MAX_LANES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (s->streamed_failed)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (!SparkStageKvBindingResetIsNew(&s->kv, gen))
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	uint32_t cnt = s->kv.resident_sequence_capacity;
	for (uint32_t i = 0u; i < cnt; ++i)
		slots[i] = i;
	SparkStatus st = SparkStageModuleIndexSetClaim(s->lane_states, SPARK_STAGE_SERVING_MAX_LANES, slots, cnt);
	if (st)
		SPARK_RETURN(st);
	if (StageServingDeviceWait(s, SparkStageRunnerQueue(&s->runner), "reset") ||
		(s->kv.copy_queue && StageServingDeviceWait(s, s->kv.copy_queue, "reset copy"))) {
		SparkStageModuleIndexSetRelease(s->lane_states, SPARK_STAGE_SERVING_MAX_LANES, slots, cnt);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	s->keep_pending = 0u;
	st = SparkStageRunnerResetSlots(&s->runner, slots, cnt);
	if (!st)
		st = SparkStageKvBindingReset(&s->kv, gen);
	if (!st)
		atomic_store_explicit(&s->reset_generation, gen, memory_order_release);
	SparkStageModuleIndexSetRelease(s->lane_states, SPARK_STAGE_SERVING_MAX_LANES, slots, cnt);
	SPARK_RETURN(st);
}

static SparkModelServingAdapterInterface StageServingInterface = {
	.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION,
	.interface_bytes = SPARK_MODEL_SERVING_ADAPTER_INTERFACE_BYTES,
	.initialize = stage_serving_init, .destroy = StageServingDestroy,
	.validate_submission = StageServingValidateSubmission, .submit = StageServingSubmit,
	.prefetch = StageServingPrefetch, .cache_hint = StageServingCacheHint,
	.cache_probe = StageServingCacheProbe, .resolve_prefetch = StageServingResolvePrefetch,
	.progress = StageServingProgress, .quiesce = StageServingQuiesce,
	.snapshot = StageServingSnapshot, .reset = StageServingReset
};

static uint32_t StageServingModelValid(const SparkStageServingModel *m)
{
	if (!m || !m->adapter_id || !m->model_id || !m->model_revision)
		return 0u;
	if (!m->program || !m->contract_sha256 || !m->module_tag)
		return 0u;
	if (!m->runner_model || !m->kv_layout || !m->collective_sequences)
		return 0u;
	if (!m->tp_degree || m->tp_degree > SPARK_MODEL_SERVING_ADAPTER_MAX_STAGE_COUNT)
		return 0u;
	if (!m->layer_count || !m->hidden || !m->cache_block_token_count)
		return 0u;
	if (!m->max_rows || m->max_rows > SPARK_STAGE_SERVING_MAX_ROWS || m->verify_rows > m->max_rows)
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
	if (m->speculative_tokens)
		caps |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATION;
	if (m->verify_rows)
		caps |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY;
	if (m->tree_slot_grain)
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
	for (uint32_t i = 0u; i < m->tp_degree; ++i)
		d->stage_layer_counts[i] = m->layer_count;
}

const SparkModelServingAdapterDescriptor *SparkStageServingDescriptor(void)
{
	return StageServingBoundModel ? &StageServingDescriptor : 0;
}

const SparkModelServingAdapterInterface *SparkStageServingAdapterInterface(const SparkStageServingModel *m)
{
	if (!StageServingModelValid(m) || (StageServingBoundModel && StageServingBoundModel != m))
		return 0;
	StageServingBoundModel = m;
	StageServingDescribe(m, &StageServingDescriptor);
	StageServingInterface.descriptor = &StageServingDescriptor;
	return &StageServingInterface;
}


