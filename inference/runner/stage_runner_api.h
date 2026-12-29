#pragma once

static void StageRunnerSettleDispatch(SparkStageRunnerState *state)
{
	uint32_t failed = SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS ? 1u : 0u;
	for ( uint32_t lane = 0u; state->lanes.created != 0u && lane < SPARK_STAGE_RUNNER_LANES; ++lane )
		failed |= SparkGpuStreamSynchronize(state->lanes.lane[lane].stream) != SPARK_GPU_SUCCESS ? 1u : 0u;
	state->dispatch_queued = 0u;
	if ( failed != 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: a failed dispatch's queued copies and kernels did not complete;"
			" the lane's device state is lost\n");
	}
}

SparkStatus SparkStageRunnerSubmit(
	SparkStageRunner *runner, const SparkStageRunnerDispatch *dispatch)
{
	const SparkStatus status = StageRunnerSubmitBody(runner, dispatch);
	SparkStageRunnerState *state = runner != 0 ? (SparkStageRunnerState *)runner->private_state : 0;
	if ( status != SPARK_STATUS_OK && state != 0 )
	{
		if ( state->dispatch_queued != 0u || state->graph_launched != 0u )
			StageRunnerSettleDispatch(state);
		state->graph_launched = 0u;
		if ( state->device_collective_created != 0 )
		{
			if ( SparkTpDeviceCollectiveEndChain(&state->device_collective, state->stream) == SPARK_STATUS_BUSY )
			{
				StageRunnerSettleDispatch(state);
				(void)SparkTpDeviceCollectiveEndChain(&state->device_collective, state->stream);
			}
			(void)SparkTpDeviceCollectiveVerifyDeferred(&state->device_collective, state->stream);
		}
	}
	return status;
}

SparkStatus SparkStageRunnerResetSlots(
	SparkStageRunner *runner, const uint32_t *slots, uint32_t count)
{
	if ( runner == 0 || runner->private_state == 0 || (count != 0u && slots == 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( state->streamed_failure != SPARK_STATUS_OK )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: reset refused: a streamed prefill failed status=%" PRId32
			" and its collective rounds may still be queued on this lane's stream;"
			" a reset cannot clear them, so the lane exits and must restart\n",
			(int32_t)state->streamed_failure);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( count != 0u && state->model_interface->reset_slot == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( state->deferred_active != 0u && slots[i] == state->deferred_slot )
		{
			state->deferred_active = 0u;
			state->deferred_count = 0u;
		}
		const SparkStatus status = state->model_interface->reset_slot(
			state->model, slots[i], state->stream);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	return SparkGpuStreamSynchronize(state->stream) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

SparkStatus SparkStageRunnerGetStats(
	const SparkStageRunner *runner, SparkStageRunnerStats *stats_out)
{
	if ( runner == 0 || stats_out == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*stats_out = runner->stats;
	const SparkStageRunnerState *st = (const SparkStageRunnerState *)runner->private_state;
	stats_out->lane_fatal = (st != 0 && st->streamed_failure != SPARK_STATUS_OK) ? 1u : 0u;
	return SPARK_STATUS_OK;
}

uint32_t SparkStageKvLayers(const SparkStageRunner *r)
{
	return (r != 0 && r->private_state != 0)
		? ((const SparkStageRunnerState *)r->private_state)->geometry.kv_layer_count : 0u;
}

static SparkStatus SrCheckKvShardMatch(
	const SparkStageRunnerState *state, const SparkStageRunnerKv *kv)
{
	const SparkKvShard want = state->geometry.kv_shard;
	const uint32_t sharded = want.degree > 1u ? 1u : 0u;
	const uint32_t got_sharded = kv->context_shard.degree > 1u ? 1u : 0u;
	const uint32_t diff = (kv->context_shard.degree != want.degree ||
		kv->context_shard.rank != want.rank ||
		kv->context_shard.grain != want.grain) ? 1u : 0u;
	if ( sharded != got_sharded || (sharded != 0u && diff != 0u) )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: KV attach refused: binding splits context %u/%u grain %u,"
			" the slice needs %u/%u grain %u\n",
			kv->context_shard.rank, kv->context_shard.degree, kv->context_shard.grain,
			sharded != 0u ? want.rank : 0u, sharded != 0u ? want.degree : 1u,
			sharded != 0u ? want.grain : 0u);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageRunnerAttachKv(SparkStageRunner *runner, const SparkStageRunnerKv *kv)
{
	if ( runner == 0 || runner->private_state == 0 || kv == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( StageRunnerCheckHealthy(state) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t p0_bad = (state->model_interface->attach_kv == 0 ||
		kv->layer_count != state->geometry.kv_layer_count ||
		kv->layer_page_bytes != state->geometry.kv_layer_page_bytes) ? 1u : 0u;
	const uint32_t p1_inner = (kv->second_pool == 0 ||
		kv->second_layer_page_bytes != state->geometry.kv_second_layer_page_bytes) ? 1u : 0u;
	const uint32_t p1_bad = (kv->second_layer_count != state->geometry.kv_second_layer_count ||
		(kv->second_layer_count != 0u && p1_inner != 0u)) ? 1u : 0u;
	if ( p0_bad != 0u || p1_bad != 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: KV attach refused: binding has %u layers of %" PRIu64
			"-byte pages, the slice needs %u of %" PRIu64 "\n",
			kv->layer_count, kv->layer_page_bytes,
			state->geometry.kv_layer_count, state->geometry.kv_layer_page_bytes);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	if ( SrCheckKvShardMatch(state, kv) != SPARK_STATUS_OK )
		return SPARK_STATUS_VALIDATION_FAILED;
	StageRunnerGraphDrop(state);
	const SparkStatus status = state->model_interface->attach_kv(state->model, kv);
	if ( status == SPARK_STATUS_OK )
	{
		state->kv_attached = 1u;
		StageRunnerMemoryMark(state, "kv_attached", 0u);
	}
	return status;
}

uint64_t SparkStageRunnerRecurrentBytes(const SparkStageRunner *r)
{
	return (r != 0 && r->private_state != 0)
		? ((const SparkStageRunnerState *)r->private_state)->geometry.recurrent_bytes : 0u;
}

SparkStatus SparkStageRunnerTapShape(
	const SparkStageRunner *r, uint32_t *hidden, uint32_t *total_layers)
{
	if ( r == 0 || r->private_state == 0 || hidden == 0 || total_layers == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	*hidden = s->geometry.tap_width != 0u ? s->geometry.tap_width : s->geometry.hidden;
	*total_layers = s->geometry.total_layers;
	return SPARK_STATUS_OK;
}

uint32_t SparkStageTapRow(const SparkStageRunner *r)
{
	return (r != 0 && r->private_state != 0)
		? ((const SparkStageRunnerState *)r->private_state)->tap_first_row : 0u;
}

const uint16_t *SparkStageRunnerTapRows(
	const SparkStageRunner *r, uint32_t step, uint32_t rows, uint64_t *row_stride_elements)
{
	if ( r == 0 || r->private_state == 0 || row_stride_elements == 0 )
		return 0;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	if ( s->tap_plan.capture == 0u || s->tap_last_steps == 0u ||
			step >= s->tap_last_steps || rows != s->tap_last_rows )
		return 0;
	*row_stride_elements = s->tap_plan.row_stride_elements;
	return s->tap_last_steps > 1u
		? s->tap_chain_host + (uint64_t)step * rows * s->tap_plan.row_stride_elements
		: s->tap_slab_host;
}

uint64_t SparkStageCaptureNs(SparkStageRunner *r)
{
	if ( r == 0 || r->private_state == 0 )
		return 0u;
	SparkStageRunnerState *s = (SparkStageRunnerState *)r->private_state;
	const uint64_t ns = s->capture_ns;
	s->capture_ns = 0u;
	return ns;
}

uint32_t SparkStageRunnerVerifyCapable(const SparkStageRunner *r)
{
	if ( r == 0 || r->private_state == 0 )
		return 0u;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	return (s->model_interface->keep_rows != 0 || s->geometry.recurrent_bytes == 0u) ? 1u : 0u;
}

uint32_t SparkStageTreeCapable(const SparkStageRunner *r)
{
	if ( r == 0 || r->private_state == 0 || SparkStageRunnerVerifyCapable(r) == 0u )
		return 0u;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	return (s->geometry.tree_verify != 0u && s->model_interface->keep_rows != 0 &&
		s->verify_path_rows != 0) ? 1u : 0u;
}

uint32_t SparkStageTreeGrain(const SparkStageRunner *r)
{
	if ( SparkStageTreeCapable(r) == 0u )
		return 0u;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	return s->geometry.tree_slot_grain != 0u
		? s->geometry.tree_slot_grain
		: s->geometry.kv_shard.grain * s->geometry.kv_shard.degree;
}

static SparkStatus SrValidateOneKeepPath(
	const SparkStageRunnerState *state, const uint32_t *path_rows,
	uint32_t begin, uint32_t end, uint32_t kept_count)
{
	if ( end < begin || kept_count != end - begin || kept_count == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = begin; i < end; i++ )
	{
		const uint32_t parent_bad = (i > begin &&
			state->verify_step.host_parent_rows != 0 &&
			state->verify_step.host_parent_rows[path_rows[i]] != path_rows[i - 1u]) ? 1u : 0u;
		if ( path_rows[i] >= state->verify_step.rows || parent_bad != 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SrValidateKeepPath(
	const SparkStageRunnerState *state, const uint32_t *path_rows,
	const uint32_t *path_begin, const uint32_t *kept, uint32_t sequences)
{
	const uint32_t meta_bad = (state->verify_pending == 0u ||
		sequences != state->verify_step.sequences ||
		state->model_interface->keep_rows == 0 || state->verify_path_rows == 0) ? 1u : 0u;
	if ( meta_bad != 0u || sequences > state->verify_kept_capacity ||
			path_begin[sequences] > state->verify_path_capacity ||
			path_begin[sequences] > state->verify_step.rows )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t s = 0u; s < sequences; s++ )
	{
		const SparkStatus st = SrValidateOneKeepPath(
			state, path_rows, path_begin[s], path_begin[s + 1u], kept[s]);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageRunnerKeepPath(
	SparkStageRunner *runner, const uint32_t *path_rows,
	const uint32_t *path_begin, const uint32_t *kept, uint32_t sequences)
{
	SparkStageRunnerStep keep_step;
	const uint32_t bad_runner = (runner == 0 || runner->private_state == 0) ? 1u : 0u;
	const uint32_t bad_ptrs = (path_rows == 0 || path_begin == 0 || kept == 0) ? 1u : 0u;
	if ( bad_runner != 0u || bad_ptrs != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( StageRunnerCheckHealthy(state) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus check = SrValidateKeepPath(state, path_rows, path_begin, kept, sequences);
	if ( check != SPARK_STATUS_OK )
		return check;
	state->verify_pending = 0u;
	keep_step = state->verify_step;
	keep_step.sequence_row_indices = state->verify_path_rows;
	keep_step.sequence_row_begin = state->verify_path_begin;
	return StageRunnerKeepRun(state, &keep_step, kept, path_rows, path_begin, sequences);
}

SparkStatus SparkStageRunnerKeepRows(
	SparkStageRunner *runner, const uint32_t *kept, uint32_t sequences)
{
	if ( runner == 0 || runner->private_state == 0 || kept == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( StageRunnerCheckHealthy(state) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( state->verify_pending == 0u || sequences != state->verify_step.sequences )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	state->verify_pending = 0u;
	if ( state->model_interface->keep_rows == 0 )
		return state->geometry.recurrent_bytes == 0u ? SPARK_STATUS_OK : SPARK_STATUS_UNSUPPORTED;
	if ( sequences > state->verify_kept_capacity )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return StageRunnerKeepRun(state, &state->verify_step, kept, 0, 0, sequences);
}

SparkStatus SparkStageRunnerCheck(SparkStageRunner *runner)
{
	if ( runner == 0 || runner->private_state == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( StageRunnerCheckHealthy(state) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( state->route_fault_host != 0 && *(volatile uint32_t *)state->route_fault_host != 0u )
	{
		*(volatile uint32_t *)state->route_fault_host = 0u;
		fprintf(stderr,
			"sparkpipe_stage_runner: step failed:"
			" a router row held fewer finite scores than the experts it routes to\n");
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return state->model_interface->check != 0
		? state->model_interface->check(state->model) : SPARK_STATUS_OK;
}

SparkStatus SparkStageRunnerRecurrentCopy(SPARK_STAGE_RECURRENT_COPY_PARAMS)
{
	if ( runner == 0 || runner->private_state == 0 || buffer == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( StageRunnerCheckHealthy(state) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( state->model_interface->recurrent_copy == 0 ||
			bytes != state->geometry.recurrent_bytes ||
			(queue != 0 && queue != state->queue) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return state->model_interface->recurrent_copy(
		state->model, to_buffer, slot, buffer, bytes, queue != 0 ? (void *)state->stream : 0);
}

SparkStatus SparkStageRunnerPackIdentity(
	const SparkStageRunner *runner, uint8_t *digest, uint32_t digest_bytes)
{
	if ( runner == 0 || runner->private_state == 0 || digest == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkStageRunnerState *state = (const SparkStageRunnerState *)runner->private_state;
	if ( state->lazy_pack == 0 || digest_bytes != sizeof(state->lazy_pack->pack_sha256) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memcpy(digest, state->lazy_pack->pack_sha256, digest_bytes);
	return SPARK_STATUS_OK;
}

const void *SparkStageRunnerProbeBuffers(const SparkStageRunner *r)
{
	if ( r == 0 || r->private_state == 0 )
		return 0;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	return s->model_interface->probe_buffers != 0 ? s->model_interface->probe_buffers(s->model) : 0;
}

void *SparkStageRunnerModel(const SparkStageRunner *r)
{
	return (r != 0 && r->private_state != 0)
		? ((const SparkStageRunnerState *)r->private_state)->model : 0;
}

SparkDeviceQueue *SparkStageRunnerQueue(const SparkStageRunner *r)
{
	return (r != 0 && r->private_state != 0)
		? ((const SparkStageRunnerState *)r->private_state)->queue : 0;
}

uint32_t SparkStageRunnerImplementationFlags(void)
{
	return 0u;
}

static void sr_free_runner_buffers(SparkStageRunnerState *state)
{
	while ( state->layer_events_created != 0u )
		(void)SparkGpuEventDestroy(state->layer_event[--state->layer_events_created]);
	while ( state->round_events_created != 0u )
		(void)SparkGpuEventDestroy(state->round_event[--state->round_events_created]);
	void *host_frees[] = {
		state->deferred_tokens, state->step_frame, state->stray_head_bits, state->stray_seen_bits,
		state->prefetch_host_pool, state->prefetch_pool_used,
		state->layer_event, state->layer_host_ns, state->layer_round_ms, state->layer_gpu_ms,
		state->layer_enqueue_ms, state->layer_lag_ms, state->lease_keys, state->group_offset_host
	};
	for ( uint32_t i = 0u; i < sizeof(host_frees) / sizeof(host_frees[0]); ++i )
		sr_free_mem(host_frees[i]);
	void *pinned_frees[] = {
		state->route_fault_host, state->output_token_host, state->output_score_host,
		state->token_ids_host, state->distribution_rows_host,
		state->distribution_positions_host, state->distribution_rules_host
	};
	for ( uint32_t i = 0u; i < sizeof(pinned_frees) / sizeof(pinned_frees[0]); ++i )
		(void)SparkGpuFreeHost(pinned_frees[i]);
	void *gpu_frees[] = {
		state->distribution_rows, state->distribution_positions, state->distribution_rules,
		state->distribution_logprobs, state->distribution_hidden, state->distribution_normed,
		state->distribution_logits, state->distribution_gathered,
		state->verify_kept, state->verify_path_rows, state->verify_path_begin,
		state->chain_step_device, state->head_certified_fp8_payload,
		state->head_certified_fp8_scale_f32, state->head_certified_fp8_norm_f32,
		state->head_certified_scratch, state->head_certified_candidates, state->head_screened_count,
		state->hidden, state->head_normed, state->embed_table, state->head_maxloc,
		state->head_hidden, state->head_token, state->head_score,
		state->head_candidate_token, state->head_candidate_score,
		state->output_token, state->output_score, state->positions,
		state->token_ids_device, state->context_length,
		state->sequence_of_row, state->recurrent_index
	};
	for ( uint32_t i = 0u; i < sizeof(gpu_frees) / sizeof(gpu_frees[0]); ++i )
		(void)SparkGpuFree(gpu_frees[i]);
}

static uint32_t sr_teardown_collective_and_pack(SparkStageRunnerState *state)
{
	if ( state->device_collective_created != 0 )
	{
		SparkTpDeviceCollectiveDestroy(&state->device_collective);
		if ( state->device_collective.implementation != 0 )
			return 0u;
		if ( state->sum_share != 0 )
			(void)SparkGpuFree(state->sum_share);
		state->sum_share = 0;
		state->sum_share_elements = 0u;
		state->device_collective_created = 0;
	}
	if ( state->lease_sets != 0 &&
			(SparkStageRunnerReleaseLease(state) != SPARK_STATUS_OK ||
			 SparkWeightdLeaseSetsDestroy(state->lease_sets) != SPARK_STATUS_OK) )
		return 0u;
	state->lease_sets = 0;
	if ( state->lazy_pack != 0 )
	{
		if ( SparkWeightdLazyPackDestroy(state->lazy_pack) != SPARK_STATUS_OK )
			return 0u;
		state->lazy_pack = 0;
	}
	return 1u;
}

void SparkStageRunnerDestroy(SparkStageRunner *runner)
{
	if ( runner == 0 || runner->private_state == 0 )
		return;
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	StageRunnerGraphDrop(state);
	if ( state->queue != 0 )
		(void)SparkDeviceQueueDestroy(state->queue);
	state->queue = 0;
	StageRunnerDestroyLanes(state);
	StageRunnerGraphPrefetchFree(state);
	StageRunnerTapFree(state);
	SparkStageRunnerStrayReport(state);
	if ( sr_teardown_collective_and_pack(state) == 0u )
		return;
	if ( state->mesh_mapping != 0 && munmap(state->mesh_mapping, (size_t)state->mesh_mapping_bytes) == 0 )
		state->mesh_mapping = 0;
	if ( state->switch_tokens != 0 && SparkGpuFree(state->switch_tokens) == SPARK_GPU_SUCCESS )
		state->switch_tokens = 0;
	if ( state->model != 0 )
		state->model_interface->close(state->model);
	state->model = 0;
	sr_free_runner_buffers(state);
	sr_free_mem(state);
	runner->private_state = 0;
}
