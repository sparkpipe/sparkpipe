#pragma once

static inline void *k3_model_alloc(size_t n, size_t s)
{
	return calloc(n, s);
}

static inline char *k3_model_dup_alloc(const char *s)
{
	return strdup(s);
}

static inline void k3_model_free(void *x)
{
	free(x);
}

static int32_t K3LoadExpertPair(SparkK3Pack *pack, uint32_t layer, SparkK3PackEntry w[2])
{
	char name[SPARK_K3_PACK_MAX_NAME_BYTES];
	snprintf(name, sizeof(name), "model.layers.%u.expert_w1_weight", layer);
	int32_t h1 = SparkK3PackLoadEntry(pack, name, &w[0]) == SPARK_STATUS_OK;
	snprintf(name, sizeof(name), "model.layers.%u.expert_w2_weight", layer);
	int32_t h2 = SparkK3PackLoadEntry(pack, name, &w[1]) == SPARK_STATUS_OK;
	return h1 != h2 ? -1 : h1;
}

static SparkStatus K3CheckRange(
	const SparkK3Pack *pack, const SparkWeightdManifest *m,
	const SparkWeightdRangeGroup *g, const SparkK3PackEntry w[2], uint32_t e)
{
	if ( g->expert != e || g->range_count != 2u )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	for ( uint32_t r = 0u; r < 2u; ++r )
	{
		uint64_t eb = w[r].bytes / pack->config.experts;
		const SparkWeightdRange *rng = &m->ranges[g->first_range + r];
		uint64_t want = pack->payload_base + w[r].payload_offset + (uint64_t)e * eb;
		if ( rng->offset != want || rng->bytes != eb )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( rng->kind != r || rng->layer != g->layer || rng->expert != e )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus K3CheckLayerGroup(
	SparkK3Pack *pack, const SparkWeightdManifest *m, uint32_t layer, uint32_t *grp_idx)
{
	SparkK3PackEntry w[2];
	int32_t hp = K3LoadExpertPair(pack, layer, w);
	if ( hp < 0 )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( hp == 0 )
		return SPARK_STATUS_OK;
	uint32_t ex = pack->config.experts;
	if ( w[0].bytes % ex != 0u || w[1].bytes % ex != 0u )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	for ( uint32_t e = 0u; e < ex; ++e )
	{
		const SparkWeightdRangeGroup *g = &m->groups[*grp_idx + e];
		if ( g->layer != layer || K3CheckRange(pack, m, g, w, e) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	*grp_idx += ex;
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelManifestCheck(void *model, const SparkWeightdManifest *m)
{
	SparkK3Pack *pack = &((SparkK3ModelState *)model)->module.pack;
	uint32_t grp_idx = 0u, end = pack->config.first_layer + pack->config.layers;
	if ( m->group_count == 0u || m->range_count < m->group_count )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	for ( uint32_t l = pack->config.first_layer; l < end; ++l )
	{
		SparkStatus s = K3CheckLayerGroup(pack, m, l, &grp_idx);
		if ( s != SPARK_STATUS_OK )
			return s;
	}
	if ( grp_idx != m->group_count )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static uint32_t K3RunnerAttentionRows(const SparkStageRunnerConfiguration *cfg)
{
	uint32_t max_rows = cfg->max_input_row_count, deg = cfg->tp_degree > 1u ? cfg->tp_degree : 1u;
	uint32_t unpaired = 2u * K3_RUNNER_PAIR_MIN_ROWS - 1u;
	uint32_t half = ((max_rows + 1u) / 2u + deg - 1u) / deg * deg;
	uint32_t rows = cfg->max_shared_row_count ? cfg->max_shared_row_count : max_rows;
	if ( half > rows )
		rows = half;
	if ( unpaired > rows )
		rows = unpaired;
	return rows < max_rows ? rows : max_rows;
}

static SparkStatus K3CheckBudget(
	const SparkK3ModelState *st, const SparkStageRunnerConfiguration *cfg, uint32_t att_rows)
{
	uint32_t pair_ok = cfg->tp_degree >= 2u && st->has_collective && st->deferred;
	if ( att_rows < cfg->max_input_row_count && (!pair_ok || st->layer_collective_override) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( !cfg->state_budget_bytes )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkK3RankStateBytes sp = { 0 };
	if ( !SparkK3RankStateBytesFor(st->module.sizing.kda_layer_count,
			cfg->max_active_sequence_count, cfg->tp_degree, &sp) || sp.total > cfg->state_budget_bytes )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus K3RunnerCreateDispatch(
	SparkK3ModelState *st, const SparkStageRunnerConfiguration *cfg)
{
	uint32_t att_rows = K3RunnerAttentionRows(cfg);
	SparkStatus bs = K3CheckBudget(st, cfg, att_rows);
	if ( bs != SPARK_STATUS_OK )
		return bs;
	SparkK3ScratchWidths widths;
	if ( SparkK3DispatchScratchWidths(&st->module.pack, st->module.sizing.first_layer,
			st->module.sizing.layer_count, cfg->tp_degree, &widths) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	st->position_capacity = cfg->kv_pages_per_sequence * K3_KV_PAGE_SLOTS;
	if ( SparkK3DispatchCreate(&st->dispatch, &st->module.sizing,
			cfg->max_active_sequence_count, cfg->max_input_row_count, att_rows,
			cfg->kv_pages_per_sequence, st->kv_page_bytes, cfg->tp_degree, cfg->tp_rank,
			&widths, 0) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkK3DispatchEnableVerify(&st->dispatch, SPARK_K3_SERVING_VERIFY_ROWS) != SPARK_K3_DISPATCH_OK ||
			st->dispatch.state_bytes.total + st->dispatch.scratch_bytes > cfg->state_budget_bytes )
	{
		SparkK3DispatchDestroy(&st->dispatch);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static int32_t K3ModelLazyAcquire(void *context, uint32_t layer, void *buffers_void, void *stream)
{
	SparkK3ModelState *st = context;
	K3LayerBuffers *b = buffers_void;
	const void *w1 = 0, *w2 = 0;
	if ( !st || !b || layer >= K3_LAYERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus s = st->services->expert_weights_ahead(
		st->services->context, layer, st->rows * K3_TOP_K, &w1, &w2);
	if ( s == SPARK_STATUS_PENDING )
	{
		if ( SparkGpuStreamSynchronize((SparkGpuStream)stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		s = st->services->expert_weights(
			st->services->context, layer, b->group_row_offset, st->rows * K3_TOP_K, &w1, &w2);
	}
	if ( s != SPARK_STATUS_OK )
		return s;
	b->expert_w1_weight = w1;
	b->expert_w2_weight = w2;
	return LM_LAUNCH_OK;
}

static void K3ModelLazyRelease(void *ctx, uint32_t layer)
{
	SparkK3ModelState *st = ctx;
	st->services->layer_done(st->services->context, layer);
}

static SparkStatus K3ModelEntry(
	SparkK3ModelState *st, const char *name, uint64_t *off, uint64_t *bytes, uint32_t *rows)
{
	SparkK3PackEntry e;
	if ( SparkK3PackLoadEntry(&st->module.pack, name, &e) != SPARK_STATUS_OK || e.shape_count < 1u )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	*off = st->module.pack.payload_base + e.payload_offset;
	*bytes = e.bytes;
	if ( rows )
		*rows = (uint32_t)e.shape[0];
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelExpertOffsets(SparkK3ModelState *st)
{
	uint32_t count = 0u, end = st->module.pack.config.first_layer + st->module.pack.config.layers;
	for ( uint32_t l = st->module.pack.config.first_layer; l < end; ++l )
	{
		SparkK3PackEntry w[2];
		int32_t hp = K3LoadExpertPair(&st->module.pack, l, w);
		if ( hp < 0 )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( hp == 0 )
			continue;
		st->layer_w1_offset[l] = st->module.pack.payload_base + w[0].payload_offset;
		st->layer_w2_offset[l] = st->module.pack.payload_base + w[1].payload_offset;
		count++;
	}
	return count ? SPARK_STATUS_OK : SPARK_STATUS_PARSE_ERROR;
}

static SparkStatus K3ModelIndexEntry(
	SparkK3ModelState *st, uint32_t layer, const char *field, uint32_t rows, uint32_t cols)
{
	char name[SPARK_K3_PACK_MAX_NAME_BYTES];
	SparkK3PackEntry e;
	snprintf(name, sizeof(name), "model.layers.%u.%s", layer, field);
	if ( SparkK3PackLoadEntry(&st->module.pack, name, &e) != SPARK_STATUS_OK || e.kind != SPARK_K3_PACK_KIND_BF16 )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if ( e.shape_count != (cols ? 2u : 1u) || e.shape[0] != rows || (cols && e.shape[1] != cols) )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	return SPARK_STATUS_OK;
}

static SparkStatus K3CheckIndexLayer(
	SparkK3ModelState *st, const K3LayerWeights *w, uint32_t layer, uint32_t *latent, uint32_t *indexed)
{
	uint32_t f = !!w->mla_index_query_weight + !!w->mla_index_key_weight +
		!!w->mla_index_head_weight + !!w->mla_index_norm_weight + !!w->mla_index_norm_bias;
	if ( K3_LAYER_KIND(layer) != LM_LAYER_LATENT )
		return f ? SPARK_STATUS_VALIDATION_FAILED : SPARK_STATUS_OK;
	(*latent)++;
	if ( !f )
		return SPARK_STATUS_OK;
	if ( f != 5u ||
			K3ModelIndexEntry(st, layer, "mla_index_query_weight", K3_INDEX_QUERY, K3_Q_LORA_RANK) ||
			K3ModelIndexEntry(st, layer, "mla_index_key_weight", K3_INDEX_DIM, K3_HIDDEN) )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if ( K3ModelIndexEntry(st, layer, "mla_index_head_weight", K3_INDEX_HEADS, K3_HIDDEN) ||
			K3ModelIndexEntry(st, layer, "mla_index_norm_weight", K3_INDEX_DIM, 0u) ||
			K3ModelIndexEntry(st, layer, "mla_index_norm_bias", K3_INDEX_DIM, 0u) )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	(*indexed)++;
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelIndexer(SparkK3ModelState *st)
{
	SparkK3Dispatch *d = &st->dispatch;
	uint32_t latent = 0u, indexed = 0u;
	for ( uint32_t i = 0u; i < d->layer_count; i++ )
		if ( K3CheckIndexLayer(st, &d->weights[i], d->first_layer + i, &latent, &indexed) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if ( (indexed && indexed != latent) || (!indexed != !SPARK_K3_SERVING_INDEXER) )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if ( !indexed )
		return SPARK_STATUS_OK;
	return SparkK3DispatchEnableIndex(d) == SPARK_K3_DISPATCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static void K3ModelClose(void *model)
{
	SparkK3ModelState *st = model;
	if ( !st )
		return;
	void *g[12] = { st->fused_device, st->row_share_device, st->route_expert, st->route_packed_row,
		st->route_source_token, st->route_weight, st->group_row_offset, st->group_tile_prefix_w1,
		st->group_tile_prefix_w2, st->dense_row_offset, st->dense_tile_prefix, st->kda_snapshots };
	if ( st->pair_fence )
		(void)SparkGpuEventDestroy(st->pair_fence);
	for ( uint32_t i = 0u; i < 12u; ++i )
		SparkGpuFree(g[i]);
	for ( uint32_t i = 0u; i < 2u; ++i )
		if ( st->pair_stream[i] )
			(void)SparkGpuStreamDestroy(st->pair_stream[i]);
	K3StreamedDestroy(st->streamed);
	k3_model_free(st->rank_pack_path);
	if ( st->dispatch.buffers )
		SparkK3DispatchDestroy(&st->dispatch);
	SparkK3ModuleDestroy(&st->module);
	k3_model_free(st);
}

static void K3FillGeometry(const SparkK3ModelState *st, SparkStageRunnerModelGeometry *geom)
{
	*geom = (SparkStageRunnerModelGeometry){
		.hidden = K3_HIDDEN, .vocab = st->module.pack.config.vocab, .total_layers = K3_LAYERS,
		.first_layer = st->module.sizing.first_layer, .layer_count = st->module.sizing.layer_count,
		.rms_epsilon = K3_RMS_EPSILON, .sideband_bytes_per_row = SPARK_K3_RESIDUAL_BANK_BYTES_PER_ROW,
		.pack_bytes = st->module.pack.file_bytes, .kv_layer_count = st->dispatch.mla_count,
		.kv_layer_page_bytes = K3_GLOBAL_KV_PAGE_BYTES,
#if SPARK_K3_SERVING_INDEXER != 0
		.kv_second_layer_count = st->dispatch.mla_count,
		.kv_second_layer_page_bytes = K3_INDEX_KV_PAGE_BYTES,
		.sparse_context_threshold = K3_INDEX_TOPK,
#endif
		.kv_shard = st->tp_degree > 1u ? st->dispatch.buffers->kv_shard : SparkK3KvShardContext(0u, 1u),
		.recurrent_bytes = K3ModelRecurrentBytes(st), .tree_verify = st->dispatch.replay_rows != 0u,
		.experts = K3_EXPERTS, .top_k = K3_TOP_K,
		.expert_w1_offset = st->layer_w1_offset, .expert_w2_offset = st->layer_w2_offset
	};
}

static SparkStatus K3ModelOpen(
	const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	const SparkStageRunnerConfiguration *cfg = req->configuration;
	if ( cfg->stage_count != 1u && cfg->stage_count != 4u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkK3ModelState *st = k3_model_alloc(1u, sizeof(*st));
	if ( !st )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*model = st;
	uint32_t deg = cfg->tp_degree > 1u ? cfg->tp_degree : 1u;
	uint32_t sidx = cfg->stage_index % SPARK_K3_PP_STAGE_COUNT;
	st->services = req->services;
	st->tp_degree = cfg->tp_degree;
	st->tp_rank = cfg->tp_rank;
	st->owns_embedding = !cfg->stage_index;
	st->owns_final_head = cfg->stage_index + 1u == cfg->stage_count;
	st->has_collective = cfg->device_collective != 0;
	st->deferred = cfg->device_collective &&
		cfg->device_collective->wait_mode == SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE;
	st->layer_collective_override = cfg->layer_collective_override;
	st->layer_collective_context = cfg->layer_collective_context;
	st->streamed_config = cfg->streamed_prefill;
	st->execution_stream = (SparkGpuStream)req->stream;
	if ( st->streamed_config.node_rows )
	{
		st->rank_pack_path = cfg->rank_pack_path ? k3_model_dup_alloc(cfg->rank_pack_path) : 0;
		if ( !st->rank_pack_path )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	st->kv_page_bytes = cfg->kv_page_bytes ? cfg->kv_page_bytes : K3_GLOBAL_KV_PAGE_BYTES / deg;
	for ( uint32_t i = 0u; i < K3_RUNNER_TP_CONTEXT_POOL_DEPTH; ++i )
	{
		st->tp_context_pool[i].owner = st;
		st->tp_context_pool[i].pool_next = st->tp_context_free_head;
		st->tp_context_free_head = &st->tp_context_pool[i];
	}
	uint32_t fl = cfg->stage_count == 4u ? SPARK_K3_PP_STAGE_FIRST(sidx) : SPARK_K3_MODULE_DERIVE_SLICE;
	uint32_t lc = cfg->stage_count == 4u ? SPARK_K3_PP_STAGE_LAYERS(sidx) : SPARK_K3_MODULE_DERIVE_SLICE;
	SparkStatus s = SparkK3ModuleInitialize(&st->module, cfg->rank_pack_path, fl, lc);
	if ( s == SPARK_STATUS_OK )
		s = K3RunnerCreateDispatch(st, cfg);
	if ( s == SPARK_STATUS_OK )
		K3FillGeometry(st, geom);
	return s;
}

static SparkStatus K3ModelCreateStreamed(SparkK3ModelState *st)
{
	uint64_t vo = 0u, vb = 0u;
	uint32_t vr = 0u;
	SparkStatus s = K3ModelEntry(st, "model.embed_tokens.weight", &vo, &vb, &vr);
	return s == SPARK_STATUS_OK
		? K3StreamedCreate(&st->streamed_config, &st->dispatch, &st->module,
			st->rank_pack_path, st->lazy_pack, st->tp_rank, vo, vb, vr, &st->streamed)
		: s;
}

static SparkStatus K3ModelStreamedPrefill(
	void *model, const SparkStageRunnerStreamedPrefill *req, const SparkStageRunnerServices *services)
{
	SparkK3ModelState *st = model;
	if ( !st->streamed_config.node_rows )
	{
		fprintf(stderr,
			"sparkpipe_k3: streamed prefill is not configured for this lane (stage config streamed_prefill)\n");
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	SparkStatus s = !st->streamed ? K3ModelCreateStreamed(st) : SPARK_STATUS_OK;
	if ( s == SPARK_STATUS_OK )
		s = K3StreamedRun(st->streamed, req, services, st->execution_stream);
	if ( st->streamed_config.expert_pool_cap_bytes && st->streamed )
	{
		if ( SparkGpuStreamSynchronize(st->execution_stream) != SPARK_GPU_SUCCESS ||
				SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		K3StreamedDestroy(st->streamed);
		st->streamed = 0;
	}
	return s;
}

static uint32_t K3RunnerPairRows(uint32_t rows, uint32_t deg, uint32_t att)
{
	uint32_t half = rows / 2u;
	uint32_t al[2] = { deg >= 32u && !(deg & 31u) ? deg : 32u, deg >= 8u && !(deg & 7u) ? deg : 8u };
	for ( uint32_t i = 0u; i < 2u; ++i )
	{
		uint32_t s = ((half + al[i] - 1u) / al[i]) * al[i];
		if ( s < rows && s <= att && rows - s <= att )
			return s;
		s = (half / al[i]) * al[i];
		if ( s && s < rows && s <= att && rows - s <= att )
			return s;
	}
	return half;
}

static uint32_t K3StepContext(const SparkK3ModelState *st, const SparkStageRunnerStep *step, SparkGpuStream gs)
{
	SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
	uint32_t ctx = 0u;
	if ( !step->host_positions || SparkGpuStreamIsCapturing(gs, &cap) != SPARK_GPU_SUCCESS ||
			cap != SPARK_GPU_CAPTURE_STATUS_NONE )
		return step->context && step->context < st->position_capacity ? step->context : st->position_capacity;
	for ( uint32_t r = 0u; r < step->rows; ++r )
		if ( step->host_positions[r] + 1u > ctx )
			ctx = step->host_positions[r] + 1u;
	return ctx;
}

static SparkStatus K3ModelSideband(STAGE_SIDEBAND_SIG)
{
	K3LayerBuffers *b = ((SparkK3ModelState *)model)->dispatch.buffers;
	SparkGpuStream gs = (SparkGpuStream)stream;
	if ( to_buffer )
		return (buffer && K3RunnerCopy(buffer, b->attnres_bank_bf16, bytes, gs) == SPARK_GPU_SUCCESS)
			? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	if ( (buffer && K3RunnerCopy(b->attnres_bank_bf16, buffer, bytes, gs) != SPARK_GPU_SUCCESS) ||
			K3RunnerCopy(
				b->attnres_partial_bf16, hidden, (uint64_t)rows * K3_HIDDEN * sizeof(uint16_t), gs) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelAttachKv(void *model, const SparkStageRunnerKv *kv)
{
	SparkK3ModelState *st = model;
	uint32_t bad2 = kv->second_pool &&
		(kv->second_layer_count != st->dispatch.mla_count || kv->second_layer_page_bytes != K3_INDEX_KV_PAGE_BYTES);
	if ( bad2 || SparkK3DispatchAttachKv(&st->dispatch, kv->pool, kv->layer_stride_bytes, kv->second_pool,
				kv->second_layer_stride_bytes, kv->page_table, kv->page_table_stride,
				kv->pool_page_count, kv->sequence_count) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelRecurrentCopy(STAGE_MODEL_REC_COPY_SIG)
{
	SparkK3ModelState *st = model;
	SparkK3KdaRankLayout l;
	if ( !SparkK3KdaRankLayoutFor(st->dispatch.tp_degree, &l) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const CudaStageRecurrent parts[SPARK_K3_SLOT_POOLS] = {
		{ st->dispatch.kda_state_pool, l.state_slot_bytes, st->dispatch.kda_count },
		{ (uint8_t *)st->dispatch.kda_q_window_pool, l.qk_window_slot_bytes, st->dispatch.kda_count },
		{ (uint8_t *)st->dispatch.kda_k_window_pool, l.qk_window_slot_bytes, st->dispatch.kda_count },
		{ (uint8_t *)st->dispatch.kda_v_window_pool, l.v_window_slot_bytes, st->dispatch.kda_count }
	};
	return CudaStageRecurrentCopy("sparkpipe_k3", parts, SPARK_K3_SLOT_POOLS,
		st->dispatch.sequences, to_buffer, slot, buffer, bytes, stream);
}

static SparkStatus K3ModelResetSlot(void *model, uint32_t slot, SparkDeviceQueue *stream)
{
	SparkK3ModelState *st = model;
	int32_t s = SparkK3DispatchResetSlot(&st->dispatch, slot, st->tp_degree, (SparkGpuStream)stream);
	if ( s == SPARK_K3_DISPATCH_OK )
		return SPARK_STATUS_OK;
	return s == SPARK_K3_DISPATCH_ERR_ARGUMENT ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_IO_ERROR;
}

static const void *K3ModelProbeBuffers(void *model)
{
	return ((SparkK3ModelState *)model)->dispatch.buffers;
}

static void K3ModelReport(void *model, uint32_t rank)
{
	const SparkK3Dispatch *d = &((const SparkK3ModelState *)model)->dispatch;
	fprintf(stderr,
		"K3-STEP-TIMING rank=%u mla_gather_waves=%" PRIu64 " mla_scatter_waves=%" PRIu64
		" mla_mha_waves=%" PRIu64 " pair_waves=%" PRIu64 "\n",
		rank, (uint64_t)d->mla_gather_waves, (uint64_t)d->mla_scatter_waves,
		(uint64_t)d->mla_mha_waves, (uint64_t)d->pair_waves);
}

static uint32_t K3ModelGraphKey(void *model, const SparkStageRunnerStep *s)
{
	(void)model;
	return !s->last_rows_only && !s->commit && s->sequences == 1u &&
		s->rows > 1u && s->rows <= SPARK_STAGE_RUNNER_GRAPH_ROWS ? 2u : 1u;
}

static SparkStatus K3KeepMoveTree(
	SparkK3ModelState *st, const SparkStageRunnerStep *step, const uint32_t *kept, SparkGpuStream gs)
{
	SparkKvShard shard = st->tp_degree > 1u ? st->dispatch.buffers->kv_shard : SparkK3KvShardContext(0u, 1u);
	if ( step->sequences != 1u || !step->slots || !step->sequence_of_row || !step->sequence_row_indices )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t l = 0u; l < st->dispatch.mla_count; ++l )
	{
		LmKvShardView mv = { .pages = st->dispatch.mla_cache[l], .shard = shard };
		if ( LmKvShardPathMoveLaunchC(mv, step->sequence_of_row, step->sequence_row_indices, kept, step->slots,
					step->rows, K3_GLOBAL_KV_SLOT_BYTES / 2u, K3_GLOBAL_KV_PAGE_SLOTS,
					K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, gs) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		if ( st->dispatch.indexed && st->dispatch.index_cache )
		{
			LmKvShardView iv = { .pages = st->dispatch.index_cache[l], .shard = shard };
			if ( LmKvShardPathMoveLaunchC(iv, step->sequence_of_row, step->sequence_row_indices, kept, step->slots,
						step->rows, K3_INDEX_DIM, K3_INDEX_KV_PAGE_SLOTS,
						K3_INDEX_KV_PAGE_BYTES, K3_INDEX_KV_SLOT_BYTES, gs) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SparkGpuPeekAtLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus K3ModelKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream)
{
	SparkK3ModelState *st = model;
	SparkGpuStream gs = (SparkGpuStream)stream;
	if ( SparkK3DispatchKeep(&st->dispatch, step->sequence_row_begin, step->sequence_row_indices,
				step->recurrent_index, kept, step->sequences, step->rows, step->multiprocessors, gs) != SPARK_K3_DISPATCH_OK )
	{
		fprintf(stderr, "sparkpipe_k3: verify keep failed rows=%u sequences=%u\n", step->rows, step->sequences);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return step->tree ? K3KeepMoveTree(st, step, kept, gs) : SPARK_STATUS_OK;
}

static SparkStatus K3ModelTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	SparkK3ModelState *st = model;
	K3SliceState *sl = st->dispatch.slice_state;
	if ( !sl || st->module.pack.config.first_layer || st->module.pack.config.layers != K3_LAYERS )
	{
		fprintf(stderr, "sparkpipe_k3: taps need the whole layer stack on every rank\n");
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return CudaStageTapPlanApplyC(
		"sparkpipe_k3", 0, plan, sl->tap_output, K3_LAYERS, &sl->tap_slab, &sl->tap_row_stride, &sl->tap_active);
}

static SparkStatus K3ModelCheck(void *model)
{
	const SparkK3ModelState *st = model;
	if ( !st )
		return SPARK_STATUS_OK;
	uint32_t n = st->dispatch.mla_count ? st->dispatch.mla_count : 1u;
	SparkStatus s = CudaStageCheckKvErrorN("sparkpipe_k3", st->dispatch.access_error_host, n);
	return (s == SPARK_STATUS_OK && st->dispatch.indexed)
		? CudaStageCheckKvErrorN("sparkpipe_k3_index", st->dispatch.index_access_error_host, st->dispatch.mla_count)
		: s;
}
