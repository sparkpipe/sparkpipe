#pragma once

typedef struct K3DimSpec {
	uint32_t layer;
	const char *name;
	uint32_t *dst;
	uint16_t axis, rank;
} K3DimSpec;
static int32_t K3LoadDimSpecs(SparkK3Pack *pack, const K3DimSpec *sp, uint32_t n)
{
	for ( uint32_t i = 0u; i < n; ++i ) {
		char nm[96];
		SparkK3PackEntry e;
		if ( sp[i].layer == SPARK_K3_SLICE_NO_LAYER ) continue;
		snprintf(nm, sizeof(nm), "model.layers.%u.%s", sp[i].layer, sp[i].name);
		if ( SparkK3PackLoadEntry(pack, nm, &e) || e.shape_count < sp[i].rank || !e.shape[sp[i].axis] ) {
			fprintf(stderr, "sparkpipe_k3: rank dimension missing %s\n", nm);
			return SPARK_K3_DISPATCH_ERR_BIND;
		}
		*sp[i].dst = (uint32_t)e.shape[sp[i].axis];
	}
	return SPARK_K3_DISPATCH_OK;
}
static int32_t K3PackRankDims(SparkK3Pack *pack, uint32_t first_layer, uint32_t layer_count, K3LayerBuffers *b)
{
	SparkK3SliceKindLayers kinds;
	SparkK3SliceKindLayersFor(first_layer, layer_count, &kinds);
	const K3DimSpec specs[] = {
		{ kinds.kda, "kda_qkv_beta_weight", &b->kda_qkvb_rows, 0u, 2u },
		{ kinds.kda, "kda_gate_weight", &b->kda_gate_rows, 0u, 2u },
		{ kinds.kda, "kda_decay_up_weight", &b->kda_decay_up_rows, 0u, 2u },
		{ kinds.kda, "kda_out_weight", &b->kda_out_input, 1u, 2u },
		{ kinds.mla, "mla_q_up_weight", &b->mla_q_up_rows, 0u, 2u },
		{ kinds.mla, "mla_gate_weight", &b->mla_gate_rows, 0u, 2u },
		{ kinds.mla, "mla_out_weight", &b->mla_out_input, 1u, 2u },
		{ kinds.routed, "routed_down_weight", &b->routed_down_rows, 0u, 2u },
		{ kinds.routed, "routed_up_weight", &b->routed_up_input, 1u, 2u },
		{ kinds.routed, "expert_w1_weight", &b->expert_w1_output, 1u, 2u },
		{ kinds.routed, "shared_w1_weight", &b->shared_w1_rows, 0u, 2u },
		{ kinds.routed, "shared_w2_weight", &b->shared_w2_input, 1u, 2u },
		{ kinds.routed, "expert_w2_weight", &b->expert_w2_input, 2u, 3u },
		{ kinds.dense, "dense_gate_up_weight", &b->dense_gate_up_rows, 0u, 2u },
		{ kinds.dense, "dense_down_weight", &b->dense_down_input, 1u, 2u }
	};
	if ( K3LoadDimSpecs(pack, specs, (uint32_t)(sizeof(specs) / sizeof(specs[0]))) != SPARK_K3_DISPATCH_OK )
		return SPARK_K3_DISPATCH_ERR_BIND;
	if ( b->kda_qkvb_rows ) b->kda_heads_rank = b->kda_qkvb_rows / 385u;
	if ( b->mla_gate_rows ) b->mla_heads_rank = b->mla_gate_rows / K3_V_HEAD_DIM;
	return SPARK_K3_DISPATCH_OK;
}

int32_t K3DispWidths(SparkK3Pack *pack, uint32_t first_layer, uint32_t layer_count,
	uint32_t tp_degree, SparkK3ScratchWidths *widths)
{
	if ( pack == 0 || widths == 0 || layer_count == 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	K3LayerBuffers dims_buf = { 0 };
	K3LayerBuffers *dims = &dims_buf;
	dims->tp_sharded = tp_degree > 1u ? 1u : 0u;
	int32_t status = K3PackRankDims(pack, first_layer, layer_count, dims);
	if ( status == SPARK_K3_DISPATCH_OK &&
		K3ProjectionShapes(dims) != LM_LAUNCH_OK ) status = SPARK_K3_DISPATCH_ERR_BIND;
	if ( status == SPARK_K3_DISPATCH_OK && tp_degree > 1u && dims->expert_w1_output &&
		!K3_EXPERT_CELLS(dims) )
	{
		fprintf(stderr,
		"sparkpipe_k3: fatal: this pack splits its experts by K (w1 output %u) and a TP%u lane runs only"
		" cell-split experts; "
			"run tools/k3_reshard_cells.py on the pack\n", dims->expert_w1_output, tp_degree);
		status = SPARK_K3_DISPATCH_ERR_BIND;
	}
	if ( status == SPARK_K3_DISPATCH_OK ) K3ScratchWidthsFor(dims, widths);
	return status;
}


int32_t K3DispResetSlot(SparkK3Dispatch *d, uint32_t slot, uint32_t tp_degree, SparkGpuStream stream)
{
	SparkK3SlotResetSpan spans[SPARK_K3_SLOT_RESET_SPANS_MAX];
	if ( d == 0 || d->kda_state_pool == 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	const uint32_t count = SparkK3SlotResetSpans(d->kda_count, d->sequences, tp_degree, slot, spans,
		SPARK_K3_SLOT_RESET_SPANS_MAX);
	if ( count != d->kda_count * SPARK_K3_SLOT_POOLS ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	uint8_t *pools[SPARK_K3_SLOT_POOLS] = { d->kda_state_pool, (uint8_t *)d->kda_q_window_pool,
		(uint8_t *)d->kda_k_window_pool, (uint8_t *)d->kda_v_window_pool };
	for ( uint32_t i = 0u; i < count; ++i )
		if ( SparkGpuMemsetAsync(pools[spans[i].pool] + spans[i].offset, 0, spans[i].bytes,
		stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	return SPARK_K3_DISPATCH_OK;
}

void SparkK3DispatchDestroy(SparkK3Dispatch *d)
{
	if ( d == 0 ) return;
	void *g[] = { d->kda_state_pool, d->kda_q_window_pool, d->kda_k_window_pool, d->kda_v_window_pool,
		d->scratch, d->gather_plan, d->pair_arrays, d->replay_pool, d->mha_keys, d->mha_query, d->index_scratch };
	void *h[] = { d->pair_buffers, d->mla_cache, d->index_cache, d->weights, d->slice_state, d->buffers };
	for ( uint32_t i = 0u; i < sizeof(g) / sizeof(g[0]); ++i ) SparkGpuFree(g[i]);
	CudaStageFreeKvErrorN(&d->access_error_host, &d->access_error);
	CudaStageFreeKvErrorN(&d->index_access_error_host, &d->index_access_error);
	for ( uint32_t i = 0u; i < sizeof(h) / sizeof(h[0]); ++i ) k3_dispatch_free(h[i]);
	memset(d, 0, sizeof(*d));
}

static int32_t K3DispatchMhaPrepare(SparkK3Dispatch *d, const K3LayerWeights *host, uint32_t layer_count)
{
	K3LayerBuffers *b = d->buffers_host;
	uint32_t latent = 0u, expanded = 0u;
	for ( uint32_t i = 0u; i < layer_count; ++i )
		if ( K3_LAYER_KIND(d->first_layer + i) == LM_LAYER_LATENT )
		{
			latent++;
			if ( host[i].mla_q_b_weight && host[i].mla_kv_b_key_full_weight &&
		host[i].mla_kv_b_value_full_weight )
				expanded++;
		}
	if ( expanded == 0 || d->tp_degree < 2u || d->streamed_prefill )
	{
		fprintf(stderr, "sparkpipe_k3: expanded MHA attention off (%s)\n", expanded == 0 ?
		"the packs carry no expanded attention tensors" :
			d->tp_degree < 2u ? "single rank" : "long prompts go to the streamed prefill");
		return SPARK_K3_DISPATCH_OK;
	}
	if ( expanded != latent )
	{
		fprintf(stderr,
		"sparkpipe_k3: %u of %u latent attention layers carry the expanded attention tensors; all or none"
		" must\n", expanded, latent);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
	}
	if ( d->tp_degree * SparkK3KvShardHeads(d->tp_degree) != K3_MLA_HEADS )
	{
		fprintf(stderr,
		"sparkpipe_k3: expanded MHA attention needs the %u heads split evenly over %u ranks\n",
		(uint32_t)K3_MLA_HEADS, d->tp_degree);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
	}
	const uint64_t keys = SparkKvShardGatherKeys(b->kv_shard, d->kv_pages_per_view * K3_KV_PAGE_SLOTS);
	const uint64_t key_bytes = keys * K3_MHA_KEY_ELEMENTS * sizeof(uint16_t);
	const uint64_t query_bytes = (uint64_t)d->attention_rows * K3_MLA_HEADS * K3_MHA_QK * sizeof(uint16_t);
	SparkGpuSetDevice(d->device);
	if ( K3GpuMalloc(&d->mha_keys, key_bytes) != SPARK_GPU_SUCCESS ||
		K3GpuMalloc(&d->mha_query, query_bytes) != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr, "sparkpipe_k3: expanded MHA attention buffers (%" PRIu64 " local keys, "
			"%" PRIu64 " bytes) do not fit\n",
			keys, (uint64_t)(key_bytes + query_bytes));
		SparkGpuFree(d->mha_keys);
		d->mha_keys = 0;
		d->mha_query = 0;
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	d->mha_bytes = key_bytes + query_bytes;
	b->shard_mha_keys = d->mha_keys;
	b->shard_mha_keys_bytes = key_bytes;
	b->shard_mha_query_bf16 = d->mha_query;
	fprintf(stderr, "sparkpipe_k3: expanded MHA attention on: %u latent layers, %" PRIu64 " local keys, "
		"%" PRIu64 " bytes\n",
		latent, keys, d->mha_bytes);
	return SPARK_K3_DISPATCH_OK;
}


static uint32_t K3DispatchGatherHistory(SparkKvShard shard, uint32_t windows, uint32_t window_keys, uint32_t first)
{
	SparkKvShard last = shard;
	uint32_t history = 0u;
	last.rank = shard.degree - 1u;
	while ( history + 1u < windows && SparkKvShardLocalPosition(last,
		(history + 1u) * window_keys - 1u) < first ) history++;
	return history;
}


int32_t K3DispEnableVerify(SparkK3Dispatch *d, uint32_t rows)
{
	if ( !d || !d->slice_state || d->replay_pool ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( !rows || rows > d->max_rows ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	const uint64_t heads = d->kda_rank_heads, layers_rows = (uint64_t)d->kda_count * rows;
	const uint64_t qk = layers_rows * heads * K3_KDA_KEY_DIM, v = layers_rows * heads * K3_KDA_VALUE_DIM;
	const uint64_t bytes = (2u * qk + v) * sizeof(uint16_t) +
		(qk + layers_rows * heads) * sizeof(float);
	SparkGpuSetDevice(d->device);
	if ( K3GpuMalloc(&d->replay_pool, bytes) != SPARK_GPU_SUCCESS )
	{
		d->replay_pool = 0;
		fprintf(stderr, "sparkpipe_k3: verify replay buffers (%" PRIu64 " bytes for %u rows) do not fit\n",
		bytes, rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	K3SliceState *st = d->slice_state;
	uint8_t *cur = d->replay_pool;
	st->replay_conv_q = (uint16_t *)cur;
	cur += qk * sizeof(uint16_t);
	st->replay_conv_k = (uint16_t *)cur;
	cur += qk * sizeof(uint16_t);
	st->replay_conv_v = (uint16_t *)cur;
	cur += v * sizeof(uint16_t);
	st->replay_retention = (float *)cur;
	cur += qk * sizeof(float);
	st->replay_write_gate = (float *)cur;
	st->verify_rows = rows;
	st->replay_active = 0u;
	d->replay_bytes = bytes;
	d->replay_rows = rows;
	return SPARK_K3_DISPATCH_OK;
}

