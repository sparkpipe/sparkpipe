#pragma once

#define K3_ATTNRES_ROWS_SIG \
	const K3LayerBuffers *b, const void *score_weight, uint32_t sources, uint32_t rows, \
	uint32_t first, uint32_t count, uint16_t *output, SparkGpuStream stream

static inline int32_t K3AttnResRows(K3_ATTNRES_ROWS_SIG)
{
	uint64_t offset = (uint64_t)first * K3_HIDDEN;
	if ( sources > K3_ATTNRES_MAX_SOURCES )
		sources = K3_ATTNRES_MAX_SOURCES;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	float *sc = b->attnres_score_f32 + (uint64_t)first * K3_ATTNRES_MAX_SOURCES;
	if ( K3Skl2_k3_attnres_score_add_256(count, sources, 1u, 0u, 1u, stream, b->attnres_bank_bf16 + offset,
				b->attnres_partial_bf16 + offset, 0, score_weight, sc, sources, rows,
				K3_HIDDEN, K3_ATTNRES_MAX_SOURCES, K3_RMS_EPSILON) != SPARK_GPU_SUCCESS ||
			K3Skl2_k3_attnres_mix_norm_256(count, 1u, 1u, 0u, 1u, stream, b->attnres_bank_bf16 + offset,
				b->attnres_partial_bf16 + offset, sc, 0, output, 0, sources, rows,
				K3_HIDDEN, K3_ATTNRES_MAX_SOURCES, K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
#else
	(void)b;
	(void)score_weight;
	(void)rows;
	(void)count;
	(void)output;
	(void)stream;
	(void)offset;
#endif
	return LM_LAUNCH_OK;
}

static inline int32_t K3AttnRes(
	const K3LayerBuffers *b, const void *score_weight, uint32_t sources, uint32_t rows, SparkGpuStream stream)
{
	if ( sources > K3_ATTNRES_MAX_SOURCES )
		sources = K3_ATTNRES_MAX_SOURCES;
	if ( b->attnres_score_f32 )
		return K3AttnResRows(b, score_weight, sources, rows, 0u, rows, b->hidden_bf16, stream);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t blocks = rows < K3_ATTNRES_PERSISTENT_BLOCKS ? rows : K3_ATTNRES_PERSISTENT_BLOCKS;
	return K3Skl2_k3_partial_add_attnres_norm_256(blocks, 1u, 1u, 0u, 1u, stream,
			b->attnres_bank_bf16, b->attnres_partial_bf16, 0, score_weight, 0, b->hidden_bf16,
			0, sources, rows, K3_HIDDEN, K3_RMS_EPSILON) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
#else
	(void)score_weight;
	(void)rows;
	(void)stream;
	return LM_LAUNCH_OK;
#endif
}

#define K3_ATTNRES_NORM_SIG \
	K3LayerBuffers *b, const void *score_weight, const void *norm_weight, \
	uint32_t sources, uint32_t rows, SparkGpuStream stream

static inline int32_t K3AttnResNorm(K3_ATTNRES_NORM_SIG)
{
	const uint16_t *addend = b->pending_partial_add;
	b->pending_partial_add = 0;
	b->normed_ready = 0u;
	if ( sources > K3_ATTNRES_MAX_SOURCES )
		sources = K3_ATTNRES_MAX_SOURCES;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t al = K3_LAYER_THREADS == 256u && LmIsAligned16(b->attnres_bank_bf16) &&
		LmIsAligned16(b->attnres_partial_bf16) && LmIsAligned16(score_weight) && LmIsAligned16(b->hidden_bf16) &&
		(!addend || LmIsAligned16(addend)) && (!norm_weight || (LmIsAligned16(norm_weight) && LmIsAligned16(b->normed_bf16)));
	if ( al )
	{
		if ( norm_weight )
			LmWeightPrefetchNote(stream, norm_weight, (uint64_t)K3_HIDDEN * sizeof(uint16_t));
		uint32_t blk = rows < K3_ATTNRES_PERSISTENT_BLOCKS ? rows : K3_ATTNRES_PERSISTENT_BLOCKS;
		uint32_t mix = !b->prefill_wave && rows <= 64u && b->attnres_score_f32;
		if ( mix )
		{
			if ( K3Skl2_k3_attnres_score_add_256(rows, sources, 1u, 0u, 1u, stream, b->attnres_bank_bf16,
						b->attnres_partial_bf16, addend, score_weight, b->attnres_score_f32, sources,
						rows, K3_HIDDEN, K3_ATTNRES_MAX_SOURCES, K3_RMS_EPSILON) != SPARK_GPU_SUCCESS ||
					K3Skl2_k3_attnres_mix_norm_256(rows, 1u, 1u, 0u, 1u, stream, b->attnres_bank_bf16,
						b->attnres_partial_bf16, b->attnres_score_f32, norm_weight, b->hidden_bf16,
						b->normed_bf16, sources, rows, K3_HIDDEN, K3_ATTNRES_MAX_SOURCES, K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
				return LM_LAUNCH_ERR_LAUNCH;
		}
		else if ( K3Skl2_k3_partial_add_attnres_norm_256(
					blk,
					1u, 1u, 0u, 1u, stream, b->attnres_bank_bf16, b->attnres_partial_bf16, addend,
					score_weight, norm_weight, b->hidden_bf16, b->normed_bf16,
					sources, rows, K3_HIDDEN, K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
		b->normed_ready = norm_weight != 0;
		return LM_LAUNCH_OK;
	}
#endif
	if ( addend && NormSkl2_lm_add_rows_pdl_bf16x8(K3VecGrid2(K3_HIDDEN, b->attnres_partial_bf16, addend),
				LmLaunchGridRows(rows), 1u, 0u, 1u, stream, b->attnres_partial_bf16,
				addend, b->attnres_partial_bf16, rows, K3_HIDDEN) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return K3AttnRes(b, score_weight, sources, rows, stream);
}
#define K3AttnResWithNorm K3AttnResNorm

#define K3_PARTIAL_ROWS_SIG \
	const K3LayerBuffers *b, const uint16_t *value, uint32_t first, \
	uint32_t count, uint32_t set, SparkGpuStream stream

static inline int32_t K3PartialRows(K3_PARTIAL_ROWS_SIG)
{
	uint16_t *partial = b->attnres_partial_bf16 + (uint64_t)first * K3_HIDDEN;
	uint32_t gx = K3VecGrid2(K3_HIDDEN, value, partial), gy = LmLaunchGridRows(count);
	SparkGpuError err = set
		? NormSkl2_lm_copy_rows_pdl_bf16x8(gx, gy, 1u, 0u, 1u, stream, value, partial, count, K3_HIDDEN)
		: NormSkl2_lm_add_rows_pdl_bf16x8(gx, gy, 1u, 0u, 1u, stream, partial, value, partial, count, K3_HIDDEN);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3PartialSet(const K3LayerBuffers *b, const uint16_t *v, uint32_t rows, SparkGpuStream s)
{
	return K3PartialRows(b, v, 0u, rows, 1u, s);
}

static inline int32_t K3PartialAdd(const K3LayerBuffers *b, const uint16_t *v, uint32_t rows, SparkGpuStream s)
{
	return K3PartialRows(b, v, 0u, rows, 0u, s);
}

static inline int32_t K3BankStore(const K3LayerBuffers *b, uint32_t slot, uint32_t rows, SparkGpuStream stream)
{
	uint16_t *dst = b->attnres_bank_bf16 + ((uint64_t)slot * rows * K3_HIDDEN);
	return NormSkl2_lm_copy_rows_pdl_bf16x8(K3VecGrid2(K3_HIDDEN, b->attnres_partial_bf16, dst),
			LmLaunchGridRows(rows), 1u, 0u, 1u, stream,
			b->attnres_partial_bf16, dst, rows, K3_HIDDEN) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t K3MlaPasses(const K3LayerBuffers *b)
{
	if ( b->shard_gather_expanded )
		return b->shard_gather_passes;
	return b->shard_gather_windows > 1u ? b->shard_gather_windows : 1u;
}
#define K3LayerMlaPasses K3MlaPasses

static inline uint32_t K3MlaPassBegin(const K3LayerBuffers *b, uint32_t pass)
{
	return pass * (b->shard_gather_expanded ? b->shard_gather_value_keys : b->shard_gather_window_keys);
}

static inline uint32_t K3MlaPassKeys(const K3LayerBuffers *b, uint32_t pass)
{
	if ( b->shard_gather_direct && b->shard_gather_expanded )
		return !pass ? b->shard_gather_total_ctx : 0u;
	if ( !b->shard_gather_expanded )
		return K3MlaWinKeys(b, pass);
	uint32_t begin = K3MlaPassBegin(b, pass);
	if ( begin >= b->shard_gather_most_keys )
		return 0u;
	uint32_t rem = b->shard_gather_most_keys - begin;
	return rem < b->shard_gather_value_keys ? rem : b->shard_gather_value_keys;
}

static inline const uint8_t *K3MlaPassLand(const K3LayerBuffers *b, uint32_t pass)
{
	if ( b->shard_gather_windows > 1u )
		return K3MlaWinLanding(b, pass);
	return b->shard_gather_keys + (uint64_t)K3MlaPassBegin(b, pass) * K3_MLA_KV_A_DIM * sizeof(uint16_t);
}

static inline uint64_t K3MlaValStride(const K3LayerBuffers *b)
{
	return (uint64_t)b->shard_gather_value_keys *
		K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) * K3_V_HEAD_DIM * sizeof(uint16_t);
}

static inline uint32_t K3MlaExpReady(const K3LayerBuffers *b, uint32_t rows)
{
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	uint32_t passes = b->shard_gather_passes, keys = b->shard_gather_value_keys;
	uint32_t base = K3MlaGatherOk(b, rows) && b->shard_gather_expanded &&
		b->shard_gather_values && b->mla_kv_b_value_weight && !(heads % K3_EXPANDED_PREFILL_HEADS);
	if ( !base )
		return 0u;
	if ( b->shard_gather_direct )
		return b->shard_gather_total_ctx && passes == 1u &&
			b->shard_gather_values_bytes >= (uint64_t)b->shard_gather_total_ctx * heads * K3_V_HEAD_DIM * sizeof(uint16_t);
	return keys && !(keys % K3_EXPANDED_PREFILL_TILE) &&
		b->shard_gather_values_bytes >= (uint64_t)b->kv_shard.degree * K3MlaValStride(b) &&
		passes && (uint64_t)(passes - 1u) * keys < b->shard_gather_most_keys &&
		(uint64_t)passes * keys >= b->shard_gather_most_keys && (passes == 1u || b->shard_gather_running) &&
		(b->shard_gather_windows <= 1u || (b->shard_gather_windows == passes && b->shard_gather_window_keys == keys));
}

static inline uint32_t K3MlaIdxReady(const K3LayerBuffers *b)
{
	return !K3Indexed(b) || (b->shard_gather_windows <= 1u && !b->shard_gather_expanded && !b->shard_gather_prefetched);
}

static inline int32_t K3MlaGatherPack(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	K3_LAYER_ASSERT(K3_GLOBAL_KV_SLOT_BYTES == K3_MLA_KV_A_DIM * sizeof(uint16_t),
		"gathered keys are packed at the latent row width the value expansion reads");
	if ( !K3MlaGatherOk(b, rows) || !K3MlaIdxReady(b) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->shard_gather_direct && !b->shard_gather_prior_ctx )
		return LM_LAUNCH_OK;
	uint32_t pf = b->shard_gather_prefetched;
	uint32_t kb = pf ? pf * b->shard_gather_window_keys : 0u;
	uint32_t ke = pf ? b->shard_gather_most_keys : LM_KV_SHARD_KEYS_ALL;
	uint32_t count = pf ? b->shard_gather_most_keys - kb : b->shard_gather_most_keys;
	if ( (pf && kb >= b->shard_gather_most_keys) ||
			LmKvShardGatherPackRangeLaunchC(b->cache_shard, b->shard_gather_list, b->shard_gather_offset,
				b->shard_gather_context, 1u, kb, ke, count, b->shard_gather_send,
				K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}
#define K3LayerMlaGatherPackC K3MlaGatherPack

static inline int32_t K3MlaPrefetch(
	const K3LayerBuffers *b, uint32_t rows, const LmKvView *pages, uint32_t windows, SparkGpuStream stream)
{
	uint32_t ke = windows * b->shard_gather_window_keys;
	uint32_t ok = K3MlaGatherOk(b, rows) && b->shard_gather_windows > 1u && windows &&
		windows <= b->shard_gather_history && pages && LmKvViewIsConfigured(*pages) && ke;
	if ( !ok )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	LmKvShardView view = { .pages = *pages, .shard = b->kv_shard };
	return LmKvShardGatherPackRangeLaunchC(view, b->shard_gather_list, b->shard_gather_offset,
			b->shard_gather_context, 1u, 0u, ke, ke, b->shard_gather_send,
			K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, stream) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMlaPrefetchPackC K3MlaPrefetch

static inline int32_t K3MlaExpandVal(
	const K3LayerBuffers *b, uint32_t rows, uint32_t pass, SparkGpuStream stream)
{
	uint32_t keys = K3MlaPassKeys(b, pass);
	if ( !K3MlaExpReady(b, rows) || pass >= b->shard_gather_passes || !keys )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	if ( b->shard_gather_direct )
	{
		uint16_t *kv_all = b->shard_query_gathered_bf16;
		if ( b->shard_gather_prior_ctx && K3Skl2_k3_unpack_prior_kv_128(b->shard_gather_most_keys,
					b->kv_shard.degree, 1u, 0u, 1u, stream, b->kv_shard.degree, b->kv_shard.grain,
					b->shard_partials_received_f32, (uint32_t)b->shard_gather_stride,
					b->shard_gather_most_keys, b->shard_gather_prior_ctx, kv_all) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return K3ValExpand((const uint8_t *)kv_all, 0u, 1u, b->shard_gather_total_ctx,
				b->mla_kv_b_value_weight, heads, b->shard_gather_values, 0u, stream) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( K3ValExpand(K3MlaPassLand(b, pass), K3MlaWinStride(b, pass), b->kv_shard.degree, keys,
				b->mla_kv_b_value_weight, heads, b->shard_gather_values, K3MlaValStride(b), stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#else
	(void)stream;
#endif
	return LM_LAUNCH_OK;
}
#define K3LayerMlaExpandValues K3MlaExpandVal

#if defined(LM_GPU_LAUNCH_ACTIVE)
static inline int32_t K3MlaDirectIdx(
	const K3LayerBuffers *b, uint32_t rows, uint32_t heads, uint16_t *kv_all, SparkGpuStream stream)
{
	uint32_t rpb = 8u, blocks = (rows + rpb - 1u) / rpb, union_cap = rpb * K3_INDEX_TOPK;
	uint64_t pos_b = (uint64_t)blocks * union_cap * 4u, mask_b = (((uint64_t)blocks * union_cap + 15u) & ~UINT64_C(15));
	if ( !b->index_selected || pos_b + mask_b + (uint64_t)blocks * 4u > b->shard_received_floats * 4u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	uint8_t *ub = (uint8_t *)b->shard_partials_received_f32;
	uint32_t *upos = (uint32_t *)ub, *ucnt = (uint32_t *)(ub + pos_b + mask_b);
	uint8_t *umask = ub + pos_b;
	if ( K3Skl2_k3_fill_dense_selected_256(rows, 1u, 1u, 0u, 1u, stream, b->sequence_of_row,
				b->context_length, b->positions, b->index_selected, K3_INDEX_TOPK) != SPARK_GPU_SUCCESS ||
			LmPrefillSparseUnionLaunchC(rpb, K3_INDEX_TOPK, blocks, b->index_selected, b->positions,
				rows, 0, union_cap, upos, umask, ucnt, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	SparkGpuError err = (heads == 6u && rows >= 256u)
		? K3Skl2_k3_mla_gather_prefill_6head_256(blocks, 1u, 1u, K3_PREFILL_6HEAD_SHARED_BYTES, 1u, stream,
			b->query_bf16, kv_all, b->sequence_of_row, b->context_length, b->positions, K3_MLA_QK_SCALE,
			b->attention_out_bf16, rows, b->shard_gather_total_ctx, upos, umask, ucnt, union_cap)
		: K3Skl2_k3_mla_gather_prefill_sparse_256(blocks, heads / 2u, 1u,
			LmPrefillAttnSharedBytesC(K3_MLA_KV_A_DIM, LM_PREFILL_ATTN_QUERIES), 1u, stream,
			b->query_bf16, kv_all, b->sequence_of_row, b->context_length, b->positions, K3_MLA_QK_SCALE,
			b->attention_out_bf16, rows, heads, b->shard_gather_total_ctx, upos, umask, ucnt, union_cap);
	if ( err != SPARK_GPU_SUCCESS || SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}
#endif

static inline int32_t K3MlaDirectPart(
	const K3LayerBuffers *b, uint32_t rows, uint32_t window, SparkGpuStream stream)
{
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	if ( window || K3MlaPasses(b) != 1u || (heads & 1u) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint16_t *kv_all = b->shard_query_gathered_bf16;
	SparkKvShard flat = { 1u, 0u, 1u };
	if ( b->shard_gather_expanded )
	{
		LmKvShardGatherView fv;
		if ( LmKvShardGatherViewInitC(&fv, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages,
					flat, (const uint8_t *)kv_all, b->shard_gather_offset, b->context_length) != 0 )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		return K3ExpGather(K3_GLOBAL_KV_SLOT_BYTES, K3_GLOBAL_KV_PAGE_SLOTS, fv, b->shard_gather_values,
				b->query_bf16, heads, b->sequence_of_row, b->context_length, b->positions,
				K3_MLA_QK_SCALE, b->shard_partials_received_f32, rows, stream) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( b->shard_gather_prior_ctx && K3Skl2_k3_unpack_prior_kv_128(b->shard_gather_most_keys,
				b->kv_shard.degree, 1u, 0u, 1u, stream, b->kv_shard.degree, b->kv_shard.grain,
				b->shard_partials_received_f32, (uint32_t)b->shard_gather_stride,
				b->shard_gather_most_keys, b->shard_gather_prior_ctx, kv_all) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( b->index_active )
		return K3MlaDirectIdx(b, rows, heads, kv_all, stream);
	LmKvShardGatherAllView av;
	if ( LmKvShardGatherAllViewInitC(&av, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages,
				flat, (const uint8_t *)kv_all, 0u, b->shard_gather_offset, b->context_length) != 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( LmLatentGatherPrefillLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES,
				K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
				LmKvShardGatherAllToAnyView(av), b->query_bf16, heads, b->sequence_of_row,
				b->context_length, b->positions, K3_MLA_QK_SCALE,
				b->shard_partials_received_f32, rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#else
	(void)rows;
	(void)stream;
#endif
	return LM_LAUNCH_OK;
}

static inline int32_t K3MlaRankPart(
	const K3LayerBuffers *b, uint32_t rows, uint32_t window, SparkGpuStream stream)
{
	uint32_t begin = K3MlaPassBegin(b, window), keys = K3MlaPassKeys(b, window);
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), passes = K3MlaPasses(b);
	const uint8_t *land = K3MlaWinLanding(b, window);
	uint64_t stride = K3MlaWinStride(b, window);
	if ( passes == 1u )
	{
		LmKvShardGatherAllView av;
		if ( LmKvShardGatherAllViewInitC(&av, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages,
					b->kv_shard, land, stride, b->shard_gather_offset, b->shard_gather_context) != 0 )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		return LmLatentGatherPrefillLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES,
				K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
				LmKvShardGatherAllToAnyView(av), b->query_bf16, heads, b->sequence_of_row,
				b->context_length, b->positions, K3_MLA_QK_SCALE,
				b->shard_partials_received_f32, rows, stream) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	for ( uint32_t rank = 0u; rank < b->kv_shard.degree; rank++ )
	{
		SparkKvShard src = b->kv_shard;
		src.rank = rank;
		LmKvShardGatherView v;
		if ( LmKvShardGatherViewInitC(&v, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages, src,
					land + (uint64_t)rank * stride, b->shard_gather_offset, b->shard_gather_context) != 0 ||
				(passes > 1u && LmKvShardGatherViewWindow(&v, begin, begin + keys) != 0) )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		if ( LmLatentGatherPrefillLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES,
					K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
					LmKvShardGatherToAnyView(v), b->query_bf16, heads, b->sequence_of_row,
					b->context_length, b->positions, K3_MLA_QK_SCALE,
					b->shard_partials_received_f32 + (uint64_t)rank * b->shard_partial_rank_stride,
					rows, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t K3MlaExpPart(
	const K3LayerBuffers *b, uint32_t rows, uint32_t window, SparkGpuStream stream)
{
	uint32_t begin = K3MlaPassBegin(b, window), keys = K3MlaPassKeys(b, window);
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	const uint8_t *land = K3MlaPassLand(b, window);
	uint64_t stride = K3MlaWinStride(b, window);
#if defined(LM_GPU_LAUNCH_ACTIVE)
		SparkKvShard src = b->kv_shard;
		src.rank = 0u;
		LmKvShardGatherView v;
		if ( LmKvShardGatherViewInitC(&v, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages,
					src, land, b->shard_gather_offset, b->shard_gather_context) != 0 ||
				(K3MlaPasses(b) > 1u && LmKvShardGatherViewWindow(&v, begin, begin + keys) != 0) )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		if ( K3ExpGatherSrc(K3_GLOBAL_KV_SLOT_BYTES, K3_GLOBAL_KV_PAGE_SLOTS, v, b->kv_shard.degree, stride,
					b->shard_gather_values, K3MlaValStride(b), b->query_bf16, heads, b->sequence_of_row,
					b->context_length, b->positions, K3_MLA_QK_SCALE, b->shard_partials_received_f32,
					b->shard_partial_rank_stride, rows, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#else
		(void)begin;
#endif
		return LM_LAUNCH_OK;

}

static inline int32_t K3MlaGatherPart(
	const K3LayerBuffers *b, uint32_t rows, uint32_t window, SparkGpuStream stream)
{
	uint32_t expanded = b->shard_gather_expanded;
	uint32_t keys = K3MlaPassKeys(b, window), heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	uint32_t ok = K3MlaGatherOk(b, rows) && window < K3MlaPasses(b) &&
		(keys || (b->shard_gather_direct && !b->shard_gather_prior_ctx)) &&
		(!expanded || K3MlaExpReady(b, rows)) && K3MlaIdxReady(b);
	if ( !ok )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->shard_gather_direct )
		return K3MlaDirectPart(b, rows, window, stream);
	const uint8_t *land = expanded ? K3MlaPassLand(b, window) : K3MlaWinLanding(b, window);
	uint64_t stride = K3MlaWinStride(b, window);
	if ( b->index_active )
	{
		LmKvShardGatherAllView av;
		if ( window || K3MlaPasses(b) != 1u || !b->index_selected ||
				LmKvShardGatherAllViewInitC(&av, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages,
					b->kv_shard, land, stride, b->shard_gather_offset, b->shard_gather_context) != 0 )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		return LmLatentShardAttendHeadsLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES,
				K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
				LmKvShardGatherAllToAnyView(av), b->query_bf16, b->shard_query_rank_stride, heads, heads,
				b->sequence_of_row, b->context_length, b->positions, b->index_selected, K3_INDEX_TOPK,
				K3_INDEX_TOPK, K3_MLA_QK_SCALE, b->shard_partials_received_f32,
				b->shard_partial_rank_stride, heads, 1u, rows, stream, 0, 0, 4u, 0, 0) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( expanded )
		return K3MlaExpPart(b, rows, window, stream);
	return K3MlaRankPart(b, rows, window, stream);
}
#define K3LayerMlaGatherPartialsC K3MlaGatherPart

static inline int32_t K3MlaShardMerge(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( !K3MlaShardReady(b, rows) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmLatentShardMergeLaunchC(K3_KV_LORA_RANK, b->shard_partials_received_f32, b->shard_partial_rank_stride,
			b->kv_shard.degree, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS),
			b->attention_out_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMlaShardMerge K3MlaShardMerge

static inline uint64_t K3MhaStride(const K3LayerBuffers *b, uint32_t rows)
{
	uint64_t floats = (uint64_t)rows * LmGqaShardRecordFloats(K3_MLA_HEADS, K3_V_HEAD_DIM, b->kv_shard.degree);
	return (floats + K3_MHA_PARTIAL_UNIT_FLOATS - 1u) / K3_MHA_PARTIAL_UNIT_FLOATS * K3_MHA_PARTIAL_UNIT_FLOATS;
}
#define K3LayerMhaPartialStride K3MhaStride

static inline uint32_t K3MhaReady(const K3LayerBuffers *b, uint32_t rows)
{
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	uint32_t ok = b->shard_mha && b->mla_q_b_weight && b->mla_kv_b_key_full_weight &&
		b->mla_kv_b_value_full_weight && K3MlaShardReady(b, rows) && b->shard_mha_keys &&
		b->shard_mha_query_bf16 && b->shard_gather_send && b->shard_gather_offset && b->shard_gather_context;
	return ok && heads * b->kv_shard.degree == K3_MLA_HEADS &&
		b->shard_query_rank_stride >= (uint64_t)rows * heads * K3_MHA_QK &&
		b->shard_partial_rank_stride >= K3MhaStride(b, rows) &&
		b->shard_mha_keys_bytes >= (uint64_t)b->shard_gather_most_keys * K3_MHA_KEY_ELEMENTS * 2u;
}

static inline int32_t K3MhaUp(const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	if ( K3Indexed(b) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( K3RmsNorm(b->latent_bf16, b->mla_q_norm_weight, b->latent_bf16,
				rows, K3_Q_LORA_RANK, K3_Q_LORA_RANK, K3_LORA_RMS_EPSILON, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	int32_t s = K3ProjectC(b, b->latent_bf16, b->mla_q_b_weight, 0, b->query_bf16, rows,
		K3_Q_LORA_RANK, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) * K3_MHA_QK, mps, stream);
	if ( s != LM_LAUNCH_OK )
		return s;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	const uint32_t *ws = b->slots ? b->slots : b->positions;
	if ( K3Skl2_k3_rms_norm_kv_shard_store_64(rows, 1u, 1u, 0u, 1u, stream, &b->cache_shard, b->kv_slot_bf16,
				b->mla_kv_a_norm_weight, b->sequence_of_row, ws, rows, K3_LORA_RMS_EPSILON,
				0, 0u, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_SLOT_BYTES) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
	return LM_LAUNCH_OK;
}
#define K3LayerMhaUpC K3MhaUp

static inline int32_t K3MhaPartials(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	if ( !K3MhaReady(b, rows) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	uint32_t gx = (K3_MLA_HEADS * K3_MHA_QK + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS;
	if ( NormSkl2_lm_rank_major_rows_pdl_bf16x8(gx, LmLaunchGridRows(rows), 1u, 0u, 1u, stream,
				b->shard_query_gathered_bf16, b->shard_mha_query_bf16,
				rows, heads * K3_MHA_QK, b->kv_shard.degree, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint8_t *v_dst = b->shard_mha_keys + (uint64_t)K3_MLA_HEADS * K3_MHA_QK * 2u;
	if ( LmKvShardGatherPackRangeLaunchC(b->cache_shard, b->shard_gather_list, b->shard_gather_offset,
				b->shard_gather_context, 1u, 0u, LM_KV_SHARD_KEYS_ALL, b->shard_gather_most_keys,
				b->shard_gather_send, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES,
				K3_GLOBAL_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS ||
			K3PitchExpand(b->shard_gather_send, b->shard_gather_most_keys, b->mla_kv_b_key_full_weight,
				K3_MLA_HEADS, b->shard_mha_keys, K3_MHA_KEY_ELEMENTS, K3_MHA_QK, stream) != SPARK_GPU_SUCCESS ||
			K3RopeBcast(b->shard_gather_send, b->shard_gather_most_keys, K3_MLA_HEADS,
				b->shard_mha_keys, K3_MHA_KEY_ELEMENTS, K3_MHA_QK, K3_QK_NOPE_DIM, stream) != SPARK_GPU_SUCCESS ||
			K3PitchExpand(b->shard_gather_send, b->shard_gather_most_keys, b->mla_kv_b_value_full_weight,
				K3_MLA_HEADS, v_dst, K3_MHA_KEY_ELEMENTS, K3_V_HEAD_DIM, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
	LmKvShardGatherView v;
	if ( LmKvShardGatherViewInitC(&v, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages,
				b->kv_shard, b->shard_mha_keys, b->shard_gather_offset, b->shard_gather_context) != 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmGqaShardPartialLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_MHA_KV_PAGE_BYTES, K3_MHA_KV_SLOT_BYTES,
			K3_MLA_HEADS, K3_MHA_QK, K3_V_HEAD_DIM, LmKvShardGatherToAnyView(v), b->shard_mha_query_bf16,
			K3_MLA_HEADS, b->sequence_of_row, b->context_length, b->positions, K3_MLA_QK_SCALE,
			b->shard_partials_f32, K3MhaStride(b, rows), rows, stream,
			0, 0u, 1u, 0u, b->fork_positions, b->slot_offsets) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMhaPartialsC K3MhaPartials

static inline int32_t K3MhaMerge(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( !K3MhaReady(b, rows) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmGqaShardMergeLaunchC(K3_V_HEAD_DIM, b->shard_partials_received_f32, K3MhaStride(b, rows),
			b->kv_shard.degree, K3_MLA_HEADS, b->kv_shard.rank, b->value_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMhaMerge K3MhaMerge

static inline int32_t K3MlaGatherMrg(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( b->shard_gather_direct && b->index_active )
		return LM_LAUNCH_OK;
	uint32_t exp = b->shard_gather_expanded != 0u;
	uint32_t ok = exp ? (K3MlaExpReady(b, rows) && b->shard_gather_passes == 1u)
		: (K3MlaShardReady(b, rows) && K3MlaPasses(b) == 1u);
	if ( !ok )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	uint32_t deg = (exp && !b->shard_gather_direct) ? b->kv_shard.degree : 1u;
	return LmLatentShardMergeLaunchC(exp ? K3_V_HEAD_DIM : K3_KV_LORA_RANK,
			b->shard_partials_received_f32, b->shard_partial_rank_stride, deg,
			K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS),
			exp ? b->value_bf16 : b->attention_out_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMlaGatherMerge K3MlaGatherMrg

static inline int32_t K3MlaShardFold(const K3LayerBuffers *b, uint32_t rows, uint32_t window, SparkGpuStream stream)
{
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), passes = K3MlaPasses(b);
	if ( !K3MlaGatherOk(b, rows) || passes <= 1u || window >= passes || !b->shard_gather_running )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmLatentShardFoldLaunchC(b->shard_gather_expanded ? K3_V_HEAD_DIM : K3_KV_LORA_RANK,
			b->shard_partials_received_f32, b->shard_partial_rank_stride, b->kv_shard.degree,
			heads, b->shard_gather_running, rows, !window, stream) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMlaShardFold K3MlaShardFold

static inline int32_t K3MlaShardDone(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), exp = b->shard_gather_expanded != 0u;
	uint32_t dim = exp ? K3_V_HEAD_DIM : K3_KV_LORA_RANK;
	if ( !K3MlaGatherOk(b, rows) || K3MlaPasses(b) <= 1u || !b->shard_gather_running )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmLatentShardMergeLaunchC(dim, b->shard_gather_running,
			(uint64_t)rows * heads * LM_LATENT_SHARD_RECORD_FLOATS(dim),
			1u, heads, exp ? b->value_bf16 : b->attention_out_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMlaShardFinish K3MlaShardDone
