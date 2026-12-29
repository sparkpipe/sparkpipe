#pragma once

#define K3_MLA_DOWN_SLICED(b, rows) \
	((b)->tp_sharded != 0u && (b)->kv_shard.degree > 1u && (b)->prefill_wave == 0u && \
	((rows) <= 64u || (b)->row_invariant != 0u) && (b)->mla_q_down_scale == 0 && (b)->mla_kv_a_scale == 0 && \
	(K3_Q_LORA_RANK % (b)->kv_shard.degree) == 0u && (K3_MLA_KV_A_DIM % (b)->kv_shard.degree) == 0u)

static inline int32_t K3MlaDownSlice(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	uint32_t degree = b->kv_shard.degree, query = K3_Q_LORA_RANK / degree, key = K3_MLA_KV_A_DIM / degree;
	const uint8_t *qw = (const uint8_t *)b->mla_q_down_weight +
		(uint64_t)b->tp_rank * query * K3_HIDDEN * sizeof(uint16_t);
	const uint8_t *kw = (const uint8_t *)b->mla_kv_a_weight + (uint64_t)b->tp_rank * key * K3_HIDDEN * sizeof(uint16_t);
	if ( K3EnsureNormed(b, b->attn_norm_weight, rows, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t sp_ok = !b->prefill_wave && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u && !b->row_invariant &&
		b->gate_up_bf16 && LmIsAligned16(qw) && LmIsAligned16(kw) && LmIsAligned16(b->normed_bf16) && !((query | key) & 1u);
	if ( sp_ok )
	{
		K3SplitKTarget st[2] = {
			{ .weight = qw, .out_bf16 = b->latent_bf16, .n = query, .stride = query + key },
			{ .weight = kw, .out_bf16 = b->latent_bf16, .n = key, .stride = query + key, .col_offset = query }
		};
		return K3SplitK(st, 2u, b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 10u, 0, stream);
	}
#endif
	LmSkinnyDenseTarget t[2];
	K3SkinnyTargetSet(&t[0], qw, b->latent_bf16, 0, query, query + key, 0u);
	K3SkinnyTargetSet(&t[1], kw, b->latent_bf16, 0, key, query + key, query);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( rows > LM_SKINNY_ROWS_WIDE && b->row_invariant )
		return K3ExactSplitLaunch(t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream);
#endif
	return LmSkinnyDenseMultiC(
		LM_FMT_BF16, t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream, b->row_invariant, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
}
#define K3LayerMlaDownSlice K3MlaDownSlice

static inline int32_t K3MlaDown(const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	int32_t status = K3EnsureNormed(b, b->attn_norm_weight, rows, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	uint32_t sp_fit = b->row_invariant && K3_MLA_DOWN_SLICED(b, 1u) &&
		(K3_Q_LORA_RANK / b->kv_shard.degree <= LM_SKINNY_SPLIT_MAX_OUTPUTS ||
		 K3_MLA_KV_A_DIM / b->kv_shard.degree <= LM_SKINNY_SPLIT_MAX_OUTPUTS);
	if ( sp_fit )
	{
		status = K3SkinnyRows(b->mla_q_down_weight, b->normed_bf16, b->latent_bf16, 0, rows, K3_HIDDEN,
			K3_Q_LORA_RANK, 1u, stream);
		return status != LM_LAUNCH_OK ? status
			: K3SkinnyRows(b->mla_kv_a_weight, b->normed_bf16, b->kv_slot_bf16, 0, rows, K3_HIDDEN, K3_MLA_KV_A_DIM, 1u, stream);
	}
	uint32_t sk_ok = !b->mla_q_down_scale && !b->mla_kv_a_scale &&
		((rows <= LM_SKINNY_ROWS_WIDE && !b->prefill_wave) || b->row_invariant);
	if ( sk_ok )
	{
		LmSkinnyDenseTarget t[2];
		K3SkinnyTargetSet(&t[0], b->mla_q_down_weight, b->latent_bf16, 0, K3_Q_LORA_RANK, K3_Q_LORA_RANK, 0u);
		K3SkinnyTargetSet(&t[1], b->mla_kv_a_weight, b->kv_slot_bf16, 0, K3_MLA_KV_A_DIM, K3_MLA_KV_A_DIM, 0u);
		status = LmSkinnyDenseMultiC(
			LM_FMT_BF16, t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream, b->row_invariant, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("k3 mla down: the multi-target skinny kernel refused %u rows; "
				"waves of up to %u rows and row-invariant waves run on it, "
				"so the weights and activation need 16-byte alignment\n", rows, LM_SKINNY_ROWS_WIDE);
		return status;
	}
	status = K3ProjectC(b, b->normed_bf16, b->mla_q_down_weight, b->mla_q_down_scale,
		b->latent_bf16, rows, K3_HIDDEN, K3_Q_LORA_RANK, mps, stream);
	return status != LM_LAUNCH_OK ? status : K3ProjectC(b, b->normed_bf16, b->mla_kv_a_weight,
		b->mla_kv_a_scale, b->kv_slot_bf16, rows, K3_HIDDEN, K3_MLA_KV_A_DIM, mps, stream);
}
#define K3LayerMlaDownC K3MlaDown

static inline int32_t K3MlaUp(const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	if ( K3RmsNorm(b->latent_bf16, b->mla_q_norm_weight, b->latent_bf16,
				rows, K3_Q_LORA_RANK, K3_Q_LORA_RANK, K3_LORA_RMS_EPSILON, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	int32_t status = K3ProjectC(b, b->latent_bf16, b->mla_q_up_weight, b->mla_q_up_scale, b->query_bf16,
		rows, K3_Q_LORA_RANK, K3_RANK_DIM(b, mla_q_up_rows, K3_MLA_Q_DIM), mps, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	const uint32_t *ws = b->slots ? b->slots : b->positions;
	if ( b->kv_shard.degree > 1u )
	{
#if defined(LM_GPU_LAUNCH_ACTIVE)
		uint16_t *dq = b->shard_gather_direct ? b->shard_query_gathered_bf16 : 0;
		uint32_t dc = b->shard_gather_direct ? b->shard_gather_total_ctx : 0u;
		if ( K3Skl2_k3_rms_norm_kv_shard_store_64(rows, 1u, 1u, 0u, 1u, stream, &b->cache_shard, b->kv_slot_bf16,
					b->mla_kv_a_norm_weight, b->sequence_of_row, ws, rows, K3_LORA_RMS_EPSILON,
					dq, dc, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_SLOT_BYTES) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
		return LM_LAUNCH_OK;
	}
	if ( K3RmsNorm(b->kv_slot_bf16, b->mla_kv_a_norm_weight, b->kv_slot_bf16,
				rows, K3_KV_LORA_RANK, K3_MLA_KV_A_DIM, K3_LORA_RMS_EPSILON, stream) != LM_LAUNCH_OK ||
			LmKvStoreLaunchC(b->cache, b->kv_slot_bf16, b->sequence_of_row, ws, rows, K3_GLOBAL_KV_SLOT_BYTES / 2u,
				K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}
#define K3LayerMlaUpC K3MlaUp

static inline int32_t K3MlaQuery(const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	int32_t status = K3MlaDown(b, rows, mps, stream);
	return status != LM_LAUNCH_OK ? status : K3MlaUp(b, rows, mps, stream);
}
#define K3LayerMlaQueryC K3MlaQuery

static inline uint32_t K3Indexed(const K3LayerBuffers *b)
{
	return b->mla_index_key_weight != 0;
}
#define K3LayerIndexed K3Indexed

static inline uint32_t K3IndexChunks(const K3LayerBuffers *b, uint32_t rows)
{
	if ( !b->index_active || !b->index_chunk_rows )
		return 0u;
	return (rows + b->index_chunk_rows - 1u) / b->index_chunk_rows;
}
#define K3LayerIndexChunks K3IndexChunks

static inline uint32_t K3IndexFirst(const K3LayerBuffers *b)
{
	return b->index_chunk * b->index_chunk_rows;
}
#define K3LayerIndexChunkFirst K3IndexFirst

static inline uint32_t K3IndexCount(const K3LayerBuffers *b, uint32_t rows)
{
	uint32_t f = K3IndexFirst(b);
	if ( f >= rows )
		return 0u;
	return rows - f < b->index_chunk_rows ? rows - f : b->index_chunk_rows;
}
#define K3LayerIndexChunkCount K3IndexCount

static inline uint32_t K3IndexShare(const K3LayerBuffers *b, uint32_t count)
{
	uint32_t d = b->kv_shard.degree;
	return d < 2u || count < d ? 0u : (count + d - 1u) / d;
}
#define K3LayerIndexShare K3IndexShare

static inline uint32_t K3IndexOwnRows(const K3LayerBuffers *b, uint32_t count, uint32_t share)
{
	uint32_t f = b->kv_shard.rank * share;
	if ( f >= count )
		return 0u;
	return count - f < share ? count - f : share;
}
#define K3LayerIndexOwnRows K3IndexOwnRows

static inline void K3IndexPlan(K3LayerBuffers *b, uint32_t context)
{
	uint32_t stride = SparkKvShardGatherKeys(b->kv_shard, context);
	b->index_active = b->index_send && context > K3_INDEX_TOPK;
	b->index_score_stride = stride;
	b->index_keep = stride < K3_INDEX_TOPK ? stride : K3_INDEX_TOPK;
	b->index_chunk = 0u;
}
#define K3LayerIndexPlan K3IndexPlan

static inline uint32_t K3IdxCanSkip(const K3LayerBuffers *b)
{
	return b->index_active && !b->fork_positions && b->sequence_of_row && b->context_length && b->positions;
}

static inline int32_t K3IdxProjectKey(
	const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream, uint32_t *head_done)
{
	if ( b->index_active && !b->prefill_wave && (rows <= 64u || b->row_invariant) )
	{
		uint32_t skip_head = 0u;
#if defined(LM_GPU_LAUNCH_ACTIVE)
		skip_head = K3IdxCanSkip(b) && LmIsAligned16(b->mla_index_head_weight) && LmIsAligned16(b->normed_bf16);
#endif
		LmSkinnyDenseTarget t[2];
		K3SkinnyTargetSet(&t[0], b->mla_index_key_weight, b->index_key_bf16, 0, K3_INDEX_DIM, K3_INDEX_DIM, 0u);
		K3SkinnyTargetSet(&t[1], b->mla_index_head_weight, b->index_head_bf16, 0, K3_INDEX_HEADS, K3_INDEX_HEADS, 0u);
		uint32_t nt = skip_head ? 1u : 2u;
#if defined(LM_GPU_LAUNCH_ACTIVE)
		int32_t s = rows > LM_SKINNY_ROWS_WIDE
			? K3ExactSplitLaunch(t, nt, b->normed_bf16, rows, K3_HIDDEN, stream)
			: LmSkinnyDenseMultiC(LM_FMT_BF16, t, nt, b->normed_bf16, rows, K3_HIDDEN,
				stream, b->row_invariant != 0u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
#else
		int32_t s = LmSkinnyDenseMultiC(LM_FMT_BF16, t, nt, b->normed_bf16, rows, K3_HIDDEN,
			stream, b->row_invariant != 0u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
#endif
		*head_done = !skip_head;
		return s;
	}
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( !b->index_active && !b->prefill_wave && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u )
	{
		uint32_t spk = !b->row_invariant && b->gate_up_bf16 &&
			LmIsAligned16(b->mla_index_key_weight) && LmIsAligned16(b->normed_bf16);
		if ( spk )
			return K3SplitKOne(b->mla_index_key_weight, b->index_key_bf16, K3_INDEX_DIM,
				b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 12u, 0, stream);
		LmSkinnyDenseTarget kt[1];
		K3SkinnyTargetSet(&kt[0], b->mla_index_key_weight, b->index_key_bf16, 0, K3_INDEX_DIM, K3_INDEX_DIM, 0u);
		return K3ExactSplitLaunch(kt, 1u, b->normed_bf16, rows, K3_HIDDEN, stream);
	}
#endif
	return K3ProjectC(b, b->normed_bf16, b->mla_index_key_weight, 0,
		b->index_key_bf16, rows, K3_HIDDEN, K3_INDEX_DIM, mps, stream);
}

#if defined(LM_GPU_LAUNCH_ACTIVE)
static inline int32_t K3IdxSkipQuery(
	const K3LayerBuffers *b, uint32_t rows, uint32_t mps, uint32_t head_done, SparkGpuStream stream)
{
	uint32_t q_small = (rows <= LM_SKINNY_ROWS_WIDE && !b->prefill_wave) || b->row_invariant;
	if ( q_small )
	{
		if ( K3Skl2_k3_index_q_exact_skip_128(K3_INDEX_QUERY / 8u, 1u, 1u, 0u, 1u, stream,
					b->mla_index_query_weight, b->latent_bf16, b->index_query_bf16, b->sequence_of_row,
					b->context_length, b->positions, rows, K3_Q_LORA_RANK, K3_INDEX_QUERY, K3_INDEX_TOPK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		int32_t s = K3IdxQWide(b->mla_index_query_weight, b->latent_bf16, b->index_query_bf16,
			b->sequence_of_row, b->context_length, b->positions, rows, stream);
		if ( s != LM_LAUNCH_OK )
			return s;
	}
	if ( head_done )
		return LM_LAUNCH_OK;
	if ( !LmIsAligned16(b->mla_index_head_weight) || !LmIsAligned16(b->normed_bf16) )
		return K3ProjectC(b, b->normed_bf16, b->mla_index_head_weight, 0,
			b->index_head_bf16, rows, K3_HIDDEN, K3_INDEX_HEADS, mps, stream);
	SparkGpuError err;
	uint32_t h_small = (rows <= 64u && !b->prefill_wave) || b->row_invariant;
	if ( h_small )
		err = K3Skl2_k3_index_head_skip_128((K3_INDEX_HEADS + 3u) / 4u, rows, 1u, 0u, 1u, stream,
			b->mla_index_head_weight, b->normed_bf16, b->index_head_bf16, b->sequence_of_row,
			b->context_length, b->positions, rows, K3_HIDDEN, K3_INDEX_HEADS, K3_INDEX_TOPK);
	else
	{
		LmWeightPrefetchNote(stream, b->mla_index_head_weight, (uint64_t)K3_INDEX_HEADS * K3_HIDDEN * sizeof(uint16_t));
		err = K3Skl2_k3_index_head_mma_skip_32x32((rows + 31u) / 32u, 1u, 1u, 0u, 1u, stream,
			b->mla_index_head_weight, b->normed_bf16, b->index_head_bf16, b->sequence_of_row,
			b->context_length, b->positions, rows, K3_HIDDEN, K3_INDEX_HEADS, K3_INDEX_TOPK);
	}
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#endif

static inline int32_t K3MlaIndex(const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	if ( !K3Indexed(b) )
		return LM_LAUNCH_OK;
	uint32_t ok = b->index_key_bf16 && b->index_query_bf16 && b->index_head_bf16 &&
		b->index_shard.shard.degree == b->kv_shard.degree && LmKvViewIsConfigured(b->index_shard.pages);
	if ( !ok )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	uint32_t head_done = 0u;
	int32_t s = K3IdxProjectKey(b, rows, mps, stream, &head_done);
	if ( s != LM_LAUNCH_OK )
		return s;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	const uint32_t *ws = b->slots ? b->slots : b->positions;
	if ( K3Skl2_k3_layer_norm_kv_shard_store_32(rows, 1u, 1u, 0u, 1u, stream, &b->index_shard, b->index_key_bf16,
				b->mla_index_norm_weight, b->mla_index_norm_bias, b->sequence_of_row, ws,
				rows, K3_INDEX_EPSILON, K3_INDEX_KV_PAGE_SLOTS, K3_INDEX_KV_SLOT_BYTES) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
	if ( !b->index_active )
		return LM_LAUNCH_OK;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t q_al = K3IdxCanSkip(b) && LmIsAligned16(b->mla_index_query_weight) &&
		LmIsAligned16(b->latent_bf16) && LmIsAligned16(b->index_query_bf16);
	if ( q_al )
		return K3IdxSkipQuery(b, rows, mps, head_done, stream);
#endif
	s = K3ProjectC(b, b->latent_bf16, b->mla_index_query_weight, 0,
		b->index_query_bf16, rows, K3_Q_LORA_RANK, K3_INDEX_QUERY, mps, stream);
	return s != LM_LAUNCH_OK || head_done ? s :
		K3ProjectC(b, b->normed_bf16, b->mla_index_head_weight, 0,
			b->index_head_bf16, rows, K3_HIDDEN, K3_INDEX_HEADS, mps, stream);
}
#define K3LayerMlaIndexC K3MlaIndex

static inline int32_t K3MlaIdxSelect(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	uint32_t first = K3IndexFirst(b), count = K3IndexCount(b, rows), stride = b->index_score_stride;
	float scale = (float)(K3_INDEX_SCALE / sqrtf(K3_INDEX_HEADS));
	uint32_t ok = b->index_active && count && stride && b->index_keep &&
		(uint64_t)count * stride <= b->index_score_floats;
	if ( !ok )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint16_t *iq = b->index_query_bf16 + (uint64_t)first * K3_INDEX_QUERY;
	const uint16_t *ih = b->index_head_bf16 + (uint64_t)first * K3_INDEX_HEADS;
	SparkGpuError err;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( !b->fork_positions && !b->slot_offsets )
		err = K3Skl2_k3_sparse_score_slots_256(LmIndexScoreBlocks(stride),
			(count + LM_INDEX_SCORE_SHARED_ROWS - 1u) / LM_INDEX_SCORE_SHARED_ROWS, 1u, 0u, 1u, stream,
			iq, ih, &b->index_shard, b->sequence_of_row + first, b->context_length,
			b->positions + first, count, stride, scale, b->index_scores, K3_INDEX_TOPK, K3_INDEX_KV_PAGE_SLOTS);
	else
#endif
		err = LmWeightedSparseScoreLaunchC(K3_INDEX_KV_PAGE_SLOTS, K3_INDEX_KV_SLOT_BYTES, K3_INDEX_HEADS,
			K3_INDEX_DIM, 0u, 0u, 0, b->index_shard, iq, ih, b->sequence_of_row + first, b->context_length,
			b->positions + first, count, stride, scale, b->index_scores, stream,
			b->fork_positions ? b->fork_positions + first : 0,
			b->slot_offsets ? b->slot_offsets + first : 0, K3_INDEX_TOPK);
	if ( err != SPARK_GPU_SUCCESS ||
			LmIndexSelectLocalLaunchC(b->kv_shard, b->index_scores, stride, b->sequence_of_row + first,
				b->context_length, b->positions + first, b->index_keep, K3_INDEX_TOPK,
				count, b->index_send, b->index_error, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}
#define K3LayerMlaIndexSelect K3MlaIdxSelect

static inline int32_t K3MlaIdxMerge(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	uint32_t count = K3IndexCount(b, rows), share = K3IndexShare(b, count), own = K3IndexOwnRows(b, count, share);
	uint32_t first = K3IndexFirst(b) + b->kv_shard.rank * share, merged = share ? own : count;
	if ( !b->index_active || !count || (share && !b->index_selected_own) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( !merged )
		return LM_LAUNCH_OK;
	uint32_t *dst = share ? b->index_selected_own : b->index_selected + (uint64_t)first * K3_INDEX_TOPK;
	return LmIndexSelectMergeLaunchC(b->index_received, (uint64_t)(share ? share : count) * b->index_keep,
			b->kv_shard, b->index_keep, b->sequence_of_row + first, b->context_length, b->positions + first,
			K3_INDEX_TOPK, K3_INDEX_TOPK, merged, b->index_bitmap_words, b->index_bitmaps,
			dst, b->index_error, stream) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMlaIndexMerge K3MlaIdxMerge

static inline int32_t K3MlaGate(const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	uint32_t gate_rows = K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t spk = !b->prefill_wave && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u && !b->row_invariant &&
		b->gate_up_bf16 && LmIsAligned16(b->mla_gate_weight) && LmIsAligned16(b->normed_bf16) && !(gate_rows & 1u);
	if ( spk )
		return K3SplitKOne(b->mla_gate_weight, b->gate_bf16, gate_rows,
			b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 4u, 0, stream);
#endif
	return K3ProjectC(b, b->normed_bf16, b->mla_gate_weight, 0, b->gate_bf16, rows, K3_HIDDEN, gate_rows, mps, stream);
}
#define K3LayerMlaGate K3MlaGate

static inline int32_t K3MlaExpandProj(
	const K3LayerBuffers *b, uint32_t heads, uint32_t rows, uint32_t prefill_wave, SparkGpuStream stream)
{
	if ( b->shard_mha || (b->shard_gather && b->shard_gather_expanded) )
		return LM_LAUNCH_OK;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	LmWeightPrefetchNote(stream, b->mla_kv_b_value_weight,
		(uint64_t)heads * K3_V_HEAD_DIM * K3_KV_LORA_RANK * sizeof(uint16_t));
#endif
	return LmPerHeadProjectChainLaunchC(K3_KV_LORA_RANK, K3_V_HEAD_DIM, K3_KV_LORA_RANK, 0u, K3_V_HEAD_DIM,
			b->attention_out_bf16, b->mla_kv_b_value_weight, b->value_bf16,
			heads, rows, stream, b->row_invariant, prefill_wave) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3MlaGated(
	const K3LayerBuffers *b, uint32_t rows, uint32_t gate_ready, uint32_t mps, SparkGpuStream stream)
{
	int32_t s = K3MlaExpandProj(b, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), rows, b->prefill_wave, stream);
	if ( s == LM_LAUNCH_OK && !gate_ready )
		s = K3MlaGate(b, rows, mps, stream);
	if ( s != LM_LAUNCH_OK )
		return s;
	return NormSkl2_lm_output_gate_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->value_bf16,
			b->gate_bf16, K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM)) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMlaGatedC K3MlaGated

#define K3_MLA_OUT_SIG \
	const K3LayerBuffers *b, uint32_t rows, uint16_t *partial_accumulate, \
	uint32_t gate_ready, uint32_t mps, SparkGpuStream stream

static inline int32_t K3MlaOutput(K3_MLA_OUT_SIG)
{
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t fast = b->tp_sharded && !b->mla_out_scale &&
		((rows <= LM_SKINNY_ROWS_WIDE && !b->prefill_wave) || b->row_invariant) &&
		K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) == 6u &&
		K3_RANK_DIM(b, mla_out_input, K3_MLA_OUT_DIM) == 6u * K3_V_HEAD_DIM &&
		K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM) == 6u * K3_V_HEAD_DIM &&
		LmIsAligned16(b->mla_out_weight) && LmIsAligned16(b->attention_out_bf16);
	if ( fast )
	{
		int32_t st = K3MlaExpandProj(b, 6u, rows, 0u, stream);
		if ( st == LM_LAUNCH_OK && !gate_ready )
			st = K3MlaGate(b, rows, mps, stream);
		if ( st != LM_LAUNCH_OK )
			return st;
		LmWeightPrefetchNote(stream, b->mla_out_weight, (uint64_t)K3_HIDDEN * 6u * K3_V_HEAD_DIM * sizeof(uint16_t));
		return K3_ROW_DISPATCH_4(rows, K3Skl2_k3_mla_gate_out_r1, K3Skl2_k3_mla_gate_out_r4,
				K3Skl2_k3_mla_gate_out_r8, K3Skl2_k3_mla_gate_out_r16, K3_HIDDEN / 32u,
				(rows + 15u) / 16u, 1u, 0u, 1u, stream, b->value_bf16, b->gate_bf16,
				b->mla_out_weight, b->attention_out_bf16, rows, K3_HIDDEN) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	int32_t s = K3MlaGated(b, rows, gate_ready, mps, stream);
	return s != LM_LAUNCH_OK ? s : K3ProjectAcc(b, b->value_bf16, b->mla_out_weight, b->mla_out_scale,
		b->attention_out_bf16, b->tp_sharded ? 0 : partial_accumulate,
		rows, K3_RANK_DIM(b, mla_out_input, K3_MLA_OUT_DIM), K3_HIDDEN, mps, stream);
}
#define K3LayerMlaOutputC K3MlaOutput

#define K3_MLA_SIG \
	const K3LayerBuffers *b, uint32_t rows, uint32_t context, \
	uint16_t *partial_accumulate, uint32_t mps, SparkGpuStream stream

static inline int32_t K3LayerMlaC(K3_MLA_SIG)
{
	(void)context;
	if ( b->kv_shard.degree > 1u || K3Indexed(b) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	int32_t s = K3MlaQuery(b, rows, mps, stream);
	if ( s != LM_LAUNCH_OK )
		return s;
	if ( LmAttentionDecodeLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES,
				b->query_bf16, b->cache, b->sequence_of_row, b->context_length, 0, 0u,
				K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), K3_MLA_QK_SCALE,
				b->attention_out_bf16, rows, b->positions, b->fork_positions, b->slot_offsets, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3MlaOutput(b, rows, partial_accumulate, 0u, mps, stream);
}

static inline uint32_t K3MlaShardReady(const K3LayerBuffers *b, uint32_t rows)
{
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	uint32_t ok = b->kv_shard.degree > 1u && heads * b->kv_shard.degree == K3_MLA_HEADS &&
		SparkKvShardValid(b->kv_shard, K3_KV_PAGE_SLOTS) != 0u &&
		b->cache_shard.shard.degree == b->kv_shard.degree && b->cache_shard.shard.rank == b->kv_shard.rank &&
		LmKvViewIsConfigured(b->cache_shard.pages) && b->shard_query_gathered_bf16 &&
		b->shard_partials_f32 && b->shard_partials_received_f32;
	return ok && b->shard_query_rank_stride >= (uint64_t)rows * heads * K3_MLA_KV_A_DIM &&
		b->shard_partial_rank_stride >= (uint64_t)rows * heads * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK);
}

static inline int32_t K3MlaShardPart(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( !K3MlaShardReady(b, rows) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	LmKvAnyView any_cache = LmKvShardToAnyView(b->cache_shard);
	uint32_t coop = b->index_active || b->row_invariant || K3Indexed(b) ||
		!b->prefill_wave || rows < LM_LATENT_SHARD_PREFILL_MIN_ROWS;
	if ( coop )
	{
		const uint32_t *sel = b->index_active ? b->index_selected : 0;
		uint32_t tk = b->index_active ? K3_INDEX_TOPK : 0u;
		return LmLatentShardAttendCoopLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES,
				K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM, any_cache,
				b->shard_query_gathered_bf16, b->shard_query_rank_stride, heads, b->sequence_of_row,
				b->context_length, b->positions, sel, tk, tk, K3_MLA_QK_SCALE,
				b->shard_partials_received_f32, b->shard_received_floats, b->shard_split_done,
				b->shard_split_done_count, b->shard_partials_f32, b->shard_partial_rank_stride,
				rows, stream, b->fork_positions, b->slot_offsets, LM_LATENT_SHARD_COOP_CHUNK_TILES) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	return LmLatentShardPrefillRowsLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES,
			K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM, 1u, any_cache,
			b->shard_query_gathered_bf16, b->shard_query_rank_stride, heads, heads * any_cache.shard.degree,
			b->sequence_of_row, b->context_length, b->positions, K3_MLA_QK_SCALE,
			b->shard_partials_f32, b->shard_partial_rank_stride, rows, 1u, 0u, stream,
			LmLatentShardDenseC(heads, 0, 0)) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMlaShardPartialsC K3MlaShardPart

static inline uint32_t K3MlaWinKeys(const K3LayerBuffers *b, uint32_t window)
{
	if ( b->shard_gather_windows <= 1u )
		return b->shard_gather_most_keys;
	uint32_t begin = window * b->shard_gather_window_keys;
	if ( begin >= b->shard_gather_most_keys )
		return 0u;
	uint32_t rem = b->shard_gather_most_keys - begin;
	return rem < b->shard_gather_window_keys ? rem : b->shard_gather_window_keys;
}

static inline uint64_t K3MlaWinStride(const K3LayerBuffers *b, uint32_t window)
{
	if ( b->shard_gather_windows <= 1u )
		return b->shard_gather_stride;
	uint64_t unit = (uint64_t)K3_HIDDEN * sizeof(uint16_t);
	return ((uint64_t)K3MlaWinKeys(b, window) * K3_MLA_KV_A_DIM * sizeof(uint16_t) + unit - 1u) / unit * unit;
}
#define K3LayerMlaWindowStride K3MlaWinStride

static inline const uint8_t *K3MlaWinLanding(const K3LayerBuffers *b, uint32_t window)
{
	if ( b->shard_gather_direct )
		return (const uint8_t *)b->shard_partials_received_f32;
	return b->shard_gather_keys + (b->shard_gather_windows <= 1u
		? 0u : (uint64_t)(window & 1u) * b->shard_gather_buffer_bytes);
}
#define K3LayerMlaWindowLanding K3MlaWinLanding

static inline const uint8_t *K3MlaWinSend(const K3LayerBuffers *b, uint32_t window)
{
	uint64_t off = b->shard_gather_windows <= 1u ? 0u
		: (uint64_t)window * b->shard_gather_window_keys * K3_MLA_KV_A_DIM * sizeof(uint16_t);
	return b->shard_gather_send + off;
}
#define K3LayerMlaWindowSend K3MlaWinSend

static inline uint32_t K3MlaGatherOk(const K3LayerBuffers *b, uint32_t rows)
{
	uint64_t kb = (uint64_t)K3_MLA_KV_A_DIM * sizeof(uint16_t);
	uint32_t cold = b->shard_gather_direct && !b->shard_gather_prior_ctx;
	uint32_t base = K3MlaShardReady(b, rows) && b->shard_gather && rows > LM_SKINNY_ROWS_WIDE && !b->row_invariant &&
		b->shard_gather_list && b->shard_gather_offset && b->shard_gather_context &&
		b->shard_gather_send && b->shard_gather_keys && (b->shard_gather_most_keys || cold);
	if ( !base )
		return 0u;
	if ( b->shard_gather_windows <= 1u )
		return cold || b->shard_gather_stride >= (uint64_t)b->shard_gather_most_keys * kb;
	return b->shard_gather_window_keys && b->shard_gather_running && b->shard_gather_buffer_bytes &&
		b->shard_gather_stride >= (uint64_t)b->shard_gather_window_keys * kb &&
		(uint64_t)(b->shard_gather_windows - 1u) * b->shard_gather_window_keys < b->shard_gather_most_keys &&
		(uint64_t)b->shard_gather_windows * b->shard_gather_window_keys >= b->shard_gather_most_keys;
}
#define K3LayerMlaGatherReady K3MlaGatherOk
