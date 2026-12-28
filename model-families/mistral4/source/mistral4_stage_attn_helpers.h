#pragma once

typedef struct M4AttnCtx
{
	M4State *s;
	const M4Frame *f;
	const CudaStageState *base;
	const M4Layer *layer;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	const LmKvShardView *kv_view;
	const uint32_t *store_pos;
	uint32_t rows, degree, exact, is_nope, rope_dim, q_slot, gather_ctx, local_keys, kv_units, select_slice;
	uint64_t unit_bytes, record_unit, partial_stride, kv_stride;
	bool prefill, has_idx, host_dense, run_idx, use_gather;
} M4AttnCtx;

static inline void MaInitGather(M4AttnCtx *c, uint32_t greq)
{
	const M4State *s = c->s;
	const uint64_t unit_b = c->unit_bytes;
	c->gather_ctx = (greq != 0u && greq <= s->context_capacity) ? greq : 0u;
	c->local_keys = c->gather_ctx != 0u ? SparkKvShardGatherKeys(c->kv_view->shard, c->gather_ctx) : 0u;
	c->kv_units = c->local_keys != 0u
		? (uint32_t)(((uint64_t)c->local_keys * M4_KV_SLOT_BYTES + unit_b - 1u) / unit_b) : 0u;
	c->kv_stride = (uint64_t)c->kv_units * unit_b;
	c->select_slice = (c->rows + c->degree - 1u) / c->degree;
	const uint64_t cap_b = CudaStageIdxCommBytes(c->base->max_rows, c->degree, s->partial_stride, M4_INDEX_TOPK);
	const uint32_t keep = c->gather_ctx != 0u ? CudaStageMinU32(c->local_keys, M4_INDEX_TOPK) : 0u;
	const uint64_t idx_b = (uint64_t)c->degree * c->select_slice * keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const bool fit_u = c->kv_units <= s->indexing_units_max &&
		(s->collective_capacity == 0u || c->kv_units <= s->collective_capacity);
	const bool fit_b = c->kv_stride <= cap_b && (c->host_dense || idx_b <= cap_b);
	c->use_gather = c->prefill && c->gather_ctx >= c->rows && fit_u && fit_b;
}

static inline void MaInitCtx(M4AttnCtx *c, M4State *s, const M4Frame *f, const M4Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t greq = step->gather_context;
	const uint64_t unit_b = (uint64_t)M4_HIDDEN * 2u;
	const uint64_t rec_u = unit_b / 4u;
	const uint64_t rec_n = (uint64_t)rows * M4_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(M4_LATENT);
	c->s = s;
	c->f = f;
	c->base = M4BaseC(s);
	c->layer = L;
	c->step = step;
	c->stream = f->stream;
	c->kv_view = &s->kv_views[L->kv_slot];
	c->store_pos = step->tree != 0u ? step->slots : step->positions;
	c->rows = rows;
	c->degree = c->base->tp_degree;
	c->exact = CudaStageExact(step);
	c->is_nope = L->is_nope;
	c->rope_dim = L->is_nope != 0u ? 0u : M4_QK_ROPE;
	c->q_slot = M4_LATENT + c->rope_dim;
	c->unit_bytes = unit_b;
	c->record_unit = rec_u;
	c->partial_stride = (rec_n + rec_u - 1u) / rec_u * rec_u;
	c->prefill = CudaStagePrefillUnified(step);
	c->has_idx = L->has_idx != 0u;
	c->host_dense = greq != 0u && greq <= M4_INDEX_TOPK;
	c->run_idx = c->has_idx && !c->host_dense;
	MaInitGather(c, greq);
}

static inline SparkStatus MaPrepQkv(const M4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const M4Layer *L = c->layer;
	const uint32_t kv_in = c->is_nope != 0u ? M4_LATENT : M4_SLOT;
	if ( CUDA_STAGE_LIN(c->f, &L->q, b->normed, b->q, c->rows, M4_HIDDEN, M4_LOCAL_HEADS * M4_HEAD_DIM) != LM_LAUNCH_OK ||
			Mistral4Skl2_m4_q_ssmax_scale_256(
				c->rows, 1u, 1u, 0u, 1u, c->stream, b->q, L->ss_s, L->ss_b,
				c->step->positions, c->rows, M4_LOCAL_HEADS, M4_HEAD_DIM) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( L->kv_shared != 0u )
		return SPARK_STATUS_OK;
	if ( CUDA_STAGE_BF16(c->f, L->kv_a, b->normed, b->kv, 0, c->rows, M4_HIDDEN, kv_in) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(c->base, L->kv_slot, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Mistral4Skl2_m4_kv_prep_store_256(
			c->rows, 1u, 1u, 0u, 1u, c->stream, b->kv, L->kv_norm, c->s->inv_freq, c->step->positions,
			c->store_pos, c->step->sequence_of_row, c->kv_view, c->is_nope, kv_in, M4_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(c->base, L->kv_slot, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MaPrepIdx(const M4AttnCtx *c)
{
	if ( !c->has_idx )
		return SPARK_STATUS_OK;
	const SparkStatus st = M4IdxProj(c->s, c->f, c->layer, c->host_dense);
	if ( st != SPARK_STATUS_OK )
		return st;
	CudaStageMlaBuf *b = &c->s->mla;
	const M4Layer *L = c->layer;
	if ( Mistral4Skl2_m4_index_prep_store_128(
			c->host_dense ? c->rows : M4_INDEX_HEADS + 1u, c->host_dense ? 1u : c->rows, 1u, 0u, 1u, c->stream,
			b->idx_q, b->idx_k, L->idx_k_norm, L->idx_k_bias, L->idx_ss_s, L->idx_ss_b, b->idx_weights,
			c->s->inv_freq, c->step->positions, c->store_pos, c->step->sequence_of_row, c->step->context_length,
			&c->s->idx_views[L->idx_slot], c->host_dense ? 1u : 0u, c->is_nope, M4_INDEX_HEADS, M4_INDEX_TOPK,
			M4_IDX_WSCALE, M4_INDEX_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MaPrepQuery(const M4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const uint32_t pf = c->prefill ? 1u : 0u;
	if ( c->is_nope != 0u )
	{
		if ( LmPerHeadProjectChainLaunchC(
				M4_QK_NOPE_NOPE, M4_LATENT, M4_HEAD_DIM, 0u, M4_LATENT, b->q, c->layer->uk, b->query,
				M4_LOCAL_HEADS, c->rows, c->stream, c->exact, pf) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( c->rows == 1u && !c->prefill )
	{
		if ( Mistral4Skl2_glm52_kv_b_key_rope_b1_32(
				M4_LATENT / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream, b->q, c->layer->uk, c->step->positions,
				c->s->inv_freq, b->query, M4_QK_NOPE_ROPE, M4_LATENT, M4_HEAD_DIM, 1u, 0u, 0.0f) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( LmPerHeadProjectChainLaunchC(
			M4_QK_NOPE_ROPE, M4_LATENT, M4_HEAD_DIM, 0u, M4_SLOT, b->q, c->layer->uk, b->query,
			M4_LOCAL_HEADS, c->rows, c->stream, c->exact, pf) != SPARK_GPU_SUCCESS ||
			Mistral4Skl2_glm52_prefill_extract_rope_256(
				(c->rows + 1u) / 2u, 1u, 1u, 0u, 1u, c->stream, b->q, b->query, c->step->positions,
				c->s->inv_freq, c->rows, M4_HEAD_DIM, M4_QK_NOPE_ROPE, M4_SLOT, M4_LATENT, 0.0f, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MaMerge(
	const M4AttnCtx *c, SparkKvShard sh, const void *cands, const uint32_t dims[4], uint32_t *dst)
{
	const uint64_t rstride = (uint64_t)dims[0] * dims[1];
	const CudaStageIdxMerge m = {
		sh, cands, 0, rstride, dims[1], M4_INDEX_TOPK, dims[2], dims[3],
		c->s->bitmap_words, c->s->mla.idx_bitmaps, dst, M4Base(c->s)->kv_error
	};
	return CudaStageMergeChunked(c->step, &m, c->stream);
}

static inline SparkStatus MaSplitSel(const M4AttnCtx *c, const LmKvShardView *iv)
{
	if ( Mistral4Skl2_hy4_split_selected_256(
			c->rows, 1u, 1u, 0u, 1u, c->stream, iv->shard.degree, iv->shard.rank, iv->shard.grain,
			c->s->mla.selected, c->step->sequence_of_row, c->step->context_length, c->step->positions,
			M4_INDEX_TOPK, c->s->mla.split_positions, c->s->mla.split_offsets) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MaGatherMerge(const M4AttnCtx *c, const LmKvShardView *iv, uint32_t keep)
{
	CudaStageMlaBuf *b = &c->s->mla;
	if ( c->degree == 1u )
		return MaMerge(c, iv->shard, b->received, (const uint32_t[4]){ c->rows, keep, 0u, c->rows }, b->selected);
	const uint32_t padded = c->select_slice * c->degree;
	const uint32_t own_f = c->base->tp_rank * c->select_slice;
	const uint32_t own_r = own_f < c->rows ? CudaStageMinU32(c->rows - own_f, c->select_slice) : 0u;
	if ( padded > c->rows )
	{
		const uint32_t bx = (uint32_t)(((uint64_t)(padded - c->rows) * keep + M4_THREADS - 1u) / M4_THREADS);
		if ( Mistral4Skl2_g5n_pad_candidates_256(
				bx, 1u, 1u, 0u, 1u, c->stream, (uint8_t *)b->received, c->rows, padded, keep) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkStatus st = CudaStageRound(
		c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		2u * c->select_slice, 2u * keep, b->received, b->send);
	if ( st == SPARK_STATUS_OK )
		st = MaMerge(c, iv->shard, b->send, (const uint32_t[4]){ c->select_slice, keep, own_f, own_r }, b->split_positions);
	if ( st != SPARK_STATUS_OK )
		return st;
	return CudaStageRoundNoWire(
		c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		c->select_slice, 2u * M4_INDEX_TOPK, b->split_positions, b->selected);
}

static inline SparkStatus MaGatherIdx(const M4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const LmKvShardView *iv = &c->s->idx_views[c->layer->idx_slot];
	const uint32_t str = (c->local_keys > 0u && c->local_keys <= c->s->local_capacity)
		? c->local_keys : c->s->local_capacity;
	const uint32_t keep = CudaStageMinU32(str, M4_INDEX_TOPK);
	if ( LmWeightedSparseScoreLaunchC(
				M4_PAGE_SLOTS, M4_INDEX_SLOT_BYTES, M4_INDEX_HEADS, M4_INDEX_DIM, 0u, 1u, 0, *iv,
				b->idx_q, b->idx_weights, c->step->sequence_of_row, c->step->context_length,
				c->step->positions, c->rows, str, 1.0f, b->idx_scores, c->stream, 0, 0, M4_INDEX_TOPK) !=
				SPARK_GPU_SUCCESS ||
			LmIndexSelectLocalLaunchC(
				iv->shard, b->idx_scores, str, c->step->sequence_of_row, c->step->context_length,
				c->step->positions, keep, M4_INDEX_TOPK, c->rows, (uint8_t *)b->received,
				M4Base(c->s)->kv_error, c->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = MaGatherMerge(c, iv, keep);
	return st == SPARK_STATUS_OK ? MaSplitSel(c, iv) : st;
}

static inline SparkStatus MaGatherAttend(const M4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	SparkStatus st = c->run_idx ? MaGatherIdx(c) : SPARK_STATUS_OK;
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Mistral4Skl2_g5n_gather_meta_32(
			1u, 1u, 1u, 0u, 1u, c->stream, c->step->sequence_of_row, c->gather_ctx,
			b->gather_seq, b->gather_offset, b->gather_context) != SPARK_GPU_SUCCESS ||
			LmKvShardGatherPackRangeLaunchC(
				*c->kv_view, b->gather_seq, b->gather_offset, b->gather_context, 1u, 0u,
				LM_KV_SHARD_KEYS_ALL, c->local_keys, (uint8_t *)b->send, M4_PAGE_SLOTS,
				M4_KV_PAGE_BYTES, M4_KV_SLOT_BYTES, c->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = CudaStageRoundNoWire(
		c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, c->kv_units, 0u, b->send, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	const CudaStageLatentSpec ls = {
		M4_PAGE_SLOTS, M4_KV_PAGE_BYTES, M4_KV_SLOT_BYTES, M4_LATENT, c->rope_dim, c->q_slot,
		M4_LOCAL_HEADS, M4_HEADS, M4_INDEX_TOPK, M4_QK_SCALE,
		(uint64_t)c->rows * M4_LOCAL_HEADS * c->q_slot,
		(uint64_t)c->rows * M4_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(M4_LATENT),
		c->record_unit, c->kv_stride, b->query,
		c->host_dense ? 0 : b->selected, c->host_dense ? 0 : b->split_positions,
		c->host_dense ? 0 : b->split_offsets, 0, b->send, b->received, b->latent,
		b->gather_offset, b->gather_context, b->gathered
	};
	return CudaStageLatentGatherAttend(c->f, c->kv_view, &ls);
}

static inline SparkGpuError MaScoreShard(const M4AttnCtx *c, const LmKvShardView *iv, uint32_t str)
{
	const uint32_t *forks = c->step->tree != 0u ? c->step->fork_positions : 0;
	const uint32_t *offs = c->step->tree != 0u ? c->step->slot_offsets : 0;
	const uint32_t tile = LM_INDEX_SCORE_TILE_POSITIONS;
	const uint32_t warps = LM_INDEX_SCORE_WARPS;
	if ( c->rows <= 8u )
	{
		const uint32_t bx = CudaStageMinU32((str + warps * tile - 1u) / (warps * tile), 48u);
		return Mistral4Skl2_glm52_index_score_skip_h32_r1(
			bx, c->rows, 1u, 0u, 1u, c->stream, c->s->mla.idx_q, c->s->mla.idx_weights, iv,
			c->step->sequence_of_row, c->step->context_length, c->step->positions, c->rows,
			str, 1.0f, c->s->mla.idx_scores, forks, offs, M4_INDEX_TOPK);
	}
	const uint32_t bx = CudaStageMinU32((str + tile - 1u) / tile, 48u);
	return Mistral4Skl2_glm52_index_score_skip_h32_r8(
		bx, (c->rows + warps - 1u) / warps, 1u, 0u, 1u, c->stream, c->s->mla.idx_q, c->s->mla.idx_weights, iv,
		c->step->sequence_of_row, c->step->context_length, c->step->positions, c->rows,
		str, 1.0f, c->s->mla.idx_scores, forks, offs, M4_INDEX_TOPK);
}

static inline SparkStatus MaShardIdx(const M4AttnCtx *c, uint64_t *q_stride)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const LmKvShardView *iv = &c->s->idx_views[c->layer->idx_slot];
	const uint32_t keys = SparkKvShardGatherKeys(iv->shard, c->gather_ctx != 0u ? c->gather_ctx : c->s->context_capacity);
	const uint32_t str = (keys > 0u && keys <= c->s->local_capacity) ? keys : c->s->local_capacity;
	const uint32_t keep = CudaStageMinU32(str, M4_INDEX_TOPK);
	const uint64_t coff = (*q_stride) * 2u;
	const uint64_t cand_b = (uint64_t)c->rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint32_t gu = (uint32_t)((coff + cand_b + c->unit_bytes - 1u) / c->unit_bytes);
	if ( MaScoreShard(c, iv, str) != SPARK_GPU_SUCCESS ||
			LmIndexSelectLocalLaunchC(
				iv->shard, b->idx_scores, str, c->step->sequence_of_row, c->step->context_length,
				c->step->positions, keep, M4_INDEX_TOPK, c->rows, (uint8_t *)b->query + coff,
				M4Base(c->s)->kv_error, c->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = CudaStageRoundNoWire(
		c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, gu, 0u, b->query, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	*q_stride = (uint64_t)gu * M4_HIDDEN;
	const uint32_t gc = (uint32_t)((uint64_t)gu * (c->unit_bytes / LM_INDEX_SHARD_CANDIDATE_BYTES) / keep);
	st = MaMerge(
		c, iv->shard, (const uint8_t *)b->gathered + coff, (const uint32_t[4]){ gc, keep, 0u, c->rows }, b->selected);
	return st == SPARK_STATUS_OK ? MaSplitSel(c, iv) : st;
}

static inline SparkStatus MaShardAttend(const M4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	uint64_t q_stride = (uint64_t)c->rows * M4_LOCAL_HEADS * c->q_slot;
	const SparkStatus st = c->run_idx
		? MaShardIdx(c, &q_stride)
		: CudaStageRound(
			c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			c->rows, M4_LOCAL_HEADS * c->q_slot, b->query, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	const CudaStageLatentSpec ls = {
		M4_PAGE_SLOTS, M4_KV_PAGE_BYTES, M4_KV_SLOT_BYTES, M4_LATENT, c->rope_dim, c->q_slot,
		M4_LOCAL_HEADS, M4_LOCAL_HEADS * c->degree, M4_INDEX_TOPK, M4_QK_SCALE,
		q_stride, c->partial_stride, c->record_unit, 0u, b->gathered,
		c->host_dense ? 0 : b->selected, c->host_dense ? 0 : b->split_positions,
		c->host_dense ? 0 : b->split_offsets, 0, b->send, b->received, b->latent, 0, 0, 0
	};
	return CudaStageLatentShardAttend(c->base, c->f, c->kv_view, &ls);
}

static inline SparkStatus MaRunValue(const M4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const M4Layer *L = c->layer;
	SparkGpuError err;
	if ( c->rows == 1u && !c->prefill )
		err = Mistral4Skl2_glm52_kv_b_value_b1_gate_32(
			M4_V_DIM / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream, b->latent, L->uv, 0, b->value,
			M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
	else if ( !c->prefill && c->rows == 2u )
		err = Mistral4Skl2_glm52_kv_b_value_chain_r2(
			M4_V_DIM / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream, b->latent, L->uv, 0, b->value,
			M4_LOCAL_HEADS, c->rows, M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
	else if ( !c->prefill && c->rows <= 4u )
		err = Mistral4Skl2_glm52_kv_b_value_chain_r4(
			M4_V_DIM / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream, b->latent, L->uv, 0, b->value,
			M4_LOCAL_HEADS, c->rows, M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
	else if ( !c->prefill && c->rows <= LM_PROJECT_CHAIN_ROWS )
		err = Mistral4Skl2_glm52_kv_b_value_chain_r8(
			M4_V_DIM / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream, b->latent, L->uv, 0, b->value,
			M4_LOCAL_HEADS, c->rows, M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
	else if ( c->exact == 0u )
		err = Mistral4Skl2_glm52_kv_b_value_mma_gate_128(
			M4_V_DIM / LM_PROJECT_MMA_OUTPUTS, M4_LOCAL_HEADS,
			(c->rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS, 0u, 1u, c->stream,
			b->latent, L->uv, 0, b->value, M4_LOCAL_HEADS, c->rows, M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
	else
		err = LmPerHeadProjectChainLaunchC(
			M4_LATENT, M4_V_DIM, M4_LATENT, 0u, M4_V_DIM, b->latent, L->uv, b->value,
			M4_LOCAL_HEADS, c->rows, c->stream, c->exact, c->prefill ? 1u : 0u);
	if ( err != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(c->f, &L->out, b->value, b->partial, c->rows, M4_LOCAL_HEADS * M4_V_DIM, M4_HIDDEN) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}
