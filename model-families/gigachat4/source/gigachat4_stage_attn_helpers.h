#pragma once

typedef struct Gc4AttnCtx
{
	Gc4State *s;
	const Gc4Frame *f;
	const Gc4Layer *L;
	const Gc4Variant *v;
	const CudaStageState *base;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	const LmKvShardView *kv_view, *iv;
	const uint32_t *store_pos;
	uint32_t rows, degree, exact, lh, gather_ctx, local_kv_keys, kv_pack_units, select_slice;
	uint64_t unit_bytes, record_unit, partial_stride, kv_rank_stride;
	bool prefill, host_dense, run_idx, use_kv_gather;
} Gc4AttnCtx;

static inline void Gc4InitGather(Gc4AttnCtx *c)
{
	const Gc4State *s = c->s;
	const SparkStageRunnerStep *step = c->step;
	const uint64_t unit_b = c->unit_bytes;
	const uint32_t gctx = (step->gather_context != 0u && step->gather_context <= s->context_capacity)
		? step->gather_context : 0u;
	const uint64_t send_cap = CudaStageIdxCommBytes(c->base->max_rows, c->degree, s->partial_stride, GC4_IDX_TOPK);
	const uint32_t lkeys = gctx != 0u ? SparkKvShardGatherKeys(c->kv_view->shard, gctx) : 0u;
	const uint32_t punits = lkeys != 0u
		? (uint32_t)(((uint64_t)lkeys * GC4_KV_SLOT_BYTES + unit_b - 1u) / unit_b) : 0u;
	const uint64_t rstride = (uint64_t)punits * unit_b;
	const uint32_t sslice = (c->rows + c->degree - 1u) / c->degree;
	const uint32_t keep = gctx != 0u ? CudaStageMinU32(lkeys, GC4_IDX_TOPK) : 0u;
	const uint64_t idx_b = (uint64_t)c->degree * sslice * keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const bool cap_ok = (s->collective_capacity == 0u || punits <= s->collective_capacity) &&
		punits <= s->indexing_units_max;
	const bool sz_ok = rstride <= send_cap && (c->host_dense || idx_b <= send_cap);
	c->gather_ctx = gctx;
	c->local_kv_keys = lkeys;
	c->kv_pack_units = punits;
	c->kv_rank_stride = rstride;
	c->select_slice = sslice;
	c->use_kv_gather = c->prefill && gctx >= c->rows && cap_ok && sz_ok;
}

static inline SparkStatus Gc4InitCtx(
	Gc4AttnCtx *c, Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *base = Gc4BaseC(s);
	const uint64_t unit_b = (uint64_t)v->hidden * 2u;
	const uint64_t rec_u = unit_b / 4u;
	const uint64_t raw = (uint64_t)step->rows * s->local_heads * LM_LATENT_SHARD_RECORD_FLOATS(GC4_KV_LORA);
	const uint64_t p_stride = (raw + rec_u - 1u) / rec_u * rec_u;
	if ( base->kv_attached == 0u || p_stride > s->partial_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	c->s = s;
	c->f = f;
	c->L = L;
	c->v = v;
	c->base = base;
	c->step = step;
	c->stream = f->stream;
	c->kv_view = &s->kv_views[L->full_slot];
	c->iv = &s->idx_views[L->full_slot];
	c->store_pos = step->tree != 0u ? step->slots : step->positions;
	c->rows = step->rows;
	c->degree = base->tp_degree;
	c->exact = CudaStageExact(step);
	c->lh = s->local_heads;
	c->prefill = CudaStagePrefillUnified(step);
	c->host_dense = (step->gather_context != 0u && step->gather_context <= GC4_IDX_TOPK) ||
		(step->context != 0u && step->context <= GC4_IDX_TOPK);
	c->run_idx = !c->host_dense;
	c->unit_bytes = unit_b;
	c->record_unit = rec_u;
	c->partial_stride = p_stride;
	Gc4InitGather(c);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4PrepQkv(const Gc4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const Gc4Layer *L = c->L;
	const bool q_bad =
		CUDA_STAGE_LIN(c->f, &L->q_a, b->normed, b->q_a, c->rows, c->v->hidden, GC4_Q_LORA) != LM_LAUNCH_OK ||
		Gc4NormApply(
			c->f, &L->q_a_norm,
			&(const Gc4NormSpec){ b->q_a, b->q_c, GC4_Q_LORA, GC4_NORM_GATE * c->v->alpha_q }) != SPARK_STATUS_OK ||
		CUDA_STAGE_LIN(c->f, &L->q_b, b->q_c, b->q, c->rows, GC4_Q_LORA, c->lh * GC4_QK_DIM) != LM_LAUNCH_OK;
	const bool kv_bad =
		CUDA_STAGE_LIN(c->f, &L->kv_a, b->normed, b->kv, c->rows, c->v->hidden, GC4_SLOT) != LM_LAUNCH_OK ||
		CUDA_STAGE_BF16(c->f, L->o_gate, b->normed, b->o_gate, 0, c->rows, c->v->hidden, c->lh * GC4_V_DIM) != LM_LAUNCH_OK;
	if ( q_bad || kv_bad )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(c->base, L->full_slot, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( GigaChat4Skl2_gc4_kv_prep_store_256(
			c->rows, 1u, 1u, 0u, 1u, c->stream, b->kv, L->kv_a_norm.w, L->kv_a_norm.gu, L->kv_a_norm.gd,
			c->s->inv_freq, c->step->positions, c->store_pos, c->step->sequence_of_row, c->kv_view,
			GC4_EPS, GC4_NORM_GATE * c->v->alpha_kv) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(c->base, L->full_slot, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4PrepIdx(const Gc4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const Gc4Layer *L = c->L;
	if ( CUDA_STAGE_BF16(c->f, L->idx_k, b->normed, b->idx_k, 0, c->rows, c->v->hidden, GC4_IDX_DIM) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( c->run_idx &&
			(CUDA_STAGE_LIN(c->f, &L->idx_q, b->q_c, b->idx_q, c->rows, GC4_Q_LORA, GC4_IDX_WIDTH) != LM_LAUNCH_OK ||
			CUDA_STAGE_BF16(c->f, L->idx_weights, b->normed, 0, b->idx_weights, c->rows, c->v->hidden, GC4_IDX_HEADS) !=
				LM_LAUNCH_OK) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( GigaChat4Skl2_gc4_index_prep_store_128(
			c->host_dense ? c->rows : (GC4_IDX_HEADS + 1u), c->host_dense ? 1u : c->rows, 1u, 0u, 1u, c->stream,
			b->idx_q, b->idx_k, L->idx_k_norm, b->idx_weights, c->s->inv_freq, c->step->positions,
			c->store_pos, c->step->sequence_of_row, c->iv, c->host_dense ? 1u : 0u, GC4_IDX_HEADS,
			GC4_IDX_WSCALE, GC4_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4PrepQuery(const Gc4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	if ( c->rows == 1u && !c->prefill )
	{
		const SparkGpuError ke = c->exact == 0u
			? GigaChat4Skl2_gc4_uk_b1(
				16u, c->lh, 1u, 0u, 1u, c->stream, b->q, c->L->uk, c->step->positions, c->s->inv_freq, b->query)
			: GigaChat4Skl2_glm52_kv_b_key_rope_b1_32(
				GC4_KV_LORA / 16u, c->lh, 1u, 0u, 1u, c->stream, b->q, c->L->uk, c->step->positions,
				c->s->inv_freq, b->query, GC4_QK_NOPE, GC4_KV_LORA, GC4_QK_DIM, 1u, 0u, 0.0f);
		if ( ke != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( LmPerHeadProjectChainLaunchC(
			GC4_QK_NOPE, GC4_KV_LORA, GC4_QK_DIM, 0u, GC4_SLOT, b->q, c->L->uk, b->query,
			c->lh, c->rows, c->stream, c->exact, c->prefill ? 1u : 0u) != SPARK_GPU_SUCCESS ||
			GigaChat4Skl2_gc4_prefill_extract_rope_32(
				c->rows, c->lh, 1u, 0u, 1u, c->stream, b->q, b->query, c->step->positions, c->s->inv_freq,
				c->rows, c->lh, GC4_QK_DIM, GC4_QK_NOPE, GC4_SLOT, GC4_KV_LORA) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4Merge(
	const Gc4AttnCtx *c, const void *cands, uint64_t rstride, const uint32_t dims[3], uint32_t *dst)
{
	const CudaStageIdxMerge m = {
		c->iv->shard, cands, 0, rstride, dims[0], GC4_IDX_TOPK, dims[1], dims[2],
		c->s->bitmap_words, c->s->mla.idx_bitmaps, dst, Gc4Base(c->s)->kv_error
	};
	return CudaStageMergeChunked(c->step, &m, c->stream);
}

static inline SparkStatus Gc4GatherTp(const Gc4AttnCtx *c, uint32_t keep, uint8_t *cand_local)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const uint32_t slice = c->select_slice;
	const uint32_t padded = slice * c->degree;
	const uint32_t own_f = c->base->tp_rank * slice;
	const uint32_t own_r = own_f < c->rows ? CudaStageMinU32(c->rows - own_f, slice) : 0u;
	if ( padded > c->rows )
	{
		const uint32_t blks = (uint32_t)(((uint64_t)(padded - c->rows) * keep + GC4_THREADS - 1u) / GC4_THREADS);
		if ( GigaChat4Skl2_g5n_pad_candidates_256(
				blks, 1u, 1u, 0u, 1u, c->stream, cand_local, c->rows, padded, keep) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkStatus st = CudaStageRound(
		c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, 4u * slice, keep, b->received, b->send);
	if ( st == SPARK_STATUS_OK )
		st = Gc4Merge(c, b->send, (uint64_t)slice * keep, (const uint32_t[3]){ keep, own_f, own_r }, b->split_positions);
	if ( st != SPARK_STATUS_OK )
		return st;
	return CudaStageRoundNoWire(
		c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		2u * slice, GC4_IDX_TOPK, b->split_positions, b->selected);
}

static inline SparkStatus Gc4GatherIdx(const Gc4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const uint32_t str = (c->local_kv_keys > 0u && c->local_kv_keys <= c->s->local_capacity)
		? c->local_kv_keys : c->s->local_capacity;
	const uint32_t keep = CudaStageMinU32(str, GC4_IDX_TOPK);
	uint8_t *cand = (uint8_t *)b->received;
	if ( LmWeightedSparseScoreLaunchC(
			GC4_PAGE_SLOTS, GC4_IDX_SLOT_BYTES, GC4_IDX_HEADS, GC4_IDX_DIM, 0u, 1u, 0, *c->iv,
			b->idx_q, b->idx_weights, c->step->sequence_of_row, c->step->context_length,
			c->step->positions, c->rows, str, GC4_IDX_QK_SCALE, b->idx_scores, c->stream, 0, 0, GC4_IDX_TOPK) !=
			SPARK_GPU_SUCCESS ||
			LmIndexSelectLocalLaunchC(
				c->iv->shard, b->idx_scores, str, c->step->sequence_of_row, c->step->context_length,
				c->step->positions, keep, GC4_IDX_TOPK, c->rows, cand, Gc4Base(c->s)->kv_error, c->stream) !=
				SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = c->degree > 1u
		? Gc4GatherTp(c, keep, cand)
		: Gc4Merge(c, cand, (uint64_t)c->rows * keep, (const uint32_t[3]){ keep, 0u, c->rows }, b->selected);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( GigaChat4Skl2_hy4_split_selected_256(
			c->rows, 1u, 1u, 0u, 1u, c->stream, c->iv->shard.degree, c->iv->shard.rank, c->iv->shard.grain,
			b->selected, c->step->sequence_of_row, c->step->context_length, c->step->positions,
			GC4_IDX_TOPK, b->split_positions, b->split_offsets) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4RunGather(const Gc4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	SparkStatus st = c->run_idx ? Gc4GatherIdx(c) : SPARK_STATUS_OK;
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( GigaChat4Skl2_g5n_gather_meta_32(
			1u, 1u, 1u, 0u, 1u, c->stream, c->step->sequence_of_row, c->gather_ctx,
			b->gather_seq, b->gather_offset, b->gather_context) != SPARK_GPU_SUCCESS ||
			LmKvShardGatherPackRangeLaunchC(
				*c->kv_view, b->gather_seq, b->gather_offset, b->gather_context, 1u, 0u,
				LM_KV_SHARD_KEYS_ALL, c->local_kv_keys, (uint8_t *)b->send, GC4_PAGE_SLOTS,
				GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, c->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = CudaStageRoundNoWire(
		c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, c->kv_pack_units, 0u, b->send, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	const CudaStageLatentSpec ls = {
		GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, GC4_KV_LORA, GC4_QK_ROPE, GC4_SLOT,
		c->lh, c->v->heads, GC4_IDX_TOPK, GC4_MLA_SCALE,
		(uint64_t)c->rows * c->lh * GC4_SLOT,
		(uint64_t)c->rows * c->lh * LM_LATENT_SHARD_RECORD_FLOATS(GC4_KV_LORA),
		c->record_unit, c->kv_rank_stride, b->query,
		c->host_dense ? 0 : b->selected, c->host_dense ? 0 : b->split_positions,
		c->host_dense ? 0 : b->split_offsets, 0, b->send, b->received, b->latent,
		b->gather_offset, b->gather_context, b->gathered
	};
	return CudaStageLatentGatherAttend(c->f, c->kv_view, &ls);
}

static inline SparkStatus Gc4StdScore(
	const Gc4AttnCtx *c, uint32_t str, uint32_t keep, uint64_t coff)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const SparkStageRunnerStep *step = c->step;
	if ( LmWeightedSparseScoreLaunchC(
				GC4_PAGE_SLOTS, GC4_IDX_SLOT_BYTES, GC4_IDX_HEADS, GC4_IDX_DIM, 0u, 1u, 0, *c->iv,
				b->idx_q, b->idx_weights, step->sequence_of_row, step->context_length, step->positions,
				c->rows, str, GC4_IDX_QK_SCALE, b->idx_scores, c->stream,
				step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0,
				GC4_IDX_TOPK) != SPARK_GPU_SUCCESS ||
			LmIndexSelectLocalLaunchC(
				c->iv->shard, b->idx_scores, str, step->sequence_of_row, step->context_length,
				step->positions, keep, GC4_IDX_TOPK, c->rows, (uint8_t *)b->query + coff,
				Gc4Base(c->s)->kv_error, c->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4StdSelect(const Gc4AttnCtx *c, uint64_t *q_stride)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const SparkStageRunnerStep *step = c->step;
	const uint32_t lkeys = SparkKvShardGatherKeys(
		c->iv->shard, c->gather_ctx != 0u ? c->gather_ctx : c->s->context_capacity);
	const uint32_t str = (lkeys > 0u && lkeys <= c->s->local_capacity) ? lkeys : c->s->local_capacity;
	const uint32_t keep = CudaStageMinU32(str, GC4_IDX_TOPK);
	const uint64_t coff = (*q_stride) * 2u;
	const uint64_t cand_b = (uint64_t)c->rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint32_t gu = (uint32_t)((coff + cand_b + c->unit_bytes - 1u) / c->unit_bytes);
	if ( Gc4StdScore(c, str, keep, coff) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = CudaStageRoundNoWire(
		c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, gu, 0u, b->query, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	*q_stride = (uint64_t)gu * c->v->hidden;
	st = Gc4Merge(
		c, (const uint8_t *)b->gathered + coff, (uint64_t)gu * (c->unit_bytes / LM_INDEX_SHARD_CANDIDATE_BYTES),
		(const uint32_t[3]){ keep, 0u, c->rows }, b->selected);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( GigaChat4Skl2_hy4_split_selected_256(
			c->rows, 1u, 1u, 0u, 1u, c->stream, c->iv->shard.degree, c->iv->shard.rank, c->iv->shard.grain,
			b->selected, step->sequence_of_row, step->context_length, step->positions,
			GC4_IDX_TOPK, b->split_positions, b->split_offsets) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t Gc4MlaSplits(const Gc4AttnCtx *c)
{
	const uint32_t eff = c->run_idx ? GC4_IDX_TOPK : c->step->context;
	if ( eff < 256u || c->lh == 0u )
		return 1u;
	uint32_t sp = eff / 128u;
	uint32_t hi = c->step->multiprocessors != 0u ? (c->step->multiprocessors * 2u) / c->lh : 10u;
	if ( hi < 1u )
		hi = 1u;
	if ( hi > 16u )
		hi = 16u;
	const uint32_t cap = (uint32_t)(c->s->partial_stride / ((uint64_t)c->lh * 516u));
	sp = CudaStageMinU32(sp, CudaStageMinU32(hi, cap));
	return sp > 1u ? sp : 1u;
}

static inline SparkStatus Gc4MlaDecode(const Gc4AttnCtx *c, uint64_t *q_stride)
{
	CudaStageMlaBuf *b = &c->s->mla;
	if ( c->run_idx )
	{
		const SparkStatus st = Gc4StdSelect(c, q_stride);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	const uint32_t sp = Gc4MlaSplits(c);
	const uint32_t *sel = c->run_idx ? b->selected : 0;
	if ( sp > 1u )
	{
		if ( GigaChat4Skl2_gc4_mla_sk(
				c->lh, sp, 1u, 0u, 1u, c->stream, c->kv_view, b->query, c->step->sequence_of_row,
				c->step->context_length, c->step->positions, sel, b->send, GC4_IDX_TOPK, sp,
				GC4_MLA_SCALE) != SPARK_GPU_SUCCESS ||
				GigaChat4Skl2_gc4_mla_red(c->lh, 1u, 1u, 0u, 1u, c->stream, b->send, b->latent, sp) !=
					SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( GigaChat4Skl2_gc4_mla_b1(
			c->lh, 1u, 1u, 0u, 1u, c->stream, c->kv_view, b->query, c->step->sequence_of_row,
			c->step->context_length, c->step->positions, sel, b->latent, GC4_IDX_TOPK,
			GC4_MLA_SCALE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4RunStd(const Gc4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	uint64_t q_stride = (uint64_t)c->rows * c->lh * GC4_SLOT;
	if ( c->degree == 1u && c->rows == 1u && !c->prefill && c->step->tree == 0u )
		return Gc4MlaDecode(c, &q_stride);
	const SparkStatus st = c->run_idx
		? Gc4StdSelect(c, &q_stride)
		: CudaStageAllGather(c->base, c->stream, c->rows, c->lh * GC4_SLOT, c->v->hidden, b->query, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	const CudaStageLatentSpec ls = {
		GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, GC4_KV_LORA, GC4_QK_ROPE, GC4_SLOT,
		c->lh, c->v->heads, GC4_IDX_TOPK, GC4_MLA_SCALE,
		q_stride, c->partial_stride, c->record_unit, 0u, b->gathered,
		c->host_dense ? 0 : b->selected, c->host_dense ? 0 : b->split_positions,
		c->host_dense ? 0 : b->split_offsets, 0, b->send, b->received, b->latent, 0, 0, 0
	};
	return CudaStageLatentShardAttend(c->base, c->f, c->kv_view, &ls);
}

static inline SparkGpuError Gc4ValChain(const Gc4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const Gc4Layer *L = c->L;
	if ( !c->prefill && c->rows == 1u )
		return GigaChat4Skl2_glm52_kv_b_value_b1_gate_32(
			GC4_V_DIM / 16u, c->lh, 1u, 0u, 1u, c->stream, b->latent, L->uv, 0, b->value,
			GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	if ( !c->prefill && c->rows == 2u )
		return GigaChat4Skl2_glm52_kv_b_value_chain_r2(
			GC4_V_DIM / 16u, c->lh, 1u, 0u, 1u, c->stream, b->latent, L->uv, 0, b->value,
			c->lh, c->rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	if ( !c->prefill && c->rows <= 4u )
		return GigaChat4Skl2_glm52_kv_b_value_chain_r4(
			GC4_V_DIM / 16u, c->lh, 1u, 0u, 1u, c->stream, b->latent, L->uv, 0, b->value,
			c->lh, c->rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	if ( !c->prefill && c->rows <= LM_PROJECT_CHAIN_ROWS )
		return GigaChat4Skl2_glm52_kv_b_value_chain_r8(
			GC4_V_DIM / 16u, c->lh, 1u, 0u, 1u, c->stream, b->latent, L->uv, 0, b->value,
			c->lh, c->rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	if ( c->exact == 0u )
		return GigaChat4Skl2_glm52_kv_b_value_mma_gate_128(
			GC4_V_DIM / LM_PROJECT_MMA_OUTPUTS, c->lh,
			(c->rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS, 0u, 1u, c->stream,
			b->latent, L->uv, 0, b->value, c->lh, c->rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	return LmPerHeadProjectChainLaunchC(
		GC4_KV_LORA, GC4_V_DIM, GC4_KV_LORA, 0u, GC4_V_DIM, b->latent, L->uv, b->value,
		c->lh, c->rows, c->stream, c->exact, c->prefill ? 1u : 0u);
}

static inline SparkStatus Gc4OutProj(const Gc4AttnCtx *c)
{
	CudaStageMlaBuf *b = &c->s->mla;
	const Gc4Layer *L = c->L;
	if ( c->rows == 1u && !c->prefill && c->exact == 0u )
	{
		if ( GigaChat4Skl2_gc4_uv_b1(8u, c->lh, 1u, 0u, 1u, c->stream, b->latent, L->uv, b->o_gate, b->value) !=
					SPARK_GPU_SUCCESS ||
				CUDA_STAGE_LIN(c->f, &L->o_proj, b->value, b->partial, c->rows, c->lh * GC4_V_DIM, c->v->hidden) !=
					LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( Gc4ValChain(c) != SPARK_GPU_SUCCESS ||
			GigaChat4Skl2_ling_output_gate_256(
				c->rows, 1u, 1u, 0u, 1u, c->stream, b->value, b->o_gate, c->lh * GC4_V_DIM) != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(c->f, &L->o_proj, b->value, b->partial, c->rows, c->lh * GC4_V_DIM, c->v->hidden) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}
