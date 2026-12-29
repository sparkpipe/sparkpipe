#pragma once

static inline SparkStatus E55VhaChunk(
	E55State *s, const E55Layer *L, uint16_t *o_buf, const E55Frame *f, const uint32_t d[5])
{
	const CudaStageState *base = E55BaseC(s);
	const uint32_t first = d[0];
	const uint32_t chunk = d[1];
	const uint32_t head_dim = d[2];
	const uint32_t nope_dim = d[3];
	const uint32_t mode = d[4];
	const uint32_t deg = base->tp_degree;
	const uint32_t upr = 2u * E55_VHA_RANK * head_dim / E55_HIDDEN;
	uint16_t *o_ptr = o_buf + (uint64_t)first * E55_LOCAL_HEADS * head_dim;
	const uint16_t *g_ptr = mode == 2u
		? s->mla.o_gate + (uint64_t)first * E55_LOCAL_HEADS * head_dim : s->mla.o_gate;
	const uint32_t *pos_ptr = f->step->positions != 0 ? f->step->positions + first : 0;
	const float *z_src = deg > 1u ? (const float *)s->mla.gathered : s->vha_z;
	if ( Ernie55Skl2_e55_vha_u_proj_256(
			E55_VHA_RANK, chunk, 1u, 0u, 1u, f->stream, o_ptr, L->vha_u, s->vha_z,
			chunk, E55_LOCAL_HEADS, head_dim, E55_VHA_RANK) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( deg > 1u )
	{
		const SparkStatus st = CudaStageRoundNoWire(
			base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			chunk * upr, 0u, s->vha_z, s->mla.gathered);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	if ( Ernie55Skl2_e55_vha_v_post_256(
			E55_LOCAL_HEADS, chunk, 1u, 0u, 1u, f->stream, o_ptr, L->vha_v, z_src, g_ptr,
			s->hca_inv_freq, pos_ptr, chunk, E55_LOCAL_HEADS, head_dim, E55_VHA_RANK,
			nope_dim, mode, deg) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55VhaRun(
	E55State *s, const E55Layer *L, uint16_t *o_buf, const E55Frame *f, const uint32_t dims[4])
{
	if ( dims[3] == 1u && f->step->positions == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t first = 0u; first < dims[0]; first += CUDA_STAGE_SELECT_CHUNK )
	{
		const uint32_t chunk = CudaStageMinU32(dims[0] - first, CUDA_STAGE_SELECT_CHUNK);
		const uint32_t d[5] = { first, chunk, dims[1], dims[2], dims[3] };
		const SparkStatus st = E55VhaChunk(s, L, o_buf, f, d);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	return SPARK_STATUS_OK;
}

#define E55RunVha(s, L, o_buf, rows, hdim, ndim, mode, step, stream) \
	E55VhaRun((s), (L), (o_buf), &(const E55Frame){ (step), (stream) }, \
		(const uint32_t[4]){ (rows), (hdim), (ndim), (mode) })

static inline SparkStatus E55HcaReplay(E55State *s, const E55Frame *f, const E55Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	if ( step->commit != 0u )
		return SPARK_STATUS_OK;
	if ( step->rows > E55_VERIFY_ROWS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint64_t r_off = (uint64_t)L->hca_slot * E55_VERIFY_ROWS * E55_HCA_DIM;
	const uint64_t elems = (uint64_t)step->rows * E55_HCA_DIM;
	if ( SparkGpuMemcpyAsync(
				s->replay_kv + r_off, s->mla.kv, elems * sizeof(uint16_t),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(
				s->replay_c_kv + r_off, s->c_kv_f32, elems * sizeof(float),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(
				s->replay_c_score + r_off, s->c_score_f32, elems * sizeof(float),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55HcaPrep(E55State *s, const E55Frame *f, const E55Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	CudaStageMlaBuf *b = &s->mla;
	const bool q_bad =
		CUDA_STAGE_LIN(f, &L->q_a, b->normed, b->q_c, rows, E55_HIDDEN, E55_Q_LORA) != LM_LAUNCH_OK ||
		Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(
			rows, 1u, 1u, 0u, 1u, f->stream, b->q_c, L->q_a_norm, b->q_c, E55_Q_LORA, E55_Q_LORA, E55_EPS) !=
			SPARK_GPU_SUCCESS ||
		CUDA_STAGE_LIN(f, &L->q_b, b->q_c, b->q, rows, E55_Q_LORA, E55_LOCAL_HEADS * E55_HCA_DIM) != LM_LAUNCH_OK;
	const bool kv_bad =
		CUDA_STAGE_LIN(f, &L->o_gate, b->q_c, b->o_gate, rows, E55_Q_LORA, E55_O_SLICE) != LM_LAUNCH_OK ||
		CUDA_STAGE_LIN(f, &L->hca_kv_a, b->normed, b->kv, rows, E55_HIDDEN, E55_HCA_DIM) != LM_LAUNCH_OK ||
		Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(
			rows, 1u, 1u, 0u, 1u, f->stream, b->kv, L->kv_norm, b->kv, E55_HCA_DIM, E55_HCA_DIM, E55_EPS) !=
			SPARK_GPU_SUCCESS;
	const bool c_bad =
		Ernie55Skl2_e55_hca_q_kv_rope_256(
			rows, 1u, 1u, 0u, 1u, f->stream, b->q, b->kv, s->hca_inv_freq, step->positions,
			rows, E55_LOCAL_HEADS, E55_HCA_DIM, E55_HCA_NOPE) != SPARK_GPU_SUCCESS ||
		CUDA_STAGE_BF16(f, L->comp_wkv, b->normed, 0, s->c_kv_f32, rows, E55_HIDDEN, E55_HCA_DIM) != LM_LAUNCH_OK ||
		CUDA_STAGE_BF16(f, L->comp_wgate, b->normed, 0, s->c_score_f32, rows, E55_HIDDEN, E55_HCA_DIM) != LM_LAUNCH_OK;
	if ( q_bad || kv_bad || c_bad )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return E55HcaReplay(s, f, L);
}

static inline SparkStatus E55HcaOut(
	E55State *s, const E55Frame *f, const E55Layer *L, uint64_t p_stride, uint64_t rec_u)
{
	const CudaStageState *base = E55BaseC(s);
	const uint32_t rows = f->step->rows;
	CudaStageMlaBuf *b = &s->mla;
	SparkStatus st = CudaStageRound(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		(uint32_t)(p_stride / rec_u), 0u, b->send, b->received);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( LmLatentShardMergeLaunchC(
			E55_HCA_DIM, b->received, p_stride, base->tp_degree, E55_LOCAL_HEADS, b->latent, rows, f->stream, 0) !=
			SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = E55VhaRun(s, L, b->latent, f, (const uint32_t[4]){ rows, E55_HCA_DIM, E55_HCA_NOPE, 1u });
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( CUDA_STAGE_LIN(f, &L->wo_a, b->latent, s->woa_part, rows, E55_LOCAL_HEADS * E55_HCA_DIM, E55_O_LORA) !=
			LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = CudaStageRound(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, E55_O_LORA, s->woa_part, s->woa_all);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Ernie55Skl2_e55_hca_woa_gate_256(
				rows, 1u, 1u, 0u, 1u, f->stream, s->woa_all, b->o_gate, s->woa_gated,
				rows, base->tp_rank, E55_O_SLICE, E55_O_LORA) != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->wo_b, s->woa_gated, b->partial, rows, E55_O_SLICE, E55_HIDDEN) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55HcaAttn(
	E55State *s, const E55Frame *f, const E55Layer *L, uint32_t layer_idx)
{
	const CudaStageState *base = E55BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint64_t rec_u = (uint64_t)E55_HIDDEN * 2u / 4u;
	const uint64_t raw = (uint64_t)rows * E55_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(E55_HCA_DIM);
	const uint64_t p_stride = (raw + rec_u - 1u) / rec_u * rec_u;
	const uint64_t l_off = (uint64_t)L->hca_slot * E55_REC_LAYER_BYTES;
	CudaStageMlaBuf *b = &s->mla;
	if ( base->kv_attached == 0u || p_stride > s->partial_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = E55HcaPrep(s, f, L);
	if ( st != SPARK_STATUS_OK )
		return st;
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Ernie55Skl2_e55_hca_ring_compress_256(
			step->sequences, 1u, 1u, 0u, 1u, f->stream, b->kv, s->c_kv_f32, s->c_score_f32,
			L->comp_ape, L->comp_norm, s->hca_inv_freq, step->positions, step->sequence_of_row,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, 0,
			s->hca_rec, &s->kv_views[layer_idx], E55_REC_SLOT_BYTES, l_off, step->sequences,
			step->commit != 0u ? 1u : 0u, 0u, E55_PAGE_SLOTS, E55_KV_SLOT_BYTES, E55_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	st = CudaStageRound(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		rows, E55_LOCAL_HEADS * E55_HCA_DIM, b->q, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Ernie55Skl2_e55_hca_attend_shard_256(
			rows, E55_HEADS, 1u, 0u, 1u, f->stream, b->gathered, b->kv, s->hca_rec, L->attn_sink,
			&s->kv_views[layer_idx], step->positions, step->sequence_of_row, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, b->send, p_stride, E55_REC_SLOT_BYTES,
			l_off, rows, step->sequences, E55_LOCAL_HEADS, base->tp_degree, base->tp_rank, E55_PAGE_SLOTS,
			E55_KV_SLOT_BYTES, E55_HCA_SCALE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return E55HcaOut(s, f, L, p_stride, rec_u);
}

static inline SparkStatus E55IdxProj(E55State *s, const E55Frame *f, const E55Layer *L, bool host_dense)
{
	const uint32_t rows = f->step->rows;
	CudaStageMlaBuf *b = &s->mla;
	if ( CUDA_STAGE_BF16(f, L->idx_k, b->normed, b->idx_k, 0, rows, E55_HIDDEN, E55_IDX_DIM) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( host_dense )
		return SPARK_STATUS_OK;
	if ( CUDA_STAGE_LIN(f, &L->idx_q, b->q_c, b->idx_q, rows, E55_Q_LORA, E55_IDX_WIDTH) != LM_LAUNCH_OK ||
			CUDA_STAGE_BF16(f, L->idx_weights, b->normed, 0, b->idx_weights, rows, E55_HIDDEN, E55_IDX_HEADS) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->has_flashindexer != 0u &&
			(CUDA_STAGE_BF16(f, L->fi_gate, b->normed, 0, b->fi_scores, rows, E55_HIDDEN, E55_IDX_HEADS) !=
				LM_LAUNCH_OK ||
			Ernie55Skl2_e55_flashindexer_select_128(
				rows, 1u, 1u, 0u, 1u, f->stream, b->fi_scores, L->fi_bias, b->idx_weights,
				rows, E55_IDX_HEADS, E55_FI_TOPK) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55DsaQuery(E55State *s, const E55Frame *f, const E55Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const bool prefill = CudaStagePrefillUnified(step);
	CudaStageMlaBuf *b = &s->mla;
	if ( rows == 1u && !prefill )
	{
		if ( Ernie55Skl2_glm52_kv_b_key_rope_b1_32(
				E55_KV_LORA / 16u, E55_LOCAL_HEADS, 1u, 0u, 1u, f->stream, b->q, L->uk, step->positions,
				s->dsa_inv_freq, b->query, E55_MLA_NOPE, E55_KV_LORA, E55_MLA_QK, 1u, 0u, 0.0f) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( LmPerHeadProjectChainLaunchC(
				E55_MLA_NOPE, E55_KV_LORA, E55_MLA_QK, 0u, E55_SLOT, b->q, L->uk, b->query,
				E55_LOCAL_HEADS, rows, f->stream, CudaStageExact(step), prefill ? 1u : 0u) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_glm52_prefill_extract_rope_256(
				(rows + 1u) / 2u, 1u, 1u, 0u, 1u, f->stream, b->q, b->query, step->positions,
				s->dsa_inv_freq, rows, E55_MLA_QK, E55_MLA_NOPE, E55_SLOT, E55_KV_LORA, 0.0f, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55DsaPrep(
	E55State *s, const E55Frame *f, const E55Layer *L, uint32_t layer_idx, bool host_dense)
{
	const CudaStageState *base = E55BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	CudaStageMlaBuf *b = &s->mla;
	const bool q_bad =
		CUDA_STAGE_LIN(f, &L->q_a, b->normed, b->q_c, rows, E55_HIDDEN, E55_Q_LORA) != LM_LAUNCH_OK ||
		Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(
			rows, 1u, 1u, 0u, 1u, f->stream, b->q_c, L->q_a_norm, b->q_c, E55_Q_LORA, E55_Q_LORA, E55_EPS) !=
			SPARK_GPU_SUCCESS ||
		CUDA_STAGE_LIN(f, &L->q_b, b->q_c, b->q, rows, E55_Q_LORA, E55_LOCAL_HEADS * E55_MLA_QK) != LM_LAUNCH_OK;
	const bool kv_bad =
		CUDA_STAGE_LIN(f, &L->o_gate, b->q_c, b->o_gate, rows, E55_Q_LORA, E55_LOCAL_HEADS * E55_MLA_V) !=
			LM_LAUNCH_OK ||
		CUDA_STAGE_BF16(f, L->dsa_kv_a, b->normed, b->kv, 0, rows, E55_HIDDEN, E55_SLOT) != LM_LAUNCH_OK;
	if ( q_bad || kv_bad )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Ernie55Skl2_m4_kv_prep_store_256(
			rows, 1u, 1u, 0u, 1u, f->stream, b->kv, L->kv_norm, s->dsa_inv_freq, step->positions,
			step->positions, step->sequence_of_row, &s->kv_views[layer_idx], 0u, E55_SLOT, E55_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	const SparkStatus st = E55IdxProj(s, f, L, host_dense);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Ernie55Skl2_e55_dsa_idx_prep_wht_128(
			host_dense ? rows : E55_IDX_HEADS + 1u, host_dense ? 1u : rows, 1u, 0u, 1u, f->stream,
			b->idx_q, b->idx_k, L->idx_k_norm, L->idx_k_bias, b->idx_weights, s->dsa_inv_freq,
			step->positions, step->positions, step->sequence_of_row, &s->idx_views[L->dsa_slot],
			host_dense ? 1u : 0u, E55_IDX_HEADS, E55_IDX_WSCALE, E55_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return E55DsaQuery(s, f, L);
}

static inline SparkStatus E55DsaScore(
	E55State *s, const E55Frame *f, const LmKvShardView *iv, uint64_t coff, const uint32_t sk[2])
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	CudaStageMlaBuf *b = &s->mla;
	if ( Ernie55Skl2_e55_sub_clamp_u32_256(
				(rows + E55_THREADS - 1u) / E55_THREADS, 1u, 1u, 0u, 1u, f->stream,
				step->positions, b->idx_positions, rows, E55_SWA) != SPARK_GPU_SUCCESS ||
			LmWeightedSparseScoreLaunchC(
				E55_PAGE_SLOTS, E55_INDEX_SLOT_BYTES, E55_IDX_HEADS, E55_IDX_DIM, 0u, 1u, 0, *iv,
				b->idx_q, b->idx_weights, step->sequence_of_row, step->context_length, b->idx_positions,
				rows, sk[0], 1.0f, b->idx_scores, f->stream, 0, 0, E55_IDX_TOPK) != SPARK_GPU_SUCCESS ||
			LmIndexSelectLocalLaunchC(
				iv->shard, b->idx_scores, sk[0], step->sequence_of_row, step->context_length, b->idx_positions,
				sk[1], E55_IDX_TOPK, rows, (uint8_t *)b->query + coff, E55Base(s)->kv_error, f->stream) !=
				SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55DsaIdx(
	E55State *s, const E55Frame *f, const LmKvShardView *iv, uint64_t *q_stride)
{
	const CudaStageState *base = E55BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint64_t unit_b = (uint64_t)E55_HIDDEN * 2u;
	const uint32_t gctx = (step->gather_context != 0u && step->gather_context <= s->context_capacity)
		? step->gather_context : s->context_capacity;
	const uint32_t lkeys = SparkKvShardGatherKeys(iv->shard, gctx);
	const uint32_t str = (lkeys > 0u && lkeys <= s->local_capacity) ? lkeys : s->local_capacity;
	const uint32_t keep = CudaStageMinU32(str, E55_IDX_TOPK);
	const uint64_t coff = (*q_stride) * 2u;
	const uint64_t cand_b = (uint64_t)rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint32_t gu = (uint32_t)((coff + cand_b + unit_b - 1u) / unit_b);
	CudaStageMlaBuf *b = &s->mla;
	SparkStatus st = E55DsaScore(s, f, iv, coff, (const uint32_t[2]){ str, keep });
	if ( st == SPARK_STATUS_OK )
		st = CudaStageRoundNoWire(
			base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, gu, 0u, b->query, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	*q_stride = (uint64_t)gu * E55_HIDDEN;
	const CudaStageIdxMerge m = {
		iv->shard, (const uint8_t *)b->gathered + coff, b->idx_positions,
		(uint64_t)gu * (unit_b / LM_INDEX_SHARD_CANDIDATE_BYTES), keep, E55_IDX_TOPK,
		0u, rows, s->bitmap_words, b->idx_bitmaps, b->selected, E55Base(s)->kv_error
	};
	st = CudaStageMergeChunked(step, &m, f->stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Ernie55Skl2_e55_dsa_merge_swa_topk_256(
				rows, 1u, 1u, 0u, 1u, f->stream, b->selected, step->positions, b->merged_sel,
				rows, E55_IDX_TOPK, E55_SWA, E55_IDX_MERGED) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_hy4_split_selected_256(
				rows, 1u, 1u, 0u, 1u, f->stream, iv->shard.degree, iv->shard.rank, iv->shard.grain,
				b->merged_sel, step->sequence_of_row, step->context_length, step->positions,
				E55_IDX_MERGED, b->split_positions, b->split_offsets) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55DsaOut(E55State *s, const E55Frame *f, const E55Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t exact = CudaStageExact(step);
	const bool prefill = CudaStagePrefillUnified(step);
	CudaStageMlaBuf *b = &s->mla;
	SparkGpuError err;
	if ( rows == 1u && !prefill )
		err = Ernie55Skl2_glm52_kv_b_value_b1_gate_32(
			E55_MLA_V / 16u, E55_LOCAL_HEADS, 1u, 0u, 1u, f->stream, b->latent, L->uv, 0, b->value,
			E55_KV_LORA, E55_MLA_V, E55_MLA_V, 0u, 0u);
	else if ( exact == 0u )
		err = Ernie55Skl2_glm52_kv_b_value_mma_gate_128(
			E55_MLA_V / LM_PROJECT_MMA_OUTPUTS, E55_LOCAL_HEADS,
			(rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS, 0u, 1u, f->stream,
			b->latent, L->uv, 0, b->value, E55_LOCAL_HEADS, rows, E55_KV_LORA, E55_MLA_V, E55_MLA_V, 0u, 0u);
	else
		err = LmPerHeadProjectChainLaunchC(
			E55_KV_LORA, E55_MLA_V, E55_KV_LORA, 0u, E55_MLA_V, b->latent, L->uv, b->value,
			E55_LOCAL_HEADS, rows, f->stream, exact, prefill ? 1u : 0u);
	if ( err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = E55VhaRun(s, L, b->value, f, (const uint32_t[4]){ rows, E55_MLA_V, 0u, 2u });
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( CUDA_STAGE_LIN(f, &L->wo_b, b->value, b->partial, rows, E55_LOCAL_HEADS * E55_MLA_V, E55_HIDDEN) !=
			LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55DsaAttn(
	E55State *s, const E55Frame *f, const E55Layer *L, uint32_t layer_idx)
{
	const CudaStageState *base = E55BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const bool host_dense = step->gather_context != 0u && step->gather_context <= E55_IDX_MERGED;
	const uint64_t rec_u = (uint64_t)E55_HIDDEN * 2u / 4u;
	const uint64_t raw = (uint64_t)rows * E55_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(E55_KV_LORA);
	const uint64_t p_stride = (raw + rec_u - 1u) / rec_u * rec_u;
	CudaStageMlaBuf *b = &s->mla;
	if ( base->kv_attached == 0u || p_stride > s->partial_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = E55DsaPrep(s, f, L, layer_idx, host_dense);
	if ( st != SPARK_STATUS_OK )
		return st;
	uint64_t q_stride = (uint64_t)rows * E55_LOCAL_HEADS * E55_SLOT;
	st = !host_dense
		? E55DsaIdx(s, f, &s->idx_views[L->dsa_slot], &q_stride)
		: CudaStageRound(
			base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			rows, E55_LOCAL_HEADS * E55_SLOT, b->query, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	const CudaStageLatentSpec ls = {
		E55_PAGE_SLOTS, E55_KV_PAGE_BYTES, E55_KV_SLOT_BYTES, E55_KV_LORA, E55_ROPE, E55_SLOT,
		E55_LOCAL_HEADS, E55_HEADS, E55_IDX_MERGED, E55_MLA_SCALE,
		q_stride, p_stride, rec_u, 0u, b->gathered,
		host_dense ? 0 : b->merged_sel, host_dense ? 0 : b->split_positions,
		host_dense ? 0 : b->split_offsets, L->attn_sink, b->send, b->received, b->latent, 0, 0, 0
	};
	st = CudaStageLatentShardAttend(base, f, &s->kv_views[layer_idx], &ls);
	return st == SPARK_STATUS_OK ? E55DsaOut(s, f, L) : st;
}
