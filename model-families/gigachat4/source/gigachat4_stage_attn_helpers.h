#ifndef GIGACHAT4_STAGE_ATTN_HELPERS_H
#define GIGACHAT4_STAGE_ATTN_HELPERS_H

typedef struct Gc4AttnCtx
{
	Gc4State *s;
	const Gc4Layer *L;
	const Gc4Variant *v;
	const CudaStageState *base;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	const LmKvShardView *kv_view;
	const LmKvShardView *iv;
	const uint32_t *store_pos;
	uint32_t rows;
	uint32_t degree;
	uint32_t exact;
	uint32_t lh;
	bool prefill;
	bool host_dense;
	bool run_idx;
	uint64_t unit_bytes;
	uint64_t record_unit;
	uint64_t partial_stride;
	uint32_t gather_ctx;
	uint32_t local_kv_keys;
	uint32_t kv_pack_units;
	uint64_t kv_rank_stride;
	uint32_t select_slice;
	uint32_t idx_keep;
	bool use_kv_gather;
} Gc4AttnCtx;

static inline SparkStatus Gc4InitCtx(
	Gc4AttnCtx *c, Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *base = Gc4BaseC(s);
	const uint32_t rows = step->rows;
	const uint32_t lh = s->local_heads;
	const uint64_t unit_bytes = (uint64_t)v->hidden * sizeof(uint16_t);
	const uint64_t record_unit = unit_bytes / sizeof(float);
	const uint64_t raw_stride =
		(uint64_t)rows * lh * LM_LATENT_SHARD_RECORD_FLOATS(GC4_KV_LORA);
	const uint64_t partial_stride =
		(raw_stride + record_unit - 1u) / record_unit * record_unit;
	const bool host_dense =
		(step->gather_context != 0u && step->gather_context <= GC4_IDX_TOPK) ||
		(step->context != 0u && step->context <= GC4_IDX_TOPK);
	if ( base->kv_attached == 0u || partial_stride > s->partial_stride )
	{
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	c->s = s;
	c->L = L;
	c->v = v;
	c->base = base;
	c->step = step;
	c->stream = f->stream;
	c->kv_view = &s->kv_views[L->full_slot];
	c->iv = &s->idx_views[L->full_slot];
	c->store_pos = step->tree != 0u ? step->slots : step->positions;
	c->rows = rows;
	c->degree = base->tp_degree;
	c->exact = Gc4RowExact(step);
	c->lh = lh;
	c->prefill = CudaStagePrefillUnified(step);
	c->host_dense = host_dense;
	c->run_idx = !host_dense;
	c->unit_bytes = unit_bytes;
	c->record_unit = record_unit;
	c->partial_stride = partial_stride;
	return SPARK_STATUS_OK;
}

static inline void Gc4InitGather(Gc4AttnCtx *c)
{
	const Gc4State *s = c->s;
	const CudaStageState *base = c->base;
	const SparkStageRunnerStep *step = c->step;
	const uint32_t gctx = step->gather_context;
	const uint32_t gather_ctx =
		(gctx != 0u && gctx <= s->context_capacity) ? gctx : 0u;
	const uint64_t comm_min =
		(uint64_t)c->degree * s->partial_stride * sizeof(float);
	const uint64_t rows_pad =
		(((uint64_t)base->max_rows + c->degree - 1u) / c->degree) * c->degree;
	const uint64_t cand_min =
		rows_pad * GC4_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t send_cap = comm_min > cand_min ? comm_min : cand_min;
	const uint32_t local_keys =
		gather_ctx != 0u ? SparkKvShardGatherKeys(c->kv_view->shard, gather_ctx) : 0u;
	const uint64_t pack_bytes =
		(uint64_t)local_keys * GC4_KV_SLOT_BYTES + c->unit_bytes - 1u;
	const uint32_t pack_units =
		local_keys != 0u ? (uint32_t)(pack_bytes / c->unit_bytes) : 0u;
	const uint64_t rank_stride = (uint64_t)pack_units * c->unit_bytes;
	const uint32_t select_slice = (c->rows + c->degree - 1u) / c->degree;
	uint32_t idx_keep = 0u;
	uint64_t idx_bytes;
	bool cap_ok;
	bool size_ok;
	bool idx_ok;
	if ( gather_ctx != 0u )
	{
		idx_keep = local_keys < GC4_IDX_TOPK ? local_keys : GC4_IDX_TOPK;
	}
	idx_bytes = (uint64_t)c->degree * select_slice * idx_keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
	cap_ok = s->collective_capacity == 0u || pack_units <= s->collective_capacity;
	size_ok = pack_units <= s->indexing_units_max && rank_stride <= send_cap;
	idx_ok = c->host_dense || idx_bytes <= send_cap;
	c->gather_ctx = gather_ctx;
	c->local_kv_keys = local_keys;
	c->kv_pack_units = pack_units;
	c->kv_rank_stride = rank_stride;
	c->select_slice = select_slice;
	c->idx_keep = idx_keep;
	c->use_kv_gather =
		c->prefill && gather_ctx >= c->rows && cap_ok && size_ok && idx_ok;
}

static inline SparkStatus Gc4PrepQkv(const Gc4AttnCtx *c)
{
	Gc4State *s = c->s;
	const Gc4Layer *L = c->L;
	const Gc4Variant *v = c->v;
	const SparkStageRunnerStep *step = c->step;
	SparkGpuStream stream = c->stream;
	const uint32_t rows = c->rows;
	const uint32_t lh = c->lh;
	const bool q_fail =
		Gc4Linear(&L->q_a, s->normed, s->q_a, rows, v->hidden, GC4_Q_LORA, step, stream) != LM_LAUNCH_OK ||
		Gc4RunGatedNorm(&L->q_a_norm, s->q_a, s->q_c, rows, GC4_Q_LORA,
			GC4_NORM_GATE * v->alpha_q, stream) != SPARK_STATUS_OK ||
		Gc4Linear(&L->q_b, s->q_c, s->q, rows, GC4_Q_LORA, lh * GC4_QK_DIM, step, stream) != LM_LAUNCH_OK;
	const bool kv_fail =
		Gc4Linear(&L->kv_a, s->normed, s->kv, rows, v->hidden, GC4_SLOT, step, stream) != LM_LAUNCH_OK ||
		Gc4Bf16Linear(L->o_gate, s->normed, s->o_gate, 0, rows, v->hidden,
			lh * GC4_V_DIM, step, stream) != LM_LAUNCH_OK;
	if ( q_fail || kv_fail )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageRowState(c->base, L->full_slot, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( GigaChat4Skl2_gc4_kv_prep_store_256(rows, 1u, 1u, 0u, 1u, stream, s->kv,
			L->kv_a_norm.w, L->kv_a_norm.gu, L->kv_a_norm.gd, s->inv_freq,
			step->positions, c->store_pos, step->sequence_of_row, c->kv_view,
			GC4_EPS, GC4_NORM_GATE * v->alpha_kv) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageRowState(c->base, L->full_slot, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4PrepIdx(const Gc4AttnCtx *c)
{
	Gc4State *s = c->s;
	const Gc4Layer *L = c->L;
	const Gc4Variant *v = c->v;
	const SparkStageRunnerStep *step = c->step;
	SparkGpuStream stream = c->stream;
	const uint32_t rows = c->rows;
	const uint32_t grid_x = c->host_dense ? rows : (GC4_IDX_HEADS + 1u);
	const uint32_t grid_y = c->host_dense ? 1u : rows;
	const uint32_t dense_flag = c->host_dense ? 1u : 0u;
	if ( Gc4Bf16Linear(L->idx_k, s->normed, s->idx_k, 0, rows, v->hidden,
			GC4_IDX_DIM, step, stream) != LM_LAUNCH_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( c->run_idx )
	{
		const bool q_bad =
			Gc4Linear(&L->idx_q, s->q_c, s->idx_q, rows, GC4_Q_LORA,
				GC4_IDX_WIDTH, step, stream) != LM_LAUNCH_OK;
		const bool w_bad =
			Gc4Bf16Linear(L->idx_weights, s->normed, 0, s->idx_weights, rows,
				v->hidden, GC4_IDX_HEADS, step, stream) != LM_LAUNCH_OK;
		if ( q_bad || w_bad )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	if ( GigaChat4Skl2_gc4_index_prep_store_128(grid_x, grid_y, 1u, 0u, 1u, stream,
			s->idx_q, s->idx_k, L->idx_k_norm, s->idx_weights, s->inv_freq,
			step->positions, c->store_pos, step->sequence_of_row, c->iv,
			dense_flag, GC4_IDX_HEADS, GC4_IDX_WSCALE, GC4_EPS) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4PrepQuery(const Gc4AttnCtx *c)
{
	Gc4State *s = c->s;
	const Gc4Layer *L = c->L;
	const SparkStageRunnerStep *step = c->step;
	SparkGpuStream stream = c->stream;
	const uint32_t rows = c->rows;
	const uint32_t lh = c->lh;
	const uint32_t prefill_flag = c->prefill ? 1u : 0u;
	if ( rows == 1u && !c->prefill )
	{
		if ( c->exact == 0u )
		{
			if ( GigaChat4Skl2_gc4_uk_b1(16u, lh, 1u, 0u, 1u, stream,
					s->q, L->uk, step->positions, s->inv_freq, s->query) != SPARK_GPU_SUCCESS )
			{
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			return SPARK_STATUS_OK;
		}
		if ( GigaChat4Skl2_glm52_kv_b_key_rope_b1_32(GC4_KV_LORA / 16u, lh, 1u, 0u, 1u,
				stream, s->q, L->uk, step->positions, s->inv_freq, s->query,
				GC4_QK_NOPE, GC4_KV_LORA, GC4_QK_DIM, 1u, 0u, 0.0f) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	if ( LmPerHeadProjectChainLaunchC(GC4_QK_NOPE, GC4_KV_LORA, GC4_QK_DIM, 0u, GC4_SLOT,
			s->q, L->uk, s->query, lh, rows, stream, c->exact, prefill_flag) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( GigaChat4Skl2_gc4_prefill_extract_rope_32(rows, lh, 1u, 0u, 1u, stream,
			s->q, s->query, step->positions, s->inv_freq, rows, lh,
			GC4_QK_DIM, GC4_QK_NOPE, GC4_SLOT, GC4_KV_LORA) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GatherTp(
	const Gc4AttnCtx *c, uint32_t keep, uint8_t *cand_local)
{
	Gc4State *s = c->s;
	const CudaStageState *base = c->base;
	SparkGpuStream stream = c->stream;
	const uint32_t slice = c->select_slice;
	const uint32_t padded_rows = slice * c->degree;
	const uint32_t own_first = base->tp_rank * slice;
	uint32_t own_rows = 0u;
	SparkStatus status;
	if ( own_first < c->rows )
	{
		const uint32_t rem = c->rows - own_first;
		own_rows = rem < slice ? rem : slice;
	}
	if ( padded_rows > c->rows )
	{
		const uint64_t pad_items =
			(uint64_t)(padded_rows - c->rows) * keep + GC4_THREADS - 1u;
		const uint32_t blocks = (uint32_t)(pad_items / GC4_THREADS);
		if ( GigaChat4Skl2_g5n_pad_candidates_256(blocks, 1u, 1u, 0u, 1u, stream,
				cand_local, c->rows, padded_rows, keep) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		4u * slice, keep, s->received, s->send);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	status = Gc4MergeChunked(s, c->iv->shard, s->send, (uint64_t)slice * keep,
		keep, c->step, own_first, own_rows, s->split_positions, stream);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	return CudaStageRoundNoWire(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		2u * slice, GC4_IDX_TOPK, s->split_positions, s->selected);
}

static inline SparkStatus Gc4GatherIdx(const Gc4AttnCtx *c)
{
	Gc4State *s = c->s;
	const SparkStageRunnerStep *step = c->step;
	SparkGpuStream stream = c->stream;
	const uint32_t local_keys = c->local_kv_keys;
	const bool keys_ok = local_keys > 0u && local_keys <= s->local_capacity;
	const uint32_t score_stride = keys_ok ? local_keys : s->local_capacity;
	const uint32_t keep = score_stride < GC4_IDX_TOPK ? score_stride : GC4_IDX_TOPK;
	uint8_t *cand_local = (uint8_t *)s->received;
	SparkStatus status;
	if ( LmWeightedSparseScoreLaunchC(GC4_PAGE_SLOTS, GC4_IDX_SLOT_BYTES, GC4_IDX_HEADS,
			GC4_IDX_DIM, 0u, 1u, 0, *c->iv, s->idx_q, s->idx_weights,
			step->sequence_of_row, step->context_length, step->positions, c->rows,
			score_stride, GC4_IDX_QK_SCALE, s->idx_scores, stream, 0, 0,
			GC4_IDX_TOPK) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( LmIndexSelectLocalLaunchC(c->iv->shard, s->idx_scores, score_stride,
			step->sequence_of_row, step->context_length, step->positions, keep,
			GC4_IDX_TOPK, c->rows, cand_local, Gc4Base(s)->kv_error, stream) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( c->degree > 1u )
	{
		status = Gc4GatherTp(c, keep, cand_local);
	}
	else
	{
		status = Gc4MergeChunked(s, c->iv->shard, cand_local,
			(uint64_t)c->rows * keep, keep, step, 0u, c->rows, s->selected, stream);
	}
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	if ( GigaChat4Skl2_hy4_split_selected_256(c->rows, 1u, 1u, 0u, 1u, stream,
			c->iv->shard.degree, c->iv->shard.rank, c->iv->shard.grain, s->selected,
			step->sequence_of_row, step->context_length, step->positions, GC4_IDX_TOPK,
			s->split_positions, s->split_offsets) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GatherPack(const Gc4AttnCtx *c)
{
	Gc4State *s = c->s;
	const SparkStageRunnerStep *step = c->step;
	SparkGpuStream stream = c->stream;
	if ( GigaChat4Skl2_g5n_gather_meta_32(1u, 1u, 1u, 0u, 1u, stream,
			step->sequence_of_row, c->gather_ctx, s->gather_seq, s->gather_offset,
			s->gather_context) != SPARK_GPU_SUCCESS ||
		LmKvShardGatherPackRangeLaunchC(*c->kv_view, s->gather_seq, s->gather_offset,
			s->gather_context, 1u, 0u, LM_KV_SHARD_KEYS_ALL, c->local_kv_keys,
			(uint8_t *)s->send, GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES,
			GC4_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return CudaStageRoundNoWire(c->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		c->kv_pack_units, 0u, s->send, s->gathered);
}

static inline SparkStatus Gc4GatherAttend(const Gc4AttnCtx *c)
{
	Gc4State *s = c->s;
	const SparkStageRunnerStep *step = c->step;
	SparkGpuStream stream = c->stream;
	const uint64_t q_stride = (uint64_t)c->rows * c->lh * GC4_SLOT;
	const uint64_t rec_stride =
		(uint64_t)c->rows * c->lh * LM_LATENT_SHARD_RECORD_FLOATS(GC4_KV_LORA);
	const uint32_t *sel = c->host_dense ? 0 : s->selected;
	const uint32_t *split_pos = c->host_dense ? 0 : s->split_positions;
	const uint32_t *split_off = c->host_dense ? 0 : s->split_offsets;
	LmKvShardGatherAllView all_view;
	memset(&all_view, 0, sizeof(all_view));
	if ( LmKvShardGatherAllViewInitC(&all_view, GC4_PAGE_SLOTS, 1u, c->kv_view->pages,
			c->kv_view->shard, (const uint8_t *)s->gathered, c->kv_rank_stride,
			s->gather_offset, s->gather_context) != 0 )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( LmLatentShardAttendHeadsLaunchC(GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES,
			GC4_KV_LORA, GC4_QK_ROPE, LmKvShardGatherAllToAnyView(all_view), s->query,
			q_stride, c->lh, c->lh, step->sequence_of_row, step->context_length,
			step->positions, sel, GC4_IDX_TOPK, GC4_IDX_TOPK, GC4_MLA_SCALE, s->send,
			rec_stride, c->lh, 1u, c->rows, stream, split_pos, split_off,
			4u, 0, 0) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( LmLatentShardMergeLaunchC(GC4_KV_LORA, s->send, rec_stride, 1u, c->lh,
			s->latent, c->rows, stream, 0) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4RunGather(const Gc4AttnCtx *c)
{
	SparkStatus status;
	if ( c->run_idx )
	{
		status = Gc4GatherIdx(c);
		if ( status != SPARK_STATUS_OK )
		{
			return status;
		}
	}
	status = Gc4GatherPack(c);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	return Gc4GatherAttend(c);
}

static inline SparkStatus Gc4StdScore(const Gc4AttnCtx *c, uint64_t cand_offset,
	uint32_t score_stride, uint32_t keep)
{
	Gc4State *s = c->s;
	const SparkStageRunnerStep *step = c->step;
	const uint32_t *forks = step->tree != 0u ? step->fork_positions : 0;
	const uint32_t *offs = step->tree != 0u ? step->slot_offsets : 0;
	if ( LmWeightedSparseScoreLaunchC(GC4_PAGE_SLOTS, GC4_IDX_SLOT_BYTES, GC4_IDX_HEADS, GC4_IDX_DIM,
			0u, 1u, 0, *c->iv, s->idx_q, s->idx_weights, step->sequence_of_row, step->context_length,
			step->positions, c->rows, score_stride, GC4_IDX_QK_SCALE, s->idx_scores, c->stream,
			forks, offs, GC4_IDX_TOPK) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( LmIndexSelectLocalLaunchC(c->iv->shard, s->idx_scores, score_stride, step->sequence_of_row,
			step->context_length, step->positions, keep, GC4_IDX_TOPK, c->rows,
			(uint8_t *)s->query + cand_offset, Gc4Base(s)->kv_error, c->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4StdSelect(const Gc4AttnCtx *c, uint64_t *query_stride)
{
	Gc4State *s = c->s;
	const SparkStageRunnerStep *step = c->step;
	const uint32_t ctx = c->gather_ctx != 0u ? c->gather_ctx : s->context_capacity;
	const uint32_t local_keys = SparkKvShardGatherKeys(c->iv->shard, ctx);
	const bool keys_ok = local_keys > 0u && local_keys <= s->local_capacity;
	const uint32_t score_stride = keys_ok ? local_keys : s->local_capacity;
	const uint32_t keep = score_stride < GC4_IDX_TOPK ? score_stride : GC4_IDX_TOPK;
	const uint64_t cand_offset = (*query_stride) * sizeof(uint16_t);
	const uint32_t gather_units = (uint32_t)((cand_offset +
		(uint64_t)c->rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES + c->unit_bytes - 1u) / c->unit_bytes);
	SparkStatus status = Gc4StdScore(c, cand_offset, score_stride, keep);
	if ( status != SPARK_STATUS_OK ) return status;
	status = CudaStageRoundNoWire(c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		gather_units, 0u, s->query, s->gathered);
	if ( status != SPARK_STATUS_OK ) return status;
	*query_stride = (uint64_t)gather_units * c->v->hidden;
	status = Gc4MergeChunked(s, c->iv->shard, (const uint8_t *)s->gathered + cand_offset,
		(uint64_t)gather_units * (c->unit_bytes / LM_INDEX_SHARD_CANDIDATE_BYTES), keep, step,
		0u, c->rows, s->selected, c->stream);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( GigaChat4Skl2_hy4_split_selected_256(c->rows, 1u, 1u, 0u, 1u, c->stream, c->iv->shard.degree,
			c->iv->shard.rank, c->iv->shard.grain, s->selected, step->sequence_of_row,
			step->context_length, step->positions, GC4_IDX_TOPK, s->split_positions,
			s->split_offsets) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t Gc4MlaSplits(const Gc4AttnCtx *c)
{
	const uint32_t eff = c->run_idx ? GC4_IDX_TOPK : c->step->context;
	if ( eff < 256u || c->lh == 0u ) return 1u;
	uint32_t sp = eff / 128u;
	const uint32_t mp = c->step->multiprocessors;
	uint32_t hi = mp != 0u ? (mp * 2u) / c->lh : 10u;
	if ( hi < 1u ) hi = 1u;
	if ( hi > 16u ) hi = 16u;
	const uint32_t cap = (uint32_t)(c->s->partial_stride / ((uint64_t)c->lh * 516u));
	if ( sp > hi ) sp = hi;
	if ( sp > cap ) sp = cap;
	return sp > 1u ? sp : 1u;
}

static inline SparkStatus Gc4MlaDecode(const Gc4AttnCtx *c, uint64_t *query_stride)
{
	Gc4State *s = c->s;
	const SparkStageRunnerStep *step = c->step;
	if ( c->run_idx )
	{
		const SparkStatus st = Gc4StdSelect(c, query_stride);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	const uint32_t sp = Gc4MlaSplits(c);
	if ( sp > 1u )
	{
		if ( GigaChat4Skl2_gc4_mla_sk(c->lh, sp, 1u, 0u, 1u, c->stream,
				c->kv_view, s->query, step->sequence_of_row, step->context_length,
				step->positions, c->run_idx ? s->selected : 0, s->send,
				GC4_IDX_TOPK, sp, GC4_MLA_SCALE) != SPARK_GPU_SUCCESS ||
			GigaChat4Skl2_gc4_mla_red(c->lh, 1u, 1u, 0u, 1u, c->stream,
				s->send, s->latent, sp) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( GigaChat4Skl2_gc4_mla_b1(c->lh, 1u, 1u, 0u, 1u, c->stream,
			c->kv_view, s->query, step->sequence_of_row, step->context_length,
			step->positions, c->run_idx ? s->selected : 0, s->latent,
			GC4_IDX_TOPK, GC4_MLA_SCALE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4RunStd(const Gc4AttnCtx *c)
{
	Gc4State *s = c->s;
	const SparkStageRunnerStep *step = c->step;
	SparkGpuStream stream = c->stream;
	uint64_t query_stride = (uint64_t)c->rows * c->lh * GC4_SLOT;
	const uint32_t *sel = c->host_dense ? 0 : s->selected;
	const uint32_t *split_pos = c->host_dense ? 0 : s->split_positions;
	const uint32_t *split_off = c->host_dense ? 0 : s->split_offsets;
	const uint32_t *forks = step->tree != 0u ? step->fork_positions : 0;
	const uint32_t *offs = step->tree != 0u ? step->slot_offsets : 0;
	SparkStatus status;
	if ( c->degree == 1u && c->rows == 1u && !c->prefill && step->tree == 0u )
		return Gc4MlaDecode(c, &query_stride);
	if ( c->run_idx )
		status = Gc4StdSelect(c, &query_stride);
	else
		status = CudaStageAllGather(c->base, stream, c->rows, c->lh * GC4_SLOT,
			c->v->hidden, s->query, s->gathered);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( LmLatentShardAttendHeadsLaunchC(GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES,
			GC4_KV_LORA, GC4_QK_ROPE, LmKvShardToAnyView(*c->kv_view), s->gathered, query_stride,
			c->lh, c->v->heads, step->sequence_of_row, step->context_length, step->positions, sel,
			GC4_IDX_TOPK, GC4_IDX_TOPK, GC4_MLA_SCALE, s->send, c->partial_stride, c->lh, 1u,
			c->rows, stream, split_pos, split_off, 4u, forks, offs) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageRound(c->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		(uint32_t)(c->partial_stride / c->record_unit), 0u, s->send, s->received);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( LmLatentShardMergeLaunchC(GC4_KV_LORA, s->received, c->partial_stride, c->degree,
			c->lh, s->latent, c->rows, stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkGpuError Gc4UvChain(const Gc4AttnCtx *c)
{
	Gc4State *s = c->s;
	const Gc4Layer *L = c->L;
	if ( c->rows == 2u )
		return GigaChat4Skl2_glm52_kv_b_value_chain_r2(GC4_V_DIM / 16u, c->lh, 1u, 0u, 1u, c->stream,
			s->latent, L->uv, 0, s->value, c->lh, c->rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	if ( c->rows <= 4u )
		return GigaChat4Skl2_glm52_kv_b_value_chain_r4(GC4_V_DIM / 16u, c->lh, 1u, 0u, 1u, c->stream,
			s->latent, L->uv, 0, s->value, c->lh, c->rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	return GigaChat4Skl2_glm52_kv_b_value_chain_r8(GC4_V_DIM / 16u, c->lh, 1u, 0u, 1u, c->stream,
		s->latent, L->uv, 0, s->value, c->lh, c->rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
}

static inline SparkStatus Gc4OutProj(const Gc4AttnCtx *c)
{
	Gc4State *s = c->s;
	const Gc4Layer *L = c->L;
	SparkGpuError uv_err;
	if ( c->rows == 1u && !c->prefill && c->exact == 0u )
	{
		if ( GigaChat4Skl2_gc4_uv_b1(8u, c->lh, 1u, 0u, 1u, c->stream,
				s->latent, L->uv, s->o_gate, s->value) != SPARK_GPU_SUCCESS ||
			Gc4Linear(&L->o_proj, s->value, s->partial, c->rows, c->lh * GC4_V_DIM, c->v->hidden,
				c->step, c->stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( c->rows == 1u && !c->prefill )
		uv_err = GigaChat4Skl2_glm52_kv_b_value_b1_gate_32(GC4_V_DIM / 16u, c->lh, 1u, 0u, 1u, c->stream,
			s->latent, L->uv, 0, s->value, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	else if ( !c->prefill && c->rows <= LM_PROJECT_CHAIN_ROWS )
		uv_err = Gc4UvChain(c);
	else if ( c->exact == 0u )
		uv_err = GigaChat4Skl2_glm52_kv_b_value_mma_gate_128(GC4_V_DIM / LM_PROJECT_MMA_OUTPUTS, c->lh,
			(c->rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS, 0u, 1u, c->stream,
			s->latent, L->uv, 0, s->value, c->lh, c->rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	else
		uv_err = LmPerHeadProjectChainLaunchC(GC4_KV_LORA, GC4_V_DIM, GC4_KV_LORA, 0u, GC4_V_DIM,
			s->latent, L->uv, s->value, c->lh, c->rows, c->stream, c->exact, c->prefill ? 1u : 0u);
	if ( uv_err != SPARK_GPU_SUCCESS ||
		GigaChat4Skl2_ling_output_gate_256(c->rows, 1u, 1u, 0u, 1u, c->stream, s->value, s->o_gate,
			c->lh * GC4_V_DIM) != SPARK_GPU_SUCCESS ||
		Gc4Linear(&L->o_proj, s->value, s->partial, c->rows, c->lh * GC4_V_DIM, c->v->hidden,
			c->step, c->stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

#endif
