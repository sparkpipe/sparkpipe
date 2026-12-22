#ifndef SPARKPIPE_GLM5_NEXT_STAGE_ATTN_HELPERS_H
#define SPARKPIPE_GLM5_NEXT_STAGE_ATTN_HELPERS_H

typedef struct Glm5AttnCtx {
	Glm5NextModelState *s;
	const Glm5NextLayerBuffers *b;
	Glm5NextLayerBuffers lb;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	uint32_t ctx;
	uint32_t rows;
	uint32_t sms;
	uint32_t layer;
	uint32_t deg;
	uint32_t qseqs;
	uint32_t ls;
	uint32_t cand;
	uint32_t iseqs;
	uint32_t combine;
	uint32_t total_ctx;
	uint32_t old_ctx;
	uint32_t prior_lk;
	uint64_t ub;
	uint64_t pcap;
	uint32_t kv_pu;
	uint64_t kv_rs;
	uint64_t gcap;
	uint32_t sparse;
	uint32_t keep;
	uint32_t sslice;
	uint32_t prows;
	uint32_t ie;
	uint32_t ublks;
	uint32_t ucap;
	uint64_t upb;
	uint64_t umb;
	uint64_t utb;
	uint64_t ia2a;
	uint32_t ifits;
} Glm5AttnCtx;

static inline uint32_t Glm5AttnIndexFit(const Glm5AttnCtx *a)
{
	if ( !a->sparse )
	{
		return 1u;
	}
	const bool ok_w = a->ie <= G5N_HIDDEN && a->sslice <= a->s->collective_capacity;
	const bool ok_a = a->ia2a <= a->pcap && a->ia2a <= a->gcap;
	const bool ok_k = (uint64_t)a->prows * a->keep * 4u <= a->pcap && a->utb <= a->pcap;
	return (ok_w && ok_a && ok_k) ? 1u : 0u;
}

static inline void Glm5AttnSetupCaps(Glm5AttnCtx *a)
{
	Glm5NextModelState *s = a->s;
	const uint32_t D = a->deg;
	a->ub = (uint64_t)G5N_HIDDEN * 2u;
	a->pcap = (uint64_t)D * SparkGlm5NextKvShardPartialStrideCapacity(D, s->base.max_rows) * 4u;
	if ( D > 1u && a->prior_lk )
	{
		a->kv_pu = (uint32_t)(((uint64_t)a->prior_lk * G5N_KV_SLOT_BYTES + a->ub - 1u) / a->ub);
	}
	a->kv_rs = (uint64_t)a->kv_pu * a->ub;
	const uint64_t qst = SparkGlm5NextKvShardQueryStride(s->base.max_rows, D);
	const uint32_t max_ls = Glm5NextLocalStride(s, s->context_capacity);
	const uint64_t iseq_cap = SparkGlm5NextIndexCpGatherSequences(s->base.max_rows, max_ls);
	a->gcap = (uint64_t)D * (qst + iseq_cap * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS * 2u) * 2u;
	a->sslice = (a->rows + D - 1u) / D;
	a->prows = a->sslice * D;
	a->ie = a->cand ? (4u * a->keep) : (2u * a->ls);
	a->ublks = (a->rows + 7u) / 8u;
	a->ucap = 8u * G5N_INDEX_WIDTH;
	a->upb = (uint64_t)a->ublks * a->ucap * 4u;
	a->umb = ((uint64_t)a->ublks * a->ucap + 15u) & ~UINT64_C(15);
	a->utb = a->upb + a->umb + (uint64_t)a->ublks * 4u;
	a->ia2a = (uint64_t)a->prows * a->ie * 2u;
	a->ifits = Glm5AttnIndexFit(a);
	a->lb = *a->b;
}

static inline void Glm5AttnSetup(Glm5AttnCtx *a)
{
	Glm5NextModelState *s = a->s;
	const Glm5NextLayerBuffers *b = a->b;
	const uint32_t D = s->base.tp_degree;
	a->rows = a->step->rows;
	a->sms = a->step->multiprocessors;
	a->layer = b->layer_index;
	a->deg = D;
	a->qseqs = SparkGlm5NextKvShardQuerySequences(a->rows, D);
	a->ls = Glm5NextLocalStride(s, a->ctx);
	a->cand = Glm5NextIndexCandidates(a->rows, a->ls);
	a->keep = Glm5NextIndexKeep();
	a->sparse = a->ctx > G5N_SELECTED ? 1u : 0u;
	if ( a->sparse )
	{
		const uint32_t span = a->cand ? (2u * a->keep) : a->ls;
		a->iseqs = SparkGlm5NextIndexCpGatherSequences(a->rows, span);
	}
	a->combine = (!a->iseqs || a->qseqs + a->iseqs <= s->collective_capacity) ? 1u : 0u;
	if ( a->step->gather_context && a->step->gather_context <= s->context_capacity )
	{
		a->total_ctx = a->step->gather_context;
	}
	a->old_ctx = a->total_ctx > a->rows ? (a->total_ctx - a->rows) : 0u;
	a->prior_lk = a->old_ctx ? SparkKvShardGatherKeys(b->cache.shard, a->old_ctx) : 0u;
	Glm5AttnSetupCaps(a);
}

static inline bool Glm5AttnPrefillFit(const Glm5AttnCtx *a)
{
	const bool ok_shape = a->b->prefill_unified && a->rows >= 256u && a->b->attn_heads == 4u;
	const bool ok_ctx = a->total_ctx >= a->rows && a->kv_pu <= a->s->collective_capacity;
	const bool ok_cap = (uint64_t)a->total_ctx * G5N_KV_SLOT_BYTES <= a->pcap && a->kv_rs <= a->pcap;
	const bool ok_g = (uint64_t)a->deg * a->kv_rs <= a->gcap && a->ifits != 0u;
	if ( !ok_shape || !ok_ctx )
	{
		return false;
	}
	return ok_cap && ok_g;
}

static inline SparkStatus Glm5AttnSparsePad(const Glm5AttnCtx *a)
{
	if ( a->prows <= a->rows )
	{
		return SPARK_STATUS_OK;
	}
	const uint32_t stride = a->cand ? a->keep : a->ls;
	const uint64_t pe = (uint64_t)(a->prows - a->rows) * stride;
	const uint32_t blocks = (uint32_t)((pe + G5N_THREADS - 1u) / G5N_THREADS);
	SparkGpuError err;
	if ( a->cand )
	{
		err = Glm5NextSkl2_g5n_pad_candidates_256(
			blocks, 1u, 1u, 0u, 1u, a->stream, a->b->shard_partials_f32, a->rows, a->prows, a->keep);
	}
	else
	{
		err = Glm5NextSkl2_g5n_pad_floats_256(
			blocks, 1u, 1u, 0u, 1u, a->stream, a->b->shard_partials_f32, a->rows, a->prows, a->ls);
	}
	if ( err != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5AttnSparseRank(const Glm5AttnCtx *a)
{
	const Glm5NextLayerBuffers *b = a->b;
	const uint32_t pools = SparkGlm5NextIndexCpPools(a->ctx);
	const uint32_t of = a->s->base.tp_rank * a->sslice;
	uint32_t orows = 0u;
	if ( of < a->rows )
	{
		const uint32_t rem = a->rows - of;
		orows = rem < a->sslice ? rem : a->sslice;
	}
	if ( !orows )
	{
		return SPARK_STATUS_OK;
	}
	SparkGpuError err;
	if ( a->cand )
	{
		err = LmIndexShardCandidateScatterLaunchC(
			b->shard_query_gathered_bf16, (uint64_t)a->sslice * a->keep, a->deg,
			a->keep, orows, pools, b->selection_scores, a->stream);
	}
	else
	{
		err = Glm5NextSkl2_g5n_pool_permute_256(
			orows, 1u, 1u, 0u, 1u, a->stream, b->shard_query_gathered_bf16, b->selection_scores,
			pools, a->ls, (uint64_t)a->sslice * a->ls * 4u, a->deg,
			b->sequence_of_row + of, b->context_length, b->positions + of, G5N_SELECTED, 1u, 1u);
	}
	if ( err != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	err = LmTopkExactRowsLaunchC(
		b->selection_scores, orows, pools, a->keep, b->selected_pools, a->stream,
		b->sequence_of_row + of, b->context_length, b->positions + of, G5N_SELECTED, G5N_KPOOL);
	if ( err != SPARK_GPU_SUCCESS || SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5AttnSparsePlan(const Glm5AttnCtx *a)
{
	const Glm5NextLayerBuffers *b = a->b;
	SparkStatus st = Glm5AttnSparsePad(a);
	if ( st != SPARK_STATUS_OK )
	{
		return st;
	}
	st = CudaStageRound(&a->s->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		a->sslice, a->ie, b->shard_partials_f32, b->shard_query_gathered_bf16);
	if ( st != SPARK_STATUS_OK )
	{
		return st;
	}
	st = Glm5AttnSparseRank(a);
	if ( st != SPARK_STATUS_OK )
	{
		return st;
	}
	st = CudaStageRoundNoWire(&a->s->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		a->sslice, 2u * a->keep, b->selected_pools, b->shard_partials_f32);
	if ( st != SPARK_STATUS_OK )
	{
		return st;
	}
	if ( Glm5NextSkl2_g5n_pool_expand_256(a->rows, 1u, 1u, 0u, 1u, a->stream, b->shard_partials_f32,
		b->sequence_of_row, b->context_length, b->positions, b->selected_positions,
		a->rows, G5N_SELECTED, 1u) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5AttnGatherPrior(const Glm5AttnCtx *a, uint16_t *kv_all)
{
	Glm5NextModelState *s = a->s;
	const Glm5NextLayerBuffers *b = a->b;
	if ( Glm5NextSkl2_g5n_gather_meta_32(1u, 1u, 1u, 0u, 1u, a->stream, b->sequence_of_row,
		a->old_ctx, s->gather_seq, s->gather_offset, s->gather_prior_ctx) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( LmKvShardGatherPackRangeLaunchC(b->cache, s->gather_seq, s->gather_offset, s->gather_prior_ctx,
		1u, 0u, LM_KV_SHARD_KEYS_ALL, a->prior_lk, (uint8_t *)b->shard_partials_f32,
		G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, a->stream) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkStatus st = CudaStageRoundNoWire(&s->base, a->stream,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		a->kv_pu, 0u, b->shard_partials_f32, b->shard_query_gathered_bf16);
	if ( st != SPARK_STATUS_OK )
	{
		return st;
	}
	if ( Glm5NextSkl2_g5n_unpack_prior_kv_64(a->prior_lk, a->deg, 1u, 0u, 1u, a->stream,
		b->cache.shard.degree, b->cache.shard.grain, b->shard_query_gathered_bf16,
		a->kv_rs, a->prior_lk, a->old_ctx, kv_all) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5AttnLaunchPrefill(const Glm5AttnCtx *a, uint16_t *kv_all)
{
	const Glm5NextLayerBuffers *b = a->b;
	uint8_t *u = (uint8_t *)b->shard_partials_f32;
	SparkGpuError err;
	if ( a->sparse )
	{
		err = LmPrefillSparseUnionLaunchC(8u, G5N_INDEX_WIDTH, a->ublks, b->selected_positions,
			b->positions, a->rows, 0, a->ucap, (uint32_t *)u, u + a->upb,
			(uint32_t *)(u + a->upb + a->umb), a->stream);
		if ( err == SPARK_GPU_SUCCESS )
		{
			err = Glm5NextSkl2_g5n_mla_gather_prefill_sparse_256(
				a->ublks, 1u, 1u, 79264u, 1u, a->stream, b->query_latent_bf16, kv_all,
				b->sequence_of_row, b->context_length, b->positions, (float)G5N_QK_SCALE,
				b->attention_latent_bf16, a->rows, a->total_ctx,
				(uint32_t *)u, u + a->upb, (uint32_t *)(u + a->upb + a->umb), a->ucap);
		}
		else
		{
			err = SPARK_GPU_ERROR_UNKNOWN;
		}
	}
	else
	{
		err = Glm5NextSkl2_g5n_mla_gather_prefill_dense_256(
			a->ublks, 1u, 1u, 79264u, 1u, a->stream, b->query_latent_bf16, kv_all,
			b->sequence_of_row, b->context_length, b->positions, (float)G5N_QK_SCALE,
			b->attention_latent_bf16, a->rows, a->total_ctx, 0, 0, 0, 0u);
	}
	const int32_t code = (err == SPARK_GPU_SUCCESS) ? Glm5NextLaunched() : LM_LAUNCH_ERR_LAUNCH;
	return CudaStageCheckLaunch(a->s->cfg->tag, code, "attention gather prefill", a->layer, 1u);
}

static inline SparkStatus Glm5AttnPrefill(Glm5AttnCtx *a)
{
	uint16_t *kv_all = (uint16_t *)a->b->shard_partials_received_f32;
	float *sparse_out = a->sparse ? a->b->shard_partials_f32 : 0;
	CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const int32_t head_rc = Glm5NextAttentionHead(
		a->b, a->rows, a->ctx, a->sms, a->stream, 1u, sparse_out, kv_all, a->total_ctx);
	SparkStatus st = CudaStageCheckLaunch(a->s->cfg->tag, head_rc, "attention head", a->layer, 1u);
	CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( st == SPARK_STATUS_OK && a->sparse )
	{
		st = Glm5AttnSparsePlan(a);
	}
	if ( st == SPARK_STATUS_OK && a->old_ctx )
	{
		st = Glm5AttnGatherPrior(a, kv_all);
	}
	if ( st == SPARK_STATUS_OK )
	{
		st = Glm5AttnLaunchPrefill(a, kv_all);
	}
	if ( st != SPARK_STATUS_OK )
	{
		return st;
	}
	const int32_t out_rc = Glm5NextAttentionOutput(a->b, a->rows, a->sms, a->stream);
	return CudaStageCheckLaunch(a->s->cfg->tag, out_rc, "attention output", a->layer, 1u);
}

static inline SparkStatus Glm5AttnSingleAttend(Glm5AttnCtx *a)
{
	const Glm5NextLayerBuffers *b = a->b;
	const char *tag = a->s->cfg->tag;
	const SparkGpuError err = LmLatentShardAttendHeadsLaunchC(
		G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, G5N_LATENT, 0u,
		LmKvShardToAnyView(a->lb.cache), a->lb.query_latent_bf16, a->lb.shard_query_stride,
		a->lb.attn_heads, a->lb.attn_heads, a->lb.sequence_of_row, a->lb.context_length,
		a->lb.positions, a->lb.selected_positions, G5N_INDEX_WIDTH, G5N_SELECTED,
		(float)G5N_QK_SCALE, a->lb.shard_partials_f32, a->lb.shard_partial_stride,
		a->lb.attn_heads, 1u, a->rows, a->stream, 0, 0, 4u, a->lb.fork_positions, a->lb.slot_offsets);
	const int32_t p_rc = (err == SPARK_GPU_SUCCESS) ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	SparkStatus st = CudaStageCheckLaunch(tag, p_rc, "attention partial", a->layer, 1u);
	if ( st == SPARK_STATUS_OK )
	{
		const SparkGpuError merr = LmLatentShardMergeLaunchC(
			G5N_LATENT, b->shard_partials_f32, b->shard_partial_stride, 1u,
			b->attn_heads, b->attention_latent_bf16, a->rows, a->stream, 0);
		const int32_t m_rc = (merr == SPARK_GPU_SUCCESS)
			? Glm5NextAttentionOutput(b, a->rows, a->sms, a->stream)
			: LM_LAUNCH_ERR_LAUNCH;
		st = CudaStageCheckLaunch(tag, m_rc, "attention merge", a->layer, 1u);
	}
	return st;
}

static inline SparkStatus Glm5AttnSingle(Glm5AttnCtx *a)
{
	const Glm5NextLayerBuffers *b = a->b;
	const char *tag = a->s->cfg->tag;
	float *cand_buf = a->cand ? (float *)b->shard_query_gathered_bf16 : 0;
	CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const int32_t head_rc = Glm5NextAttentionHead(
		b, a->rows, a->ctx, a->sms, a->stream, 1u, cand_buf, 0, 0u);
	SparkStatus st = CudaStageCheckLaunch(tag, head_rc, "attention head", a->layer, 1u);
	CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( st == SPARK_STATUS_OK && a->iseqs )
	{
		const float *scores = a->cand ? (const float *)b->shard_query_gathered_bf16 : b->index_local_scores;
		const int32_t sel_rc = Glm5NextIndexSelect(b, a->rows, a->ctx, a->stream, scores, 0u, 0u);
		st = CudaStageCheckLaunch(tag, sel_rc, "index select", a->layer, 1u);
	}
	if ( st != SPARK_STATUS_OK )
	{
		return st;
	}
	return Glm5AttnSingleAttend(a);
}

static inline SparkStatus Glm5AttnMultiCombined(Glm5AttnCtx *a)
{
	const Glm5NextLayerBuffers *b = a->b;
	const char *tag = a->s->cfg->tag;
	const uint32_t tot = a->qseqs + a->iseqs;
	SparkStatus st;
	if ( a->iseqs != 0u )
	{
		st = Glm5NextRoundNoWire(a->s, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			tot, b->query_latent_bf16, b->shard_query_gathered_bf16);
	}
	else
	{
		st = Glm5NextRound(a->s, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			tot, b->query_latent_bf16, b->shard_query_gathered_bf16);
	}
	if ( st == SPARK_STATUS_OK && a->iseqs )
	{
		a->lb.shard_query_stride = (uint64_t)tot * G5N_HIDDEN;
		const float *scores = (const float *)(b->shard_query_gathered_bf16 + (uint64_t)a->qseqs * G5N_HIDDEN);
		const uint64_t sstr = (uint64_t)tot * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS;
		const int32_t sel_rc = Glm5NextIndexSelect(&a->lb, a->rows, a->ctx, a->stream, scores, sstr, 0u);
		st = CudaStageCheckLaunch(tag, sel_rc, "index select", a->layer, 1u);
	}
	return st;
}

static inline SparkStatus Glm5AttnMultiHead(Glm5AttnCtx *a)
{
	const Glm5NextLayerBuffers *b = a->b;
	const char *tag = a->s->cfg->tag;
	float *cand_buf = 0;
	if ( a->combine && a->iseqs )
	{
		cand_buf = (float *)(b->query_latent_bf16 + (uint64_t)a->qseqs * G5N_HIDDEN);
	}
	CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const int32_t head_rc = Glm5NextAttentionHead(
		b, a->rows, a->ctx, a->sms, a->stream, a->combine, cand_buf, 0, 0u);
	SparkStatus st = CudaStageCheckLaunch(tag, head_rc, "attention head", a->layer, 1u);
	CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( st != SPARK_STATUS_OK )
	{
		return st;
	}
	if ( a->combine )
	{
		return Glm5AttnMultiCombined(a);
	}
	const void *src = a->cand ? (const void *)b->selection_scores : (const void *)b->index_local_scores;
	st = Glm5NextRoundNoWire(a->s, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		a->iseqs, src, (void *)b->index_gathered_scores);
	if ( st == SPARK_STATUS_OK )
	{
		const int32_t ts = Glm5NextIndexSelect(b, a->rows, a->ctx, a->stream, 0, 0u, 0u);
		const int32_t tr = (ts == LM_LAUNCH_OK) ? Glm5NextAttentionQueryProject(b, a->rows, a->sms, a->stream) : ts;
		st = CudaStageCheckLaunch(tag, tr, "attention tail", a->layer, 1u);
	}
	if ( st == SPARK_STATUS_OK )
	{
		st = Glm5NextRound(a->s, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			a->qseqs, b->query_latent_bf16, b->shard_query_gathered_bf16);
	}
	return st;
}

static inline SparkStatus Glm5AttnMulti(Glm5AttnCtx *a)
{
	const Glm5NextLayerBuffers *b = a->b;
	const char *tag = a->s->cfg->tag;
	SparkStatus st = Glm5AttnMultiHead(a);
	if ( st == SPARK_STATUS_OK )
	{
		const uint32_t qheads = a->lb.attn_heads * a->lb.cache.shard.degree;
		const SparkGpuError err = LmLatentShardAttendHeadsLaunchC(
			G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, G5N_LATENT, 0u,
			LmKvShardToAnyView(a->lb.cache), a->lb.shard_query_gathered_bf16, a->lb.shard_query_stride,
			a->lb.attn_heads, qheads, a->lb.sequence_of_row, a->lb.context_length,
			a->lb.positions, a->lb.selected_positions, G5N_INDEX_WIDTH, G5N_SELECTED,
			(float)G5N_QK_SCALE, a->lb.shard_partials_f32, a->lb.shard_partial_stride,
			a->lb.attn_heads, 1u, a->rows, a->stream, 0, 0, 4u, a->lb.fork_positions, a->lb.slot_offsets);
		const int32_t p_rc = (err == SPARK_GPU_SUCCESS) ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		st = CudaStageCheckLaunch(tag, p_rc, "attention partial", a->layer, 1u);
	}
	if ( st == SPARK_STATUS_OK )
	{
		const uint32_t pseqs = SparkGlm5NextKvShardPartialSequences(a->rows, a->deg, UINT32_MAX);
		st = Glm5NextRound(a->s, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
			pseqs, b->shard_partials_f32, b->shard_partials_received_f32);
	}
	if ( st == SPARK_STATUS_OK )
	{
		const SparkGpuError err = LmLatentShardMergeLaunchC(
			G5N_LATENT, b->shard_partials_received_f32, b->shard_partial_stride,
			b->cache.shard.degree, b->attn_heads, b->attention_latent_bf16, a->rows, a->stream, 0);
		const int32_t m_rc = (err == SPARK_GPU_SUCCESS)
			? Glm5NextAttentionOutput(b, a->rows, a->sms, a->stream)
			: LM_LAUNCH_ERR_LAUNCH;
		st = CudaStageCheckLaunch(tag, m_rc, "attention merge", a->layer, 1u);
	}
	return st;
}

#endif
