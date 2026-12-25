#ifndef QWEN38_HYBRID_ATTN_HELPERS_H
#define QWEN38_HYBRID_ATTN_HELPERS_H

typedef struct QwenAttnCtx {
	QwenHybridState *state;
	const QwenHybridFrame *frame;
	const QwenHybridLayer *layer;
	const QwenHybridConfig *cfg;
	const CudaStageState *base;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	const LmKvShardView *view;
	uint32_t rows;
	uint32_t sms;
	uint32_t deg;
	uint32_t exact;
	uint32_t warps;
	uint32_t q_w;
	uint32_t kv_w;
	uint32_t qkv_w;
	uint64_t units;
	uint64_t stride;
	bool prefill;
	bool prefill_u;
	bool indexer;
	uint32_t group;
	uint32_t elem_first;
	uint32_t q_first;
	uint32_t q_last;
	uint32_t rank_heads;
	uint32_t kv_first;
	uint32_t local_kvh;
	bool uniform_kvh;
	QwenPrefillSeqPlan plan;
	QwenScanCtx sctx;
	bool plan_ok;
	uint32_t idx_blocks;
	bool host_dense;
	uint64_t ubytes;
	uint64_t cap_b;
	uint32_t a2a_u;
	uint64_t a2a_st;
	uint64_t kv_cur_b;
	uint64_t prior_b;
	uint64_t q_used;
	bool direct_paged;
} QwenAttnCtx;

static inline void QwenAttnGeom(QwenAttnCtx *a)
{
	const QwenHybridConfig *c = a->cfg;
	const uint32_t aw = a->state->attn_width;
	const uint32_t hd = c->head_dim;
	a->group = c->heads / c->kv_heads;
	a->elem_first = a->base->tp_rank * aw;
	a->q_first = a->elem_first / hd;
	a->q_last = (a->elem_first + aw - 1u) / hd;
	a->rank_heads = a->q_last - a->q_first + 1u;
	a->kv_first = a->q_first / a->group;
	a->local_kvh = (a->q_last / a->group) - a->kv_first + 1u;
	a->uniform_kvh = true;
	for ( uint32_t p = 0u; p < a->deg; ++p )
	{
		const uint32_t lo = ((p * aw) / hd) / a->group;
		const uint32_t hi = ((p * aw + aw - 1u) / hd) / a->group;
		if ( hi - lo + 1u != a->local_kvh )
		{
			a->uniform_kvh = false;
		}
	}
}

static inline SparkStatus QwenAttnInit(
	QwenAttnCtx *a,
	QwenHybridState *st,
	const QwenHybridFrame *fr,
	const QwenHybridLayer *ly)
{
	const QwenHybridConfig *c = QwenCfg(st);
	memset(a, 0, sizeof(*a));
	a->state = st;
	a->frame = fr;
	a->layer = ly;
	a->cfg = c;
	a->base = QwenBaseC(st);
	a->step = fr->step;
	a->stream = fr->stream;
	a->view = &st->kv_views[ly->kv_index];
	a->rows = a->step->rows;
	a->sms = a->step->multiprocessors;
	a->deg = a->base->tp_degree;
	a->exact = QwenExact(a->step);
	a->warps = QH_THREADS / LM_WARP_LANES;
	a->q_w = QwenQWidth(c);
	a->kv_w = QwenKvWidth(c);
	a->qkv_w = QwenQkvWidth(c);
	a->ubytes = (uint64_t)c->hidden * 2u;
	a->prefill = CudaStagePrefillWave(a->step);
	a->prefill_u = CudaStagePrefillUnified(a->step);
	a->indexer = QwenIsIndexer(c);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenAttnSetup(QwenAttnCtx *a)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const QwenHybridLayer *ly = a->layer;
	const uint64_t rec_b = (uint64_t)a->rows * LmGqaShardRecordFloats(c->heads, c->head_dim, a->deg) * 4u;
	a->units = (rec_b + a->ubytes - 1u) / a->ubytes;
	a->stride = a->units * a->ubytes / 4u;
	if ( a->base->kv_attached == 0u || a->stride > st->record_stride )
	{
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( QwenLinear(st, ly->mix_weight, ly->mix_scale, st->normed, st->attn_local,
		a->rows, c->hidden, st->attn_rows, a->exact, a->sms, a->stream, a->prefill) != LM_LAUNCH_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	QwenAttnGeom(a);
	return SPARK_STATUS_OK;
}

static inline void QwenAttnBytes(QwenAttnCtx *a)
{
	const QwenHybridConfig *c = a->cfg;
	const uint64_t kv_pair = (uint64_t)a->local_kvh * (2u * c->head_dim) * 2u;
	a->cap_b = (uint64_t)a->deg * a->state->record_stride * 4u;
	if ( a->deg > 1u && a->plan.total_prior != 0u )
	{
		const uint64_t peer_b = (uint64_t)a->plan.total_peer * kv_pair;
		a->a2a_u = (uint32_t)((peer_b + a->ubytes - 1u) / a->ubytes);
	}
	a->a2a_st = (uint64_t)a->a2a_u * a->ubytes;
	a->kv_cur_b = kv_pair * a->rows;
	a->prior_b = kv_pair * a->plan.total_prior;
	a->q_used = (uint64_t)a->rows * a->rank_heads * c->head_dim;
	a->direct_paged = c->tp_degree == 1u && (c->page_slots % 32u) == 0u;
}

static inline void QwenAttnPlan(QwenAttnCtx *a)
{
	const QwenHybridConfig *c = a->cfg;
	const bool aligned = c->head_dim == 256u && (c->heads % c->kv_heads) == 0u;
	const bool can_scan = a->prefill && a->uniform_kvh && aligned;
	a->sctx.plan = &a->plan;
	a->sctx.grain = a->view->shard.grain;
	a->sctx.degree = a->deg;
	a->plan_ok = can_scan && CudaStageScanPrefillRunsC(
		a->step, QH_PREFILL_MAX_SEQS, &a->plan.count, QwenScanRun, &a->sctx);
	a->idx_blocks = QwenIndexBlocks(c);
	const uint32_t max_ctx = a->sctx.max_seq_total_ctx;
	const bool plan_dense = a->plan_ok && max_ctx != 0u && (max_ctx / c->index_ratio) <= a->idx_blocks;
	const bool step_dense = a->step->context != 0u && (a->step->context / c->index_ratio) <= a->idx_blocks;
	a->host_dense = a->indexer && (plan_dense || step_dense);
	QwenAttnBytes(a);
}

static inline bool QwenPrefillFits(const QwenAttnCtx *a)
{
	if ( !a->plan_ok )
	{
		return false;
	}
	if ( a->deg == 1u )
	{
		return (a->kv_cur_b + a->prior_b) <= a->cap_b;
	}
	const uint64_t q_cap = (uint64_t)a->base->max_rows * a->q_w;
	const bool q_ok = (a->q_used + a->kv_cur_b / 2u) <= q_cap;
	const bool a2a_ok = ((uint64_t)a->deg * a->a2a_st) <= a->cap_b;
	const bool prior_ok = a->prior_b <= a->cap_b;
	return q_ok && a2a_ok && prior_ok;
}

static inline SparkStatus QwenAttnIndexer(const QwenAttnCtx *a)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( !a->indexer )
	{
		CudaStageRowState(a->base, a->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		return SPARK_STATUS_OK;
	}
	status = QwenIndexPrepare(a->state, a->layer, a->step, a->stream, a->prefill, a->host_dense);
	CudaStageRowState(a->base, a->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( status == SPARK_STATUS_OK )
	{
		status = QwenIndexSelect(a->state, a->layer, a->step, a->stream, a->prefill_u, a->host_dense);
	}
	return status;
}

static inline SparkStatus QwenPrefillGather(const QwenAttnCtx *a, bool kv_only)
{
	QwenHybridState *st = a->state;
	if ( a->deg <= 1u )
	{
		return SPARK_STATUS_OK;
	}
	if ( !kv_only )
	{
		return CudaStageAllGather(
			a->base, a->stream, a->rows, st->attn_rows, a->cfg->hidden, st->attn_local, st->attn_gathered);
	}
	const uint32_t kvl = 2u * a->kv_w / a->deg;
	const uint32_t blocks = LmGridBlocksC((uint64_t)a->rows * (kvl >> 3u), QH_THREADS);
	const SparkGpuError gs = QwenSkl2_qwen_pack_local_kv_256(
		blocks, 1u, 1u, 0u, 1u, a->stream, st->attn_local, st->attn_query,
		a->rows, st->attn_rows, (2u * a->q_w / a->deg) >> 3u, kvl >> 3u);
	if ( gs != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return CudaStageRound(a->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		a->rows, kvl, st->attn_query, st->attn_gathered);
}

static inline SparkStatus QwenPrefillPrior(QwenAttnCtx *a, uint16_t *kv_prior)
{
	QwenHybridState *st = a->state;
	if ( a->plan.total_prior == 0u )
	{
		return SPARK_STATUS_OK;
	}
	if ( a->deg <= 1u )
	{
		if ( a->direct_paged )
		{
			return SPARK_STATUS_OK;
		}
		if ( QwenSkl2_qwen_prior_kv_direct_gen(a->sctx.max_seq_prior, a->local_kvh, a->plan.count, 0u, 1u,
			a->stream, a->view, a->step->sequence_of_row, &a->plan, a->kv_first,
			a->local_kvh, kv_prior, a->cfg->kv_heads) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	const uint32_t pb = (a->sctx.max_seq_peer + 7u) >> 3u;
	if ( QwenSkl2_qwen_prior_kv_pack_gen(pb, a->deg, a->plan.count, 0u, 1u, a->stream, a->view,
		a->step->sequence_of_row, &a->plan, st->attn_width, a->group, a->local_kvh, a->a2a_st,
		(uint8_t *)st->send, a->cfg->kv_heads) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkStatus status = CudaStageRound(a->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		a->a2a_u, 0u, st->send, st->received);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	if ( QwenSkl2_qwen_prior_kv_unpack_gen(pb, a->deg, a->plan.count, 0u, 1u, a->stream, a->view->shard.degree,
		a->view->shard.grain, (const uint8_t *)st->received, a->a2a_st,
		&a->plan, a->local_kvh, kv_prior) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenPrefillPrep(const QwenAttnCtx *a, uint16_t *kv_cur, bool kv_only)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const uint32_t grid = (a->rank_heads + 2u * c->kv_heads + a->warps - 1u) / a->warps;
	const uint32_t flags = (c->rank_heads ? 1u : 0u) | (kv_only ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u);
	CudaStageRowState(a->base, a->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( a->deg == 1u && !kv_only )
	{
		if ( QwenSkl2_qwen_prep_loc_tp1(grid, a->rows, 1u, 0u, 1u, a->stream, st->attn_local, st->attn_gathered,
			a->layer->q_norm, a->layer->k_norm, a->step->positions, a->step->sequence_of_row, a->view,
			st->attn_query, st->merged_gate, kv_cur, a->rows, st->attn_rows, a->base->tp_rank, st->attn_width,
			a->q_first, a->rank_heads, a->kv_first, a->local_kvh, c->heads, c->kv_heads, 1u, flags) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	if ( QwenSkl2_qwen_attn_prep_local_gen(grid, a->rows, 1u, 0u, 1u, a->stream, st->attn_local, st->attn_gathered,
		a->layer->q_norm, a->layer->k_norm, a->step->positions, a->step->sequence_of_row, a->view,
		st->attn_query, st->merged_gate, kv_cur, a->rows, st->attn_rows, a->base->tp_rank, st->attn_width,
		a->q_first, a->rank_heads, a->kv_first, a->local_kvh, c->heads, c->kv_heads, a->deg, flags) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenPrefillLaunch(QwenAttnCtx *a, uint16_t *kv_cur, uint16_t *kv_prior, bool kv_only)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const bool gl = a->deg == 1u || kv_only;
	const uint32_t qb = (a->sctx.max_seq_rows + 31u) / 32u;
	const uint32_t masked = (a->indexer && !a->host_dense) ? 1u : 0u;
	const uint32_t gx = a->direct_paged ? (a->group * qb) : a->rank_heads;
	const uint32_t gy = a->direct_paged ? a->local_kvh : qb;
	const uint32_t flags = masked | (gl ? 2u : 0u) | (a->direct_paged ? 4u : 0u);
	const uint16_t *gate = gl ? st->attn_local : st->merged_gate;
	const uint32_t gstride = gl ? st->attn_rows : st->attn_width;
	if ( c->kv_heads == 4u && flags == 6u )
	{
		if ( QwenSkl2_qwen_local_prefill_attn_4_256_direct(gx, gy, a->plan.count, 41088u, 1u, a->stream,
			st->attn_query, kv_prior, kv_cur, a->view, a->step->sequence_of_row, gate, gstride,
			a->step->positions, &a->plan, a->rows, a->rank_heads, a->q_first, a->group, a->kv_first,
			a->elem_first, st->attn_width, 1.0f / sqrtf((float)c->head_dim),
			0, 0u, c->index_ratio, a->idx_blocks, st->merged) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	if ( QwenSkl2_qwen_local_prefill_attn_gen_256(gx, gy, a->plan.count, 41088u, 1u, a->stream,
		st->attn_query, kv_prior, kv_cur, a->view, a->step->sequence_of_row, gate, gstride,
		a->step->positions, &a->plan, a->rows, a->rank_heads, a->q_first, a->group, a->kv_first,
		a->elem_first, st->attn_width, 1.0f / sqrtf((float)c->head_dim),
		masked ? st->index_mask : 0, masked ? st->index_mask_words : 0u,
		c->index_ratio, a->idx_blocks, st->merged, c->kv_heads, flags) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenPrefillRun(QwenAttnCtx *a)
{
	const QwenHybridConfig *c = a->cfg;
	const bool kv_only = c->rank_heads != 0u && a->deg > 1u && (2u * a->kv_w / a->deg) <= c->hidden;
	SparkStatus status = QwenPrefillGather(a, kv_only);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	uint16_t *kv_cur = a->deg > 1u ? (a->state->attn_query + a->q_used) : (uint16_t *)a->state->send;
	uint16_t *kv_prior = a->deg > 1u ? (uint16_t *)a->state->send : (uint16_t *)((uint8_t *)a->state->send + a->kv_cur_b);
	status = QwenPrefillPrep(a, kv_cur, kv_only);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	status = QwenAttnIndexer(a);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	if ( CudaStageLaunched() != SPARK_STATUS_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	status = QwenPrefillPrior(a, kv_prior);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	status = QwenPrefillLaunch(a, kv_cur, kv_prior, kv_only);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	if ( QwenLinear(a->state, a->layer->out_weight, a->layer->out_scale, a->state->merged, a->state->partial,
		a->rows, a->state->attn_width, c->hidden, a->exact, a->sms, a->stream, a->prefill) != LM_LAUNCH_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeGather(const QwenAttnCtx *a, bool qkv_ng)
{
	QwenHybridState *st = a->state;
	if ( a->deg <= 1u )
	{
		return SPARK_STATUS_OK;
	}
	if ( !qkv_ng )
	{
		return CudaStageAllGather(
			a->base, a->stream, a->rows, st->attn_rows, a->cfg->hidden, st->attn_local, st->attn_gathered);
	}
	const uint32_t ql = (a->q_w + 2u * a->kv_w) / a->deg;
	const uint32_t blocks = LmGridBlocksC((uint64_t)a->rows * (ql >> 3u), QH_THREADS);
	const SparkGpuError gs = QwenSkl2_qwen_pack_local_qkv_no_gate_256(
		blocks, 1u, 1u, 0u, 1u, a->stream, st->attn_local, st->attn_query,
		a->rows, st->attn_rows, (a->q_w / a->deg) >> 3u, (2u * a->kv_w / a->deg) >> 3u);
	if ( gs != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return CudaStageRound(a->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		a->rows, ql, st->attn_query, st->attn_gathered);
}

static inline SparkStatus QwenDecodePrep(const QwenAttnCtx *a, bool qkv_ng)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const uint32_t grid = (c->heads + 2u * c->kv_heads + a->warps - 1u) / a->warps;
	const uint32_t flags = (c->rank_heads ? 1u : 0u) | (qkv_ng ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u);
	const uint32_t *slot_ptr = a->step->tree ? a->step->slots : a->step->positions;
	CudaStageRowState(a->base, a->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( a->deg == 1u && !qkv_ng )
	{
		if ( a->rows <= 4u )
		{
			const QwenPrepW1Desc pd = { st->attn_gathered, a->layer->q_norm, a->layer->k_norm, a->step->positions,
				slot_ptr, a->step->sequence_of_row, st->attn_query, a->rows, st->attn_rows, c->heads, c->kv_heads, flags, 0u };
			if ( QwenPrepW1Run(&a->view, &pd, a->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		if ( QwenSkl2_qwen_prep_tp1_gen(grid, a->rows, 1u, 0u, 1u, a->stream, st->attn_gathered,
			a->layer->q_norm, a->layer->k_norm, a->step->positions, slot_ptr, a->step->sequence_of_row,
			a->view, st->attn_query, st->merged_gate, a->rows, st->attn_rows, a->base->tp_rank,
			st->attn_width, c->heads, c->kv_heads, 1u, flags) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	if ( QwenSkl2_qwen_hybrid_attn_prep_gen(grid, a->rows, 1u, 0u, 1u, a->stream, st->attn_gathered,
		a->layer->q_norm, a->layer->k_norm, a->step->positions, slot_ptr, a->step->sequence_of_row,
		a->view, st->attn_query, st->merged_gate, a->rows, st->attn_rows, a->base->tp_rank,
		st->attn_width, c->heads, c->kv_heads, a->deg, flags) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenSplitBatch(const QwenAttnCtx *a, uint32_t gi, uint32_t first, uint32_t cnt)
{
	static const uint32_t kBlk[3] = { 128u, 192u, 512u };
	static const uint32_t kSplit[3] = {
		QWENSKL2_qwen_gqa_split_decode_gen_128,
		QWENSKL2_qwen_gqa_split_decode_gen_192,
		QWENSKL2_qwen_gqa_split_decode_gen_512
	};
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const SparkStageRunnerStep *step = a->step;
	const SparkGpuArg sa[15] = {
		SparkGpuArgBuf(a->view, 56u, 8u), SparkGpuArgP(st->attn_query + (uint64_t)first * a->q_w),
		SparkGpuArgP(st->attn_local + (uint64_t)first * a->qkv_w), SparkGpuArgP(step->sequence_of_row + first),
		SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions + first),
		SparkGpuArgP(step->tree ? step->fork_positions + first : 0),
		SparkGpuArgP(step->tree ? step->slot_offsets + first : 0),
		SparkGpuArgF32(1.0f / sqrtf((float)c->head_dim)), SparkGpuArgP(st->send),
		SparkGpuArgP(st->merged + (uint64_t)first * a->q_w), SparkGpuArgU32(cnt),
		SparkGpuArgU32(c->heads), SparkGpuArgU32(c->kv_heads), SparkGpuArgU32(a->qkv_w >> 3u)
	};
	const SparkGpuError gs = QwenSkl2LaunchArgs(
		kSplit[gi], cnt, c->kv_heads, QH_GQA_MAX_SPLITS, kBlk[gi], 1u, 0u, a->stream, sa, 15u);
	if ( gs != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeSplit(const QwenAttnCtx *a, uint32_t gi, uint32_t cr)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const SparkStageRunnerStep *step = a->step;
	const uint32_t grid = (c->heads + a->warps - 1u) / a->warps;
	for ( uint32_t first = 0u; first < a->rows; first += cr )
	{
		const uint32_t cnt = (a->rows - first < cr) ? (a->rows - first) : cr;
		SparkStatus status = QwenSplitBatch(a, gi, first, cnt);
		if ( status != SPARK_STATUS_OK )
		{
			return status;
		}
		if ( cnt <= 4u )
		{
			const QwenRedW1Desc rd = { (const float *)st->send, st->attn_local + (uint64_t)first * a->qkv_w,
				step->sequence_of_row + first, step->context_length, step->positions + first,
				st->merged + (uint64_t)first * a->q_w, cnt, c->heads, a->qkv_w >> 3u, 0u };
			if ( QwenRedW1Run(&rd, a->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			continue;
		}
		if ( QwenSkl2_qwen_gqa_split_reduce_gate_gen(grid, cnt, 1u, 0u, 1u, a->stream,
			st->send, st->attn_local + (uint64_t)first * a->qkv_w, step->sequence_of_row + first,
			step->context_length, step->positions + first, st->merged + (uint64_t)first * a->q_w,
			cnt, c->heads, a->qkv_w >> 3u) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeDirect(const QwenAttnCtx *a, uint32_t gi)
{
	static const uint32_t kBlk[3] = { 128u, 192u, 512u };
	static const uint32_t kDir[3] = {
		QWENSKL2_qwen_gqa_direct_decode_gate_gen_128,
		QWENSKL2_qwen_gqa_direct_decode_gate_gen_192,
		QWENSKL2_qwen_gqa_direct_decode_gate_gen_512
	};
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const SparkGpuArg da[12] = {
		SparkGpuArgBuf(a->view, 56u, 8u), SparkGpuArgP(st->attn_query), SparkGpuArgP(st->attn_local),
		SparkGpuArgP(a->step->sequence_of_row), SparkGpuArgP(a->step->context_length), SparkGpuArgP(a->step->positions),
		SparkGpuArgF32(1.0f / sqrtf((float)c->head_dim)), SparkGpuArgP(st->merged), SparkGpuArgU32(a->rows),
		SparkGpuArgU32(c->heads), SparkGpuArgU32(c->kv_heads), SparkGpuArgU32(a->qkv_w >> 3u)
	};
	const SparkGpuError gs = QwenSkl2LaunchArgs(
		kDir[gi], a->rows, c->kv_heads, 1u, kBlk[gi], 1u, 0u, a->stream, da, 12u);
	if ( gs != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeB1Dyn(const QwenAttnCtx *a, uint32_t gi, uint32_t splits)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const SparkStageRunnerStep *step = a->step;
	const QwenKvSkDesc sd = {
		st->attn_query, st->attn_local, step->sequence_of_row, step->context_length,
		step->positions, st->send, st->merged, 1.0f / sqrtf((float)c->head_dim),
		c->heads, c->kv_heads, a->qkv_w >> 3u, splits, 0u
	};
	const QwenRedW1Desc rd = {
		(const float *)st->send, st->attn_local, step->sequence_of_row, step->context_length,
		step->positions, st->merged, 1u, c->heads, a->qkv_w >> 3u, splits
	};
	if ( QwenKvSkRun(&a->view, &sd, gi, a->stream) != SPARK_GPU_SUCCESS ||
		QwenRedW1Run(&rd, a->stream) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeB1Try(const QwenAttnCtx *a, uint32_t gi, bool *split_done)
{
	const QwenHybridConfig *c = a->cfg;
	const uint64_t per_sp = (uint64_t)c->heads * (c->head_dim + 4u);
	const uint32_t max_sp = per_sp != 0u ? (uint32_t)(a->state->split_gqa_floats / per_sp) : 0u;
	const uint32_t sp = max_sp > 64u ? 64u : max_sp;
	if ( a->rows != 1u || a->step->tree != 0u || gi >= 2u || sp < 16u )
	{
		return SPARK_STATUS_OK;
	}
	*split_done = true;
	return QwenDecodeB1Dyn(a, gi, sp);
}

static inline SparkStatus QwenDecodeFast(const QwenAttnCtx *a, bool *split_done)
{
	const QwenHybridConfig *c = a->cfg;
	const bool eligible = a->deg == 1u && !a->indexer && c->head_dim == 256u;
	if ( !eligible || (c->heads % c->kv_heads) != 0u || a->prefill )
	{
		return SPARK_STATUS_OK;
	}
	const uint32_t gi = a->group <= 4u ? 0u : (a->group <= 6u ? 1u : 2u);
	SparkStatus b1_st = QwenDecodeB1Try(a, gi, split_done);
	if ( *split_done || b1_st != SPARK_STATUS_OK )
	{
		return b1_st;
	}
	const uint64_t denom = (uint64_t)QH_GQA_MAX_SPLITS * c->heads * (c->head_dim + 4u);
	const uint32_t cr = (uint32_t)(a->state->split_gqa_floats / denom);
	const bool small_seq = a->step->commit == 0u && a->step->sequences < QH_VERIFY_INVARIANT_SEQS;
	if ( cr > 0u && (a->rows <= 16u || small_seq) )
	{
		*split_done = true;
		return QwenDecodeSplit(a, gi, cr);
	}
	if ( a->step->tree == 0u && a->rows == a->step->sequences && a->rows > 16u )
	{
		*split_done = true;
		return QwenDecodeDirect(a, gi);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeCombine(const QwenAttnCtx *a, bool qkv_ng)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	if ( a->deg > 1u )
	{
		SparkStatus status = CudaStageRound(a->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
			(uint32_t)a->units, 0u, st->send, st->received);
		if ( status != SPARK_STATUS_OK )
		{
			return status;
		}
		if ( QwenSkl2_qwen_hybrid_multi_merge_gate_gen(a->rows, 1u, 1u, 0u, 1u, a->stream, st->received,
			a->stride, a->deg, c->heads, a->base->tp_rank, qkv_ng ? st->attn_local : st->merged_gate,
			st->merged, a->rows, qkv_ng ? st->attn_rows : 0u, qkv_ng ? 1u : 0u) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	if ( QwenSkl2_qwen_hybrid_tp1_merge_gate_gen((c->heads + a->warps - 1u) / a->warps, a->rows, 1u, 0u, 1u,
		a->stream, st->send, st->attn_local, st->merged, a->rows, c->heads, a->qkv_w) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeMerge(const QwenAttnCtx *a, bool qkv_ng)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const SparkStageRunnerStep *step = a->step;
	const uint32_t sb = QwenKvSlotBytes(c);
	const uint32_t *mask = (a->indexer && !a->host_dense) ? st->index_mask : 0;
	if ( CudaStageLaunched() != SPARK_STATUS_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( LmGqaShardPartialLaunchC(c->page_slots, c->page_slots * sb, sb, c->kv_heads, c->head_dim, c->head_dim,
		LmKvShardToAnyView(*a->view), st->attn_query, c->heads, step->sequence_of_row, step->context_length,
		step->positions, 1.0f / sqrtf((float)c->head_dim), st->send, a->stride, a->rows, a->stream,
		mask, st->index_mask_words, c->index_ratio, 0u,
		step->tree ? step->fork_positions : 0, step->tree ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return QwenDecodeCombine(a, qkv_ng);
}

static inline SparkStatus QwenDecodeRun(QwenAttnCtx *a)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const bool q_al = (a->q_w % (a->deg * c->head_dim)) == 0u;
	const bool kv_al = (a->kv_w % (a->deg * 8u)) == 0u;
	const bool fit_h = ((a->q_w + 2u * a->kv_w) / a->deg) <= c->hidden;
	const bool qkv_ng = c->rank_heads != 0u && a->deg > 1u && q_al && kv_al && fit_h;
	SparkStatus status = QwenDecodeGather(a, qkv_ng);
	if ( status != SPARK_STATUS_OK ) return status;
	status = QwenDecodePrep(a, qkv_ng);
	if ( status != SPARK_STATUS_OK ) return status;
	status = QwenAttnIndexer(a);
	if ( status != SPARK_STATUS_OK ) return status;
	bool split_done = false;
	status = QwenDecodeFast(a, &split_done);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( !split_done )
	{
		status = QwenDecodeMerge(a, qkv_ng);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	if ( CudaStageLaunched() != SPARK_STATUS_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( QwenLinear(st, a->layer->out_weight, a->layer->out_scale, st->merged, st->partial,
		a->rows, st->attn_width, c->hidden, a->exact, a->sms, a->stream, a->prefill) != LM_LAUNCH_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

#endif
