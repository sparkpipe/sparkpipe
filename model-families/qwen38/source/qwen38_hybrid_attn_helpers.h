#pragma once

typedef struct QwenAttnCtx
{
	QwenHybridState *state;
	const QwenHybridFrame *frame;
	const QwenHybridLayer *layer;
	const QwenHybridConfig *cfg;
	const CudaStageState *base;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	const LmKvShardView *view;
	uint32_t rows, sms, deg, exact, warps, q_w, kv_w, qkv_w;
	uint64_t units, stride, ubytes, cap_b, a2a_st, kv_cur_b, prior_b, q_used;
	uint32_t group, elem_first, q_first, q_last, rank_heads, kv_first, local_kvh, idx_blocks, a2a_u;
	bool prefill, prefill_u, indexer, uniform_kvh, plan_ok, host_dense, direct_paged;
	QwenPrefillSeqPlan plan;
	QwenScanCtx sctx;
} QwenAttnCtx;

static inline SparkStatus QwenAttnInit(
	QwenAttnCtx *a, QwenHybridState *st, const QwenHybridFrame *fr, const QwenHybridLayer *ly)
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
	uint64_t rec_b = (uint64_t)a->rows * LmGqaShardRecordFloats(c->heads, c->head_dim, a->deg) * 4u;
	a->units = (rec_b + a->ubytes - 1u) / a->ubytes;
	a->stride = a->units * a->ubytes / 4u;
	STG_REQ(a->base->kv_attached && a->stride <= st->record_stride, SPARK_STATUS_INVALID_ARGUMENT);
	STG_LM(QwenLinear(
		st, a->layer->mix_weight, a->layer->mix_scale, st->normed, st->attn_local,
		a->rows, c->hidden, st->attn_rows, a->exact, a->sms, a->stream, a->prefill));
	uint32_t aw = st->attn_width, hd = c->head_dim;
	a->group = c->heads / c->kv_heads;
	a->elem_first = a->base->tp_rank * aw;
	a->q_first = a->elem_first / hd;
	a->q_last = (a->elem_first + aw - 1u) / hd;
	a->rank_heads = a->q_last - a->q_first + 1u;
	a->kv_first = a->q_first / a->group;
	a->local_kvh = (a->q_last / a->group) - a->kv_first + 1u;
	a->uniform_kvh = true;
	for ( uint32_t p = 0u; p < a->deg; ++p )
		if ( ((p * aw + aw - 1u) / hd) / a->group - ((p * aw) / hd) / a->group + 1u != a->local_kvh )
			a->uniform_kvh = false;
	return SPARK_STATUS_OK;
}

static inline void QwenAttnPlan(QwenAttnCtx *a)
{
	const QwenHybridConfig *c = a->cfg;
	bool can_scan = a->prefill && a->uniform_kvh && c->head_dim == 256u && (c->heads % c->kv_heads) == 0u;
	a->sctx.plan = &a->plan;
	a->sctx.grain = a->view->shard.grain;
	a->sctx.degree = a->deg;
	a->plan_ok = can_scan && StageScanPrefill(a->step, QH_PREFILL_MAX_SEQS, &a->plan.count, QwVisitPrefill, &a->sctx);
	a->idx_blocks = QwenIndexBlocks(c);
	uint32_t mctx = a->sctx.max_seq_total_ctx;
	bool pd = a->plan_ok && mctx && (mctx / c->index_ratio) <= a->idx_blocks,
		sd = a->step->context && (a->step->context / c->index_ratio) <= a->idx_blocks;
	a->host_dense = a->indexer && (pd || sd);
	uint64_t kv_pair = (uint64_t)a->local_kvh * 4u * c->head_dim;
	a->cap_b = (uint64_t)a->deg * a->state->record_stride * 4u;
	if ( a->deg > 1u && a->plan.total_prior )
		a->a2a_u = (uint32_t)(((uint64_t)a->plan.total_peer * kv_pair + a->ubytes - 1u) / a->ubytes);
	a->a2a_st = (uint64_t)a->a2a_u * a->ubytes;
	a->kv_cur_b = kv_pair * a->rows;
	a->prior_b = kv_pair * a->plan.total_prior;
	a->q_used = (uint64_t)a->rows * a->rank_heads * c->head_dim;
	a->direct_paged = c->tp_degree == 1u && (c->page_slots % 32u) == 0u;
}

static inline bool QwenPrefillFits(const QwenAttnCtx *a)
{
	if ( !a->plan_ok ) return false;
	if ( a->deg == 1u ) return (a->kv_cur_b + a->prior_b) <= a->cap_b;
	bool q_ok = (a->q_used + a->kv_cur_b / 2u) <= (uint64_t)a->base->max_rows * a->q_w;
	return q_ok && ((uint64_t)a->deg * a->a2a_st) <= a->cap_b && a->prior_b <= a->cap_b;
}

static inline SparkStatus QwenAttnIndexer(const QwenAttnCtx *a)
{
	if ( !a->indexer )
	{
		CudaStageRowState(a->base, a->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		return SPARK_STATUS_OK;
	}
	SparkStatus st = QwenIndexPrepare(a->state, a->layer, a->step, a->stream, a->prefill, a->host_dense);
	CudaStageRowState(a->base, a->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	STG_OK(st);
	return QwenIndexSelect(a->state, a->layer, a->step, a->stream, a->prefill_u, a->host_dense);
}

static inline SparkStatus QwenPrefillPrior(QwenAttnCtx *a, uint16_t *kv_prior)
{
	QwenHybridState *st = a->state;
	if ( !a->plan.total_prior || (a->deg <= 1u && a->direct_paged) ) return SPARK_STATUS_OK;
	if ( a->deg <= 1u )
	{
		STG_GPU(QwenSkl2_qwen_prior_kv_direct_gen(
			a->sctx.max_seq_prior, a->local_kvh, a->plan.count, 0u, 1u, a->stream, a->view,
			a->step->sequence_of_row, &a->plan, a->kv_first, a->local_kvh, kv_prior, a->cfg->kv_heads));
		return SPARK_STATUS_OK;
	}
	uint32_t pb = (a->sctx.max_seq_peer + 7u) >> 3u;
	STG_GPU(QwenSkl2_qwen_prior_kv_pack_gen(
		pb, a->deg, a->plan.count, 0u, 1u, a->stream, a->view, a->step->sequence_of_row,
		&a->plan, st->attn_width, a->group, a->local_kvh, a->a2a_st, (uint8_t *)st->send, a->cfg->kv_heads));
	STG_OK(CudaStageRound(a->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a->a2a_u, 0u, st->send,
		st->received));
	STG_GPU(QwenSkl2_qwen_prior_kv_unpack_gen(
		pb, a->deg, a->plan.count, 0u, 1u, a->stream, a->view->shard.degree, a->view->shard.grain,
		(const uint8_t *)st->received, a->a2a_st, &a->plan, a->local_kvh, kv_prior));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenPrefillPrep(const QwenAttnCtx *a, uint16_t *kv_cur, bool kv_only)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	uint32_t grid = (a->rank_heads + 2u * c->kv_heads + a->warps - 1u) / a->warps,
		flags = (c->rank_heads ? 1u : 0u) | (kv_only ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u);
	bool tp1 = a->deg == 1u && !kv_only;
	__typeof__(QwenSkl2_qwen_prep_loc_tp1) *fn = tp1 ? QwenSkl2_qwen_prep_loc_tp1 : QwenSkl2_qwen_attn_prep_local_gen;
	CudaStageRowState(a->base, a->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	STG_GPU(fn(
		S2D(grid, a->rows, a->stream), st->attn_local, st->attn_gathered, a->layer->q_norm, a->layer->k_norm,
		a->step->positions, a->step->sequence_of_row, a->view, st->attn_query, st->merged_gate, kv_cur,
		a->rows, st->attn_rows, a->base->tp_rank, st->attn_width, a->q_first, a->rank_heads,
		a->kv_first, a->local_kvh, c->heads, c->kv_heads, tp1 ? 1u : a->deg, flags));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenPrefillLaunch(QwenAttnCtx *a, uint16_t *kv_cur, uint16_t *kv_prior, bool kv_only)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	bool gl = a->deg == 1u || kv_only;
	uint32_t qb = (a->sctx.max_seq_rows + 31u) / 32u, masked = (a->indexer && !a->host_dense) ? 1u : 0u,
		gx = a->direct_paged ? (a->group * qb) : a->rank_heads, gy = a->direct_paged ? a->local_kvh : qb;
	uint32_t flags = masked | (gl ? 2u : 0u) | (a->direct_paged ? 4u : 0u);
	const uint16_t *gate = gl ? st->attn_local : st->merged_gate;
	uint32_t gstride = gl ? st->attn_rows : st->attn_width;
	float sc = 1.0f / sqrtf((float)c->head_dim);
	if ( c->kv_heads == 4u && flags == 6u )
	{
		STG_GPU(QwenSkl2_qwen_local_prefill_attn_4_256_direct(
			gx, gy, a->plan.count, 41088u, 1u, a->stream, st->attn_query, kv_prior, kv_cur, a->view,
			a->step->sequence_of_row, gate, gstride, a->step->positions, &a->plan, a->rows, a->rank_heads,
			a->q_first, a->group, a->kv_first, a->elem_first, st->attn_width, sc,
			0, 0u, c->index_ratio, a->idx_blocks, st->merged));
		return SPARK_STATUS_OK;
	}
	STG_GPU(QwenSkl2_qwen_local_prefill_attn_gen_256(
		gx, gy, a->plan.count, 41088u, 1u, a->stream, st->attn_query, kv_prior, kv_cur, a->view,
		a->step->sequence_of_row, gate, gstride, a->step->positions, &a->plan, a->rows, a->rank_heads,
		a->q_first, a->group, a->kv_first, a->elem_first, st->attn_width, sc,
		masked ? st->index_mask : 0, masked ? st->index_mask_words : 0u,
		c->index_ratio, a->idx_blocks, st->merged, c->kv_heads, flags));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenPrefillRun(QwenAttnCtx *a)
{
	const QwenHybridConfig *c = a->cfg;
	bool kv_only = c->rank_heads && a->deg > 1u && (2u * a->kv_w / a->deg) <= c->hidden;
	QwenHybridState *st = a->state;
	if ( a->deg > 1u && !kv_only )
		STG_OK(CudaStageAllGather(a->base, a->stream, a->rows, st->attn_rows, c->hidden, st->attn_local, st->attn_gathered));
	else if ( a->deg > 1u )
	{
		uint32_t kvl = 2u * a->kv_w / a->deg;
		STG_GPU(QwenSkl2_qwen_pack_local_kv_256(
			S1D(LmGridBlocksC((uint64_t)a->rows * (kvl >> 3u), QH_THREADS), a->stream), st->attn_local,
			st->attn_query, a->rows, st->attn_rows, (2u * a->q_w / a->deg) >> 3u, kvl >> 3u));
		STG_OK(CudaStageRound(a->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, a->rows, kvl,
			st->attn_query, st->attn_gathered));
	}
	uint16_t *kv_cur = a->deg > 1u ? (a->state->attn_query + a->q_used) : (uint16_t *)a->state->send;
	uint16_t *kv_prior = a->deg > 1u ? (uint16_t *)a->state->send : (uint16_t *)((uint8_t *)a->state->send + a->kv_cur_b);
	STG_OK(QwenPrefillPrep(a, kv_cur, kv_only));
	STG_OK(QwenAttnIndexer(a));
	STG_OK(CudaStageLaunched());
	STG_OK(QwenPrefillPrior(a, kv_prior));
	STG_OK(QwenPrefillLaunch(a, kv_cur, kv_prior, kv_only));
	STG_LM(QwenLinear(
		a->state, a->layer->out_weight, a->layer->out_scale, a->state->merged, a->state->partial,
		a->rows, a->state->attn_width, c->hidden, a->exact, a->sms, a->stream, a->prefill));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodePrep(const QwenAttnCtx *a, bool qkv_ng)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	uint32_t grid = (c->heads + 2u * c->kv_heads + a->warps - 1u) / a->warps,
		flags = (c->rank_heads ? 1u : 0u) | (qkv_ng ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u);
	const uint32_t *slot_p = a->step->tree ? a->step->slots : a->step->positions;
	bool tp1 = a->deg == 1u && !qkv_ng;
	CudaStageRowState(a->base, a->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( tp1 && a->rows <= 4u )
	{
		struct {
			const void *g, *qn, *kn, *p, *sp, *sq;
			uint16_t *aq;
			uint32_t r, ar, h, kv, fl, pad;
		} pd = {
			st->attn_gathered, a->layer->q_norm, a->layer->k_norm, a->step->positions, slot_p,
			a->step->sequence_of_row, st->attn_query, a->rows, st->attn_rows, c->heads, c->kv_heads, flags, 0u
		};
		SparkGpuArg ga[2] = { SGB(a->view, 56u, 8u), SGB(&pd, 80u, 8u) };
		STG_GPU(QwenSkl2LaunchArgs(
			QWENSKL2_qwen_prep_w1, SLA2(c->heads + 2u * c->kv_heads, a->rows, 32u, a->stream, ga, 2u)));
		return SPARK_STATUS_OK;
	}
	__typeof__(QwenSkl2_qwen_prep_tp1_gen) *fn = tp1 ? QwenSkl2_qwen_prep_tp1_gen : QwenSkl2_qwen_hybrid_attn_prep_gen;
	STG_GPU(fn(
		S2D(grid, a->rows, a->stream), st->attn_gathered, a->layer->q_norm, a->layer->k_norm,
		a->step->positions, slot_p, a->step->sequence_of_row, a->view, st->attn_query, st->merged_gate,
		a->rows, st->attn_rows, a->base->tp_rank, st->attn_width, c->heads, c->kv_heads, tp1 ? 1u : a->deg, flags));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenSplitBatch(const QwenAttnCtx *a, uint32_t gi, uint32_t first, uint32_t cnt)
{
	static const uint32_t kBlk[3] = { 128u, 192u, 512u };
	static const uint32_t kSplit[3] = {
		QWENSKL2_qwen_gqa_split_decode_gen_128, QWENSKL2_qwen_gqa_split_decode_gen_192, QWENSKL2_qwen_gqa_split_decode_gen_512
	};
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const SparkStageRunnerStep *step = a->step;
	SparkGpuArg sa[15] = {
		SGB(a->view, 56u, 8u), SGP(st->attn_query + (uint64_t)first * a->q_w),
		SGP(st->attn_local + (uint64_t)first * a->qkv_w), SGP(step->sequence_of_row + first),
		SGP(step->context_length), SGP(step->positions + first),
		SGP(step->tree ? step->fork_positions + first : 0), SGP(step->tree ? step->slot_offsets + first : 0),
		SGF(1.0f / sqrtf((float)c->head_dim)), SGP(st->send), SGP(st->merged + (uint64_t)first * a->q_w),
		SGU(cnt), SGU(c->heads), SGU(c->kv_heads), SGU(a->qkv_w >> 3u)
	};
	STG_GPU(QwenSkl2LaunchArgs(kSplit[gi], cnt, c->kv_heads, QH_GQA_MAX_SPLITS, kBlk[gi], 1u, 0u, a->stream, sa, 15u));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeSplit(const QwenAttnCtx *a, uint32_t gi, uint32_t cr)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const SparkStageRunnerStep *step = a->step;
	uint32_t grid = (c->heads + a->warps - 1u) / a->warps;
	for ( uint32_t first = 0u; first < a->rows; first += cr )
	{
		uint32_t cnt = (a->rows - first < cr) ? (a->rows - first) : cr;
		STG_OK(QwenSplitBatch(a, gi, first, cnt));
		if ( cnt <= 4u )
		{
			QwenRedW1Desc rd = {
				(const float *)st->send, st->attn_local + (uint64_t)first * a->qkv_w,
				step->sequence_of_row + first, step->context_length, step->positions + first,
				st->merged + (uint64_t)first * a->q_w, cnt, c->heads, a->qkv_w >> 3u, 0u
			};
			STG_GPU(QwenRedW1Run(&rd, a->stream));
			continue;
		}
		STG_GPU(QwenSkl2_qwen_gqa_split_reduce_gate_gen(
			S2D(grid, cnt, a->stream), st->send, st->attn_local + (uint64_t)first * a->qkv_w,
			step->sequence_of_row + first, step->context_length, step->positions + first,
			st->merged + (uint64_t)first * a->q_w, cnt, c->heads, a->qkv_w >> 3u));
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeB1Try(const QwenAttnCtx *a, uint32_t gi, bool *done)
{
	const QwenHybridConfig *c = a->cfg;
	uint64_t per_sp = (uint64_t)c->heads * (c->head_dim + 4u);
	uint32_t max_sp = per_sp ? (uint32_t)(a->state->split_gqa_floats / per_sp) : 0u,
		sp = max_sp > 64u ? 64u : max_sp;
	if ( a->rows != 1u || a->step->tree || gi >= 2u || sp < 16u ) return SPARK_STATUS_OK;
	*done = true;
	QwenHybridState *st = a->state;
	const SparkStageRunnerStep *step = a->step;
	struct {
		const void *q, *al, *sq, *cl, *rp;
		float *pt;
		uint16_t *mo;
		float sc;
		uint32_t h, kv, qv, sp, pad;
	} sd = {
		st->attn_query, st->attn_local, step->sequence_of_row, step->context_length, step->positions,
		st->send, st->merged, 1.0f / sqrtf((float)c->head_dim), c->heads, c->kv_heads, a->qkv_w >> 3u, sp, 0u
	};
	QwenRedW1Desc rd = {
		(const float *)st->send, st->attn_local, step->sequence_of_row, step->context_length,
		step->positions, st->merged, 1u, c->heads, a->qkv_w >> 3u, sp
	};
	SparkGpuArg ga[2] = { SGB(a->view, 56u, 8u), SGB(&sd, 80u, 8u) };
	STG_GPU(QwenSkl2LaunchArgs(!gi ? QWENSKL2_qwen_kv_sk_quad : QWENSKL2_qwen_kv_sk_hex,
		SLA2(c->kv_heads, sp, !gi ? 128u : 192u, a->stream, ga, 2u)));
	STG_GPU(QwenRedW1Run(&rd, a->stream));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeFast(const QwenAttnCtx *a, bool *done)
{
	const QwenHybridConfig *c = a->cfg;
	bool elig = a->deg == 1u && !a->indexer && c->head_dim == 256u;
	if ( !elig || (c->heads % c->kv_heads) != 0u || a->prefill ) return SPARK_STATUS_OK;
	uint32_t gi = a->group <= 4u ? 0u : (a->group <= 6u ? 1u : 2u);
	STG_OK(QwenDecodeB1Try(a, gi, done));
	if ( *done ) return SPARK_STATUS_OK;
	uint64_t denom = (uint64_t)QH_GQA_MAX_SPLITS * c->heads * (c->head_dim + 4u);
	uint32_t cr = (uint32_t)(a->state->split_gqa_floats / denom);
	bool sm_seq = !a->step->commit && a->step->sequences < QH_VERIFY_INVARIANT_SEQS;
	if ( cr > 0u && (a->rows <= 16u || sm_seq) )
	{
		*done = true;
		return QwenDecodeSplit(a, gi, cr);
	}
	if ( !a->step->tree && a->rows == a->step->sequences && a->rows > 16u )
	{
		*done = true;
		static const uint32_t kBlk[3] = { 128u, 192u, 512u };
		static const uint32_t kDir[3] = {
			QWENSKL2_qwen_gqa_direct_decode_gate_gen_128,
			QWENSKL2_qwen_gqa_direct_decode_gate_gen_192,
			QWENSKL2_qwen_gqa_direct_decode_gate_gen_512
		};
		QwenHybridState *st = a->state;
		SparkGpuArg da[12] = {
			SGB(a->view, 56u, 8u), SGP(st->attn_query), SGP(st->attn_local), SGP(a->step->sequence_of_row),
			SGP(a->step->context_length), SGP(a->step->positions), SGF(1.0f / sqrtf((float)c->head_dim)),
			SGP(st->merged), SGU(a->rows), SGU(c->heads), SGU(c->kv_heads), SGU(a->qkv_w >> 3u)
		};
		STG_GPU(QwenSkl2LaunchArgs(kDir[gi], SLA2(a->rows, c->kv_heads, kBlk[gi], a->stream, da, 12u)));
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeMerge(const QwenAttnCtx *a, bool qkv_ng)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	const SparkStageRunnerStep *step = a->step;
	uint32_t sb = QwenKvSlotBytes(c);
	STG_OK(CudaStageLaunched());
	STG_GPU(LmGqaShardPartialLaunchC(
		c->page_slots, c->page_slots * sb, sb, c->kv_heads, c->head_dim, c->head_dim,
		LmKvShardToAnyView(*a->view), st->attn_query, c->heads, step->sequence_of_row, step->context_length,
		step->positions, 1.0f / sqrtf((float)c->head_dim), st->send, a->stride, a->rows, a->stream,
		(a->indexer && !a->host_dense) ? st->index_mask : 0, st->index_mask_words, c->index_ratio, 0u,
		step->tree ? step->fork_positions : 0, step->tree ? step->slot_offsets : 0));
	if ( a->deg > 1u )
	{
		STG_OK(CudaStageRound(a->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)a->units, 0u,
			st->send, st->received));
		STG_GPU(QwenSkl2_qwen_hybrid_multi_merge_gate_gen(
			S1D(a->rows, a->stream), st->received, a->stride, a->deg, c->heads, a->base->tp_rank,
			qkv_ng ? st->attn_local : st->merged_gate, st->merged, a->rows, qkv_ng ? st->attn_rows : 0u, !!qkv_ng));
		return SPARK_STATUS_OK;
	}
	STG_GPU(QwenSkl2_qwen_hybrid_tp1_merge_gate_gen(
		S2D((c->heads + a->warps - 1u) / a->warps, a->rows, a->stream), st->send, st->attn_local, st->merged, a->rows,
			c->heads, a->qkv_w));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDecodeRun(QwenAttnCtx *a)
{
	QwenHybridState *st = a->state;
	const QwenHybridConfig *c = a->cfg;
	bool al = (a->q_w % (a->deg * c->head_dim)) == 0u && (a->kv_w % (a->deg * 8u)) == 0u,
		qkv_ng = c->rank_heads && a->deg > 1u && al && ((a->q_w + 2u * a->kv_w) / a->deg) <= c->hidden;
	if ( a->deg > 1u && !qkv_ng )
		STG_OK(CudaStageAllGather(a->base, a->stream, a->rows, st->attn_rows, c->hidden, st->attn_local, st->attn_gathered));
	else if ( a->deg > 1u )
	{
		uint32_t ql = (a->q_w + 2u * a->kv_w) / a->deg;
		STG_GPU(QwenSkl2_qwen_pack_local_qkv_no_gate_256(
			S1D(LmGridBlocksC((uint64_t)a->rows * (ql >> 3u), QH_THREADS), a->stream), st->attn_local,
			st->attn_query, a->rows, st->attn_rows, (a->q_w / a->deg) >> 3u, (2u * a->kv_w / a->deg) >> 3u));
		STG_OK(CudaStageRound(a->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, a->rows, ql,
			st->attn_query, st->attn_gathered));
	}
	STG_OK(QwenDecodePrep(a, qkv_ng));
	STG_OK(QwenAttnIndexer(a));
	bool done = false;
	STG_OK(QwenDecodeFast(a, &done));
	if ( !done ) STG_OK(QwenDecodeMerge(a, qkv_ng));
	STG_OK(CudaStageLaunched());
	STG_LM(QwenLinear(
		st, a->layer->out_weight, a->layer->out_scale, st->merged, st->partial,
		a->rows, st->attn_width, c->hidden, a->exact, a->sms, a->stream, a->prefill));
	return SPARK_STATUS_OK;
}
