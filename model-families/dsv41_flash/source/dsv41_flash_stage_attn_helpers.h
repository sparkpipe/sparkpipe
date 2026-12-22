#ifndef D41_FLASH_STAGE_ATTN_HELPERS_H
#define D41_FLASH_STAGE_ATTN_HELPERS_H

typedef struct D41AttnWholeCtx
{
	D41ModelState *s;
	const D41Layer *l;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	uint32_t index;
	uint32_t rows;
	uint32_t sms;
	uint32_t ratio;
	uint32_t cache;
	const float *freq;
	float qk_s;
	const D41Float2 *rsc;
	const uint32_t *bnd;
	const uint32_t *len;
	uint32_t lw;
	uint32_t own;
	uint32_t proj;
	uint32_t indexed;
	uint64_t stride;
	uint64_t q_stride;
	uint64_t rstr;
	uint16_t *ring;
	uint16_t *packed;
	uint16_t *oqrq;
	uint16_t *okv;
	uint16_t *wkv;
	uint32_t q_cod;
	uint32_t q_mx;
	uint32_t in_mx;
	uint32_t kv_sl;
	uint32_t kv_b;
	uint32_t fused;
	const uint32_t *forks;
	const uint32_t *offsets;
	const uint32_t *parents;
	uint32_t smax;
	uint32_t sp_s;
	uint32_t sp_ok;
	uint32_t coded;
	uint16_t *merged;
	uint8_t *mc;
} D41AttnWholeCtx;

static uint32_t D41AttnIndexed(const D41AttnWholeCtx *c)
{
	const uint32_t reach_cap = c->ratio * D41_INDEX_TOPK;
	if (c->ratio == 0u || !D41IndexSource(c->index))
		return 0u;
	if (c->step->tree == 0u && c->s->dump == 0 && c->s->step_reach <= reach_cap)
		return 0u;
	return 1u;
}

static void D41AttnGeom(D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const uint32_t ratio = c->ratio;
	const uint32_t cache = c->cache;
	c->freq = ratio > 0u ? s->compress_frequency : s->full_frequency;
	c->qk_s = 1.0f / sqrtf((float)D41_HEAD_DIM);
	c->rsc = ratio > 0u ? s->rope_sc_compress : s->rope_sc_full;
	c->bnd = ratio == 2u ? s->bound_ratio2 : s->bound_ratio1;
	c->len = ratio == 2u ? s->length_ratio2 : s->length_ratio1;
	c->kv_sl = cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS;
	c->kv_b = cache < 3u ? D41_RATIO2_PAGE_BYTES : D41_RATIO1_PAGE_BYTES;
}

static SparkStatus D41AttnInit(D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	c->rows = c->step->rows;
	c->sms = c->step->multiprocessors;
	c->ratio = D41Ratio(c->index);
	c->cache = D41CacheIndex(c->index);
	D41AttnGeom(c);
	c->lw = D41_LOCAL_HEADS * D41_HEAD_DIM;
	c->own = s->own_rows;
	c->proj = c->own != 0u ? c->own : c->rows;
	c->indexed = D41AttnIndexed(c);
	c->stride = D41DestinationStride(c->rows, D41_LOCAL_HEADS);
	c->q_stride = (uint64_t)c->rows * c->lw;
	c->rstr = s->recurrent_bytes / sizeof(uint16_t);
	c->ring = (uint16_t *)s->recurrent + (uint64_t)c->index * D41_RING_ROWS * D41_HEAD_DIM;
	c->packed = s->q_local + c->q_stride;
	c->oqrq = s->own_q;
	c->okv = s->own_q + (uint64_t)c->own * D41_QLORA;
	c->q_cod = 0u;
	c->q_mx = 0u;
	if (c->own != 0u)
		c->q_cod = D41MxReady(&s->mx, c->rows, D41_QLORA, s->row_invariant) != 0u ? 1u : 0u;
	else
		c->q_mx = D41MxReady(&s->mx, c->rows, D41_QLORA, s->row_invariant) != 0u ? 1u : 0u;
	c->in_mx = s->mx_valid;
	s->mx_valid = 0u;
	c->wkv = D41WindowDst(s, c->index, c->step);
	if (c->wkv == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttnGather(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	SparkStatus st = D41Launched();
	if (st != SPARK_STATUS_OK)
		return st;
	if (c->q_cod != 0u)
		st = D41Round(s, c->stream, ALL_GATHER, c->own, D41_Q_CODE_ELEMENTS, s->moe_send, s->moe_received);
	else
		st = D41Round(s, c->stream, ALL_GATHER, c->own, D41_QLORA, c->oqrq, s->qrq);
	if (st == SPARK_STATUS_OK)
		st = D41Round(s, c->stream, ALL_GATHER, c->own, D41_HEAD_DIM, c->okv, c->wkv);
	return st;
}

static SparkStatus D41AttnQkv(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const D41Layer *const l = c->l;
	const uint32_t *const pos = c->step->positions + s->own_first;
	const D41Float2 *const rsc = c->rsc + (uint64_t)s->own_first * D41K_ROPE_PAIRS;
	uint16_t *const qa_in = c->own != 0u ? s->own_out : s->xq;
	if (D41LaunchQaKva(s, l, qa_in, c->proj, c->sms, c->in_mx, c->stream) != LM_LAUNCH_OK)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (c->q_cod != 0u)
	{
		uint8_t *const b = (uint8_t *)s->moe_send;
		uint8_t *const sc = b + (uint64_t)c->own * D41_QLORA;
		D41QKvNormRopeQdq(s->q_latent, l->q_norm, (uint16_t *)0, b, sc, s->kv, l->kv_norm,
			pos, c->freq, c->okv, c->own, c->stream, rsc);
	}
	else if (c->q_mx != 0u)
	{
		D41QKvNormRopeQdq(s->q_latent, l->q_norm, (uint16_t *)0, s->mx.codes, s->mx.scales,
			s->kv, l->kv_norm, pos, c->freq, c->wkv, c->rows, c->stream, rsc);
	}
	else
	{
		uint16_t *const qr_dst = c->own != 0u ? c->oqrq : s->qrq;
		uint16_t *const kv_dst = c->own != 0u ? c->okv : c->wkv;
		D41QKvNormRopeQdq(s->q_latent, l->q_norm, qr_dst, (uint8_t *)0, (uint8_t *)0,
			s->kv, l->kv_norm, pos, c->freq, kv_dst, c->proj, c->stream, rsc);
	}
	if (c->own == 0u)
		return SPARK_STATUS_OK;
	return D41AttnGather(c);
}

static SparkStatus D41AttnQbCode(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const D41Layer *const l = c->l;
	const uint64_t sb = (uint64_t)c->own * D41_Q_CODE_ELEMENTS * sizeof(uint16_t);
	int32_t rc;
	(void)D41UnpackQCodesLaunchC(D41_QLORA, D41Grid2(1u, c->rows), c->stream,
		(const uint8_t *)s->moe_received, s->mx.codes, s->mx.scales, c->own, sb);
	if (SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (c->indexed != 0u)
		rc = D41LinearPairMx(&l->q_b, &l->idx_q_b, &s->mx, s->q_local, s->idx_pack_local,
			c->rows, D41_QLORA, c->lw, D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, c->sms, c->stream);
	else
		rc = D41LinearMx(&l->q_b, &s->mx, s->q_local, c->rows, D41_QLORA, c->lw, c->sms, c->stream);
	if (rc != LM_LAUNCH_OK)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttnQb(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const D41Layer *const l = c->l;
	const uint32_t idx_skip = (c->own == 0u && s->dump == 0 && c->rows <= 64u) ? D41_INDEX_TOPK : 0u;
	const uint32_t *const seq = idx_skip != 0u ? c->step->sequence_of_row : (const uint32_t *)0;
	const uint32_t *const sk_len = idx_skip != 0u ? c->len : (const uint32_t *)0;
	const uint32_t *const sk_bnd = idx_skip != 0u ? c->bnd : (const uint32_t *)0;
	if (c->q_cod != 0u)
		return D41AttnQbCode(c);
	if (D41LaunchQbIdx(s, &l->q_b, &l->idx_q_b, c->rows, c->lw, c->indexed, c->q_mx, c->sms,
			seq, sk_len, sk_bnd, idx_skip, c->stream) != LM_LAUNCH_OK)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttnOvlp(const D41AttnWholeCtx *c, uint32_t idx_skip)
{
	D41ModelState *const s = c->s;
	const uint32_t *const sk_len = idx_skip != 0u ? c->len : (const uint32_t *)0;
	const uint32_t *const sk_bnd = idx_skip != 0u ? c->bnd : (const uint32_t *)0;
	SparkStatus st = D41IndexQuerySkip(s, c->l, c->index, c->step, c->packed, c->stream, sk_len, sk_bnd, idx_skip);
	SparkStatus fin;
	if (st == SPARK_STATUS_OK)
		st = s->base.services->round(s->base.services->context, (void *)c->stream,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_BEGIN,
			c->rows, D41_INDEX_PACK, c->packed, s->q_gathered);
	if (st != SPARK_STATUS_OK)
		return st;
	D41Rope(s->q_local, c->rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE,
		c->step->positions, 0, c->freq, 0u, 0, c->stream, c->rsc);
	st = D41Launched();
	if (st == SPARK_STATUS_OK && D41KvSource(c->index) && s->compress_done == 0u)
		st = D41Compress(s, c->l, c->index, c->step, c->stream);
	fin = s->base.services->round(s->base.services->context, (void *)c->stream,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_FINISH,
		c->rows, D41_INDEX_PACK, c->packed, s->q_gathered);
	if (st == SPARK_STATUS_OK)
		st = fin;
	if (st == SPARK_STATUS_OK)
		st = D41SelectWholeC(c->kv_sl, D41_SLOT_BYTES, s, c->index, c->step, c->bnd, c->len, c->stream);
	return st;
}

static SparkStatus D41AttnSeqIdx(const D41AttnWholeCtx *c, uint32_t idx_skip)
{
	D41ModelState *const s = c->s;
	const uint32_t *const sk_len = idx_skip != 0u ? c->len : (const uint32_t *)0;
	const uint32_t *const sk_bnd = idx_skip != 0u ? c->bnd : (const uint32_t *)0;
	SparkStatus st;
	D41Rope(s->q_local, c->rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE,
		c->step->positions, 0, c->freq, 0u, 0, c->stream, c->rsc);
	st = D41Launched();
	if (st == SPARK_STATUS_OK && D41KvSource(c->index) && s->compress_done == 0u)
		st = D41Compress(s, c->l, c->index, c->step, c->stream);
	if (st == SPARK_STATUS_OK && c->indexed != 0u)
		st = D41IndexQuerySkip(s, c->l, c->index, c->step, (uint16_t *)0, c->stream, sk_len, sk_bnd, idx_skip);
	if (st == SPARK_STATUS_OK && c->indexed != 0u)
		st = D41SelectWholeC(c->kv_sl, D41_SLOT_BYTES, s, c->index, c->step, c->bnd, c->len, c->stream);
	return st;
}

static SparkStatus D41AttnRope(const D41AttnWholeCtx *c)
{
	const uint32_t idx_skip = (c->own == 0u && c->s->dump == 0 && c->rows <= 64u) ? D41_INDEX_TOPK : 0u;
	if (c->indexed != 0u && !D41_ROWS)
		return D41AttnOvlp(c, idx_skip);
	return D41AttnSeqIdx(c, idx_skip);
}

static uint32_t D41AttnFused(const D41AttnWholeCtx *c)
{
	if (D41_LOCAL_HEADS > D41A_QUERIES)
		return 0u;
	if (c->rows > SPARK_STAGE_RUNNER_GRAPH_ROWS)
		return 1u;
	if (c->s->row_invariant == 0u && c->rows >= 4u && c->step->tree == 0u)
		return 1u;
	return 0u;
}

static uint32_t D41AttnSplitOk(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	if (D41_LOCAL_HEADS != D41A_QUERIES || s->own_rows != 0u || s->dump != 0 || s->mix_counters == 0)
		return 0u;
	if (s->row_invariant != 0u && c->smax >= 1u)
		return 1u;
	if (c->step->tree == 0u && c->rows >= 1u && c->rows <= 8u && c->rows * c->sp_s <= D41_RECORDED_ROWS(s))
		return 1u;
	return 0u;
}

static SparkStatus D41AttnSetup(D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const uint32_t rec_smax = D41_RECORDED_ROWS(s) / 8u;
	c->fused = D41AttnFused(c);
	if (c->fused == 0u && c->rows > D41_RECORDED_ROWS(s))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	c->forks = D41ForkPositions(s, c->step, c->ratio);
	c->offsets = D41SlotOffsets(s, c->step, c->ratio);
	c->parents = c->step->tree != 0u ? c->step->parent_rows : (const uint32_t *)0;
	c->smax = rec_smax < D41FusedOutputRows ? rec_smax : (uint32_t)D41FusedOutputRows;
	c->sp_s = (s->row_invariant != 0u || c->rows <= 8u) ? 8u : 4u;
	c->sp_ok = D41AttnSplitOk(c);
	c->coded = 0u;
	if (c->fused != 0u || c->sp_ok != 0u)
		c->coded = D41MxReady(&s->mx, c->rows, D41_GROUP_WIDTH, s->row_invariant) != 0u ? 1u : 0u;
	c->merged = c->coded != 0u ? (uint16_t *)0 : s->attn_merged;
	c->mc = c->coded != 0u ? (uint8_t *)s->attn_merged : (uint8_t *)0;
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttnSplitTail(const D41AttnWholeCtx *c, uint32_t r0, uint32_t ch)
{
	D41ModelState *const s = c->s;
	const D41Layer *const l = c->l;
	uint32_t g;
	for (g = 0u; g < D41_LOCAL_GROUPS; ++g)
	{
		uint16_t *const in_g = s->group_input + (uint64_t)g * ch * D41_GROUP_WIDTH;
		uint16_t *const out_g = s->wo_a_out + (uint64_t)r0 * D41_WO_A_ROWS;
		if (D41SkinnyLinear(&l->o_a[g], in_g, out_g, ch, D41_GROUP_WIDTH, D41_GROUP_ROWS,
				D41_WO_A_ROWS, g * D41_GROUP_ROWS, s->row_invariant, c->stream) != LM_LAUNCH_OK)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttnChunk(const D41AttnWholeCtx *c, uint32_t r0, uint32_t ch)
{
	D41ModelState *const s = c->s;
	const SparkStageRunnerStep *const step = c->step;
	const uint32_t commit = c->rows == 1u ? step->commit : 0u;
	uint16_t *const gi = c->coded == 0u ? s->group_input : (uint16_t *)0;
	uint8_t *const mc = c->coded != 0u ? c->mc : (uint8_t *)0;
	const uint32_t mx_rows = c->coded != 0u ? c->rows : 0u;
	if (D41AttendSplitDecodeLaunchC(c->kv_sl, D41_SLOT_BYTES, D41_HEAD_DIM, c->coded,
			s->latent_views[c->cache], c->ratio > 0u ? 1u : 0u, s->q_local, step->sequence_of_row,
			c->len, c->bnd, s->selected, D41_INDEX_TOPK, c->wkv, c->ring, c->rstr, D41_RING_ROWS,
			step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, c->l->sink, c->qk_s, c->rsc,
			D41_GROUP_WIDTH / D41_HEAD_DIM, gi, mc, s->records_received, s->mix_counters, ch,
			c->sp_s, commit, c->stream, r0, c->forks, c->offsets, c->parents, mx_rows)
			!= SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (c->coded == 0u)
		return D41AttnSplitTail(c, r0, ch);
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttnSplit(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const SparkStageRunnerStep *const step = c->step;
	const uint32_t step_rows = s->row_invariant != 0u ? c->smax : c->rows;
	uint32_t r0;
	for (r0 = 0u; r0 < c->rows; r0 += step_rows)
	{
		const uint32_t rem = c->rows - r0;
		const uint32_t ch = rem < step_rows ? rem : step_rows;
		const SparkStatus cs = D41AttnChunk(c, r0, ch);
		if (cs != SPARK_STATUS_OK)
			return cs;
	}
	if (c->rows > 1u && step->commit != 0u)
		D41RingStore(s, step, c->wkv, c->ring, 1u, 0u, step->commit, 0, 0, c->stream);
	if (c->coded != 0u)
	{
		const SparkStatus st = D41LaunchOaGroupsMx(s, c->l, c->mc, c->rows, c->sms, 1u, c->stream);
		if (st != SPARK_STATUS_OK)
			return st;
	}
	return D41OutputProject(s, c->l, c->index, c->rows, c->sms, c->stream);
}

static void D41AttnWinFold(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const SparkStageRunnerStep *const step = c->step;
	if (c->rows == 1u)
		(void)D41WindowFoldClusterLaunchC(D41Grid3(D41K_WINDOW_PARTS, D41_LOCAL_HEADS, c->rows),
			c->stream, s->records_received, D41_LOCAL_HEADS, s->q_local, c->wkv, c->ring,
			step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, c->rstr, D41_WINDOW, c->qk_s, c->parents);
	else if (c->rows >= 16u && D41_LOCAL_HEADS % 4u == 0u)
		(void)D41WindowFoldWholeTiled4LaunchC(D41Grid2(c->rows, D41_LOCAL_HEADS / 4u),
			c->stream, s->records_received, D41_LOCAL_HEADS, s->q_local, c->wkv, c->ring,
			step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, c->rstr, D41_WINDOW, c->qk_s, c->parents);
	else
		(void)D41WindowFoldWholeLaunchC(D41Grid2(c->rows, D41_LOCAL_HEADS),
			c->stream, s->records_received, D41_LOCAL_HEADS, s->q_local, c->wkv, c->ring,
			step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, c->rstr, D41_WINDOW, c->qk_s, c->parents);
}

static SparkStatus D41AttnMain(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const SparkStageRunnerStep *const step = c->step;
	if (c->fused != 0u)
	{
		if (D41AttendLaunchC(c->kv_sl, D41_SLOT_BYTES, D41_HEAD_DIM, 1u, 1u, s->latent_views[c->cache],
				c->ratio > 0u ? 1u : 0u, s->q_local, step->sequence_of_row, c->len, c->bnd, s->selected,
				D41_INDEX_TOPK, c->wkv, c->ring, c->rstr, D41_RING_ROWS, step->positions, s->row_lane,
				step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, c->l->sink,
				c->qk_s, c->merged, c->freq, D41_HEAD_DIM - D41_ROPE, D41_GROUP_WIDTH / D41_HEAD_DIM,
				c->mc, c->rows, c->rows, 0u, c->stream, 0u, 0u, 0u, c->forks, c->offsets, c->parents,
				c->rsc, 1u) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return D41Launched();
	}
	if (c->ratio > 0u)
	{
		if (LmLatentShardAttendHeadsLaunchC(c->kv_sl, c->kv_b, D41_SLOT_BYTES, D41_HEAD_DIM, 0u,
				LmKvShardToAnyView(s->latent_views[c->cache]), s->q_local, c->q_stride, D41_LOCAL_HEADS,
				D41_LOCAL_HEADS, step->sequence_of_row, c->len, c->bnd, s->selected, D41_INDEX_TOPK,
				D41_INDEX_TOPK, c->qk_s, s->records_received, c->stride, D41_LOCAL_HEADS, 1u, c->rows,
				c->stream, (const uint32_t *)0, (const uint32_t *)0, 4u, c->forks, c->offsets)
				!= SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if (D41InitRecords(s->records_received, c->stride, c->rows, D41_LOCAL_HEADS, 1u, c->stream)
			!= SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41AttnWinFold(c);
	return D41Launched();
}

static SparkStatus D41AttnGroups(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const D41Layer *const l = c->l;
	uint32_t g;
	for (g = 0u; g < D41_LOCAL_GROUPS; ++g)
	{
		if (D41MxReady(&s->mx, c->rows, D41_GROUP_WIDTH, s->row_invariant) != 0u)
		{
			if (D41MxQuantizeRows(s->attn_merged + (uint64_t)g * D41_GROUP_WIDTH, c->lw, s->mx.codes,
					s->mx.scales, c->rows, D41_GROUP_WIDTH, c->stream) != LM_LAUNCH_OK ||
				D41LinearMxEx(&l->o_a[g], &s->mx, s->wo_a_out, c->rows, D41_GROUP_WIDTH, D41_GROUP_ROWS,
					c->sms, c->stream, D41_WO_A_ROWS, g * D41_GROUP_ROWS, 0, 0, 0, 0u, 0u) != LM_LAUNCH_OK)
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			continue;
		}
		if (NormSkl2_lm_slice_columns_pdl_bf16x8(D41Blocks(D41_GROUP_WIDTH / 8u), c->rows, 1u, 0u, 1u,
				c->stream, s->attn_merged, s->group_input, c->lw, g * D41_GROUP_WIDTH, D41_GROUP_WIDTH, 0u)
				!= SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if (D41QdqLinear(&l->o_a[g], s->group_input, s->wo_a_group, c->rows, D41_GROUP_WIDTH,
				D41_GROUP_ROWS, c->sms, s->row_invariant, &s->mx, c->stream) != LM_LAUNCH_OK)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if (NormSkl2_lm_slice_columns_pdl_bf16x8(D41Blocks(D41_GROUP_ROWS / 8u), c->rows, 1u, 0u, 1u,
				c->stream, s->wo_a_group, s->wo_a_out + (uint64_t)g * D41_GROUP_ROWS, D41_GROUP_ROWS,
				0u, D41_GROUP_ROWS, D41_WO_A_ROWS) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return D41OutputProject(s, l, c->index, c->rows, c->sms, c->stream);
}

static SparkStatus D41AttnFinish(const D41AttnWholeCtx *c)
{
	D41ModelState *const s = c->s;
	const D41Layer *const l = c->l;
	SparkStatus st;
	if (D41OutputFuses(s, c->rows, c->fused) != 0u)
	{
		st = D41OutputFused(s, l, c->step, c->wkv, c->ring, c->stride, c->freq, c->stream);
		return st != SPARK_STATUS_OK ? st : D41OutputProject(s, l, c->index, c->rows, c->sms, c->stream);
	}
	D41RingStore(s, c->step, c->wkv, c->ring, 1u, 0u, c->step->commit, 0, 0, c->stream);
	if (c->fused == 0u)
		(void)D41MergeSinkLaunchC(D41Grid2(c->rows, D41_LOCAL_HEADS), c->stream, s->records_received,
			c->stride, 1u, D41_LOCAL_HEADS, l->sink, s->attn_merged);
	if (c->coded == 0u)
		D41Rope(s->attn_merged, c->rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE,
			c->step->positions, 0, c->freq, 1u, 0, c->stream, c->rsc);
	st = D41Launched();
	if (st != SPARK_STATUS_OK)
		return st;
	if (c->coded != 0u)
	{
		st = D41LaunchOaGroupsMx(s, l, c->mc, c->rows, c->sms, c->rows <= 16u ? 1u : 0u, c->stream);
		return st != SPARK_STATUS_OK ? st : D41OutputProject(s, l, c->index, c->rows, c->sms, c->stream);
	}
	return D41AttnGroups(c);
}

#endif
