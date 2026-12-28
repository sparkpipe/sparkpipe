#ifndef D41_FLASH_STAGE_ATTN_HELPERS_H
#define D41_FLASH_STAGE_ATTN_HELPERS_H

typedef struct D41AttnWholeCtx {
	DfAttnEnv e;
	uint32_t lw, own, proj, q_cod, fused, smax, sp_s, sp_ok, coded;
	uint64_t stride, q_stride, rstr;
	uint16_t *packed, *oqrq, *okv, *merged;
	const uint32_t *forks, *offsets, *parents;
	uint8_t *mc;
} D41AttnWholeCtx;

static SparkStatus D41AttnInit(D41AttnWholeCtx *c, D41ModelState *s, const D41Layer *l, uint32_t index)
{
	D41_TRY(DfAttnEnvInit(&c->e, s, l, index));
	c->lw = D41_LOCAL_HEADS * D41_HEAD_DIM;
	c->own = s->own_rows;
	c->proj = c->own ? c->own : c->e.rows;
	c->stride = D41DestinationStride(c->e.rows, D41_LOCAL_HEADS);
	c->q_stride = (uint64_t)c->e.rows * c->lw;
	c->rstr = s->recurrent_bytes / 2u;
	c->packed = s->q_local + c->q_stride;
	c->oqrq = s->own_q;
	c->okv = s->own_q + (uint64_t)c->own * D41_QLORA;
	c->q_cod = c->own ? c->e.q_mx : 0u;
	if (c->own)
		c->e.q_mx = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttnQkv(const D41AttnWholeCtx *c)
{
	D41ModelState *s = c->e.s;
	D41_LM(DfQaKva(s, c->e.l, c->own ? s->own_out : s->xq, c->proj, c->e.in_mx));
	uint64_t fr = DfDim(s->own_first, c->proj | ((c->e.ratio > 0u) << 31));
	if (c->q_cod) {
		uint8_t *b = (uint8_t *)s->moe_send;
		DfQkvNorm(s, c->e.l, (uint16_t *[2]){0, c->okv},
			(uint8_t *[2]){b, b + (uint64_t)c->own * D41_QLORA}, fr);
	} else if (c->e.q_mx) {
		DfQkvNorm(s, c->e.l, (uint16_t *[2]){0, c->e.wkv},
			(uint8_t *[2]){s->mx.codes, s->mx.scales}, fr);
	} else {
		DfQkvNorm(s, c->e.l, (uint16_t *[2]){c->own ? c->oqrq : s->qrq, c->own ? c->okv : c->e.wkv},
			(uint8_t *[2]){0, 0}, fr);
	}
	if (!c->own)
		return SPARK_STATUS_OK;
	D41_TRY(c->q_cod ? D41Round(s, ALL_GATHER, c->own, D41_Q_CODE_ELEMENTS, s->moe_send, s->moe_received) :
		D41Round(s, ALL_GATHER, c->own, D41_QLORA, c->oqrq, s->qrq));
	return D41Round(s, ALL_GATHER, c->own, D41_HEAD_DIM, c->okv, c->e.wkv);
}

static SparkStatus D41AttnQb(const D41AttnWholeCtx *c)
{
	D41ModelState *s = c->e.s;
	const D41Layer *l = c->e.l;
	if (c->q_cod) {
		D41UnpackQCodesLaunchC(D41_QLORA, DfGridXY(1u, c->e.rows), s->cur_stream,
			(const uint8_t *)s->moe_received, s->mx.codes, s->mx.scales, c->own,
			(uint64_t)c->own * D41_Q_CODE_ELEMENTS * 2u);
		D41_GPU(SparkGpuPeekAtLastError());
		const D41Fp8Linear *ab[2] = {&l->q_b, &l->idx_q_b};
		uint16_t *dst[2] = {s->q_local, s->idx_pack_local};
		D41_LM(c->e.indexed ? DfPairMxPlain(s, ab, &s->mx, dst, c->e.rows) :
			DfLinMxPlain(s, &l->q_b, &s->mx, s->q_local, c->e.rows));
		return SPARK_STATUS_OK;
	}
	uint32_t sk = (!c->own && !s->dump && c->e.rows <= 64u) ? D41_INDEX_TOPK : 0u;
	uint32_t fl = c->e.indexed | (c->e.q_mx << 1) | (sk << 2);
	D41_LM(DfQbIdx(s, &l->q_b, &l->idx_q_b, DfDim(c->e.rows, fl), c->e.lb));
	return SPARK_STATUS_OK;
}

static SparkStatus DfAttnRopeGather(const D41AttnWholeCtx *c, uint32_t sk,
	const uint32_t * const slb[2], uint32_t rfl)
{
	D41ModelState *s = c->e.s;
	D41_TRY(D41IndexQuerySkip(s, c->e.l, DfDim(c->e.index, sk), c->packed, slb));
	D41_TRY(s->base.services->round(s->base.services->context, (void *)s->cur_stream,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_BEGIN,
		c->e.rows, D41_INDEX_PACK, c->packed, s->q_gathered));
	DfRope(s, s->q_local, DfDim(c->e.rows, D41_LOCAL_HEADS), rfl);
	SparkStatus st = D41Launched();
	if (st == SPARK_STATUS_OK && D41KvSource(c->e.index) && !s->compress_done)
		st = D41Compress(s, c->e.l, c->e.index);
	SparkStatus fin = s->base.services->round(s->base.services->context, (void *)s->cur_stream,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_FINISH,
		c->e.rows, D41_INDEX_PACK, c->packed, s->q_gathered);
	D41_TRY(st == SPARK_STATUS_OK ? fin : st);
	return D41SelectWhole(s, c->e.kv_sl, c->e.index, c->e.lb);
}

static SparkStatus D41AttnRope(const D41AttnWholeCtx *c)
{
	D41ModelState *s = c->e.s;
	uint32_t sk = (!c->own && !s->dump && c->e.rows <= 64u) ? D41_INDEX_TOPK : 0u;
	const uint32_t *slb[2];
	slb[0] = sk ? c->e.lb[0] : 0;
	slb[1] = sk ? c->e.lb[1] : 0;
	uint32_t rfl = DfRp(0u, 0u, c->e.ratio > 0u, 0u);
	if (c->e.indexed && !D41_ROWS)
		return DfAttnRopeGather(c, sk, slb, rfl);
	DfRope(s, s->q_local, DfDim(c->e.rows, D41_LOCAL_HEADS), rfl);
	D41_TRY(D41Launched());
	if (D41KvSource(c->e.index) && !s->compress_done)
		D41_TRY(D41Compress(s, c->e.l, c->e.index));
	if (!c->e.indexed)
		return SPARK_STATUS_OK;
	D41_TRY(D41IndexQuerySkip(s, c->e.l, DfDim(c->e.index, sk), 0, slb));
	return D41SelectWhole(s, c->e.kv_sl, c->e.index, c->e.lb);
}

static SparkStatus D41AttnSetup(D41AttnWholeCtx *c)
{
	D41ModelState *s = c->e.s;
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t rows = c->e.rows, rec = D41_RECORDED_ROWS(s), rec_smax = rec / 8u;
	uint32_t f_pre = !s->row_invariant && rows >= 4u && !step->tree;
	c->fused = D41_LOCAL_HEADS <= D41A_QUERIES && (rows > SPARK_STAGE_RUNNER_GRAPH_ROWS || f_pre);
	if (!c->fused && rows > rec)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	c->forks = D41ForkPositions(s, step, c->e.ratio);
	c->offsets = D41SlotOffsets(s, step, c->e.ratio);
	c->parents = step->tree ? step->parent_rows : 0;
	c->smax = rec_smax < D41FusedOutputRows ? rec_smax : (uint32_t)D41FusedOutputRows;
	c->sp_s = (s->row_invariant || rows <= 8u) ? 8u : 4u;
	uint32_t sp_base = D41_LOCAL_HEADS == D41A_QUERIES && !s->own_rows && !s->dump && s->mix_counters != 0;
	uint32_t sp_dec = !step->tree && rows >= 1u && rows <= 8u;
	c->sp_ok = sp_base && ((s->row_invariant && c->smax >= 1u) || (sp_dec && rows * c->sp_s <= rec));
	c->coded = (c->fused || c->sp_ok) ? DfMxOk(s, rows, D41_GROUP_WIDTH) : 0u;
	c->merged = c->coded ? 0 : s->attn_merged;
	c->mc = c->coded ? (uint8_t *)s->attn_merged : 0;
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttnChunk(const D41AttnWholeCtx *c, uint32_t r0, uint32_t ch)
{
	D41ModelState *s = c->e.s;
	const SparkStageRunnerStep *step = s->cur_step;
	D41SplitDecodeReq rq = {
		c->e.kv_sl, D41_SLOT_BYTES, D41_HEAD_DIM, c->coded, c->e.ratio > 0u, D41_INDEX_TOPK, D41_RING_ROWS,
		D41_GROUP_WIDTH / D41_HEAD_DIM, ch, c->sp_s, c->e.rows == 1u ? step->commit : 0u, r0,
		c->coded ? c->e.rows : 0u, c->rstr, c->e.qk_s, s->latent_views[c->e.cache], s->q_local, c->e.wkv,
		c->e.ring, c->coded ? 0 : s->group_input, step->sequence_of_row, c->e.lb[0], c->e.lb[1], s->selected,
		step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices,
		step->recurrent_index, c->forks, c->offsets, c->parents, c->e.l->sink, c->e.rsc,
		c->mc, s->records_received, s->mix_counters
	};
	D41_GPU(DfSplitDecode(&rq, s->cur_stream));
	if (c->coded)
		return SPARK_STATUS_OK;
	for (uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g)
		D41_LM(DfSkinnyOa(s, &c->e.l->o_a[g], s->group_input + (uint64_t)g * ch * D41_GROUP_WIDTH,
			s->wo_a_out + (uint64_t)r0 * D41_WO_A_ROWS, DfDim(g, ch)));
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttnSplit(const D41AttnWholeCtx *c)
{
	D41ModelState *s = c->e.s;
	uint32_t step_rows = s->row_invariant ? c->smax : c->e.rows;
	for (uint32_t r0 = 0u; r0 < c->e.rows; r0 += step_rows) {
		uint32_t ch = c->e.rows - r0 < step_rows ? c->e.rows - r0 : step_rows;
		D41_TRY(D41AttnChunk(c, r0, ch));
	}
	if (c->e.rows > 1u && s->cur_step->commit)
		DfRingStore(s, c->e.wkv, c->e.ring, DfPack3(1u, 0u, s->cur_step->commit), 0);
	if (c->coded)
		D41_TRY(DfOaGroupsMx(s, c->e.l, c->mc, c->e.rows, 1u));
	return D41OutputProject(s, c->e.l, c->e.index, c->e.rows);
}

static void DfFoldWhole(const D41AttnWholeCtx *c)
{
	D41ModelState *s = c->e.s;
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t rows = c->e.rows, tiled = rows >= 16u && D41_LOCAL_HEADS % 4u == 0u;
	if (rows == 1u) {
		D41WindowFoldClusterLaunchC(D41Grid3(D41K_WINDOW_PARTS, D41_LOCAL_HEADS, 1u),
			s->cur_stream, s->records_received, D41_LOCAL_HEADS, s->q_local, c->e.wkv, c->e.ring,
			step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, c->rstr, D41_WINDOW, c->e.qk_s, c->parents);
		return;
	}
	D41Grid g = DfGridXY(rows, tiled ? D41_LOCAL_HEADS / 4u : D41_LOCAL_HEADS);
	if (tiled)
		D41WindowFoldWholeTiled4LaunchC(g, s->cur_stream, s->records_received, D41_LOCAL_HEADS,
			s->q_local, c->e.wkv, c->e.ring, step->positions, s->row_lane, s->row_ordinal,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
			c->rstr, D41_WINDOW, c->e.qk_s, c->parents);
	else
		D41WindowFoldWholeLaunchC(g, s->cur_stream, s->records_received, D41_LOCAL_HEADS,
			s->q_local, c->e.wkv, c->e.ring, step->positions, s->row_lane, s->row_ordinal,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
			c->rstr, D41_WINDOW, c->e.qk_s, c->parents);
}

static SparkStatus D41AttnMain(const D41AttnWholeCtx *c)
{
	D41ModelState *s = c->e.s;
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t rows = c->e.rows;
	if (c->fused) {
		D41AttendReq rq = {
			c->e.kv_sl, D41_SLOT_BYTES, D41_HEAD_DIM, 1u, 1u, c->e.ratio > 0u, D41_INDEX_TOPK, D41_RING_ROWS,
			D41_HEAD_DIM - D41_ROPE, D41_GROUP_WIDTH / D41_HEAD_DIM, rows, rows, 0u, 1u,
			c->rstr, 0u, 0u, 0u, c->e.qk_s, s->latent_views[c->e.cache], s->q_local, c->e.wkv, c->e.ring,
			step->sequence_of_row, c->e.lb[0], c->e.lb[1], s->selected, step->positions, s->row_lane,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
			c->forks, c->offsets, c->parents, c->e.l->sink, c->e.freq, c->e.rsc, c->merged, c->mc
		};
		D41_GPU(DfAttendLaunch(&rq, s->cur_stream));
		return D41Launched();
	}
	if (c->e.ratio)
		D41_GPU(LmLatentShardAttendHeadsLaunchC(c->e.kv_sl, c->e.kv_b, D41_SLOT_BYTES, D41_HEAD_DIM, 0u,
			LmKvShardToAnyView(s->latent_views[c->e.cache]), s->q_local, c->q_stride,
			D41_LOCAL_HEADS, D41_LOCAL_HEADS, step->sequence_of_row, c->e.lb[0], c->e.lb[1],
			s->selected, D41_INDEX_TOPK, D41_INDEX_TOPK, c->e.qk_s, s->records_received,
			c->stride, D41_LOCAL_HEADS, 1u, rows, s->cur_stream, 0, 0, 4u, c->forks, c->offsets));
	else
		D41_GPU(D41InitRecords(s->records_received, c->stride, rows, D41_LOCAL_HEADS, 1u, s->cur_stream));
	DfFoldWhole(c);
	return D41Launched();
}

static SparkStatus D41AttnGroups(const D41AttnWholeCtx *c)
{
	D41ModelState *s = c->e.s;
	const D41Layer *l = c->e.l;
	uint32_t rows = c->e.rows;
	for (uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g) {
		if (DfMxOk(s, rows, D41_GROUP_WIDTH)) {
			D41_LM(D41MxQuantizeRows(s->attn_merged + (uint64_t)g * D41_GROUP_WIDTH, c->lw,
				s->mx.codes, s->mx.scales, rows, D41_GROUP_WIDTH, s->cur_stream));
			D41_LM(DfLinMxOa(s, &l->o_a[g], &s->mx, rows, g));
			continue;
		}
		D41_GPU(NormSkl2_lm_slice_columns_pdl_bf16x8(D41Blocks(D41_GROUP_WIDTH / 8u), rows,
			1u, 0u, 1u, s->cur_stream, s->attn_merged, s->group_input, c->lw,
			g * D41_GROUP_WIDTH, D41_GROUP_WIDTH, 0u));
		D41_LM(DfQdq(s, &l->o_a[g], s->group_input, s->wo_a_group, rows));
		D41_GPU(NormSkl2_lm_slice_columns_pdl_bf16x8(D41Blocks(D41_GROUP_ROWS / 8u), rows,
			1u, 0u, 1u, s->cur_stream, s->wo_a_group, s->wo_a_out + (uint64_t)g * D41_GROUP_ROWS,
			D41_GROUP_ROWS, 0u, D41_GROUP_ROWS, D41_WO_A_ROWS));
	}
	return D41OutputProject(s, l, c->e.index, rows);
}

static SparkStatus D41AttnFinish(const D41AttnWholeCtx *c)
{
	D41ModelState *s = c->e.s;
	const D41Layer *l = c->e.l;
	uint32_t rows = c->e.rows;
	uint32_t f_out = !c->fused && !s->own_rows && !s->dump;
	if (f_out && rows >= 1u && rows <= D41FusedOutputRows && !DfMxOk(s, rows, D41_GROUP_WIDTH)) {
		D41_TRY(D41OutputFused(&c->e, c->stride));
		return D41OutputProject(s, l, c->e.index, rows);
	}
	DfRingStore(s, c->e.wkv, c->e.ring, DfPack3(1u, 0u, s->cur_step->commit), 0);
	if (!c->fused)
		D41MergeSinkLaunchC(DfGridXY(rows, D41_LOCAL_HEADS), s->cur_stream, s->records_received,
			c->stride, 1u, D41_LOCAL_HEADS, l->sink, s->attn_merged);
	if (!c->coded)
		DfRope(s, s->attn_merged, DfDim(rows, D41_LOCAL_HEADS), DfRp(0u, 1u, c->e.ratio > 0u, 0u));
	D41_TRY(D41Launched());
	if (!c->coded)
		return D41AttnGroups(c);
	D41_TRY(DfOaGroupsMx(s, l, c->mc, rows, rows <= 16u));
	return D41OutputProject(s, l, c->e.index, rows);
}

#endif
