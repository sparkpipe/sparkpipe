#ifndef DSV41_FLASH_STAGE_ATTN_H
#define DSV41_FLASH_STAGE_ATTN_H

typedef struct DfAttnEnv {
	D41ModelState *s;
	const D41Layer *l;
	uint32_t index, rows, ratio, cache, kv_sl, kv_b, indexed, in_mx, q_mx;
	const float *freq;
	float qk_s;
	const D41Float2 *rsc;
	const uint32_t *lb[2];
	uint16_t *ring, *wkv;
} DfAttnEnv;

static inline SparkStatus DfAttnEnvInit(DfAttnEnv *e, D41ModelState *s, const D41Layer *l, uint32_t index)
{
	const SparkStageRunnerStep *step = s->cur_step;
	e->s = s;
	e->l = l;
	e->index = index;
	e->rows = step->rows;
	e->ratio = D41Ratio(index);
	e->cache = D41CacheIndex(index);
	e->freq = e->ratio ? s->compress_frequency : s->full_frequency;
	e->qk_s = 1.0f / sqrtf((float)D41_HEAD_DIM);
	e->rsc = e->ratio ? s->rope_sc_compress : s->rope_sc_full;
	e->lb[0] = e->ratio == 2u ? s->length_ratio2 : s->length_ratio1;
	e->lb[1] = e->ratio == 2u ? s->bound_ratio2 : s->bound_ratio1;
	e->kv_sl = e->cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS;
	e->kv_b = e->cache < 3u ? D41_RATIO2_PAGE_BYTES : D41_RATIO1_PAGE_BYTES;
	uint32_t skip_idx = !step->tree && !s->dump && s->step_reach <= e->ratio * D41_INDEX_TOPK;
	e->indexed = e->ratio && D41IndexSource(index) && !skip_idx;
	e->ring = (uint16_t *)s->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM;
	e->in_mx = s->mx_valid;
	e->q_mx = DfMxOk(s, e->rows, D41_QLORA);
	s->mx_valid = 0u;
	e->wkv = D41WindowDst(s, index, step);
	if (!e->wkv)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus DfQkvFront(const DfAttnEnv *e, const D41Fp8Linear *qb, uint32_t heads, uint32_t sk)
{
	D41ModelState *s = e->s;
	D41_LM(DfQaKva(s, e->l, s->xq, e->rows, e->in_mx));
	DfQkvNorm(s, e->l, (uint16_t *[2]){e->q_mx ? 0 : s->qrq, e->wkv},
		(uint8_t *[2]){e->q_mx ? s->mx.codes : 0, e->q_mx ? s->mx.scales : 0},
		DfDim(0u, e->rows | ((e->ratio > 0u) << 31)));
	D41_LM(DfQbIdx(s, qb, &e->l->idx_q_b, DfDim(e->rows, e->indexed | (e->q_mx << 1) | (sk << 2)), e->lb));
	DfRope(s, s->q_local, DfDim(e->rows, heads), DfRp(0u, 0u, e->ratio > 0u, 0u));
	D41_TRY(D41Launched());
	if (D41KvSource(e->index) && !s->compress_done)
		return D41Compress(s, e->l, e->index);
	return SPARK_STATUS_OK;
}

static inline uint32_t D41LandingClass(uint32_t cache)
{
	return cache < SPARK_DSV41_FLASH_STAGE_RATIO2_CACHES ? 0u : 1u;
}

static SparkStatus DfLandCache(const DfAttnEnv *e)
{
	D41ModelState *s = e->s;
	uint32_t land = D41LandingClass(e->cache);
	uint8_t *send = (uint8_t *)s->q_gathered;
	D41GatherPlanLaunch(s->cur_stream, s->gather_plan, s->base.slots, s->cur_step->sequence_of_row,
		land == 0u ? s->length_ratio2 : s->length_ratio1);
	D41_TRY(D41Launched());
	D41_GPU(LmKvShardGatherPackRangeLaunchC(s->latent_views[e->cache], s->gather_plan,
		s->gather_plan + s->base.slots, s->gather_plan + 2u * s->base.slots, 1u, 0u,
		s->landing_keys[land], s->landing_keys[land], send, e->kv_sl, e->kv_b, D41_SLOT_BYTES, s->cur_stream));
	return D41Round(s, ALL_GATHER, s->landing_rows[land], D41_HIDDEN, send, s->landing);
}

static SparkStatus DfLocalPartials(const DfAttnEnv *e)
{
	D41ModelState *s = e->s;
	uint32_t rows = e->rows, cache = e->cache, land = D41LandingClass(cache);
	uint64_t stride = D41DestinationStride(rows, D41_LOCAL_HEADS);
	D41_GPU(LmLatentShardSplitLaunch(s->latent_views[cache].shard, s->selected, D41_INDEX_TOPK,
		e->lb[1], s->split_selected, s->split_offsets, rows, s->cur_stream));
	for (uint32_t src = 0u; src < D41_TP; ++src) {
		LmKvShardGatherView view;
		SparkKvShard shard = s->latent_views[cache].shard;
		shard.rank = src;
		if (LmKvShardGatherViewInitC(&view, e->kv_sl, 1u, s->latent_views[cache].pages, shard,
				s->landing + (uint64_t)src * s->landing_stride[land],
				s->gather_plan + s->base.slots, s->gather_plan + 2u * s->base.slots) != 0 ||
			LmKvShardGatherViewWindow(&view, 0u, s->landing_keys[land]) != 0)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		D41_GPU(LmLatentShardAttendHeadsLaunchC(e->kv_sl, e->kv_b, D41_SLOT_BYTES, D41_HEAD_DIM, 0u,
			LmKvShardGatherToAnyView(view), s->q_local, (uint64_t)rows * D41_LOCAL_HEADS * D41_HEAD_DIM,
			D41_LOCAL_HEADS, D41_LOCAL_HEADS, s->cur_step->sequence_of_row, e->lb[0], e->lb[1], s->selected,
			D41_INDEX_TOPK, D41_INDEX_TOPK, e->qk_s, s->records_received + (uint64_t)src * stride,
			stride, D41_LOCAL_HEADS, 1u, rows, s->cur_stream, s->split_selected, s->split_offsets, 1u, 0, 0));
	}
	return D41Launched();
}

static SparkStatus DfPartials(const DfAttnEnv *e, uint64_t q_stride, uint32_t r_heads, uint32_t r_copies)
{
	D41ModelState *s = e->s;
	D41_GPU(LmLatentShardAttendHeadsLaunchC(e->kv_sl, e->kv_b, D41_SLOT_BYTES, D41_HEAD_DIM, 0u,
		LmKvShardToAnyView(s->latent_views[e->cache]), s->q_gathered, q_stride, D41_LOCAL_HEADS,
		D41_HEADS, s->cur_step->sequence_of_row, e->lb[0], e->lb[1], s->selected, D41_INDEX_TOPK,
		D41_INDEX_TOPK, e->qk_s, s->records_send, D41DestinationStride(e->rows, r_heads),
		r_heads, r_copies, e->rows, s->cur_stream, 0, 0, 4u,
		D41ForkPositions(s, s->cur_step, e->ratio), D41SlotOffsets(s, s->cur_step, e->ratio)));
	return D41Launched();
}

static SparkStatus D41OwnerOutputWeights(D41ModelState *s)
{
	uint64_t sl = (uint64_t)D41_HIDDEN * D41_WO_A_ROWS;
	uint64_t sls = (uint64_t)D41_HIDDEN * (D41_WO_A_ROWS / D41_FP8_BLOCK);
	for (uint32_t i = 0u; i < D41_LAYERS; ++i) {
		D41_TRY(D41Round(s, ALL_GATHER, D41_HIDDEN, D41_WO_A_ROWS / 2u,
			s->layers[i].o_b.weight, s->o_b_all + (uint64_t)i * D41_TP * sl));
		D41_TRY(D41Round(s, ALL_GATHER, D41_HIDDEN, D41_WO_A_ROWS / D41_FP8_BLOCK / 2u,
			s->layers[i].o_b.scale, s->o_b_all_scale + (uint64_t)i * D41_TP * sls));
	}
	s->o_b_ready = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus D41OutputToOwners(D41ModelState *s, uint32_t index, uint32_t rows)
{
	uint32_t own = s->own_rows, sms = s->cur_step->multiprocessors;
	uint64_t blk = (uint64_t)own * D41_OWNER_OUTPUT_ELEMENTS * 2u, cb = (uint64_t)own * D41_WO_A_ROWS;
	uint64_t sl = (uint64_t)D41_HIDDEN * D41_WO_A_ROWS, sls = sl / D41_FP8_BLOCK;
	uint8_t *send = (uint8_t *)s->moe_send;
	const uint8_t *recv = (const uint8_t *)s->moe_received;
	D41PadZeroBf16(s->wo_a_out + (uint64_t)rows * D41_WO_A_ROWS, s->own_pad, D41_WO_A_ROWS, s->cur_stream);
	for (uint32_t o = 0u; o < D41_TP; ++o)
		D41_LM(D41MxQuantize(s->wo_a_out + (uint64_t)o * cb, send + o * blk, send + o * blk + cb, cb, s->cur_stream));
	D41_TRY(D41Round(s, ALL_TO_ALL, own, D41_OWNER_OUTPUT_ELEMENTS, s->moe_send, s->moe_received));
	for (uint32_t src = 0u; src < D41_TP; ++src) {
		uint64_t at = (uint64_t)index * D41_TP + src;
		D41_LM(D41MxGemmDense(recv + src * blk, recv + src * blk + cb, s->o_b_all + at * sl,
			s->o_b_all_scale + at * sls, s->partial + (uint64_t)src * own * D41_HIDDEN,
			own, D41_WO_A_ROWS, D41_HIDDEN, 0u, 0u, sms, s->cur_stream));
	}
	D41SumGatheredLaunchC(DfGridX(D41Blocks((uint64_t)own * D41_HIDDEN / 8u)), s->cur_stream,
		s->partial, s->own_out, (uint64_t)own * D41_HIDDEN, D41_TP);
	s->owner_reduced = 1u;
	return D41Launched();
}

static inline uint32_t DfSg(uint32_t fr, uint32_t rk, uint32_t op, uint32_t md)
{
	return fr | (rk << 8) | (op << 16) | (md << 24);
}

static SparkStatus DfSpreadGather(D41ModelState *s, uint64_t rows_w, uint16_t *src,
	uint16_t *dst, uint32_t flags)
{
	uint32_t rows = DfHi(rows_w), width = DfLo(rows_w);
	uint32_t first_rank = flags & 0xffu, ranks = (flags >> 8) & 0xffu;
	uint32_t op = (flags >> 16) & 0xffu, mode = flags >> 24;
	uint32_t gr = s->base.max_rows < D41_OWN_ROWS_MIN ? s->base.max_rows : D41_OWN_ROWS_MIN;
	D41_TRY(D41Launched());
	if (rows == 1u && !mode && (ranks == D41_TP || op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER))
		return CudaStageRound(&s->base, s->cur_stream, op, 1u, width, src, dst);
	if (width % 8u != 0u || (uint64_t)rows * width > (uint64_t)gr * D41_HIDDEN)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	D41_TRY(CudaStageRound(&s->base, s->cur_stream, op, rows, width, src, s->moe_gathered));
	uint32_t bx = D41Blocks((uint64_t)ranks * width / 8u);
	if (mode == 1u)
		D41RankMajorMxLaunchC(DfGridXY(bx, rows), s->cur_stream, s->moe_gathered,
			s->mx.codes, s->mx.scales, rows, width, ranks, first_rank);
	else if (mode == 2u)
		D41RankMajorQdqLaunchC(DfGridXY(bx, rows), s->cur_stream, s->moe_gathered,
			dst, rows, width, ranks, first_rank);
	else
		D41_GPU(NormSkl2_lm_rank_major_rows_pdl_bf16x8(bx, rows, 1u, 0u, 1u, s->cur_stream,
			s->moe_gathered, dst, rows, width, ranks, first_rank));
	return D41Launched();
}

static SparkStatus DfSpreadOb(D41ModelState *s, const D41Fp8Linear *ob_p, uint32_t rows, uint32_t ob_md)
{
	uint32_t o_b_r = D41_HIDDEN / D41_TP, ag = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER;
	if (ob_md == 1u)
		D41_LM(DfLinMx(s, ob_p, &s->mx, s->wo_a_group, rows));
	else if (ob_md == 2u)
		D41_LM(DfLin(s, ob_p, s->wo_a_out, s->wo_a_group, rows));
	else
		D41_LM(DfQdq(s, ob_p, s->wo_a_out, s->wo_a_group, rows));
	s->owner_reduced = 1u;
	if (!s->dump)
		return DfHcRound(s, DfPack3(ag, 0u, rows > 1u),
			DfDim(rows, o_b_r), s->wo_a_group, rows > 1u ? s->moe_gathered : s->partial);
	return DfSpreadGather(s, DfDim(rows, o_b_r), s->wo_a_group, s->partial, DfSg(0u, D41_TP, ag, 0u));
}

static SparkStatus DfSpreadOut(const DfAttnEnv *e, uint32_t group, uint32_t o_a_f, uint32_t g_ranks)
{
	D41ModelState *s = e->s;
	uint32_t rows = e->rows, gh = D41_HEADS / D41_OGROUPS, width = D41_SPREAD_HEADS * D41_HEAD_DIM;
	uint32_t o_a_r = D41_WO_A_ROWS / D41_TP, o_b_r = D41_HIDDEN / D41_TP;
	uint32_t ag = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER;
	uint32_t oa_mx = DfMxOk(s, rows, D41_GROUP_WIDTH), ob_mx = DfMxOk(s, rows, D41_WO_A_ROWS);
	uint32_t ob_qdq = rows > 1u && !ob_mx, ob_md = ob_qdq ? 2u : 0u;
	if (ob_mx)
		ob_md = 1u;
	uint32_t g_op = g_ranks == 2u ? SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER : ag;
	uint16_t *gi = rows == 1u ? s->group_input + (uint64_t)group * gh * D41_HEAD_DIM : s->group_input;
	if (g_ranks == 1u)
		gi = s->attn_merged;
	D41Fp8Linear oa_p = D41RowsOf(&e->l->o_a[group], o_a_f, o_a_r);
	D41Fp8Linear ob_p = D41RowsOf(&e->l->o_b, s->base.tp_rank * o_b_r, o_b_r);
	if (g_ranks > 1u)
		D41_TRY(DfSpreadGather(s, DfDim(rows, width), s->attn_merged, s->group_input,
			DfSg(group * g_ranks, g_ranks, g_op, oa_mx ? 1u : 0u)));
	D41_LM(oa_mx && g_ranks > 1u ? DfLinMx(s, &oa_p, &s->mx, s->wo_a_group, rows) :
		DfLin(s, &oa_p, gi, s->wo_a_group, rows));
	D41_TRY(DfSpreadGather(s, DfDim(rows, o_a_r), s->wo_a_group, s->wo_a_out, DfSg(0u, D41_TP, ag, ob_md)));
	return DfSpreadOb(s, &ob_p, rows, ob_md);
}

static void DfFoldSpread(const DfAttnEnv *e, uint32_t hf, uint32_t oa_mx)
{
	D41ModelState *s = e->s;
	const SparkStageRunnerStep *step = s->cur_step;
	const uint32_t *parents = step->tree ? step->parent_rows : 0;
#if D41_SPREAD_HEADS == 4u
	if (e->rows <= 8u || s->row_invariant) {
		D41WindowFoldSpreadClusterLaunchC(DfGridXY(D41K_WINDOW_PARTS, e->rows), s->cur_stream,
			s->records_received, e->ratio > 0u, s->q_local, e->wkv, e->ring, step->positions, s->row_lane,
			s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
			s->recurrent_bytes / 2u, D41_RING_ROWS, D41_WINDOW, e->qk_s, e->l->sink + hf, e->rsc,
			s->attn_merged, !oa_mx, e->rows, step->commit, parents);
		return;
	}
#endif
	D41WindowFoldSpreadLaunchC(D41_SPREAD_HEADS, DfGridXY(e->rows, D41_SPREAD_HEADS / 2u), s->cur_stream,
		s->records_received, e->ratio > 0u, s->q_local, e->wkv, e->ring, step->positions, s->row_lane,
		s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
		s->recurrent_bytes / 2u, D41_RING_ROWS, D41_WINDOW, e->qk_s, e->l->sink + hf, e->rsc,
		s->attn_merged, !oa_mx, e->rows, step->commit, parents);
}

static SparkStatus D41AttentionSpread(D41ModelState *s, const D41Layer *l, uint32_t index)
{
	DfAttnEnv e;
	D41_TRY(DfAttnEnvInit(&e, s, l, index));
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t heads = D41_SPREAD_HEADS, hf = s->base.tp_rank * heads, width = heads * D41_HEAD_DIM;
	uint32_t gh = D41_HEADS / D41_OGROUPS, sk = (e.rows <= 64u && !s->dump) ? D41_INDEX_TOPK : 0u;
	D41Fp8Linear q_p = D41RowsOf(&l->q_b, hf * D41_HEAD_DIM, width);
	D41_TRY(DfQkvFront(&e, &q_p, heads, sk));
	if (e.indexed) {
		const uint32_t *slb[2];
		slb[0] = sk ? e.lb[0] : 0;
		slb[1] = sk ? e.lb[1] : 0;
		D41_TRY(D41IndexQuerySkip(s, l, DfDim(index, sk), 0, slb));
		D41_TRY(D41SelectWhole(s, e.kv_sl, index, e.lb));
	}
	if (e.ratio)
		D41_GPU(LmLatentShardAttendHeadsLaunchC(e.kv_sl, e.kv_b, D41_SLOT_BYTES, D41_HEAD_DIM, 0u,
			LmKvShardToAnyView(s->latent_views[e.cache]), s->q_local, (uint64_t)e.rows * width, heads,
			heads, step->sequence_of_row, e.lb[0], e.lb[1], s->selected, D41_INDEX_TOPK, D41_INDEX_TOPK,
			e.qk_s, s->records_received, D41DestinationStride(e.rows, heads), heads, 1u, e.rows,
			s->cur_stream, 0, 0, 4u, D41ForkPositions(s, step, e.ratio), D41SlotOffsets(s, step, e.ratio)));
	DfFoldSpread(&e, hf, DfMxOk(s, e.rows, D41_GROUP_WIDTH));
	D41_TRY(D41Launched());
	return DfSpreadOut(&e, hf / gh, (hf % gh) / heads * (D41_WO_A_ROWS / D41_TP), gh / heads);
}

static SparkStatus D41OutputFused(const DfAttnEnv *e, uint64_t stride)
{
	D41ModelState *s = e->s;
	const SparkStageRunnerStep *step = s->cur_step;
	D41FusedOutputArguments f = {s->records_received, stride, e->l->sink, step->positions, e->freq,
		s->group_input, e->wkv, e->ring, s->row_lane, s->row_ordinal, step->sequence_row_begin,
		step->recurrent_index, s->recurrent_bytes / 2u, step->commit};
	D41_LM(D41FusedOutputLaunch(&f, e->rows, s->cur_stream));
	for (uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g)
		D41_LM(DfSkinnyOa(s, &e->l->o_a[g], s->group_input + (uint64_t)g * e->rows * D41_GROUP_WIDTH,
			s->wo_a_out, DfDim(g, e->rows)));
	return D41Launched();
}

static SparkStatus DfOaGroupsMx(D41ModelState *s, const D41Layer *l, uint8_t *mc,
	uint32_t rows, uint32_t allow_batch)
{
	uint64_t cb = (uint64_t)rows * D41_GROUP_WIDTH;
	if (allow_batch && D41_LOCAL_GROUPS == 2u) {
		D41MxBatchDesc d = {0};
		uint32_t ok = 1u;
		for (uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g) {
			D41Mx gm = {mc + g * cb, mc + D41_LOCAL_GROUPS * cb + g * (cb / D41_FP8_BLOCK), s->mx.grid};
			if (!DfMxSmallOk(&gm, &l->o_a[g], s->wo_a_out, rows))
				ok = 0u;
			DfMxSet(&d, g, &gm, &l->o_a[g], s->wo_a_out);
			d.out_stride[g] = D41_WO_A_ROWS;
			d.out_col[g] = g * D41_GROUP_ROWS;
		}
		if (ok) {
			for (uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g)
				LmWeightPrefetchNote(s->cur_stream, l->o_a[g].weight, (uint64_t)D41_GROUP_ROWS * D41_GROUP_WIDTH);
			D41_LM(D41LaunchMxBatch(d, D41_LOCAL_GROUPS, rows, s->cur_stream));
			return SPARK_STATUS_OK;
		}
	}
	for (uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g) {
		D41Mx gm = {mc + g * cb, mc + D41_LOCAL_GROUPS * cb + g * (cb / D41_FP8_BLOCK), s->mx.grid};
		D41_LM(DfLinMxOa(s, &l->o_a[g], &gm, rows, g));
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41OutputProject(D41ModelState *s, const D41Layer *l, uint32_t index, uint32_t rows)
{
	if (s->own_rows && s->o_b_ready && DfMxOk(s, s->own_rows, D41_WO_A_ROWS))
		return D41OutputToOwners(s, index, rows);
	D41_LM(DfQdq(s, &l->o_b, s->wo_a_out, s->partial, rows));
	s->owner_reduced = D41_ROWS ? 1u : 0u;
	return D41Launched();
}

#include "dsv41_flash_stage_attn_helpers.h"

static SparkStatus D41AttentionWhole(D41ModelState *s, const D41Layer *l, uint32_t index)
{
	D41AttnWholeCtx c = {0};
	D41_TRY(D41AttnInit(&c, s, l, index));
	D41_TRY(D41AttnQkv(&c));
	D41_TRY(D41AttnQb(&c));
	D41_TRY(D41AttnRope(&c));
	D41_TRY(D41AttnSetup(&c));
	if (c.sp_ok)
		return D41AttnSplit(&c);
	D41_TRY(D41AttnMain(&c));
	return D41AttnFinish(&c);
}

static SparkStatus DfRowsIndex(const DfAttnEnv *e, const uint8_t *qc, const uint8_t *qs)
{
	D41ModelState *s = e->s;
	uint32_t own = s->own_rows, first = s->own_first, iw = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	D41_LM(D41MxGemmDense(qc, qs, e->l->idx_q_b.weight, e->l->idx_q_b.scale, s->idx_pack_local,
		own, D41_QLORA, iw, 0u, 0u, s->cur_step->multiprocessors, s->cur_stream));
	const uint16_t *xin = s->x_complete ? s->x + (uint64_t)first * D41_HIDDEN : s->own_x;
	D41_LM(DfProjBf16(s, e->l->idx_wp, xin, s->idx_w_full, DfPio(0u, own, D41_HIDDEN, D41_LOCAL_INDEX_HEADS)));
	DfRope(s, s->idx_pack_local, DfDim(own, D41_LOCAL_INDEX_HEADS), DfRp(1u, 0u, 1u, first));
	D41_GPU(DfQuantNibble(s->cur_stream, s->idx_pack_local, (uint64_t)own * (iw / 32u)));
	float sc = (float)(1.0 / sqrt((double)D41_INDEX_DIM) / sqrt((double)D41_INDEX_HEADS));
	D41_GPU(NormSkl2_lm_scale_elements_bf16_pdl(
		D41Blocks(((uint64_t)own * D41_LOCAL_INDEX_HEADS + 7u) >> 3u), 1u, 1u, 0u, 1u,
		s->cur_stream, s->idx_w_full, (uint64_t)own * D41_LOCAL_INDEX_HEADS, sc));
	if (!D41_ROWS)
		D41IndexPackLaunchC(DfGridX(own), s->cur_stream, s->idx_pack_local, s->idx_w_full,
			s->q_gathered, iw, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	D41_TRY(D41Launched());
	return D41SelectWhole(s, e->kv_sl, e->index, e->lb);
}

static SparkStatus DfRowsOut(const DfAttnEnv *e, const uint8_t *codes, uint64_t pc, uint64_t pb)
{
	D41ModelState *s = e->s;
	uint32_t own = s->own_rows, sms = s->cur_step->multiprocessors;
	const uint8_t *gc[D41_LOCAL_GROUPS], *gs[D41_LOCAL_GROUPS], *gw[D41_LOCAL_GROUPS], *gws[D41_LOCAL_GROUPS];
	uint32_t gcol[D41_LOCAL_GROUPS];
	for (uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g) {
		const uint8_t *po = codes + (uint64_t)(g / 2u) * pb;
		uint64_t sub = g % 2u;
		gc[g] = po + sub * own * D41_GROUP_WIDTH;
		gs[g] = po + pc + sub * own * (D41_GROUP_WIDTH / D41_FP8_BLOCK);
		gw[g] = e->l->o_a[g].weight;
		gws[g] = e->l->o_a[g].scale;
		gcol[g] = g * D41_GROUP_ROWS;
	}
	D41_LM(D41MxGemmGrouped(gc, gs, gw, gws, gcol, D41_LOCAL_GROUPS, s->wo_a_out,
		own, D41_GROUP_WIDTH, D41_GROUP_ROWS, D41_WO_A_ROWS, sms, s->cur_stream));
	D41_LM(D41MxQuantize(s->wo_a_out, s->mx.codes, s->mx.scales, (uint64_t)own * D41_WO_A_ROWS, s->cur_stream));
	D41_LM(D41MxGemmDense(s->mx.codes, s->mx.scales, e->l->o_b.weight, e->l->o_b.scale, s->own_out,
		own, D41_WO_A_ROWS, D41_HIDDEN, 0u, 0u, sms, s->cur_stream));
	s->owner_reduced = 1u;
	return D41Launched();
}

static SparkStatus DfRowsQkv(const DfAttnEnv *e, uint8_t *qc, uint8_t *qs)
{
	D41ModelState *s = e->s;
	const D41Layer *l = e->l;
	uint32_t own = s->own_rows, first = s->own_first, parts = D41_HEADS / D41A_QUERIES;
	uint32_t eneed = (D41_WINDOW + s->own_pad + 7u) / 8u * 8u, edge = own < eneed ? own : eneed;
	uint32_t pw = D41A_QUERIES * D41_HEAD_DIM, sms = s->cur_step->multiprocessors;
	uint16_t *okv = s->own_q + (uint64_t)own * D41_QLORA;
	const D41Fp8Linear *ab[2] = {&l->q_a, &l->kv_a};
	uint16_t *dst[2] = {s->q_latent, s->kv};
	D41_LM(e->in_mx ? DfPairMxPlain(s, ab, &s->mx, dst, own) : DfPair(s, ab, s->own_out, dst, own));
	DfQkvNorm(s, l, (uint16_t *[2]){0, okv}, (uint8_t *[2]){qc, qs},
		DfDim(first, own | ((e->ratio > 0u) << 31)));
	D41_TRY(D41Round(s, ALL_GATHER, edge, D41_HEAD_DIM, okv + (uint64_t)(own - edge) * D41_HEAD_DIM, s->window_edges));
	D41WindowAssembleLaunchC(DfGridX(own + D41_TP * edge), s->cur_stream, okv,
		s->window_edges, s->window_kv, own, edge, first);
	for (uint32_t p = 0u; p < parts; ++p) {
		uint16_t *q = s->q_local + (uint64_t)p * own * pw;
		D41_LM(D41MxGemmDense(qc, qs, l->q_b.weight + (uint64_t)p * pw * D41_QLORA,
			l->q_b.scale + (uint64_t)p * pw * (D41_QLORA / D41_FP8_BLOCK), q,
			own, D41_QLORA, pw, 0u, 0u, sms, s->cur_stream));
		DfRope(s, q, DfDim(own, D41A_QUERIES), DfRp(0u, 0u, e->ratio > 0u, first));
	}
	return D41Launched();
}

static SparkStatus DfRowsAttend(const DfAttnEnv *e, uint8_t *codes, uint64_t pb)
{
	D41ModelState *s = e->s;
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t own = s->own_rows, first = s->own_first, parts = D41_HEADS / D41A_QUERIES;
	uint32_t live = DfRoutedRows(first, own, e->rows), pw = D41A_QUERIES * D41_HEAD_DIM;
	uint32_t small = live <= 12u && parts > 1u, at = small ? 1u : D41_ATTEND_TILES;
	uint32_t ap = parts == D41_ATTEND_TILES * 2u ? 2u : 1u;
	if (small)
		ap = parts;
	for (uint32_t p = 0u; p < parts; p += at * ap) {
		D41AttendReq rq = {
			e->kv_sl, D41_SLOT_BYTES, D41_HEAD_DIM, at, 1u, e->ratio > 0u, D41_INDEX_TOPK, D41_RING_ROWS,
			D41_HEAD_DIM - D41_ROPE, D41_GROUP_WIDTH / D41_HEAD_DIM, own, live, first, ap,
			s->recurrent_bytes / 2u, (uint64_t)own * pw, 0u, pb, e->qk_s, s->latent_views[e->cache],
			s->q_local + (uint64_t)p * own * pw, s->window_kv, e->ring, step->sequence_of_row + first,
			e->lb[0], e->lb[1] + first, s->own_selected, step->positions, s->row_lane + first,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
			0, 0, 0, e->l->sink + p * D41A_QUERIES, e->freq, e->rsc, 0, codes + (uint64_t)p * pb
		};
		D41_GPU(DfAttendLaunch(&rq, s->cur_stream));
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttentionRows(D41ModelState *s, const D41Layer *l, uint32_t index)
{
	DfAttnEnv e;
	D41_TRY(DfAttnEnvInit(&e, s, l, index));
	uint64_t pc = 2u * (uint64_t)s->own_rows * D41_GROUP_WIDTH, pb = pc + pc / D41_FP8_BLOCK;
	uint8_t *qc = (uint8_t *)s->moe_send, *qs = qc + (uint64_t)s->own_rows * D41_QLORA;
	uint8_t *codes = (uint8_t *)s->attn_merged;
	D41_TRY(DfRowsQkv(&e, qc, qs));
	if (D41KvSource(index) && !s->compress_done)
		D41_TRY(D41Compress(s, l, index));
	if (e.ratio && D41IndexSource(index))
		D41_TRY(DfRowsIndex(&e, qc, qs));
	D41_TRY(DfRowsAttend(&e, codes, pb));
	DfRingStore(s, s->window_kv, e.ring, DfPack3(1u, 0u, s->cur_step->commit), 0);
	return DfRowsOut(&e, codes, pc, pb);
}

static SparkStatus D41AttentionSplit(D41ModelState *s, const D41Layer *l, uint32_t index)
{
	uint32_t own = D41AttentionSplitOwn(s, s->cur_step), rows = s->cur_step->rows, first = s->base.tp_rank * own;
	uint32_t live = DfRoutedRows(first, own, rows);
	if (live)
		D41_GPU(SparkGpuMemcpyAsync(s->own_out, s->xq + (uint64_t)first * D41_HIDDEN,
			(uint64_t)live * D41_HIDDEN * sizeof(*s->own_out),
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, s->cur_stream));
	s->own_rows = own;
	s->own_first = first;
	s->own_pad = own * D41_TP - rows;
	SparkStatus st = D41AttentionRows(s, l, index);
	if (st == SPARK_STATUS_OK)
		st = CudaStageRound(&s->base, s->cur_stream,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, s->own_out, s->partial);
	s->own_rows = 0u;
	s->own_first = 0u;
	s->own_pad = 0u;
	s->owner_reduced = 1u;
	return st;
}

static SparkStatus DfShardedFold(const DfAttnEnv *e, uint32_t local, uint32_t rh, uint32_t rc, uint64_t q_stride)
{
	D41ModelState *s = e->s;
	const SparkStageRunnerStep *step = s->cur_step;
	uint64_t d_stride = D41DestinationStride(e->rows, rh), lw = D41_LOCAL_HEADS * D41_HEAD_DIM;
	if (e->ratio) {
		D41_TRY(local ? DfLocalPartials(e) : DfPartials(e, q_stride, rh, rc));
	} else {
		D41_GPU(D41InitRecords(local ? s->records_received : s->records_send,
			d_stride, e->rows, rh, D41_TP, s->cur_stream));
		D41_TRY(D41Launched());
	}
	if (local) {
		for (uint32_t src = 0u; src < D41_TP; ++src)
			D41WindowFoldLaunchC(DfGridXY(e->rows, D41_LOCAL_HEADS), s->cur_stream,
				s->records_received + (uint64_t)src * d_stride, d_stride, D41_LOCAL_HEADS, s->q_local,
				(uint64_t)e->rows * lw, e->wkv,
				s->ring_landing + (uint64_t)src * D41_RING_LANDING_ROWS * D41_HIDDEN +
					(uint64_t)e->index * D41_RING_ELEMENTS,
				step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin,
				step->sequence_row_indices, step->recurrent_index, 0u, D41_RING_ROWS, D41_WINDOW,
				D41_TP, src, e->qk_s, D41_LOCAL_HEADS, 1u, 0);
	} else {
		D41WindowFoldLaunchC(DfGridXY(e->rows, D41_HEADS), s->cur_stream, s->records_send, d_stride,
			D41_LOCAL_HEADS, s->q_gathered, q_stride, e->wkv, e->ring, step->positions, s->row_lane,
			s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices,
			step->recurrent_index, s->recurrent_bytes / 2u, D41_RING_ROWS, D41_WINDOW,
			D41_TP, s->base.tp_rank, e->qk_s, rh, rc, step->tree ? step->parent_rows : 0);
	}
	D41_TRY(D41Launched());
	DfRingStore(s, e->wkv, e->ring, DfPack3(D41_TP, s->base.tp_rank, step->commit), 0);
	if (!local)
		return D41Round(s, ALL_TO_ALL, rc * e->rows, D41_RECORD_ROW_ELEMENTS, s->records_send, s->records_received);
	return D41Launched();
}

static SparkStatus DfShardedOut(const DfAttnEnv *e, uint32_t pair, uint32_t rh, uint32_t lw)
{
	D41ModelState *s = e->s;
	uint16_t *merged = pair ? s->group_input : s->attn_merged;
	D41MergeSinkLaunchC(DfGridXY(e->rows, rh), s->cur_stream, s->records_received,
		D41DestinationStride(e->rows, rh), D41_TP, rh, pair ? e->l->group_sink : e->l->sink, merged);
	DfRope(s, merged, DfDim(e->rows, rh), DfRp(0u, 1u, e->ratio > 0u, 0u));
	D41_TRY(D41Launched());
	uint32_t oa_mx = !pair && DfMxOk(s, e->rows, 2u * lw);
	if (!pair) {
		D41_TRY(D41Round(s, PAIR_GATHER, e->rows, lw, s->attn_merged, s->attn_gathered));
		uint32_t bx = D41Blocks((2u * lw) / 8u), r0 = (s->base.tp_rank / 2u) * 2u;
		if (oa_mx)
			D41RankMajorMxLaunchC(DfGridXY(bx, e->rows), s->cur_stream, s->attn_gathered,
				s->mx.codes, s->mx.scales, e->rows, lw, 2u, r0);
		else
			D41_GPU(NormSkl2_lm_rank_major_rows_pdl_bf16x8(bx, e->rows, 1u, 0u, 1u, s->cur_stream,
				s->attn_gathered, s->group_input, e->rows, lw, 2u, r0));
		D41_TRY(D41Launched());
	}
	D41_LM(oa_mx ? DfLinMx(s, &e->l->o_a[0], &s->mx, s->wo_a_out, e->rows) :
		DfQdq(s, &e->l->o_a[0], s->group_input, s->wo_a_out, e->rows));
	D41_LM(DfQdq(s, &e->l->o_b, s->wo_a_out, s->partial, e->rows));
	return D41Launched();
}

static SparkStatus DfAttentionWholeDispatch(D41ModelState *s, const D41Layer *l, uint32_t index)
{
	if (D41AttentionSplitOwn(s, s->cur_step))
		return D41AttentionSplit(s, l, index);
	if (D41_SPREAD && s->cur_step->rows >= 1u && s->cur_step->rows <= D41_SPREAD_ROWS)
		if (!s->own_rows && !s->dump)
			return D41AttentionSpread(s, l, index);
	return D41RowsAttention(s) ? D41AttentionRows(s, l, index) : D41AttentionWhole(s, l, index);
}

static SparkStatus DfShardedSelect(const DfAttnEnv *e, uint32_t local, uint32_t lw, uint64_t q_stride)
{
	D41ModelState *s = e->s;
	uint32_t gw = lw + (e->indexed ? D41_INDEX_PACK : 0u);
	if (local && D41KvSource(e->index))
		D41_TRY(DfLandCache(e));
	if (e->indexed) {
		const uint32_t *nlb[2] = {0, 0};
		D41_TRY(D41IndexQuerySkip(s, e->l, DfDim(e->index, 0u), s->q_local + (uint64_t)e->rows * lw, nlb));
	}
	if (!local)
		D41_TRY(D41Round(s, ALL_GATHER, e->rows, gw, s->q_local, s->q_gathered));
	else if (e->indexed)
		D41_TRY(D41Round(s, ALL_GATHER, e->rows, D41_INDEX_PACK,
			s->q_local + (uint64_t)e->rows * lw, s->q_gathered));
	if (!e->indexed)
		return D41Launched();
	const uint16_t *pk = local ? s->q_gathered : s->q_gathered + (uint64_t)e->rows * lw;
	uint64_t rs = local ? (uint64_t)e->rows * D41_INDEX_PACK : q_stride;
	return D41SelectShard(s, DfDim(e->kv_sl, e->index), e->lb, pk, rs);
}

static SparkStatus D41Attention(D41ModelState *s, const D41Layer *l, uint32_t index)
{
	if (D41_WHOLE)
		return DfAttentionWholeDispatch(s, l, index);
	DfAttnEnv e;
	D41_TRY(DfAttnEnvInit(&e, s, l, index));
	uint32_t pair = e.rows <= D41_PAIR_RECORD_CHOSEN_ROWS && 2u * e.rows <= s->base.max_rows;
	uint32_t local = (index < D41_CANDIDATE_SOURCE ? s->local_attention : s->local_upper) != 0u;
	uint32_t rh = D41_LOCAL_HEADS, rc = pair ? 2u : 1u;
	if (pair)
		rh = 2u * D41_LOCAL_HEADS;
	uint32_t lw = D41_LOCAL_HEADS * D41_HEAD_DIM;
	uint64_t q_stride = (uint64_t)e.rows * (lw + (e.indexed ? D41_INDEX_PACK : 0u));
	D41_TRY(DfQkvFront(&e, &l->q_b, D41_LOCAL_HEADS, 0u));
	D41_TRY(DfShardedSelect(&e, local, lw, q_stride));
	D41_TRY(DfShardedFold(&e, local, rh, rc, q_stride));
	return DfShardedOut(&e, pair, rh, lw);
}

#endif
