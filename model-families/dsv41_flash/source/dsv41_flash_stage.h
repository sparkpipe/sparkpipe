#ifndef DSV41_FLASH_STAGE_H
#define DSV41_FLASH_STAGE_H

#include "dsv41_flash_stage_types.h"

static inline SparkGpuError DfSyncCopy(void *dst, const void *src, size_t b, SparkGpuCopyKind k)
{
	return SparkGpuMemcpy(dst, src, b, k);
}

static inline SparkGpuError DfHostAlloc(void **host, size_t b, uint32_t flags)
{
	return SparkGpuHostAlloc(host, b, flags);
}

static inline SparkStatus DfHostMap(void **host, void **dev, uint64_t b)
{
	if (DfHostAlloc(host, (size_t)b,
		SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(*host, 0, (size_t)b);
	if (SparkGpuHostGetDevicePointer(dev, *host, 0u) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DfHostLaunch(SparkGpuStream st, SparkGpuHostFunction fn, D41EngramCall *c)
{
	D41_GPU(SparkGpuLaunchHostFunc(st, fn, c));
	return SPARK_STATUS_OK;
}

#include "dsv41_flash_stage_linear.h"
#include "dsv41_flash_stage_engram.h"
#include "dsv41_flash_stage_attn.h"
#include "dsv41_flash_stage_moe.h"
#include "dsv41_flash_stage_ffn.h"
#include "dsv41_flash_stage_plan.h"
#include "dsv41_flash_stage_bind.h"

static inline uint32_t DfDumpChunk(FILE *f, const void *buf, size_t elem, size_t cnt)
{
	return f != 0 && (!cnt || (buf != 0 && fwrite(buf, elem, cnt, f) == cnt));
}

static inline SparkStatus DfDumpFlush(FILE *f, uint32_t ok)
{
	if (!ok || !f || fflush(f) != 0 || ferror(f) != 0)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus D41DumpRows(D41ModelState *s, uint64_t layer_kind, const uint16_t *rows_bf16, uint64_t rows_w)
{
	uint32_t rows = DfHi(rows_w), width = DfLo(rows_w);
	uint32_t h[5] = {0x58344c44u, DfHi(layer_kind), rows, DfLo(layer_kind), width};
	if (!s->dump)
		return SPARK_STATUS_OK;
	if (SparkGpuStreamSynchronize(s->cur_stream) != SPARK_GPU_SUCCESS ||
		DfSyncCopy(s->dump_streams, rows_bf16, (size_t)rows * width * sizeof(*rows_bf16),
			SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return DfDumpFlush(s->dump, DfDumpChunk(s->dump, h, sizeof(h), 1u) &&
		DfDumpChunk(s->dump, s->dump_streams, sizeof(*s->dump_streams), (size_t)rows * width));
}

static SparkStatus D41DumpStep(D41ModelState *s)
{
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t h[3] = {0x53344c44u, step->rows, step->sequences};
	uint64_t words = 3u * (uint64_t)step->rows + 2u * step->sequences + 1u;
	uint32_t *host = s->dump_step_host, *cur = host;
	if (!host || SparkGpuStreamSynchronize(s->cur_stream) != SPARK_GPU_SUCCESS)
		return SPARK_STATUS_IO_ERROR;
	const void *srcs[5] = {step->positions, step->sequence_of_row, step->sequence_row_indices,
		step->sequence_row_begin, step->recurrent_index};
	uint32_t cnts[5] = {step->rows, step->rows, step->rows, step->sequences + 1u, step->sequences};
	for (uint32_t i = 0u; i < 5u; ++i) {
		if (DfSyncCopy(cur, srcs[i], (size_t)cnts[i] * sizeof(*cur),
				SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS)
			return SPARK_STATUS_IO_ERROR;
		cur += cnts[i];
	}
	return DfDumpFlush(s->dump, DfDumpChunk(s->dump, h, sizeof(h), 1u) &&
		DfDumpChunk(s->dump, host, sizeof(*host), (size_t)words));
}

static uint32_t DfCollapseMx(const D41ModelState *s, const SparkStageRunnerStep *step, D41Part p)
{
	uint32_t rows = step->rows, own = s->own_rows, n = own ? own : rows, ffn = p == D41_FFN_PART;
	if (s->dump || (ffn && own))
		return 0u;
	uint32_t ok = ffn ? rows > D41_SKINNY_EXPERT_ROWS : (own || !D41AttentionSplitOwn(s, step));
	return ok && DfMxOk(s, n, D41_HIDDEN);
}

static void DfHyperTargets(D41ModelState *s, D41Part part, uint16_t **xqo, uint8_t *mc_ms[2])
{
	uint32_t own = s->own_rows, ffn = part == D41_FFN_PART;
	*xqo = 0;
	mc_ms[0] = 0;
	mc_ms[1] = 0;
	if (ffn && own) {
		mc_ms[0] = D41Exchanges(s) ? (uint8_t *)s->attn_merged : (uint8_t *)s->moe_send;
		mc_ms[1] = mc_ms[0] + (uint64_t)own * D41_HIDDEN;
		s->mix_collapsed = 2u;
		s->mx_valid = 0u;
	} else if (DfCollapseMx(s, s->cur_step, part)) {
		mc_ms[0] = s->mx.codes;
		mc_ms[1] = s->mx.scales;
		s->mix_collapsed = 1u;
		s->mx_valid = 1u;
	} else {
		*xqo = own ? s->own_out : s->xq;
		s->mix_collapsed = 1u;
		s->mx_valid = 0u;
	}
}

typedef struct DfHyperIo {
	const float *fn, *sc, *bs;
	float *pre, *post, *comb;
} DfHyperIo;

static void DfHyperBindIo(D41ModelState *s, const D41Layer *l, D41Part part, DfHyperIo *io)
{
	uint64_t f = s->own_first;
	if (part == D41_FFN_PART) {
		*io = (DfHyperIo){l->hc_ffn_fn, l->hc_ffn_scale, l->hc_ffn_base,
			s->pre_head + f * D41K_HC, s->post_ffn + f * D41K_HC, s->comb_ffn + f * 16u};
	} else {
		*io = (DfHyperIo){l->hc_attn_fn, l->hc_attn_scale, l->hc_attn_base,
			s->pre_attn + f * D41K_HC, s->post_attn + f * D41K_HC, s->comb_attn + f * 16u};
	}
}

static SparkStatus DfHyperFused(D41ModelState *s, uint32_t index, D41Part part, uint32_t rows, const DfHyperIo *io)
{
	const D41Layer *l = &s->layers[index];
	uint64_t first = s->own_first;
	const uint16_t *streams = s->streams + first * D41K_HC * D41_HIDDEN;
	const float *cpre = D41CollapsePre(s, index, part) + first * D41K_HC;
	const uint16_t *nw = part == D41_FFN_PART ? l->ffn_norm : l->attn_norm;
	uint16_t *xo = s->own_rows ? s->own_x : s->x, *xqo = 0;
	uint8_t *ms[2];
	DfHyperTargets(s, part, &xqo, ms);
	LmWeightPrefetchNote(s->cur_stream, io->fn,
		(uint64_t)LM_HC_SINKHORN_MIX(D41K_HC) * D41K_HC * D41_HIDDEN * 4u);
	if (rows <= 64u) {
		uint32_t mr = rows <= 8u ? 8u : 16u;
		if (rows <= 4u)
			mr = rows == 1u ? 1u : 4u;
		uint32_t gx = (mr == 16u ? (rows + 15u) / 16u : 1u) * 40u + rows;
		D41HcMixNormKSplitLaunchC(mr, DfGridX(gx), s->cur_stream, streams, io->fn, io->sc, io->bs,
			s->mixes, io->pre, io->post, io->comb, s->mix_counters, cpre, nw, xo, xqo,
			ms[0], ms[1], rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, 40u);
	} else {
		D41HcMixNormStagedLaunchC(16u, DfGridX(((rows + 15u) / 16u) * 8u + rows), s->cur_stream,
			streams, io->fn, io->sc, io->bs, s->mixes, io->pre, io->post, io->comb,
			s->mix_counters, cpre, nw, xo, xqo, ms[0], ms[1], rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS);
	}
	return D41Launched();
}

static SparkStatus D41StageHyperMix(void *m, void *fv, uint32_t index, D41Part part)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)fv;
	DfSyncFrame(s, f);
	uint32_t rows = s->own_rows ? s->own_rows : f->current->rows;
	DfHyperIo io;
	DfHyperBindIo(s, &s->layers[index], part, &io);
	if (s->dump || !rows || rows > 256u) {
		D41_LM(LmHcSinkhornMixes4C(s->streams + s->own_first * D41K_HC * D41_HIDDEN,
			io.fn, io.sc, io.bs, s->mixes, io.pre, io.post, io.comb,
			rows, D41_HIDDEN, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, f->stream));
		return D41Launched();
	}
	return DfHyperFused(s, index, part, rows, &io);
}

static uint32_t DfCollapseLaunch(D41ModelState *s, const D41Layer *l, uint32_t index, D41Part part)
{
	if (s->mix_collapsed) {
		uint32_t pc = s->mix_collapsed == 2u;
		s->mix_collapsed = 0u;
		return pc;
	}
	uint32_t own = s->own_rows, n = own ? own : s->cur_step->rows, ffn = part == D41_FFN_PART, pc = 0u;
	uint64_t first = s->own_first;
	uint16_t *qdst = own ? s->own_out : s->xq;
	uint8_t *mc = 0, *ms = 0;
	s->mx_valid = 0u;
	if (!s->dump && ffn && own) {
		mc = D41Exchanges(s) ? (uint8_t *)s->attn_merged : (uint8_t *)s->moe_send;
		ms = mc + (uint64_t)own * D41_HIDDEN;
		pc = 1u;
	} else if (!s->dump && DfCollapseMx(s, s->cur_step, part)) {
		mc = s->mx.codes;
		ms = s->mx.scales;
		s->mx_valid = 1u;
	}
	D41RmsNormQdqLaunchC(DfGridXY(n, DfNormParts(n, D41_HIDDEN)), (D41_HIDDEN + 8u) * 4u, s->cur_stream,
		0, s->streams + first * D41K_HC * D41_HIDDEN, D41CollapsePre(s, index, part) + first * D41K_HC,
		ffn ? l->ffn_norm : l->attn_norm, own ? s->own_x : s->x, mc ? 0 : qdst,
		D41_HIDDEN, D41_EPS, mc, ms);
	return pc;
}

static SparkStatus D41StageCollapseNorm(void *m, void *fv, uint32_t index, D41Part part)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)fv;
	DfSyncFrame(s, f);
	const D41Layer *l = &s->layers[index];
	uint32_t rows = f->current->rows, own = s->own_rows, ffn = part == D41_FFN_PART;
	uint32_t pre_coded = DfCollapseLaunch(s, l, index, part);
	uint32_t kv_need = D41KvSource(index) && !s->compress_done;
	uint32_t ix_need = D41Ratio(index) > 0u && D41IndexSource(index), need_x = kv_need || ix_need;
	uint32_t gx = own && !ffn && !D41RowsAttention(s) && need_x;
	if (!ffn)
		s->x_complete = !own || gx;
	if (own && (ffn || gx)) {
		D41_TRY(D41Launched());
		if (ffn)
			D41_TRY(D41Exchanges(s) ? D41FfnExchange(s, l, pre_coded) : D41FfnGather(s, l, pre_coded));
		else
			D41_TRY(CudaStageRound(&s->base, f->stream,
				SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, s->own_x, s->x));
	}
	if (index >= 2u)
		return SPARK_STATUS_OK;
	return D41DumpRows(s, DfDim(index, ffn ? 4u : 3u),
		(ffn && own) ? s->xq : s->x, DfDim(rows, D41_HIDDEN));
}

static SparkStatus D41StageAttention(void *m, void *fv, uint32_t i)
{
	D41ModelState *s = (D41ModelState *)m;
	DfSyncFrame(s, (const D41Frame *)fv);
	return D41Attention(s, &s->layers[i], i);
}

static SparkStatus DfAttnReduce(void *m, void *fv, uint32_t i)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)fv;
	DfSyncFrame(s, f);
	uint32_t rows = f->current->rows;
	if (s->owner_reduced) {
		s->owner_reduced = 0u;
		return SPARK_STATUS_OK;
	}
	D41PadZeroBf16(s->partial + (uint64_t)rows * D41_HIDDEN, s->own_pad, D41_HIDDEN, f->stream);
	SparkStatus st = s->own_rows ?
		D41Round(s, REDUCE_SCATTER_SUM_BF16, s->own_rows * D41_TP, 0u, s->partial, s->own_out) :
		DfHcRound(s, DfPack3(SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, 0u, 0u),
			DfDim(rows, 0u), s->partial, s->partial);
	return (st == SPARK_STATUS_OK && i < 2u) ?
		D41DumpRows(s, DfDim(i, 1u), s->partial, DfDim(rows, D41_HIDDEN)) : st;
}

static SparkStatus D41StageHyperPost(void *m, void *fv, D41Part part)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)fv;
	DfSyncFrame(s, f);
	uint32_t ffn = part == D41_FFN_PART, own = s->own_rows, rows = own ? own : f->current->rows;
	uint32_t mode = s->post_mode;
	uint64_t first = s->own_first;
	const float *pp = (ffn ? s->post_ffn : s->post_attn) + first * D41K_HC;
	const float *cp = (ffn ? s->comb_ffn : s->comb_attn) + first * D41K_HC * D41K_HC;
	uint16_t *st = s->streams + first * D41K_HC * D41_HIDDEN;
	s->post_mode = 0u;
	if (mode == 4u)
		return SPARK_STATUS_OK;
	if (mode >= 1u && mode <= 3u) {
		D41_GPU(D41HcPostFusedLaunchC(mode, DfGridXY(D41Blocks(D41_HIDDEN / 8u), rows), f->stream,
			s->moe_gathered, pp, cp, st, rows, D41_HIDDEN, D41_TP, mode == 1u ? D41_HIDDEN / D41_TP : 0u));
		return D41Launched();
	}
	D41_GPU(LmHcPostF32SourceMajor4C(1u, rows, f->stream, own ? s->own_out : s->partial, pp, cp, st, D41_HIDDEN));
	return D41Launched();
}

static SparkStatus D41StageMoe(void *m, void *fv, uint32_t i)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)fv;
	DfSyncFrame(s, f);
	uint32_t rows = f->current->rows;
	D41_TRY(D41Moe(s, &s->layers[i]));
	if (!D41_SHARED_ROUTED && i < 2u)
		D41_TRY(D41DumpRows(s, DfDim(i, 5u), s->shared_out, DfDim(rows, D41_HIDDEN)));
	return i < 2u ? D41DumpRows(s, DfDim(i, 2u), s->partial, DfDim(rows, D41_HIDDEN)) : SPARK_STATUS_OK;
}

static SparkStatus D41StageTap(void *m, void *fv, uint32_t i)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)fv;
	DfSyncFrame(s, f);
	if (!s->taps || s->tap_output[i] < 0)
		return SPARK_STATUS_OK;
	uint32_t rows = f->current->rows, own = s->own_rows;
	uint32_t gx = (D41_HIDDEN + D41_THREADS - 1u) / D41_THREADS, gy = own ? own : rows;
	uint64_t off = (uint64_t)(f->wave_first + f->shifted) * s->tap_stride +
		(uint64_t)s->tap_output[i] * D41_HIDDEN;
	if (!own) {
		if (s->tap_slab)
			D41_GPU(NormSkl2_lm_stream_mean_rows_pdl(gx, gy, 1u, 0u, 1u, f->stream,
				s->streams, s->tap_slab + off, rows, D41K_HC, D41_HIDDEN, s->tap_stride));
		return D41Launched();
	}
	D41_GPU(NormSkl2_lm_stream_mean_rows_pdl(gx, gy, 1u, 0u, 1u, f->stream,
		s->streams + (uint64_t)s->own_first * D41K_HC * D41_HIDDEN,
		s->moe_send, own, D41K_HC, D41_HIDDEN, D41_HIDDEN));
	D41_TRY(D41Round(s, ALL_GATHER, own, D41_HIDDEN, s->moe_send, s->moe_received));
	if (s->tap_slab) {
		size_t dp = (size_t)s->tap_stride * 2u, rb = (size_t)D41_HIDDEN * 2u;
		D41_GPU(SparkGpuMemcpy2DAsync(s->tap_slab + off, dp, s->moe_received,
			rb, rb, rows, SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream));
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41StageFinish(void *m, void *fv, uint32_t i)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)fv;
	DfSyncFrame(s, f);
	uint32_t rows = f->current->rows;
	size_t se = (size_t)rows * D41K_HC * D41_HIDDEN, re = (size_t)rows * D41_TOPK;
	if (s->dump) {
		uint32_t h[4] = {0x44344c44u, i, rows, D41_TOPK};
		if (SparkGpuStreamSynchronize(f->stream) != SPARK_GPU_SUCCESS ||
			DfSyncCopy(s->dump_streams, s->streams, se * sizeof(*s->dump_streams),
				SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		uint32_t ok = DfDumpChunk(s->dump, h, sizeof(h), 1u) &&
			DfDumpChunk(s->dump, s->dump_streams, sizeof(*s->dump_streams), se) &&
			DfDumpChunk(s->dump, s->dump_routes, sizeof(*s->dump_routes), re) &&
			DfDumpChunk(s->dump, s->dump_weights, sizeof(*s->dump_weights), re);
		D41_TRY(DfDumpFlush(s->dump, ok));
	}
	return D41Launched();
}

static const D41ScheduleOps kD41ScheduleOps = {
	1u, D41StageBegin, D41StageWave, DfWaveEnd, DfLayerRows, DfHasRows,
	D41StageEngram, D41StageHyperMix, D41StageCollapseNorm, D41StageAttention,
	DfAttnReduce, D41StageHyperPost, D41StageMoe, D41StageTap,
	D41StageFinish, DfLayerEnd, D41StageEnd
};

static SparkStatus D41StageKeepRows(void *m, const SparkStageRunnerStep *step,
	const uint32_t *kept, SparkDeviceQueue *sp)
{
	D41ModelState *s = (D41ModelState *)m;
	SparkGpuStream stream = (SparkGpuStream)sp;
	if (!s || !kept || step->rows > D41_VERIFY_ROWS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t bad_tr = step->sequences != 1u || !step->slots || !step->sequence_of_row;
	if (step->tree && (bad_tr || !step->sequence_row_indices))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	s->cur_step = step;
	s->cur_stream = stream;
	uint32_t rows = step->rows, ss = (uint32_t)(s->recurrent_bytes / 4u);
	const uint32_t *pr = step->tree ? step->sequence_row_indices : 0, *kp[2] = {kept, pr};
	for (uint32_t i = 0u; i < D41_LAYERS; ++i)
		DfRingStore(s, s->verify_window + (uint64_t)i * D41_VERIFY_ROWS * D41_HEAD_DIM,
			(uint16_t *)s->recurrent + (uint64_t)i * D41_RING_ROWS * D41_HEAD_DIM,
			DfPack3(D41_KV_TP, D41_KV_RANK(s), 1u), kp);
	for (uint32_t c = 0u; c < D41_PAIR_CACHES; ++c)
		D41CompressorSaveLaunchC(DfGridX(rows), stream,
			s->verify_c_kv + (uint64_t)c * D41_VERIFY_ROWS * D41_HEAD_DIM,
			s->verify_c_score + (uint64_t)c * D41_VERIFY_ROWS * D41_HEAD_DIM,
			(float *)(s->recurrent + s->ring_bytes) + (uint64_t)c * 2u * D41_HEAD_DIM,
			step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin,
			step->recurrent_index, rows, 2u, ss, D41_HEAD_DIM, 1u, kept, pr);
	D41NgramHistory(s, step, kept);
	if (step->tree) {
		for (uint32_t c = 0u; c < D41_PAIR_CACHES; ++c)
			D41CompressedPathMoveLaunchC(D41_RATIO2_PAGE_SLOTS, D41_SLOT_BYTES, DfGridX(rows), stream,
				s->latent_views[c], step->sequence_of_row, step->positions,
				step->sequence_row_indices, kept, step->slots, 2u, D41_SLOT_BYTES / 2u);
		D41CompressedPathMoveLaunchC(D41_RATIO1_PAGE_SLOTS, D41_SLOT_BYTES, DfGridX(rows), stream,
			s->latent_views[3], step->sequence_of_row, step->positions,
			step->sequence_row_indices, kept, step->slots, 1u, D41_SLOT_BYTES / 2u);
	}
	return D41Launched();
}

static SparkStatus D41StageBind(void *m, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *g)
{
	D41ModelState *s = (D41ModelState *)m;
	(void)g;
	uint64_t bytes = 0u, res = 0u;
	size_t chb = 3u * D41_TP * D41_TP * 4u;
	size_t thb = sizeof(D41Totals) + (size_t)D41_BACKUP_COPIES * D41_TP * D41_EXPERTS * 2u;
	SparkStatus st = D41_ENGRAM_DISK ? SPARK_STATUS_OK : D41AttachEngram(s, s->configuration);
	if (st != SPARK_STATUS_OK)
		return DfFail(st, "weightd refused engram shard %s status=%d", s->engram_path, (int32_t)st);
	D41_TRY(D41BindLayers(s, lp, &bytes));
	D41_TRY(D41BindEngram(s, &bytes, &res));
	s->fp8_side_bytes = bytes;
	s->engram_resident_bytes = res;
	if (res && SparkGpuMalloc((void **)&s->engram_resident, res) != SPARK_GPU_SUCCESS) {
		s->engram_resident = 0;
		return DfFail(SPARK_STATUS_CAPACITY_EXCEEDED, "failed allocating %" PRIu64 " engram bytes", res);
	}
	if (SparkGpuMalloc((void **)&s->fp8_side, bytes) != SPARK_GPU_SUCCESS) {
		s->fp8_side = 0;
		return DfFail(SPARK_STATUS_CAPACITY_EXCEEDED, "failed allocating %" PRIu64 " fp8 side bytes", bytes);
	}
	bytes = 0u;
	res = 0u;
	D41_TRY(D41BindLayers(s, lp, &bytes));
	D41_TRY(D41BindEngram(s, &bytes, &res));
	if (D41_ENGRAM_DISK)
		D41_TRY(DfOpenEngramRows(s));
	D41_TRY(D41PackCells(s, lp));
	if (D41_ROWS) {
		if (DfHostAlloc((void **)&s->exchange_counts_host, chb,
				SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS ||
			DfHostAlloc((void **)&s->exchange_totals_host, thb,
				SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS ||
			SparkGpuEventCreateWithFlags(&s->counts_ready, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		s->exchange_quota_host = (uint16_t *)(s->exchange_totals_host + 1);
	}
	if (SparkGpuStreamCreateWithFlags(&s->shared_stream, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ||
		SparkGpuEventCreateWithFlags(&s->shared_fork, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ||
		SparkGpuEventCreateWithFlags(&s->shared_join, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS)
		return DfFail(SPARK_STATUS_CAPACITY_EXCEEDED,
			"rank state %" PRIu64 " bytes allocation failed", s->base.arena_bytes);
	D41_TRY(SparkGpuStageAllocate(&kD41StageSpec, s));
	return D41_ENGRAM_DISK ? df_alloc_engram_bufs(s) : SPARK_STATUS_OK;
}

static SparkStatus df_init_upload(void *m)
{
	D41ModelState *s = (D41ModelState *)m;
	size_t ib = (size_t)s->base.max_rows * D41K_HC * 4u;
	float *init = calloc((size_t)s->base.max_rows * D41K_HC, 4u);
	if (!init)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (uint32_t r = 0u; r < s->base.max_rows; ++r)
		init[(uint64_t)r * D41K_HC] = 1.0f;
	SparkGpuError e = DfSyncCopy(s->pre_init, init, ib, SPARK_GPU_COPY_HOST_TO_DEVICE);
	free(init);
	if (e != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static uint32_t D41StageGraphKey(void *m, const SparkStageRunnerStep *step)
{
	(void)m;
	if (step->commit && step->sequences > 1u && step->rows > step->sequences)
		return 0u;
	uint32_t ver = !step->commit && !step->last_rows_only && step->sequences == 1u;
	return (ver && step->rows > 1u && step->rows <= D41_VERIFY_ROWS) ? 2u : 1u;
}

static SparkStatus D41StageTapPlan(void *m, const SparkStageRunnerTapPlan *plan)
{
	D41ModelState *state = (D41ModelState *)m;
	int16_t out[D41_LAYERS];
	uint32_t reach = UINT32_MAX;
	if (!state || !plan || !plan->first_row)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t i = 0u; i < D41_LAYERS; ++i)
		out[i] = -1;
	for (uint32_t i = 0u; i < plan->entry_count; ++i) {
		uint32_t l = plan->entries[i].layer;
		if (plan->entries[i].form == SPARK_STAGE_RUNNER_TAP_FORM_FINAL)
			continue;
		if (plan->entries[i].form != SPARK_STAGE_RUNNER_TAP_FORM_OUTPUT || l >= D41_LAYERS)
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		out[l] = (int16_t)i;
		if (l >= D41_CANDIDATE_SOURCE && D41TailReach(l + 1u) < reach)
			reach = D41TailReach(l + 1u);
	}
	memcpy(state->tap_output, out, sizeof(out));
	state->taps = 1u;
	state->tap_slab = plan->capture ? plan->slab : 0;
	state->tap_stride = plan->row_stride_elements;
	state->tap_first_row = plan->first_row;
	state->tap_reach = reach;
	fprintf(stderr, "sparkpipe_dsv41_flash: taps entries=%u capture=%u streams=%u reach=%u\n",
		plan->entry_count, plan->capture, D41K_HC, reach);
	return SPARK_STATUS_OK;
}

static SparkStatus df_open_stage(const SparkStageRunnerModelOpen *req, void **m, SparkStageRunnerModelGeometry *g)
{
	const SparkStageRunnerConfiguration *c = req->configuration;
	if (!D41StageAccepts(c) || c->stage_count != 1u || c->tp_degree != D41_TP)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!c->max_input_row_count || !c->state_budget_bytes)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	D41ModelState *s = calloc(1u, sizeof(D41ModelState));
	if (!s)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*m = s;
	s->base.services = req->services;
	s->base.spec = &kD41StageSpec;
	s->base.tp_degree = c->tp_degree;
	s->base.tp_rank = c->tp_rank;
	s->base.max_rows = c->max_input_row_count;
	s->base.slots = c->resident_sequence_capacity > c->max_active_sequence_count ?
		c->resident_sequence_capacity : c->max_active_sequence_count;
	memset(g, 0, sizeof(*g));
	return df_init_configure(s, c, g);
}

static SparkStatus D41StageStep(void *m, const SparkStageRunnerStep *step, SparkDeviceQueue *stream)
{
	D41Frame f;
	return D41ScheduleRun(&kD41ScheduleOps, m, step, stream, &f);
}

static SparkStatus D41StageStepBegin(void *m, const SparkStageRunnerStep *step, void *f, void *stream)
{
	return D41StageBegin(m, step, stream, f);
}

static SparkStatus D41StageStepWave(void *m, void *f, void *stream, uint32_t *more)
{
	(void)stream;
	return D41StageWave(m, f, more);
}

static SparkStatus D41StageStepLayer(void *m, void *f, uint32_t l, void *stream)
{
	(void)stream;
	return D41ScheduleLayerC(&kD41ScheduleOps, m, f, l);
}

static SparkStatus DfStepWaveEnd(void *m, void *f, void *stream)
{
	(void)stream;
	return DfWaveEnd(m, f);
}

static SparkStatus D41StageStepEnd(void *m, void *f, SparkStatus st, void *stream)
{
	(void)stream;
	return D41StageEnd(m, f, st);
}

static inline const SparkStageRunnerModelInterface *D41StageInterface(void)
{
	static const SparkStageRunnerModelInterface t = SPARK_GPU_STAGE_INTERFACE_BASE(
		"sparkpipe_dsv41_flash", "deepseek-v4.1-flash", "official",
		df_open_stage, SparkGpuStageDenseManifest, D41StageBind, D41StageStep,
		SparkGpuStageAttachKv, SparkGpuStageReport, DfCheckErrors,
		D41StageStepBegin, D41StageStepLayer, D41StageStepEnd, D41Frame,
		.graph_key = D41StageGraphKey, .keep_rows = D41StageKeepRows,
		.tap_plan = D41StageTapPlan, .wave = D41StageStepWave, .wave_end = DfStepWaveEnd);
	return &t;
}

#endif
