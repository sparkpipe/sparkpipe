#pragma once

#include <inttypes.h>

#include "inference/kernels/attn_prefill.h"
#include "inference/kernels/attn_shard.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define LM_LATENT_SHARD_PREFILL_MIN_ROWS 17u
#define LM_LATENT_SHARD_QUERIES 32u
#define LM_LATENT_SHARD_ROW_PAD 16u
#define LM_LATENT_SHARD_PREFILL_THREADS ((LM_PREFILL_ATTN_WARPS + 1u) * 32u)
#define LM_LATENT_SHARD_REG_STEPS 11u
#define LM_LATENT_SHARD_SMEM_STEPS_SPARSE 2u
#define LM_LATENT_SHARD_SMEM_BYTES_SPARSE (LM_LATENT_SHARD_SMEM_STEPS_SPARSE * 4u * 32u * 16u)
#define LM_LATENT_SHARD_SMEM_STEP_BYTES (4u * 32u * 16u)
#define LM_LATENT_SHARD_COOP_CHUNK_TILES 8u
#define LM_LATENT_SHARD_COOP_MAX_SPLITS 16u
#define LM_LATENT_SHARD_DEVICES 64u

typedef struct LmLatentShardSelection
{
	const uint32_t *selected_positions, *split_positions, *split_offsets, *fork_positions, *slot_offsets;
	uint32_t selected_count, dense_limit, record_heads, record_copies, empty_rows, padded_heads;
	float *coop_partials;
	uint32_t *coop_done, coop_chunk_tiles;
} LmLatentShardSelection;

static inline LmLatentShardSelection LmLatentShardDenseC(uint32_t hpr, const uint32_t *fp, const uint32_t *so)
{
	LmLatentShardSelection s = { 0, 0, 0, fp, so, 0u, 0u, hpr, 1u, 0u, 0u, 0, 0, 0u };
	return s;
}

static inline uint64_t LmLatentShardListBytes(uint32_t n)
{
	return ((uint64_t)n + LM_LATENT_SHARD_THREADS) * sizeof(uint32_t);
}

static inline uint32_t LmShardSharedBytes(uint32_t dim)
{
	return 2u * 32u * dim * 2u + 2048u * 4u + 2560u + 256u * 4u;
}

static inline uint32_t LmLatentShardDecodeSplits(uint32_t r)
{
	return r >= 16u ? 1u : 16u / r;
}

static inline uint64_t LmShardSplitFloats(uint32_t r, uint32_t th, uint32_t lat)
{
	return (uint64_t)LmLatentShardDecodeSplits(r) * r * th * LM_LATENT_SHARD_RECORD_FLOATS(lat);
}

#define LmLatentShardPrefillSharedBytesC LmShardSharedBytes
#define LmLatentShardDecodeSplitFloats LmShardSplitFloats

static inline uint32_t LmLatentShardPrefillMultiprocessors(void)
{
	static uint32_t known[LM_LATENT_SHARD_DEVICES];
	int32_t dev = 0;
	int32_t cnt = 0;
	if (SparkGpuGetDevice(&dev) != SPARK_GPU_SUCCESS || dev < 0) {
		return 1u;
	}
	if ((uint32_t)dev < LM_LATENT_SHARD_DEVICES && known[dev] != 0u) {
		return known[dev];
	}
	if (SparkGpuDeviceGetAttribute(&cnt, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != SPARK_GPU_SUCCESS ||
		cnt < 1) {
		return 1u;
	}
	if ((uint32_t)dev < LM_LATENT_SHARD_DEVICES) {
		known[dev] = (uint32_t)cnt;
	}
	return (uint32_t)cnt;
}

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"

typedef struct LmShardRowsReq
{
	LmKvAnyView cache;
	LmLatentShardSelection sel;
	const uint16_t *q;
	const uint32_t *seq, *ctx, *rpos;
	float *pt, sc;
	uint64_t qrs, prs, sstr;
	uint32_t ps, pb, sb, lat, rope, rpb, hpr, th, rows, spl;
} LmShardRowsReq;

typedef struct LmShardSplitReq
{
	LmKvAnyView cache;
	const uint16_t *q;
	const uint32_t *seq, *ctx, *rpos, *fp, *so;
	float *spt, *pt, sc;
	uint64_t qrs, scap, prs;
	uint32_t ps, pb, sb, lat, rope, hpr, rows, spl;
} LmShardSplitReq;

typedef struct LmShardHeadsReq
{
	LmKvAnyView cache;
	const uint16_t *q;
	const uint32_t *seq, *ctx, *rpos, *spos, *splp, *splo, *fp, *so;
	float *pt, sc;
	uint64_t qrs, prs;
	uint32_t ps, pb, sb, lat, rope, hpr, th, scnt, dlim, rh, rc, rows, hpbl;
} LmShardHeadsReq;

typedef struct LmShardCoopReq
{
	LmKvAnyView cache;
	const uint16_t *q;
	const uint32_t *seq, *ctx, *rpos, *spos, *fp, *so;
	float *cp, *pt, sc;
	uint32_t *cd;
	uint64_t qrs, ccap, prs;
	uint32_t ps, pb, sb, lat, rope, hpr, scnt, dlim, cde, rows, cct;
} LmShardCoopReq;

static inline uint32_t LmShardHeadsInvalid(const LmShardRowsReq *r, uint32_t bh)
{
	const LmLatentShardSelection *s = &r->sel;
	if (s->padded_heads != 0u) {
		if (r->rpb != 1u || s->padded_heads != r->th || r->th >= bh) {
			return 1u;
		}
	} else if ((r->th % bh) != 0u) {
		return 1u;
	}
	if (s->record_heads == 0u || s->record_copies == 0u || r->th % s->record_heads != 0u) {
		return 1u;
	}
	if ((s->fork_positions == 0) != (s->slot_offsets == 0)) {
		return 1u;
	}
	return (s->fork_positions != 0 && r->rpb != 1u) ? 1u : 0u;
}

static inline uint32_t LmShardSelInvalid(const LmShardRowsReq *r)
{
	const LmLatentShardSelection *s = &r->sel;
	if (s->selected_positions != 0) {
		if (r->rpb != 1u || (r->spl != 1u && s->coop_partials == 0)) {
			return 1u;
		}
		if ((s->split_positions == 0) != (s->split_offsets == 0)) {
			return 1u;
		}
	}
	if (s->coop_partials != 0) {
		if (s->coop_done == 0 || s->coop_chunk_tiles == 0u) {
			return 1u;
		}
		if (r->rpb != 1u || r->spl > LM_LATENT_SHARD_COOP_MAX_SPLITS) {
			return 1u;
		}
	}
	return 0u;
}

static inline uint32_t LmShardBoundsInvalid(const LmShardRowsReq *r, uint64_t sh)
{
	const uint64_t min_qrs = (uint64_t)r->rows * r->hpr * (r->lat + r->rope);
	const uint64_t min_prs = (uint64_t)r->rows * r->sel.record_heads * LM_LATENT_SHARD_RECORD_FLOATS(r->lat);
	if (r->rows == 0u || r->hpr == 0u || r->th == 0u) {
		return 1u;
	}
	if (r->q == 0 || r->pt == 0 || r->rpos == 0) {
		return 1u;
	}
	if (sh > LM_PREFILL_ATTN_SHARED_LIMIT || SparkKvShardValid(r->cache.shard, r->ps) == 0u) {
		return 1u;
	}
	return (r->qrs < min_qrs || r->prs < min_prs || (r->prs % 2u) != 0u) ? 1u : 0u;
}

static inline SparkGpuError LmShardPrefillRows(const LmShardRowsReq *req, SparkGpuStream sm)
{
	LmShardRowsReq r = *req;
	const uint32_t bh = LM_LATENT_SHARD_QUERIES / r.rpb;
	const uint32_t unsp = (r.sel.selected_positions != 0 && r.sel.split_positions == 0) ? 1u : 0u;
	const uint64_t extra = unsp != 0u ? (uint64_t)(r.sel.selected_count + 32u) * 4u : 0u;
	const uint64_t sh = (uint64_t)LmShardSharedBytes(r.lat + r.rope) + extra;
	uint32_t blks;
	uint32_t grps;
	if (LmShardBoundsInvalid(&r, sh) != 0u || LmShardHeadsInvalid(&r, bh) != 0u || LmShardSelInvalid(&r) != 0u) {
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	}
	blks = (r.rows + r.rpb - 1u) / r.rpb;
	grps = r.sel.padded_heads != 0u ? 1u : r.th / bh;
	if (r.rope == 64u) {
		return AttnSharedSkl2_sh_attn_latent_prefill_512_64(
			grps, blks, r.spl, (size_t)sh, 1u, sm,
			&r.cache, r.q, r.qrs, r.hpr, r.seq, r.ctx, r.rpos,
			r.sc, r.pt, r.prs, r.rows, r.spl, r.sstr, &r.sel, r.rpb, r.ps, r.pb, r.sb);
	}
	return AttnSharedSkl2_sh_attn_latent_prefill_512_0(
		grps, blks, r.spl, (size_t)sh, 1u, sm,
		&r.cache, r.q, r.qrs, r.hpr, r.seq, r.ctx, r.rpos,
		r.sc, r.pt, r.prs, r.rows, r.spl, r.sstr, &r.sel, r.rpb, r.ps, r.pb, r.sb);
}

static inline SparkGpuError LmShardSplitChunk(
	const LmShardSplitReq *r,
	uint32_t th,
	uint32_t f,
	uint32_t cnt,
	SparkGpuStream sm)
{
	const uint32_t rfl = LM_LATENT_SHARD_RECORD_FLOATS(r->lat);
	const uint64_t srs = (uint64_t)cnt * r->hpr * rfl;
	const uint64_t sstr = (uint64_t)r->cache.shard.degree * srs;
	const uint64_t rec = (uint64_t)f * r->hpr;
	const uint32_t *fp = r->fp != 0 ? r->fp + f : 0;
	const uint32_t *so = r->so != 0 ? r->so + f : 0;
	const LmShardRowsReq sub = {
		r->cache, LmLatentShardDenseC(r->hpr, fp, so),
		r->q + rec * (r->lat + r->rope), r->seq + f, r->ctx, r->rpos + f,
		r->spt, r->sc, r->qrs, srs, sstr,
		r->ps, r->pb, r->sb, r->lat, r->rope, 1u, r->hpr, th, cnt, r->spl
	};
	SparkGpuError e = LmShardPrefillRows(&sub, sm);
	if (e != SPARK_GPU_SUCCESS) {
		return e;
	}
	return AttnSharedSkl2_sh_attn_latent_split_merge_256(
		cnt, th, 1u, 0u, 1u, sm, r->spt, srs, sstr, r->spl, r->pt + rec * rfl, r->prs, r->hpr, r->lat);
}

static inline SparkGpuError LmShardSplitRun(const LmShardSplitReq *r, SparkGpuStream sm)
{
	const uint32_t th = r->hpr * r->cache.shard.degree;
	const uint64_t rf = (uint64_t)r->spl * th * LM_LATENT_SHARD_RECORD_FLOATS(r->lat);
	uint32_t ch;
	uint32_t f;
	uint32_t cnt;
	if (r->rows == 0u || r->spl == 0u || th == 0u) {
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	}
	if (th % LM_LATENT_SHARD_QUERIES != 0u) {
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	}
	if (r->spl == 1u) {
		const LmShardRowsReq one = {
			r->cache, LmLatentShardDenseC(r->hpr, r->fp, r->so),
			r->q, r->seq, r->ctx, r->rpos, r->pt, r->sc, r->qrs, r->prs, 0u,
			r->ps, r->pb, r->sb, r->lat, r->rope, 1u, r->hpr, th, r->rows, 1u
		};
		return LmShardPrefillRows(&one, sm);
	}
	if (r->spt == 0 || r->scap < rf) {
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	}
	ch = r->scap / rf < r->rows ? (uint32_t)(r->scap / rf) : r->rows;
	for (f = 0u; f < r->rows; f += cnt) {
		SparkGpuError e;
		cnt = r->rows - f < ch ? r->rows - f : ch;
		e = LmShardSplitChunk(r, th, f, cnt, sm);
		if (e != SPARK_GPU_SUCCESS) {
			return e;
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError LmShardDecodeRun(const LmShardSplitReq *r, SparkGpuStream sm)
{
	const uint32_t th = r->hpr * r->cache.shard.degree;
	const uint32_t spl = r->rows != 0u ? LmLatentShardDecodeSplits(r->rows) : 1u;
	LmShardSplitReq sub = *r;
	if (r->rows == 0u || r->rows >= LM_LATENT_SHARD_PREFILL_MIN_ROWS || th % LM_LATENT_SHARD_QUERIES != 0u) {
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	}
	if (spl > 1u && (r->spt == 0 || r->scap < LmShardSplitFloats(r->rows, th, r->lat))) {
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	}
	sub.spl = spl;
	return LmShardSplitRun(&sub, sm);
}

static inline uint32_t LmShardGatherRpb(uint32_t hpr)
{
	uint32_t div;
	for (div = 32u; div > 1u; div >>= 1u) {
		if ((hpr % div) == 0u) {
			return 32u / div;
		}
	}
	return 32u;
}

static inline SparkGpuError LmShardGatherRun(const LmShardRowsReq *r, SparkGpuStream sm)
{
	LmShardRowsReq sub = *r;
	sub.rpb = LmShardGatherRpb(r->hpr);
	return LmShardPrefillRows(&sub, sm);
}

static inline SparkGpuError LmShardAttendHeads(const LmShardHeadsReq *r, SparkGpuStream sm)
{
	const uint64_t list = (r->spos != 0 && r->splp == 0) ? LmLatentShardListBytes(r->scnt) : 0u;
	const uint32_t pad = r->th < LM_LATENT_SHARD_QUERIES ? r->th : 0u;
	const LmLatentShardSelection sel = {
		r->spos, r->splp, r->splo, r->fp, r->so, r->scnt, r->dlim, r->rh, r->rc, 1u, pad, 0, 0, 0u
	};
	const LmShardRowsReq sub = {
		r->cache, sel, r->q, r->seq, r->ctx, r->rpos, r->pt, r->sc, r->qrs, r->prs, 0u,
		r->ps, r->pb, r->sb, r->lat, r->rope, 1u, r->hpr, r->th, r->rows, 1u
	};
	(void)r->hpbl;
	if (r->th % LM_LATENT_SHARD_QUERIES != 0u && pad == 0u) {
		LM_GPU_REFUSE(
			"shard prefill attention: %u heads over all ranks; expected < %u or multiple of %u\n",
			r->th, LM_LATENT_SHARD_QUERIES, LM_LATENT_SHARD_QUERIES);
	}
	if (r->rpos == 0 || (r->prs % 2u) != 0u) {
		LM_GPU_REFUSE(
			"shard prefill attention: needs each row's position and an even partial stride (got %" PRIu64 ")\n",
			(uint64_t)r->prs);
	}
	if (LmShardSharedBytes(r->lat + r->rope) + list > LM_PREFILL_ATTN_SHARED_LIMIT) {
		LM_GPU_REFUSE(
			"shard prefill attention: %u selected positions exceed shared memory limit %u\n",
			r->scnt, LM_PREFILL_ATTN_SHARED_LIMIT);
	}
	return LmShardPrefillRows(&sub, sm);
}

static inline uint32_t LmShardCoopFallback(const LmShardCoopReq *r, uint64_t rf, uint32_t gr)
{
	if (r->cp == 0 || r->cd == 0 || r->cct == 0u) {
		return 1u;
	}
	return (r->ccap < rf || r->cde < gr) ? 1u : 0u;
}

static inline SparkGpuError LmShardCoopChunk(
	const LmShardCoopReq *r,
	uint32_t th,
	uint32_t pad,
	uint32_t f,
	SparkGpuStream sm)
{
	const uint32_t rfl = LM_LATENT_SHARD_RECORD_FLOATS(r->lat);
	const uint64_t rec = (uint64_t)f * r->hpr;
	const LmLatentShardSelection sel = {
		r->spos != 0 ? r->spos + (uint64_t)f * r->scnt : 0, 0, 0,
		r->fp != 0 ? r->fp + f : 0, r->so != 0 ? r->so + f : 0,
		r->scnt, r->dlim, r->hpr, 1u, 1u, pad, r->cp, r->cd, r->cct
	};
	const LmShardRowsReq sub = {
		r->cache, sel, r->q + rec * (r->lat + r->rope), r->seq + f, r->ctx, r->rpos + f,
		r->pt + rec * rfl, r->sc, r->qrs, r->prs, 0u,
		r->ps, r->pb, r->sb, r->lat, r->rope, 1u, r->hpr, th, r->rows, LM_LATENT_SHARD_COOP_MAX_SPLITS
	};
	return LmShardPrefillRows(&sub, sm);
}

static inline SparkGpuError LmShardAttendCoop(const LmShardCoopReq *r, SparkGpuStream sm)
{
	const uint32_t th = r->hpr * r->cache.shard.degree;
	const uint32_t gr = th < LM_LATENT_SHARD_QUERIES ? 1u : th / LM_LATENT_SHARD_QUERIES;
	const uint32_t pad = th < LM_LATENT_SHARD_QUERIES ? th : 0u;
	const uint64_t rf = (uint64_t)gr * LM_LATENT_SHARD_COOP_MAX_SPLITS *
		LM_LATENT_SHARD_QUERIES * LM_LATENT_SHARD_RECORD_FLOATS(r->lat);
	uint32_t bp;
	uint32_t bd;
	uint32_t ch;
	uint32_t f;
	if (r->rows == 0u || th == 0u || (th >= LM_LATENT_SHARD_QUERIES && th % LM_LATENT_SHARD_QUERIES != 0u)) {
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	}
	if (LmShardCoopFallback(r, rf, gr) != 0u) {
		const LmShardHeadsReq fb = {
			r->cache, r->q, r->seq, r->ctx, r->rpos, r->spos, 0, 0, r->fp, r->so,
			r->pt, r->sc, r->qrs, r->prs,
			r->ps, r->pb, r->sb, r->lat, r->rope, r->hpr, th, r->scnt, r->dlim, r->hpr, 1u, r->rows, 4u
		};
		return LmShardAttendHeads(&fb, sm);
	}
	bp = (uint32_t)(r->ccap / rf < r->rows ? r->ccap / rf : r->rows);
	bd = r->cde / gr < r->rows ? r->cde / gr : r->rows;
	ch = bp < bd ? bp : bd;
	for (f = 0u; f < r->rows; f += ch) {
		LmShardCoopReq step = *r;
		SparkGpuError e;
		step.rows = r->rows - f < ch ? r->rows - f : ch;
		e = LmShardCoopChunk(&step, th, pad, f, sm);
		if (e != SPARK_GPU_SUCCESS) {
			return e;
		}
	}
	return SPARK_GPU_SUCCESS;
}

#define LmLatentShardPrefillRowsLaunchC(ps, pb, sb, lat, rp, rpb, kv, q, qrs, hpr, th, sq, cx, rpos, sc, pt, \
	prs, rw, sp, ss, sm, sl) \
	LmShardPrefillRows(&(const LmShardRowsReq){ \
		(kv), (sl), (q), (sq), (cx), (rpos), (pt), (sc), (qrs), (prs), (ss), \
		(ps), (pb), (sb), (lat), (rp), (rpb), (hpr), (th), (rw), (sp) }, (sm))

#define LmLatentShardSplitLaunchC(ps, pb, sb, lat, rp, kv, q, qrs, hpr, sq, cx, rpos, sc, spt, scap, pt, prs, \
	rw, sp, sm, fp, so) \
	LmShardSplitRun(&(const LmShardSplitReq){ \
		(kv), (q), (sq), (cx), (rpos), (fp), (so), (spt), (pt), (sc), (qrs), (scap), (prs), \
		(ps), (pb), (sb), (lat), (rp), (hpr), (rw), (sp) }, (sm))

#define LmLatentShardDecodeLaunchC(ps, pb, sb, lat, rp, kv, q, qrs, hpr, sq, cx, rpos, sc, spt, scap, pt, prs, rw, sm) \
	LmShardDecodeRun(&(const LmShardSplitReq){ \
		(kv), (q), (sq), (cx), (rpos), 0, 0, (spt), (pt), (sc), (qrs), (scap), (prs), \
		(ps), (pb), (sb), (lat), (rp), (hpr), (rw), 1u }, (sm))

#define LmLatentGatherPrefillLaunchC(ps, pb, sb, lat, rp, kv, q, hpr, sq, cx, rpos, sc, pt, rw, sm) \
	LmShardGatherRun(&(const LmShardRowsReq){ \
		(kv), LmLatentShardDenseC((hpr), 0, 0), (q), (sq), (cx), (rpos), (pt), (sc), \
		(uint64_t)(rw) * (hpr) * ((lat) + (rp)), \
		(uint64_t)(rw) * (hpr) * LM_LATENT_SHARD_RECORD_FLOATS(lat), 0u, \
		(ps), (pb), (sb), (lat), (rp), 1u, (hpr), (hpr), (rw), 1u }, (sm))

#define LmLatentShardAttendHeadsLaunchC(ps, pb, sb, lat, rp, kv, q, qrs, hpr, th, sq, cx, rpos, spos, scnt, dl, \
	sc, pt, prs, rh, rc, rw, sm, spp, spo, hpb, fp, so) \
	LmShardAttendHeads(&(const LmShardHeadsReq){ \
		(kv), (q), (sq), (cx), (rpos), (spos), (spp), (spo), (fp), (so), (pt), (sc), (qrs), (prs), \
		(ps), (pb), (sb), (lat), (rp), (hpr), (th), (scnt), (dl), (rh), (rc), (rw), (hpb) }, (sm))

#define LmLatentShardAttendCoopLaunchC(ps, pb, sb, lat, rp, kv, q, qrs, hpr, sq, cx, rpos, spos, scnt, dl, sc, \
	cp, ccap, cd, cde, pt, prs, rw, sm, fp, so, cct) \
	LmShardAttendCoop(&(const LmShardCoopReq){ \
		(kv), (q), (sq), (cx), (rpos), (spos), (fp), (so), (cp), (pt), (sc), (cd), (qrs), (ccap), (prs), \
		(ps), (pb), (sb), (lat), (rp), (hpr), (scnt), (dl), (cde), (rw), (cct) }, (sm))

#endif
