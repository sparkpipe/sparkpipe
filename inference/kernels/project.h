#pragma once
#include "runtime/gemm.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/attn.h"
#include <math.h>
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

#define LM_PER_HEAD_SPLIT_OUTPUTS 16u

typedef struct LmSplit2Req {
	const uint16_t *fused;
	uint16_t *first;
	uint16_t *second;
	uint32_t rows;
	uint32_t w1;
	uint32_t w2;
	SparkGpuStream sm;
} LmSplit2Req;

static inline SparkGpuError LmSplit2Run(const LmSplit2Req *r)
{
	if ( r->rows == 0u )
		return SPARK_GPU_SUCCESS;
	const uint32_t w2 = r->w2 != 0u ? r->w2 : r->w1;
	return LinearSkl2_std_proj_split2_256(r->rows, 1u, 1u, 0u, 1u, r->sm,
		r->fused, r->first, r->second, r->rows, r->w1, w2);
}
#define LmSplit2RowsLaunch(fused, first, second, rows, w1, w2, sm) \
	LmSplit2Run(&(const LmSplit2Req){(fused), (first), (second), (rows), (w1), (w2), (sm)})

typedef struct LmSplitQkvbReq {
	const uint16_t *qkvb;
	uint16_t *q;
	uint16_t *k;
	uint16_t *v;
	uint16_t *b;
	uint32_t rows;
	uint32_t qkd;
	uint32_t vd;
	uint32_t h;
	uint32_t fr;
	SparkGpuStream sm;
} LmSplitQkvbReq;

static inline SparkGpuError LmSplitQkvbRun(const LmSplitQkvbReq *r)
{
	if ( r->rows == 0u )
		return SPARK_GPU_SUCCESS;
	return LinearSkl2_std_proj_split_qkvb_256(r->rows, 1u, 1u, 0u, 1u, r->sm,
		r->qkvb, r->q, r->k, r->v, r->b, r->rows, r->qkd, r->vd, r->h, r->fr);
}
#define LmSplitQkvbLaunch(qkvb, q, k, v, b, rows, qkd, vd, h, fr, sm) \
	LmSplitQkvbRun(&(const LmSplitQkvbReq){(qkvb), (q), (k), (v), (b), (rows), (qkd), (vd), (h), (fr), (sm)})

typedef struct LmHeadRopeReq {
	LmRopePairing pair;
	LmRopeRounding rnd;
	const uint16_t *in;
	uint16_t *out;
	const uint32_t *pos;
	const float *tbl;
	uint32_t h, ih, io, oh, oo, rd, rows;
	float th, sc;
	SparkGpuStream sm;
} LmHeadRopeReq;

static inline uint32_t LmHeadRopeSpanOk(uint32_t hd, uint32_t off, uint32_t rd)
{
	return off <= hd && rd <= hd - off;
}

static inline uint32_t LmHeadRopeValid(const LmHeadRopeReq *r)
{
	if ( r->rd == 0u || (r->rd & 1u) != 0u || !isfinite(r->sc) )
		return 0u;
	if ( !LmHeadRopeSpanOk(r->ih, r->io, r->rd) || !LmHeadRopeSpanOk(r->oh, r->oo, r->rd) )
		return 0u;
	return r->tbl != 0 || (isfinite(r->th) && r->th > 0.0f);
}

static inline SparkGpuError LmHeadRopeRun(const LmHeadRopeReq *r)
{
	if ( r->rows == 0u || r->h == 0u )
		return SPARK_GPU_SUCCESS;
	if ( !LmHeadRopeValid(r) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	const float l2t = r->tbl != 0 ? 0.0f : log2f(r->th), inv = 2.0f / (float)r->rd;
	if ( r->pair == LM_ROPE_INTERLEAVED )
		return r->rnd == LM_ROPE_ROUNDED_TERMS
			? LinearSkl2_std_proj_rope_inter_rt_256(r->rows, r->h, 1u, 0u, 1u, r->sm,
				r->in, r->out, r->pos, r->tbl, r->h, r->ih, r->io, r->oh, r->oo, r->rd, l2t, inv, r->sc)
			: LinearSkl2_std_proj_rope_inter_fp32_256(r->rows, r->h, 1u, 0u, 1u, r->sm,
				r->in, r->out, r->pos, r->tbl, r->h, r->ih, r->io, r->oh, r->oo, r->rd, l2t, inv, r->sc);
	return r->rnd == LM_ROPE_ROUNDED_TERMS
		? LinearSkl2_std_proj_rope_half_rt_256(r->rows, r->h, 1u, 0u, 1u, r->sm,
			r->in, r->out, r->pos, r->tbl, r->h, r->ih, r->io, r->oh, r->oo, r->rd, l2t, inv, r->sc)
		: LinearSkl2_std_proj_rope_half_fp32_256(r->rows, r->h, 1u, 0u, 1u, r->sm,
			r->in, r->out, r->pos, r->tbl, r->h, r->ih, r->io, r->oh, r->oo, r->rd, l2t, inv, r->sc);
}

static inline SparkGpuError LmHeadRopeInplace(LmHeadRopeReq r, uint32_t off)
{
	if ( r.rows == 0u || r.h == 0u ) return SPARK_GPU_SUCCESS;
	if ( off == 0xffffffffu && r.rd > r.ih ) return SPARK_GPU_ERROR_INVALID_VALUE;
	r.io = off == 0xffffffffu ? (r.ih - r.rd) : off;
	r.oo = r.io;
	return LmHeadRopeRun(&r);
}

static inline SparkGpuError LmExtractHeadRope(LmHeadRopeReq r, uint32_t use_tbl)
{
	if ( use_tbl != 0u && r.tbl == 0 ) {
		if ( r.rows != 0u && r.h != 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	if ( use_tbl == 0u ) r.tbl = 0;
	if ( r.oh == 0u ) r.oh = r.rd;
	return LmHeadRopeRun(&r);
}
#define LmRopePerHeadDispatchC(pr, rn, ib, ob, ps, tb, h, ih, io, oh, oo, rd, th, sc, rw, sm) \
	LmHeadRopeRun(&(const LmHeadRopeReq){(pr), (rn), (ib), (ob), (ps), (tb), \
		(h), (ih), (io), (oh), (oo), (rd), (rw), (th), (sc), (sm)})
#define LmRopePerHeadLaunchC(pr, rn, rb, ps, h, hd, rd, th, tb, sc, ro, rw, sm) \
	LmHeadRopeInplace((LmHeadRopeReq){(pr), (rn), (rb), (rb), (ps), (tb), \
		(h), (hd), 0u, (hd), 0u, (rd), (rw), (th), (sc), (sm)}, (ro))
#define LmExtractRopePerHeadLaunchC(pr, ut, rn, ib, ob, ps, h, ih, io, rd, th, tb, os, oo, rw, sm) \
	LmExtractHeadRope((LmHeadRopeReq){(pr), (rn), (ib), (ob), (ps), (tb), \
		(h), (ih), (io), (os), (oo), (rd), (rw), (th), 1.0f, (sm)}, (ut))

typedef struct LmHeadProjReq {
	const uint16_t *in;
	const uint16_t *w;
	uint16_t *out;
	uint32_t id, od, ihd, io, ohs, h, rows;
	SparkGpuStream sm;
} LmHeadProjReq;

static inline SparkGpuError LmHeadProjRows(const LmHeadProjReq *r)
{
	if ( r->rows == 0u || r->h == 0u ) return SPARK_GPU_SUCCESS;
	return LinearSkl2_std_proj_head_gemv_128((r->od + 15u) / 16u, r->h, (r->rows + 7u) / 8u, 0u, 1u, r->sm,
		r->in, r->w, r->out, r->h, r->rows, r->id, r->od, r->ihd, r->io, r->ohs);
}
#define LmPerHeadProjectRowsLaunchC(id, od, ihd, io, ohs, ib, wb, ob, h, rw, sm) \
	LmHeadProjRows(&(const LmHeadProjReq){(ib), (wb), (ob), (id), (od), (ihd), (io), (ohs), (h), (rw), (sm)})
