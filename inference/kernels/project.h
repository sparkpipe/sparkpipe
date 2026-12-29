#pragma once
#include "runtime/gemm.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/attn.h"
#include <math.h>
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"
#define LM_PER_HEAD_SPLIT_OUTPUTS 16u
#define LM_SP2_P const uint16_t *f, uint16_t *a, uint16_t *b, uint32_t r, uint32_t w1, uint32_t w2, SparkGpuStream sm
static inline SparkGpuError lm_split2_rows(LM_SP2_P)
{
	if (!r)
		return SPARK_GPU_SUCCESS;
	return LinearSkl2_std_proj_split2_256(r, 1u, 1u, 0u, 1u, sm, f, a, b, r, w1, w2 ? w2 : w1);
}
#define LmSplit2RowsLaunch lm_split2_rows
#define LM_QKV_P const uint16_t *f, uint16_t *q, uint16_t *k, uint16_t *v, uint16_t *b, \
	uint32_t r, uint32_t qk, uint32_t vd, uint32_t h, uint32_t fr, SparkGpuStream sm
static inline SparkGpuError lm_split_qkvb(LM_QKV_P)
{
	if (!r)
		return SPARK_GPU_SUCCESS;
	return LinearSkl2_std_proj_split_qkvb_256(r, 1u, 1u, 0u, 1u, sm, f, q, k, v, b, r, qk, vd, h, fr);
}
#define LmSplitQkvbLaunch lm_split_qkvb
#define LM_RHD_P LmRopePairing pr, LmRopeRounding rn, const uint16_t *ib, uint16_t *ob, const uint32_t *ps, \
	const float *tb, uint32_t h, uint32_t ih, uint32_t io, uint32_t oh, uint32_t oo, uint32_t rd, \
	float th, float sc, uint32_t rw, SparkGpuStream sm
static inline SparkGpuError lm_rope_head_disp(LM_RHD_P)
{
	if (!rw || !h)
		return SPARK_GPU_SUCCESS;
	if (!rd || (rd & 1u) || !isfinite(sc))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (!tb && (!isfinite(th) || th <= 0.0f))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (io > ih || rd > ih - io || oo > oh || rd > oh - oo)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	float l2 = tb ? 0.0f : log2f(th), iv = 2.0f / (float)rd;
	if (pr == LM_ROPE_INTERLEAVED)
		return rn == LM_ROPE_ROUNDED_TERMS
			? LinearSkl2_std_proj_rope_inter_rt_256(rw, h, 1u, 0u, 1u, sm, ib, ob, ps,
				tb, h, ih, io, oh, oo, rd, l2, iv, sc)
			: LinearSkl2_std_proj_rope_inter_fp32_256(rw, h, 1u, 0u, 1u, sm, ib, ob, ps,
				tb, h, ih, io, oh, oo, rd, l2, iv, sc);
	return rn == LM_ROPE_ROUNDED_TERMS
		? LinearSkl2_std_proj_rope_half_rt_256(rw, h, 1u, 0u, 1u, sm, ib, ob, ps,
				tb, h, ih, io, oh, oo, rd, l2, iv, sc)
		: LinearSkl2_std_proj_rope_half_fp32_256(rw, h, 1u, 0u, 1u, sm, ib, ob, ps,
				tb, h, ih, io, oh, oo, rd, l2, iv, sc);
}
#define LmRopePerHeadDispatchC lm_rope_head_disp
#define LM_RHL_P LmRopePairing pr, LmRopeRounding rn, uint16_t *rb, const uint32_t *ps, uint32_t h, \
	uint32_t hd, uint32_t rd, float th, const float *tb, float sc, uint32_t ro, uint32_t rw, SparkGpuStream sm
static inline SparkGpuError lm_rope_head_run(LM_RHL_P)
{
	if (!rw || !h)
		return SPARK_GPU_SUCCESS;
	if (ro == 0xffffffffu && rd > hd)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	uint32_t o = ro == 0xffffffffu ? hd - rd : ro;
	return lm_rope_head_disp(pr, rn, rb, rb, ps, tb, h, hd, o, hd, o, rd, th, sc, rw, sm);
}
#define LmRopePerHeadLaunchC lm_rope_head_run
#define LM_RHE_P LmRopePairing pr, uint32_t ut, LmRopeRounding rn, const uint16_t *ib, uint16_t *ob, \
	const uint32_t *ps, uint32_t h, uint32_t ih, uint32_t io, uint32_t rd, float th, const float *tb, \
	uint32_t os, uint32_t oo, uint32_t rw, SparkGpuStream sm
static inline SparkGpuError lm_extract_rope_head(LM_RHE_P)
{
	if (ut && !tb && rw && h)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return lm_rope_head_disp(pr, rn, ib, ob, ps, ut ? tb : 0, h, ih, io, os ? os : rd, oo, rd, th, 1.0f, rw, sm);
}
#define LmExtractRopePerHeadLaunchC lm_extract_rope_head
#define LM_HPR_P uint32_t id, uint32_t od, uint32_t ih, uint32_t io, uint32_t os, const uint16_t *ib, \
	const uint16_t *wb, uint16_t *ob, uint32_t h, uint32_t rw, SparkGpuStream sm
static inline SparkGpuError lm_head_proj_rows(LM_HPR_P)
{
	if (!rw || !h)
		return SPARK_GPU_SUCCESS;
	return LinearSkl2_std_proj_head_gemv_128((od + 15u) / 16u, h, (rw + 7u) / 8u, 0u, 1u, sm,
		ib, wb, ob, h, rw, id, od, ih, io, os);
}
#define LmPerHeadProjectRowsLaunchC lm_head_proj_rows
