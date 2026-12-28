#pragma once

#include <stdint.h>

#include "inference/kernels/norm_skl2.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define LM_HC_MIX_LANES 256u
#define LM_HC_MIX_SLICE 32u
#define LM_HC_MIX_LOADERS 128u
#define LM_HC_MIX_SPLIT_ROWS 16u
#define LM_HC_SINKHORN_THREADS 256u
#define LM_HC_SINKHORN_WARPS (LM_HC_SINKHORN_THREADS / 32u)
#define LM_HC_SINKHORN_MIX(streams) ((2u + (streams)) * (streams))
#define LM_HC_SINKHORN_TASKS(streams) (LM_HC_SINKHORN_MIX(streams) + 1u)
#define LM_HC_SINKHORN_PARTIALS(streams) ((LM_HC_SINKHORN_MIX(streams) + 1u) * LM_HC_SINKHORN_WARPS)

static inline uint64_t LmHcMixPartialBytes(uint64_t rows, uint32_t mixes)
{
	const uint64_t cap = rows < LM_HC_MIX_SPLIT_ROWS ? rows : LM_HC_MIX_SPLIT_ROWS;
	return cap * (mixes + 1u) * LM_HC_MIX_LANES * sizeof(float);
}

typedef struct LmHcMixReq
{
	const uint16_t *streams;
	const float *fn, *scale, *base;
	float *partial, *post;
	uint16_t *mixed;
	uint32_t streams_count, mixes, width, rows;
	float norm_epsilon, hc_epsilon, magnitude;
} LmHcMixReq;

typedef struct LmHcSinkReq
{
	const uint16_t *streams;
	const float *fn, *scale, *base;
	float *partials, *pre, *post, *comb;
	uint32_t rows, width, iterations;
	float rms_epsilon, epsilon;
} LmHcSinkReq;

typedef struct LmHcPostReq
{
	const uint16_t *primary_bf16, *secondary_bf16;
	const float *coeff_a, *coeff_b;
	uint16_t *dst_bf16;
	uint32_t dep, gx, gy, rows, width;
} LmHcPostReq;

static inline SparkGpuError LmHcMixRun(const LmHcMixReq *r, SparkGpuStream stream)
{
	const uint32_t flat = r->streams_count * r->width;
	const uint32_t row_blocks = (r->width + LM_HC_MIX_LANES - 1u) / LM_HC_MIX_LANES;
	for (uint32_t row0 = 0u; row0 < r->rows; row0 += LM_HC_MIX_SPLIT_ROWS) {
		const uint32_t rem = r->rows - row0;
		const uint32_t chunk = rem < LM_HC_MIX_SPLIT_ROWS ? rem : LM_HC_MIX_SPLIT_ROWS;
		const uint16_t *st = r->streams + (uint64_t)row0 * flat;
		float *po = r->post != 0 ? r->post + (uint64_t)row0 * r->streams_count : (float *)0;
		uint16_t *mx = r->mixed + (uint64_t)row0 * r->width;
		SparkGpuError err = NormSkl2_hc_mix_dot_128(
			r->mixes + 1u, LM_HC_MIX_LANES / LM_HC_MIX_SLICE, chunk, 0u, 1u, stream,
			st, r->fn, r->partial, r->mixes + 1u, flat);
		if (err != SPARK_GPU_SUCCESS) {
			return err;
		}
		err = NormSkl2_hc_mix_row_256(
			row_blocks, chunk, 1u, 0u, 1u, stream,
			st, r->partial, r->base, r->scale, po, mx,
			r->streams_count, r->mixes, r->width, r->norm_epsilon, r->hc_epsilon, r->magnitude);
		if (err != SPARK_GPU_SUCCESS) {
			return err;
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline int32_t LmHcSinkRun(const LmHcSinkReq *r, SparkGpuStream stream)
{
	if (NormSkl2_hc_sinkhorn_partial_4_256(
			8u, (r->rows + 15u) / 16u, 1u, 0u, 1u, stream,
			r->streams, r->fn, r->partials, r->width, r->rows) != SPARK_GPU_SUCCESS) {
		return LM_LAUNCH_ERR_LAUNCH;
	}
	if (NormSkl2_hc_sinkhorn_row_4_32(
			r->rows, 1u, 1u, 0u, 1u, stream,
			r->partials, r->scale, r->base, r->pre, r->post, r->comb,
			r->width, r->rms_epsilon, r->iterations, r->epsilon) != SPARK_GPU_SUCCESS) {
		return LM_LAUNCH_ERR_LAUNCH;
	}
	return LM_LAUNCH_OK;
}

static inline SparkGpuError LmHcCollapseRun(const LmHcPostReq *r, SparkGpuStream stream)
{
	return NormSkl2_hc_collapse_4_256(
		r->gx, r->rows, 1u, 0u, r->dep, stream,
		r->primary_bf16, r->coeff_a, r->dst_bf16, r->width);
}

static inline SparkGpuError LmHcPostRun(const LmHcPostReq *r, SparkGpuStream stream)
{
	return NormSkl2_hc_post_bf16_4_256(
		r->rows, r->gy, 1u, 0u, r->dep, stream,
		r->primary_bf16, r->secondary_bf16, r->coeff_a, r->coeff_b,
		r->dst_bf16, r->rows, r->width);
}

static inline SparkGpuError LmHcPostSrcRun(const LmHcPostReq *r, SparkGpuStream stream)
{
	return NormSkl2_draft_ds41_hc_post_256(
		(r->width + 255u) / 256u, r->rows, 1u, 0u, r->dep, stream,
		r->primary_bf16, r->dst_bf16, r->coeff_a, r->coeff_b, r->dst_bf16, r->width);
}

#define LmHcMixC(sc, mx, wd, st, fn, scl, bs, prt, pst, mxd, rws, neps, heps, mag, sm) \
	LmHcMixRun(&(const LmHcMixReq){ \
		(st), (fn), (scl), (bs), (prt), (pst), (mxd), \
		(sc), (mx), (wd), (rws), (neps), (heps), (mag) }, (sm))

#define LmHcSinkhornMixes4C(st, fn, scl, bs, prt, pre, pst, cmb, rws, wd, reps, it, eps, sm) \
	LmHcSinkRun(&(const LmHcSinkReq){ \
		(st), (fn), (scl), (bs), (prt), (pre), (pst), (cmb), \
		(rws), (wd), (it), (reps), (eps) }, (sm))

#define LmHcCollapse4C(dep, bx, rws, sm, st, pre, out, wd) \
	LmHcCollapseRun(&(const LmHcPostReq){ \
		(st), 0, (pre), 0, (out), (dep), (bx), 1u, (rws), (wd) }, (sm))

#define LmHcPostBf16_4C(dep, rws, by, sm, out, snap, pst, cmb, dst, wd) \
	LmHcPostRun(&(const LmHcPostReq){ \
		(out), (snap), (pst), (cmb), (dst), (dep), 1u, (by), (rws), (wd) }, (sm))

#define LmHcPostF32SourceMajor4C(dep, rws, sm, sub, pst, cmb, dst, wd) \
	LmHcPostSrcRun(&(const LmHcPostReq){ \
		(sub), 0, (pst), (cmb), (dst), (dep), 1u, 1u, (rws), (wd) }, (sm))
