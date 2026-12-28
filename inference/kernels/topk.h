#pragma once

#include "inference/kernels/norm.h"
#include "inference/kernels/route_skl2.h"
#include <stdint.h>

#define LM_TOPK_SCORE_IDENTITY 0u
#define LM_TOPK_SCORE_SIGMOID 1u
#define LM_TOPK_SCORE_SQRT_SOFTPLUS 2u
#define LM_TOPK_SMALL_LIMIT 1024u
#define LM_TOPK_SELECT_ROUNDS 16u
#define LM_TOPK_MAX_GROUPS 16u

typedef struct LmTopkSmallReq
{
	const float *scores, *selection_bias;
	const uint16_t *logits_bf16;
	uint32_t *out_indices, *fault;
	float *out_values, mixture_scale;
	uint32_t rows, n, k, renormalise, groups, top_groups, score_transform;
} LmTopkSmallReq;

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
static inline SparkGpuError LmTopkSmallRun(const LmTopkSmallReq *r, SparkGpuStream stream)
{
	if (r->fault == 0 || r->n < r->k || r->n > LM_TOPK_SMALL_LIMIT) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	if (r->rows == 0u) {
		return SPARK_GPU_SUCCESS;
	}
	if (r->groups <= 1u && r->n <= 512u && r->k <= 32u) {
		return RouteSkl2_route_topk_warp_256(
			(r->rows + 7u) / 8u, 1u, 1u, 0u, 1u, stream,
			r->scores, r->logits_bf16, r->selection_bias, r->rows, r->n, r->k,
			r->score_transform, r->renormalise, r->mixture_scale,
			r->out_indices, r->out_values, r->fault);
	}
	return RouteSkl2_route_topk_select_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->scores, r->logits_bf16, r->selection_bias, r->n, r->k,
		r->groups, r->top_groups, r->score_transform, r->renormalise,
		r->mixture_scale, r->out_indices, r->out_values, r->fault);
}

#define LmTopkSmallLaunchC(rws, sc, n, k, ren, grp, tgrp, tr, idx, val, bias, lbf, mix, flt, sm) \
	LmTopkSmallRun(&(const LmTopkSmallReq){ \
		(sc), (bias), (lbf), (idx), (flt), (val), (mix), \
		(rws), (n), (k), (ren), (grp), (tgrp), (tr) }, (sm))
#endif
