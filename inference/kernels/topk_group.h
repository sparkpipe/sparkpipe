#pragma once

#include <stdint.h>
#include "inference/kernels/topk.h"
#include "sparkpipe/spark_gpu.h"

typedef struct LmTopkGroupReq
{
	const float *logits, *selection_bias;
	uint32_t *out_indices, *fault;
	float *out_values, scale;
	uint32_t rows, experts, groups, topk_groups, topk;
} LmTopkGroupReq;

static inline uint32_t LmTopkGroupPtrsBad(const LmTopkGroupReq *r)
{
	if (r->rows == 0u || r->logits == 0 || r->fault == 0) {
		return 1u;
	}
	return (r->out_indices == 0 || r->out_values == 0) ? 1u : 0u;
}

static inline uint32_t LmTopkGroupDimsBad(const LmTopkGroupReq *r)
{
	if (r->groups == 0u || (r->experts % r->groups) != 0u || (r->experts / r->groups) < 2u) {
		return 1u;
	}
	return (r->topk_groups > r->groups || r->topk > r->topk_groups * (r->experts / r->groups)) ? 1u : 0u;
}

static inline SparkGpuError LmTopkGroupRun(const LmTopkGroupReq *r, SparkGpuStream stream)
{
	if (LmTopkGroupPtrsBad(r) != 0u || LmTopkGroupDimsBad(r) != 0u) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	return RouteSkl2_route_topk_select_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->logits, (const uint16_t *)0, r->selection_bias, r->experts, r->topk, r->groups, r->topk_groups,
		LM_TOPK_SCORE_SIGMOID, 1u, r->scale, r->out_indices, r->out_values, r->fault);
#else
	(void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#define LmTopkGroupLimitedLaunchC(rws, exp, grp, tgrp, tk, lg, sb, idx, val, sc, flt, sm) \
	LmTopkGroupRun(&(const LmTopkGroupReq){ \
		(lg), (sb), (idx), (flt), (val), (sc), (rws), (exp), (grp), (tgrp), (tk) }, (sm))
