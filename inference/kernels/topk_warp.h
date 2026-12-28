#pragma once

#include "inference/kernels/topk.h"

#define LM_TOPK_WARP_PER_LANE 16u
#define LM_TOPK_WARPS 8u
#define LM_TOPK_WARPS_PER_LANE 4u

static inline SparkGpuError LmTopkRouteRun(const LmTopkSmallReq *r, SparkGpuStream stream)
{
	if (r->fault == 0 || r->n < r->k || r->n > LM_TOPK_SMALL_LIMIT) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	if (r->rows == 0u) {
		return SPARK_GPU_SUCCESS;
	}
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	return LmTopkSmallRun(r, stream);
#else
	(void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#define LmTopkRouteLaunchC(rws, k, ren, tr, sc, n, idx, val, bias, lbf, mix, flt, sm) \
	LmTopkRouteRun(&(const LmTopkSmallReq){ \
		(sc), (bias), (lbf), (idx), (flt), (val), (mix), \
		(rws), (n), (k), (ren), 1u, 1u, (tr) }, (sm))
