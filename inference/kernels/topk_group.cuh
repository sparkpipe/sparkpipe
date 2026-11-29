#pragma once

#include <stdint.h>
#include "inference/kernels/topk.cuh"
#include "sparkpipe/spark_gpu.h"

template<uint32_t THREADS, uint32_t EXPERTS, uint32_t GROUPS, uint32_t TOPK_GROUPS, uint32_t TOPK>
static inline SparkGpuError LmTopkGroupLimitedLaunch(uint32_t rows, const float *logits, const float *selection_bias, uint32_t *out_indices,
	float *out_values, float scale, uint32_t *fault, SparkGpuStream stream)
{
	static_assert(EXPERTS % GROUPS == 0u && EXPERTS / GROUPS >= 2u && TOPK_GROUPS <= GROUPS && TOPK <= TOPK_GROUPS * (EXPERTS / GROUPS) &&
		THREADS % 32u == 0u && GROUPS <= THREADS, "groups tile the experts and every pick has a candidate");
	if ( rows == 0u || logits == 0 || out_indices == 0 || out_values == 0 || fault == 0 )
		return SPARK_GPU_ERROR_INVALID_VALUE;
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2Launch(ROUTESKL2_route_topk_select_256, dim3(rows), 256u, stream,
		logits, (const uint16_t *)0, selection_bias, EXPERTS, TOPK, GROUPS, TOPK_GROUPS,
		LM_TOPK_SCORE_SIGMOID, 1u, scale, out_indices, out_values, fault);
#else
	(void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}
