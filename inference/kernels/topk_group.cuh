#pragma once

#include <stdint.h>
#include "inference/kernels/topk.cuh"
#include "sparkpipe/spark_gpu.h"

static inline SparkGpuError LmTopkGroupLimitedLaunchC(uint32_t rows, uint32_t experts, uint32_t groups, uint32_t topk_groups, uint32_t topk,
	const float *logits, const float *selection_bias, uint32_t *out_indices, float *out_values, float scale, uint32_t *fault, SparkGpuStream stream)
{
	if ( rows == 0u || logits == 0 || out_indices == 0 || out_values == 0 || fault == 0 ||
		groups == 0u || experts % groups != 0u || experts / groups < 2u || topk_groups > groups || topk > topk_groups * (experts / groups) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2_route_topk_select_256(rows, 1u, 1u, 0u, 1u, stream,
		logits, (const uint16_t *)0, selection_bias, experts, topk, groups, topk_groups,
		LM_TOPK_SCORE_SIGMOID, 1u, scale, out_indices, out_values, fault);
#else
	(void)stream; (void)selection_bias; (void)scale;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#ifdef __cplusplus
template<uint32_t THREADS, uint32_t EXPERTS, uint32_t GROUPS, uint32_t TOPK_GROUPS, uint32_t TOPK>
static inline SparkGpuError LmTopkGroupLimitedLaunch(uint32_t rows, const float *logits, const float *selection_bias, uint32_t *out_indices,
	float *out_values, float scale, uint32_t *fault, SparkGpuStream stream)
{
	static_assert(EXPERTS % GROUPS == 0u && EXPERTS / GROUPS >= 2u && TOPK_GROUPS <= GROUPS && TOPK <= TOPK_GROUPS * (EXPERTS / GROUPS) &&
		THREADS % 32u == 0u && GROUPS <= THREADS, "groups tile the experts and every pick has a candidate");
	return LmTopkGroupLimitedLaunchC(rows, EXPERTS, GROUPS, TOPK_GROUPS, TOPK, logits, selection_bias, out_indices, out_values, scale, fault, stream);
}
#endif
