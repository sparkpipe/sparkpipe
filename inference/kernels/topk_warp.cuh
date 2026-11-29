#pragma once

#include "inference/kernels/topk.cuh"

#define LM_TOPK_WARP_PER_LANE 16u
#define LM_TOPK_WARPS 8u
#define LM_TOPK_WARPS_PER_LANE 4u

template<uint32_t THREADS, uint32_t K, bool RENORMALISE, uint32_t SCORE_TRANSFORM>
static SparkGpuError LmTopkRouteLaunch(uint32_t rows, const float *scores, uint32_t n, uint32_t *out_indices, float *out_values, const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{
	if ( fault == 0 || n < K || n > LM_TOPK_SMALL_LIMIT )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( rows == 0u )
		return(SPARK_GPU_SUCCESS);
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2Launch(ROUTESKL2_route_topk_select_256, dim3(rows), 256u, stream,
		scores, logits_bf16, selection_bias, n, K, 1u, 1u, SCORE_TRANSFORM,
		RENORMALISE ? 1u : 0u, mixture_scale, out_indices, out_values, fault);
#else
	(void)scores; (void)out_indices; (void)out_values; (void)selection_bias; (void)logits_bf16; (void)mixture_scale; (void)stream;
	return(SPARK_GPU_ERROR_NOT_SUPPORTED);
#endif
}
