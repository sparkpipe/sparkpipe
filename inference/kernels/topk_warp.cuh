#pragma once

#include "inference/kernels/topk.cuh"

#define LM_TOPK_WARP_PER_LANE 16u
#define LM_TOPK_WARPS 8u
#define LM_TOPK_WARPS_PER_LANE 4u

static inline SparkGpuError LmTopkRouteLaunchC(uint32_t rows, uint32_t k, uint32_t renormalise, uint32_t score_transform,
	const float *scores, uint32_t n, uint32_t *out_indices, float *out_values, const float *selection_bias,
	const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{
	if ( fault == 0 || n < k || n > LM_TOPK_SMALL_LIMIT ) return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( rows == 0u ) return SPARK_GPU_SUCCESS;
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2_route_topk_select_256(rows, 1u, 1u, 0u, 1u, stream,
		scores, logits_bf16, selection_bias, n, k, 1u, 1u, score_transform, renormalise, mixture_scale, out_indices, out_values, fault);
#else
	(void)scores; (void)out_indices; (void)out_values; (void)selection_bias; (void)logits_bf16; (void)mixture_scale; (void)stream; (void)renormalise; (void)score_transform;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#ifdef __cplusplus
template<uint32_t THREADS, uint32_t K, bool RENORMALISE, uint32_t SCORE_TRANSFORM>
static inline SparkGpuError LmTopkRouteLaunch(uint32_t rows, const float *scores, uint32_t n, uint32_t *out_indices, float *out_values, const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{ (void)THREADS; return LmTopkRouteLaunchC(rows, K, RENORMALISE ? 1u : 0u, SCORE_TRANSFORM, scores, n, out_indices, out_values, selection_bias, logits_bf16, mixture_scale, fault, stream); }
#endif
