#pragma once

#include "inference/kernels/norm.cuh"
#include "inference/kernels/route_skl2.cuh"
#include <stdint.h>

#define LM_TOPK_SCORE_IDENTITY 0u
#define LM_TOPK_SCORE_SIGMOID 1u
#define LM_TOPK_SCORE_SQRT_SOFTPLUS 2u
#define LM_TOPK_SMALL_LIMIT 1024u
#define LM_TOPK_SELECT_ROUNDS 16u
#define LM_TOPK_MAX_GROUPS 16u

#if defined(LM_HOST_CUDA_PRELUDE)
#include "tests/host_cuda/route_host_skl2_emu.cuh"
#elif (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH))
static inline SparkGpuError LmTopkSmallLaunchC(uint32_t rows, const float *scores, uint32_t n, uint32_t k, uint32_t renormalise,
	uint32_t groups, uint32_t top_groups, uint32_t score_transform, uint32_t *out_indices, float *out_values,
	const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{
	if ( fault == 0 || n < k || n > LM_TOPK_SMALL_LIMIT ) return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( rows == 0u ) return SPARK_GPU_SUCCESS;
	return RouteSkl2_route_topk_select_256(rows, 1u, 1u, 0u, 1u, stream,
		scores, logits_bf16, selection_bias, n, k, groups, top_groups, score_transform, renormalise, mixture_scale, out_indices, out_values, fault);
}
#ifdef __cplusplus
template<uint32_t THREADS, uint32_t K, bool RENORMALISE = false, uint32_t GROUPS = 1u, uint32_t TOP_GROUPS = 1u, uint32_t SCORE_TRANSFORM = LM_TOPK_SCORE_IDENTITY>
static inline SparkGpuError LmTopkSmallLaunch(uint32_t rows, const float *scores, uint32_t n, uint32_t *out_indices, float *out_values, const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{ (void)THREADS; return LmTopkSmallLaunchC(rows, scores, n, K, RENORMALISE ? 1u : 0u, GROUPS, TOP_GROUPS, SCORE_TRANSFORM, out_indices, out_values, selection_bias, logits_bf16, mixture_scale, fault, stream); }
#endif
#endif
