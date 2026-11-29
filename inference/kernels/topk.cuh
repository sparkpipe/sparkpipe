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
template<uint32_t THREADS, uint32_t K, bool RENORMALISE = false, uint32_t GROUPS = 1u, uint32_t TOP_GROUPS = 1u, uint32_t SCORE_TRANSFORM = LM_TOPK_SCORE_IDENTITY>
static inline SparkGpuError LmTopkSmallLaunch(uint32_t rows, const float *scores, uint32_t n, uint32_t *out_indices, float *out_values, const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{
	if ( fault == 0 || n < K || n > LM_TOPK_SMALL_LIMIT )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( rows == 0u )
		return(SPARK_GPU_SUCCESS);
	return RouteSkl2Launch(ROUTESKL2_route_topk_select_256, dim3(rows), 256u, stream,
		scores, logits_bf16, selection_bias, n, K, GROUPS, TOP_GROUPS, SCORE_TRANSFORM,
		RENORMALISE ? 1u : 0u, mixture_scale, out_indices, out_values, fault);
}
#endif
