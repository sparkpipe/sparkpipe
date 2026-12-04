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

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
static inline SparkGpuError LmTopkSmallLaunchC(uint32_t rows, const float *scores, uint32_t n, uint32_t k, uint32_t renormalise,
	uint32_t groups, uint32_t top_groups, uint32_t score_transform, uint32_t *out_indices, float *out_values,
	const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{
	if ( fault == 0 || n < k || n > LM_TOPK_SMALL_LIMIT ) return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( rows == 0u ) return SPARK_GPU_SUCCESS;
	if ( groups <= 1u && n <= 512u && k <= 32u )
		return RouteSkl2_route_topk_warp_256((rows + 7u) / 8u, 1u, 1u, 0u, 1u, stream,
			scores, logits_bf16, selection_bias, rows, n, k, score_transform, renormalise, mixture_scale, out_indices, out_values, fault);
	return RouteSkl2_route_topk_select_256(rows, 1u, 1u, 0u, 1u, stream,
		scores, logits_bf16, selection_bias, n, k, groups, top_groups, score_transform, renormalise, mixture_scale, out_indices, out_values, fault);
}
#endif
