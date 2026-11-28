#pragma once

#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/route_skl2.cuh"
#include <stdint.h>

#define LM_TOPK_SCORE_IDENTITY 0u
#define LM_TOPK_SCORE_SIGMOID 1u
#define LM_TOPK_SCORE_SQRT_SOFTPLUS 2u
#define LM_TOPK_SMALL_LIMIT 1024u
#define LM_TOPK_SELECT_ROUNDS 16u
#define LM_TOPK_MAX_GROUPS 16u

template<uint32_t SCORE_TRANSFORM>
static __device__ __forceinline__ float LmTopkScore(const float *scores, const uint16_t *logits_bf16, uint64_t index)
{
	float value = logits_bf16 != 0
		? LmBf16ToFloat(logits_bf16[index])
		: scores[index];
	if ( SCORE_TRANSFORM == LM_TOPK_SCORE_SIGMOID )
		return(SparkMathSigmoidFast(value));
	if ( SCORE_TRANSFORM == LM_TOPK_SCORE_SQRT_SOFTPLUS )
		return(SparkMathSqrtSoftplus(value));
	return(value);
}

static __device__ __forceinline__ uint32_t LmTopkKey(float value)
{
	uint32_t bits = __float_as_uint(value);
	return(bits ^ ((bits >> 31u) ? 0xffffffffu : 0x80000000u));
}

static __device__ __forceinline__ uint32_t LmTopkRouteKey(float value)
{
	return((__float_as_uint(value) & 0x7f800000u) != 0x7f800000u ? LmTopkKey(value) : 0u);
}

static __device__ __forceinline__ void LmTopkRouteFault(uint32_t *fault, uint32_t kth_key)
{
	if ( kth_key == 0u )
		*(volatile uint32_t *)fault = 1u;
}

static __device__ __forceinline__ float LmTopkValue(uint32_t key)
{
	uint32_t bits = key ^ ((key >> 31u) ? 0x80000000u : 0xffffffffu);
	return(__uint_as_float(bits));
}

#if defined(LM_HOST_CUDA_PRELUDE)
#include "tests/host_cuda/route_host_skl2_emu.cuh"
#elif defined(__CUDACC__)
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
