#pragma once

#include <stdint.h>
#include <math.h>
#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/dtype.cuh"
#include "inference/kernels/vec.cuh"
#include "inference/kernels/route_skl2.cuh"

#define LM_MOE_LOCAL_MAX_TOPK 32u

#ifdef __CUDACC__
static __device__ __forceinline__ void LmPackedRouteWeight(const uint32_t *route_packed_row, const float *route_weight, float *packed_weight, uint32_t routes, uint32_t route)
{
	if ( route < routes ) packed_weight[route_packed_row[route]] = route_weight[route];
}

static __device__ __forceinline__ uint16_t LmSwigluPackedValue(uint16_t gate, uint16_t up, float weight, float limit)
{
	return(LmFloatToBf16(SparkMathGateLimitedGlu(LmBf16ToFloat(gate), LmBf16ToFloat(up), limit) * weight));
}

#ifndef LM_HOST_CUDA_PRELUDE
static inline SparkGpuError LmRouteLocalLaunch(uint32_t *route_expert, float *route_weight, uint32_t *route_global, uint32_t routes, uint32_t first_expert, uint32_t local_experts, SparkGpuStream stream)
{
	if ( routes == 0u ) return SPARK_GPU_SUCCESS;
	return RouteSkl2Launch(ROUTESKL2_route_local_256, dim3((routes + 255u) / 256u), 256u, stream, route_expert, route_weight, route_global, routes, first_expert, local_experts);
}

static inline SparkGpuError LmPackedRouteWeightLaunch(const uint32_t *route_packed_row, const float *route_weight, float *packed_weight, uint32_t routes, SparkGpuStream stream)
{
	if ( routes == 0u ) return SPARK_GPU_SUCCESS;
	return RouteSkl2Launch(ROUTESKL2_route_packed_weight_256, dim3((routes + 255u) / 256u), 256u, stream, route_packed_row, route_weight, packed_weight, routes);
}

static inline SparkGpuError LmSwigluPackedLaunch(const uint16_t *gate, const uint16_t *up, const float *weight, uint16_t *output, uint32_t rows, uint32_t width, float limit, SparkGpuStream stream)
{
	if ( rows == 0u || width == 0u ) return SPARK_GPU_SUCCESS;
	const uint32_t blocks = (width & 7u) == 0u ? (((width >> 3u) + 255u) / 256u) : ((width + 255u) / 256u);
	return RouteSkl2Launch(ROUTESKL2_route_act_packed_256, dim3(blocks, rows), 256u, stream, gate, up, weight, output, width, 0u, limit);
}

static inline SparkGpuError LmGeluTanhPackedLaunch(const uint16_t *gate, const uint16_t *up, const float *weight, uint16_t *output, uint32_t rows, uint32_t width, SparkGpuStream stream)
{
	if ( rows == 0u || width == 0u ) return SPARK_GPU_SUCCESS;
	const uint32_t blocks = (width & 7u) == 0u ? (((width >> 3u) + 255u) / 256u) : ((width + 255u) / 256u);
	return RouteSkl2Launch(ROUTESKL2_route_act_packed_256, dim3(blocks, rows), 256u, stream, gate, up, weight, output, width, 1u, 0.0f);
}

template<uint32_t THREADS, uint32_t WIDTH>
static inline SparkGpuError LmRouterSoftmaxLaunch(const uint16_t *logits, float *probs, uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u ) return SPARK_GPU_SUCCESS;
	return RouteSkl2Launch(ROUTESKL2_route_softmax_bf16_256, dim3(rows), 256u, stream, logits, probs, WIDTH);
}

static inline SparkGpuError LmMoeLocalWeightedFinalizeLaunch(const uint16_t *packed, const uint32_t *route_packed_row, const uint32_t *route_expert, const float *route_weight, const uint16_t *shared, uint16_t *output, uint32_t rows, uint32_t top_k, uint32_t local_experts, uint32_t width, SparkGpuStream stream)
{
	if ( rows == 0u || width == 0u ) return SPARK_GPU_SUCCESS;
	const uint32_t blocks = (width & 7u) == 0u ? (((width >> 3u) + 255u) / 256u) : ((width + 255u) / 256u);
	return RouteSkl2Launch(ROUTESKL2_route_moe_finalize_256, dim3(blocks, rows), 256u, stream, packed, route_packed_row, route_expert, route_weight, shared, output, top_k, local_experts, width, 1u);
}

static inline SparkGpuError LmMoeLocalFinalizeLaunch(const uint16_t *packed, const uint32_t *route_packed_row, const uint32_t *route_expert, const uint16_t *shared, uint16_t *output, uint32_t rows, uint32_t top_k, uint32_t local_experts, uint32_t width, SparkGpuStream stream)
{
	if ( rows == 0u || width == 0u ) return SPARK_GPU_SUCCESS;
	const uint32_t blocks = (width & 7u) == 0u ? (((width >> 3u) + 255u) / 256u) : ((width + 255u) / 256u);
	return RouteSkl2Launch(ROUTESKL2_route_moe_finalize_256, dim3(blocks, rows), 256u, stream, packed, route_packed_row, route_expert, (const float *)0, shared, output, top_k, local_experts, width, 0u);
}
#endif
#endif
