#pragma once

#include <math.h>
#include <stdint.h>
#include "inference/kernels/route_skl2.h"

#define LM_MOE_LOCAL_MAX_TOPK 32u

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)

typedef struct LmRouteLocalReq
{
	uint32_t *route_expert;
	float *route_weight;
	uint32_t *route_global;
	uint32_t routes, first_expert, local_experts;
} LmRouteLocalReq;

typedef struct LmSwigluPackReq
{
	const uint16_t *gate, *up;
	const float *weight;
	uint16_t *output;
	uint32_t rows, width;
	float limit;
} LmSwigluPackReq;

typedef struct LmMoeFinalReq
{
	const uint16_t *packed, *shared;
	const uint32_t *route_packed_row, *route_expert;
	const float *route_weight;
	uint16_t *output;
	uint32_t rows, top_k, local_experts, width, weighted;
} LmMoeFinalReq;

static inline uint32_t LmMoeWidthBlocks(uint32_t width)
{
	const uint32_t units = (width & 7u) == 0u ? (width >> 3u) : width;
	return (units + 255u) / 256u;
}

static inline SparkGpuError LmRouteLocalRun(const LmRouteLocalReq *r, SparkGpuStream stream)
{
	if (r->routes == 0u) {
		return SPARK_GPU_SUCCESS;
	}
	return RouteSkl2_route_local_256(
		(r->routes + 255u) / 256u, 1u, 1u, 0u, 1u, stream,
		r->route_expert, r->route_weight, r->route_global,
		r->routes, r->first_expert, r->local_experts);
}

static inline SparkGpuError LmPackedRouteWeightLaunch(
	const uint32_t *route_packed_row,
	const float *route_weight,
	float *packed_weight,
	uint32_t routes,
	SparkGpuStream stream)
{
	if (routes == 0u) {
		return SPARK_GPU_SUCCESS;
	}
	return RouteSkl2_route_packed_weight_256(
		(routes + 255u) / 256u, 1u, 1u, 0u, 1u, stream,
		route_packed_row, route_weight, packed_weight, routes);
}

static inline uint32_t LmMoeGridBlocks(uint32_t rows, uint32_t width)
{
	return (rows == 0u || width == 0u) ? 0u : LmMoeWidthBlocks(width);
}

static inline SparkGpuError LmSwigluPackedRun(const LmSwigluPackReq *r, SparkGpuStream stream)
{
	const uint32_t gx = LmMoeGridBlocks(r->rows, r->width);
	return gx == 0u ? SPARK_GPU_SUCCESS : RouteSkl2_route_act_packed_256(
		gx, r->rows, 1u, 0u, 1u, stream,
		r->gate, r->up, r->weight, r->output, r->width, 0u, r->limit);
}

static inline SparkGpuError LmRouterSoftmaxRun(
	const uint16_t *logits,
	float *probs,
	uint32_t rows,
	uint32_t width,
	SparkGpuStream stream)
{
	if (rows == 0u) {
		return SPARK_GPU_SUCCESS;
	}
	return RouteSkl2_route_softmax_bf16_256(rows, 1u, 1u, 0u, 1u, stream, logits, probs, width);
}

#define LmRouterSoftmaxLaunchC LmRouterSoftmaxRun

static inline SparkGpuError LmMoeFinalRun(const LmMoeFinalReq *r, SparkGpuStream stream)
{
	const uint32_t gx = LmMoeGridBlocks(r->rows, r->width);
	return gx == 0u ? SPARK_GPU_SUCCESS : RouteSkl2_route_moe_finalize_256(
		gx, r->rows, 1u, 0u, 1u, stream,
		r->packed, r->route_packed_row, r->route_expert, r->route_weight,
		r->shared, r->output, r->top_k, r->local_experts, r->width, r->weighted);
}

#define LmRouteLocalLaunch(re, rw, rg, rts, fe, le, sm) \
	LmRouteLocalRun(&(const LmRouteLocalReq){ (re), (rw), (rg), (rts), (fe), (le) }, (sm))

#define LmSwigluPackedLaunch(gt, up, wt, out, rws, wd, lim, sm) \
	LmSwigluPackedRun(&(const LmSwigluPackReq){ (gt), (up), (wt), (out), (rws), (wd), (lim) }, (sm))

#define LmMoeLocalWeightedFinalizeLaunch(pk, rpr, re, rw, sh, out, rws, tk, le, wd, sm) \
	LmMoeFinalRun(&(const LmMoeFinalReq){ \
		(pk), (sh), (rpr), (re), (rw), (out), (rws), (tk), (le), (wd), 1u }, (sm))

#define LmMoeLocalFinalizeLaunch(pk, rpr, re, sh, out, rws, tk, le, wd, sm) \
	LmMoeFinalRun(&(const LmMoeFinalReq){ \
		(pk), (sh), (rpr), (re), (const float *)0, (out), (rws), (tk), (le), (wd), 0u }, (sm))

#endif
