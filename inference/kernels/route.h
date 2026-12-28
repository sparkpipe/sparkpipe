#pragma once

#include "inference/kernels/topk_warp.h"
#include "inference/kernels/route_skl2.h"
#include "runtime/launch.h"
#include <stdint.h>

#define LM_ROUTE_SMALL_MAX 64u

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)

typedef struct LmRouteBuildReq
{
	const uint32_t *route_expert;
	uint32_t *group_row_offset, *route_packed_row, *route_source_token;
	uint32_t *tile_prefix_up, *tile_prefix_down;
	uint32_t experts, rows, packed_rows, top_k;
	uint32_t output_dimension_up, output_dimension_down, tile_n_up, tile_n_down;
} LmRouteBuildReq;

typedef struct LmTopkRouteBuildReq
{
	const float *scores, *selection_bias;
	const uint16_t *logits_bf16;
	uint32_t *fault, *route_expert, *group_row_offset, *route_packed_row, *route_source_token;
	uint32_t *tile_prefix_up, *tile_prefix_down;
	float *route_weight, mixture_scale;
	uint32_t experts, k, renormalise, score_transform, rows, packed_rows;
	uint32_t output_dimension_up, output_dimension_down, tile_n;
} LmTopkRouteBuildReq;

static inline uint32_t LmRoutePtrsInvalid(const LmRouteBuildReq *r)
{
	if (r->route_expert == 0 || r->group_row_offset == 0 || r->route_packed_row == 0) {
		return 1u;
	}
	return (r->route_source_token == 0 || r->tile_prefix_up == 0 || r->tile_prefix_down == 0) ? 1u : 0u;
}

static inline uint32_t LmRouteDimsInvalid(const LmRouteBuildReq *r)
{
	if (r->rows == 0u || r->top_k == 0u || r->rows > UINT32_MAX / r->top_k) {
		return 1u;
	}
	if (r->packed_rows != r->rows * r->top_k) {
		return 1u;
	}
	if (r->output_dimension_up == 0u || r->output_dimension_down == 0u) {
		return 1u;
	}
	return (r->tile_n_up == 0u || r->tile_n_down == 0u) ? 1u : 0u;
}

static inline int32_t LmRouteBuildRun(const LmRouteBuildReq *r, SparkGpuStream stream)
{
	uint32_t tile_m;
	uint32_t tiles_up;
	uint32_t tiles_down;
	SparkGpuError err;
	if (LmRoutePtrsInvalid(r) != 0u || LmRouteDimsInvalid(r) != 0u) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	tile_m = LmLaunchGroupedTileM(r->rows, r->top_k, r->experts);
	tiles_up = (r->output_dimension_up + r->tile_n_up - 1u) / r->tile_n_up;
	tiles_down = (r->output_dimension_down + r->tile_n_down - 1u) / r->tile_n_down;
	err = RouteSkl2_route_build_generic_256(
		1u, 1u, 1u, 0u, 1u, stream,
		r->route_expert, r->packed_rows, r->top_k, r->experts,
		r->group_row_offset, r->route_packed_row, r->route_source_token,
		tile_m, tiles_up, r->tile_prefix_up, tiles_down, r->tile_prefix_down);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmTopkRouteBuildRun(const LmTopkRouteBuildReq *r, SparkGpuStream stream)
{
	SparkGpuError err;
	if (r->fault == 0 || r->experts < r->k) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	err = LmTopkRouteLaunchC(
		r->rows, r->k, r->renormalise, r->score_transform, r->scores, r->experts,
		r->route_expert, r->route_weight, r->selection_bias, r->logits_bf16,
		r->mixture_scale, r->fault, stream);
	if (err != SPARK_GPU_SUCCESS) {
		return LM_LAUNCH_ERR_LAUNCH;
	}
	return LmRouteBuildRun(&(const LmRouteBuildReq){
		r->route_expert, r->group_row_offset, r->route_packed_row, r->route_source_token,
		r->tile_prefix_up, r->tile_prefix_down, r->experts, r->rows, r->packed_rows, r->k,
		r->output_dimension_up, r->output_dimension_down, r->tile_n, r->tile_n }, stream);
}

#define LmRouteBuildC(exp, rexp, rws, prws, tk, gro, rpr, rst, odu, odd, tnu, tnd, tpu, tpd, sm) \
	LmRouteBuildRun(&(const LmRouteBuildReq){ \
		(rexp), (gro), (rpr), (rst), (tpu), (tpd), \
		(exp), (rws), (prws), (tk), (odu), (odd), (tnu), (tnd) }, (sm))

#define LmTopkRouteBuildC(ex, k, rn, tr, sc, sb, lb, mx, fl, rw, pr, re, wt, gr, rp, rs, du, dd, tn, pu, pd, sm) \
	LmTopkRouteBuildRun(&(const LmTopkRouteBuildReq){ \
		(sc), (sb), (lb), (fl), (re), (gr), (rp), (rs), (pu), (pd), (wt), (mx), \
		(ex), (k), (rn), (tr), (rw), (pr), (du), (dd), (tn) }, (sm))

static inline SparkGpuError LmDenseRowOffsetsLaunch(uint32_t *offsets, uint32_t rows, SparkGpuStream stream)
{
	return RouteSkl2_route_dense_offsets_32(1u, 1u, 1u, 0u, 1u, stream, offsets, rows);
}

#endif
