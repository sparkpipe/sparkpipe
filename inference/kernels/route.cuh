#pragma once

#include "inference/kernels/topk_warp.cuh"
#include "inference/kernels/route_skl2.cuh"
#include "runtime/launch.h"
#include <stdint.h>

#define LM_ROUTE_SMALL_MAX 64u

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
static inline int32_t LmRouteBuildC(uint32_t experts, const uint32_t *route_expert, uint32_t rows, uint32_t packed_rows,
	uint32_t top_k, uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token,
	uint32_t output_dimension_up, uint32_t output_dimension_down, uint32_t tile_n_up, uint32_t tile_n_down,
	uint32_t *tile_prefix_up, uint32_t *tile_prefix_down, SparkGpuStream stream)
{
	uint32_t tile_m, neuron_tiles_up, neuron_tiles_down;
	if ( route_expert == 0 || rows == 0u || top_k == 0u || rows > UINT32_MAX / top_k || packed_rows != rows * top_k ||
		group_row_offset == 0 || route_packed_row == 0 || route_source_token == 0 ||
		output_dimension_up == 0u || output_dimension_down == 0u || tile_n_up == 0u || tile_n_down == 0u ||
		tile_prefix_up == 0 || tile_prefix_down == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	tile_m = LmLaunchGroupedTileM(rows, top_k, experts);
	neuron_tiles_up = (output_dimension_up + tile_n_up - 1u) / tile_n_up;
	neuron_tiles_down = (output_dimension_down + tile_n_down - 1u) / tile_n_down;
	return RouteSkl2_route_build_generic_256(1u, 1u, 1u, 0u, 1u, stream,
		route_expert, packed_rows, top_k, experts, group_row_offset, route_packed_row,
		route_source_token, tile_m, neuron_tiles_up, tile_prefix_up, neuron_tiles_down, tile_prefix_down) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmTopkRouteBuildC(uint32_t experts, uint32_t k, uint32_t renormalise, uint32_t score_transform,
	const float *scores, const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault,
	uint32_t rows, uint32_t packed_rows, uint32_t *route_expert, float *route_weight, uint32_t *group_row_offset,
	uint32_t *route_packed_row, uint32_t *route_source_token, uint32_t output_dimension_up, uint32_t output_dimension_down,
	uint32_t tile_n, uint32_t *tile_prefix_up, uint32_t *tile_prefix_down, SparkGpuStream stream)
{
	if ( fault == 0 || experts < k ) return LM_LAUNCH_ERR_SHAPE;
	if ( LmTopkRouteLaunchC(rows, k, renormalise, score_transform, scores, experts, route_expert, route_weight,
			selection_bias, logits_bf16, mixture_scale, fault, stream) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return LmRouteBuildC(experts, route_expert, rows, packed_rows, k, group_row_offset, route_packed_row, route_source_token,
		output_dimension_up, output_dimension_down, tile_n, tile_n, tile_prefix_up, tile_prefix_down, stream);
}

static inline SparkGpuError LmDenseRowOffsetsLaunch(uint32_t *offsets, uint32_t rows, SparkGpuStream stream)
{
	return RouteSkl2_route_dense_offsets_32(1u, 1u, 1u, 0u, 1u, stream, offsets, rows);
}

#ifdef __cplusplus
template<uint32_t THREADS, uint32_t EXPERTS>
static inline int32_t LmRouteBuild(const uint32_t *re, uint32_t rows, uint32_t pr, uint32_t top_k, uint32_t *gro, uint32_t *rpr,
	uint32_t *rst, uint32_t odu, uint32_t odd, uint32_t tnu, uint32_t tnd, uint32_t *tpu, uint32_t *tpd, SparkGpuStream s)
{ (void)THREADS; return LmRouteBuildC(EXPERTS, re, rows, pr, top_k, gro, rpr, rst, odu, odd, tnu, tnd, tpu, tpd, s); }

template<uint32_t THREADS, uint32_t EXPERTS>
static inline int32_t LmRouteBuild(const uint32_t *re, uint32_t rows, uint32_t pr, uint32_t top_k, uint32_t *gro, uint32_t *rpr,
	uint32_t *rst, uint32_t odu, uint32_t odd, uint32_t tn, uint32_t *tpu, uint32_t *tpd, SparkGpuStream s)
{ (void)THREADS; return LmRouteBuildC(EXPERTS, re, rows, pr, top_k, gro, rpr, rst, odu, odd, tn, tn, tpu, tpd, s); }

template<uint32_t THREADS, uint32_t EXPERTS, uint32_t K, bool RENORMALISE, uint32_t SCORE_TRANSFORM>
static inline int32_t LmTopkRouteBuild(const float *sc, const float *sb, const uint16_t *lb, float ms, uint32_t *fl, uint32_t rows,
	uint32_t pr, uint32_t *re, float *rw, uint32_t *gro, uint32_t *rpr, uint32_t *rst, uint32_t odu, uint32_t odd, uint32_t tn,
	uint32_t *tpu, uint32_t *tpd, SparkGpuStream s)
{ (void)THREADS; return LmTopkRouteBuildC(EXPERTS, K, RENORMALISE ? 1u : 0u, SCORE_TRANSFORM, sc, sb, lb, ms, fl, rows, pr, re, rw, gro, rpr, rst, odu, odd, tn, tpu, tpd, s); }
#endif
#endif
