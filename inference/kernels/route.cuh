#pragma once

#include "inference/kernels/topk_warp.cuh"
#include "inference/kernels/route_skl2.cuh"
#include "runtime/launch.h"
#include <stdint.h>

#define LM_ROUTE_SMALL_MAX 64u

static __device__ __forceinline__ uint32_t LmRouteSourceRow(const uint32_t *source_row_map, uint32_t packed_row)
{
	return(source_row_map != 0 ? source_row_map[packed_row] : packed_row);
}

#if defined(__CUDACC__) && !defined(LM_HOST_CUDA_PRELUDE)
template<uint32_t THREADS, uint32_t EXPERTS>
static int32_t LmRouteBuild(
	const uint32_t *route_expert,
	uint32_t rows,
	uint32_t packed_rows,
	uint32_t top_k,
	uint32_t *group_row_offset,
	uint32_t *route_packed_row,
	uint32_t *route_source_token,
	uint32_t output_dimension_up,
	uint32_t output_dimension_down,
	uint32_t tile_n_up,
	uint32_t tile_n_down,
	uint32_t *tile_prefix_up,
	uint32_t *tile_prefix_down,
	SparkGpuStream stream)
{
	uint32_t expected_packed_rows;
	uint32_t tile_m;
	uint32_t neuron_tiles_up;
	uint32_t neuron_tiles_down;

	if ( route_expert == 0 || rows == 0u || top_k == 0u ||
		rows > UINT32_MAX / top_k || group_row_offset == 0 ||
		route_packed_row == 0 || route_source_token == 0 ||
		output_dimension_up == 0u || output_dimension_down == 0u ||
		tile_n_up == 0u || tile_n_down == 0u ||
		tile_prefix_up == 0 || tile_prefix_down == 0 )
		return(LM_LAUNCH_ERR_SHAPE);
	expected_packed_rows = rows * top_k;
	if ( packed_rows != expected_packed_rows )
		return(LM_LAUNCH_ERR_SHAPE);
	tile_m = LmLaunchGroupedTileM(rows,top_k,EXPERTS);
	neuron_tiles_up = (output_dimension_up + tile_n_up - 1u) / tile_n_up;
	neuron_tiles_down = (output_dimension_down + tile_n_down - 1u) / tile_n_down;
	return(RouteSkl2Launch(ROUTESKL2_route_build_generic_256, dim3(1u), 256u, stream,
		route_expert, packed_rows, top_k, EXPERTS, group_row_offset, route_packed_row,
		route_source_token, tile_m, neuron_tiles_up, tile_prefix_up,
		neuron_tiles_down, tile_prefix_down) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK
		: LM_LAUNCH_ERR_LAUNCH);
}

template<uint32_t THREADS, uint32_t EXPERTS>
static int32_t LmRouteBuild(
	const uint32_t *route_expert,
	uint32_t rows,
	uint32_t packed_rows,
	uint32_t top_k,
	uint32_t *group_row_offset,
	uint32_t *route_packed_row,
	uint32_t *route_source_token,
	uint32_t output_dimension_up,
	uint32_t output_dimension_down,
	uint32_t tile_n,
	uint32_t *tile_prefix_up,
	uint32_t *tile_prefix_down,
	SparkGpuStream stream)
{
	return(LmRouteBuild<THREADS,EXPERTS>(route_expert,rows,packed_rows,top_k,
		group_row_offset,route_packed_row,route_source_token,
		output_dimension_up,output_dimension_down,tile_n,tile_n,
		tile_prefix_up,tile_prefix_down,stream));
}

template<uint32_t THREADS, uint32_t EXPERTS, uint32_t K, bool RENORMALISE, uint32_t SCORE_TRANSFORM>
static int32_t LmTopkRouteBuild(
	const float *scores,
	const float *selection_bias,
	const uint16_t *logits_bf16,
	float mixture_scale,
	uint32_t *fault,
	uint32_t rows,
	uint32_t packed_rows,
	uint32_t *route_expert,
	float *route_weight,
	uint32_t *group_row_offset,
	uint32_t *route_packed_row,
	uint32_t *route_source_token,
	uint32_t output_dimension_up,
	uint32_t output_dimension_down,
	uint32_t tile_n,
	uint32_t *tile_prefix_up,
	uint32_t *tile_prefix_down,
	SparkGpuStream stream)
{
	if ( fault == 0 || EXPERTS < K )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( LmTopkRouteLaunch<THREADS, K, RENORMALISE, SCORE_TRANSFORM>(rows, scores, EXPERTS, route_expert, route_weight, selection_bias, logits_bf16,
			mixture_scale, fault, stream) != SPARK_GPU_SUCCESS )
		return(LM_LAUNCH_ERR_LAUNCH);
	return(LmRouteBuild<THREADS, EXPERTS>(route_expert, rows, packed_rows, K, group_row_offset, route_packed_row, route_source_token,
		output_dimension_up, output_dimension_down, tile_n, tile_prefix_up, tile_prefix_down, stream));
}

static inline SparkGpuError LmDenseRowOffsetsLaunch(uint32_t *offsets, uint32_t rows, SparkGpuStream stream)
{
	return RouteSkl2Launch(ROUTESKL2_route_dense_offsets_32, dim3(1u), 32u, stream, offsets, rows);
}
#endif
