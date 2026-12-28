#pragma once
#define SPARKPIPE_DSV41_FLASH_FUSED_H 1

#include "inference/kernels/hc.h"
#include "inference/kernels/topk_warp.h"
#include "runtime/launch.h"

#define D41FusedMixNormRows 16u

typedef struct D41FusedMixNormArguments
{
	const uint16_t *streams;
	const float *fn;
	const float *scale;
	const float *base;
	float *partials;
	float *pre;
	float *post;
	float *comb;
	uint32_t *counters;
	const float *collapse_pre;
	const uint16_t *norm;
	uint16_t *x;
	uint16_t *xq;
} D41FusedMixNormArguments;

D41_STATIC_ASSERT(
	sizeof(D41FusedMixNormArguments) == 104u && alignof(D41FusedMixNormArguments) == 8u,
	"d41 fused mix norm args layout");

static inline int32_t D41LaunchMixNorm(
	const D41FusedMixNormArguments *arguments, uint32_t rows, SparkGpuStream stream)
{
	if ( arguments == 0 || rows == 0u || rows > D41FusedMixNormRows )
		return LM_LAUNCH_ERR_SHAPE;
	const uint32_t grid = rows * (LM_HC_SINKHORN_TASKS(D41K_HC) + (D41_HIDDEN / D41_THREADS));
	const SparkGpuError error = D41Skl2_d41_fused_mix_norm_256(
		grid, 1u, 1u, 0u, 1u, stream,
		arguments, rows, (float)D41_EPS, (uint32_t)D41_HC_ITERATIONS, (float)D41_HC_EPS);
	return error == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define D41FusedMixNormLaunch D41LaunchMixNorm

#define D41FusedOutputRows 16u

typedef struct D41FusedOutputArguments
{
	const float *records;
	uint64_t source_stride;
	const float *sink;
	const uint32_t *positions;
	const float *frequency;
	uint16_t *group_input;
	const uint16_t *window_kv;
	uint16_t *ring;
	const uint32_t *row_lane;
	const uint32_t *row_ordinal;
	const uint32_t *sequence_row_begin;
	const uint32_t *recurrent_index;
	uint64_t ring_slot_stride;
	uint32_t commit;
} D41FusedOutputArguments;

D41_STATIC_ASSERT(
	sizeof(D41FusedOutputArguments) == 112u && alignof(D41FusedOutputArguments) == 8u,
	"d41 fused output args layout");

static inline int32_t D41FusedOutputLaunch(
	const D41FusedOutputArguments *arguments, uint32_t rows, SparkGpuStream stream)
{
	if ( arguments == 0 || rows == 0u || rows > D41FusedOutputRows )
		return LM_LAUNCH_ERR_SHAPE;
	const uint32_t group_heads = (uint32_t)(D41_GROUP_WIDTH / D41_HEAD_DIM);
	const SparkGpuError error = D41Skl2_d41_fused_output_256(
		rows * (D41_LOCAL_HEADS + 1u), 1u, 1u, 0u, 1u, stream,
		arguments, rows, (uint32_t)D41_LOCAL_HEADS, group_heads,
		(uint32_t)D41_RING_ROWS, (uint32_t)D41_WINDOW);
	return error == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define D41FusedRouteRows 16u

typedef struct D41FusedRouteArguments
{
	const float *scores;
	const float *bias;
	const uint8_t *group;
	uint32_t *route_expert;
	float *route_weight;
	uint32_t *route_global;
	uint32_t *group_row_offset;
	uint32_t *route_packed_row;
	uint32_t *route_source_token;
	uint32_t *tile_prefix_up;
	uint32_t *tile_prefix_down;
	float *packed_weight;
	uint32_t *fault;
	uint32_t *counters;
	uint32_t tile_m;
	uint32_t neuron_tiles_up;
	uint32_t neuron_tiles_down;
} D41FusedRouteArguments;

D41_STATIC_ASSERT(
	sizeof(D41FusedRouteArguments) == 128u && alignof(D41FusedRouteArguments) == 8u,
	"d41 fused route args layout");

static inline int32_t D41FusedRouteLaunch(
	const D41FusedRouteArguments *arguments, uint32_t rows, SparkGpuStream stream)
{
	if ( arguments == 0 || rows == 0u || rows > D41FusedRouteRows )
		return LM_LAUNCH_ERR_SHAPE;
	D41FusedRouteArguments launch = *arguments;
	launch.tile_m = (uint32_t)(LmLaunchGroupedTileM(rows, D41_TOPK, D41_LOCAL_EXPERTS + 1u));
	const SparkGpuError error = D41Skl2_d41_fused_route_256(
		rows, 1u, 1u, 0u, 1u, stream,
		&launch, rows, (uint32_t)D41_LOCAL_EXPERTS, (float)D41_ROUTE_SCALE);
	return error == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
