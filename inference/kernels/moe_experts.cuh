#pragma once

#include <string.h>

#include "inference/kernels/cell_mma.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "runtime/gemm.cuh"
#include "sparkpipe/spark_gpu.h"

#define LM_MOE_GEMM_TILE_N 128u
#define LM_MOE_GEMM_STAGES 2u
#define LM_MOE_GEMM_WARPS 8u

typedef struct LmLocalExpertRoutes
{
	const uint32_t *group_row_offset;
	const uint32_t *route_source_token;
	uint32_t *tile_prefix_up;
	uint32_t *tile_prefix_down;
	uint32_t rows;
	uint32_t routes;
	uint32_t top_k;
	uint32_t local_experts;
	uint32_t multiprocessors;
} LmLocalExpertRoutes;

#define LM_LOCAL_EXPERTS_REFUSE(kernel, routes, input_dimension, output_dimension, needs) \
	LM_LAUNCH_REFUSE("local experts: the %s refused %u routes over %u experts of a %u x %u projection; it needs %s\n", kernel, (routes)->routes, \
		(routes)->local_experts, output_dimension, input_dimension, needs)

#define LM_LOCAL_EXPERTS_SKINNY_NEEDS "an input that is a multiple of the format's elements, 16-byte aligned weights and activation, and a scale that covers every expert"
#define LM_LOCAL_EXPERTS_CELL_NEEDS "input and output dimensions that are multiples of 32, 16-byte aligned weights and activation, and 4-byte aligned scales whose strides are multiples of 4 entries"

static inline int32_t LmLocalExpertsRunC(LmWeightFormat fmt, uint32_t is_down, const LmLocalExpertRoutes *routes,
	const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output,
	uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream, uint32_t row_exact)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	int32_t launch;
	if ( routes->rows == 1u )
	{
		launch = LmSkinnyGroupedSingleRowC(fmt, weight, scale, activation, output, routes->group_row_offset, routes->route_source_token,
			routes->local_experts, routes->routes, is_down, input_dimension, output_dimension, stream);
		if ( launch != LM_LAUNCH_ERR_SHAPE ) return launch;
	}
	if ( row_exact != 0u || routes->routes <= LM_SKINNY_GROUPED_MAX_MEAN_ROWS * routes->local_experts )
	{
		launch = LmSkinnyGroupedExpertsC(fmt, weight, scale, activation, output, routes->group_row_offset, routes->route_source_token,
			routes->local_experts, routes->routes, is_down, input_dimension, output_dimension, stream, row_exact);
		if ( launch != LM_LAUNCH_ERR_SHAPE ) return launch;
		LM_LOCAL_EXPERTS_REFUSE("grouped skinny kernel", routes, input_dimension, output_dimension, LM_LOCAL_EXPERTS_SKINNY_NEEDS);
	}
	if ( m.cell_scales != 0u )
	{
		launch = LmCellMmaStridedExpertsC(fmt, weight, scale, activation, output, routes->group_row_offset,
			is_down != 0u ? (const uint32_t *)0 : routes->route_source_token, routes->local_experts, routes->routes, is_down, input_dimension, output_dimension, stream);
		if ( launch != LM_LAUNCH_ERR_SHAPE ) return launch;
		LM_LOCAL_EXPERTS_REFUSE("expert cell kernel", routes, input_dimension, output_dimension, LM_LOCAL_EXPERTS_CELL_NEEDS);
	}
	if ( m.stream_supported != 0u )
	{
		launch = LmStreamGemmGroupedC(fmt, weight, scale, activation, output, routes->group_row_offset,
			is_down != 0u ? (const uint32_t *)0 : routes->route_source_token, routes->local_experts, routes->routes, input_dimension, output_dimension, routes->multiprocessors, stream);
		if ( launch != LM_LAUNCH_ERR_SHAPE ) return launch;
	}
	{
		LmGemmArguments gemm;
		memset(&gemm, 0, sizeof(gemm));
		gemm.scale_a = LmScaleTensorNone(); gemm.scale_b = scale; gemm.prefix_built = 1u;
		gemm.group_row_offset = routes->group_row_offset;
		gemm.group_tile_prefix = is_down != 0u ? routes->tile_prefix_down : routes->tile_prefix_up;
		if ( is_down == 0u ) { gemm.source_row_map = routes->route_source_token; gemm.source_row_count = routes->rows; }
		gemm.output_bf16 = output;
		return LmGemmWeightOnlyLaunchModeC(fmt, LM_MOE_GEMM_TILE_N, LM_MOE_GEMM_STAGES, is_down != 0u ? 0u : 1u, SPARK_ACTIVATION_CODEC_NONE,
			&gemm, activation, weight, routes->routes, routes->rows, routes->top_k, routes->local_experts, input_dimension, output_dimension, routes->multiprocessors, 1u, stream);
	}
}

static inline int32_t LmLocalExpertsUpC(LmWeightFormat fmt, const LmLocalExpertRoutes *r, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *out, uint32_t k, uint32_t n, SparkGpuStream s, uint32_t ex)
{ return LmLocalExpertsRunC(fmt, 0u, r, w, sc, act, out, k, n, s, ex); }

static inline int32_t LmLocalExpertsDownC(LmWeightFormat fmt, const LmLocalExpertRoutes *r, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *out, uint32_t k, uint32_t n, SparkGpuStream s, uint32_t ex)
{ return LmLocalExpertsRunC(fmt, 1u, r, w, sc, act, out, k, n, s, ex); }

#ifdef __cplusplus
template<class Format> static inline int32_t LmLocalExpertsUp(const LmLocalExpertRoutes &r, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *out, uint32_t k, uint32_t n, SparkGpuStream s, uint32_t ex = 0u)
{ return LmLocalExpertsUpC(Format::kFormat, &r, w, sc, act, out, k, n, s, ex); }
template<class Format> static inline int32_t LmLocalExpertsDown(const LmLocalExpertRoutes &r, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *out, uint32_t k, uint32_t n, SparkGpuStream s, uint32_t ex = 0u)
{ return LmLocalExpertsDownC(Format::kFormat, &r, w, sc, act, out, k, n, s, ex); }
#endif
