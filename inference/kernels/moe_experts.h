#pragma once

#include <string.h>

#include "inference/kernels/cell_mma.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "runtime/gemm.h"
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

#define LM_LOCAL_EXPERTS_REFUSE(kernel, rt_ptr, input_dimension, output_dimension, needs) \
	LM_LAUNCH_REFUSE( \
		"local experts: the %s refused %u routes over %u experts of a %u x %u projection; it needs %s\n", \
		kernel, (rt_ptr)->routes, (rt_ptr)->local_experts, output_dimension, input_dimension, needs)

#define LM_LOCAL_EXPERTS_SKINNY_NEEDS \
	"an input that is a multiple of the format's elements, " \
	"16-byte aligned weights and activation, and a scale that covers every expert"
#define LM_LOCAL_EXPERTS_CELL_NEEDS \
	"input and output dimensions that are multiples of 32, " \
	"16-byte aligned weights and activation, " \
	"and 4-byte aligned scales whose strides are multiples of 4 entries"

typedef struct LmMoeExpertsReq
{
	LmWeightFormat fmt;
	const LmLocalExpertRoutes *routes;
	const void *weight;
	LmScaleTensor scale;
	const uint16_t *activation;
	uint16_t *output;
	uint32_t is_down, input_dimension, output_dimension, row_exact;
} LmMoeExpertsReq;

static inline int32_t LmLocalExpertsGemm(const LmMoeExpertsReq *r, SparkGpuStream stream)
{
	const LmLocalExpertRoutes *rt = r->routes;
	LmGemmArguments gemm;
	memset(&gemm, 0, sizeof(gemm));
	gemm.scale_a = LmScaleTensorNone();
	gemm.scale_b = r->scale;
	gemm.prefix_built = 1u;
	gemm.group_row_offset = rt->group_row_offset;
	gemm.group_tile_prefix = r->is_down != 0u ? rt->tile_prefix_down : rt->tile_prefix_up;
	if (r->is_down == 0u) {
		gemm.source_row_map = rt->route_source_token;
		gemm.source_row_count = rt->rows;
	}
	gemm.output_bf16 = r->output;
	return LmGemmWeightOnlyLaunchModeC(
		r->fmt, LM_MOE_GEMM_TILE_N, LM_MOE_GEMM_STAGES, r->is_down != 0u ? 0u : 1u,
		SPARK_ACTIVATION_CODEC_NONE, &gemm, r->activation, r->weight,
		rt->routes, rt->rows, rt->top_k, rt->local_experts,
		r->input_dimension, r->output_dimension, rt->multiprocessors, 1u, stream);
}

static inline int32_t LmLocalExpertsRun(const LmMoeExpertsReq *r, SparkGpuStream stream)
{
	const LmLocalExpertRoutes *rt = r->routes;
	const LmFormatMeta m = LmFormatInfo(r->fmt);
	const uint32_t *src_tok = r->is_down != 0u ? (const uint32_t *)0 : rt->route_source_token;
	int32_t launch;
	if (rt->rows == 1u) {
		launch = LmSkinnyGroupedSingleRowC(
			r->fmt, r->weight, r->scale, r->activation, r->output,
			rt->group_row_offset, rt->route_source_token,
			rt->local_experts, rt->routes, r->is_down, r->input_dimension, r->output_dimension, stream);
		if (launch != LM_LAUNCH_ERR_SHAPE) {
			return launch;
		}
	}
	if (r->row_exact != 0u || rt->routes <= LM_SKINNY_GROUPED_MAX_MEAN_ROWS * rt->local_experts) {
		launch = LmSkinnyGroupedExpertsC(
			r->fmt, r->weight, r->scale, r->activation, r->output,
			rt->group_row_offset, rt->route_source_token,
			rt->local_experts, rt->routes, r->is_down,
			r->input_dimension, r->output_dimension, stream, r->row_exact);
		if (launch != LM_LAUNCH_ERR_SHAPE) {
			return launch;
		}
		LM_LOCAL_EXPERTS_REFUSE(
			"grouped skinny kernel", rt, r->input_dimension, r->output_dimension, LM_LOCAL_EXPERTS_SKINNY_NEEDS);
	}
	if (m.cell_scales != 0u) {
		launch = LmCellMmaStridedExpertsC(
			r->fmt, r->weight, r->scale, r->activation, r->output,
			rt->group_row_offset, src_tok, rt->local_experts, rt->routes,
			r->is_down, r->input_dimension, r->output_dimension, stream);
		if (launch != LM_LAUNCH_ERR_SHAPE) {
			return launch;
		}
		LM_LOCAL_EXPERTS_REFUSE(
			"expert cell kernel", rt, r->input_dimension, r->output_dimension, LM_LOCAL_EXPERTS_CELL_NEEDS);
	}
	if (m.stream_supported != 0u) {
		launch = LmStreamGemmGroupedC(
			r->fmt, r->weight, r->scale, r->activation, r->output,
			rt->group_row_offset, src_tok, rt->local_experts, rt->routes,
			r->input_dimension, r->output_dimension, rt->multiprocessors, stream);
		if (launch != LM_LAUNCH_ERR_SHAPE) {
			return launch;
		}
	}
	return LmLocalExpertsGemm(r, stream);
}

#define LmLocalExpertsRunC(fmt, down, rt, w, sc, act, out, idim, odim, sm, rex) \
	LmLocalExpertsRun(&(const LmMoeExpertsReq){ \
		(fmt), (rt), (w), (sc), (act), (out), (down), (idim), (odim), (rex) }, (sm))

#define LmLocalExpertsUpC(fmt, rt, w, sc, act, out, k, n, sm, rex) \
	LmLocalExpertsRunC((fmt), 0u, (rt), (w), (sc), (act), (out), (k), (n), (sm), (rex))

#define LmLocalExpertsDownC(fmt, rt, w, sc, act, out, k, n, sm, rex) \
	LmLocalExpertsRunC((fmt), 1u, (rt), (w), (sc), (act), (out), (k), (n), (sm), (rex))
