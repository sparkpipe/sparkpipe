#pragma once

#include <string.h>

#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_gpu.h"

typedef struct LmDenseRowsReq
{
	LmWeightFormat fmt;
	const void *weight;
	LmScaleTensor scale;
	const uint16_t *activation;
	uint16_t *output_bf16;
	float *output_f32;
	uint32_t rows, input_dimension, output_dimension, row_exact, multiprocessors;
} LmDenseRowsReq;

static inline int32_t LmDenseRowsRun(const LmDenseRowsReq *r, SparkGpuStream stream)
{
	if (r->rows <= LM_SKINNY_ROWS_WIDE || r->row_exact != 0u) {
		LmSkinnyArguments args;
		int32_t status;
		memset(&args, 0, sizeof(args));
		args.weight = (const uint8_t *)r->weight;
		args.activation = r->activation;
		args.output_bf16 = r->output_bf16;
		args.output_f32 = r->output_f32;
		args.scale = r->scale;
		args.rows = r->rows;
		args.input_dimension = r->input_dimension;
		args.output_dimension = r->output_dimension;
		status = LmSkinnyLaunchC(r->fmt, &args, stream, r->row_exact, 1u);
		if (status != LM_LAUNCH_ERR_SHAPE) {
			return status;
		}
		LM_LAUNCH_REFUSE(
			"dense rows: the skinny kernel refused %u rows of a %u x %u projection; "
			"it needs an input that is a multiple of %u elements, "
			"16-byte aligned weight and activation, one output and a scale that covers the weight\n",
			r->rows, r->output_dimension, r->input_dimension, LmFormatInfo(r->fmt).skinny_elements);
	}
	if (LmFormatInfo(r->fmt).stream_supported == 0u) {
		LmGemmArguments gemm;
		const uint32_t sm_cnt = r->multiprocessors != 0u ? r->multiprocessors : 48u;
		memset(&gemm, 0, sizeof(gemm));
		gemm.scale_a = LmScaleTensorNone();
		gemm.scale_b = r->scale;
		gemm.output_bf16 = r->output_bf16;
		gemm.output_f32 = r->output_f32;
		return LmGemmWeightOnlyLaunchModeC(
			r->fmt, 128u, 2u, 0u, SPARK_ACTIVATION_CODEC_NONE, &gemm,
			r->activation, r->weight, r->rows, r->rows, 1u, 1u,
			r->input_dimension, r->output_dimension, sm_cnt, 0u, stream);
	}
	return LmStreamGemmDenseC(
		r->fmt, r->weight, r->scale, r->activation, r->output_bf16, r->output_f32,
		r->rows, r->input_dimension, r->output_dimension, 0u, 0u, r->multiprocessors, stream);
}

#define LmDenseRowsC(fmt, w, sc, act, obf, of32, rws, idim, odim, rex, mps, sm) \
	LmDenseRowsRun(&(const LmDenseRowsReq){ \
		(fmt), (w), (sc), (act), (obf), (of32), (rws), (idim), (odim), (rex), (mps) }, (sm))
