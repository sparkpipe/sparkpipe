#pragma once

#include <string.h>

#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "sparkpipe/spark_gpu.h"

static inline int32_t LmDenseRowsC(LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *activation,
	uint16_t *output_bf16, float *output_f32, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension,
	uint32_t row_exact, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( rows <= LM_SKINNY_ROWS_WIDE || row_exact != 0u )
	{
		LmSkinnyArguments args;
		int32_t status;
		memset(&args, 0, sizeof(args));
		args.weight = (const uint8_t *)weight;
		args.activation = activation;
		args.output_bf16 = output_bf16;
		args.output_f32 = output_f32;
		args.scale = scale;
		args.rows = rows;
		args.input_dimension = input_dimension;
		args.output_dimension = output_dimension;
		status = LmSkinnyLaunchC(fmt, &args, stream, row_exact, 1u);
		if ( status != LM_LAUNCH_ERR_SHAPE ) return status;
		LM_LAUNCH_REFUSE("dense rows: the skinny kernel refused %u rows of a %u x %u projection; it needs an input that is a multiple of %u elements, "
			"16-byte aligned weight and activation, one output and a scale that covers the weight\n",
			rows, output_dimension, input_dimension, LmFormatInfo(fmt).skinny_elements);
	}
	return LmStreamGemmDenseC(fmt, weight, scale, activation, output_bf16, output_f32, rows, input_dimension, output_dimension, 0u, 0u, multiprocessors, stream);
}

#ifdef __cplusplus
template<class Format>
static inline int32_t LmDenseRows(const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16, float *output_f32,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t row_exact, uint32_t multiprocessors, SparkGpuStream stream)
{ return LmDenseRowsC(Format::kFormat, weight, scale, activation, output_bf16, output_f32, rows, input_dimension, output_dimension, row_exact, multiprocessors, stream); }
#endif
