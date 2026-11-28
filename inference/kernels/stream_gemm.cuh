#pragma once

#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/formats/bf16.cuh"
#include "inference/kernels/formats/fp8.cuh"
#include "inference/kernels/formats/mxfp8.cuh"
#include "inference/kernels/gemm.cuh"
#include "inference/kernels/mma.cuh"
#include "inference/kernels/scale.cuh"
#include "runtime/launch.h"
#include <stdint.h>
#include <string.h>
#include "sparkpipe/spark_gpu.h"

#define LM_STREAM_THREADS 256u
#define LM_STREAM_WARPS 8u
#define LM_STREAM_SCALE_K 128u
#define LM_STREAM_BAND_ROW_TILES 8u
#define LM_STREAM_SHARED_LIMIT 101376u
#define LM_STREAM_STAGE_BUDGET 98304u
#define LM_STREAM_MAX_STAGES 4u
#define LM_STREAM_MAX_DEVICES 64u
#define LM_STREAM_WIDE_ROWS 256u

typedef struct LmStreamGemmArguments
{
	const uint16_t *activation;
	const uint8_t *weight;
	const uint32_t *group_row_offset;
	const uint32_t *source_row_map;
	uint16_t *output_bf16;
	float *output_f32;
	LmScaleTensor scale;
	uint64_t weight_group_bytes;
	uint32_t rows,groups;
	uint32_t input_dimension,output_dimension;
	uint32_t output_row_stride,output_column_offset;
}
LmStreamGemmArguments;

template<class Format>
struct LmStreamWeight
{
	static constexpr bool kSupported = false;
};

template<>
struct LmStreamWeight<LmBf16Format>
{
	static constexpr bool kSupported = true;
	static constexpr bool kScaled = false;
	static constexpr uint32_t kBlockK = 0u;
	static constexpr uint32_t kElementBytes = 2u;
};

template<>
struct LmStreamWeight<LmFp8>
{
	static constexpr bool kSupported = true;
	static constexpr bool kScaled = true;
	static constexpr uint32_t kScaleK = LM_STREAM_SCALE_K;
	static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_F32;
	static constexpr uint32_t kElementBytes = 1u;
};

template<>
struct LmStreamWeight<LmMxfp8> : LmStreamWeight<LmFp8>
{
	static constexpr uint32_t kScaleK = LM_MXFP8_GROUP;
	static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE8M0;
};

struct LmBf16Block32 : LmBf16Format
{
};

template<>
struct LmStreamWeight<LmBf16Block32> : LmStreamWeight<LmBf16Format>
{
	static constexpr uint32_t kBlockK = LM_MXFP8_GROUP;
};

template<class Format>
static __host__ __device__ constexpr uint32_t LmStreamBlockK(void)
{
	if constexpr ( LmStreamWeight<Format>::kScaled )
		return(LmStreamWeight<Format>::kScaleK);
	else
		return(LmStreamWeight<Format>::kBlockK);
}

template<class Format>
static __host__ __device__ constexpr uint32_t LmStreamInputMultiple(void)
{
	if constexpr ( LmStreamWeight<Format>::kScaled )
		return(LM_STREAM_SCALE_K);
	else
		return(16u / LmStreamWeight<Format>::kElementBytes);
}

template<class Format>
static uint32_t LmStreamScaleFits(const LmScaleTensor *scale, uint32_t groups, uint32_t output, uint32_t input)
{
	if constexpr ( !LmStreamWeight<Format>::kScaled )
		return(scale->encoding == LM_SCALE_ENCODING_NONE ? 1u : 0u);
	else
		return(scale->encoding == LmStreamWeight<Format>::kScaleEncoding && scale->reserved == 0u && scale->data != 0 && scale->row_group_size == 1u &&
			scale->k_group_size == LmStreamWeight<Format>::kScaleK && scale->group_count >= groups &&
			scale->row_count >= output && scale->input_dimension >= input ? 1u : 0u);
}

template<class Format>
static int32_t LmStreamGemmValidate(const LmStreamGemmArguments *args, uint32_t multiprocessors)
{
	uint32_t groups;
	if ( args == 0 || args->activation == 0 || args->weight == 0 || (args->output_bf16 == 0) == (args->output_f32 == 0) || multiprocessors == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->rows == 0u || args->input_dimension == 0u || args->output_dimension == 0u ||
		args->input_dimension % LmStreamInputMultiple<Format>() != 0u ||
		(args->output_dimension & 1u) != 0u || (args->output_column_offset & 1u) != 0u || (args->output_row_stride & 1u) != 0u ||
		args->output_row_stride < args->output_column_offset + args->output_dimension )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( (((uintptr_t)args->activation | (uintptr_t)args->weight | (uintptr_t)args->weight_group_bytes) & 15u) != 0u ||
		(((uintptr_t)args->output_bf16 | (uintptr_t)args->output_f32) & 7u) != 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->group_row_offset == 0 ? args->groups > 1u || args->source_row_map != 0 : args->groups == 0u ||
		(args->groups > 1u && args->weight_group_bytes < (uint64_t)args->output_dimension * args->input_dimension * LmStreamWeight<Format>::kElementBytes) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	groups = args->group_row_offset == 0 ? 1u : args->groups;
	if ( (groups + 1u) * 4u > LM_STREAM_SHARED_LIMIT - LM_STREAM_STAGE_BUDGET || LmStreamScaleFits<Format>(&args->scale,groups,args->output_dimension,args->input_dimension) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return(LM_LAUNCH_OK);
}

template<class Format>
static int32_t LmStreamGemmLaunch(const LmStreamGemmArguments *args, uint32_t multiprocessors, SparkGpuStream stream)
{
	int32_t status = LmStreamGemmValidate<Format>(args,multiprocessors);
	if ( status != LM_LAUNCH_OK )
		return(status);
	const uint32_t n_tiles = (args->output_dimension + 63u) / 64u;
	dim3 grid(n_tiles, (args->rows + 63u) / 64u, 1u);
	uint32_t mode_flags = 0u;
	uint32_t rows_or_groups = args->rows;
	if ( args->group_row_offset != 0 )
	{
		uint32_t slots = (uint32_t)(((uint64_t)args->rows + (uint64_t)args->groups * 64u - 1u) / ((uint64_t)args->groups * 64u));
		if ( slots < 1u )
			slots = 1u;
		if ( slots > 8u )
			slots = 8u;
		grid = dim3(n_tiles, args->groups, slots);
		mode_flags = 1u | (slots << 8u);
		rows_or_groups = args->groups;
	}
	const uint32_t w_grp_chunks = (uint32_t)(args->weight_group_bytes >> 4u);
	if ( LmLinearSkl2Launch(LmLinearSkl2Ids<Format>::kGemm, grid, 128u, stream,
		args->weight, args->activation, args->output_bf16, args->output_f32, (uint16_t *)0,
		(const uint8_t *)args->scale.data, (const float *)args->scale.global_data,
		args->group_row_offset, args->source_row_map, (LmFrameError *)0,
		w_grp_chunks, args->scale.group_stride_entries, args->scale.row_group_stride_entries, 1u,
		mode_flags, rows_or_groups, 0xffffffffu,
		args->input_dimension, args->output_dimension, args->output_row_stride, args->output_column_offset) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return(LM_LAUNCH_OK);
}

template<class Format>
static int32_t LmStreamGemmGrouped(const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *source_row_map, uint32_t groups, uint32_t packed_rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t multiprocessors, SparkGpuStream stream)
{
	LmStreamGemmArguments args;
	memset(&args,0,sizeof(args));
	args.activation = activation;
	args.weight = (const uint8_t *)weight;
	args.group_row_offset = group_row_offset;
	args.source_row_map = source_row_map;
	args.output_bf16 = output_bf16;
	args.scale = scale;
	args.weight_group_bytes = (uint64_t)output_dimension * input_dimension * LmStreamWeight<Format>::kElementBytes;
	args.rows = packed_rows;
	args.groups = groups;
	args.input_dimension = input_dimension;
	args.output_dimension = output_dimension;
	args.output_row_stride = output_dimension;
	return(LmStreamGemmLaunch<Format>(&args,multiprocessors,stream));
}

template<class Format>
static int32_t LmStreamGemmDense(const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16, float *output_f32, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t output_row_stride, uint32_t output_column_offset, uint32_t multiprocessors, SparkGpuStream stream)
{
	LmStreamGemmArguments args;
	memset(&args,0,sizeof(args));
	args.activation = activation;
	args.weight = (const uint8_t *)weight;
	args.output_bf16 = output_bf16;
	args.output_f32 = output_f32;
	args.scale = scale;
	args.weight_group_bytes = (uint64_t)output_dimension * input_dimension * LmStreamWeight<Format>::kElementBytes;
	args.rows = rows;
	args.groups = 1u;
	args.input_dimension = input_dimension;
	args.output_dimension = output_dimension;
	args.output_row_stride = output_row_stride != 0u ? output_row_stride : output_dimension;
	args.output_column_offset = output_column_offset;
	return(LmStreamGemmLaunch<Format>(&args,multiprocessors,stream));
}
