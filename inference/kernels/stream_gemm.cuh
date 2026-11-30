#pragma once
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/gemm.cuh"
#include "inference/kernels/scale.h"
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

static inline uint32_t LmStreamInputMultipleC(LmWeightFormat fmt)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	return m.scale_group != 0u ? LM_STREAM_SCALE_K : (16u / m.stream_elem_bytes);
}

static inline uint32_t LmStreamScaleFitsC(LmWeightFormat fmt, const LmScaleTensor *scale, uint32_t groups, uint32_t output, uint32_t input)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	if ( m.scale_group == 0u ) return scale->encoding == LM_SCALE_ENCODING_NONE ? 1u : 0u;
	return (scale->encoding == m.scale_encoding && scale->reserved == 0u && scale->data != 0 && scale->row_group_size == 1u &&
		scale->k_group_size == m.scale_group && scale->group_count >= groups &&
		scale->row_count >= output && scale->input_dimension >= input) ? 1u : 0u;
}

static inline int32_t LmStreamGemmValidateC(LmWeightFormat fmt, const LmStreamGemmArguments *args, uint32_t multiprocessors)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	uint32_t groups;
	if ( m.stream_supported == 0u || args == 0 || args->activation == 0 || args->weight == 0 || (args->output_bf16 == 0) == (args->output_f32 == 0) || multiprocessors == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->rows == 0u || args->input_dimension == 0u || args->output_dimension == 0u ||
		args->input_dimension % LmStreamInputMultipleC(fmt) != 0u ||
		(args->output_dimension & 1u) != 0u || (args->output_column_offset & 1u) != 0u || (args->output_row_stride & 1u) != 0u ||
		args->output_row_stride < args->output_column_offset + args->output_dimension )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( (((uintptr_t)args->activation | (uintptr_t)args->weight | (uintptr_t)args->weight_group_bytes) & 15u) != 0u ||
		(((uintptr_t)args->output_bf16 | (uintptr_t)args->output_f32) & 7u) != 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->group_row_offset == 0 ? args->groups > 1u || args->source_row_map != 0 : args->groups == 0u ||
		(args->groups > 1u && args->weight_group_bytes < (uint64_t)args->output_dimension * args->input_dimension * m.stream_elem_bytes) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	groups = args->group_row_offset == 0 ? 1u : args->groups;
	if ( (groups + 1u) * 4u > LM_STREAM_SHARED_LIMIT - LM_STREAM_STAGE_BUDGET || LmStreamScaleFitsC(fmt, &args->scale, groups, args->output_dimension, args->input_dimension) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LM_LAUNCH_OK;
}

static inline int32_t LmStreamGemmLaunchC(LmWeightFormat fmt, const LmStreamGemmArguments *args, uint32_t multiprocessors, SparkGpuStream stream)
{
	int32_t status = LmStreamGemmValidateC(fmt, args, multiprocessors);
	uint32_t n_tiles, gx, gy, gz, mode_flags, rows_or_groups, w_grp_chunks;
	if ( status != LM_LAUNCH_OK ) return status;
	n_tiles = (args->output_dimension + 63u) / 64u;
	gx = n_tiles; gy = (args->rows + 63u) / 64u; gz = 1u;
	mode_flags = 0u; rows_or_groups = args->rows;
	if ( args->group_row_offset != 0 )
	{
		uint32_t slots = (uint32_t)(((uint64_t)args->rows + (uint64_t)args->groups * 64u - 1u) / ((uint64_t)args->groups * 64u));
		if ( slots < 1u ) slots = 1u;
		if ( slots > 8u ) slots = 8u;
		gy = args->groups; gz = slots;
		mode_flags = 1u | (slots << 8u);
		rows_or_groups = args->groups;
	}
	w_grp_chunks = (uint32_t)(args->weight_group_bytes >> 4u);
	{
		const SparkGpuArg ga[21] = {
			SparkGpuArgP(args->weight), SparkGpuArgP(args->activation), SparkGpuArgP(args->output_bf16), SparkGpuArgP(args->output_f32), SparkGpuArgP(0),
			SparkGpuArgP(args->scale.data), SparkGpuArgP(args->scale.global_data),
			SparkGpuArgP(args->group_row_offset), SparkGpuArgP(args->source_row_map), SparkGpuArgP(0),
			SparkGpuArgU32(w_grp_chunks), SparkGpuArgU32((uint32_t)args->scale.group_stride_entries), SparkGpuArgU32((uint32_t)args->scale.row_group_stride_entries),
			SparkGpuArgU32(1u), SparkGpuArgU32(mode_flags), SparkGpuArgU32(rows_or_groups), SparkGpuArgU32(0xffffffffu),
			SparkGpuArgU32(args->input_dimension), SparkGpuArgU32(args->output_dimension), SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset)
		};
		if ( LinearSkl2LaunchArgs(LmLinearSkl2GemmId(fmt), gx, gy, gz, 128u, 1u, 0u, stream, ga, 21u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t LmStreamGemmGroupedC(LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *activation,
	uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *source_row_map, uint32_t groups, uint32_t packed_rows,
	uint32_t input_dimension, uint32_t output_dimension, uint32_t multiprocessors, SparkGpuStream stream)
{
	LmStreamGemmArguments args;
	memset(&args, 0, sizeof(args));
	args.activation = activation; args.weight = (const uint8_t *)weight;
	args.group_row_offset = group_row_offset; args.source_row_map = source_row_map;
	args.output_bf16 = output_bf16; args.scale = scale;
	args.weight_group_bytes = (uint64_t)output_dimension * input_dimension * LmFormatInfo(fmt).stream_elem_bytes;
	args.rows = packed_rows; args.groups = groups;
	args.input_dimension = input_dimension; args.output_dimension = output_dimension; args.output_row_stride = output_dimension;
	return LmStreamGemmLaunchC(fmt, &args, multiprocessors, stream);
}

static inline int32_t LmStreamGemmDenseC(LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *activation,
	uint16_t *output_bf16, float *output_f32, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension,
	uint32_t output_row_stride, uint32_t output_column_offset, uint32_t multiprocessors, SparkGpuStream stream)
{
	LmStreamGemmArguments args;
	memset(&args, 0, sizeof(args));
	args.activation = activation; args.weight = (const uint8_t *)weight;
	args.output_bf16 = output_bf16; args.output_f32 = output_f32; args.scale = scale;
	args.weight_group_bytes = (uint64_t)output_dimension * input_dimension * LmFormatInfo(fmt).stream_elem_bytes;
	args.rows = rows; args.groups = 1u;
	args.input_dimension = input_dimension; args.output_dimension = output_dimension;
	args.output_row_stride = output_row_stride != 0u ? output_row_stride : output_dimension;
	args.output_column_offset = output_column_offset;
	return LmStreamGemmLaunchC(fmt, &args, multiprocessors, stream);
}

#ifdef __cplusplus
template<class Format> struct LmStreamWeight { static constexpr bool kSupported = false; };
template<> struct LmStreamWeight<LmBf16Format> { static constexpr bool kSupported = true, kScaled = false; static constexpr uint32_t kBlockK = 0u, kElementBytes = 2u; };
template<> struct LmStreamWeight<LmFp8> { static constexpr bool kSupported = true, kScaled = true; static constexpr uint32_t kScaleK = LM_STREAM_SCALE_K, kScaleEncoding = LM_SCALE_ENCODING_F32, kElementBytes = 1u; };
template<> struct LmStreamWeight<LmMxfp8> : LmStreamWeight<LmFp8> { static constexpr uint32_t kScaleK = LM_MXFP8_GROUP, kScaleEncoding = LM_SCALE_ENCODING_UE8M0; };
struct LmBf16Block32 : LmBf16Format { static constexpr LmWeightFormat kFormat = LM_FMT_BF16_B32; };
template<> struct LmStreamWeight<LmBf16Block32> : LmStreamWeight<LmBf16Format> { static constexpr uint32_t kBlockK = LM_MXFP8_GROUP; };

template<class Format>
static inline int32_t LmStreamGemmLaunch(const LmStreamGemmArguments *a, uint32_t sms, SparkGpuStream s)
{ return LmStreamGemmLaunchC(Format::kFormat, a, sms, s); }
template<class Format>
static inline int32_t LmStreamGemmGrouped(const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *out, const uint32_t *gro, const uint32_t *srm, uint32_t g, uint32_t pr, uint32_t k, uint32_t n, uint32_t sms, SparkGpuStream s)
{ return LmStreamGemmGroupedC(Format::kFormat, w, sc, act, out, gro, srm, g, pr, k, n, sms, s); }
template<class Format>
static inline int32_t LmStreamGemmDense(const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, float *of, uint32_t r, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, uint32_t sms, SparkGpuStream s)
{ return LmStreamGemmDenseC(Format::kFormat, w, sc, act, ob, of, r, k, n, os, oc, sms, s); }
#endif
