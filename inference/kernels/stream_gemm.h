#pragma once
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/gemm.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/weight_prefetch.h"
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

typedef struct { const uint8_t *w[4]; const void *sc[4]; uint16_t *out[4]; uint32_t n[4]; uint32_t tp[5]; uint32_t cnt; } LmStreamMulti128Args;
static inline int32_t LmStreamGemmMulti128LaunchC(LmWeightFormat fmt, const LmStreamMulti128Args *ma, const uint16_t *act, uint32_t rows, uint32_t in_dim, SparkGpuStream s) {
	const uint64_t eb = (uint64_t)in_dim * LmFormatInfo(fmt).stored_bits / 8u;
	for ( uint32_t i = 0u; i < ma->cnt && i < 4u; ++i ) LmWeightPrefetchNote(s, ma->w[i], (uint64_t)ma->n[i] * eb);
	const SparkGpuArg ga[4] = { SparkGpuArgBuf(ma, 136u, 8u), SparkGpuArgP(act), SparkGpuArgU32(rows), SparkGpuArgU32(in_dim) };
	return LinearSkl2LaunchArgs(fmt == LM_FMT_FP8 ? LINEARSKL2_std_gemm_multi_fp8_128x128 : LINEARSKL2_std_gemm_multi_mxfp8_128x128, (rows + 127u) / 128u, ma->tp[ma->cnt], 1u, 256u, 1u, fmt == LM_FMT_FP8 ? 98304u : 101376u, s, ga, 4u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmMultiTileC(
	uint32_t tm, uint32_t mtm, uint32_t nt64, const LmStreamMulti128Args *ma,
	const uint16_t *act, uint32_t rows, uint32_t k, SparkGpuStream s)
{
	const uint32_t kid = tm == 32u ? LINEARSKL2_std_gemm_multi_fp8_32x64 : LINEARSKL2_std_gemm_multi_fp8_64x64;
	const uint32_t smem = tm == 32u ? 32768u : 49152u;
	const SparkGpuArg ga[4] = { SparkGpuArgBuf(ma, 136u, 8u), SparkGpuArgP(act), SparkGpuArgU32(rows), SparkGpuArgU32(k) };
	return LinearSkl2LaunchArgs(kid, mtm, nt64, 1u, 256u, 1u, smem, s, ga, 4u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmStreamGemmFast128C(LmWeightFormat fmt, const LmStreamGemmArguments *a, uint32_t mps, SparkGpuStream s)
{
	const uint64_t mt = ((uint64_t)a->rows + 127u) / 128u, nt = ((uint64_t)a->output_dimension + 127u) / 128u, tiles = mt * nt;
	const uint32_t big128 = (a->rows > 96u && tiles * 2u >= mps) ? 1u : 0u;
	if ( a->group_row_offset != 0 || a->output_column_offset != 0u || a->output_row_stride != a->output_dimension ||
		(fmt != LM_FMT_MXFP8 && (fmt != LM_FMT_FP8 || a->rows <= 4u) && !big128) || tiles > 0x7FFFFFFFull ) return LM_LAUNCH_ERR_SHAPE;
	if ( (fmt == LM_FMT_BF16 || fmt == LM_FMT_BF16_B32) && (a->input_dimension & 63u) == 0u && ((a->output_bf16 != 0 && a->output_f32 == 0) || (a->output_bf16 == 0 && a->output_f32 != 0 && (a->output_dimension & 1u) == 0u)) ) {
		const SparkGpuArg ga[6] = { SparkGpuArgP(a->weight), SparkGpuArgP(a->activation), SparkGpuArgP(a->output_f32 != 0 ? (const void *)a->output_f32 : (const void *)a->output_bf16), SparkGpuArgU32(a->rows), SparkGpuArgU32(a->input_dimension), SparkGpuArgU32(a->output_dimension) };
		return LinearSkl2LaunchArgs(a->output_f32 != 0 ? LINEARSKL2_std_gemm_bf16_f32_128x128 : LINEARSKL2_std_gemm_bf16_128x128, (uint32_t)tiles, 1u, 1u, 256u, 1u, 98304u, s, ga, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( a->output_bf16 != 0 && a->output_f32 == 0 && (fmt == LM_FMT_FP8 || fmt == LM_FMT_MXFP8) && (a->input_dimension & 127u) == 0u && a->scale.row_group_stride_entries == a->input_dimension / (fmt == LM_FMT_FP8 ? 128u : 32u) && ((uintptr_t)a->scale.data & 3u) == 0u ) {
		LmStreamMulti128Args ma; memset(&ma, 0, sizeof(ma)); ma.w[0] = a->weight; ma.sc[0] = a->scale.data; ma.out[0] = a->output_bf16; ma.n[0] = a->output_dimension; ma.cnt = 1u;
		if ( (fmt == LM_FMT_MXFP8 || big128) && nt <= 65535u && mt <= 65535u ) { ma.tp[1] = (uint32_t)nt; return LmStreamGemmMulti128LaunchC(fmt, &ma, a->activation, a->rows, a->input_dimension, s); }
		const uint64_t nt64 = ((uint64_t)a->output_dimension + 63u) / 64u; const uint32_t tm = (a->rows <= 48u || nt64 * ((a->rows + 63u) / 64u) < 96u) ? 32u : 64u, mtm = (a->rows + tm - 1u) / tm;
		if ( fmt == LM_FMT_FP8 && a->rows > 4u && nt64 <= 65535u && mtm <= 65535u ) {
			ma.tp[1] = (uint32_t)nt64;
			return LmMultiTileC(tm, mtm, (uint32_t)nt64, &ma, a->activation, a->rows, a->input_dimension, s);
		}
	}
	if ( (fmt == LM_FMT_MXFP8 || big128) && nt <= 65535u && mt <= 65535u && ((fmt == LM_FMT_FP8 && (a->input_dimension & 63u) == 0u) || (fmt == LM_FMT_MXFP8 && (a->input_dimension & 127u) == 0u)) && (a->output_dimension & 1u) == 0u ) {
		uint32_t smem = 0u, kid = LmLinearSkl2GemmQ128Id(fmt, &smem);
		const SparkGpuArg ga[15] = {
			SparkGpuArgP(a->weight), SparkGpuArgP(a->activation), SparkGpuArgP(a->output_bf16), SparkGpuArgP(a->output_f32), SparkGpuArgP(0),
			SparkGpuArgP(a->scale.data), SparkGpuArgP(a->scale.global_data), SparkGpuArgP(0), SparkGpuArgU32((uint32_t)a->scale.row_group_stride_entries), SparkGpuArgU32(1u),
			SparkGpuArgU32(a->rows), SparkGpuArgU32(a->input_dimension), SparkGpuArgU32(a->output_dimension), SparkGpuArgU32(a->output_row_stride), SparkGpuArgU32(a->output_column_offset)
		};
		return LinearSkl2LaunchArgs(kid, (uint32_t)nt, (uint32_t)mt, 1u, 256u, 1u, smem, s, ga, 15u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	return LM_LAUNCH_ERR_SHAPE;
}

static inline int32_t LmStreamGemmLaunchC(LmWeightFormat fmt, const LmStreamGemmArguments *args, uint32_t multiprocessors, SparkGpuStream stream)
{
	int32_t status = LmStreamGemmValidateC(fmt, args, multiprocessors);
	uint32_t n_tiles, gx, gy, gz, mode_flags, rows_or_groups, w_grp_chunks;
	if ( status != LM_LAUNCH_OK ) return status;
	if ( args->group_row_offset == 0 )
		LmWeightPrefetchNote(stream, args->weight, ((uint64_t)args->output_dimension * args->input_dimension * LmFormatInfo(fmt).stored_bits) / 8u);
	if ( (status = LmStreamGemmFast128C(fmt, args, multiprocessors, stream)) != LM_LAUNCH_ERR_SHAPE ) return status;
	if ( args->group_row_offset == 0 && args->rows <= 32u && (fmt == LM_FMT_BF16 || fmt == LM_FMT_BF16_B32) && (args->input_dimension & 63u) == 0u && (args->output_dimension & 1u) == 0u ) {
		const SparkGpuArg ga[15] = {
			SparkGpuArgP(args->weight), SparkGpuArgP(args->activation), SparkGpuArgP(args->output_bf16), SparkGpuArgP(args->output_f32), SparkGpuArgP(0),
			SparkGpuArgP(args->scale.data), SparkGpuArgP(args->scale.global_data), SparkGpuArgP(0), SparkGpuArgU32((uint32_t)args->scale.row_group_stride_entries), SparkGpuArgU32(1u),
			SparkGpuArgU32(args->rows), SparkGpuArgU32(args->input_dimension), SparkGpuArgU32(args->output_dimension), SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset)
		};
		return LinearSkl2LaunchArgs(LINEARSKL2_std_gemm_b32_bf16_128, (args->output_dimension + 63u) / 64u, 1u, 1u, 128u, 1u, 0u, stream, ga, 15u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( args->group_row_offset != 0 && fmt == LM_FMT_FP8 && args->output_bf16 != 0 && args->output_f32 == 0 && args->output_column_offset == 0u && args->output_row_stride == args->output_dimension && (args->input_dimension & 127u) == 0u && args->scale.row_group_stride_entries == args->input_dimension / 128u && args->groups <= 65535u && args->output_dimension >= 64u ) {
		const uint32_t mean = (args->rows + args->groups - 1u) / args->groups;
		if ( mean >= 16u ) {
			const uint32_t tm = mean > 64u ? 128u : (mean > 32u ? 64u : 32u), kid = tm == 128u ? LINEARSKL2_std_gemm_grp_fp8_128x128 : (tm == 64u ? LINEARSKL2_std_gemm_grp_fp8_64x128 : LINEARSKL2_std_gemm_grp_fp8_32x128), sh = tm == 32u ? 73728u : 98304u;
			uint32_t sl = (uint32_t)(((uint64_t)args->rows + (uint64_t)args->groups * tm - 1u) / ((uint64_t)args->groups * tm));
			if ( sl < 1u ) sl = 1u;
			if ( sl > 8u ) sl = 8u;
			const SparkGpuArg ga[12] = { SparkGpuArgP(args->weight), SparkGpuArgP(args->activation), SparkGpuArgP(args->output_bf16), SparkGpuArgP(args->scale.data), SparkGpuArgP(args->group_row_offset), SparkGpuArgP(args->source_row_map), SparkGpuArgU32((uint32_t)(args->weight_group_bytes >> 4u)), SparkGpuArgU32((uint32_t)args->scale.group_stride_entries), SparkGpuArgU32(sl), SparkGpuArgU32(args->groups), SparkGpuArgU32(args->input_dimension), SparkGpuArgU32(args->output_dimension) };
			return LinearSkl2LaunchArgs(kid, (args->output_dimension + 127u) / 128u, args->groups, sl, 256u, 1u, sh, stream, ga, 12u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
	}
	n_tiles = (args->output_dimension + 63u) / 64u; gx = n_tiles; gy = (args->rows + 63u) / 64u; gz = 1u;
	mode_flags = 0u; rows_or_groups = args->rows;
	if ( args->group_row_offset != 0 ) {
		uint32_t slots = (uint32_t)(((uint64_t)args->rows + (uint64_t)args->groups * 64u - 1u) / ((uint64_t)args->groups * 64u));
		if ( slots < 1u ) slots = 1u;
		if ( slots > 8u ) slots = 8u;
		gy = args->groups; gz = slots; mode_flags = 1u | (slots << 8u); rows_or_groups = args->groups;
	}
	w_grp_chunks = (uint32_t)(args->weight_group_bytes >> 4u);
	{
		const SparkGpuArg ga[21] = {
			SparkGpuArgP(args->weight), SparkGpuArgP(args->activation), SparkGpuArgP(args->output_bf16), SparkGpuArgP(args->output_f32), SparkGpuArgP(0),
			SparkGpuArgP(args->scale.data), SparkGpuArgP(args->scale.global_data), SparkGpuArgP(args->group_row_offset), SparkGpuArgP(args->source_row_map), SparkGpuArgP(0),
			SparkGpuArgU32(w_grp_chunks), SparkGpuArgU32((uint32_t)args->scale.group_stride_entries), SparkGpuArgU32((uint32_t)args->scale.row_group_stride_entries),
			SparkGpuArgU32(1u), SparkGpuArgU32(mode_flags), SparkGpuArgU32(rows_or_groups), SparkGpuArgU32(0xffffffffu),
			SparkGpuArgU32(args->input_dimension), SparkGpuArgU32(args->output_dimension), SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset)
		};
		LmLinearSkl2CheckGemmArgs(ga, 21u);
		if ( LinearSkl2LaunchArgs(LmLinearSkl2GemmId(fmt), gx, gy, gz, 128u, 1u, 0u, stream, ga, 21u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t LmStreamGemmGroupedC(LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *activation,
	uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *source_row_map, uint32_t groups, uint32_t packed_rows,
	uint32_t input_dimension, uint32_t output_dimension, uint32_t multiprocessors, SparkGpuStream stream)
{
	LmStreamGemmArguments args = { activation, (const uint8_t *)weight, group_row_offset, source_row_map, output_bf16, 0, scale,
		(uint64_t)output_dimension * input_dimension * LmFormatInfo(fmt).stream_elem_bytes, packed_rows, groups, input_dimension, output_dimension, output_dimension, 0u };
	return LmStreamGemmLaunchC(fmt, &args, multiprocessors, stream);
}
static inline int32_t LmStreamGemmDenseC(LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *activation,
	uint16_t *output_bf16, float *output_f32, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension,
	uint32_t output_row_stride, uint32_t output_column_offset, uint32_t multiprocessors, SparkGpuStream stream)
{
	LmStreamGemmArguments args = { activation, (const uint8_t *)weight, 0, 0, output_bf16, output_f32, scale,
		(uint64_t)output_dimension * input_dimension * LmFormatInfo(fmt).stream_elem_bytes, rows, 1u, input_dimension, output_dimension,
		output_row_stride != 0u ? output_row_stride : output_dimension, output_column_offset };
	return LmStreamGemmLaunchC(fmt, &args, multiprocessors, stream);
}
