#pragma once

#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/gemm.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/weight_prefetch.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include <stdint.h>
#include <string.h>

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
	uint32_t rows;
	uint32_t groups;
	uint32_t input_dimension;
	uint32_t output_dimension;
	uint32_t output_row_stride;
	uint32_t output_column_offset;
} LmStreamGemmArguments;

static inline uint32_t LmStreamInputMult(LmWeightFormat fmt)
{
	const LmFormatMeta m = LmFormatInfo(fmt);
	return m.scale_group != 0u ? LM_STREAM_SCALE_K : (16u / m.stream_elem_bytes);
}

#define LmStreamInputMultipleC LmStreamInputMult

static inline uint32_t LmStreamScaleFitsC(
	LmWeightFormat fmt, const LmScaleTensor *scale, uint32_t groups, uint32_t output, uint32_t input)
{
	const LmFormatMeta m = LmFormatInfo(fmt);
	if ( m.scale_group == 0u )
		return scale->encoding == LM_SCALE_ENCODING_NONE ? 1u : 0u;
	if ( scale->encoding != m.scale_encoding || scale->reserved != 0u || scale->data == 0 )
		return 0u;
	if ( scale->row_group_size != 1u || scale->k_group_size != m.scale_group )
		return 0u;
	return scale->group_count >= groups && scale->row_count >= output && scale->input_dimension >= input ? 1u : 0u;
}

static inline uint32_t LmStreamShapeOk(LmWeightFormat fmt, const LmStreamGemmArguments *args)
{
	if ( args->rows == 0u || args->input_dimension == 0u || args->output_dimension == 0u )
		return 0u;
	if ( (args->input_dimension % LmStreamInputMult(fmt)) != 0u )
		return 0u;
	if ( ((args->output_dimension | args->output_column_offset | args->output_row_stride) & 1u) != 0u )
		return 0u;
	return args->output_row_stride >= args->output_column_offset + args->output_dimension ? 1u : 0u;
}

static inline uint32_t LmStreamGroupsOk(const LmStreamGemmArguments *args, uint32_t elem_bytes)
{
	if ( args->group_row_offset == 0 )
		return args->groups <= 1u && args->source_row_map == 0 ? 1u : 0u;
	if ( args->groups == 0u )
		return 0u;
	const uint64_t need = (uint64_t)args->output_dimension * args->input_dimension * elem_bytes;
	return args->groups <= 1u || args->weight_group_bytes >= need ? 1u : 0u;
}

static inline int32_t LmStreamGemmValidateC(
	LmWeightFormat fmt, const LmStreamGemmArguments *args, uint32_t multiprocessors)
{
	const LmFormatMeta m = LmFormatInfo(fmt);
	if ( m.stream_supported == 0u || args == 0 || multiprocessors == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->activation == 0 || args->weight == 0 || (args->output_bf16 == 0) == (args->output_f32 == 0) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( LmStreamShapeOk(fmt, args) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uintptr_t align16 = (uintptr_t)args->activation | (uintptr_t)args->weight | (uintptr_t)args->weight_group_bytes;
	const uintptr_t align8 = (uintptr_t)args->output_bf16 | (uintptr_t)args->output_f32;
	if ( (align16 & 15u) != 0u || (align8 & 7u) != 0u || LmStreamGroupsOk(args, m.stream_elem_bytes) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t groups = args->group_row_offset == 0 ? 1u : args->groups;
	if ( (groups + 1u) * 4u > LM_STREAM_SHARED_LIMIT - LM_STREAM_STAGE_BUDGET ||
		LmStreamScaleFitsC(fmt, &args->scale, groups, args->output_dimension, args->input_dimension) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LM_LAUNCH_OK;
}

typedef struct LmStreamMulti128Args
{
	const uint8_t *w[4];
	const void *sc[4];
	uint16_t *out[4];
	uint32_t n[4];
	uint32_t tp[5];
	uint32_t cnt;
} LmStreamMulti128Args;

typedef struct LmStreamMultiReq
{
	LmWeightFormat fmt;
	uint32_t tm;
	uint32_t mtm;
	uint32_t nt64;
	const LmStreamMulti128Args *ma;
	const uint16_t *act;
	uint32_t rows;
	uint32_t in_dim;
	SparkGpuStream stream;
} LmStreamMultiReq;

static inline int32_t LmStreamMultiRun(const LmStreamMultiReq *q)
{
	const uint64_t eb = (uint64_t)q->in_dim * LmFormatInfo(q->fmt).stored_bits / 8u;
	for ( uint32_t i = 0u; i < q->ma->cnt && i < 4u; ++i )
		LmWeightPrefetchNote(q->stream, q->ma->w[i], (uint64_t)q->ma->n[i] * eb);
	const SparkGpuArg ga[4] = {
		SparkGpuArgBuf(q->ma, 136u, 8u), SparkGpuArgP(q->act),
		SparkGpuArgU32(q->rows), SparkGpuArgU32(q->in_dim)
	};
	const uint32_t kid = q->fmt == LM_FMT_FP8
		? LINEARSKL2_std_gemm_multi_fp8_128x128 : LINEARSKL2_std_gemm_multi_mxfp8_128x128;
	const uint32_t smem = q->fmt == LM_FMT_FP8 ? 49152u : 101376u;
	const SparkGpuError err = LinearSkl2LaunchArgs(
		kid, (q->rows + 127u) / 128u, q->ma->tp[q->ma->cnt], 1u, 256u, 1u, smem, q->stream, ga, 4u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStreamGemmMulti128LaunchC(fmt_, ma_, act_, rws_, id_, sm_) \
	LmStreamMultiRun(&(const LmStreamMultiReq){ (fmt_), 0u, 0u, 0u, (ma_), (act_), (rws_), (id_), (sm_) })

static inline int32_t LmStreamTileRun(const LmStreamMultiReq *q)
{
	const uint32_t kid = q->tm == 32u ? LINEARSKL2_std_gemm_multi_fp8_32x64 : LINEARSKL2_std_gemm_multi_fp8_64x64;
	const uint32_t smem = q->tm == 32u ? 32768u : 49152u;
	const SparkGpuArg ga[4] = {
		SparkGpuArgBuf(q->ma, 136u, 8u), SparkGpuArgP(q->act),
		SparkGpuArgU32(q->rows), SparkGpuArgU32(q->in_dim)
	};
	const SparkGpuError err = LinearSkl2LaunchArgs(kid, q->mtm, q->nt64, 1u, 256u, 1u, smem, q->stream, ga, 4u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmMultiTileC(tm_, mtm_, nt_, ma_, act_, rws_, k_, sm_) \
	LmStreamTileRun(&(const LmStreamMultiReq){ LM_FMT_FP8, (tm_), (mtm_), (nt_), (ma_), (act_), (rws_), (k_), (sm_) })

static inline int32_t LmStreamFastBf16(
	LmWeightFormat fmt, const LmStreamGemmArguments *a, uint64_t tiles, SparkGpuStream s)
{
	if ( (fmt != LM_FMT_BF16 && fmt != LM_FMT_BF16_B32) || (a->input_dimension & 63u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const uint32_t bf_ok = a->output_bf16 != 0 && a->output_f32 == 0 ? 1u : 0u;
	const uint32_t f32_ok = a->output_bf16 == 0 && a->output_f32 != 0 && (a->output_dimension & 1u) == 0u ? 1u : 0u;
	if ( bf_ok == 0u && f32_ok == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const void *out_p = a->output_f32 != 0 ? (const void *)a->output_f32 : (const void *)a->output_bf16;
	const SparkGpuArg ga[6] = {
		SparkGpuArgP(a->weight), SparkGpuArgP(a->activation), SparkGpuArgP(out_p),
		SparkGpuArgU32(a->rows), SparkGpuArgU32(a->input_dimension), SparkGpuArgU32(a->output_dimension)
	};
	const uint32_t kid = a->output_f32 != 0 ? LINEARSKL2_std_gemm_bf16_f32_128x128 : LINEARSKL2_std_gemm_bf16_128x128;
	return LinearSkl2LaunchArgs(kid, (uint32_t)tiles, 1u, 1u, 256u, 1u, 98304u, s, ga, 6u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmStreamFastQuant(
	LmWeightFormat fmt, const LmStreamGemmArguments *a, uint32_t big128, SparkGpuStream s)
{
	const uint32_t grp_k = fmt == LM_FMT_FP8 ? 128u : 32u;
	if ( a->output_bf16 == 0 || a->output_f32 != 0 || (fmt != LM_FMT_FP8 && fmt != LM_FMT_MXFP8) )
		return LM_LAUNCH_ERR_SHAPE;
	if ( (a->input_dimension & 127u) != 0u || a->scale.row_group_stride_entries != a->input_dimension / grp_k ||
		((uintptr_t)a->scale.data & 3u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const uint64_t mt = ((uint64_t)a->rows + 127u) / 128u;
	const uint64_t nt = ((uint64_t)a->output_dimension + 127u) / 128u;
	LmStreamMulti128Args ma;
	memset(&ma, 0, sizeof(ma));
	ma.w[0] = a->weight;
	ma.sc[0] = a->scale.data;
	ma.out[0] = a->output_bf16;
	ma.n[0] = a->output_dimension;
	ma.cnt = 1u;
	if ( (fmt == LM_FMT_MXFP8 || big128 != 0u) && nt <= 65535u && mt <= 65535u )
	{
		ma.tp[1] = (uint32_t)nt;
		return LmStreamGemmMulti128LaunchC(fmt, &ma, a->activation, a->rows, a->input_dimension, s);
	}
	const uint64_t nt64 = ((uint64_t)a->output_dimension + 63u) / 64u;
	const uint32_t tm = (a->rows <= 48u || nt64 * ((a->rows + 63u) / 64u) < 96u) ? 32u : 64u;
	const uint32_t mtm = (a->rows + tm - 1u) / tm;
	if ( fmt == LM_FMT_FP8 && a->rows > 4u && nt64 <= 65535u && mtm <= 65535u )
	{
		ma.tp[1] = (uint32_t)nt64;
		return LmMultiTileC(tm, mtm, (uint32_t)nt64, &ma, a->activation, a->rows, a->input_dimension, s);
	}
	return LM_LAUNCH_ERR_SHAPE;
}

static inline int32_t LmStreamFastQ128(
	LmWeightFormat fmt, const LmStreamGemmArguments *a, uint64_t mt, uint64_t nt, SparkGpuStream s)
{
	const uint32_t k_mask = fmt == LM_FMT_FP8 ? 63u : 127u;
	if ( (fmt != LM_FMT_FP8 && fmt != LM_FMT_MXFP8) || (a->input_dimension & k_mask) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( nt > 65535u || mt > 65535u || (a->output_dimension & 1u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	uint32_t smem = 0u;
	const uint32_t kid = LmLinearSkl2GemmQ128Id(fmt, &smem);
	const SparkGpuArg ga[15] = {
		SparkGpuArgP(a->weight), SparkGpuArgP(a->activation), SparkGpuArgP(a->output_bf16),
		SparkGpuArgP(a->output_f32), SparkGpuArgP(0), SparkGpuArgP(a->scale.data),
		SparkGpuArgP(a->scale.global_data), SparkGpuArgP(0),
		SparkGpuArgU32((uint32_t)a->scale.row_group_stride_entries), SparkGpuArgU32(1u),
		SparkGpuArgU32(a->rows), SparkGpuArgU32(a->input_dimension), SparkGpuArgU32(a->output_dimension),
		SparkGpuArgU32(a->output_row_stride), SparkGpuArgU32(a->output_column_offset)
	};
	return LinearSkl2LaunchArgs(kid, (uint32_t)nt, (uint32_t)mt, 1u, 256u, 1u, smem, s, ga, 15u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmStreamFastTile(
	LmWeightFormat fmt, const LmStreamGemmArguments *a, uint32_t mps, SparkGpuStream s)
{
	const uint64_t mt = ((uint64_t)a->rows + 127u) / 128u;
	const uint64_t nt = ((uint64_t)a->output_dimension + 127u) / 128u;
	const uint64_t tiles = mt * nt;
	const uint32_t big128 = (a->rows > 96u && tiles * 2u >= mps) ? 1u : 0u;
	const uint32_t allow = (fmt == LM_FMT_MXFP8 || (fmt == LM_FMT_FP8 && a->rows > 4u) || big128 != 0u) ? 1u : 0u;
	if ( a->group_row_offset != 0 || a->output_column_offset != 0u || a->output_row_stride != a->output_dimension )
		return LM_LAUNCH_ERR_SHAPE;
	if ( allow == 0u || tiles > 0x7FFFFFFFull )
		return LM_LAUNCH_ERR_SHAPE;
	int32_t st = LmStreamFastBf16(fmt, a, tiles, s);
	if ( st != LM_LAUNCH_ERR_SHAPE )
		return st;
	st = LmStreamFastQuant(fmt, a, big128, s);
	if ( st != LM_LAUNCH_ERR_SHAPE )
		return st;
	if ( fmt == LM_FMT_MXFP8 || big128 != 0u )
		return LmStreamFastQ128(fmt, a, mt, nt, s);
	return LM_LAUNCH_ERR_SHAPE;
}

#define LmStreamGemmFast128C LmStreamFastTile

static inline int32_t LmStreamTryB32(LmWeightFormat fmt, const LmStreamGemmArguments *args, SparkGpuStream stream)
{
	if ( args->group_row_offset != 0 || args->rows > 32u || (fmt != LM_FMT_BF16 && fmt != LM_FMT_BF16_B32) )
		return LM_LAUNCH_ERR_SHAPE;
	if ( (args->input_dimension & 63u) != 0u || (args->output_dimension & 1u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const SparkGpuArg ga[15] = {
		SparkGpuArgP(args->weight), SparkGpuArgP(args->activation), SparkGpuArgP(args->output_bf16),
		SparkGpuArgP(args->output_f32), SparkGpuArgP(0), SparkGpuArgP(args->scale.data),
		SparkGpuArgP(args->scale.global_data), SparkGpuArgP(0),
		SparkGpuArgU32((uint32_t)args->scale.row_group_stride_entries), SparkGpuArgU32(1u),
		SparkGpuArgU32(args->rows), SparkGpuArgU32(args->input_dimension), SparkGpuArgU32(args->output_dimension),
		SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset)
	};
	const SparkGpuError err = LinearSkl2LaunchArgs(
		LINEARSKL2_std_gemm_b32_bf16_128, (args->output_dimension + 63u) / 64u,
		1u, 1u, 128u, 1u, 0u, stream, ga, 15u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t LmStreamGrpReady(LmWeightFormat fmt, const LmStreamGemmArguments *a)
{
	if ( a->group_row_offset == 0 || fmt != LM_FMT_FP8 || a->output_bf16 == 0 || a->output_f32 != 0 )
		return 0u;
	if ( a->output_column_offset != 0u || a->output_row_stride != a->output_dimension )
		return 0u;
	if ( (a->input_dimension & 127u) != 0u || a->scale.row_group_stride_entries != a->input_dimension / 128u )
		return 0u;
	return a->groups <= 65535u && a->output_dimension >= 64u ? 1u : 0u;
}

static inline uint32_t LmStreamClampSlots(uint64_t rows, uint64_t groups, uint32_t tile_m)
{
	uint32_t sl = (uint32_t)((rows + groups * tile_m - 1u) / (groups * tile_m));
	if ( sl < 1u )
		return 1u;
	return sl > 8u ? 8u : sl;
}

static inline int32_t LmStreamTryGrp(LmWeightFormat fmt, const LmStreamGemmArguments *a, SparkGpuStream stream)
{
	if ( LmStreamGrpReady(fmt, a) == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const uint32_t mean = (a->rows + a->groups - 1u) / a->groups;
	if ( mean < 16u )
		return LM_LAUNCH_ERR_SHAPE;
	const uint32_t tm = mean > 64u ? 128u : 32u;
	const uint32_t tile = (mean > 32u && mean <= 64u) ? 64u : tm;
	uint32_t kid = LINEARSKL2_std_gemm_grp_fp8_32x128;
	if ( tile == 128u )
		kid = LINEARSKL2_std_gemm_grp_fp8_128x128;
	else if ( tile == 64u )
		kid = LINEARSKL2_std_gemm_grp_fp8_64x128;
	const uint32_t sh = tile == 32u ? 73728u : 98304u;
	const uint32_t sl = LmStreamClampSlots(a->rows, a->groups, tile);
	const SparkGpuArg ga[12] = {
		SparkGpuArgP(a->weight), SparkGpuArgP(a->activation), SparkGpuArgP(a->output_bf16),
		SparkGpuArgP(a->scale.data), SparkGpuArgP(a->group_row_offset), SparkGpuArgP(a->source_row_map),
		SparkGpuArgU32((uint32_t)(a->weight_group_bytes >> 4u)), SparkGpuArgU32((uint32_t)a->scale.group_stride_entries),
		SparkGpuArgU32(sl), SparkGpuArgU32(a->groups),
		SparkGpuArgU32(a->input_dimension), SparkGpuArgU32(a->output_dimension)
	};
	const SparkGpuError err = LinearSkl2LaunchArgs(
		kid, (a->output_dimension + 127u) / 128u, a->groups, sl, 256u, 1u, sh, stream, ga, 12u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmStreamFallbackRun(LmWeightFormat fmt, const LmStreamGemmArguments *args, SparkGpuStream stream)
{
	const uint32_t gx = (args->output_dimension + 63u) / 64u;
	uint32_t gy = (args->rows + 63u) / 64u;
	uint32_t gz = 1u;
	uint32_t mode_flags = 0u;
	uint32_t rows_or_groups = args->rows;
	if ( args->group_row_offset != 0 )
	{
		const uint32_t slots = LmStreamClampSlots(args->rows, args->groups, 64u);
		gy = args->groups;
		gz = slots;
		mode_flags = 1u | (slots << 8u);
		rows_or_groups = args->groups;
	}
	const SparkGpuArg ga[21] = {
		SparkGpuArgP(args->weight), SparkGpuArgP(args->activation), SparkGpuArgP(args->output_bf16),
		SparkGpuArgP(args->output_f32), SparkGpuArgP(0), SparkGpuArgP(args->scale.data),
		SparkGpuArgP(args->scale.global_data), SparkGpuArgP(args->group_row_offset),
		SparkGpuArgP(args->source_row_map), SparkGpuArgP(0),
		SparkGpuArgU32((uint32_t)(args->weight_group_bytes >> 4u)),
		SparkGpuArgU32((uint32_t)args->scale.group_stride_entries),
		SparkGpuArgU32((uint32_t)args->scale.row_group_stride_entries),
		SparkGpuArgU32(1u), SparkGpuArgU32(mode_flags), SparkGpuArgU32(rows_or_groups), SparkGpuArgU32(0xffffffffu),
		SparkGpuArgU32(args->input_dimension), SparkGpuArgU32(args->output_dimension),
		SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset)
	};
	LmLinearSkl2CheckGemmArgs(ga, 21u);
	if ( LinearSkl2LaunchArgs(LmLinearSkl2GemmId(fmt), gx, gy, gz, 128u, 1u, 0u, stream, ga, 21u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t LmStreamGemmLaunchC(
	LmWeightFormat fmt, const LmStreamGemmArguments *args, uint32_t multiprocessors, SparkGpuStream stream)
{
	int32_t status = LmStreamGemmValidateC(fmt, args, multiprocessors);
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( args->group_row_offset == 0 )
	{
		const uint64_t elems = (uint64_t)args->output_dimension * args->input_dimension;
		const uint64_t bytes = (elems * LmFormatInfo(fmt).stored_bits) / 8u;
		LmWeightPrefetchNote(stream, args->weight, bytes);
	}
	status = LmStreamFastTile(fmt, args, multiprocessors, stream);
	if ( status != LM_LAUNCH_ERR_SHAPE )
		return status;
	status = LmStreamTryB32(fmt, args, stream);
	if ( status != LM_LAUNCH_ERR_SHAPE )
		return status;
	status = LmStreamTryGrp(fmt, args, stream);
	if ( status != LM_LAUNCH_ERR_SHAPE )
		return status;
	return LmStreamFallbackRun(fmt, args, stream);
}

typedef struct LmStreamEntryReq
{
	LmWeightFormat fmt;
	const void *weight;
	LmScaleTensor scale;
	const uint16_t *activation;
	uint16_t *output_bf16;
	float *output_f32;
	const uint32_t *group_row_offset;
	const uint32_t *source_row_map;
	uint32_t groups;
	uint32_t rows;
	uint32_t input_dimension;
	uint32_t output_dimension;
	uint32_t output_row_stride;
	uint32_t output_column_offset;
	uint32_t multiprocessors;
	SparkGpuStream stream;
} LmStreamEntryReq;

static inline int32_t LmStreamEntryRun(const LmStreamEntryReq *q)
{
	const uint32_t stride = q->output_row_stride != 0u ? q->output_row_stride : q->output_dimension;
	const uint64_t grp_bytes = (uint64_t)q->output_dimension * q->input_dimension * LmFormatInfo(q->fmt).stream_elem_bytes;
	const LmStreamGemmArguments args = {
		q->activation, (const uint8_t *)q->weight, q->group_row_offset, q->source_row_map,
		q->output_bf16, q->output_f32, q->scale, grp_bytes, q->rows, q->groups,
		q->input_dimension, q->output_dimension, stride, q->output_column_offset
	};
	return LmStreamGemmLaunchC(q->fmt, &args, q->multiprocessors, q->stream);
}

#define LmStreamGemmGroupedC(fmt_, w_, sc_, act_, ob_, gro_, srm_, gr_, pr_, id_, od_, mp_, sm_) \
	LmStreamEntryRun(&(const LmStreamEntryReq){ \
		(fmt_), (w_), (sc_), (act_), (ob_), 0, (gro_), (srm_), (gr_), (pr_), (id_), (od_), (od_), 0u, (mp_), (sm_) })

#define LmStreamGemmDenseC(fmt_, w_, sc_, act_, ob_, of_, rw_, id_, od_, ors_, oco_, mp_, sm_) \
	LmStreamEntryRun(&(const LmStreamEntryReq){ \
		(fmt_), (w_), (sc_), (act_), (ob_), (of_), 0, 0, 1u, (rw_), (id_), (od_), (ors_), (oco_), (mp_), (sm_) })
