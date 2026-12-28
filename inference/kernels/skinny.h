#pragma once

#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp4.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/formats/nvfp4.h"
#include "inference/kernels/gemm.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/weight_prefetch.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include <stdint.h>
#include <string.h>

#define LM_SKINNY_ROWS 8u
#define LM_SKINNY_ROWS_MID 4u
#define LM_SKINNY_ROWS_WIDE 16u
#define LM_SKINNY_THREADS 256u
#define LM_SKINNY_CHUNK_BYTES 16u
#define LM_SKINNY_GROUPED_MAX_MEAN_ROWS 16u
#define LM_SKINNY_GROUPED_NEURONS 4u
#define LM_SKINNY_GROUPED_MAX_GROUPS 1024u
#define LM_SKINNY_ROWS_MIN_TASKS 256u
#define LM_SKINNY_FRAME_DEPTH 4u
#define LM_SKINNY_FRAME_MIN_BLOCKS 2u
#define LM_SKINNY_FRAME_WARPS_PER_SM 8u
#define LM_SKINNY_SPLIT_WARPS (LM_SKINNY_THREADS / LM_WARP_LANES)
#define LM_SKINNY_SPLIT_MAX_OUTPUTS 384u
#define LM_SKINNY_SPLIT_BLOCKS_PER_SM 3u
#define LM_SKINNY_MULTI_MAX 4u
#define LM_SKINNY_CELL_NEURONS 16u
#define LM_SKINNY_CELL_ROWS 17u
#define LM_SKINNY_CELL_TILE_K 32u
#define LM_SKINNY_CELL_BATCH 16u
#define LM_SKINNY_CELL_GROUP_CACHE 1024u
#define LM_SKINNY_CELL_SHARED_TILES 8u
#define LM_SKINNY_CELL_SHORT_BATCH 4u
#define LM_SKINNY_CELL_SPREAD_THREADS 32u
#define LM_SKINNY_CELL_SPLIT_WARPS 4u
#define LM_SKINNY_CELL_SPLIT_BATCH 8u

typedef struct LmSkinnyArguments
{
	const uint8_t *weight;
	const uint16_t *activation;
	uint16_t *output_bf16;
	float *output_f32;
	const uint32_t *route_expert;
	const uint32_t *route_packed_row;
	const uint32_t *group_row_offset;
	const uint32_t *route_source_token;
	LmScaleTensor scale;
	uint64_t weight_group_bytes;
	uint32_t rows;
	uint32_t pairs;
	uint32_t top_k;
	uint32_t activation_packed;
	uint32_t groups;
	uint32_t input_dimension;
	uint32_t output_dimension;
	uint32_t output_row_stride;
	uint32_t output_column_offset;
	const uint32_t *skip_sequence_of_row;
	const uint32_t *skip_context_length;
	const uint32_t *skip_row_position;
	uint32_t skip_max_context;
} LmSkinnyArguments;

typedef struct LmSkinnyDenseTarget
{
	const void *weight;
	uint16_t *output_bf16;
	float *output_f32;
	uint32_t output_dimension;
	uint32_t output_row_stride;
	uint32_t output_column_offset;
	LmScaleTensor scale;
} LmSkinnyDenseTarget;

typedef struct LmSkinnyMultiArguments
{
	LmSkinnyArguments part[LM_SKINNY_MULTI_MAX];
	uint32_t count;
} LmSkinnyMultiArguments;

typedef struct LmSkinnyMultiDesc
{
	uint64_t weight[LM_SKINNY_MULTI_MAX];
	uint64_t output_bf16[LM_SKINNY_MULTI_MAX];
	uint64_t output_f32[LM_SKINNY_MULTI_MAX];
	uint64_t scale_data[LM_SKINNY_MULTI_MAX];
	uint32_t out_dim[LM_SKINNY_MULTI_MAX];
	uint32_t out_stride[LM_SKINNY_MULTI_MAX];
	uint32_t out_col_off[LM_SKINNY_MULTI_MAX];
	uint32_t sc_row_stride[LM_SKINNY_MULTI_MAX];
	uint32_t blk_prefix[LM_SKINNY_MULTI_MAX];
	uint32_t count;
	uint32_t skip_mask;
} LmSkinnyMultiDesc;

_Static_assert(sizeof(LmSkinnyMultiDesc) == 216u && _Alignof(LmSkinnyMultiDesc) == 8u, "skinny multi desc ABI");

typedef struct LmSkinnyCellArguments
{
	const uint8_t *weight;
	const uint16_t *activation;
	uint16_t *output_bf16;
	const uint32_t *group_row_offset;
	const uint32_t *route_source_token;
	uint64_t group_bytes;
	uint32_t groups;
	uint32_t packed_rows;
	uint32_t activation_packed;
	uint32_t input_dimension;
	uint32_t output_dimension;
	uint32_t k_tiles;
	uint32_t cells;
} LmSkinnyCellArguments;

static inline int32_t LmSkinnyMultiprocessors(uint32_t *out)
{
	int32_t dev = 0;
	int32_t cnt = 0;
	if ( out == 0 || SparkGpuGetDevice(&dev) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( SparkGpuDeviceGetAttribute(&cnt, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != SPARK_GPU_SUCCESS || cnt <= 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	*out = (uint32_t)cnt;
	return LM_LAUNCH_OK;
}

static inline uint32_t LmSkinnyAligned(const void *p)
{
	return (((uintptr_t)p % LM_SKINNY_CHUNK_BYTES) == 0u) ? 1u : 0u;
}

static inline uint32_t LmSkinnyExpertPairsFit(uint32_t pairs, uint32_t top_k)
{
	return (pairs != 0u && top_k != 0u && pairs <= LM_SKINNY_ROWS * top_k) ? 1u : 0u;
}

static inline uint32_t LmSkinnyCellShapeFits(uint32_t k, uint32_t n, uint32_t tk)
{
	if ( tk != LM_SKINNY_CELL_TILE_K || k == 0u || n == 0u )
		return 0u;
	return (k % LM_SKINNY_CELL_TILE_K) == 0u && (n % LM_SKINNY_CELL_NEURONS) == 0u ? 1u : 0u;
}

static inline uint32_t LmSkinnyScaleFitsC(LmWeightFormat fmt, const LmSkinnyArguments *a)
{
	const LmFormatMeta m = LmFormatInfo(fmt);
	const LmScaleTensor *sc = &a->scale;
	if ( sc->encoding != m.scale_encoding || LmScaleTensorIsValid(sc) == 0u )
		return 0u;
	if ( m.scale_group == 0u )
		return 1u;
	const uint32_t need_grp = a->groups != 0u ? a->groups : 1u;
	if ( sc->row_group_size != 1u || sc->k_group_size != m.scale_group || sc->group_count < need_grp )
		return 0u;
	return sc->row_count >= a->output_dimension && sc->input_dimension >= a->input_dimension ? 1u : 0u;
}

static inline int32_t LmSkinnyCheckOps(LmWeightFormat fmt, const LmSkinnyArguments *a)
{
	const LmFormatMeta m = LmFormatInfo(fmt);
	if ( a->weight == 0 || a->activation == 0 || (a->output_bf16 == 0) == (a->output_f32 == 0) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( a->input_dimension == 0u || a->output_dimension == 0u || (a->input_dimension % m.skinny_elements) != 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( LmSkinnyAligned(a->weight) == 0u || LmSkinnyAligned(a->activation) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( (a->weight_group_bytes % LM_SKINNY_CHUNK_BYTES) != 0u || LmSkinnyScaleFitsC(fmt, a) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LM_LAUNCH_OK;
}

#define LmSkinnyValidateOperandsC LmSkinnyCheckOps

static inline int32_t LmSkinnyValidateC(LmWeightFormat fmt, const LmSkinnyArguments *a, uint32_t any_rows)
{
	if ( LmSkinnyCheckOps(fmt, a) != LM_LAUNCH_OK || a->rows == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t gr = a->route_expert != 0 ? 1u : 0u;
	if ( a->rows > LM_SKINNY_ROWS_WIDE && (any_rows == 0u || gr != 0u || a->group_row_offset != 0) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( gr != 0u && (a->rows != 1u || LmSkinnyExpertPairsFit(a->pairs, a->top_k) == 0u) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( a->output_column_offset > a->output_row_stride ||
		a->output_dimension > a->output_row_stride - a->output_column_offset )
		SPARK_FAIL(LM_LAUNCH_ERR_OUTPUT);
	return LM_LAUNCH_OK;
}

typedef struct LmSkinnyGrpLaunchReq
{
	LmWeightFormat fmt;
	const LmSkinnyArguments *a;
	const uint32_t *idx0;
	const uint32_t *idx1;
	uint32_t mode_flags;
	uint32_t gy;
	uint32_t top_k;
	SparkGpuStream stream;
} LmSkinnyGrpLaunchReq;

static inline int32_t LmSkinnyGrpRun(const LmSkinnyGrpLaunchReq *q)
{
	const LmSkinnyArguments *a = q->a;
	const SparkGpuArg ga[18] = {
		SparkGpuArgP(a->weight), SparkGpuArgP(a->activation), SparkGpuArgP(a->output_bf16),
		SparkGpuArgP(a->output_f32), SparkGpuArgP(a->scale.data), SparkGpuArgP(a->scale.global_data),
		SparkGpuArgP(q->idx0), SparkGpuArgP(q->idx1), SparkGpuArgU32((uint32_t)(a->weight_group_bytes >> 4u)),
		SparkGpuArgU32(q->mode_flags), SparkGpuArgU32(q->gy), SparkGpuArgU32(q->top_k),
		SparkGpuArgU32(a->input_dimension), SparkGpuArgU32(a->output_dimension),
		SparkGpuArgU32(a->output_row_stride), SparkGpuArgU32(a->output_column_offset),
		SparkGpuArgU32((uint32_t)a->scale.group_stride_entries),
		SparkGpuArgU32((uint32_t)a->scale.row_group_stride_entries)
	};
	LmLinearSkl2CheckGroupedArgs(ga, 18u);
	const SparkGpuError err = LinearSkl2LaunchArgs(
		LmLinearSkl2GroupedId(q->fmt), (a->output_dimension + 7u) / 8u,
		q->gy, 1u, LM_SKINNY_THREADS, 1u, 0u, q->stream, ga, 18u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmSkinnyLaunchGroupedCommonC(fmt_, a_, i0_, i1_, mf_, gy_, tk_, sm_) \
	LmSkinnyGrpRun(&(const LmSkinnyGrpLaunchReq){ (fmt_), (a_), (i0_), (i1_), (mf_), (gy_), (tk_), (sm_) })

#define LM_SKINNY_SPLIT_CALL(fn_, a_, gy_, sm_) \
	fn_((a_)->output_dimension, (gy_), 1u, 0u, 1u, (sm_), (a_)->weight, (a_)->activation, \
		(a_)->output_bf16, (a_)->output_f32, (a_)->skip_sequence_of_row, (a_)->skip_context_length, \
		(a_)->skip_row_position, (a_)->skip_max_context, (a_)->rows, (a_)->input_dimension, \
		(a_)->output_dimension, (a_)->output_row_stride, (a_)->output_column_offset)

static inline int32_t LmSkinnySplitRun(const LmSkinnyArguments *a, SparkGpuStream sm)
{
	LmWeightPrefetchNote(sm, a->weight, (uint64_t)a->output_dimension * (a->input_dimension / 8u) * LM_SKINNY_CHUNK_BYTES);
	uint32_t tile = 16u;
	if ( a->rows <= 1u )
		tile = 1u;
	else if ( a->rows <= 4u )
		tile = 4u;
	else if ( a->rows <= 8u )
		tile = 8u;
	const uint32_t gy = (a->rows + tile - 1u) / tile;
	SparkGpuError e;
	if ( tile == 1u )
		e = LM_SKINNY_SPLIT_CALL(LinearSkl2_std_linear_skinny_split_bf16_r1, a, gy, sm);
	else if ( tile == 4u )
		e = LM_SKINNY_SPLIT_CALL(LinearSkl2_std_linear_skinny_split_bf16_256, a, gy, sm);
	else if ( tile == 8u )
		e = LM_SKINNY_SPLIT_CALL(LinearSkl2_std_linear_skinny_split_bf16_r8, a, gy, sm);
	else
		e = LM_SKINNY_SPLIT_CALL(LinearSkl2_std_linear_skinny_split_bf16_r16, a, gy, sm);
	return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#undef LM_SKINNY_SPLIT_CALL
#define LmSkinnyLaunchSplitBf16 LmSkinnySplitRun

static inline void LmSkinnyPickQuad(
	LmWeightFormat fmt, const LmSkinnyArguments *a, uint32_t k_ch, uint32_t *kid, uint32_t *gx)
{
	const uint32_t fit_wide = a->output_dimension <= 5632u && k_ch >= 112u ? 1u : 0u;
	const uint32_t fit_mid = a->output_dimension <= 2048u && k_ch >= 64u ? 1u : 0u;
	if ( a->rows != 1u || (fit_wide == 0u && fit_mid == 0u) )
		return;
	if ( fmt == LM_FMT_NVFP4 )
		*kid = LINEARSKL2_std_linear_nvfp_sk4;
	else if ( fmt == LM_FMT_FP8 )
		*kid = LINEARSKL2_std_linear_fp8_sk4;
	else if ( fmt == LM_FMT_BF16 || fmt == LM_FMT_BF16_B32 )
		*kid = LINEARSKL2_std_linear_bf16_sk4;
	else
		return;
	*gx = (a->output_dimension + 1u) >> 1u;
}

static inline int32_t LmSkinnyLaunchC(
	LmWeightFormat fmt, LmSkinnyArguments *a, SparkGpuStream sm, uint32_t any_rows, uint32_t allow_split)
{
	const LmFormatMeta m = LmFormatInfo(fmt);
	if ( a->output_row_stride == 0u )
		a->output_row_stride = a->output_dimension;
	const int32_t st = LmSkinnyValidateC(fmt, a, any_rows);
	if ( st != LM_LAUNCH_OK )
		return st;
	if ( a->route_expert != 0 )
		return LmSkinnyLaunchGroupedCommonC(
			fmt, a, a->route_expert, a->route_packed_row,
			a->activation_packed != 0u ? 2u : 0u, a->pairs, a->top_k, sm);
	const uint32_t k_ch = a->input_dimension / m.skinny_elements;
	if ( fmt == LM_FMT_BF16 && allow_split != 0u &&
		a->output_dimension <= LM_SKINNY_SPLIT_MAX_OUTPUTS && k_ch >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
		return LmSkinnySplitRun(a, sm);
	LmWeightPrefetchNote(sm, a->weight, (uint64_t)a->output_dimension * k_ch * LM_SKINNY_CHUNK_BYTES);
	const SparkGpuArg ga[16] = {
		SparkGpuArgP(a->weight), SparkGpuArgP(a->activation), SparkGpuArgP(a->output_bf16),
		SparkGpuArgP(a->output_f32), SparkGpuArgP(a->scale.data), SparkGpuArgP(a->scale.global_data),
		SparkGpuArgP(a->skip_sequence_of_row), SparkGpuArgP(a->skip_context_length),
		SparkGpuArgP(a->skip_row_position), SparkGpuArgU32(a->skip_max_context),
		SparkGpuArgU32(a->rows), SparkGpuArgU32(a->input_dimension), SparkGpuArgU32(a->output_dimension),
		SparkGpuArgU32(a->output_row_stride), SparkGpuArgU32(a->output_column_offset),
		SparkGpuArgU32((uint32_t)a->scale.row_group_stride_entries)
	};
	uint32_t tile = 4u;
	uint32_t kid = LmLinearSkl2DenseId(fmt, a->rows, &tile);
	uint32_t gx = (a->output_dimension + 7u) / 8u;
	LmSkinnyPickQuad(fmt, a, k_ch, &kid, &gx);
	LmLinearSkl2CheckDenseArgs(ga, 16u);
	const SparkGpuError err = LinearSkl2LaunchArgs(
		kid, gx, (a->rows + tile - 1u) / tile, 1u, LM_SKINNY_THREADS, 1u, 0u, sm, ga, 16u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

typedef struct LmSkinnySwigluReq
{
	LmWeightFormat fmt;
	const void *w;
	const uint16_t *act;
	uint16_t *out_bf16;
	uint32_t k;
	uint32_t ffn_rows;
	SparkGpuStream stream;
} LmSkinnySwigluReq;

static inline int32_t LmSkinnySwigluRun(const LmSkinnySwigluReq *q)
{
	const uint32_t kid = LmSwigluKid(q->fmt);
	const LmFormatMeta m = LmFormatInfo(q->fmt);
	if ( kid == UINT32_MAX || q->w == 0 || q->act == 0 || q->out_bf16 == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	if ( q->k == 0u || q->ffn_rows == 0u || (q->k % m.skinny_elements) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( LmSkinnyAligned(q->w) == 0u || LmSkinnyAligned(q->act) == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	LmWeightPrefetchNote(q->stream, q->w, (uint64_t)2u * q->ffn_rows * (q->k / m.skinny_elements) * LM_SKINNY_CHUNK_BYTES);
	const SparkGpuArg ga[5] = {
		SparkGpuArgP(q->w), SparkGpuArgP(q->act), SparkGpuArgP(q->out_bf16),
		SparkGpuArgU32(q->k), SparkGpuArgU32(q->ffn_rows)
	};
	return LinearSkl2LaunchArgs(kid, (q->ffn_rows + 7u) / 8u, 1u, 1u, 256u, 1u, 0u, q->stream, ga, 5u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmSkinnySwigluC(fmt_, w_, act_, ob_, k_, fr_, sm_) \
	LmSkinnySwigluRun(&(const LmSkinnySwigluReq){ (fmt_), (w_), (act_), (ob_), (k_), (fr_), (sm_) })

typedef struct LmSkinnyCallReq
{
	LmWeightFormat fmt;
	const void *w;
	LmScaleTensor sc;
	const uint16_t *act;
	uint16_t *ob;
	float *of;
	const uint32_t *idx0;
	const uint32_t *idx1;
	uint32_t rows;
	uint32_t groups;
	uint32_t pairs;
	uint32_t top_k;
	uint32_t ap;
	uint32_t k;
	uint32_t n;
	uint32_t st;
	uint32_t off;
	uint32_t any;
	uint32_t mode;
	SparkGpuStream stream;
} LmSkinnyCallReq;

static inline int32_t LmSkinnyDenseEntry(const LmSkinnyCallReq *q)
{
	LmSkinnyArguments a;
	memset(&a, 0, sizeof(a));
	a.weight = (const uint8_t *)q->w;
	a.activation = q->act;
	a.output_bf16 = q->ob;
	a.output_f32 = q->of;
	a.scale = LmScaleTensorNone();
	a.rows = q->rows;
	a.input_dimension = q->k;
	a.output_dimension = q->n;
	a.output_column_offset = q->off;
	if ( q->mode == 1u )
	{
		if ( q->fmt != LM_FMT_BF16 || q->k / 8u < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		a.output_row_stride = q->st != 0u ? q->st : q->n;
		const int32_t err = LmSkinnyValidateC(LM_FMT_BF16, &a, q->any);
		return err != LM_LAUNCH_OK ? err : LmSkinnySplitRun(&a, q->stream);
	}
	a.output_row_stride = q->st;
	return LmSkinnyLaunchC(q->fmt, &a, q->stream, q->any, 1u);
}

#define LmSkinnyDenseC(fmt_, w_, act_, ob_, of_, r_, k_, n_, st_, off_, sm_, any_) \
	LmSkinnyDenseEntry(&(const LmSkinnyCallReq){ \
		(fmt_), (w_), LmScaleTensorNone(), (act_), (ob_), (of_), 0, 0, \
		(r_), 0u, 0u, 0u, 0u, (k_), (n_), (st_), (off_), (any_), 0u, (sm_) })

#define LmSkinnyDenseSplitC(fmt_, w_, act_, ob_, of_, r_, k_, n_, st_, off_, sm_, any_) \
	LmSkinnyDenseEntry(&(const LmSkinnyCallReq){ \
		(fmt_), (w_), LmScaleTensorNone(), (act_), (ob_), (of_), 0, 0, \
		(r_), 0u, 0u, 0u, 0u, (k_), (n_), (st_), (off_), (any_), 1u, (sm_) })

static inline int32_t LmSkinnyExpertsEntry(const LmSkinnyCallReq *q)
{
	if ( q->mode == 2u && q->groups > LM_SKINNY_GROUPED_MAX_GROUPS )
		return LM_LAUNCH_ERR_SHAPE;
	LmSkinnyArguments a;
	memset(&a, 0, sizeof(a));
	a.weight = (const uint8_t *)q->w;
	a.activation = q->act;
	a.output_bf16 = q->ob;
	a.scale = q->sc;
	a.weight_group_bytes = (uint64_t)q->n * q->k * LmFormatInfo(q->fmt).stored_bits / 8u;
	a.rows = 1u;
	a.pairs = q->pairs;
	a.activation_packed = q->ap;
	a.input_dimension = q->k;
	a.output_dimension = q->n;
	if ( q->mode == 0u )
	{
		a.route_expert = q->idx0;
		a.route_packed_row = q->idx1;
		a.top_k = q->top_k;
		return LmSkinnyLaunchC(q->fmt, &a, q->stream, 0u, 1u);
	}
	a.group_row_offset = q->idx0;
	a.route_source_token = q->idx1;
	a.groups = q->groups;
	a.output_row_stride = q->n;
	if ( LmSkinnyCheckOps(q->fmt, &a) != LM_LAUNCH_OK || q->idx0 == 0 || (q->ap == 0u && q->idx1 == 0) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( q->groups == 0u || q->pairs == 0u || (q->any == 0u && q->pairs > LM_SKINNY_GROUPED_MAX_MEAN_ROWS * q->groups) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmSkinnyLaunchGroupedCommonC(
		q->fmt, &a, q->idx0, q->idx1, 1u | (q->ap != 0u ? 2u : 0u), q->groups, 1u, q->stream);
}

#define LmSkinnyExpertsC(fmt_, w_, sc_, act_, ob_, re_, rpr_, pr_, tk_, ap_, k_, n_, sm_) \
	LmSkinnyExpertsEntry(&(const LmSkinnyCallReq){ \
		(fmt_), (w_), (sc_), (act_), (ob_), 0, (re_), (rpr_), \
		1u, 0u, (pr_), (tk_), (ap_), (k_), (n_), 0u, 0u, 0u, 0u, (sm_) })

#define LmSkinnyGroupedExpertsC(fmt_, w_, sc_, act_, ob_, gro_, rst_, gr_, pr_, ap_, k_, n_, sm_, any_) \
	LmSkinnyExpertsEntry(&(const LmSkinnyCallReq){ \
		(fmt_), (w_), (sc_), (act_), (ob_), 0, (gro_), (rst_), \
		1u, (gr_), (pr_), 1u, (ap_), (k_), (n_), 0u, 0u, (any_), 1u, (sm_) })

#define LmSkinnyGroupedSingleRowC(fmt_, w_, sc_, act_, ob_, gro_, rst_, gr_, pr_, ap_, k_, n_, sm_) \
	LmSkinnyExpertsEntry(&(const LmSkinnyCallReq){ \
		(fmt_), (w_), (sc_), (act_), (ob_), 0, (gro_), (rst_), \
		1u, (gr_), (pr_), 1u, (ap_), (k_), (n_), 0u, 0u, 1u, 2u, (sm_) })

typedef struct LmSkinnyMultiReq
{
	LmWeightFormat fmt;
	const LmSkinnyDenseTarget *t;
	uint32_t cnt;
	const uint16_t *act;
	uint32_t r;
	uint32_t k;
	SparkGpuStream sm;
	uint32_t any;
	uint32_t spl;
	uint32_t sp;
	const uint32_t *ss;
	const uint32_t *sc;
	const uint32_t *sr;
	uint32_t smax;
} LmSkinnyMultiReq;

static inline int32_t LmSkinnyMultiFused(
	const LmSkinnyMultiReq *q, const LmSkinnyArguments *p, uint32_t k_chunks)
{
	LmSkinnyMultiDesc d;
	memset(&d, 0, sizeof(d));
	d.count = q->cnt;
	uint32_t blks = 0u;
	uint32_t tile = 4u;
	for ( uint32_t i = 0u; i < q->cnt; i++ )
	{
		LmWeightPrefetchNote(q->sm, p[i].weight, (uint64_t)p[i].output_dimension * k_chunks * LM_SKINNY_CHUNK_BYTES);
		d.weight[i] = (uint64_t)(uintptr_t)p[i].weight;
		d.output_bf16[i] = (uint64_t)(uintptr_t)p[i].output_bf16;
		d.output_f32[i] = (uint64_t)(uintptr_t)p[i].output_f32;
		d.scale_data[i] = (uint64_t)(uintptr_t)p[i].scale.data;
		d.out_dim[i] = p[i].output_dimension;
		d.out_stride[i] = p[i].output_row_stride;
		d.out_col_off[i] = p[i].output_column_offset;
		d.sc_row_stride[i] = (uint32_t)p[i].scale.row_group_stride_entries;
		d.blk_prefix[i] = blks;
		blks += (p[i].output_dimension + 7u) / 8u;
		if ( i == q->sp && q->smax != 0u )
			d.skip_mask |= 1u << i;
	}
	const SparkGpuArg ga[8] = {
		SparkGpuArgBuf(&d, (uint16_t)sizeof(d), 8u), SparkGpuArgP(q->act),
		SparkGpuArgP(q->ss), SparkGpuArgP(q->sc), SparkGpuArgP(q->sr),
		SparkGpuArgU32(q->smax), SparkGpuArgU32(q->r), SparkGpuArgU32(q->k)
	};
	const uint32_t kid = LmLinearSkl2MultiId(q->fmt, q->r, &tile);
	LmLinearSkl2CheckMultiArgs(ga, 8u);
	const SparkGpuError err = LinearSkl2LaunchArgs(
		kid, blks, (q->r + tile - 1u) / tile, 1u, LM_SKINNY_THREADS, 1u, 0u, q->sm, ga, 8u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmSkinnyFillTarget(const LmSkinnyMultiReq *q, uint32_t i, LmSkinnyArguments *a)
{
	memset(a, 0, sizeof(*a));
	a->weight = (const uint8_t *)q->t[i].weight;
	a->activation = q->act;
	a->output_bf16 = q->t[i].output_bf16;
	a->output_f32 = q->t[i].output_f32;
	a->scale = q->t[i].scale;
	a->rows = q->r;
	a->input_dimension = q->k;
	a->output_dimension = q->t[i].output_dimension;
	a->output_row_stride = q->t[i].output_row_stride != 0u ? q->t[i].output_row_stride : q->t[i].output_dimension;
	a->output_column_offset = q->t[i].output_column_offset;
	if ( i == q->sp )
	{
		a->skip_sequence_of_row = q->ss;
		a->skip_context_length = q->sc;
		a->skip_row_position = q->sr;
		a->skip_max_context = q->smax;
	}
	return LmSkinnyValidateC(q->fmt, a, q->any);
}

static inline int32_t LmSkinnyMultiRun(const LmSkinnyMultiReq *q)
{
	if ( q->t == 0 || q->cnt == 0u || q->cnt > LM_SKINNY_MULTI_MAX )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	uint64_t tot = 0u;
	LmSkinnyArguments p[LM_SKINNY_MULTI_MAX];
	for ( uint32_t i = 0u; i < q->cnt; i++ )
	{
		if ( LmSkinnyFillTarget(q, i, &p[i]) != LM_LAUNCH_OK )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		tot += p[i].output_dimension;
	}
	const uint32_t k_ch = q->k / LmFormatInfo(q->fmt).skinny_elements;
	const uint32_t allow_split = (q->spl > 1u || (q->spl != 0u && tot <= LM_SKINNY_SPLIT_MAX_OUTPUTS)) ? 1u : 0u;
	const uint32_t want_split = q->fmt == LM_FMT_BF16 && allow_split != 0u &&
		k_ch >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES ? 1u : 0u;
	if ( q->cnt >= 2u && (q->fmt == LM_FMT_BF16 || q->fmt == LM_FMT_FP8) && want_split == 0u )
		return LmSkinnyMultiFused(q, p, k_ch);
	for ( uint32_t i = 0u; i < q->cnt; i++ )
	{
		const int32_t st = LmSkinnyLaunchC(q->fmt, &p[i], q->sm, q->any, allow_split);
		if ( st != LM_LAUNCH_OK )
			return st;
	}
	return LM_LAUNCH_OK;
}

#define LmSkinnyDenseMultiC(fmt_, t_, cnt_, act_, r_, k_, sm_, any_, spl_, sp_, ss_, sc_, sr_, smx_) \
	LmSkinnyMultiRun(&(const LmSkinnyMultiReq){ \
		(fmt_), (t_), (cnt_), (act_), (r_), (k_), (sm_), (any_), (spl_), (sp_), (ss_), (sc_), (sr_), (smx_) })

typedef struct LmSkinnyCellReq
{
	const void *w;
	const void *ws;
	uint32_t pg;
	const uint16_t *act;
	uint16_t *ob;
	const uint32_t *gro;
	const uint32_t *rst;
	uint32_t gr;
	uint32_t pr;
	uint32_t ap;
	uint32_t k;
	uint32_t n;
	uint32_t tk;
	SparkGpuStream sm;
} LmSkinnyCellReq;

static inline uint32_t LmSkinnyCellValid(const LmSkinnyCellReq *q)
{
	if ( LmSkinnyCellShapeFits(q->k, q->n, q->tk) == 0u || q->w == 0 || q->act == 0 || q->ob == 0 )
		return 0u;
	if ( q->gro == 0 || q->gr == 0u || q->pr == 0u )
		return 0u;
	if ( q->ap == 0u && q->rst == 0 )
		return 0u;
	if ( q->ws != 0 && (q->pg > q->gr || LmSkinnyAligned(q->ws) == 0u) )
		return 0u;
	return LmSkinnyAligned(q->w) != 0u && LmSkinnyAligned(q->act) != 0u ? 1u : 0u;
}

static inline int32_t LmSkinnyCellRun(const LmSkinnyCellReq *q)
{
	if ( LmSkinnyCellValid(q) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t kt = q->k / LM_SKINNY_CELL_TILE_K;
	const uint32_t cells = q->n / LM_SKINNY_CELL_NEURONS;
	const uint32_t gch = (uint32_t)(((uint64_t)kt * cells * LM_SKINNY_CELL_ROWS * LM_SKINNY_CHUNK_BYTES) >> 4u);
	const SparkGpuError err = LinearSkl2_std_linear_skinny_cell_256(
		cells, q->gr, 1u, 0u, 1u, q->sm, q->w, q->ws, q->act, q->ob,
		q->gro, q->rst, gch, q->gr, q->pg, q->ap, q->k, q->n, kt, cells);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmSkinnyCellExpertsSplit(w_, ws_, pg_, act_, ob_, gro_, rst_, gr_, pr_, grm_, ap_, k_, n_, tk_, sm_) \
	((void)(grm_), LmSkinnyCellRun(&(const LmSkinnyCellReq){ \
		(w_), (ws_), (pg_), (act_), (ob_), (gro_), (rst_), (gr_), (pr_), (ap_), (k_), (n_), (tk_), (sm_) }))

#define LmSkinnyCellExperts(w_, act_, ob_, gro_, rst_, gr_, pr_, grm_, ap_, k_, n_, tk_, sm_) \
	((void)(grm_), LmSkinnyCellRun(&(const LmSkinnyCellReq){ \
		(w_), 0, (gr_), (act_), (ob_), (gro_), (rst_), (gr_), (pr_), (ap_), (k_), (n_), (tk_), (sm_) }))
