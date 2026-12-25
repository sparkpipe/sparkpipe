#pragma once
#include "inference/kernels/weight_prefetch.h"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp4.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/formats/nvfp4.h"
#include "inference/kernels/gemm.h"
#include "inference/kernels/scale.h"
#include "runtime/launch.h"
#include <stdint.h>
#include <string.h>
#include "sparkpipe/spark_gpu.h"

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
	const uint8_t *weight; const uint16_t *activation; uint16_t *output_bf16; float *output_f32;
	const uint32_t *route_expert, *route_packed_row, *group_row_offset, *route_source_token;
	LmScaleTensor scale; uint64_t weight_group_bytes;
	uint32_t rows, pairs, top_k, activation_packed, groups, input_dimension, output_dimension, output_row_stride, output_column_offset;
	const uint32_t *skip_sequence_of_row, *skip_context_length, *skip_row_position; uint32_t skip_max_context;
} LmSkinnyArguments;

typedef struct LmSkinnyDenseTarget { const void *weight; uint16_t *output_bf16; float *output_f32; uint32_t output_dimension, output_row_stride, output_column_offset; LmScaleTensor scale; } LmSkinnyDenseTarget;
typedef struct LmSkinnyMultiArguments { LmSkinnyArguments part[LM_SKINNY_MULTI_MAX]; uint32_t count; } LmSkinnyMultiArguments;
typedef struct LmSkinnyMultiDesc { uint64_t weight[LM_SKINNY_MULTI_MAX], output_bf16[LM_SKINNY_MULTI_MAX], output_f32[LM_SKINNY_MULTI_MAX], scale_data[LM_SKINNY_MULTI_MAX]; uint32_t out_dim[LM_SKINNY_MULTI_MAX], out_stride[LM_SKINNY_MULTI_MAX], out_col_off[LM_SKINNY_MULTI_MAX], sc_row_stride[LM_SKINNY_MULTI_MAX], blk_prefix[LM_SKINNY_MULTI_MAX], count, skip_mask; } LmSkinnyMultiDesc;
_Static_assert(sizeof(LmSkinnyMultiDesc) == 216u && _Alignof(LmSkinnyMultiDesc) == 8u, "skinny multi desc ABI");
typedef struct LmSkinnyCellArguments { const uint8_t *weight; const uint16_t *activation; uint16_t *output_bf16; const uint32_t *group_row_offset, *route_source_token; uint64_t group_bytes; uint32_t groups, packed_rows, activation_packed, input_dimension, output_dimension, k_tiles, cells; } LmSkinnyCellArguments;

static inline int32_t LmSkinnyMultiprocessors(uint32_t *out)
{
	int32_t dev = 0, cnt = 0;
	if ( out == 0 || SparkGpuGetDevice(&dev) != SPARK_GPU_SUCCESS || SparkGpuDeviceGetAttribute(&cnt, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != SPARK_GPU_SUCCESS || cnt <= 0 ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	*out = (uint32_t)cnt; return LM_LAUNCH_OK;
}

static inline uint32_t LmSkinnyAligned(const void *p) { return (((uintptr_t)p % LM_SKINNY_CHUNK_BYTES) == 0u) ? 1u : 0u; }
static inline uint32_t LmSkinnyExpertPairsFit(uint32_t pairs, uint32_t top_k) { return (pairs != 0u && top_k != 0u && pairs <= LM_SKINNY_ROWS * top_k) ? 1u : 0u; }
static inline uint32_t LmSkinnyCellShapeFits(uint32_t k, uint32_t n, uint32_t tk) { return (tk == LM_SKINNY_CELL_TILE_K && k != 0u && (k % LM_SKINNY_CELL_TILE_K) == 0u && n != 0u && (n % LM_SKINNY_CELL_NEURONS) == 0u) ? 1u : 0u; }

static inline uint32_t LmSkinnyScaleFitsC(LmWeightFormat fmt, const LmSkinnyArguments *a)
{
	LmFormatMeta m = LmFormatInfo(fmt); const LmScaleTensor *sc = &a->scale;
	if ( sc->encoding != m.scale_encoding || LmScaleTensorIsValid(sc) == 0u ) return 0u;
	if ( m.scale_group == 0u ) return 1u;
	return (sc->row_group_size == 1u && sc->k_group_size == m.scale_group && sc->group_count >= (a->groups != 0u ? a->groups : 1u) && sc->row_count >= a->output_dimension && sc->input_dimension >= a->input_dimension) ? 1u : 0u;
}

static inline int32_t LmSkinnyValidateOperandsC(LmWeightFormat fmt, const LmSkinnyArguments *a)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	if ( a->weight == 0 || a->activation == 0 || (a->output_bf16 == 0) == (a->output_f32 == 0) || a->input_dimension == 0u || a->output_dimension == 0u || (a->input_dimension % m.skinny_elements) != 0u ||
		LmSkinnyAligned(a->weight) == 0u || LmSkinnyAligned(a->activation) == 0u || (a->weight_group_bytes % LM_SKINNY_CHUNK_BYTES) != 0u || LmSkinnyScaleFitsC(fmt, a) == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyValidateC(LmWeightFormat fmt, const LmSkinnyArguments *a, uint32_t any_rows)
{
	uint32_t gr = a->route_expert != 0 ? 1u : 0u;
	if ( LmSkinnyValidateOperandsC(fmt, a) != LM_LAUNCH_OK || a->rows == 0u || (a->rows > LM_SKINNY_ROWS_WIDE && (any_rows == 0u || gr != 0u || a->group_row_offset != 0)) ||
		(gr != 0u && (a->rows != 1u || LmSkinnyExpertPairsFit(a->pairs, a->top_k) == 0u)) ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( a->output_column_offset > a->output_row_stride || a->output_dimension > a->output_row_stride - a->output_column_offset ) SPARK_FAIL(LM_LAUNCH_ERR_OUTPUT);
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyLaunchGroupedCommonC(LmWeightFormat fmt, const LmSkinnyArguments *a, const uint32_t *idx0, const uint32_t *idx1, uint32_t mode_flags, uint32_t gy, uint32_t top_k, SparkGpuStream sm)
{
	const SparkGpuArg ga[18] = {
		SparkGpuArgP(a->weight), SparkGpuArgP(a->activation), SparkGpuArgP(a->output_bf16), SparkGpuArgP(a->output_f32), SparkGpuArgP(a->scale.data), SparkGpuArgP(a->scale.global_data),
		SparkGpuArgP(idx0), SparkGpuArgP(idx1), SparkGpuArgU32((uint32_t)(a->weight_group_bytes >> 4u)), SparkGpuArgU32(mode_flags), SparkGpuArgU32(gy), SparkGpuArgU32(top_k),
		SparkGpuArgU32(a->input_dimension), SparkGpuArgU32(a->output_dimension), SparkGpuArgU32(a->output_row_stride), SparkGpuArgU32(a->output_column_offset),
		SparkGpuArgU32((uint32_t)a->scale.group_stride_entries), SparkGpuArgU32((uint32_t)a->scale.row_group_stride_entries)
	};
	LmLinearSkl2CheckGroupedArgs(ga, 18u); return LinearSkl2LaunchArgs(LmLinearSkl2GroupedId(fmt), (a->output_dimension + 7u) / 8u, gy, 1u, LM_SKINNY_THREADS, 1u, 0u, sm, ga, 18u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmSkinnyLaunchSplitBf16(const LmSkinnyArguments *a, SparkGpuStream sm)
{
	LmWeightPrefetchNote(sm, a->weight, (uint64_t)a->output_dimension * (a->input_dimension / 8u) * LM_SKINNY_CHUNK_BYTES);
	const uint32_t tile = a->rows <= 1u ? 1u : (a->rows <= 4u ? 4u : (a->rows <= 8u ? 8u : 16u)), gy = (a->rows + tile - 1u) / tile;
	const SparkGpuError e = tile == 1u
		? LinearSkl2_std_linear_skinny_split_bf16_r1(a->output_dimension, gy, 1u, 0u, 1u, sm, a->weight, a->activation, a->output_bf16, a->output_f32, a->skip_sequence_of_row, a->skip_context_length, a->skip_row_position, a->skip_max_context, a->rows, a->input_dimension, a->output_dimension, a->output_row_stride, a->output_column_offset)
		: (tile == 4u
			? LinearSkl2_std_linear_skinny_split_bf16_256(a->output_dimension, gy, 1u, 0u, 1u, sm, a->weight, a->activation, a->output_bf16, a->output_f32, a->skip_sequence_of_row, a->skip_context_length, a->skip_row_position, a->skip_max_context, a->rows, a->input_dimension, a->output_dimension, a->output_row_stride, a->output_column_offset)
			: (tile == 8u
				? LinearSkl2_std_linear_skinny_split_bf16_r8(a->output_dimension, gy, 1u, 0u, 1u, sm, a->weight, a->activation, a->output_bf16, a->output_f32, a->skip_sequence_of_row, a->skip_context_length, a->skip_row_position, a->skip_max_context, a->rows, a->input_dimension, a->output_dimension, a->output_row_stride, a->output_column_offset)
				: LinearSkl2_std_linear_skinny_split_bf16_r16(a->output_dimension, gy, 1u, 0u, 1u, sm, a->weight, a->activation, a->output_bf16, a->output_f32, a->skip_sequence_of_row, a->skip_context_length, a->skip_row_position, a->skip_max_context, a->rows, a->input_dimension, a->output_dimension, a->output_row_stride, a->output_column_offset)));
	return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmSkinnyLaunchC(LmWeightFormat fmt, LmSkinnyArguments *a, SparkGpuStream sm, uint32_t any_rows, uint32_t allow_split)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	if ( a->output_row_stride == 0u ) a->output_row_stride = a->output_dimension;
	int32_t st = LmSkinnyValidateC(fmt, a, any_rows); if ( st != LM_LAUNCH_OK ) return st;
	if ( a->route_expert != 0 ) return LmSkinnyLaunchGroupedCommonC(fmt, a, a->route_expert, a->route_packed_row, a->activation_packed != 0u ? 2u : 0u, a->pairs, a->top_k, sm);
	if ( fmt == LM_FMT_BF16 && allow_split != 0u && a->output_dimension <= LM_SKINNY_SPLIT_MAX_OUTPUTS && a->input_dimension / m.skinny_elements >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
		return LmSkinnyLaunchSplitBf16(a, sm);
	LmWeightPrefetchNote(sm, a->weight, (uint64_t)a->output_dimension * (a->input_dimension / m.skinny_elements) * LM_SKINNY_CHUNK_BYTES);
	const SparkGpuArg ga[16] = {
		SparkGpuArgP(a->weight), SparkGpuArgP(a->activation), SparkGpuArgP(a->output_bf16), SparkGpuArgP(a->output_f32), SparkGpuArgP(a->scale.data), SparkGpuArgP(a->scale.global_data),
		SparkGpuArgP(a->skip_sequence_of_row), SparkGpuArgP(a->skip_context_length), SparkGpuArgP(a->skip_row_position), SparkGpuArgU32(a->skip_max_context),
		SparkGpuArgU32(a->rows), SparkGpuArgU32(a->input_dimension), SparkGpuArgU32(a->output_dimension), SparkGpuArgU32(a->output_row_stride), SparkGpuArgU32(a->output_column_offset), SparkGpuArgU32((uint32_t)a->scale.row_group_stride_entries)
	};
	uint32_t tile = 4u, kid = LmLinearSkl2DenseId(fmt, a->rows, &tile);
	uint32_t gx = (a->output_dimension + 7u) / 8u;
	const uint32_t k_ch = a->input_dimension / m.skinny_elements;
	if ( a->rows == 1u &&
		((a->output_dimension <= 5632u && k_ch >= 112u) ||
		 (a->output_dimension <= 2048u && k_ch >= 64u)) )
	{
		if ( fmt == LM_FMT_NVFP4 )
		{
			kid = LINEARSKL2_std_linear_nvfp_sk4;
			gx = (a->output_dimension + 1u) >> 1u;
		}
		else if ( fmt == LM_FMT_FP8 )
		{
			kid = LINEARSKL2_std_linear_fp8_sk4;
			gx = (a->output_dimension + 1u) >> 1u;
		}
		else if ( fmt == LM_FMT_BF16 || fmt == LM_FMT_BF16_B32 )
		{
			kid = LINEARSKL2_std_linear_bf16_sk4;
			gx = (a->output_dimension + 1u) >> 1u;
		}
	}
	LmLinearSkl2CheckDenseArgs(ga, 16u);
	return LinearSkl2LaunchArgs(kid, gx, (a->rows + tile - 1u) / tile, 1u, LM_SKINNY_THREADS, 1u, 0u, sm, ga, 16u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmSkinnySwigluC(
	LmWeightFormat fmt, const void *w, const uint16_t *act,
	uint16_t *out_bf16, uint32_t k, uint32_t ffn_rows, SparkGpuStream sm)
{
	const uint32_t kid = LmSwigluKid(fmt);
	const LmFormatMeta m = LmFormatInfo(fmt);
	if ( kid == UINT32_MAX || w == 0 || act == 0 || out_bf16 == 0 || k == 0u ||
		ffn_rows == 0u || (k % m.skinny_elements) != 0u ||
		LmSkinnyAligned(w) == 0u || LmSkinnyAligned(act) == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	LmWeightPrefetchNote(sm, w,
		(uint64_t)2u * ffn_rows * (k / m.skinny_elements) * LM_SKINNY_CHUNK_BYTES);
	const SparkGpuArg ga[5] = {
		SparkGpuArgP(w), SparkGpuArgP(act), SparkGpuArgP(out_bf16),
		SparkGpuArgU32(k), SparkGpuArgU32(ffn_rows)
	};
	return LinearSkl2LaunchArgs(kid, (ffn_rows + 7u) / 8u, 1u, 1u, 256u, 1u, 0u, sm,
		ga, 5u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmSkinnyDenseC(LmWeightFormat fmt, const void *w, const uint16_t *act, uint16_t *ob, float *of, uint32_t r, uint32_t k, uint32_t n, uint32_t st, uint32_t off, SparkGpuStream sm, uint32_t any)
{
	LmSkinnyArguments a; memset(&a, 0, sizeof(a));
	a.weight = (const uint8_t *)w; a.activation = act; a.output_bf16 = ob; a.output_f32 = of; a.scale = LmScaleTensorNone();
	a.rows = r; a.input_dimension = k; a.output_dimension = n; a.output_row_stride = st; a.output_column_offset = off;
	return LmSkinnyLaunchC(fmt, &a, sm, any, 1u);
}

static inline int32_t LmSkinnyDenseSplitC(LmWeightFormat fmt, const void *w, const uint16_t *act, uint16_t *ob, float *of, uint32_t r, uint32_t k, uint32_t n, uint32_t st, uint32_t off, SparkGpuStream sm, uint32_t any)
{
	LmSkinnyArguments a; if ( fmt != LM_FMT_BF16 || k / 8u < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	memset(&a, 0, sizeof(a)); a.weight = (const uint8_t *)w; a.activation = act; a.output_bf16 = ob; a.output_f32 = of; a.scale = LmScaleTensorNone();
	a.rows = r; a.input_dimension = k; a.output_dimension = n; a.output_row_stride = st != 0u ? st : n; a.output_column_offset = off;
	int32_t err = LmSkinnyValidateC(LM_FMT_BF16, &a, any); return err != LM_LAUNCH_OK ? err : LmSkinnyLaunchSplitBf16(&a, sm);
}

static inline int32_t LmSkinnyExpertsC(LmWeightFormat fmt, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, const uint32_t *re, const uint32_t *rpr, uint32_t pairs, uint32_t top_k, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream sm)
{
	LmSkinnyArguments a; memset(&a, 0, sizeof(a));
	a.weight = (const uint8_t *)w; a.activation = act; a.output_bf16 = ob; a.route_expert = re; a.route_packed_row = rpr; a.scale = sc;
	a.weight_group_bytes = (uint64_t)n * k * LmFormatInfo(fmt).stored_bits / 8u; a.rows = 1u; a.pairs = pairs; a.top_k = top_k; a.activation_packed = ap; a.input_dimension = k; a.output_dimension = n;
	return LmSkinnyLaunchC(fmt, &a, sm, 0u, 1u);
}

static inline int32_t LmSkinnyGroupedExpertsC(LmWeightFormat fmt, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t gr, uint32_t pairs, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream sm, uint32_t any)
{
	LmSkinnyArguments a; memset(&a, 0, sizeof(a));
	a.weight = (const uint8_t *)w; a.activation = act; a.output_bf16 = ob; a.group_row_offset = gro; a.route_source_token = rst; a.scale = sc;
	a.weight_group_bytes = (uint64_t)n * k * LmFormatInfo(fmt).stored_bits / 8u; a.rows = 1u; a.pairs = pairs; a.activation_packed = ap; a.groups = gr; a.input_dimension = k; a.output_dimension = n; a.output_row_stride = n;
	if ( LmSkinnyValidateOperandsC(fmt, &a) != LM_LAUNCH_OK || gro == 0 || (ap == 0u && rst == 0) || gr == 0u || pairs == 0u || (any == 0u && pairs > LM_SKINNY_GROUPED_MAX_MEAN_ROWS * gr) ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmSkinnyLaunchGroupedCommonC(fmt, &a, gro, rst, 1u | (ap != 0u ? 2u : 0u), gr, 1u, sm);
}

static inline int32_t LmSkinnyGroupedSingleRowC(LmWeightFormat fmt, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t gr, uint32_t pairs, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream sm)
{ return gr > LM_SKINNY_GROUPED_MAX_GROUPS ? LM_LAUNCH_ERR_SHAPE : LmSkinnyGroupedExpertsC(fmt, w, sc, act, ob, gro, rst, gr, pairs, ap, k, n, sm, 1u); }

static inline int32_t LmSkinnyDenseMultiC(LmWeightFormat fmt, const LmSkinnyDenseTarget *t, uint32_t cnt, const uint16_t *act, uint32_t r, uint32_t k, SparkGpuStream sm, uint32_t any, uint32_t spl, uint32_t sp, const uint32_t *ss, const uint32_t *sc, const uint32_t *sr, uint32_t smax)
{
	uint64_t tot = 0u; LmSkinnyArguments p[LM_SKINNY_MULTI_MAX];
	if ( t == 0 || cnt == 0u || cnt > LM_SKINNY_MULTI_MAX ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	for ( uint32_t i = 0u; i < cnt; i++ )
	{
		LmSkinnyArguments *a = &p[i]; memset(a, 0, sizeof(*a));
		a->weight = (const uint8_t *)t[i].weight; a->activation = act; a->output_bf16 = t[i].output_bf16; a->output_f32 = t[i].output_f32; a->scale = t[i].scale;
		a->rows = r; a->input_dimension = k; tot += a->output_dimension = t[i].output_dimension;
		a->output_row_stride = t[i].output_row_stride != 0u ? t[i].output_row_stride : t[i].output_dimension; a->output_column_offset = t[i].output_column_offset;
		if ( i == sp ) { a->skip_sequence_of_row = ss; a->skip_context_length = sc; a->skip_row_position = sr; a->skip_max_context = smax; }
		if ( LmSkinnyValidateC(fmt, a, any) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	}
	const LmFormatMeta m = LmFormatInfo(fmt);
	const uint32_t allow_split = (spl > 1u || (spl != 0u && tot <= LM_SKINNY_SPLIT_MAX_OUTPUTS)) ? 1u : 0u;
	if ( cnt >= 2u && (fmt == LM_FMT_BF16 || fmt == LM_FMT_FP8) && !(fmt == LM_FMT_BF16 && allow_split != 0u && k / m.skinny_elements >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES) )
	{
		LmSkinnyMultiDesc d; memset(&d, 0, sizeof(d)); d.count = cnt; uint32_t blks = 0u, tile = 4u;
		for ( uint32_t i = 0u; i < cnt; i++ )
		{
			LmWeightPrefetchNote(sm, p[i].weight, (uint64_t)p[i].output_dimension * (k / m.skinny_elements) * LM_SKINNY_CHUNK_BYTES);
			d.weight[i] = (uint64_t)(uintptr_t)p[i].weight; d.output_bf16[i] = (uint64_t)(uintptr_t)p[i].output_bf16;
			d.output_f32[i] = (uint64_t)(uintptr_t)p[i].output_f32; d.scale_data[i] = (uint64_t)(uintptr_t)p[i].scale.data;
			d.out_dim[i] = p[i].output_dimension; d.out_stride[i] = p[i].output_row_stride; d.out_col_off[i] = p[i].output_column_offset;
			d.sc_row_stride[i] = (uint32_t)p[i].scale.row_group_stride_entries; d.blk_prefix[i] = blks;
			blks += (p[i].output_dimension + 7u) / 8u;
			if ( i == sp && smax != 0u ) d.skip_mask |= 1u << i;
		}
		const SparkGpuArg ga[8] = { SparkGpuArgBuf(&d, (uint16_t)sizeof(d), 8u), SparkGpuArgP(act), SparkGpuArgP(ss), SparkGpuArgP(sc), SparkGpuArgP(sr), SparkGpuArgU32(smax), SparkGpuArgU32(r), SparkGpuArgU32(k) };
		const uint32_t kid = LmLinearSkl2MultiId(fmt, r, &tile);
		LmLinearSkl2CheckMultiArgs(ga, 8u);
		return LinearSkl2LaunchArgs(kid, blks, (r + tile - 1u) / tile, 1u, LM_SKINNY_THREADS, 1u, 0u, sm, ga, 8u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	for ( uint32_t i = 0u; i < cnt; i++ ) { int32_t st = LmSkinnyLaunchC(fmt, &p[i], sm, any, allow_split); if ( st != LM_LAUNCH_OK ) return st; }
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyCellExpertsSplit(const void *w, const void *ws, uint32_t pg, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t gr, uint32_t pr, uint32_t grm, uint32_t ap, uint32_t k, uint32_t n, uint32_t tk, SparkGpuStream sm)
{
	(void)grm;
	if ( LmSkinnyCellShapeFits(k, n, tk) == 0u || w == 0 || act == 0 || ob == 0 || gro == 0 || (ap == 0u && rst == 0) || gr == 0u || pr == 0u || (ws != 0 && (pg > gr || LmSkinnyAligned(ws) == 0u)) || LmSkinnyAligned(w) == 0u || LmSkinnyAligned(act) == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	uint32_t kt = k / LM_SKINNY_CELL_TILE_K, cells = n / LM_SKINNY_CELL_NEURONS, gch = (uint32_t)(((uint64_t)kt * cells * LM_SKINNY_CELL_ROWS * LM_SKINNY_CHUNK_BYTES) >> 4u);
	return LinearSkl2_std_linear_skinny_cell_256(cells, gr, 1u, 0u, 1u, sm, w, ws, act, ob, gro, rst, gch, gr, pg, ap, k, n, kt, cells) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmSkinnyCellExperts(const void *w, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t gr, uint32_t pr, uint32_t grm, uint32_t ap, uint32_t k, uint32_t n, uint32_t tk, SparkGpuStream sm)
{ return LmSkinnyCellExpertsSplit(w, 0, gr, act, ob, gro, rst, gr, pr, grm, ap, k, n, tk, sm); }
