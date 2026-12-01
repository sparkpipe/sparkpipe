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
	uint32_t rows,pairs,top_k,activation_packed,groups;
	uint32_t input_dimension,output_dimension,output_row_stride,output_column_offset;
	const uint32_t *skip_sequence_of_row;
	const uint32_t *skip_context_length;
	const uint32_t *skip_row_position;
	uint32_t skip_max_context;
}
LmSkinnyArguments;

typedef struct LmSkinnyDenseTarget
{
	const void *weight;
	uint16_t *output_bf16;
	float *output_f32;
	uint32_t output_dimension,output_row_stride,output_column_offset;
	LmScaleTensor scale;
}
LmSkinnyDenseTarget;

typedef struct LmSkinnyMultiArguments
{
	LmSkinnyArguments part[LM_SKINNY_MULTI_MAX];
	uint32_t count;
}
LmSkinnyMultiArguments;

typedef struct LmSkinnyCellArguments
{
	const uint8_t *weight;
	const uint16_t *activation;
	uint16_t *output_bf16;
	const uint32_t *group_row_offset;
	const uint32_t *route_source_token;
	uint64_t group_bytes;
	uint32_t groups,packed_rows,activation_packed;
	uint32_t input_dimension,output_dimension,k_tiles,cells;
}
LmSkinnyCellArguments;

static inline int32_t LmSkinnyMultiprocessors(uint32_t *out)
{
	int32_t device = 0, count = 0;
	if ( out == 0 || SparkGpuGetDevice(&device) != SPARK_GPU_SUCCESS || SparkGpuDeviceGetAttribute(&count, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) != SPARK_GPU_SUCCESS || count <= 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	*out = (uint32_t)count;
	return LM_LAUNCH_OK;
}

static inline uint32_t LmSkinnyAligned(const void *pointer) { return (((uintptr_t)pointer % LM_SKINNY_CHUNK_BYTES) == 0u) ? 1u : 0u; }
static inline uint32_t LmSkinnyExpertPairsFit(uint32_t pairs, uint32_t top_k) { return (pairs != 0u && top_k != 0u && pairs <= LM_SKINNY_ROWS * top_k) ? 1u : 0u; }
static inline uint32_t LmSkinnyCellShapeFits(uint32_t in_dim, uint32_t out_dim, uint32_t tile_k)
{ return (tile_k == LM_SKINNY_CELL_TILE_K && in_dim != 0u && (in_dim % LM_SKINNY_CELL_TILE_K) == 0u && out_dim != 0u && (out_dim % LM_SKINNY_CELL_NEURONS) == 0u) ? 1u : 0u; }

static inline uint32_t LmSkinnyScaleFitsC(LmWeightFormat fmt, const LmSkinnyArguments *args)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	const LmScaleTensor *scale = &args->scale;
	if ( scale->encoding != m.scale_encoding || LmScaleTensorIsValid(scale) == 0u ) return 0u;
	if ( m.scale_group == 0u ) return 1u;
	return (scale->row_group_size == 1u && scale->k_group_size == m.scale_group &&
		scale->group_count >= (args->groups != 0u ? args->groups : 1u) &&
		scale->row_count >= args->output_dimension && scale->input_dimension >= args->input_dimension) ? 1u : 0u;
}

static inline int32_t LmSkinnyValidateOperandsC(LmWeightFormat fmt, const LmSkinnyArguments *args)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	if ( args->weight == 0 || args->activation == 0 || (args->output_bf16 == 0) == (args->output_f32 == 0) ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->input_dimension == 0u || args->output_dimension == 0u || (args->input_dimension % m.skinny_elements) != 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( LmSkinnyAligned(args->weight) == 0u || LmSkinnyAligned(args->activation) == 0u || (args->weight_group_bytes % LM_SKINNY_CHUNK_BYTES) != 0u || LmSkinnyScaleFitsC(fmt, args) == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyValidateC(LmWeightFormat fmt, const LmSkinnyArguments *args, uint32_t any_rows)
{
	uint32_t grouped = args->route_expert != 0 ? 1u : 0u;
	if ( LmSkinnyValidateOperandsC(fmt, args) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->rows == 0u || (args->rows > LM_SKINNY_ROWS_WIDE && (any_rows == 0u || grouped != 0u || args->group_row_offset != 0)) ||
		(grouped != 0u && (args->rows != 1u || LmSkinnyExpertPairsFit(args->pairs, args->top_k) == 0u)) ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->output_column_offset > args->output_row_stride || args->output_dimension > args->output_row_stride - args->output_column_offset ) SPARK_FAIL(LM_LAUNCH_ERR_OUTPUT);
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyLaunchSplitBf16(const LmSkinnyArguments *args, SparkGpuStream stream)
{
	LmWeightPrefetchNote(stream, args->weight, (uint64_t)args->output_dimension * (args->input_dimension / 8u) * LM_SKINNY_CHUNK_BYTES);
	if ( LinearSkl2_std_linear_skinny_split_bf16_256(args->output_dimension, (args->rows + 3u) / 4u, 1u, 0u, 1u, stream,
		args->weight, args->activation, args->output_bf16, args->output_f32,
		args->skip_sequence_of_row, args->skip_context_length, args->skip_row_position, args->skip_max_context,
		args->rows, args->input_dimension, args->output_dimension, args->output_row_stride, args->output_column_offset) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyLaunchC(LmWeightFormat fmt, LmSkinnyArguments *args, SparkGpuStream stream, uint32_t any_rows, uint32_t allow_split)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	int32_t status;
	uint32_t n_blocks;
	if ( args->output_row_stride == 0u ) args->output_row_stride = args->output_dimension;
	status = LmSkinnyValidateC(fmt, args, any_rows);
	if ( status != LM_LAUNCH_OK ) return status;
	n_blocks = (args->output_dimension + 7u) / 8u;
	if ( args->route_expert != 0 )
	{
		const uint32_t w_grp_chunks = (uint32_t)(args->weight_group_bytes >> 4u);
		const uint32_t mode_flags = args->activation_packed != 0u ? 2u : 0u;
		const SparkGpuArg ga[18] = {
			SparkGpuArgP(args->weight), SparkGpuArgP(args->activation), SparkGpuArgP(args->output_bf16), SparkGpuArgP(args->output_f32),
			SparkGpuArgP(args->scale.data), SparkGpuArgP(args->scale.global_data), SparkGpuArgP(args->route_expert), SparkGpuArgP(args->route_packed_row),
			SparkGpuArgU32(w_grp_chunks), SparkGpuArgU32(mode_flags), SparkGpuArgU32(args->pairs), SparkGpuArgU32(args->top_k),
			SparkGpuArgU32(args->input_dimension), SparkGpuArgU32(args->output_dimension), SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset),
			SparkGpuArgU32((uint32_t)args->scale.group_stride_entries), SparkGpuArgU32((uint32_t)args->scale.row_group_stride_entries)
		};
		if ( LinearSkl2LaunchArgs(LmLinearSkl2GroupedId(fmt), n_blocks, args->pairs, 1u, LM_SKINNY_THREADS, 1u, 0u, stream, ga, 18u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	if ( fmt == LM_FMT_BF16 && allow_split != 0u && args->output_dimension <= LM_SKINNY_SPLIT_MAX_OUTPUTS &&
		args->input_dimension / m.skinny_elements >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
		return LmSkinnyLaunchSplitBf16(args, stream);
	LmWeightPrefetchNote(stream, args->weight, (uint64_t)args->output_dimension * (args->input_dimension / m.skinny_elements) * LM_SKINNY_CHUNK_BYTES);
	{
		const SparkGpuArg ga[16] = {
			SparkGpuArgP(args->weight), SparkGpuArgP(args->activation), SparkGpuArgP(args->output_bf16), SparkGpuArgP(args->output_f32),
			SparkGpuArgP(args->scale.data), SparkGpuArgP(args->scale.global_data),
			SparkGpuArgP(args->skip_sequence_of_row), SparkGpuArgP(args->skip_context_length), SparkGpuArgP(args->skip_row_position), SparkGpuArgU32(args->skip_max_context),
			SparkGpuArgU32(args->rows), SparkGpuArgU32(args->input_dimension), SparkGpuArgU32(args->output_dimension),
			SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset), SparkGpuArgU32((uint32_t)args->scale.row_group_stride_entries)
		};
		if ( LinearSkl2LaunchArgs(LmLinearSkl2DenseId(fmt), n_blocks, (args->rows + 3u) / 4u, 1u, LM_SKINNY_THREADS, 1u, 0u, stream, ga, 16u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyDenseC(LmWeightFormat fmt, const void *weight, const uint16_t *activation, uint16_t *output_bf16, float *output_f32,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t output_row_stride, uint32_t output_column_offset, SparkGpuStream stream, uint32_t any_rows)
{
	LmSkinnyArguments args;
	memset(&args, 0, sizeof(args));
	args.weight = (const uint8_t *)weight; args.activation = activation; args.output_bf16 = output_bf16; args.output_f32 = output_f32;
	args.scale = LmScaleTensorNone(); args.rows = rows; args.input_dimension = input_dimension; args.output_dimension = output_dimension;
	args.output_row_stride = output_row_stride; args.output_column_offset = output_column_offset;
	return LmSkinnyLaunchC(fmt, &args, stream, any_rows, 1u);
}

static inline int32_t LmSkinnyDenseSplitC(LmWeightFormat fmt, const void *weight, const uint16_t *activation, uint16_t *output_bf16, float *output_f32,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t output_row_stride, uint32_t output_column_offset, SparkGpuStream stream, uint32_t any_rows)
{
	LmSkinnyArguments args;
	int32_t status;
	if ( fmt != LM_FMT_BF16 ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	memset(&args, 0, sizeof(args));
	args.weight = (const uint8_t *)weight; args.activation = activation; args.output_bf16 = output_bf16; args.output_f32 = output_f32;
	args.scale = LmScaleTensorNone(); args.rows = rows; args.input_dimension = input_dimension; args.output_dimension = output_dimension;
	args.output_row_stride = output_row_stride != 0u ? output_row_stride : output_dimension; args.output_column_offset = output_column_offset;
	if ( input_dimension / 8u < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	status = LmSkinnyValidateC(LM_FMT_BF16, &args, any_rows);
	return status != LM_LAUNCH_OK ? status : LmSkinnyLaunchSplitBf16(&args, stream);
}

static inline int32_t LmSkinnyExpertsC(LmWeightFormat fmt, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob,
	const uint32_t *re, const uint32_t *rpr, uint32_t pairs, uint32_t top_k, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream s)
{
	LmSkinnyArguments a;
	memset(&a, 0, sizeof(a));
	a.weight = (const uint8_t *)w; a.activation = act; a.output_bf16 = ob; a.route_expert = re; a.route_packed_row = rpr; a.scale = sc;
	a.weight_group_bytes = (uint64_t)n * k * LmFormatInfo(fmt).stored_bits / 8u;
	a.rows = 1u; a.pairs = pairs; a.top_k = top_k; a.activation_packed = ap; a.input_dimension = k; a.output_dimension = n;
	return LmSkinnyLaunchC(fmt, &a, s, 0u, 1u);
}

static inline int32_t LmSkinnyGroupedExpertsC(LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *activation,
	uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t pairs,
	uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream, uint32_t any_rows)
{
	LmSkinnyArguments args;
	uint32_t w_grp_chunks, mode_flags;
	memset(&args, 0, sizeof(args));
	args.weight = (const uint8_t *)weight; args.activation = activation; args.output_bf16 = output_bf16;
	args.group_row_offset = group_row_offset; args.route_source_token = route_source_token; args.scale = scale;
	args.weight_group_bytes = (uint64_t)output_dimension * input_dimension * LmFormatInfo(fmt).stored_bits / 8u;
	args.rows = 1u; args.pairs = pairs; args.activation_packed = activation_packed; args.groups = groups;
	args.input_dimension = input_dimension; args.output_dimension = output_dimension; args.output_row_stride = output_dimension;
	if ( LmSkinnyValidateOperandsC(fmt, &args) != LM_LAUNCH_OK || group_row_offset == 0 || (activation_packed == 0u && route_source_token == 0) ||
		groups == 0u || pairs == 0u || (any_rows == 0u && pairs > LM_SKINNY_GROUPED_MAX_MEAN_ROWS * groups) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	w_grp_chunks = (uint32_t)(args.weight_group_bytes >> 4u);
	mode_flags = 1u | (activation_packed != 0u ? 2u : 0u);
	{
		const SparkGpuArg ga[18] = {
			SparkGpuArgP(args.weight), SparkGpuArgP(args.activation), SparkGpuArgP(args.output_bf16), SparkGpuArgP(0),
			SparkGpuArgP(scale.data), SparkGpuArgP(scale.global_data), SparkGpuArgP(group_row_offset), SparkGpuArgP(route_source_token),
			SparkGpuArgU32(w_grp_chunks), SparkGpuArgU32(mode_flags), SparkGpuArgU32(groups), SparkGpuArgU32(1u),
			SparkGpuArgU32(input_dimension), SparkGpuArgU32(output_dimension), SparkGpuArgU32(output_dimension), SparkGpuArgU32(0u),
			SparkGpuArgU32((uint32_t)scale.group_stride_entries), SparkGpuArgU32((uint32_t)scale.row_group_stride_entries)
		};
		if ( LinearSkl2LaunchArgs(LmLinearSkl2GroupedId(fmt), (output_dimension + 7u) / 8u, groups, 1u, LM_SKINNY_THREADS, 1u, 0u, stream, ga, 18u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyGroupedSingleRowC(LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *activation,
	uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t pairs,
	uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{
	if ( groups > LM_SKINNY_GROUPED_MAX_GROUPS ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmSkinnyGroupedExpertsC(fmt, weight, scale, activation, output_bf16, group_row_offset, route_source_token, groups, pairs, activation_packed, input_dimension, output_dimension, stream, 1u);
}

static inline int32_t LmSkinnyDenseMultiC(LmWeightFormat fmt, const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *activation,
	uint32_t rows, uint32_t input_dimension, SparkGpuStream stream, uint32_t any_rows, uint32_t allow_split, uint32_t skip_part,
	const uint32_t *skip_sequence_of_row, const uint32_t *skip_context_length, const uint32_t *skip_row_position, uint32_t skip_max_context)
{
	uint64_t total_out = 0u;
	LmSkinnyArguments parts[LM_SKINNY_MULTI_MAX];
	uint32_t part;
	if ( targets == 0 || count == 0u || count > LM_SKINNY_MULTI_MAX ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	for ( part = 0u; part < count; part++ )
	{
		LmSkinnyArguments *args = &parts[part];
		memset(args, 0, sizeof(*args));
		args->weight = (const uint8_t *)targets[part].weight; args->activation = activation;
		args->output_bf16 = targets[part].output_bf16; args->output_f32 = targets[part].output_f32;
		args->scale = targets[part].scale; args->rows = rows; args->input_dimension = input_dimension;
		total_out += args->output_dimension = targets[part].output_dimension;
		args->output_row_stride = targets[part].output_row_stride != 0u ? targets[part].output_row_stride : targets[part].output_dimension;
		args->output_column_offset = targets[part].output_column_offset;
		if ( part == skip_part )
		{
			args->skip_sequence_of_row = skip_sequence_of_row; args->skip_context_length = skip_context_length;
			args->skip_row_position = skip_row_position; args->skip_max_context = skip_max_context;
		}
		if ( LmSkinnyValidateC(fmt, args, any_rows) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	}
	for ( part = 0u; part < count; part++ )
	{
		int32_t status = LmSkinnyLaunchC(fmt, &parts[part], stream, any_rows, (allow_split != 0u && total_out <= LM_SKINNY_SPLIT_MAX_OUTPUTS) ? 1u : 0u);
		if ( status != LM_LAUNCH_OK ) return status;
	}
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyCellExpertsSplit(const void *weight, const void *weight_secondary, uint32_t primary_groups, const uint16_t *activation,
	uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows,
	uint32_t group_rows_max, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k, SparkGpuStream stream)
{
	uint32_t k_tiles, cells, group_chunks;
	(void)group_rows_max;
	if ( LmSkinnyCellShapeFits(input_dimension, output_dimension, tile_k) == 0u || weight == 0 || activation == 0 || output_bf16 == 0 ||
		group_row_offset == 0 || (activation_packed == 0u && route_source_token == 0) || groups == 0u || packed_rows == 0u ||
		(weight_secondary != 0 && (primary_groups > groups || LmSkinnyAligned(weight_secondary) == 0u)) ||
		LmSkinnyAligned(weight) == 0u || LmSkinnyAligned(activation) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	k_tiles = input_dimension / LM_SKINNY_CELL_TILE_K;
	cells = output_dimension / LM_SKINNY_CELL_NEURONS;
	group_chunks = (uint32_t)(((uint64_t)k_tiles * cells * LM_SKINNY_CELL_ROWS * LM_SKINNY_CHUNK_BYTES) >> 4u);
	if ( LinearSkl2_std_linear_skinny_cell_256(cells, groups, 1u, 0u, 1u, stream,
		weight, weight_secondary, activation, output_bf16, group_row_offset, route_source_token,
		group_chunks, groups, primary_groups, activation_packed, input_dimension, output_dimension, k_tiles, cells) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t LmSkinnyCellExperts(const void *weight, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset,
	const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t group_rows_max, uint32_t activation_packed,
	uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k, SparkGpuStream stream)
{ return LmSkinnyCellExpertsSplit(weight, 0, groups, activation, output_bf16, group_row_offset, route_source_token, groups, packed_rows, group_rows_max, activation_packed, input_dimension, output_dimension, tile_k, stream); }
