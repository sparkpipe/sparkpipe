#pragma once

#include "inference/kernels/dtype.cuh"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp4.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/formats/nvfp4.h"
#include "tests/host_cuda/lm_host_formats.cuh"
#include "inference/kernels/scale.h"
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
#define LM_SKINNY_SPLIT_WARPS 8u
#define LM_SKINNY_SPLIT_MAX_OUTPUTS 384u
#define LM_SKINNY_SPLIT_BLOCKS_PER_SM 3u
#define LM_SKINNY_MULTI_MAX 4u
#define LM_SKINNY_CELL_NEURONS 16u
#define LM_SKINNY_CELL_ROWS 17u
#define LM_SKINNY_CELL_TILE_K 32u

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

template<class Format>
struct LmSkinnyFormat { static constexpr bool kSupported = false; };
template<>
struct LmSkinnyFormat<LmBf16Format> { static constexpr bool kSupported = true; static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_NONE; static constexpr uint32_t kElements = 8u; };
template<>
struct LmSkinnyFormat<LmFp8> { static constexpr bool kSupported = true; static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_F32; static constexpr uint32_t kElements = 16u; };
template<>
struct LmSkinnyFormat<LmMxfp8> { static constexpr bool kSupported = true; static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE8M0; static constexpr uint32_t kElements = 16u; };
template<>
struct LmSkinnyFormat<LmMxfp4> { static constexpr bool kSupported = true; static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE8M0; static constexpr uint32_t kElements = 32u; };
template<>
struct LmSkinnyFormat<LmNvfp4> { static constexpr bool kSupported = true; static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE4M3_F32_GLOBAL; static constexpr uint32_t kElements = 32u; };

static uint32_t LmSkinnyAligned(const void *pointer) { return(((uintptr_t)pointer % LM_SKINNY_CHUNK_BYTES) == 0u ? 1u : 0u); }
static uint32_t LmSkinnyExpertPairsFit(uint32_t pairs, uint32_t top_k) { return(pairs != 0u && top_k != 0u && pairs <= LM_SKINNY_ROWS * top_k ? 1u : 0u); }
static uint32_t LmSkinnyCellShapeFits(uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k)
{
	return(tile_k == LM_SKINNY_CELL_TILE_K && input_dimension != 0u && (input_dimension % LM_SKINNY_CELL_TILE_K) == 0u &&
		output_dimension != 0u && (output_dimension % LM_SKINNY_CELL_NEURONS) == 0u ? 1u : 0u);
}

template<class Format>
static uint32_t LmSkinnyScaleFits(const LmSkinnyArguments *args)
{
	const LmScaleTensor *scale = &args->scale;
	if ( scale->encoding != LmSkinnyFormat<Format>::kScaleEncoding || LmScaleTensorIsValid(scale) == 0u )
		return(0u);
	if constexpr ( Format::kScaleGroup == 0u )
		return(1u);
	else
		return(scale->row_group_size == 1u && scale->k_group_size == Format::kScaleGroup &&
			scale->group_count >= (args->groups != 0u ? args->groups : 1u) &&
			scale->row_count >= args->output_dimension && scale->input_dimension >= args->input_dimension ? 1u : 0u);
}

template<class Format>
static int32_t LmSkinnyValidateOperands(const LmSkinnyArguments *args)
{
	constexpr uint32_t elements = LmSkinnyFormat<Format>::kElements;
	if ( args->weight == 0 || args->activation == 0 || (args->output_bf16 == 0) == (args->output_f32 == 0) )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( args->input_dimension == 0u || args->output_dimension == 0u || (args->input_dimension % elements) != 0u )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( LmSkinnyAligned(args->weight) == 0u || LmSkinnyAligned(args->activation) == 0u || (args->weight_group_bytes % LM_SKINNY_CHUNK_BYTES) != 0u || LmSkinnyScaleFits<Format>(args) == 0u )
		return(LM_LAUNCH_ERR_SHAPE);
	return(LM_LAUNCH_OK);
}

template<class Format>
static int32_t LmSkinnyValidate(const LmSkinnyArguments *args, uint32_t any_rows = 0u)
{
	uint32_t grouped = args->route_expert != 0 ? 1u : 0u;
	if ( LmSkinnyValidateOperands<Format>(args) != LM_LAUNCH_OK )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( args->rows == 0u || (args->rows > LM_SKINNY_ROWS_WIDE && (any_rows == 0u || grouped != 0u || args->group_row_offset != 0)) || (grouped != 0u && (args->rows != 1u || LmSkinnyExpertPairsFit(args->pairs,args->top_k) == 0u)) )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( args->output_column_offset > args->output_row_stride || args->output_dimension > args->output_row_stride - args->output_column_offset )
		return(LM_LAUNCH_ERR_OUTPUT);
	return(LM_LAUNCH_OK);
}

template<class Format>
static float LmSkinnyHostDot(const LmSkinnyArguments *args, uint32_t group, uint32_t neuron, uint32_t src_row)
{
	const uint16_t *act = args->activation + (uint64_t)src_row * args->input_dimension;
	const uint8_t *wgrp = args->weight + (uint64_t)group * args->weight_group_bytes;
	const uint32_t k_dim = args->input_dimension;
	float sum = 0.0f;
	if constexpr ( LmSkinnyFormat<Format>::kScaleEncoding == LM_SCALE_ENCODING_NONE )
	{
		const uint16_t *w = (const uint16_t *)wgrp + (uint64_t)neuron * k_dim;
		for ( uint32_t k = 0u; k < k_dim; k++ )
			sum += LmBf16ToFloat(w[k]) * LmBf16ToFloat(act[k]);
	}
	else if constexpr ( LmSkinnyFormat<Format>::kElements == 16u )
	{
		const uint8_t *w = wgrp + (uint64_t)neuron * k_dim;
		const uint64_t sb = (uint64_t)group * args->scale.group_stride_entries + (uint64_t)neuron * args->scale.row_group_stride_entries;
		for ( uint32_t k = 0u; k < k_dim; k++ )
		{
			const uint64_t si = sb + k / Format::kScaleGroup;
			const float sc = LmSkinnyFormat<Format>::kScaleEncoding == LM_SCALE_ENCODING_F32
				? ((const float *)args->scale.data)[si]
				: LmUe8m0ToFloat(((const uint8_t *)args->scale.data)[si]);
			sum += LmE4m3ToFloat(w[k]) * sc * LmBf16ToFloat(act[k]);
		}
	}
	else
	{
		const uint8_t *w = wgrp + (uint64_t)neuron * (k_dim / 2u);
		const uint64_t sb = (uint64_t)group * args->scale.group_stride_entries + (uint64_t)neuron * args->scale.row_group_stride_entries;
		const float gsc = LmSkinnyFormat<Format>::kScaleEncoding == LM_SCALE_ENCODING_UE4M3_F32_GLOBAL
			? ((const float *)args->scale.global_data)[group] : 1.0f;
		for ( uint32_t k = 0u; k < k_dim; k++ )
		{
			const uint8_t b = w[k >> 1u];
			const uint32_t code = (k & 1u) != 0u ? (uint32_t)(b >> 4u) : (uint32_t)(b & 15u);
			const uint64_t si = sb + k / Format::kScaleGroup;
			const float sc = LmSkinnyFormat<Format>::kScaleEncoding == LM_SCALE_ENCODING_UE4M3_F32_GLOBAL
				? LmUe4m3ToFloat(((const uint8_t *)args->scale.data)[si]) * gsc
				: LmUe8m0ToFloat(((const uint8_t *)args->scale.data)[si]);
			sum += LmE2m1ToFloatPure(code) * sc * LmBf16ToFloat(act[k]);
		}
	}
	return(sum);
}

static void LmSkinnyHostStore(const LmSkinnyArguments *args, uint32_t dst_row, uint32_t neuron, float val)
{
	const uint64_t idx = (uint64_t)dst_row * args->output_row_stride + args->output_column_offset + neuron;
	if ( args->output_f32 != 0 )
		args->output_f32[idx] = val;
	else
		args->output_bf16[idx] = LmFloatToBf16(val);
}

template<class Format>
static int32_t LmSkinnyLaunch(LmSkinnyArguments *args, SparkGpuStream stream, uint32_t any_rows = 0u)
{
	(void)stream;
	if constexpr ( !LmSkinnyFormat<Format>::kSupported )
		return(LM_LAUNCH_ERR_SHAPE);
	else
	{
		if ( args->output_row_stride == 0u )
			args->output_row_stride = args->output_dimension;
		int32_t status = LmSkinnyValidate<Format>(args,any_rows);
		if ( status != LM_LAUNCH_OK )
			return(status);
		if ( args->route_expert != 0 )
		{
			for ( uint32_t p = 0u; p < args->pairs; p++ )
			{
				const uint32_t grp = args->route_expert[p];
				const uint32_t dst = args->route_packed_row != 0 ? args->route_packed_row[p] : p;
				const uint32_t src = args->activation_packed != 0u ? dst : p / args->top_k;
				for ( uint32_t n = 0u; n < args->output_dimension; n++ )
					LmSkinnyHostStore(args,dst,n,LmSkinnyHostDot<Format>(args,grp,n,src));
			}
			return(LM_LAUNCH_OK);
		}
		for ( uint32_t r = 0u; r < args->rows; r++ )
			for ( uint32_t n = 0u; n < args->output_dimension; n++ )
				LmSkinnyHostStore(args,r,n,LmSkinnyHostDot<Format>(args,0u,n,r));
		return(LM_LAUNCH_OK);
	}
}

template<class Format>
static int32_t LmSkinnyDense(const void *weight, const uint16_t *activation, uint16_t *output_bf16, float *output_f32, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t output_row_stride, uint32_t output_column_offset, SparkGpuStream stream, uint32_t any_rows = 0u)
{
	LmSkinnyArguments args;
	memset(&args,0,sizeof(args));
	args.weight = (const uint8_t *)weight;
	args.activation = activation;
	args.output_bf16 = output_bf16;
	args.output_f32 = output_f32;
	args.scale = LmScaleTensorNone();
	args.rows = rows;
	args.input_dimension = input_dimension;
	args.output_dimension = output_dimension;
	args.output_row_stride = output_row_stride;
	args.output_column_offset = output_column_offset;
	return(LmSkinnyLaunch<Format>(&args,stream,any_rows));
}

template<class Format>
static int32_t LmSkinnyDenseSplit(const void *weight, const uint16_t *activation, uint16_t *output_bf16, float *output_f32, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t output_row_stride, uint32_t output_column_offset, SparkGpuStream stream, uint32_t any_rows = 0u)
{
	return(LmSkinnyDense<Format>(weight,activation,output_bf16,output_f32,rows,input_dimension,output_dimension,output_row_stride,output_column_offset,stream,any_rows));
}

template<class Format>
static int32_t LmSkinnyExperts(const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *route_expert, const uint32_t *route_packed_row, uint32_t pairs, uint32_t top_k, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{
	LmSkinnyArguments args;
	memset(&args,0,sizeof(args));
	args.weight = (const uint8_t *)weight;
	args.activation = activation;
	args.output_bf16 = output_bf16;
	args.route_expert = route_expert;
	args.route_packed_row = route_packed_row;
	args.scale = scale;
	args.weight_group_bytes = (uint64_t)output_dimension * input_dimension * Format::kStoredBits / 8u;
	args.rows = 1u;
	args.pairs = pairs;
	args.top_k = top_k;
	args.activation_packed = activation_packed;
	args.input_dimension = input_dimension;
	args.output_dimension = output_dimension;
	return(LmSkinnyLaunch<Format>(&args,stream));
}

template<class Format, uint32_t NPG>
static int32_t LmSkinnyGroupedExpertsWith(const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t pairs, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream, uint32_t any_rows = 0u)
{
	(void)stream;
	LmSkinnyArguments args;
	if constexpr ( !LmSkinnyFormat<Format>::kSupported )
		return(LM_LAUNCH_ERR_SHAPE);
	else
	{
		memset(&args,0,sizeof(args));
		args.weight = (const uint8_t *)weight;
		args.activation = activation;
		args.output_bf16 = output_bf16;
		args.group_row_offset = group_row_offset;
		args.route_source_token = route_source_token;
		args.scale = scale;
		args.weight_group_bytes = (uint64_t)output_dimension * input_dimension * Format::kStoredBits / 8u;
		args.rows = 1u;
		args.pairs = pairs;
		args.activation_packed = activation_packed;
		args.groups = groups;
		args.input_dimension = input_dimension;
		args.output_dimension = output_dimension;
		args.output_row_stride = output_dimension;
		if ( LmSkinnyValidateOperands<Format>(&args) != LM_LAUNCH_OK || group_row_offset == 0 || (activation_packed == 0u && route_source_token == 0) || groups == 0u || pairs == 0u || (any_rows == 0u && pairs > LM_SKINNY_GROUPED_MAX_MEAN_ROWS * groups) )
			return(LM_LAUNCH_ERR_SHAPE);
		for ( uint32_t g = 0u; g < groups; g++ )
			for ( uint32_t pk = group_row_offset[g]; pk < group_row_offset[g + 1u]; pk++ )
			{
				const uint32_t src = activation_packed != 0u ? pk : route_source_token[pk];
				for ( uint32_t n = 0u; n < output_dimension; n++ )
					LmSkinnyHostStore(&args,pk,n,LmSkinnyHostDot<Format>(&args,g,n,src));
			}
		return(LM_LAUNCH_OK);
	}
}

template<class Format>
static int32_t LmSkinnyGroupedSingleRow(const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t pairs, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{
	return(LmSkinnyGroupedExpertsWith<Format,LM_SKINNY_GROUPED_NEURONS>(weight,scale,activation,output_bf16,group_row_offset,route_source_token,groups,pairs,activation_packed,input_dimension,output_dimension,stream,1u));
}

template<class Format>
static int32_t LmSkinnyGroupedExperts(const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t pairs, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream, uint32_t any_rows = 0u)
{
	return(LmSkinnyGroupedExpertsWith<Format,LM_SKINNY_GROUPED_NEURONS>(weight,scale,activation,output_bf16,group_row_offset,route_source_token,groups,pairs,activation_packed,input_dimension,output_dimension,stream,any_rows));
}

template<class Format>
static int32_t LmSkinnyDenseMulti(const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *activation, uint32_t rows, uint32_t input_dimension, SparkGpuStream stream, uint32_t any_rows = 0u, uint32_t allow_split = 0u, uint32_t skip_part = LM_SKINNY_MULTI_MAX, const uint32_t *skip_sequence_of_row = 0, const uint32_t *skip_context_length = 0, const uint32_t *skip_row_position = 0, uint32_t skip_max_context = 0u)
{
	(void)allow_split; (void)skip_part; (void)skip_sequence_of_row; (void)skip_context_length; (void)skip_row_position; (void)skip_max_context;
	if ( targets == 0 || count == 0u || count > LM_SKINNY_MULTI_MAX )
		return(LM_LAUNCH_ERR_SHAPE);
	for ( uint32_t p = 0u; p < count; p++ )
	{
		LmSkinnyArguments a;
		memset(&a,0,sizeof(a));
		a.weight = (const uint8_t *)targets[p].weight;
		a.activation = activation;
		a.output_bf16 = targets[p].output_bf16;
		a.output_f32 = targets[p].output_f32;
		a.scale = targets[p].scale;
		a.rows = rows;
		a.input_dimension = input_dimension;
		a.output_dimension = targets[p].output_dimension;
		a.output_row_stride = targets[p].output_row_stride;
		a.output_column_offset = targets[p].output_column_offset;
		int32_t status = LmSkinnyLaunch<Format>(&a,stream,any_rows);
		if ( status != LM_LAUNCH_OK )
			return(status);
	}
	return(LM_LAUNCH_OK);
}

static int32_t LmSkinnyCellExpertsSplit(const void *weight, const void *weight_secondary, uint32_t primary_groups, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t group_rows_max, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k, SparkGpuStream stream)
{
	(void)group_rows_max; (void)stream;
	if ( LmSkinnyCellShapeFits(input_dimension,output_dimension,tile_k) == 0u || weight == 0 || activation == 0 || output_bf16 == 0 ||
		group_row_offset == 0 || (activation_packed == 0u && route_source_token == 0) || groups == 0u || packed_rows == 0u )
		return(LM_LAUNCH_ERR_SHAPE);
	const uint32_t k_tiles = input_dimension / LM_SKINNY_CELL_TILE_K;
	const uint32_t cells = output_dimension / LM_SKINNY_CELL_NEURONS;
	const uint64_t group_bytes = (uint64_t)k_tiles * cells * 272u;
	for ( uint32_t g = 0u; g < groups; g++ )
	{
		const uint8_t *gw = (weight_secondary != 0 && g >= primary_groups)
			? ((const uint8_t *)weight_secondary + (uint64_t)(g - primary_groups) * group_bytes)
			: ((const uint8_t *)weight + (uint64_t)g * group_bytes);
		for ( uint32_t pk = group_row_offset[g]; pk < group_row_offset[g + 1u]; pk++ )
		{
			const uint32_t src = activation_packed != 0u ? pk : route_source_token[pk];
			const uint16_t *act = activation + (uint64_t)src * input_dimension;
			for ( uint32_t c = 0u; c < cells; c++ )
				for ( uint32_t s = 0u; s < 16u; s++ )
				{
					float sum = 0.0f;
					for ( uint32_t t = 0u; t < k_tiles; t++ )
					{
						const uint8_t *cell = gw + ((uint64_t)t * cells + c) * 272u;
						const float sc = LmUe8m0ToFloat(cell[256u + s]);
						const uint8_t *row_b = cell + s * 16u;
						for ( uint32_t k = 0u; k < 32u; k++ )
						{
							const uint8_t b = row_b[k >> 1u];
							const uint32_t code = (k & 1u) != 0u ? (uint32_t)(b >> 4u) : (uint32_t)(b & 15u);
							sum += LmE2m1ToFloatPure(code) * sc * LmBf16ToFloat(act[t * 32u + k]);
						}
					}
					output_bf16[(uint64_t)pk * output_dimension + c * 16u + s] = LmFloatToBf16(sum);
				}
		}
	}
	return(LM_LAUNCH_OK);
}

static int32_t LmSkinnyCellExperts(const void *weight, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t group_rows_max, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k, SparkGpuStream stream)
{
	return(LmSkinnyCellExpertsSplit(weight,(const void *)0,groups,activation,output_bf16,group_row_offset,route_source_token,groups,packed_rows,group_rows_max,activation_packed,input_dimension,output_dimension,tile_k,stream));
}

typedef int32_t (*LmHostSkinnyDenseBf16Hook)(const void *, const uint16_t *, uint16_t *, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, SparkGpuStream, uint32_t);
static LmHostSkinnyDenseBf16Hook lm_host_skinny_dense_bf16_hook = 0;

static inline int32_t LmSkinnyDenseC(LmWeightFormat fmt, const void *weight, const uint16_t *activation, uint16_t *output_bf16, float *output_f32, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t output_row_stride, uint32_t output_column_offset, SparkGpuStream stream, uint32_t any_rows)
{
	LmSkinnyArguments args;
	if ( fmt == LM_FMT_BF16 && lm_host_skinny_dense_bf16_hook != 0 )
		return lm_host_skinny_dense_bf16_hook(weight, activation, output_bf16, output_f32, rows, input_dimension, output_dimension, output_row_stride, output_column_offset, stream, any_rows);
	memset(&args, 0, sizeof(args));
	args.weight = (const uint8_t *)weight; args.activation = activation; args.output_bf16 = output_bf16; args.output_f32 = output_f32;
	args.scale = LmScaleTensorNone(); args.rows = rows; args.input_dimension = input_dimension; args.output_dimension = output_dimension;
	args.output_row_stride = output_row_stride; args.output_column_offset = output_column_offset;
	switch ( fmt )
	{
		case LM_FMT_BF16: return LmSkinnyLaunch<LmBf16Format>(&args, stream, any_rows);
		case LM_FMT_FP8: return LmSkinnyLaunch<LmFp8>(&args, stream, any_rows);
		case LM_FMT_MXFP8: return LmSkinnyLaunch<LmMxfp8>(&args, stream, any_rows);
		case LM_FMT_MXFP4: return LmSkinnyLaunch<LmMxfp4>(&args, stream, any_rows);
		case LM_FMT_NVFP4: return LmSkinnyLaunch<LmNvfp4>(&args, stream, any_rows);
		default: return LM_LAUNCH_ERR_SHAPE;
	}
}

static inline int32_t LmSkinnyDenseSplitC(LmWeightFormat fmt, const void *weight, const uint16_t *activation, uint16_t *output_bf16, float *output_f32, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t output_row_stride, uint32_t output_column_offset, SparkGpuStream stream, uint32_t any_rows)
{
	return LmSkinnyDenseC(fmt, weight, activation, output_bf16, output_f32, rows, input_dimension, output_dimension, output_row_stride, output_column_offset, stream, any_rows);
}

static inline int32_t LmSkinnyDenseMultiC(LmWeightFormat fmt, const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *activation, uint32_t rows, uint32_t input_dimension, SparkGpuStream stream, uint32_t any_rows, uint32_t allow_split, uint32_t skip_part, const uint32_t *skip_sequence_of_row, const uint32_t *skip_context_length, const uint32_t *skip_row_position, uint32_t skip_max_context)
{
	(void)allow_split; (void)skip_part; (void)skip_sequence_of_row; (void)skip_context_length; (void)skip_row_position; (void)skip_max_context;
	if ( targets == 0 || count == 0u || count > LM_SKINNY_MULTI_MAX )
		return LM_LAUNCH_ERR_SHAPE;
	for ( uint32_t p = 0u; p < count; ++p )
	{
		int32_t status = LmSkinnyDenseC(fmt, targets[p].weight, activation, targets[p].output_bf16, targets[p].output_f32, rows, input_dimension, targets[p].output_dimension, targets[p].output_row_stride, targets[p].output_column_offset, stream, any_rows);
		if ( status != LM_LAUNCH_OK )
			return status;
	}
	return LM_LAUNCH_OK;
}
