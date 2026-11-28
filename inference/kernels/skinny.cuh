#pragma once

#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/weight_prefetch.cuh"
#include "inference/kernels/dtype.cuh"
#include "inference/kernels/formats/bf16.cuh"
#include "inference/kernels/formats/fp8.cuh"
#include "inference/kernels/formats/mxfp4.cuh"
#include "inference/kernels/formats/mxfp8.cuh"
#include "inference/kernels/formats/nvfp4.cuh"
#include "inference/kernels/gemm.cuh"
#include "inference/kernels/scale.cuh"
#include "runtime/launch.h"
#include <stdint.h>
#include <string.h>
#include <type_traits>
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

static int32_t LmSkinnyMultiprocessors(uint32_t *out)
{
	int32_t device = 0,count = 0;
	if ( out == 0 || SparkGpuGetDevice(&device) != SPARK_GPU_SUCCESS || SparkGpuDeviceGetAttribute(&count,SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT,device) != SPARK_GPU_SUCCESS || count <= 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	*out = (uint32_t)count;
	return(LM_LAUNCH_OK);
}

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

static __device__ __forceinline__ float2 LmSkinnyE2m1Pair(uint32_t word, uint32_t byte)
{
#if defined(__CUDA_ARCH__)
	uint32_t widened;
	asm("{\n\t.reg .b8 narrow;\n\tcvt.u8.u32 narrow, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, narrow;\n\t}\n"
		: "=r"(widened) : "r"(word >> (8u * byte)));
	return(make_float2(__half2float(__ushort_as_half((uint16_t)(widened & 0xffffu))),
		__half2float(__ushort_as_half((uint16_t)(widened >> 16u)))));
#else
	const uint32_t packed = (word >> (8u * byte)) & 0xffu;
	return(make_float2(LmE2m1ToFloatPure(packed & 15u),LmE2m1ToFloatPure((packed >> 4u) & 15u)));
#endif
}

template<class Format>
struct LmSkinnyFormat
{
	static constexpr bool kSupported = false;
};

template<>
struct LmSkinnyFormat<LmBf16Format>
{
	static constexpr bool kSupported = true;
	static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_NONE;
	static constexpr uint32_t kElements = 8u;
};

template<>
struct LmSkinnyFormat<LmFp8>
{
	static constexpr bool kSupported = true;
	static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_F32;
	static constexpr uint32_t kElements = 16u;
};

template<>
struct LmSkinnyFormat<LmMxfp8> : LmSkinnyFormat<LmFp8>
{
	static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE8M0;
};

template<>
struct LmSkinnyFormat<LmMxfp4>
{
	static constexpr bool kSupported = true;
	static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE8M0;
	static constexpr uint32_t kElements = 32u;
};

template<>
struct LmSkinnyFormat<LmNvfp4>
{
	static constexpr bool kSupported = true;
	static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE4M3_F32_GLOBAL;
	static constexpr uint32_t kElements = 32u;
};

static uint32_t LmSkinnyAligned(const void *pointer)
{
	return(((uintptr_t)pointer % LM_SKINNY_CHUNK_BYTES) == 0u ? 1u : 0u);
}

static uint32_t LmSkinnyExpertPairsFit(uint32_t pairs, uint32_t top_k)
{
	return(pairs != 0u && top_k != 0u && pairs <= LM_SKINNY_ROWS * top_k ? 1u : 0u);
}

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
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->input_dimension == 0u || args->output_dimension == 0u || (args->input_dimension % elements) != 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( LmSkinnyAligned(args->weight) == 0u || LmSkinnyAligned(args->activation) == 0u || (args->weight_group_bytes % LM_SKINNY_CHUNK_BYTES) != 0u || LmSkinnyScaleFits<Format>(args) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return(LM_LAUNCH_OK);
}

template<class Format>
static int32_t LmSkinnyValidate(const LmSkinnyArguments *args, uint32_t any_rows = 0u)
{
	uint32_t grouped = args->route_expert != 0 ? 1u : 0u;
	if ( LmSkinnyValidateOperands<Format>(args) != LM_LAUNCH_OK )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->rows == 0u || (args->rows > LM_SKINNY_ROWS_WIDE && (any_rows == 0u || grouped != 0u || args->group_row_offset != 0)) || (grouped != 0u && (args->rows != 1u || LmSkinnyExpertPairsFit(args->pairs,args->top_k) == 0u)) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( args->output_column_offset > args->output_row_stride || args->output_dimension > args->output_row_stride - args->output_column_offset )
		SPARK_FAIL(LM_LAUNCH_ERR_OUTPUT);
	return(LM_LAUNCH_OK);
}

static int32_t LmSkinnyLaunchSplitBf16(const LmSkinnyArguments *args, SparkGpuStream stream)
{
	LmWeightPrefetchNote(stream,args->weight,(uint64_t)args->output_dimension * (args->input_dimension / 8u) * LM_SKINNY_CHUNK_BYTES);
	if ( LmLinearSkl2Launch(LINEARSKL2_std_linear_skinny_split_bf16_256, dim3(args->output_dimension, (args->rows + 3u) / 4u, 1u), LM_SKINNY_THREADS, stream,
		args->weight, args->activation, args->output_bf16, args->output_f32,
		args->skip_sequence_of_row, args->skip_context_length, args->skip_row_position, args->skip_max_context,
		args->rows, args->input_dimension, args->output_dimension, args->output_row_stride, args->output_column_offset) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return(LM_LAUNCH_OK);
}

template<class Format>
static int32_t LmSkinnyLaunch(LmSkinnyArguments *args, SparkGpuStream stream, uint32_t any_rows = 0u, uint32_t allow_split = 1u)
{
	int32_t status;
	if constexpr ( !LmSkinnyFormat<Format>::kSupported )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	else
	{
		if ( args->output_row_stride == 0u )
			args->output_row_stride = args->output_dimension;
		status = LmSkinnyValidate<Format>(args,any_rows);
		if ( status != LM_LAUNCH_OK )
			return(status);
		const uint32_t n_blocks = (args->output_dimension + 7u) / 8u;
		if ( args->route_expert != 0 )
		{
			const uint32_t w_grp_chunks = (uint32_t)(args->weight_group_bytes >> 4u);
			const uint32_t mode_flags = args->activation_packed != 0u ? 2u : 0u;
			if ( LmLinearSkl2Launch(LmLinearSkl2Ids<Format>::kGrouped, dim3(n_blocks, args->pairs, 1u), LM_SKINNY_THREADS, stream,
				args->weight, args->activation, args->output_bf16, args->output_f32,
				(const uint8_t *)args->scale.data, (const float *)args->scale.global_data,
				args->route_expert, args->route_packed_row,
				w_grp_chunks, mode_flags, args->pairs, args->top_k,
				args->input_dimension, args->output_dimension, args->output_row_stride, args->output_column_offset,
				args->scale.group_stride_entries, args->scale.row_group_stride_entries) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return(LM_LAUNCH_OK);
		}
		if constexpr ( std::is_same<Format,LmBf16Format>::value )
		{
			if ( allow_split != 0u && args->output_dimension <= LM_SKINNY_SPLIT_MAX_OUTPUTS &&
				args->input_dimension / LmSkinnyFormat<Format>::kElements >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
				return(LmSkinnyLaunchSplitBf16(args,stream));
		}
		LmWeightPrefetchNote(stream,args->weight,(uint64_t)args->output_dimension * (args->input_dimension / LmSkinnyFormat<Format>::kElements) * LM_SKINNY_CHUNK_BYTES);
		if ( LmLinearSkl2Launch(LmLinearSkl2Ids<Format>::kDense, dim3(n_blocks, (args->rows + 3u) / 4u, 1u), LM_SKINNY_THREADS, stream,
			args->weight, args->activation, args->output_bf16, args->output_f32,
			(const uint8_t *)args->scale.data, (const float *)args->scale.global_data,
			args->skip_sequence_of_row, args->skip_context_length, args->skip_row_position, args->skip_max_context,
			args->rows, args->input_dimension, args->output_dimension, args->output_row_stride, args->output_column_offset,
			args->scale.row_group_stride_entries) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return(LM_LAUNCH_OK);
	}
}

template<class Format>
static int32_t LmSkinnyLaunchRows(const LmSkinnyArguments *args, uint32_t chunks, SparkGpuStream stream)
{
	(void)chunks;
	LmSkinnyArguments copy = *args;
	return(LmSkinnyLaunch<Format>(&copy,stream,1u));
}

template<class Format, uint32_t LANES, uint32_t RG, uint32_t NPG>
static int32_t LmSkinnyFrameShape(LmSkinnyMultiArguments *multi, uint32_t multiprocessors, SparkGpuStream stream)
{
	(void)multiprocessors;
	for ( uint32_t i = 0u; i < multi->count; i++ )
	{
		int32_t status = LmSkinnyLaunch<Format>(&multi->part[i],stream,1u);
		if ( status != LM_LAUNCH_OK )
			return(status);
	}
	return(LM_LAUNCH_OK);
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
	if constexpr ( !std::is_same<Format,LmBf16Format>::value )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	else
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
		args.output_row_stride = output_row_stride != 0u ? output_row_stride : output_dimension;
		args.output_column_offset = output_column_offset;
		if ( input_dimension / LmSkinnyFormat<Format>::kElements < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		int32_t status = LmSkinnyValidate<Format>(&args,any_rows);
		if ( status != LM_LAUNCH_OK )
			return(status);
		return(LmSkinnyLaunchSplitBf16(&args,stream));
	}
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
	LmSkinnyArguments args;
	if constexpr ( !LmSkinnyFormat<Format>::kSupported )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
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
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		const uint32_t w_grp_chunks = (uint32_t)(args.weight_group_bytes >> 4u);
		const uint32_t mode_flags = 1u | (activation_packed != 0u ? 2u : 0u);
		if ( LmLinearSkl2Launch(LmLinearSkl2Ids<Format>::kGrouped, dim3((output_dimension + 7u) / 8u, groups, 1u), LM_SKINNY_THREADS, stream,
			args.weight, args.activation, args.output_bf16, (float *)0,
			(const uint8_t *)scale.data, (const float *)scale.global_data,
			group_row_offset, route_source_token,
			w_grp_chunks, mode_flags, groups, 1u,
			input_dimension, output_dimension, output_dimension, 0u,
			scale.group_stride_entries, scale.row_group_stride_entries) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return(LM_LAUNCH_OK);
	}
}

template<class Format>
static int32_t LmSkinnyGroupedSingleRow(const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t pairs, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{
	if ( groups > LM_SKINNY_GROUPED_MAX_GROUPS )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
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
	uint64_t total_out = 0u;
	if constexpr ( !LmSkinnyFormat<Format>::kSupported )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	else
	{
		if ( targets == 0 || count == 0u || count > LM_SKINNY_MULTI_MAX )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		LmSkinnyArguments parts[LM_SKINNY_MULTI_MAX];
		for ( uint32_t part = 0u; part < count; part++ )
		{
			LmSkinnyArguments *args = &parts[part];
			memset(args,0,sizeof(*args));
			args->weight = (const uint8_t *)targets[part].weight;
			args->activation = activation;
			args->output_bf16 = targets[part].output_bf16;
			args->output_f32 = targets[part].output_f32;
			args->scale = targets[part].scale;
			args->rows = rows;
			args->input_dimension = input_dimension;
			total_out += args->output_dimension = targets[part].output_dimension;
			args->output_row_stride = targets[part].output_row_stride != 0u ? targets[part].output_row_stride : targets[part].output_dimension;
			args->output_column_offset = targets[part].output_column_offset;
			if ( part == skip_part )
			{
				args->skip_sequence_of_row = skip_sequence_of_row;
				args->skip_context_length = skip_context_length;
				args->skip_row_position = skip_row_position;
				args->skip_max_context = skip_max_context;
			}
			if ( LmSkinnyValidate<Format>(args,any_rows) != LM_LAUNCH_OK )
				SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		}
		for ( uint32_t part = 0u; part < count; part++ )
		{
			int32_t status = LmSkinnyLaunch<Format>(&parts[part],stream,any_rows,(allow_split != 0u && total_out <= LM_SKINNY_SPLIT_MAX_OUTPUTS) ? 1u : 0u);
			if ( status != LM_LAUNCH_OK )
				return(status);
		}
		return(LM_LAUNCH_OK);
	}
}

static int32_t LmSkinnyCellExpertsSplit(const void *weight, const void *weight_secondary, uint32_t primary_groups, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t group_rows_max, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k, SparkGpuStream stream)
{
	(void)group_rows_max;
	if ( LmSkinnyCellShapeFits(input_dimension,output_dimension,tile_k) == 0u || weight == 0 || activation == 0 || output_bf16 == 0 ||
		group_row_offset == 0 || (activation_packed == 0u && route_source_token == 0) || groups == 0u || packed_rows == 0u ||
		(weight_secondary != 0 && (primary_groups > groups || LmSkinnyAligned(weight_secondary) == 0u)) ||
		LmSkinnyAligned(weight) == 0u || LmSkinnyAligned(activation) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t k_tiles = input_dimension / LM_SKINNY_CELL_TILE_K;
	const uint32_t cells = output_dimension / LM_SKINNY_CELL_NEURONS;
	const uint32_t group_chunks = (uint32_t)(((uint64_t)k_tiles * cells * LM_SKINNY_CELL_ROWS * LM_SKINNY_CHUNK_BYTES) >> 4u);
	if ( LmLinearSkl2Launch(LINEARSKL2_std_linear_skinny_cell_256, dim3(cells, groups, 1u), LM_SKINNY_THREADS, stream,
		(const uint8_t *)weight, (const uint8_t *)weight_secondary, activation, output_bf16,
		group_row_offset, route_source_token,
		group_chunks, groups, primary_groups, activation_packed,
		input_dimension, output_dimension, k_tiles, cells) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return(LM_LAUNCH_OK);
}

static int32_t LmSkinnyCellExperts(const void *weight, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t group_rows_max, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k, SparkGpuStream stream)
{
	return(LmSkinnyCellExpertsSplit(weight,(const void *)0,groups,activation,output_bf16,group_row_offset,route_source_token,groups,packed_rows,group_rows_max,activation_packed,input_dimension,output_dimension,tile_k,stream));
}
