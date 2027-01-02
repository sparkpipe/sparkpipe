#pragma once

#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/formats/f8c12.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/int6.h"
#include "inference/kernels/formats/int7.h"
#include "inference/kernels/formats/int8.h"
#include "inference/kernels/formats/mxfp4.h"
#include "inference/kernels/formats/nvfp4.h"
#include "inference/kernels/scale.h"
#include "sparkpipe/spark_weight_codec.h"

static inline LmWeightFormat LmWeightCodecFormatC(uint32_t codec)
{
	switch ( codec )
	{
	case SPARK_WEIGHT_CODEC_BF16: return LM_FMT_BF16;
	case SPARK_WEIGHT_CODEC_FP8_E4M3: return LM_FMT_FP8;
	case SPARK_WEIGHT_CODEC_NVFP4_E2M1: return LM_FMT_NVFP4;
	case SPARK_WEIGHT_CODEC_MXFP4_E2M1: return LM_FMT_MXFP4;
	case SPARK_WEIGHT_CODEC_F8C12: return LM_FMT_F8C12;
	default: return LM_FMT_BF16;
	}
}

static inline uint32_t LmCodecScaleEnc(uint32_t codec)
{
	switch ( codec )
	{
	case SPARK_WEIGHT_CODEC_INT6: case SPARK_WEIGHT_CODEC_INT7:
	case SPARK_WEIGHT_CODEC_INT8: case SPARK_WEIGHT_CODEC_FP8_E4M3: return LM_SCALE_ENCODING_F32;
	case SPARK_WEIGHT_CODEC_NVFP4_E2M1: return LM_SCALE_ENCODING_UE4M3_F32_GLOBAL;
	case SPARK_WEIGHT_CODEC_MXFP4_E2M1: return LM_SCALE_ENCODING_UE8M0;
	default: return LM_SCALE_ENCODING_NONE;
	}
}
#define LmWeightCodecScaleEncodingC(codec) \
	LmCodecScaleEnc(codec)

static inline LmScaleTensor LmCodecScaleTensor(
	uint32_t codec, const void *data, uint32_t group_count, uint32_t row_count, uint32_t input_dimension)
{
	uint32_t enc = LM_SCALE_ENCODING_NONE, grp = 32u;
	switch ( codec )
	{
	case SPARK_WEIGHT_CODEC_BF16:
	case SPARK_WEIGHT_CODEC_F8C12:
		return data == 0 ? LmScaleTensorNone() : LmScaleTensorInvalid(LM_SCALE_ENCODING_NONE);
	case SPARK_WEIGHT_CODEC_INT6:
	case SPARK_WEIGHT_CODEC_INT7:
	case SPARK_WEIGHT_CODEC_INT8:
		enc = LM_SCALE_ENCODING_F32;
		break;
	case SPARK_WEIGHT_CODEC_FP8_E4M3:
		enc = LM_SCALE_ENCODING_F32;
		grp = 128u;
		break;
	case SPARK_WEIGHT_CODEC_NVFP4_E2M1:
		return LmScaleTensorBlockUe4m3F32Global(
			(const uint8_t *)data + ((uint64_t)group_count * sizeof(float)),
			data, group_count, row_count, input_dimension, 16u);
	case SPARK_WEIGHT_CODEC_MXFP4_E2M1:
		enc = LM_SCALE_ENCODING_UE8M0;
		break;
	default:
		return LmScaleTensorInvalid(LM_SCALE_ENCODING_NONE);
	}
	return LmScaleTensorBuild(data, enc, group_count, row_count, input_dimension, 1u, grp);
}
#define LmWeightCodecScaleTensorC(codec, data, groups, rows, dim) \
	LmCodecScaleTensor((codec), (data), (groups), (rows), (dim))
