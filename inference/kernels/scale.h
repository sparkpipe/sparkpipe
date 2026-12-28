#pragma once

#include <stdint.h>

typedef enum LmScaleEncoding
{
	LM_SCALE_ENCODING_NONE = 0u,
	LM_SCALE_ENCODING_F32 = 1u,
	LM_SCALE_ENCODING_UE4M3 = 2u,
	LM_SCALE_ENCODING_UE8M0 = 3u,
	LM_SCALE_ENCODING_UE4M3_F32_GLOBAL = 4u
} LmScaleEncoding;

typedef struct LmScaleTensor
{
	const void *data;
	const void *global_data;
	uint64_t group_stride_entries;
	uint64_t row_group_stride_entries;
	uint32_t group_count;
	uint32_t row_count;
	uint32_t input_dimension;
	uint32_t row_group_size;
	uint32_t k_group_size;
	uint32_t encoding;
	uint32_t global_encoding;
	uint32_t global_group_count;
	uint32_t reserved;
} LmScaleTensor;

static inline uint64_t LmCeilDivideU64(uint64_t value, uint64_t divisor)
{
	if ( divisor == 0u )
		return 0u;
	return (value / divisor) + ((value % divisor) != 0u ? 1u : 0u);
}

static inline uint32_t LmScaleEncodingIsKnown(uint32_t encoding)
{
	return encoding <= LM_SCALE_ENCODING_UE4M3_F32_GLOBAL ? 1u : 0u;
}

static inline LmScaleTensor LmScaleTensorNone(void)
{
	const LmScaleTensor scale = {
		0, 0, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
		LM_SCALE_ENCODING_NONE, LM_SCALE_ENCODING_NONE, 0u, 0u
	};
	return scale;
}

static inline LmScaleTensor LmScaleTensorInvalid(uint32_t encoding)
{
	LmScaleTensor scale = LmScaleTensorNone();
	scale.encoding = encoding;
	scale.reserved = 1u;
	return scale;
}

typedef struct LmScaleBuildReq
{
	const void *data;
	uint32_t encoding;
	uint32_t group_count;
	uint32_t row_count;
	uint32_t input_dimension;
	uint32_t row_group_size;
	uint32_t k_group_size;
} LmScaleBuildReq;

static inline uint32_t LmScaleBuildShapeOk(const LmScaleBuildReq *q)
{
	if ( LmScaleEncodingIsKnown(q->encoding) == 0u || q->data == 0 || q->group_count == 0u )
		return 0u;
	if ( q->row_count == 0u || q->input_dimension == 0u )
		return 0u;
	return q->row_group_size != 0u && q->k_group_size != 0u ? 1u : 0u;
}

static inline LmScaleTensor LmScaleBuildRun(const LmScaleBuildReq *q)
{
	if ( q->encoding == LM_SCALE_ENCODING_NONE )
		return LmScaleTensorNone();
	if ( LmScaleBuildShapeOk(q) == 0u )
		return LmScaleTensorInvalid(q->encoding);
	const uint64_t rg = LmCeilDivideU64(q->row_count, q->row_group_size);
	const uint64_t kg = LmCeilDivideU64(q->input_dimension, q->k_group_size);
	if ( rg == 0u || kg == 0u || rg > (UINT64_MAX / kg) )
		return LmScaleTensorInvalid(q->encoding);
	LmScaleTensor scale = LmScaleTensorNone();
	scale.data = q->data;
	scale.group_stride_entries = rg * kg;
	scale.row_group_stride_entries = kg;
	scale.group_count = q->group_count;
	scale.row_count = q->row_count;
	scale.input_dimension = q->input_dimension;
	scale.row_group_size = q->row_group_size;
	scale.k_group_size = q->k_group_size;
	scale.encoding = q->encoding;
	return scale;
}

#define LmScaleTensorBuild(d_, enc_, gc_, rc_, id_, rgs_, kgs_) \
	LmScaleBuildRun(&(const LmScaleBuildReq){ (d_), (enc_), (gc_), (rc_), (id_), (rgs_), (kgs_) })

typedef struct LmScaleGlobalReq
{
	const void *block_data;
	const void *global_data;
	uint32_t group_count;
	uint32_t row_count;
	uint32_t input_dimension;
	uint32_t k_group_size;
} LmScaleGlobalReq;

static inline LmScaleTensor LmScaleGlobalRun(const LmScaleGlobalReq *q)
{
	LmScaleTensor scale = LmScaleTensorBuild(
		q->block_data, LM_SCALE_ENCODING_UE4M3_F32_GLOBAL,
		q->group_count, q->row_count, q->input_dimension, 1u, q->k_group_size);
	if ( scale.reserved == 0u && q->global_data != 0 )
	{
		scale.global_data = q->global_data;
		scale.global_encoding = LM_SCALE_ENCODING_F32;
		scale.global_group_count = q->group_count;
	}
	else
	{
		scale.reserved = 1u;
	}
	return scale;
}

#define LmScaleTensorBlockUe4m3F32Global(bd_, gd_, gc_, rc_, id_, kgs_) \
	LmScaleGlobalRun(&(const LmScaleGlobalReq){ (bd_), (gd_), (gc_), (rc_), (id_), (kgs_) })

#define LmScaleTensorBlockF32(d_, gc_, rc_, id_, rgs_, kgs_) \
	LmScaleTensorBuild((d_), LM_SCALE_ENCODING_F32, (gc_), (rc_), (id_), (rgs_), (kgs_))

#define LmScaleTensorBlockUe8m0(d_, gc_, rc_, id_, rgs_, kgs_) \
	LmScaleTensorBuild((d_), LM_SCALE_ENCODING_UE8M0, (gc_), (rc_), (id_), (rgs_), (kgs_))

static inline uint64_t LmScaleTensorIndex(
	const LmScaleTensor *scale, uint32_t group_index, uint32_t row_index, uint32_t k_index)
{
	const uint32_t rg = scale->row_group_size;
	const uint32_t kg = scale->k_group_size;
	if ( rg == 0u || kg == 0u )
		return 0u;
	const uint32_t row_div = ((rg & (rg - 1u)) == 0u)
		? (row_index >> (uint32_t)__builtin_ctz(rg)) : (row_index / rg);
	const uint32_t row_group = rg == 1u ? row_index : row_div;
	const uint32_t k_group = ((kg & (kg - 1u)) == 0u)
		? (k_index >> (uint32_t)__builtin_ctz(kg)) : (k_index / kg);
	return ((uint64_t)group_index * scale->group_stride_entries)
		+ ((uint64_t)row_group * scale->row_group_stride_entries) + (uint64_t)k_group;
}

static inline uint32_t LmScaleNoneValid(const LmScaleTensor *s)
{
	if ( s->data != 0 || s->global_data != 0 || s->group_stride_entries != 0u )
		return 0u;
	if ( s->row_group_stride_entries != 0u || s->group_count != 0u || s->row_count != 0u )
		return 0u;
	if ( s->input_dimension != 0u || s->row_group_size != 0u || s->k_group_size != 0u )
		return 0u;
	return s->global_encoding == LM_SCALE_ENCODING_NONE && s->global_group_count == 0u ? 1u : 0u;
}

static inline uint32_t LmScaleGlobalValid(const LmScaleTensor *s)
{
	if ( s->encoding == LM_SCALE_ENCODING_UE4M3_F32_GLOBAL )
		return s->global_data != 0 && s->global_encoding == LM_SCALE_ENCODING_F32 &&
			s->global_group_count == s->group_count ? 1u : 0u;
	return s->global_data == 0 && s->global_encoding == LM_SCALE_ENCODING_NONE &&
		s->global_group_count == 0u ? 1u : 0u;
}

static inline uint32_t LmScaleTensorIsValid(const LmScaleTensor *scale)
{
	if ( scale == 0 || scale->reserved != 0u || LmScaleEncodingIsKnown(scale->encoding) == 0u )
		return 0u;
	if ( scale->encoding == LM_SCALE_ENCODING_NONE )
		return LmScaleNoneValid(scale);
	if ( scale->data == 0 || scale->group_count == 0u || scale->row_count == 0u )
		return 0u;
	if ( scale->input_dimension == 0u || scale->row_group_size == 0u || scale->k_group_size == 0u )
		return 0u;
	if ( LmScaleGlobalValid(scale) == 0u )
		return 0u;
	const uint64_t rg = LmCeilDivideU64(scale->row_count, scale->row_group_size);
	const uint64_t kg = LmCeilDivideU64(scale->input_dimension, scale->k_group_size);
	if ( rg == 0u || kg == 0u || rg > (UINT64_MAX / kg) )
		return 0u;
	return scale->row_group_stride_entries == kg && scale->group_stride_entries == rg * kg ? 1u : 0u;
}
