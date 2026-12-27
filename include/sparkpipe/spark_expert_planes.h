#pragma once

#include <stdint.h>
#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_weight_codec.h"
#include "sparkpipe/spark_weightd_manifest.h"

#define SPARK_EXPERT_PLANE_PAYLOAD 0u
#define SPARK_EXPERT_PLANE_SCALE 1u
#define SPARK_EXPERT_PLANE_GLOBAL 2u
#define SPARK_EXPERT_PLANE_COUNT_MAX 3u
#define SPARK_EXPERT_PLANE_GLOBAL_KIND_BASE UINT32_C(0x10000)
#define SPARK_EXPERT_PLANE_TENSOR_KIND_MAX UINT32_C(0x7fff)
#define SPARK_EXPERT_PLANE_GLOBAL_BYTES 4u

typedef struct SparkExpertPlane {
	uint64_t base;
	uint64_t stride;
	uint64_t bytes;
	uint32_t kind;
	uint32_t plane;
} SparkExpertPlane;

typedef struct SparkExpertPlanes {
	SparkExpertPlane planes[SPARK_EXPERT_PLANE_COUNT_MAX];
	uint32_t count;
} SparkExpertPlanes;

typedef struct SparkExpertGroupDesc {
	const SparkWeightdManifest *manifest;
	uint64_t payload_offset;
	uint64_t payload_bytes;
	uint64_t scale_offset;
	uint64_t scale_bytes;
	uint32_t tensor_kind;
	uint32_t layer;
	uint32_t codec;
	uint32_t scale_encoding;
	uint32_t group_count;
} SparkExpertGroupDesc;

static inline uint32_t SparkExpertPlaneKind(uint32_t tensor_kind, uint32_t plane)
{
	if (plane == SPARK_EXPERT_PLANE_GLOBAL) {
		return SPARK_EXPERT_PLANE_GLOBAL_KIND_BASE + tensor_kind;
	}
	return (tensor_kind * 2u) + plane;
}

static inline void SparkExpertPlanePush(
	SparkExpertPlanes *out, uint32_t tensor_kind, const SparkExpertPlane *spec)
{
	SparkExpertPlane *target = &out->planes[out->count++];
	*target = *spec;
	target->kind = SparkExpertPlaneKind(tensor_kind, spec->plane);
}

#ifndef __cplusplus
#define SparkExpertPlaneSet(out, tkind, plane, base, stride, bytes) \
	SparkExpertPlanePush((out), (tkind), &(const SparkExpertPlane){(base), (stride), (bytes), 0u, (plane)})
#endif

static inline SparkStatus sep_describe_scales(
	const SparkExpertGroupDesc *d, SparkExpertPlanes *out)
{
	uint64_t per_group;
	if (d->scale_encoding == SPARK_WEIGHT_SCALE_ENCODING_NONE) {
		return (d->scale_bytes == 0u && d->scale_offset == 0u)
			? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
	}
	if (d->scale_encoding == SPARK_WEIGHT_SCALE_ENCODING_UE4M3_F32_GLOBAL) {
		uint64_t globals = (uint64_t)d->group_count * SPARK_EXPERT_PLANE_GLOBAL_BYTES;
		uint64_t block;
		if (d->scale_bytes <= globals || ((d->scale_bytes - globals) % d->group_count) != 0u) {
			return SPARK_STATUS_SCHEMA_ERROR;
		}
		if (d->scale_offset > UINT64_MAX - d->scale_bytes) {
			return SPARK_STATUS_SCHEMA_ERROR;
		}
		block = (d->scale_bytes - globals) / d->group_count;
		SparkExpertPlaneSet(
			out, d->tensor_kind, SPARK_EXPERT_PLANE_SCALE, d->scale_offset + globals, block, block);
		SparkExpertPlaneSet(
			out, d->tensor_kind, SPARK_EXPERT_PLANE_GLOBAL, d->scale_offset,
			SPARK_EXPERT_PLANE_GLOBAL_BYTES, SPARK_EXPERT_PLANE_GLOBAL_BYTES);
		return SPARK_STATUS_OK;
	}
	if (d->scale_bytes == 0u || (d->scale_bytes % d->group_count) != 0u) {
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	if (d->scale_offset > UINT64_MAX - d->scale_bytes) {
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	per_group = d->scale_bytes / d->group_count;
	SparkExpertPlaneSet(
		out, d->tensor_kind, SPARK_EXPERT_PLANE_SCALE, d->scale_offset, per_group, per_group);
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkExpertDescribeReq(
	const SparkExpertGroupDesc *d, SparkExpertPlanes *out)
{
	uint64_t per_group;
	if (out == 0 || d == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	out->count = 0u;
	if (SparkWeightCodecIsKnown(d->codec) == 0u) {
		return SPARK_STATUS_UNSUPPORTED;
	}
	if (d->tensor_kind > SPARK_EXPERT_PLANE_TENSOR_KIND_MAX ||
		d->scale_encoding != SparkWeightCodecScaleEncoding(d->codec)) {
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	if (d->group_count == 0u || d->payload_bytes == 0u ||
		(d->payload_bytes % d->group_count) != 0u) {
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	per_group = d->payload_bytes / d->group_count;
	SparkExpertPlaneSet(
		out, d->tensor_kind, SPARK_EXPERT_PLANE_PAYLOAD, d->payload_offset, per_group, per_group);
	return sep_describe_scales(d, out);
}

static inline uint64_t SparkExpertPlaneOffset(const SparkExpertPlane *plane, uint32_t expert)
{
	return plane->base + ((uint64_t)expert * plane->stride);
}

static inline const SparkWeightdRange *spark_expert_find_range(
	const SparkWeightdManifest *manifest,
	const SparkWeightdRangeGroup *group,
	uint32_t kind)
{
	uint32_t index;
	for (index = 0u; index < group->range_count; index++) {
		if (manifest->ranges[group->first_range + index].kind == kind) {
			return &manifest->ranges[group->first_range + index];
		}
	}
	return 0;
}

static inline SparkStatus SparkExpertPlaneCovered(
	const SparkWeightdManifest *manifest,
	uint32_t layer,
	uint32_t group_count,
	const SparkExpertPlane *plane)
{
	uint32_t expert;
	for (expert = 0u; expert < group_count; expert++) {
		const SparkWeightdRangeGroup *group = SparkWeightdManifestFind(manifest, layer, expert);
		const SparkWeightdRange *range;
		if (group == 0) {
			return SPARK_STATUS_SCHEMA_ERROR;
		}
		range = spark_expert_find_range(manifest, group, plane->kind);
		if (range == 0 || range->layer != layer || range->expert != expert) {
			return SPARK_STATUS_SCHEMA_ERROR;
		}
		if (range->offset != SparkExpertPlaneOffset(plane, expert) ||
			range->bytes != plane->bytes) {
			return SPARK_STATUS_SCHEMA_ERROR;
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkExpertCoveredReq(
	const SparkExpertGroupDesc *d, uint64_t *covered)
{
	SparkExpertPlanes planes;
	SparkStatus status = SparkExpertDescribeReq(d, &planes);
	uint32_t plane;
	for (plane = 0u; status == SPARK_STATUS_OK && plane < planes.count; plane++) {
		status = SparkExpertPlaneCovered(d->manifest, d->layer, d->group_count, &planes.planes[plane]);
		if (status == SPARK_STATUS_OK) {
			*covered += d->group_count;
		}
	}
	return status;
}

#ifndef __cplusplus
#define SparkExpertPlanesDescribe(tk, cd, se, gc, po, pb, so, sb, out) \
	SparkExpertDescribeReq( \
		&(const SparkExpertGroupDesc){0, (po), (pb), (so), (sb), (tk), 0u, (cd), (se), (gc)}, (out))
#define SparkExpertPlanesCovered(mf, tk, ly, cd, se, gc, po, pb, so, sb, cov) \
	SparkExpertCoveredReq( \
		&(const SparkExpertGroupDesc){(mf), (po), (pb), (so), (sb), (tk), (ly), (cd), (se), (gc)}, (cov))
#endif
