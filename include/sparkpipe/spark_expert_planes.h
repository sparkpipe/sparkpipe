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

static inline uint32_t SparkExpertPlaneKind(uint32_t tensor_kind, uint32_t plane)
{
	if (plane == SPARK_EXPERT_PLANE_GLOBAL) {
		return SPARK_EXPERT_PLANE_GLOBAL_KIND_BASE + tensor_kind;
	}
	return (tensor_kind * 2u) + plane;
}

typedef struct SparkExpertPlaneSpec {
	uint32_t tensor_kind, codec, scale_encoding, group_count;
	uint64_t payload_offset, payload_bytes, scale_offset, scale_bytes;
} SparkExpertPlaneSpec;

static inline void SparkExpertPlaneSet(
	SparkExpertPlanes *out, uint32_t tensor_kind, uint32_t plane, uint64_t base, uint64_t stride)
{
	SparkExpertPlane *target = &out->planes[out->count++];
	target->base = base;
	target->stride = stride;
	target->bytes = stride;
	target->plane = plane;
	target->kind = SparkExpertPlaneKind(tensor_kind, plane);
}

static inline SparkStatus SparkExpertPlanesDescribe(
	const SparkExpertPlaneSpec *s, SparkExpertPlanes *out)
{
	uint64_t per_group;
	if (s == 0 || out == 0) return SPARK_STATUS_INVALID_ARGUMENT;
	out->count = 0u;
	if (SparkWeightCodecIsKnown(s->codec) == 0u) return SPARK_STATUS_UNSUPPORTED;
	if (s->tensor_kind > SPARK_EXPERT_PLANE_TENSOR_KIND_MAX ||
		s->scale_encoding != SparkWeightCodecScaleEncoding(s->codec)) return SPARK_STATUS_SCHEMA_ERROR;
	if (s->group_count == 0u || s->payload_bytes == 0u || (s->payload_bytes % s->group_count) != 0u)
		return SPARK_STATUS_SCHEMA_ERROR;
	per_group = s->payload_bytes / s->group_count;
	SparkExpertPlaneSet(out, s->tensor_kind, SPARK_EXPERT_PLANE_PAYLOAD, s->payload_offset, per_group);
	if (s->scale_encoding == SPARK_WEIGHT_SCALE_ENCODING_NONE)
		return (s->scale_bytes == 0u && s->scale_offset == 0u) ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
	if (s->scale_encoding == SPARK_WEIGHT_SCALE_ENCODING_UE4M3_F32_GLOBAL) {
		uint64_t globals = (uint64_t)s->group_count * SPARK_EXPERT_PLANE_GLOBAL_BYTES;
		uint64_t block;
		if (s->scale_bytes <= globals || ((s->scale_bytes - globals) % s->group_count) != 0u ||
			s->scale_offset > UINT64_MAX - s->scale_bytes) return SPARK_STATUS_SCHEMA_ERROR;
		block = (s->scale_bytes - globals) / s->group_count;
		SparkExpertPlaneSet(out, s->tensor_kind, SPARK_EXPERT_PLANE_SCALE, s->scale_offset + globals, block);
		SparkExpertPlaneSet(out, s->tensor_kind, SPARK_EXPERT_PLANE_GLOBAL, s->scale_offset,
			SPARK_EXPERT_PLANE_GLOBAL_BYTES);
		return SPARK_STATUS_OK;
	}
	if (s->scale_bytes == 0u || (s->scale_bytes % s->group_count) != 0u ||
		s->scale_offset > UINT64_MAX - s->scale_bytes) return SPARK_STATUS_SCHEMA_ERROR;
	per_group = s->scale_bytes / s->group_count;
	SparkExpertPlaneSet(out, s->tensor_kind, SPARK_EXPERT_PLANE_SCALE, s->scale_offset, per_group);
	return SPARK_STATUS_OK;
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
		if (range->offset != SparkExpertPlaneOffset(plane, expert) || range->bytes != plane->bytes) {
			return SPARK_STATUS_SCHEMA_ERROR;
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkExpertPlanesCovered(
	const SparkWeightdManifest *manifest, uint32_t layer, const SparkExpertPlaneSpec *s, uint64_t *covered)
{
	SparkExpertPlanes planes;
	SparkStatus status = SparkExpertPlanesDescribe(s, &planes);
	uint32_t plane;
	for (plane = 0u; status == SPARK_STATUS_OK && plane < planes.count; plane++) {
		status = SparkExpertPlaneCovered(manifest, layer, s->group_count, &planes.planes[plane]);
		if (status == SPARK_STATUS_OK) *covered += s->group_count;
	}
	return status;
}
