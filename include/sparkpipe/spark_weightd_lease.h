#pragma once
#include <stddef.h>
#include "sparkpipe/spark_weightd_manifest.h"

#define SPARK_WEIGHTD_LEASE_COUNT_MAX 256u
#define SPARK_WEIGHTD_LEASE_GROUPS_MAX 512u
#define SPARK_WEIGHTD_LANE_NONE UINT32_MAX

typedef struct SparkWeightdExpertKey {
	uint32_t layer;
	uint32_t expert;
} SparkWeightdExpertKey;

typedef struct SparkWeightdLease {
	uint64_t identifier;
	uint64_t owner;
	uint32_t lane;
	uint32_t count;
	uint32_t groups[SPARK_WEIGHTD_LEASE_GROUPS_MAX];
} SparkWeightdLease;

typedef struct SparkWeightdLeaseTable {
	const SparkWeightdManifest *manifest;
	uint32_t *pins;
	uint64_t next_identifier;
	size_t slab_bytes;
	SparkWeightdLease leases[SPARK_WEIGHTD_LEASE_COUNT_MAX];
} SparkWeightdLeaseTable;

typedef struct SparkWeightdLeaseReq {
	uint64_t owner;
	uint32_t lane;
	const SparkWeightdExpertKey *keys;
	uint32_t count;
} SparkWeightdLeaseReq;

typedef struct SparkWeightdRouteSpec {
	uint32_t layer;
	const uint32_t *offsets;
	uint32_t expert_count;
	uint32_t packed_rows;
} SparkWeightdRouteSpec;

#ifdef __cplusplus
extern "C" {
#endif

SparkStatus SparkWeightdLeaseTableCreate(
	const SparkWeightdManifest *manifest,
	SparkWeightdLeaseTable **out);
SparkStatus SparkWeightdLeaseTableDestroy(SparkWeightdLeaseTable *table);
void SparkWeightdLeaseTableFree(SparkWeightdLeaseTable *table);
SparkStatus SparkWeightdAcquireReq(
	SparkWeightdLeaseTable *table,
	const SparkWeightdLeaseReq *req,
	uint64_t *identifier);
SparkStatus SparkWeightdDropLaneLeases(
	SparkWeightdLeaseTable *table,
	uint32_t lane,
	uint32_t *released_count);
const SparkWeightdLease *SparkWeightdLeaseFind(
	const SparkWeightdLeaseTable *table,
	uint64_t owner,
	uint64_t identifier);
SparkStatus SparkWeightdLeaseRelease(
	SparkWeightdLeaseTable *table,
	uint64_t owner,
	uint64_t identifier);
SparkStatus SparkWeightdLeaseReleaseOwner(
	SparkWeightdLeaseTable *table,
	uint64_t owner);
SparkStatus SparkWeightdBuildRouteKeys(
	const SparkWeightdRouteSpec *spec,
	SparkWeightdExpertKey *keys,
	uint32_t capacity,
	uint32_t *count);

#define SparkWeightdLeaseReleaseForLane SparkWeightdDropLaneLeases

#ifndef __cplusplus
#define SparkWeightdLeaseAcquire(table, owner, lane, keys, count, identifier) \
	SparkWeightdAcquireReq((table), &(const SparkWeightdLeaseReq){ \
		(owner), (lane), (keys), (count) }, (identifier))
#define SparkWeightdRouteKeys(layer, offsets, expert_count, packed_rows, keys, capacity, count) \
	SparkWeightdBuildRouteKeys(&(const SparkWeightdRouteSpec){ \
		(layer), (offsets), (expert_count), (packed_rows) }, (keys), (capacity), (count))
#endif

#ifdef __cplusplus
}
#endif
