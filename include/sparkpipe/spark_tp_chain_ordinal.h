#pragma once

#include "sparkpipe/spark_status.h"

#define SPARK_TP_CHAIN_MAX_GENERATION (UINT64_MAX >> 16u)

typedef struct SparkTpOrdinalReq {
	uint64_t chain_id;
	uint32_t lane_count;
	uint32_t credits_per_lane;
	uint32_t operation_capacity;
	uint32_t operation_index;
} SparkTpOrdinalReq;

static inline SparkStatus SparkTpOrdinalCompute(
	const SparkTpOrdinalReq *r, uint64_t *ordinal)
{
	uint64_t epoch, generation, credits, lane, max_epoch;
	if (ordinal == 0 || r == 0 || r->chain_id == 0u || r->lane_count == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (r->credits_per_lane == 0u || r->operation_capacity == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (r->operation_index >= r->operation_capacity) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	epoch = r->chain_id / r->lane_count;
	lane = r->chain_id % r->lane_count;
	credits = (uint64_t)r->lane_count * r->credits_per_lane;
	max_epoch = (SPARK_TP_CHAIN_MAX_GENERATION - 1u - r->operation_index) / r->operation_capacity;
	if (epoch > max_epoch) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	generation = (epoch * r->operation_capacity) + r->operation_index;
	if (credits > (UINT64_MAX / (generation + 1u))) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	*ordinal = (generation * credits) + (lane * r->credits_per_lane) +
		(r->operation_index % r->credits_per_lane);
	return SPARK_STATUS_OK;
}

#ifndef __cplusplus
#define SparkTpChainOrdinal(cid, lanes, cpl, cap, idx, ord) \
	SparkTpOrdinalCompute(&(const SparkTpOrdinalReq){(cid), (lanes), (cpl), (cap), (idx)}, (ord))
#endif

static inline uint64_t SparkTpChainIdCapacity(uint32_t lane_count, uint32_t operation_capacity)
{
	uint64_t allowed_epoch;
	if (lane_count == 0u || operation_capacity == 0u) {
		return 0u;
	}
	allowed_epoch = (SPARK_TP_CHAIN_MAX_GENERATION - operation_capacity) / operation_capacity;
	return (allowed_epoch * lane_count) + (lane_count - 1u);
}
