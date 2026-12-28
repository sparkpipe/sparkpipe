#pragma once

#include <stdint.h>

#include "sparkpipe/spark_glm5_next_model.h"
#include "sparkpipe/spark_kv_shard.h"
#include "sparkpipe/spark_tp_mesh_round_control.h"

#define SPARK_GLM5_NEXT_KV_SHARD_FN static inline

#define SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT SPARK_GLM5_NEXT_MODEL_HIDDEN_DIMENSION
#define SPARK_GLM5_NEXT_KV_SHARD_PARTIAL_WIDE_UNIT \
	(SPARK_GLM5_NEXT_MODEL_HIDDEN_DIMENSION * SPARK_GLM5_NEXT_MODEL_HC_MULT)
#define SPARK_GLM5_NEXT_KV_SHARD_RECORD_FLOATS \
	(SPARK_GLM5_NEXT_MODEL_MLA_LATENT_DIMENSION + 2u)
#define SPARK_GLM5_NEXT_KV_SHARD_GATHER_KEY_BYTES SPARK_GLM5_NEXT_MODEL_KV_SLOT_BYTES
#define SPARK_GLM5_NEXT_KV_SHARD_SEQUENCE_BYTES (SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT * 2u)

typedef struct SparkGlm5NextKvShardRoundPlan {
	uint32_t scatter_rounds;
	uint32_t gather_rounds;
	uint32_t gather_sequences;
	uint32_t gather;
	uint64_t scatter_wire_bytes;
	uint64_t gather_wire_bytes;
} SparkGlm5NextKvShardRoundPlan;

typedef struct SparkGlmShardPlanArgs {
	uint32_t rows;
	uint32_t degree;
	uint32_t capacity;
	uint64_t gather_keys;
	uint64_t slot_bytes;
} SparkGlmShardPlanArgs;

SPARK_GLM5_NEXT_KV_SHARD_FN SparkKvShard SparkGlmShardLatent(uint32_t rank, uint32_t degree)
{
	SparkKvShard shard;
	shard.degree = degree;
	shard.rank = rank;
	shard.grain = 1u;
	return shard;
}

SPARK_GLM5_NEXT_KV_SHARD_FN SparkKvShard SparkGlmShardIndex(uint32_t rank, uint32_t degree)
{
	SparkKvShard shard;
	shard.degree = degree;
	shard.rank = rank;
	shard.grain = SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL;
	return shard;
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint32_t SparkGlmShardHeads(uint32_t degree)
{
	return degree == 0u ? 0u : SPARK_GLM5_NEXT_MODEL_MLA_HEAD_COUNT / degree;
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint32_t SparkGlmQuerySeqs(uint32_t rows, uint32_t degree)
{
	uint64_t elements = (uint64_t)rows * SparkGlmShardHeads(degree) *
		SPARK_GLM5_NEXT_MODEL_MLA_LATENT_DIMENSION;
	return (uint32_t)((elements + SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT - 1u) /
		SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT);
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint64_t SparkGlmPartElems(uint32_t rows, uint32_t degree)
{
	return (uint64_t)rows * SparkGlmShardHeads(degree) *
		SPARK_GLM5_NEXT_KV_SHARD_RECORD_FLOATS * 2u;
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint32_t SparkGlmPartWide(
	uint32_t rows, uint32_t degree, uint32_t capacity)
{
	uint64_t elements = SparkGlmPartElems(rows, degree);
	return ((elements + SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT - 1u) /
		SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT > capacity) ? 1u : 0u;
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint32_t SparkGlmPartUnit(
	uint32_t rows, uint32_t degree, uint32_t capacity)
{
	return SparkGlmPartWide(rows, degree, capacity) != 0u
		? SPARK_GLM5_NEXT_KV_SHARD_PARTIAL_WIDE_UNIT
		: SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT;
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint32_t SparkGlmPartSeqs(
	uint32_t rows, uint32_t degree, uint32_t capacity)
{
	uint64_t unit = SparkGlmPartUnit(rows, degree, capacity);
	return (uint32_t)((SparkGlmPartElems(rows, degree) + unit - 1u) / unit);
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint64_t SparkGlmQueryStride(uint32_t rows, uint32_t degree)
{
	return (uint64_t)SparkGlmQuerySeqs(rows, degree) * SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT;
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint64_t SparkGlmPartStride(
	uint32_t rows, uint32_t degree, uint32_t capacity)
{
	return (uint64_t)SparkGlmPartSeqs(rows, degree, capacity) *
		(SparkGlmPartUnit(rows, degree, capacity) / 2u);
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint64_t SparkGlmPartStrideCap(uint32_t degree, uint32_t capacity)
{
	uint64_t elements = SparkGlmPartElems(capacity, degree);
	uint64_t narrow = (elements + SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT - 1u) /
		SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT * (SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT / 2u);
	uint64_t wide = (elements + SPARK_GLM5_NEXT_KV_SHARD_PARTIAL_WIDE_UNIT - 1u) /
		SPARK_GLM5_NEXT_KV_SHARD_PARTIAL_WIDE_UNIT * (SPARK_GLM5_NEXT_KV_SHARD_PARTIAL_WIDE_UNIT / 2u);
	return narrow > wide ? narrow : wide;
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint32_t SparkGlmShardFits(uint32_t degree, uint32_t rows)
{
	if (degree < 2u || degree > SPARK_KV_SHARD_MAX_DEGREE || rows == 0u)
		return 0u;
	if (SPARK_GLM5_NEXT_MODEL_MLA_HEAD_COUNT % degree != 0u)
		return 0u;
	if (SparkKvShardValid(SparkGlmShardLatent(0u, degree), SPARK_GLM5_NEXT_MODEL_KV_PAGE_SLOTS) == 0u ||
		SparkKvShardValid(SparkGlmShardIndex(0u, degree), SPARK_GLM5_NEXT_MODEL_KV_PAGE_SLOTS) == 0u)
		return 0u;
	return (SparkGlmQuerySeqs(rows, degree) <= rows &&
		SparkGlmPartSeqs(rows, degree, rows) <= rows) ? 1u : 0u;
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint32_t SparkGlmGatherSeqs(uint64_t keys)
{
	return (uint32_t)((keys * SPARK_GLM5_NEXT_KV_SHARD_GATHER_KEY_BYTES +
		SPARK_GLM5_NEXT_KV_SHARD_SEQUENCE_BYTES - 1u) / SPARK_GLM5_NEXT_KV_SHARD_SEQUENCE_BYTES);
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint64_t SparkGlmGatherStride(uint32_t sequences)
{
	return (uint64_t)sequences * SPARK_GLM5_NEXT_KV_SHARD_SEQUENCE_BYTES;
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint32_t SparkGlmGatherCap(uint32_t degree, uint32_t capacity)
{
	uint64_t send = (uint64_t)degree *
		SparkGlmQueryStride(capacity, degree) / SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT;
	uint64_t receive = SparkGlmPartStrideCap(degree, capacity) *
		2u / SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT;
	uint64_t fit = send < receive ? send : receive;
	return (uint32_t)(fit < capacity ? fit : capacity);
}

SPARK_GLM5_NEXT_KV_SHARD_FN uint32_t SparkGlmPlanRounds(
	SparkGlmShardPlanArgs args, SparkGlm5NextKvShardRoundPlan *plan)
{
	uint64_t query_elements;
	uint64_t partial_elements;
	uint64_t gather_elements;
	if (plan == 0 || args.rows == 0u || args.degree < 2u)
		return 0u;
	if (args.rows > args.capacity || SparkGlmShardFits(args.degree, args.capacity) == 0u)
		return 0u;
	query_elements = (uint64_t)SparkGlmQuerySeqs(args.rows, args.degree) *
		SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT;
	partial_elements = (uint64_t)SparkGlmPartSeqs(args.rows, args.degree, args.capacity) *
		SparkGlmPartUnit(args.rows, args.degree, args.capacity);
	plan->scatter_rounds = (uint32_t)(
		SparkTpMeshDirectChunks(
			query_elements * args.degree, args.degree, SPARK_TP_MESH_OPERATION_ALL_GATHER, args.slot_bytes) +
		SparkTpMeshAllToAllChunks(partial_elements, args.degree, args.slot_bytes));
	plan->scatter_wire_bytes = (uint64_t)(args.degree - 1u) * (query_elements + partial_elements) * 2u;
	plan->gather_sequences = SparkGlmGatherSeqs(args.gather_keys);
	gather_elements = (uint64_t)plan->gather_sequences * SPARK_GLM5_NEXT_KV_SHARD_QUERY_UNIT;
	plan->gather_rounds = gather_elements == 0u
		? 0u
		: (uint32_t)SparkTpMeshDirectChunks(
			gather_elements * args.degree, args.degree, SPARK_TP_MESH_OPERATION_ALL_GATHER, args.slot_bytes);
	plan->gather_wire_bytes = (uint64_t)(args.degree - 1u) * gather_elements * 2u;
	plan->gather = (plan->gather_sequences != 0u &&
		plan->gather_sequences <= SparkGlmGatherCap(args.degree, args.capacity) &&
		SparkKvShardExchangeCostNs(plan->gather_rounds, plan->gather_wire_bytes) <
			SparkKvShardExchangeCostNs(plan->scatter_rounds, plan->scatter_wire_bytes)) ? 1u : 0u;
	return 1u;
}

#define SparkGlm5NextKvShardLatent SparkGlmShardLatent
#define SparkGlm5NextKvShardIndex SparkGlmShardIndex
#define SparkGlm5NextKvShardHeads SparkGlmShardHeads
#define SparkGlm5NextKvShardQuerySequences SparkGlmQuerySeqs
#define SparkGlm5NextKvShardPartialElements SparkGlmPartElems
#define SparkGlm5NextKvShardPartialWide SparkGlmPartWide
#define SparkGlm5NextKvShardPartialUnit SparkGlmPartUnit
#define SparkGlm5NextKvShardPartialSequences SparkGlmPartSeqs
#define SparkGlm5NextKvShardQueryStride SparkGlmQueryStride
#define SparkGlm5NextKvShardPartialStride SparkGlmPartStride
#define SparkGlm5NextKvShardPartialStrideCapacity SparkGlmPartStrideCap
#define SparkGlm5NextKvShardFits SparkGlmShardFits
#define SparkGlm5NextKvShardGatherSequences SparkGlmGatherSeqs
#define SparkGlm5NextKvShardGatherStride SparkGlmGatherStride
#define SparkGlm5NextKvShardGatherCapacity SparkGlmGatherCap
#ifdef __cplusplus
#define SparkGlm5NextKvShardPlanRounds(rows, deg, cap, keys, slot_b, plan_out) \
	SparkGlmPlanRounds(SparkGlmShardPlanArgs{(rows), (deg), (cap), (keys), (slot_b)}, (plan_out))
#else
#define SparkGlm5NextKvShardPlanRounds(rows, deg, cap, keys, slot_b, plan_out) \
	SparkGlmPlanRounds((SparkGlmShardPlanArgs){(rows), (deg), (cap), (keys), (slot_b)}, (plan_out))
#endif
