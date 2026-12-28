#pragma once

#include <stdint.h>

#include "sparkpipe/spark_k3_llm_defines.h"
#include "sparkpipe/spark_kv_shard.h"

#define SPARK_K3_KV_SHARD_UNIT SPARK_K3_MODEL_HIDDEN_DIMENSION
#define SPARK_K3_KV_SHARD_QUERY_WIDTH \
	(SPARK_K3_MODEL_MLA_LATENT_DIMENSION + SPARK_K3_MODEL_MLA_UNROTATED_DIMENSION)
#define SPARK_K3_KV_SHARD_RECORD_FLOATS (SPARK_K3_MODEL_MLA_LATENT_DIMENSION + 2u)

static inline SparkKvShard SparkK3ShardCtx(uint32_t rank, uint32_t degree)
{
	SparkKvShard shard;
	shard.degree = degree;
	shard.rank = rank;
	shard.grain = 1u;
	return shard;
}

static inline uint32_t SparkK3ShardHeads(uint32_t degree)
{
	return degree == 0u ? 0u : SPARK_K3_MODEL_MLA_HEAD_COUNT / degree;
}

static inline uint32_t SparkK3QuerySeqs(uint32_t rows, uint32_t degree)
{
	uint64_t elements = (uint64_t)rows * SparkK3ShardHeads(degree) * SPARK_K3_KV_SHARD_QUERY_WIDTH;
	return (uint32_t)((elements + SPARK_K3_KV_SHARD_UNIT - 1u) / SPARK_K3_KV_SHARD_UNIT);
}

static inline uint64_t SparkK3QueryStride(uint32_t rows, uint32_t degree)
{
	return (uint64_t)SparkK3QuerySeqs(rows, degree) * SPARK_K3_KV_SHARD_UNIT;
}

static inline uint32_t SparkK3PartSeqs(uint32_t rows, uint32_t degree)
{
	uint64_t elements = (uint64_t)rows * SparkK3ShardHeads(degree) * SPARK_K3_KV_SHARD_RECORD_FLOATS * 2u;
	return (uint32_t)((elements + SPARK_K3_KV_SHARD_UNIT - 1u) / SPARK_K3_KV_SHARD_UNIT);
}

static inline uint64_t SparkK3PartStride(uint32_t rows, uint32_t degree)
{
	return (uint64_t)SparkK3PartSeqs(rows, degree) * (SPARK_K3_KV_SHARD_UNIT / 2u);
}

static inline uint32_t SparkK3ShardFits(uint32_t degree, uint32_t rows)
{
	if (degree < 2u || degree > SPARK_KV_SHARD_MAX_DEGREE || rows == 0u)
		return 0u;
	if (SPARK_K3_MODEL_MLA_HEAD_COUNT % degree != 0u ||
		SparkKvShardValid(SparkK3ShardCtx(0u, degree), SPARK_K3_KV_PAGE_SLOTS) == 0u)
		return 0u;
	return 1u;
}

static inline uint32_t SparkK3SeqCap(uint32_t rows, uint32_t degree)
{
	uint32_t query;
	uint32_t partial;
	if (SparkK3ShardFits(degree, rows) == 0u)
		return rows;
	query = SparkK3QuerySeqs(rows, degree);
	partial = SparkK3PartSeqs(rows, degree);
	query = query > rows ? query : rows;
	return partial > query ? partial : query;
}

static inline uint64_t SparkK3ScratchBytes(uint32_t rows, uint32_t degree)
{
	return (uint64_t)degree * SparkK3QueryStride(rows, degree) * sizeof(uint16_t) +
		2u * (uint64_t)degree * SparkK3PartStride(rows, degree) * sizeof(float);
}

#define SparkK3KvShardContext SparkK3ShardCtx
#define SparkK3KvShardHeads SparkK3ShardHeads
#define SparkK3KvShardQuerySequences SparkK3QuerySeqs
#define SparkK3KvShardQueryStride SparkK3QueryStride
#define SparkK3KvShardPartialSequences SparkK3PartSeqs
#define SparkK3KvShardPartialStride SparkK3PartStride
#define SparkK3KvShardFits SparkK3ShardFits
#define SparkK3KvShardSequenceCapacity SparkK3SeqCap
#define SparkK3KvShardScratchBytes SparkK3ScratchBytes
