#pragma once

#include <stdint.h>

#include "sparkpipe/spark_glm5_next_model.h"
#include "sparkpipe/spark_kv_shard.h"

#define SPARK_GLM5_NEXT_INDEX_CP_FN static inline

#define SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS \
	(SPARK_GLM5_NEXT_MODEL_HIDDEN_DIMENSION / 2u)

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t SparkGlmIdxPools(uint32_t context)
{
	return context / SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL;
}

SPARK_GLM5_NEXT_INDEX_CP_FN SparkKvShard SparkGlmIdxShard(uint32_t rank, uint32_t degree)
{
	SparkKvShard shard;
	shard.degree = degree <= 1u ? 1u : degree;
	shard.rank = degree <= 1u ? 0u : rank;
	shard.grain = SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL;
	return shard;
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t SparkGlmIdxStride(uint32_t pools, uint32_t degree)
{
	return degree <= 1u ? pools : (pools + degree - 1u) / degree;
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t SparkGlmIdxGlobalPool(uint32_t local, uint32_t rank, uint32_t degree)
{
	uint32_t pos = SparkKvShardLocalPosition(
		SparkGlmIdxShard(rank, degree), local * SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL);
	return pos / SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL;
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t SparkGlmIdxOwner(uint32_t pool, uint32_t degree)
{
	return SparkKvShardOwner(SparkGlmIdxShard(0u, degree), pool * SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL);
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t SparkGlmIdxLocalPool(uint32_t pool, uint32_t degree)
{
	return degree <= 1u ? pool : pool / degree;
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t SparkGlmIdxGatherSeqs(uint32_t rows, uint32_t local_stride)
{
	uint64_t total = (uint64_t)rows * local_stride + SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS - 1u;
	return (uint32_t)(total / SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS);
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t SparkGlmIdxActive(uint32_t context, uint32_t degree)
{
	return (degree > 1u && context > SPARK_GLM5_NEXT_MODEL_INDEX_TOP_K) ? 1u : 0u;
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t SparkGlmIdxFits(uint32_t max_context, uint32_t degree, uint32_t rows)
{
	uint32_t stride = SparkGlmIdxStride(SparkGlmIdxPools(max_context), degree);
	return SparkGlmIdxGatherSeqs(rows, stride) <= rows ? 1u : 0u;
}

#define SparkGlm5NextIndexCpPools SparkGlmIdxPools
#define SparkGlm5NextIndexCpShard SparkGlmIdxShard
#define SparkGlm5NextIndexCpLocalStride SparkGlmIdxStride
#define SparkGlm5NextIndexCpGlobalPool SparkGlmIdxGlobalPool
#define SparkGlm5NextIndexCpOwner SparkGlmIdxOwner
#define SparkGlm5NextIndexCpLocalPool SparkGlmIdxLocalPool
#define SparkGlm5NextIndexCpGatherSequences SparkGlmIdxGatherSeqs
#define SparkGlm5NextIndexCpActive SparkGlmIdxActive
#define SparkGlm5NextIndexCpFits SparkGlmIdxFits
