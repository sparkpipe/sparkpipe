#pragma once

#include <stdint.h>

#include "sparkpipe/spark_glm5_next_model.h"
#include "sparkpipe/spark_kv_shard.h"

#define SPARK_GLM5_NEXT_INDEX_CP_FN static inline

#define SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS \
	(SPARK_GLM5_NEXT_MODEL_HIDDEN_DIMENSION / 2u)

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t Glm5NextIdxPools(uint32_t context)
{
	return(context / SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL);
}

SPARK_GLM5_NEXT_INDEX_CP_FN SparkKvShard Glm5NextIdxShard(uint32_t rank,uint32_t degree)
{
	SparkKvShard shard;
	shard.degree = degree <= 1u ? 1u : degree;
	shard.rank = degree <= 1u ? 0u : rank;
	shard.grain = SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL;
	return(shard);
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t Glm5NextIdxStride(uint32_t pools,uint32_t degree)
{
	return(degree <= 1u ? pools : (pools + degree - 1u) / degree);
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t Glm5NextGlobalPool(uint32_t local,uint32_t rank,uint32_t degree)
{
	return(SparkKvShardLocalPosition(Glm5NextIdxShard(rank,degree),local *
    SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL) / SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL);
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t Glm5NextIdxOwner(uint32_t pool,uint32_t degree)
{
	return(SparkKvShardOwner(Glm5NextIdxShard(0u,degree),pool * SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL));
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t Glm5NextLocalPool(uint32_t pool,uint32_t degree)
{
	return(degree <= 1u ? pool : pool / degree);
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t Glm5NextIdxSeqs(uint32_t rows,uint32_t local_stride)
{
	return((uint32_t)(((uint64_t)rows * local_stride + SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS -
    1u) / SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS));
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t Glm5NextIdxActive(uint32_t context,uint32_t degree)
{
	return(degree > 1u && context > SPARK_GLM5_NEXT_MODEL_INDEX_TOP_K ? 1u : 0u);
}

SPARK_GLM5_NEXT_INDEX_CP_FN uint32_t Glm5NextIdxFits(uint32_t max_context,uint32_t degree,uint32_t rows)
{
	return(Glm5NextIdxSeqs(rows,Glm5NextIdxStride(Glm5NextIdxPools(
    max_context),degree)) <= rows ? 1u : 0u);
}
