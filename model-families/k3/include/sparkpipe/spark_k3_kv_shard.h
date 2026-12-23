#pragma once

#include <stdint.h>

#include "sparkpipe/spark_k3_llm_defines.h"
#include "sparkpipe/spark_kv_shard.h"

#define SPARK_K3_KV_SHARD_UNIT SPARK_K3_MODEL_HIDDEN_DIMENSION
#define SPARK_K3_KV_SHARD_QUERY_WIDTH \
	(SPARK_K3_MODEL_MLA_LATENT_DIMENSION + SPARK_K3_MODEL_MLA_UNROTATED_DIMENSION)
#define SPARK_K3_KV_SHARD_RECORD_FLOATS (SPARK_K3_MODEL_MLA_LATENT_DIMENSION + 2u)

static inline SparkKvShard K3KvContext(uint32_t rank,uint32_t degree)
{
	SparkKvShard shard;
	shard.degree = degree;
	shard.rank = rank;
	shard.grain = 1u;
	return(shard);
}

static inline uint32_t K3KvHeads(uint32_t degree)
{
	return(degree == 0u ? 0u : SPARK_K3_MODEL_MLA_HEAD_COUNT / degree);
}

static inline uint32_t K3KvQuerySeqs(uint32_t rows,uint32_t degree)
{
	uint64_t elements = (uint64_t)rows * K3KvHeads(degree) * SPARK_K3_KV_SHARD_QUERY_WIDTH;
	return((uint32_t)((elements + SPARK_K3_KV_SHARD_UNIT - 1u) / SPARK_K3_KV_SHARD_UNIT));
}

static inline uint64_t K3KvQueryStride(uint32_t rows,uint32_t degree)
{
	return((uint64_t)K3KvQuerySeqs(rows,degree) * SPARK_K3_KV_SHARD_UNIT);
}

static inline uint32_t K3KvPartSeqs(uint32_t rows,uint32_t degree)
{
	uint64_t elements = (uint64_t)rows * K3KvHeads(degree) * SPARK_K3_KV_SHARD_RECORD_FLOATS * 2u;
	return((uint32_t)((elements + SPARK_K3_KV_SHARD_UNIT - 1u) / SPARK_K3_KV_SHARD_UNIT));
}

static inline uint64_t K3KvPartStride(uint32_t rows,uint32_t degree)
{
	return((uint64_t)K3KvPartSeqs(rows,degree) * (SPARK_K3_KV_SHARD_UNIT / 2u));
}

static inline uint32_t K3KvFits(uint32_t degree,uint32_t rows)
{
	if ( degree < 2u || degree > SPARK_KV_SHARD_MAX_DEGREE || rows == 0u ) {
		return(0u);
	}
	if ( SPARK_K3_MODEL_MLA_HEAD_COUNT % degree != 0u ||
		SparkKvShardValid(K3KvContext(0u,degree),SPARK_K3_KV_PAGE_SLOTS) == 0u ) {
		return(0u);
	}
	return(1u);
}

static inline uint32_t K3KvSeqCap(uint32_t rows,uint32_t degree)
{
	uint32_t query,partial;
	if ( K3KvFits(degree,rows) == 0u )
		return(rows);
	query = K3KvQuerySeqs(rows,degree);
	partial = K3KvPartSeqs(rows,degree);
	query = query > rows ? query : rows;
	return(partial > query ? partial : query);
}

static inline uint64_t K3KvScratchBytes(uint32_t rows,uint32_t degree)
{
	return((uint64_t)degree * K3KvQueryStride(rows,degree) * sizeof(uint16_t) +
		2u * (uint64_t)degree * K3KvPartStride(rows,degree) * sizeof(float));
}
