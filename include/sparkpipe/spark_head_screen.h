#pragma once

#include <stdint.h>

#define SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE 32u
#define SPARK_HEAD_CERTIFIED_FP8_PARTIAL_COUNT 128u

static inline uint64_t SparkHeadPayloadBytes(uint64_t vocab_rows, uint64_t hidden_dim)
{
	return vocab_rows * hidden_dim;
}
#define SparkHeadCertifiedFp8PayloadBytes SparkHeadPayloadBytes

static inline uint64_t SparkHeadNormBytes(uint64_t vocab_rows, uint64_t hidden_dim)
{
	return vocab_rows * (hidden_dim / SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE) * sizeof(float);
}
#define SparkHeadCertifiedFp8NormBytes SparkHeadNormBytes

static inline uint64_t SparkHeadScratchBytes(uint64_t vocab_rows, uint64_t hidden_dim)
{
	uint64_t groups = hidden_dim / SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE;
	uint64_t partials = 2u * SPARK_HEAD_CERTIFIED_FP8_PARTIAL_COUNT;
	return ((2u * vocab_rows) + groups + partials) * sizeof(float);
}
#define SparkHeadCertifiedFp8ScratchBytes SparkHeadScratchBytes

static inline uint64_t SparkHeadCandBytes(uint64_t vocab_rows)
{
	return vocab_rows * sizeof(uint32_t);
}
#define SparkHeadCertifiedFp8CandidateBytes SparkHeadCandBytes
