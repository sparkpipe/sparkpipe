#pragma once

#include <stdint.h>

#include "inference/kernels/norm.cuh"
#include "inference/kernels/norm_skl2.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#if !defined(LM_HOST_CUDA_PRELUDE)
static inline SparkGpuError LmHeadCandidateC(uint32_t dep, uint32_t tiles, uint32_t rows, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, const uint32_t *token_ids,
	float *candidate_score, uint32_t *candidate_token, uint32_t hidden, uint32_t vocabulary)
{
	return NormSkl2_head_candidate_256_1024_pdl_bf16(tiles, rows, 1u, 0u, dep, stream,
		normed_bf16, head_weight_bf16, token_ids, candidate_score, candidate_token, rows, hidden, vocabulary);
}

static inline SparkGpuError LmHeadCommitC(uint32_t dep, uint32_t rows, SparkGpuStream stream,
	const float *candidate_score, const uint32_t *candidate_token, uint32_t tiles,
	uint32_t *token_out, float *score_out)
{
	return NormSkl2_head_commit_argmax_pdl_f32(rows, 1u, 1u, 0u, dep, stream,
		candidate_score, candidate_token, tiles, token_out, score_out, rows);
}

static inline SparkGpuError LmHeadLogitsRowsC(uint32_t dep, uint32_t rows, uint32_t vocabulary, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, float *logits,
	uint32_t hidden, uint32_t logit_stride)
{
	return NormSkl2_head_logits_rows_pdl_bf16((vocabulary + 127u) / 128u, rows, 1u, 0u, dep, stream,
		normed_bf16, head_weight_bf16, logits, rows, hidden, vocabulary, logit_stride);
}

static inline SparkGpuError LmHeadSoftmaxC(uint32_t dep, uint32_t rows, SparkGpuStream stream,
	float *logits, uint32_t vocabulary, float temperature)
{
	return NormSkl2_head_softmax_pdl_f32(rows, 1u, 1u, 0u, dep, stream, logits, rows, vocabulary, temperature);
}

#ifdef __cplusplus
template<bool Dependent = true>
static inline SparkGpuError LmHeadCandidate(uint32_t tiles, uint32_t rows, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, const uint32_t *token_ids,
	float *candidate_score, uint32_t *candidate_token, uint32_t hidden, uint32_t vocabulary)
{
	return LmHeadCandidateC(Dependent ? 1u : 0u, tiles, rows, stream, normed_bf16, head_weight_bf16, token_ids, candidate_score, candidate_token, hidden, vocabulary);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadCommit(uint32_t rows, SparkGpuStream stream,
	const float *candidate_score, const uint32_t *candidate_token, uint32_t tiles,
	uint32_t *token_out, float *score_out)
{
	return LmHeadCommitC(Dependent ? 1u : 0u, rows, stream, candidate_score, candidate_token, tiles, token_out, score_out);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadLogitsRows(uint32_t rows, uint32_t vocabulary, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, float *logits,
	uint32_t hidden, uint32_t logit_stride)
{
	return LmHeadLogitsRowsC(Dependent ? 1u : 0u, rows, vocabulary, stream, normed_bf16, head_weight_bf16, logits, hidden, logit_stride);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadSoftmax(uint32_t rows, SparkGpuStream stream,
	float *logits, uint32_t vocabulary, float temperature)
{
	return LmHeadSoftmaxC(Dependent ? 1u : 0u, rows, stream, logits, vocabulary, temperature);
}
#endif
#endif
