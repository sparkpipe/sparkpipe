#pragma once

#include <stdint.h>

#include "inference/kernels/norm.cuh"
#include "inference/kernels/norm_skl2.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

template<bool Dependent = true>
static inline SparkGpuError LmHeadCandidate(uint32_t tiles, uint32_t rows, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, const uint32_t *token_ids,
	float *candidate_score, uint32_t *candidate_token, uint32_t hidden, uint32_t vocabulary)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_head_candidate_256_1024_pdl_bf16, dim3(tiles, rows, 1u), 256u, 0u, stream,
		normed_bf16, head_weight_bf16, token_ids, candidate_score, candidate_token, rows, hidden, vocabulary);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadCommit(uint32_t rows, SparkGpuStream stream,
	const float *candidate_score, const uint32_t *candidate_token, uint32_t tiles,
	uint32_t *token_out, float *score_out)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_head_commit_argmax_pdl_f32, dim3(rows, 1u, 1u), 256u, 0u, stream,
		candidate_score, candidate_token, tiles, token_out, score_out, rows);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadLogitsRows(uint32_t rows, uint32_t vocabulary, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, float *logits,
	uint32_t hidden, uint32_t logit_stride)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_head_logits_rows_pdl_bf16,
		dim3((vocabulary + 127u) / 128u, rows, 1u), 256u, 0u, stream,
		normed_bf16, head_weight_bf16, logits, rows, hidden, vocabulary, logit_stride);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadSoftmax(uint32_t rows, SparkGpuStream stream,
	float *logits, uint32_t vocabulary, float temperature)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_head_softmax_pdl_f32, dim3(rows, 1u, 1u), 256u, 0u, stream,
		logits, rows, vocabulary, temperature);
}
