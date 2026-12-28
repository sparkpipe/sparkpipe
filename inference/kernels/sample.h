#pragma once

#include "inference/kernels/head_skl2.h"
#include "include/sparkpipe/spark_sampling.h"
#include <stdint.h>

typedef struct LmSampleVocab
{
	const float *logits;
	uint64_t shard_stride;
	uint32_t row_stride;
	uint32_t shard_tokens;
	uint32_t vocabulary;
} LmSampleVocab;

typedef struct LmSampleRows
{
	const SparkRowSampling *rules;
	const uint32_t *positions;
	const uint32_t *source_rows;
	const uint32_t *greedy_tokens;
	const uint32_t *logprob_rows;
	uint32_t *token_out;
	float *logit_out;
	SparkSamplingLogprob *logprobs_out;
	uint32_t rows;
} LmSampleRows;

static inline SparkGpuError LmSampleRowsLaunchPtr(
	const LmSampleVocab *vocab,
	const LmSampleRows *rows,
	uint32_t threads,
	SparkGpuStream stream)
{
	if (threads == 1u) {
		return HeadSkl2_sample_rows_pdl_1(
			rows->rows, 1u, 1u, 0u, 1u, stream,
			vocab->logits, vocab->shard_stride, vocab->row_stride,
			vocab->shard_tokens, vocab->vocabulary,
			rows->rules, rows->positions, rows->source_rows,
			rows->greedy_tokens, rows->logprob_rows,
			rows->token_out, rows->logit_out, rows->logprobs_out, rows->rows);
	}
	return HeadSkl2_sample_rows_pdl_256(
		rows->rows, 1u, 1u, 0u, 1u, stream,
		vocab->logits, vocab->shard_stride, vocab->row_stride,
		vocab->shard_tokens, vocab->vocabulary,
		rows->rules, rows->positions, rows->source_rows,
		rows->greedy_tokens, rows->logprob_rows,
		rows->token_out, rows->logit_out, rows->logprobs_out, rows->rows);
}
