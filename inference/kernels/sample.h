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

#if !defined(LM_HOST_CUDA_PRELUDE)
static inline SparkGpuError LmSampleRowsLaunchPtr(const LmSampleVocab *vocab, const LmSampleRows *rows, uint32_t threads, SparkGpuStream stream)
{
	const uint32_t single = threads == 1u ? 1u : 0u;
	return HEAD_SKL2_LAUNCH(1u, single != 0u ? HEADSKL2_sample_rows_pdl_1 : HEADSKL2_sample_rows_pdl_256,
		rows->rows, 1u, single != 0u ? 32u : 256u, 0u, stream,
		SG_P(vocab->logits), SG_U64(vocab->shard_stride), SG_U32(vocab->row_stride), SG_U32(vocab->shard_tokens), SG_U32(vocab->vocabulary),
		SG_P(rows->rules), SG_P(rows->positions), SG_P(rows->source_rows), SG_P(rows->greedy_tokens),
		SG_P(rows->logprob_rows), SG_P(rows->token_out), SG_P(rows->logit_out), SG_P(rows->logprobs_out), SG_U32(rows->rows));
}
#ifdef __cplusplus
static inline SparkGpuError LmSampleRowsLaunch(const LmSampleVocab &vocab, const LmSampleRows &rows, uint32_t threads, SparkGpuStream stream)
{
	return LmSampleRowsLaunchPtr(&vocab, &rows, threads, stream);
}
#endif
#endif
