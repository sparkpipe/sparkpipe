#pragma once

#include <stdint.h>

#include "inference/kernels/norm.h"
#include "inference/kernels/norm_skl2.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

typedef struct LmHeadCandReq
{
	const uint16_t *normed_bf16, *head_weight_bf16;
	const uint32_t *token_ids;
	float *candidate_score;
	uint32_t *candidate_token;
	uint32_t dep, tiles, rows, hidden, vocabulary;
} LmHeadCandReq;

typedef struct LmHeadCommitReq
{
	const float *candidate_score;
	const uint32_t *candidate_token;
	uint32_t *token_out;
	float *score_out;
	uint32_t dep, rows, tiles;
} LmHeadCommitReq;

typedef struct LmHeadLogitsReq
{
	const uint16_t *normed_bf16, *head_weight_bf16;
	float *logits, temperature;
	uint32_t dep, rows, vocabulary, hidden, logit_stride;
} LmHeadLogitsReq;

static inline SparkGpuError LmHeadCandRun(const LmHeadCandReq *r, SparkGpuStream stream)
{
	return NormSkl2_head_candidate_256_1024_pdl_bf16(
		r->tiles, r->rows, 1u, 0u, r->dep, stream,
		r->normed_bf16, r->head_weight_bf16, r->token_ids,
		r->candidate_score, r->candidate_token, r->rows, r->hidden, r->vocabulary);
}

static inline SparkGpuError LmHeadCommitRun(const LmHeadCommitReq *r, SparkGpuStream stream)
{
	return NormSkl2_head_commit_argmax_pdl_f32(
		r->rows, 1u, 1u, 0u, r->dep, stream,
		r->candidate_score, r->candidate_token, r->tiles, r->token_out, r->score_out, r->rows);
}

static inline SparkGpuError LmHeadLogitsRun(const LmHeadLogitsReq *r, SparkGpuStream stream)
{
	return NormSkl2_head_logits_rows_pdl_bf16(
		(r->vocabulary + 127u) / 128u, r->rows, 1u, 0u, r->dep, stream,
		r->normed_bf16, r->head_weight_bf16, r->logits, r->rows, r->hidden, r->vocabulary, r->logit_stride);
}

static inline SparkGpuError LmHeadSoftmaxRun(const LmHeadLogitsReq *r, SparkGpuStream stream)
{
	return NormSkl2_head_softmax_pdl_f32(
		r->rows, 1u, 1u, 0u, r->dep, stream, r->logits, r->rows, r->vocabulary, r->temperature);
}

#define LmHeadCandidateC(dep, tls, rws, sm, nbf, wbf, tids, csc, ctk, hid, voc) \
	LmHeadCandRun(&(const LmHeadCandReq){ \
		(nbf), (wbf), (tids), (csc), (ctk), (dep), (tls), (rws), (hid), (voc) }, (sm))

#define LmHeadCommitC(dep, rws, sm, csc, ctk, tls, tout, sout) \
	LmHeadCommitRun(&(const LmHeadCommitReq){ \
		(csc), (ctk), (tout), (sout), (dep), (rws), (tls) }, (sm))

#define LmHeadLogitsRowsC(dep, rws, voc, sm, nbf, wbf, lg, hid, lstr) \
	LmHeadLogitsRun(&(const LmHeadLogitsReq){ \
		(nbf), (wbf), (lg), 1.0f, (dep), (rws), (voc), (hid), (lstr) }, (sm))

#define LmHeadSoftmaxC(dep, rws, sm, lg, voc, temp) \
	LmHeadSoftmaxRun(&(const LmHeadLogitsReq){ \
		0, 0, (lg), (temp), (dep), (rws), (voc), 0u, 0u }, (sm))
