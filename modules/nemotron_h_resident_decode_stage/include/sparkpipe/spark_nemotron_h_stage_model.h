#ifndef SPARKPIPE_SPARK_NEMOTRON_H_STAGE_MODEL_H
#define SPARKPIPE_SPARK_NEMOTRON_H_STAGE_MODEL_H

#include <stdint.h>

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#if !defined(NEMOTRON_H_TP_DEGREE)
#error "NEMOTRON_H_TP_DEGREE must name the rank count of this build: 16, 8, 4 or 1"
#endif

#define SPARK_NEMOTRON_H_STAGE_TP_DEGREE NEMOTRON_H_TP_DEGREE
#define SPARK_NEMOTRON_H_STAGE_DEFAULT_HIDDEN 4096u
#define SPARK_NEMOTRON_H_STAGE_DEFAULT_LAYERS 88u
#define SPARK_NEMOTRON_H_STAGE_DEFAULT_ATTN_LAYERS 8u
#define SPARK_NEMOTRON_H_STAGE_DEFAULT_VOCAB 131072u
#define SPARK_NEMOTRON_H_STAGE_DEFAULT_KV_HEADS 2u
#define SPARK_NEMOTRON_H_STAGE_LOCAL_KV_HEADS (SPARK_NEMOTRON_H_STAGE_TP_DEGREE <= 2u ? \
    (SPARK_NEMOTRON_H_STAGE_DEFAULT_KV_HEADS / SPARK_NEMOTRON_H_STAGE_TP_DEGREE) : 1u)
#define SPARK_NEMOTRON_H_STAGE_HEAD_DIM 128u
#define SPARK_NEMOTRON_H_STAGE_PAGE_SLOTS 64u
#define SPARK_NEMOTRON_H_STAGE_SLOT_BYTES (SPARK_NEMOTRON_H_STAGE_LOCAL_KV_HEADS * SPARK_NEMOTRON_H_STAGE_HEAD_DIM * \
    2u * 2u)
#define SPARK_NEMOTRON_H_STAGE_MAX_MTP_LAYERS 8u

typedef struct SparkNemotronHMtpDraftRequest {
	uint32_t sequence_slot;
	uint32_t anchor_position;
	uint32_t anchor_token;
	uint32_t draft_count;
	uint32_t multiprocessors;
	const uint16_t *anchor_hidden_bf16;
} SparkNemotronHMtpDraftRequest;

typedef struct SparkNemotronHMtpDraftResult {
	uint64_t next_position;
	uint32_t drafted_count;
	uint32_t draft_tokens[SPARK_NEMOTRON_H_STAGE_MAX_MTP_LAYERS];
	float draft_scores[SPARK_NEMOTRON_H_STAGE_MAX_MTP_LAYERS];
} SparkNemotronHMtpDraftResult;

typedef struct SparkNemotronHMtpVerifyRequest {
	uint32_t sequence_slot;
	uint32_t anchor_position;
	uint32_t draft_count;
	uint32_t target_count;
	const uint32_t *draft_tokens;
	const uint32_t *target_tokens;
} SparkNemotronHMtpVerifyRequest;

typedef struct SparkNemotronHMtpVerifyResult {
	uint64_t next_position;
	uint32_t accepted_count;
	uint32_t bonus_token;
	uint8_t all_accepted;
} SparkNemotronHMtpVerifyResult;

const SparkStageRunnerModelInterface *SparkNemotronHStageModel(void);
SparkStatus SparkNemotronHMtpDraft(
	void *model,
	const SparkNemotronHMtpDraftRequest *request,
	SparkNemotronHMtpDraftResult *result,
	void *queue);
SparkStatus SparkNemotronHMtpVerify(
	void *model,
	const SparkNemotronHMtpVerifyRequest *request,
	SparkNemotronHMtpVerifyResult *result);
SparkStatus SparkNemotronHMtpReset(void *model, uint32_t sequence_slot, void *queue);

#ifdef __cplusplus
}
#endif

#endif
