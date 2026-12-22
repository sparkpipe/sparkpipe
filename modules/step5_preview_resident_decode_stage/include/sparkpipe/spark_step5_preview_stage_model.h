#ifndef SPARKPIPE_SPARK_STEP5_PREVIEW_STAGE_MODEL_H
#define SPARKPIPE_SPARK_STEP5_PREVIEW_STAGE_MODEL_H

#include <stdint.h>

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#if !defined(STEP5_PREVIEW_TP_DEGREE)
#error "STEP5_PREVIEW_TP_DEGREE must name the rank count of this build: 16, 8, 4 or 1"
#endif

#define SPARK_STEP5_PREVIEW_STAGE_TP_DEGREE STEP5_PREVIEW_TP_DEGREE
#define SPARK_STEP5_PREVIEW_STAGE_HIDDEN 4096u
#define SPARK_STEP5_PREVIEW_STAGE_LAYERS 92u
#define SPARK_STEP5_PREVIEW_STAGE_MTP_LAYERS 3u
#define SPARK_STEP5_PREVIEW_STAGE_VOCAB 128896u
#define SPARK_STEP5_PREVIEW_STAGE_HEADS 64u
#define SPARK_STEP5_PREVIEW_STAGE_KV_HEADS 4u
#define SPARK_STEP5_PREVIEW_STAGE_LOCAL_KV_HEADS (SPARK_STEP5_PREVIEW_STAGE_TP_DEGREE <= 4u ? \
    (SPARK_STEP5_PREVIEW_STAGE_KV_HEADS / SPARK_STEP5_PREVIEW_STAGE_TP_DEGREE) : 1u)
#define SPARK_STEP5_PREVIEW_STAGE_HEAD_DIM 192u
#define SPARK_STEP5_PREVIEW_STAGE_PAGE_SLOTS 64u
#define SPARK_STEP5_PREVIEW_STAGE_SLIDING_WINDOW 512u
#define SPARK_STEP5_PREVIEW_STAGE_SLOT_BYTES (SPARK_STEP5_PREVIEW_STAGE_LOCAL_KV_HEADS * \
    SPARK_STEP5_PREVIEW_STAGE_HEAD_DIM * 2u * 2u)

typedef struct SparkStep5MtpDraftRequest {
	uint32_t sequence_slot;
	uint32_t anchor_position;
	uint32_t anchor_token;
	uint32_t draft_count;
	uint32_t multiprocessors;
	const float *anchor_hidden_f32;
} SparkStep5MtpDraftRequest;

typedef struct SparkStep5MtpDraftResult {
	uint32_t drafted_count;
	uint32_t draft_tokens[SPARK_STEP5_PREVIEW_STAGE_MTP_LAYERS];
	float draft_scores[SPARK_STEP5_PREVIEW_STAGE_MTP_LAYERS];
} SparkStep5MtpDraftResult;

typedef struct SparkStep5MtpVerifyResult {
	uint32_t accepted_count;
	uint32_t bonus_token;
	uint32_t next_position;
} SparkStep5MtpVerifyResult;

const SparkStageRunnerModelInterface *SparkStep5PreviewStageModel(void);
SparkStatus SparkStep5PreviewMtpDraft(void *model, const SparkStep5MtpDraftRequest *request,
    SparkStep5MtpDraftResult *result, void *queue);
SparkStatus SparkStep5PreviewMtpVerify(void *model, uint32_t sequence_slot, uint32_t anchor_position,
    const uint32_t *draft_tokens,
	const uint32_t *target_tokens, uint32_t draft_count, SparkStep5MtpVerifyResult *result);
SparkStatus SparkStep5PreviewMtpReset(void *model, uint32_t sequence_slot, void *queue);

#ifdef __cplusplus
}
#endif

#endif
