#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_SPECULATION_FRAME_MATCH_CLASSES 6u
#define SPARK_SPECULATION_FRAME_MODEL_CLASSES 2u
#define SPARK_SPECULATION_FRAME_CLASSES (2u * SPARK_SPECULATION_FRAME_MATCH_CLASSES + \
    SPARK_SPECULATION_FRAME_MODEL_CLASSES)
#define SPARK_SPECULATION_FRAME_DEPTH_BUCKETS 9u
#define SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS 16u
#define SPARK_SPECULATION_FRAME_ROW_BUCKETS 22u
#define SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS 9u
#define SPARK_SPECULATION_FRAME_MAX_DRAFTS 255u
#define SPARK_SPECULATION_FRAME_PROBE_DRAFTS 16u
#define SPARK_SPECULATION_FRAME_GROWTH 4u
#define SPARK_SPECULATION_FRAME_HAZARD_PRIOR 0.2f
#define SPARK_SPECULATION_FRAME_REQUEST_WEIGHT 8.0f
#define SPARK_SPECULATION_FRAME_ENGINE_DECAY 0.995f
#define SPARK_SPECULATION_FRAME_REQUEST_DECAY 0.98f
#define SPARK_SPECULATION_FRAME_COST_WEIGHT 0.125f
#define SPARK_SPECULATION_FRAME_MARGIN 1.05f
#define SPARK_SPECULATION_FRAME_BATCH_LANES 64u
#define SPARK_SPECULATION_FRAME_STALE_FRAMES 64u

typedef struct SparkSpeculationHazard {
	float risk[SPARK_SPECULATION_FRAME_DEPTH_BUCKETS];
	float events[SPARK_SPECULATION_FRAME_DEPTH_BUCKETS];
	uint32_t frames;
} SparkSpeculationHazard;

typedef struct SparkSpeculationCost {
	float ns;
	float rows;
	float samples;
	uint64_t seen;
} SparkSpeculationCost;

typedef struct SparkSpeculationFrameModel {
	SparkSpeculationHazard classes[SPARK_SPECULATION_FRAME_CLASSES];
	SparkSpeculationCost frame[SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS][SPARK_SPECULATION_FRAME_ROW_BUCKETS];
	SparkSpeculationCost token[SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS];
	SparkSpeculationCost single[SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS];
	SparkSpeculationCost batch_step[SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS][SPARK_SPECULATION_FRAME_BATCH_LANES];
	SparkSpeculationCost batch_frame[SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS][SPARK_SPECULATION_FRAME_ROW_BUCKETS];
	uint64_t observed[SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS];
	uint64_t batch_observed[SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS];
	uint32_t batch_lanes[SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS];
} SparkSpeculationFrameModel;

typedef struct SparkSpeculationFrameRequest {
	uint32_t feasible;
	uint32_t minimum;
	uint32_t context;
	uint32_t match_length;
	uint32_t sampled;
	uint32_t lanes;
	uint32_t base_rows;
	uint32_t proven_drafts;
	float base_tokens;
	float cost_cap_ns;
} SparkSpeculationFrameRequest;

typedef struct SparkSpeculationFrameChoice {
	uint32_t drafts;
	uint32_t probe;
	float expected_tokens;
	float frame_ns;
	float chain_token_ns;
} SparkSpeculationFrameChoice;

uint32_t SparkSpeculationFrameClass(uint32_t match_length, uint32_t sampled);
uint32_t SparkSpeculationFrameModelClass(uint32_t sampled);
uint32_t SparkSpeculationClassIsModel(uint32_t frame_class);
#define SparkSpeculationFrameClassIsModel SparkSpeculationClassIsModel
float SparkSpeculationFrameReach(float previous, float path, float observed, float predicted, float prior);
uint32_t SparkSpeculationFrameDepthBucket(uint32_t draft_index);
uint32_t SparkSpeculationFrameRowBucket(uint32_t rows);
uint32_t SparkSpeculationRowBucketMax(uint32_t bucket);
#define SparkSpeculationFrameRowBucketLimit SparkSpeculationRowBucketMax
uint32_t SparkSpeculationFrameContextBucket(uint32_t context);
void SparkSpeculationHazardObserve(SparkSpeculationHazard *hazard, uint32_t drafts, uint32_t accepted, float decay);
void SparkSpeculationHazardDecay(SparkSpeculationHazard *hazard, float decay);
void SparkSpeculationHazardObserveNode(SparkSpeculationHazard *hazard, uint32_t depth, uint32_t rejected);
float SparkSpeculationHazardAt(
    const SparkSpeculationHazard *engine, const SparkSpeculationHazard *request, uint32_t bucket);
float SparkSpeculationFrameExpected(
    const SparkSpeculationHazard *engine, const SparkSpeculationHazard *request, uint32_t drafts);
void SparkSpeculationFrameObserveFrame(
    SparkSpeculationFrameModel *model, uint32_t rows, uint32_t context, uint64_t ns);
void SparkSpeculationFrameObserveChain(
    SparkSpeculationFrameModel *model, uint32_t steps, uint32_t context, uint64_t ns);
float SparkSpeculationFrameCost(const SparkSpeculationFrameModel *model, uint32_t rows, uint32_t context);
float SparkSpeculationFrameTokenCost(const SparkSpeculationFrameModel *model, uint32_t context);
float SparkSpeculationFrameSingleCost(const SparkSpeculationFrameModel *model, uint32_t context);
void SparkSpeculationObserveBatchStep(
    SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t steps, uint32_t context, uint64_t ns);
#define SparkSpeculationFrameObserveBatchStep SparkSpeculationObserveBatchStep
void SparkSpeculationObserveBatchFrame(
    SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t rows, uint32_t context, uint64_t ns);
#define SparkSpeculationFrameObserveBatchFrame SparkSpeculationObserveBatchFrame
uint32_t SparkSpeculationFrameBatchObserved(
    const SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t context);
float SparkSpeculationBatchStepCost(
    const SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t context);
#define SparkSpeculationFrameBatchStepCost SparkSpeculationBatchStepCost
float SparkSpeculationFrameBatchSpread(
    const SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t context);
float SparkSpeculationFrameBatchCost(
    const SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t rows, uint32_t context);
float SparkSpeculationFrameScore(float rate, float cost, float plain_ns, uint32_t lanes);
const SparkSpeculationHazard *SparkSpeculationFrameClassHazard(
    const SparkSpeculationFrameModel *model, uint32_t frame_class, uint32_t inherit);
void SparkSpeculationFrameChoose(
    const SparkSpeculationFrameModel *model, const SparkSpeculationHazard *request_hazard,
    const SparkSpeculationFrameRequest *request, SparkSpeculationFrameChoice *choice);

#ifdef __cplusplus
}
#endif
