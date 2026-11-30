#ifndef SPARKPIPE_SPARK_INKLING2_MINI_STAGE_MODEL_H
#define SPARKPIPE_SPARK_INKLING2_MINI_STAGE_MODEL_H

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef SPARK_INKLING2_MINI_STAGE_TP_DEGREE
#define SPARK_INKLING2_MINI_STAGE_TP_DEGREE 1u
#endif
#define SPARK_INKLING2_MINI_STAGE_PAGE_SLOTS 64u
#define SPARK_INKLING2_MINI_STAGE_HIDDEN 2304u
#define SPARK_INKLING2_MINI_STAGE_LAYERS 24u
#define SPARK_INKLING2_MINI_STAGE_LOGICAL_LAYERS 48u
#define SPARK_INKLING2_MINI_STAGE_KV_HEADS 8u
#define SPARK_INKLING2_MINI_STAGE_HEAD_DIM 128u
#define SPARK_INKLING2_MINI_STAGE_SLOT_BYTES (SPARK_INKLING2_MINI_STAGE_KV_HEADS * SPARK_INKLING2_MINI_STAGE_HEAD_DIM * 2u * 2u)

const SparkStageRunnerModelInterface *SparkInkling2MiniStageModel(void);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
template<uint32_t TP>
struct Inkling2MiniGeometry
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_INKLING2_MINI_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_INKLING2_MINI_STAGE_LAYERS;
	static constexpr uint32_t kLoopStart = 6u;
	static constexpr uint32_t kLoopEnd = 18u;
	static constexpr uint32_t kLoopPasses = 3u;
	static constexpr uint32_t kLoopLayers = kLoopEnd - kLoopStart;
	static constexpr uint32_t kLogicalLayers = kLayers + (kLoopPasses - 1u) * kLoopLayers;
	static constexpr uint32_t kVocab = 201024u;
	static constexpr uint32_t kUnpaddedVocab = 200058u;
	static constexpr uint32_t kPeriod = 6u;
	static constexpr uint32_t kMaxBlocks = 4u;
	static constexpr uint32_t kHeads = 24u;
	static constexpr uint32_t kKvHeads = SPARK_INKLING2_MINI_STAGE_KV_HEADS;
	static constexpr uint32_t kHeadDim = SPARK_INKLING2_MINI_STAGE_HEAD_DIM;
	static constexpr uint32_t kQWidth = kHeads * kHeadDim;
	static constexpr uint32_t kKvWidth = kKvHeads * kHeadDim;
	static constexpr uint32_t kDRel = 16u;
	static constexpr uint32_t kRWidth = kHeads * kDRel;
	static constexpr uint32_t kRelExtent = 1024u;
	static constexpr uint32_t kSlidingWindow = 1024u;
	static constexpr uint32_t kSconvKernel = 4u;
	static constexpr uint32_t kSconvState = kSconvKernel - 1u;
	static constexpr uint32_t kExperts = 128u;
	static constexpr uint32_t kLocalExperts = kExperts / TP;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kInter = 1152u;
	static constexpr uint32_t kGateRank = 64u;
	static constexpr uint32_t kPageSlots = SPARK_INKLING2_MINI_STAGE_PAGE_SLOTS;
	static constexpr float kEpsilon = 1.0e-6f;
	static constexpr float kQkClip = 20.0f;
	static constexpr float kRelClip = 5.0f;
	static constexpr float kLogAlpha = 0.1f;
	static constexpr float kLogNFloor = 8192.0f;
	static constexpr float kRouteScale = 8.0f;
	static constexpr float kGateCap = 4.0f;
	static constexpr float kUpCap = 25.0f;
	static constexpr float kLogitSoftcap = 30.0f;

	static constexpr bool IsFull(uint32_t layer) { return (layer % kPeriod) == 5u; }
	static const char *Tag(void) { return "sparkpipe_inkling2_mini"; }
	static const char *Name(void) { return "inkling2-mini"; }
	static const char *ReportTag(void) { return "INKLING2_MINI-STATE"; }
};
#endif

#endif
