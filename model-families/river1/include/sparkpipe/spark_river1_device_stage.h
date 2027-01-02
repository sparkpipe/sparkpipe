#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#define SPARK_RIVER1_NO_DISTILL_CENTAUR 1u
#define SPARK_RIVER1_BOS_TOKEN_ID 128000u
#define SPARK_RIVER1_LAYERS 62u
#define SPARK_RIVER1_HIDDEN 8192u
#define SPARK_RIVER1_VOCAB 128256u
#define SPARK_RIVER1_HEADS 64u
#define SPARK_RIVER1_HEAD_DIM 128u
#define SPARK_RIVER1_WINDOW 2048u
#define SPARK_RIVER1_MLA_LATENT 512u
#define SPARK_RIVER1_STREAMS 4u
#define SPARK_RIVER1_MOE_LATENT 4096u
#define SPARK_RIVER1_EXPERTS 1536u
#define SPARK_RIVER1_TOP_K 16u
#define SPARK_RIVER1_ENGRAM_L0 1u
#define SPARK_RIVER1_ENGRAM_L1 30u
#define SPARK_RIVER1_NVFP4_END_LAYER 50u
#define SPARK_RIVER1_PACK_COMPACT_2TB 0u
#define SPARK_RIVER1_PACK_FULL_5TB 1u

typedef struct SparkRiver1PackPlan
{
	uint32_t variant, tp_degree, local_experts, no_distill_centaur;
	uint32_t nvfp4_end_layer, engram_l0, engram_l1;
	uint64_t per_rank_bytes, total_bytes, stream_chunk_bytes;
} SparkRiver1PackPlan;

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkRiverDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkRiverDeviceStageModel(void);
uint32_t SparkRiverPackPlan(
	uint32_t variant, uint32_t tp_degree, uint32_t no_distill_centaur, SparkRiver1PackPlan *out);

#ifdef __cplusplus
}
#endif
