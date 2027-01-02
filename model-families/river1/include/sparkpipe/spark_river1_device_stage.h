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

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkRiverDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkRiverDeviceStageModel(void);

#ifdef __cplusplus
}
#endif
