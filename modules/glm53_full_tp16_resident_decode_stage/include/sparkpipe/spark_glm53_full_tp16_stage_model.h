#pragma once

#include "sparkpipe/spark_glm52_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#define SPARK_GLM53_FULL_TP16_STAGE_LATENT 512u
#define SPARK_GLM53_FULL_TP16_STAGE_ROPE 64u
#define SPARK_GLM53_FULL_TP16_STAGE_INDEX_DIM 128u
#define SPARK_GLM53_FULL_TP16_STAGE_KV_SLOT_BYTES ((SPARK_GLM53_FULL_TP16_STAGE_LATENT + \
    SPARK_GLM53_FULL_TP16_STAGE_ROPE) * 2u)
#define SPARK_GLM53_FULL_TP16_STAGE_INDEX_SLOT_BYTES (SPARK_GLM53_FULL_TP16_STAGE_INDEX_DIM * 2u)

const SparkStageRunnerModelInterface *SparkGlm53FullModel(void);
#define SparkGlm53FullTp16StageModel SparkGlm53FullModel
