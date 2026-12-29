#pragma once

#include "sparkpipe/spark_glm5_next_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#define SPARK_GLM53_FLASH_TP16_STAGE_INDEX_SLOT_BYTES (SPARK_GLM5_NEXT_MODEL_INDEX_PACKED_TOKEN_DIMENSION * 2u)

const SparkStageRunnerModelInterface *SparkGlm53FlashModel(void);
#define SparkGlm53FlashTp16StageModel SparkGlm53FlashModel
