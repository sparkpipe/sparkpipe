#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#define SPARK_QWEN4_35B_STAGE_KV_HEADS 2u
#define SPARK_QWEN4_35B_STAGE_HEAD_DIM 256u
#define SPARK_QWEN4_35B_STAGE_KV_SLOT_BYTES (SPARK_QWEN4_35B_STAGE_KV_HEADS * SPARK_QWEN4_35B_STAGE_HEAD_DIM * 4u)

const SparkStageRunnerModelInterface *SparkQwen4_35bStageModel(void);
