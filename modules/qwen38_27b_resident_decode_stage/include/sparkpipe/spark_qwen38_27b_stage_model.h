#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#define SPARK_QWEN38_27B_STAGE_VERIFY_ROWS 256u
#define SPARK_QWEN38_27B_STAGE_KV_HEADS 4u
#define SPARK_QWEN38_27B_STAGE_HEAD_DIM 256u
#define SPARK_QWEN38_27B_STAGE_KV_SLOT_BYTES (SPARK_QWEN38_27B_STAGE_KV_HEADS * SPARK_QWEN38_27B_STAGE_HEAD_DIM * 4u)
#define SPARK_QWEN38_27B_STAGE_HIDDEN 5120u

const SparkStageRunnerModelInterface *SparkQwen38_27bStageModel(void);
