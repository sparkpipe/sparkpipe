#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#define SPARK_INKLING2_MINI_STAGE_KV_HEADS 8u
#define SPARK_INKLING2_MINI_STAGE_HEAD_DIM 128u
#define SPARK_INKLING2_MINI_STAGE_SLOT_BYTES (SPARK_INKLING2_MINI_STAGE_KV_HEADS * \
    SPARK_INKLING2_MINI_STAGE_HEAD_DIM * \
    4u)

const SparkStageRunnerModelInterface *SparkInkling2MiniStageModel(void);
