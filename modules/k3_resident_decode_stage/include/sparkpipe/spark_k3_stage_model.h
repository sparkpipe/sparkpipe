#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#define SPARK_K3_RESIDUAL_BANK_BYTES_PER_ROW (9u * 7168u * 2u)
#define SPARK_K3_SERVING_VERIFY_ROWS 256u

const SparkStageRunnerModelInterface *SparkK3StageModel(void);
