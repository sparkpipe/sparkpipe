#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkInkling2SmallDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkInkling2MiniDeviceStageModelAt(uint32_t tp_degree);

#ifdef __cplusplus
}
#endif
