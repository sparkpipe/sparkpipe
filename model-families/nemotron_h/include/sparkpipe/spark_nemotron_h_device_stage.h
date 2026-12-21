#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkNemotron35SuperVlDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkNemotron3NanoOmniDeviceStageModelAt(uint32_t tp_degree);

#ifdef __cplusplus
}
#endif
