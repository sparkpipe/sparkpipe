#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkRaon1MiniDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkRaon1NanoDeviceStageModelAt(uint32_t tp_degree);

#ifdef __cplusplus
}
#endif
