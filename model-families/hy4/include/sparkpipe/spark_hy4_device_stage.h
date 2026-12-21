#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkHy4DeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkHy4FlashDeviceStageModelAt(uint32_t tp_degree);

#ifdef __cplusplus
}
#endif
