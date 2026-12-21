#pragma once

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkDsv41FlashDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkDeepSeekV4ProDeviceStageModelAt(uint32_t tp_degree);

#ifdef __cplusplus
}
#endif
