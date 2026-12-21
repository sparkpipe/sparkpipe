#ifndef SPARKPIPE_KEYE_VL_DEVICE_STAGE_H
#define SPARKPIPE_KEYE_VL_DEVICE_STAGE_H

#include <stdint.h>

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkKeyeVl671bDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkDeepSeekProverV2_671bDeviceStageModelAt(uint32_t tp_degree);

#ifdef __cplusplus
}
#endif

#endif
