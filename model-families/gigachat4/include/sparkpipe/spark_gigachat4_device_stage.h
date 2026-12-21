#ifndef SPARKPIPE_SPARK_GIGACHAT4_DEVICE_STAGE_H
#define SPARKPIPE_SPARK_GIGACHAT4_DEVICE_STAGE_H

#include <stdint.h>

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkGigaChat4_708bDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkGigaChat4_37bDeviceStageModelAt(uint32_t tp_degree);

#ifdef __cplusplus
}
#endif

#endif
