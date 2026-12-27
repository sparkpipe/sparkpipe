#ifndef SPARKPIPE_SPARK_LING_DEVICE_STAGE_H
#define SPARKPIPE_SPARK_LING_DEVICE_STAGE_H

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkLing3FlashDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkLing3FinDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkLing31FlashDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkLing32FlashDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkLing33FlashDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkLingSante31FlashDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkLing32AirDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkLingSante31AirVlDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkSolarOpen2DeviceStageModelAt(uint32_t tp_degree);

#ifdef __cplusplus
}
#endif

#endif
