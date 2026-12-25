#ifndef SPARKPIPE_SPARK_QWEN38_DEVICE_STAGE_H
#define SPARKPIPE_SPARK_QWEN38_DEVICE_STAGE_H

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

const SparkStageRunnerModelInterface *SparkQwen38_27bDeviceStageModel(void);
const SparkStageRunnerModelInterface *SparkQwen38_27bDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkDaisyrose27bDeviceStageModel(void);
const SparkStageRunnerModelInterface *SparkDaisyrose27bDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkMimo26DistillQwen9bDeviceStageModel(void);
const SparkStageRunnerModelInterface *SparkMimo26DistillQwen9bDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkQwen38FlashDeviceStageModel(void);
const SparkStageRunnerModelInterface *SparkQwen38FlashDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkQwen4_35bDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkQwen38MaxDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkInternS2_397bDeviceStageModelAt(uint32_t tp_degree);
const SparkStageRunnerModelInterface *SparkQwen35_4bDeviceStageModel(void);
const SparkStageRunnerModelInterface *SparkQwen35_2bDeviceStageModel(void);

#ifdef __cplusplus
}
#endif

#endif
