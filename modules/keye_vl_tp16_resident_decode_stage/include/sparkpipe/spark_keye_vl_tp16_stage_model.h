#pragma once

#include "sparkpipe/spark_keye_vl_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef KEYE_VL_TP_DEGREE
#error "KEYE_VL_TP_DEGREE must name the rank count of this build"
#endif
#define SPARK_KEYE_VL_TP16_STAGE_TP_DEGREE KEYE_VL_TP_DEGREE

const SparkStageRunnerModelInterface *SparkKeyeVlTp16StageModel(void);

#ifdef __cplusplus
}
#endif
