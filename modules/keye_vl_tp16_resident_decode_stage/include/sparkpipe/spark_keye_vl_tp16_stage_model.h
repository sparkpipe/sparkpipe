#pragma once

#include "sparkpipe/spark_keye_vl_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_KEYE_VL_TP16_STAGE_TP_DEGREE 16u

const SparkStageRunnerModelInterface *SparkKeyeVlTp16StageModel(void);

#ifdef __cplusplus
}
#endif
