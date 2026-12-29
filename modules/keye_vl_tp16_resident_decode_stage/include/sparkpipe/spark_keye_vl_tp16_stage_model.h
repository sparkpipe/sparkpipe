#pragma once

#include "sparkpipe/spark_keye_vl_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifndef KEYE_VL_TP_DEGREE
#error "KEYE_VL_TP_DEGREE must name the rank count of this build"
#endif

const SparkStageRunnerModelInterface *SparkKeyeVlTp16StageModel(void);
