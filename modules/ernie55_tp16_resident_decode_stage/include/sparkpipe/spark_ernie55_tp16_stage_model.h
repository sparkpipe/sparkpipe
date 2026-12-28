#pragma once

#include "sparkpipe/spark_ernie55_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifndef ERNIE55_FLASH_TP_DEGREE
#error "ERNIE55_FLASH_TP_DEGREE must name the rank count of this build"
#endif

const SparkStageRunnerModelInterface *SparkErnie55Tp16StageModel(void);
