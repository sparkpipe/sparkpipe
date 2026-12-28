#pragma once

#include "sparkpipe/spark_mistral4_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifndef MISTRAL4_1T_TP_DEGREE
#error "MISTRAL4_1T_TP_DEGREE must name the rank count of this build"
#endif

const SparkStageRunnerModelInterface *SparkMistral4Tp16StageModel(void);
