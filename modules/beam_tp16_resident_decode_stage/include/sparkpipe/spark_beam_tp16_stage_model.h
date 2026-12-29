#pragma once

#include "sparkpipe/spark_beam_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifndef BEAM_TP_DEGREE
#error "BEAM_TP_DEGREE must name the rank count of this build"
#endif

const SparkStageRunnerModelInterface *SparkBeamTp16StageModel(void);
