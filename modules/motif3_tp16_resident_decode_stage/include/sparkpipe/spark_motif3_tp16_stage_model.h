#pragma once

#include "sparkpipe/spark_motif_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifndef MOTIF3_TP_DEGREE
#error "MOTIF3_TP_DEGREE must name the rank count of this build"
#endif

const SparkStageRunnerModelInterface *SparkMotif3Tp16StageModel(void);
