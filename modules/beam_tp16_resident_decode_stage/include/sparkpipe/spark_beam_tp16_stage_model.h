#ifndef SPARKPIPE_SPARK_BEAM_TP16_STAGE_MODEL_H
#define SPARKPIPE_SPARK_BEAM_TP16_STAGE_MODEL_H

#include "sparkpipe/spark_beam_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef BEAM_TP_DEGREE
#error "BEAM_TP_DEGREE must name the rank count of this build"
#endif
#define SPARK_BEAM_TP16_STAGE_TP_DEGREE BEAM_TP_DEGREE

const SparkStageRunnerModelInterface *SparkBeamTp16StageModel(void);

#ifdef __cplusplus
}
#endif

#endif
