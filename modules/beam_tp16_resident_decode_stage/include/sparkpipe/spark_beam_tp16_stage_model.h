#ifndef SPARKPIPE_SPARK_BEAM_TP16_STAGE_MODEL_H
#define SPARKPIPE_SPARK_BEAM_TP16_STAGE_MODEL_H

#include "sparkpipe/spark_beam_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_BEAM_TP16_STAGE_TP_DEGREE 16u

const SparkStageRunnerModelInterface *SparkBeamTp16StageModel(void);

#ifdef __cplusplus
}
#endif

#endif
