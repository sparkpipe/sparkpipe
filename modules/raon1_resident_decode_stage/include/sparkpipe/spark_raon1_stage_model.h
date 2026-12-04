#ifndef SPARKPIPE_SPARK_RAON1_STAGE_MODEL_H
#define SPARKPIPE_SPARK_RAON1_STAGE_MODEL_H

#include <stdint.h>

#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#if !defined(RAON1_TP_DEGREE)
#error "RAON1_TP_DEGREE must name the rank count of this build: 16, 8, 4, 2 or 1"
#endif

#define SPARK_RAON1_STAGE_TP_DEGREE RAON1_TP_DEGREE
#define SPARK_RAON1_STAGE_DEFAULT_HIDDEN 2560u
#define SPARK_RAON1_STAGE_DEFAULT_LAYERS 25u
#define SPARK_RAON1_STAGE_DEFAULT_MLA_LAYERS 7u
#define SPARK_RAON1_STAGE_DEFAULT_VOCAB 259840u
#define SPARK_RAON1_STAGE_PAGE_SLOTS 128u
#define SPARK_RAON1_STAGE_KV_SLOT 576u
#define SPARK_RAON1_STAGE_KV_SLOT_BYTES (SPARK_RAON1_STAGE_KV_SLOT * 2u)
#define SPARK_RAON1_STAGE_KV_PAGE_BYTES (SPARK_RAON1_STAGE_PAGE_SLOTS * SPARK_RAON1_STAGE_KV_SLOT_BYTES)

const SparkStageRunnerModelInterface *SparkRaon1StageModel(void);

#ifdef __cplusplus
}
#endif

#endif
