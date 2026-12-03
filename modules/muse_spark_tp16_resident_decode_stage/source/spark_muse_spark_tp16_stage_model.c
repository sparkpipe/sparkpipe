#include "sparkpipe/spark_muse_spark_tp16_stage_model.h"
#include "muse_spark_stage.h"

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkMuseSparkTp16StageModel, MS_TAG, MS_NAME, "official",
	MsOpen, MsStep, MsStepBegin, MsStepLayer, MsStepEnd, MuseSparkFrame,
	.lane = SparkGpuStageLane, .keep_rows = MsKeepRows, .tap_plan = MsTapPlan)
