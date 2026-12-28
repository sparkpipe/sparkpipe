#include "sparkpipe/spark_motif3_tp16_stage_model.h"
#include "motif_stage.h"

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkMotif3Tp16StageModel, MO_TAG, "motif3_stage",
	"2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a",
	MotifOpen, MotifStep, MotifStepBegin, MotifStepLayer, MotifStepEnd, MotifFrame, .lane = SparkGpuStageLane,
		.keep_rows = MotifKeepRows)
