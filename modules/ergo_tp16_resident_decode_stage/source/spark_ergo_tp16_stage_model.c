#include "sparkpipe/spark_ergo_tp16_stage_model.h"
#include "ergo_stage.h"

_Static_assert(ERGO_KV_SLOT_BYTES == SPARK_ERGO_TP16_STAGE_SLOT_BYTES, "");
_Static_assert(ERGO_FULL_LAYERS == SPARK_ERGO_TP16_STAGE_FULL_LAYERS, "");
_Static_assert(sizeof(ErgoPrefillSeqPlan) == 2572u, "");

SPARK_GPU_STAGE_DEFINE_INTERFACE(
	SparkErgoTp16StageModel,
	ERGO_TAG,
	ERGO_NAME,
	"official",
	ErgoOpen,
	ErgoStep,
	ErgoStepBegin,
	ErgoStepLayer,
	ErgoStepEnd,
	ErgoFrame,
	.lane = SparkGpuStageLane,
	.keep_rows = ErgoKeepRows,
	.tap_plan = ErgoTapPlan
)
