#include "sparkpipe/spark_ernie55_tp16_stage_model.h"
#include "ernie55_stage.h"

_Static_assert(E55_KV_SLOT_BYTES == SPARK_ERNIE55_MODEL_KV_SLOT_BYTES, "");
_Static_assert(E55_HCA_LAYERS == SPARK_ERNIE55_MODEL_HCA_LAYERS, "");
_Static_assert(E55_DSA_LAYERS == SPARK_ERNIE55_MODEL_DSA_LAYERS, "");

SPARK_GPU_STAGE_DEFINE_INTERFACE(
	SparkErnie55Tp16StageModel,
	E55_TAG,
	"ernie55-flash",
	"official",
	E55Open,
	E55Step,
	E55StepBegin,
	E55StepLayer,
	E55StepEnd,
	E55Frame,
	.lane = SparkGpuStageLane,
	.keep_rows = E55KeepRows,
	.tap_plan = E55TapPlan,
	.post_logits = E55PostLogits
)
