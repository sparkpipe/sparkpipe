#include "sparkpipe/spark_mistral4_tp16_stage_model.h"
#include "mistral4_stage.h"

_Static_assert(M4_KV_SLOT_BYTES == SPARK_MISTRAL4_MODEL_KV_SLOT_BYTES, "");
_Static_assert(M4_UNIQUE_KV == SPARK_MISTRAL4_MODEL_UNIQUE_KV_LAYERS, "");
_Static_assert(M4_INDEX_LAYERS == SPARK_MISTRAL4_MODEL_INDEX_LAYERS, "");

SPARK_GPU_STAGE_DEFINE_INTERFACE(
	SparkMistral4Tp16StageModel,
	M4_TAG,
	"mistral4-1t",
	"official",
	M4Open,
	M4Step,
	M4StepBegin,
	M4StepLayer,
	M4StepEnd,
	M4Frame,
	.lane = SparkGpuStageLane,
	.keep_rows = M4KeepRows,
	.tap_plan = M4TapPlan
)
