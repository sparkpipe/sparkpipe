#include "sparkpipe/spark_minimax_m31_flash_stage_model.h"
#include "minimax_m3_stage.h"

_Static_assert(MM3_KV_SLOT_BYTES == SPARK_MINIMAX_M31_FLASH_STAGE_KV_SLOT_BYTES, "");
_Static_assert(MM3_IDX_SLOT_BYTES == SPARK_MINIMAX_M31_FLASH_STAGE_INDEX_SLOT_BYTES, "");

SPARK_GPU_STAGE_DEFINE_INTERFACE(
	SparkMinimaxM31FlashStageModel,
	MM3_TAG,
	MM3_NAME,
	"official",
	Mm3Open,
	Mm3Step,
	Mm3StepBegin,
	Mm3StepLayer,
	Mm3StepEnd,
	MinimaxM3Frame,
	.tap_plan = Mm3TapPlan,
	.keep_rows = Mm3KeepRows
)
