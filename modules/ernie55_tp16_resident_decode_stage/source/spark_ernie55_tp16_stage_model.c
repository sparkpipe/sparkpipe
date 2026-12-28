#include "sparkpipe/spark_ernie55_tp16_stage_model.h"
#include "ernie55_stage.h"

_Static_assert(E55_KV_SLOT_BYTES == SPARK_ERNIE55_TP16_STAGE_KV_SLOT_BYTES,
	"KV slot is 576 bf16 (512 latent + 64 rope)");
_Static_assert(E55_HCA_LAYERS == SPARK_ERNIE55_TP16_STAGE_HCA_LAYERS, "37 HCA compressed sliding-window layers");
_Static_assert(E55_DSA_LAYERS == SPARK_ERNIE55_TP16_STAGE_DSA_LAYERS, "6 full MLA + DSA indexer layers");

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkErnie55Tp16StageModel, E55_TAG, "ernie55-flash", "official", E55Open,
	E55Step, E55StepBegin,
	E55StepLayer, E55StepEnd, E55Frame, .lane = SparkGpuStageLane, .keep_rows = E55KeepRows, .tap_plan = E55TapPlan,
		.post_logits = E55PostLogits)
