#include "sparkpipe/spark_mistral4_tp16_stage_model.h"
#include "mistral4_stage.h"

_Static_assert(M4_KV_SLOT_BYTES == SPARK_MISTRAL4_TP16_STAGE_KV_SLOT_BYTES,
	"KV slot is 576 bf16 (512 latent + 64 rope)");
_Static_assert(M4_UNIQUE_KV == SPARK_MISTRAL4_TP16_STAGE_UNIQUE_KV_LAYERS, "9 NoPE layers share L35 KV cache");
_Static_assert(M4_INDEX_LAYERS == SPARK_MISTRAL4_TP16_STAGE_INDEX_LAYERS, "44 full DSA indexer layers");

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkMistral4Tp16StageModel, M4_TAG, "mistral4-1t", "official", M4Open, M4Step,
	M4StepBegin,
	M4StepLayer, M4StepEnd, M4Frame, .lane = SparkGpuStageLane, .keep_rows = M4KeepRows, .tap_plan = M4TapPlan)
