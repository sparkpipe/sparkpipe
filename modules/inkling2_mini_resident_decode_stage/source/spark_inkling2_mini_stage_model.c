#include "sparkpipe/spark_inkling2_mini_stage_model.h"
#include "inkling2_stage.h"

_Static_assert(INK2_KV_SLOT_BYTES == SPARK_INKLING2_MINI_STAGE_SLOT_BYTES, "KV slot is [K: 8 x 128][V: 8 x 128] bf16");
_Static_assert(INK2_LOGICAL_LAYERS == SPARK_INKLING2_MINI_STAGE_LOGICAL_LAYERS, "looped core uses 48 logical KV and conv layers");

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkInkling2MiniStageModel, INK2_TAG, INK2_NAME, "official", Ink2Open, Ink2Step, Ink2StepBegin,
	Ink2StepLayer, Ink2StepEnd, Inkling2Frame, .lane = 0, .keep_rows = Ink2KeepRows, .tap_plan = Ink2TapPlan)
