#include "sparkpipe/spark_beam_tp16_stage_model.h"
#include "beam_stage.h"

_Static_assert(BEAM_KV_SLOT_BYTES == SPARK_BEAM_MODEL_KV_SLOT_BYTES, "KV slot is [K: 8 x 128][V: 8 x 128] bf16");
_Static_assert(BEAM_FULL_LAYERS == SPARK_BEAM_MODEL_FULL_LAYERS,
	"Beam has 9 full NoPE layers and 43 sliding RoPE layers");
_Static_assert(sizeof(BeamPrefillPlan) == 2572u, "BeamPrefillPlan matches skl2 blob[2572, 4]");

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkBeamTp16StageModel, BEAM_TAG, BEAM_NAME, "official", BeamOpen, BeamStep,
	BeamStepBegin,
	BeamStepLayer, BeamStepEnd, BeamFrame, .lane = SparkGpuStageLane, .keep_rows = BeamKeepRows,
		.tap_plan = BeamTapPlan)
