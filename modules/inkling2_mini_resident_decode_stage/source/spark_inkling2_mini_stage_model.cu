#include "sparkpipe/spark_inkling2_mini_stage_model.h"
#include "inkling2_stage.cuh"

using Inkling2MiniStage = Inkling2MiniGeometry<SPARK_INKLING2_MINI_STAGE_TP_DEGREE>;

static_assert(Inkling2Model<Inkling2MiniStage>::KvGeom::kSlotBytes == SPARK_INKLING2_MINI_STAGE_SLOT_BYTES,
	"KV slot is [K: 8 x 128][V: 8 x 128] bf16");
static_assert(Inkling2MiniStage::kLogicalLayers == SPARK_INKLING2_MINI_STAGE_LOGICAL_LAYERS,
	"looped core uses 48 logical KV and conv layers");

const SparkStageRunnerModelInterface *SparkInkling2MiniStageModel(void)
{
	return Inkling2Model<Inkling2MiniStage>::Interface();
}
