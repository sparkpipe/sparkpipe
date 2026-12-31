#include "sparkpipe/spark_beam_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifdef SPARK_STAGE_LINK_MODEL
#include "beam_stage.h"

_Static_assert(BEAM_KV_SLOT_BYTES == SPARK_BEAM_MODEL_KV_SLOT_BYTES, "");
_Static_assert(BEAM_FULL_LAYERS == SPARK_BEAM_MODEL_FULL_LAYERS, "");
_Static_assert(sizeof(BeamPrefillPlan) == 2572u, "");

SPARK_GPU_STAGE_DEFINE_INTERFACE(
	SparkBeamTp16StageModel,
	BEAM_TAG,
	BEAM_NAME,
	"official",
	BeamOpen,
	BeamStep,
	BeamStepBegin,
	BeamStepLayer,
	BeamStepEnd,
	BeamFrame,
	.lane = SparkGpuStageLane,
	.keep_rows = BeamKeepRows,
	.tap_plan = BeamTapPlan
)
#endif

SPARK_STAGE_KV_SPLIT_FN(BeamKvLayout,
	(uint64_t)SPARK_BEAM_MODEL_PAGE_SLOTS * SPARK_BEAM_MODEL_KV_SLOT_BYTES,
	SPARK_BEAM_MODEL_SLIDING_LAYERS, SPARK_BEAM_MODEL_KV_HEADS, SPARK_BEAM_MODEL_HEAD_DIM, SPARK_BEAM_MODEL_HEAD_DIM,
	(uint64_t)SPARK_BEAM_MODEL_PAGE_SLOTS * SPARK_BEAM_MODEL_KV_SLOT_BYTES, SPARK_BEAM_MODEL_FULL_LAYERS)

static uint32_t BeamCollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	const uint32_t qkv = SparkStageCollectiveWidthRows(rows, SPARK_BEAM_MODEL_FUSED_QKV, SPARK_BEAM_MODEL_HIDDEN);
	if (!tp_degree)
		return qkv;
	const uint64_t ub = (uint64_t)SPARK_BEAM_MODEL_HIDDEN * sizeof(uint16_t);
	const uint64_t rw = (uint64_t)SPARK_BEAM_MODEL_Q_WIDTH / tp_degree;
	const uint64_t rf = rw + 2u * ((rw + SPARK_BEAM_MODEL_HEAD_DIM - 1u) / SPARK_BEAM_MODEL_HEAD_DIM + 1u);
	const uint32_t a2a = tp_degree * (uint32_t)(((uint64_t)rows * rf * sizeof(float) + ub - 1u) / ub);
	return a2a > qkv ? a2a : qkv;
}

SPARK_STAGE_SERVING_STD_2K(
	BEAM_TP16_ADAPTER_ID,
	"reflection/Beam-1.0-501B-A23B",
	"d98eeedd9db4",
	"beam",
	BEAM_TP16_CONTRACT_SHA256,
	BEAM_TP16_MODULE_TAG,
	SparkBeamTp16StageModel,
	BEAM_TP_DEGREE,
	SPARK_BEAM_MODEL_LAYERS,
	SPARK_BEAM_MODEL_HIDDEN,
	BEAM_TP16_WEIGHT_CODEC,
	BEAM_TP16_WEIGHT_CODEC,
	BEAM_TP_DEGREE,
	SPARK_BEAM_MODEL_PAGE_SLOTS,
	BeamKvLayout,
	BeamCollectiveSeqs
)
