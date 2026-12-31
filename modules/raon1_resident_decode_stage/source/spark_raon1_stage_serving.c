#include "sparkpipe/spark_raon1_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifdef SPARK_STAGE_LINK_MODEL
#include "raon1_stage.h"

_Static_assert(R1_TP == 1u || R1_TP == 2u || R1_TP == 4u || R1_TP == 8u || R1_TP == 16u, "");

const SparkStageRunnerModelInterface *SparkRaon1StageModel(void)
{
	static const SparkStageRunnerModelInterface kInterface = SPARK_GPU_STAGE_INTERFACE_BASE(
		R1_TAG, R1_NAME, "official", Raon1Open, SparkGpuStageDenseManifest, Raon1Bind, Raon1Step,
		Raon1AttachKv, SparkGpuStageReport, SparkGpuStageCheckErrors, Raon1StepBegin, Raon1StepLayer, Raon1StepEnd,
		Raon1Frame, .keep_rows = Raon1KeepRows, .tap_plan = Raon1TapPlan);
	return &kInterface;
}
#endif

SPARK_STAGE_KV_FN(Raon1ServingKvLayout,
	SparkStageKvInitCompressed(kv, r, d, SPARK_STAGE_KV_REGION_LAYER_MAJOR,
		SPARK_RAON1_STAGE_KV_PAGE_BYTES, SPARK_RAON1_STAGE_KV_SLOT, RAON1_MLA_LAYERS, 512u, 64u, 0u);
	SparkStageKvSetShard(kv, 1u, 0u, 1u))

SPARK_STAGE_COLLECTIVE_WIDTH_FN(Raon1CollectiveSeqs, RAON1_HIDDEN * RAON1_COLLECTIVE_MULT, RAON1_HIDDEN)

SPARK_STAGE_SERVING_STD_2K(
	RAON1_ADAPTER_ID,
	RAON1_MODEL_ID,
	RAON1_ADAPTER_ID,
	RAON1_PROGRAM,
	RAON1_CONTRACT_SHA256,
	RAON1_MODULE_TAG,
	SparkRaon1StageModel,
	SPARK_RAON1_STAGE_TP_DEGREE,
	RAON1_LAYERS,
	RAON1_HIDDEN,
	RAON1_LINEAR_CODEC,
	RAON1_EXPERT_CODEC,
	1u,
	SPARK_RAON1_STAGE_PAGE_SLOTS,
	Raon1ServingKvLayout,
	Raon1CollectiveSeqs
)
