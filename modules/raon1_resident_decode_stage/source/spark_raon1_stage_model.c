#include "sparkpipe/spark_raon1_stage_model.h"
#include "raon1_stage.h"

_Static_assert(R1_TP == 1u || R1_TP == 2u || R1_TP == 4u || R1_TP == 8u || R1_TP == 16u,
	"Raon-1 supports TP1, TP2, TP4, TP8, TP16");

const SparkStageRunnerModelInterface *SparkRaon1StageModel(void)
{
	static const SparkStageRunnerModelInterface kInterface = SPARK_GPU_STAGE_INTERFACE_BASE(
		R1_TAG, R1_NAME, "official", Raon1Open, SparkGpuStageDenseManifest, Raon1Bind, Raon1Step,
		Raon1AttachKv, SparkGpuStageReport, SparkGpuStageCheckErrors, Raon1StepBegin, Raon1StepLayer, Raon1StepEnd,
		Raon1Frame, .lane = 0, .keep_rows = Raon1KeepRows, .tap_plan = Raon1TapPlan);
	return &kInterface;
}
