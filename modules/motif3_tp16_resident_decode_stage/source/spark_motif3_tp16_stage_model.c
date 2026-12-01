#include "sparkpipe/spark_motif3_tp16_stage_model.h"
#include "motif_stage.h"

const SparkStageRunnerModelInterface *SparkMotif3Tp16StageModel(void)
{
	static const SparkStageRunnerModelInterface interface_table =
	{
		SPARK_STAGE_RUNNER_MODEL_ABI_VERSION,
		MO_TAG,
		"motif3_stage",
		"2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a",
		MotifOpen,
		SparkGpuStageDenseManifest,
		SparkGpuStageBind,
		SparkGpuStageClose,
		MotifStep,
		SparkGpuStageUnsupportedSideband,
		SparkGpuStageAttachKv,
		SparkGpuStageRecurrentCopy,
		SparkGpuStageResetSlot,
		SparkGpuStageProbeBuffers,
		SparkGpuStageReport,
		0,
		SparkGpuStageLane,
		MotifKeepRows,
		0,
		0,
		SparkGpuStageCheckErrors,
		0,
		MotifStepBegin,
		0,
		MotifStepLayer,
		0,
		MotifStepEnd,
		(uint32_t)sizeof(MotifFrame),
		0u,
		0
	};
	return &interface_table;
}
