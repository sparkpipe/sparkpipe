#include "sparkpipe/spark_inkling2_mini_stage_model.h"
#include "inkling2_stage.h"

_Static_assert(INK2_KV_SLOT_BYTES == SPARK_INKLING2_MINI_STAGE_SLOT_BYTES, "KV slot is [K: 8 x 128][V: 8 x 128] bf16");
_Static_assert(INK2_LOGICAL_LAYERS == SPARK_INKLING2_MINI_STAGE_LOGICAL_LAYERS, "looped core uses 48 logical KV and conv layers");

const SparkStageRunnerModelInterface *SparkInkling2MiniStageModel(void)
{
	static const SparkStageRunnerModelInterface interface_table =
	{
		SPARK_STAGE_RUNNER_MODEL_ABI_VERSION,
		INK2_TAG,
		INK2_NAME,
		"official",
		Ink2Open,
		SparkGpuStageDenseManifest,
		SparkGpuStageBind,
		SparkGpuStageClose,
		Ink2Step,
		SparkGpuStageUnsupportedSideband,
		SparkGpuStageAttachKv,
		SparkGpuStageRecurrentCopy,
		SparkGpuStageResetSlot,
		SparkGpuStageProbeBuffers,
		SparkGpuStageReport,
		0,
		SparkGpuStageLane,
		Ink2KeepRows,
		0,
		0,
		SparkGpuStageCheckErrors,
		0,
		Ink2StepBegin,
		0,
		Ink2StepLayer,
		0,
		Ink2StepEnd,
		(uint32_t)sizeof(Inkling2Frame),
		0u,
		0
	};
	return &interface_table;
}
