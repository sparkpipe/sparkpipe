#include "sparkpipe/spark_nemotron_h_stage_model.h"
#include "nemotron_h_stage.h"

_Static_assert(NEM_HEAD_DIM == 128u, "Nemotron-H uses head_dim=128");
_Static_assert(
	NEM_TP == 1u || NEM_TP == 4u || NEM_TP == 8u || NEM_TP == 16u,
	"Nemotron-H supports TP1, TP4, TP8, TP16");

const SparkStageRunnerModelInterface *SparkNemotronHStageModel(void)
{
	static const SparkStageRunnerModelInterface kInterface = {
		.abi_version = SPARK_STAGE_RUNNER_MODEL_ABI_VERSION,
		.tag = NEM_TAG,
		.weightd_model = NEM_NAME,
		.weightd_revision = "official",
		.open = NemOpen,
		.manifest_check = SparkGpuStageDenseManifest,
		.bind = NemBind,
		.close = SparkGpuStageClose,
		.step = NemStep,
		.sideband = SparkGpuStageUnsupportedSideband,
		.attach_kv = NemAttachKv,
		.recurrent_copy = SparkGpuStageRecurrentCopy,
		.reset_slot = NemResetSlot,
		.probe_buffers = SparkGpuStageProbeBuffers,
		.report = SparkGpuStageReport,
		.check = SparkGpuStageCheckErrors,
		.begin = NemStepBegin,
		.layer = NemStepLayer,
		.end = NemStepEnd,
		.frame_bytes = (uint32_t)sizeof(NemFrame),
		.lane = 0,
		.keep_rows = NemKeepRows,
	};
	return &kInterface;
}

SparkStatus SparkNemotronHMtpDraft(
	void *model,
	const SparkNemotronHMtpDraftRequest *request,
	SparkNemotronHMtpDraftResult *result,
	void *queue)
{
	return NemMtpDraftImpl(model, request, result, queue);
}

SparkStatus SparkNemotronHMtpVerify(
	void *model,
	const SparkNemotronHMtpVerifyRequest *request,
	SparkNemotronHMtpVerifyResult *result)
{
	return NemMtpVerifyImpl(model, request, result);
}

SparkStatus SparkNemotronHMtpReset(void *model, uint32_t sequence_slot, void *queue)
{
	return NemMtpResetImpl(model, sequence_slot, queue);
}
