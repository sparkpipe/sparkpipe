#include "sparkpipe/spark_nemotron_h_stage_model.h"
#include "nemotron_h_stage.h"

_Static_assert(NEM_HEAD_DIM == 128u, "Nemotron-H uses head_dim=128");
_Static_assert(NEM_TP == 1u || NEM_TP == 4u || NEM_TP == 8u || NEM_TP == 16u,
	"Nemotron-H supports TP1, TP4, TP8, TP16");

const SparkStageRunnerModelInterface *SparkNemotronHStageModel(void)
{
	static const SparkStageRunnerModelInterface kInterface = SPARK_GPU_STAGE_INTERFACE_BASE(
		NEM_TAG, NEM_NAME, "official", NemOpen, SparkGpuStageDenseManifest, NemBind, NemStep,
		NemAttachKv, SparkGpuStageReport, SparkGpuStageCheckErrors, NemStepBegin, NemStepLayer, NemStepEnd,
		NemFrame, .lane = 0, .keep_rows = NemKeepRows);
	return &kInterface;
}

SparkStatus SparkNemotronHMtpDraft(void *model, const SparkNemotronHMtpDraftRequest *request,
	SparkNemotronHMtpDraftResult *result, void *queue)
{ return NemMtpDraftImpl(model, request, result, queue); }

SparkStatus SparkNemotronHMtpVerify(void *model, const SparkNemotronHMtpVerifyRequest *request,
	SparkNemotronHMtpVerifyResult *result)
{
	if (request == 0)
		return SPARK_STATUS_INVALID_ARGUMENT;
	return NemMtpVerifyImpl(model, request->sequence_slot, request->anchor_position,
		request->draft_tokens, request->target_tokens, request->draft_count, result);
}

SparkStatus SparkNemotronHMtpReset(void *model, uint32_t sequence_slot, void *queue)
{ return NemMtpResetImpl(model, sequence_slot, queue); }
