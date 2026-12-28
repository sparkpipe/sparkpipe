#include "sparkpipe/spark_step5_preview_stage_model.h"
#include "step5_stage.h"

_Static_assert(STEP5_KV_SLOT_BYTES == SPARK_STEP5_PREVIEW_STAGE_SLOT_BYTES,
	"KV slot is [K][V] bf16 with head_dim=192");
_Static_assert(STEP5_LAYERS == 92u, "Step 5 Preview has 92 main layers");
_Static_assert(STEP5_MTP_LAYERS == 3u, "Step 5 Preview has 3 native MTP layers");
_Static_assert(STEP5_VOCAB % STEP5_TP == 0u, "vocab divides TP");
_Static_assert(STEP5_EXPERTS % STEP5_TP == 0u, "experts divide TP");
_Static_assert(STEP5_DENSE_INTER % STEP5_TP == 0u, "dense intermediate divides TP");

const SparkStageRunnerModelInterface *SparkStep5StageModel(void)
{
	static const SparkStageRunnerModelInterface kInterface = SPARK_GPU_STAGE_INTERFACE_BASE(
		STEP5_TAG, STEP5_NAME, "official", Step5Open, SparkGpuStageDenseManifest, Step5Bind, Step5Step,
		SparkGpuStageAttachKv, SparkGpuStageReport, SparkGpuStageCheckErrors, Step5StepBegin, Step5StepLayer,
			Step5StepEnd,
		Step5Frame, .lane = 0, .keep_rows = Step5KeepRows);
	return &kInterface;
}

SparkStatus SparkStep5MtpDraft(void *model, const SparkStep5MtpDraftRequest *request,
	SparkStep5MtpDraftResult *result, void *queue)
{ return Step5MtpDraftImpl(model, request, result, queue); }

SparkStatus SparkStep5MtpVerify(void *model, const SparkStep5MtpVerifyRequest *request,
	SparkStep5MtpVerifyResult *result)
{
	if (request == 0)
		return SPARK_STATUS_INVALID_ARGUMENT;
	return Step5MtpVerifyImpl(model, request->sequence_slot, request->anchor_position,
		request->draft_tokens, request->target_tokens, request->draft_count, result);
}

SparkStatus SparkStep5MtpReset(void *model, uint32_t sequence_slot, void *queue)
{ return Step5MtpResetImpl(model, sequence_slot, queue); }
