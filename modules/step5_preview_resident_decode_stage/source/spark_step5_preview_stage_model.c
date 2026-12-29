#include "sparkpipe/spark_step5_preview_stage_model.h"
#include "step5_stage.h"

_Static_assert(STEP5_KV_SLOT_BYTES == SPARK_STEP5_PREVIEW_STAGE_SLOT_BYTES, "");
_Static_assert(STEP5_VOCAB % STEP5_TP == 0u && STEP5_EXPERTS % STEP5_TP == 0u &&
	STEP5_DENSE_INTER % STEP5_TP == 0u, "");

const SparkStageRunnerModelInterface *SparkStep5StageModel(void)
{
	static const SparkStageRunnerModelInterface kInterface = SPARK_GPU_STAGE_INTERFACE_BASE(
		STEP5_TAG, STEP5_NAME, "official", Step5Open, SparkGpuStageDenseManifest, Step5Bind, Step5Step,
		SparkGpuStageAttachKv, SparkGpuStageReport, SparkGpuStageCheckErrors, Step5StepBegin, Step5StepLayer,
		Step5StepEnd, Step5Frame, .keep_rows = Step5KeepRows);
	return &kInterface;
}

SparkStatus SparkStep5MtpDraft(void *m, const SparkStep5MtpDraftRequest *req, SparkStep5MtpDraftResult *res, void *q)
{
	return Step5MtpDraftImpl(m, req, res, q);
}

SparkStatus SparkStep5MtpVerify(void *m, const SparkStep5MtpVerifyRequest *req, SparkStep5MtpVerifyResult *res)
{
	return !req ? SPARK_STATUS_INVALID_ARGUMENT : Step5MtpVerifyImpl(m, req->sequence_slot, req->anchor_position,
		req->draft_tokens, req->target_tokens, req->draft_count, res);
}

SparkStatus SparkStep5MtpReset(void *m, uint32_t slot, void *q)
{
	return Step5MtpResetImpl(m, slot, q);
}
