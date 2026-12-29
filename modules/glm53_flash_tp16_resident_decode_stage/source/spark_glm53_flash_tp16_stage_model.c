#include "sparkpipe/spark_glm53_flash_tp16_stage_model.h"
#include "glm5_next_stage.h"

G5N_STATIC_ASSERT(G5N_KV_SLOT_BYTES == SPARK_GLM5_NEXT_MODEL_KV_SLOT_BYTES, "");
G5N_STATIC_ASSERT(G5N_INDEX_KV_SLOT_BYTES == SPARK_GLM53_FLASH_TP16_STAGE_INDEX_SLOT_BYTES, "");

#ifdef SAGE21_FLASH
#define G5F_ID "sparkpipe_sage21_flash", "glm5_next_stage", "716e6436905650b7be93e1b7dedfb0bb95afd3a3"
#define G5F_REP "SAGE21_FLASH-STATE"
#else
#define G5F_ID "sparkpipe_glm53_flash", "glm5_next_stage", "84c6a6aa9497188e15a635ba793b0f95a79b1033"
#define G5F_REP "GLM53_FLASH-STATE"
#endif

static const Glm5NextConfig kGlm53FlashConfig = {
	GLM53_FLASH_TP_DEGREE, GLM53_FLASH_EXPERT_CODEC, 256u, G5F_ID, G5F_REP
};

static SparkStatus Glm53FlashOpen(const SparkStageRunnerModelOpen *req, void **model,
	SparkStageRunnerModelGeometry *geom)
{
	return Glm5NextOpenWith(&kGlm53FlashConfig, req, model, geom);
}

const SparkStageRunnerModelInterface *SparkGlm53FlashModel(void)
{
	static const SparkStageRunnerModelInterface iface = {
		SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, G5F_ID,
		Glm53FlashOpen, Glm5NextManifestCheck, Glm5NextBind, Glm5NextClose, Glm5NextStep,
		SparkGpuStageUnsupportedSideband, Glm5NextAttachKv, Glm5NextRecurrentCopy, Glm5NextResetSlot,
		SparkGpuStageProbeBuffers, Glm5NextReport, 0, Glm5NextLane, Glm5NextKeepRows, Glm5NextTapPlan,
		0, SparkGpuStageCheckErrors, 0, Glm5NextStepBegin, 0, Glm5NextStepLayer, 0, Glm5NextStepEnd,
		(uint32_t)sizeof(Glm5NextFrame), G5N_LANE_ROWS, 0, 0
	};
	return &iface;
}
