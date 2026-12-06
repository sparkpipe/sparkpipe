#include "sparkpipe/spark_glm53_flash_tp16_stage_model.h"
#include "glm5_next_stage.h"

#ifndef GLM53_FLASH_EXPERT_CODEC
#error "GLM53_FLASH_EXPERT_CODEC must name the routed-expert weight codec of the packs this build serves"
#endif
#ifndef GLM53_FLASH_TP_DEGREE
#error "GLM53_FLASH_TP_DEGREE must name the rank count of this build: 16, 4 or 1"
#endif

G5N_STATIC_ASSERT(G5N_KV_SLOT_BYTES == SPARK_GLM53_FLASH_TP16_STAGE_KV_SLOT_BYTES, "a latent slot is the 512-element normed kv_a row");
G5N_STATIC_ASSERT(G5N_INDEX_KV_SLOT_BYTES == SPARK_GLM53_FLASH_TP16_STAGE_INDEX_SLOT_BYTES, "an index slot is key | compress gate | 1.0");

#ifdef SAGE21_FLASH
static const Glm5NextConfig kGlm53FlashConfig = {
	GLM53_FLASH_TP_DEGREE, GLM53_FLASH_EXPERT_CODEC, SPARK_GLM53_FLASH_TP16_VERIFY_ROWS,
	"sparkpipe_sage21_flash", "glm5_next_stage", "716e6436905650b7be93e1b7dedfb0bb95afd3a3", "SAGE21_FLASH-STATE"
};
#else
static const Glm5NextConfig kGlm53FlashConfig = {
	GLM53_FLASH_TP_DEGREE, GLM53_FLASH_EXPERT_CODEC, SPARK_GLM53_FLASH_TP16_VERIFY_ROWS,
	"sparkpipe_glm53_flash", "glm5_next_stage", "84c6a6aa9497188e15a635ba793b0f95a79b1033", "GLM53_FLASH-STATE"
};
#endif

static SparkStatus Glm53FlashOpen(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return Glm5NextOpenWith(&kGlm53FlashConfig, request, model, geometry);
}

const SparkStageRunnerModelInterface *SparkGlm53FlashTp16StageModel(void)
{
	static const SparkStageRunnerModelInterface iface =
	{
		SPARK_STAGE_RUNNER_MODEL_ABI_VERSION,
#ifdef SAGE21_FLASH
		"sparkpipe_sage21_flash", "glm5_next_stage", "716e6436905650b7be93e1b7dedfb0bb95afd3a3",
#else
		"sparkpipe_glm53_flash", "glm5_next_stage", "84c6a6aa9497188e15a635ba793b0f95a79b1033",
#endif
		Glm53FlashOpen, Glm5NextManifestCheck, Glm5NextBind, Glm5NextClose, Glm5NextStep,
		SparkGpuStageUnsupportedSideband, Glm5NextAttachKv, Glm5NextRecurrentCopy, Glm5NextResetSlot,
		SparkGpuStageProbeBuffers, Glm5NextReport, 0, Glm5NextLane, Glm5NextKeepRows, Glm5NextTapPlan,
		0, SparkGpuStageCheckErrors, 0, Glm5NextStepBegin, 0, Glm5NextStepLayer, 0, Glm5NextStepEnd,
		(uint32_t)sizeof(Glm5NextFrame), G5N_LANE_ROWS, 0, 0
	};
	return &iface;
}
