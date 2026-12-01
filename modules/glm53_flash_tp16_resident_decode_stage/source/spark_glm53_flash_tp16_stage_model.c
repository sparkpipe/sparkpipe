#include "sparkpipe/spark_glm53_flash_tp16_stage_model.h"
#include "glm5_next_stage.h"

#ifndef GLM53_FLASH_EXPERT_CODEC
#error "GLM53_FLASH_EXPERT_CODEC must name the routed-expert weight codec of the packs this build serves"
#endif

G5N_STATIC_ASSERT(G5N_KV_SLOT_BYTES == SPARK_GLM53_FLASH_TP16_STAGE_KV_SLOT_BYTES, "a latent slot is the 512-element normed kv_a row");
G5N_STATIC_ASSERT(G5N_INDEX_KV_SLOT_BYTES == SPARK_GLM53_FLASH_TP16_STAGE_INDEX_SLOT_BYTES, "an index slot is key | compress gate | 1.0");

#ifdef SAGE21_FLASH
static const Glm5NextConfig kGlm53FlashConfig = {
	SPARK_GLM53_FLASH_TP16_STAGE_TP_DEGREE, GLM53_FLASH_EXPERT_CODEC, SPARK_GLM53_FLASH_TP16_VERIFY_ROWS,
	"sparkpipe_sage21_flash", "glm5_next_stage", "716e6436905650b7be93e1b7dedfb0bb95afd3a3", "SAGE21_FLASH-STATE"
};
#else
static const Glm5NextConfig kGlm53FlashConfig = {
	SPARK_GLM53_FLASH_TP16_STAGE_TP_DEGREE, GLM53_FLASH_EXPERT_CODEC, SPARK_GLM53_FLASH_TP16_VERIFY_ROWS,
	"sparkpipe_glm53_flash", "glm5_next_stage", "84c6a6aa9497188e15a635ba793b0f95a79b1033", "GLM53_FLASH-STATE"
};
#endif

static SparkStatus Glm53FlashOpen(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return Glm5NextOpenWith(&kGlm53FlashConfig, request, model, geometry);
}

const SparkStageRunnerModelInterface *SparkGlm53FlashTp16StageModel(void)
{
	static SparkStageRunnerModelInterface iface;
	static int inited = 0;
	if ( !inited )
	{
		memset(&iface, 0, sizeof(iface));
		iface.abi_version = SPARK_STAGE_RUNNER_MODEL_ABI_VERSION;
		iface.tag = kGlm53FlashConfig.tag;
		iface.weightd_model = kGlm53FlashConfig.weightd_model;
		iface.weightd_revision = kGlm53FlashConfig.weightd_revision;
		iface.open = Glm53FlashOpen;
		iface.manifest_check = Glm5NextManifestCheck;
		iface.bind = Glm5NextBind;
		iface.close = Glm5NextClose;
		iface.attach_kv = Glm5NextAttachKv;
		iface.step = Glm5NextStep;
		iface.lane = Glm5NextLane;
		iface.keep_rows = Glm5NextKeepRows;
		iface.recurrent_copy = Glm5NextRecurrentCopy;
		iface.reset_slot = Glm5NextResetSlot;
		iface.probe_buffers = SparkGpuStageProbeBuffers;
		iface.sideband = SparkGpuStageUnsupportedSideband;
		iface.report = Glm5NextReport;
		iface.tap_plan = Glm5NextTapPlan;
		iface.begin = Glm5NextStepBegin;
		iface.layer = Glm5NextStepLayer;
		iface.end = Glm5NextStepEnd;
		iface.frame_bytes = (uint32_t)sizeof(Glm5NextFrame);
		iface.chunk_rows = G5N_LANE_ROWS;
		inited = 1;
	}
	return &iface;
}
