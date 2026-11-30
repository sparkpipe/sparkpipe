#include "sparkpipe/spark_axk2_tp16_stage_model.h"
#include "glm52_stage.h"

#ifndef AXK2_CONTRACT_SHA256
#error "AXK2_CONTRACT_SHA256 must identify the pack contract"
#endif
#ifndef AXK2_MODEL_REVISION
#error "AXK2_MODEL_REVISION must name the checkpoint revision"
#endif

static uint32_t Axk2HasIndexer(uint32_t layer) { return layer < SPARK_AXK2_TP16_STAGE_LAYERS ? 1u : 0u; }

static const SparkGlm52StagePackGeometry *Axk2PackGeometry(void)
{
	static const SparkGlm52StagePackGeometry g = {
		SPARK_AXK2_TP16_STAGE_LAYERS, 1u, SPARK_AXK2_TP16_STAGE_HIDDEN, 163840u, 64u, 1536u, 3072u, 320u, 128u, 128u,
		SPARK_AXK2_TP16_STAGE_LATENT, SPARK_AXK2_TP16_STAGE_ROPE, 64u, SPARK_AXK2_TP16_STAGE_INDEX_DIM, 18432u, 2048u, 256u, 16u, Axk2HasIndexer
	};
	return &g;
}

GLM_STATIC_ASSERT((SPARK_AXK2_TP16_STAGE_LATENT + SPARK_AXK2_TP16_STAGE_ROPE) * 2u == SPARK_AXK2_TP16_STAGE_KV_SLOT_BYTES, "latent slot bytes");
GLM_STATIC_ASSERT(SPARK_AXK2_TP16_STAGE_INDEX_DIM * 2u == SPARK_AXK2_TP16_STAGE_INDEX_SLOT_BYTES, "index slot bytes");
GLM_STATIC_ASSERT(SPARK_AXK2_TP16_STAGE_PAGE_SLOTS == GLM_PAGE_SLOTS, "64-token pages");

static const GlmConfig kAxk2Config = {
	SPARK_AXK2_TP16_STAGE_TP_DEGREE, SPARK_AXK2_TP16_STAGE_INDEX_LAYERS, SPARK_WEIGHT_CODEC_FP8_E4M3, SPARK_WEIGHT_CODEC_FP8_E4M3,
	SPARK_AXK2_TP16_STAGE_HIDDEN, SPARK_AXK2_TP16_STAGE_LAYERS, 1u, 163840u, 64u, SPARK_AXK2_TP16_STAGE_LATENT, SPARK_AXK2_TP16_STAGE_ROPE,
	128u, 128u, 1536u, 2048u, 262144u, 64u, SPARK_AXK2_TP16_STAGE_INDEX_DIM, 256u, 8u, 2048u, 18432u,
	128u, 1u, 16u, 8u, 4u, 131072u, 1u, 1u, LM_ROPE_HALF_SPLIT,
	1e-06f, 1e-06f, 0.0883883476f, 1000000.0f, 0.0825202391f, 2.5f, 2.0f, 32.0f, 1.0f,
	Axk2HasIndexer, Axk2PackGeometry,
	"sparkpipe_axk2", "AXK2-STATE", "axk2_stage", AXK2_MODEL_REVISION, AXK2_CONTRACT_SHA256
};

static SparkStatus Axk2Open(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return GlmOpenWith(&kAxk2Config, request, model, geometry);
}

const SparkStageRunnerModelInterface *SparkAxk2Tp16StageModel(void)
{
	static SparkStageRunnerModelInterface iface;
	static int inited = 0;
	if ( !inited ) { GlmFillInterface(&iface, &kAxk2Config, Axk2Open); inited = 1; }
	return &iface;
}
