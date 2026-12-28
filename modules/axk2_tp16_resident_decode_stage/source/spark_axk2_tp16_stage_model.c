#include "sparkpipe/spark_axk2_tp16_stage_model.h"
#include "glm52_stage.h"

static uint32_t Axk2HasIndexer(uint32_t layer)
{
	return layer < SPARK_AXK2_TP16_STAGE_LAYERS;
}

static const SparkGlm52StagePackGeometry *Axk2PackGeometry(void)
{
	static const SparkGlm52StagePackGeometry g = {
		SPARK_AXK2_TP16_STAGE_LAYERS, 1u, SPARK_AXK2_TP16_STAGE_HIDDEN, 163840u, 64u, 1536u, 3072u, 320u, 128u, 128u,
		SPARK_AXK2_TP16_STAGE_LATENT, SPARK_AXK2_TP16_STAGE_ROPE, 64u, SPARK_AXK2_TP16_STAGE_INDEX_DIM, 18432u, 2048u,
		256u, 16u, Axk2HasIndexer
	};
	return &g;
}

static const GlmConfig kAxk2Config = {
	SPARK_AXK2_TP16_STAGE_TP_DEGREE, 61u,
	.linear_codec = SPARK_WEIGHT_CODEC_FP8_E4M3, .expert_codec = SPARK_WEIGHT_CODEC_FP8_E4M3,
	SPARK_AXK2_TP16_STAGE_HIDDEN, SPARK_AXK2_TP16_STAGE_LAYERS, 1u, 163840u,
	64u, SPARK_AXK2_TP16_STAGE_LATENT, SPARK_AXK2_TP16_STAGE_ROPE, 128u, 128u,
	1536u, 2048u, 262144u, 64u, SPARK_AXK2_TP16_STAGE_INDEX_DIM,
	256u, 8u, 2048u, 18432u, 128u, 1u, 16u, 8u, 4u, 131072u,
	.norm_round_first = 1u, .rope_rounded_terms = 1u, .index_pairing = LM_ROPE_HALF_SPLIT,
	1e-06f, 1e-06f, 0.0883883476f, 1000000.0f, 0.0825202391f, 2.5f, 2.0f, 32.0f, 1.0f,
	Axk2HasIndexer, Axk2PackGeometry,
	"sparkpipe_axk2", "AXK2-STATE", "axk2_stage", AXK2_MODEL_REVISION, AXK2_CONTRACT_SHA256
};

static SparkStatus Axk2Open(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	return GlmOpenWith(&kAxk2Config, req, model, geom);
}

const SparkStageRunnerModelInterface *SparkAxk2StageModel(void)
{
	static SparkStageRunnerModelInterface iface;
	static uint32_t inited;
	if (!inited) {
		GlmFillInterface(&iface, &kAxk2Config, Axk2Open);
		inited = 1u;
	}
	return &iface;
}
