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
		SPARK_AXK2_TP16_STAGE_LATENT, SPARK_AXK2_TP16_STAGE_ROPE, 64u, SPARK_AXK2_TP16_STAGE_INDEX_DIM, 18432u, 2048u,
			256u, 16u, Axk2HasIndexer
	};
	return &g;
}

GLM_STATIC_ASSERT((SPARK_AXK2_TP16_STAGE_LATENT + SPARK_AXK2_TP16_STAGE_ROPE) *
	2u == SPARK_AXK2_TP16_STAGE_KV_SLOT_BYTES, "latent slot bytes");
GLM_STATIC_ASSERT(SPARK_AXK2_TP16_STAGE_INDEX_DIM * 2u == SPARK_AXK2_TP16_STAGE_INDEX_SLOT_BYTES,
	"index slot bytes");
GLM_STATIC_ASSERT(SPARK_AXK2_TP16_STAGE_PAGE_SLOTS == GLM_PAGE_SLOTS, "64-token pages");

static const GlmConfig kAxk2Config = {
	.tp_degree = SPARK_AXK2_TP16_STAGE_TP_DEGREE, .index_layers = SPARK_AXK2_TP16_STAGE_INDEX_LAYERS,
	.linear_codec = SPARK_WEIGHT_CODEC_FP8_E4M3, .expert_codec = SPARK_WEIGHT_CODEC_FP8_E4M3,
	.hidden = SPARK_AXK2_TP16_STAGE_HIDDEN, .layers = SPARK_AXK2_TP16_STAGE_LAYERS, .first_routed = 1u,
		.vocab = 163840u,
	.heads = 64u, .latent = SPARK_AXK2_TP16_STAGE_LATENT, .rope = SPARK_AXK2_TP16_STAGE_ROPE, .nope = 128u,
		.value = 128u,
	.query_a = 1536u, .selected = 2048u, .max_positions = 262144u, .index_heads = 64u,
		.index_dim = SPARK_AXK2_TP16_STAGE_INDEX_DIM,
	.experts = 256u, .top_k = 8u, .expert_inter = 2048u, .dense_inter = 18432u, .query_gate = 128u,
		.query_concat = 1u,
	.norm_gate_rank = 16u, .expert_groups = 8u, .top_groups = 4u, .rope_original_positions = 131072u,
	.norm_round_first = 1u, .rope_rounded_terms = 1u, .index_pairing = LM_ROPE_HALF_SPLIT,
	.rms_epsilon = 1e-06f, .index_epsilon = 1e-06f, .index_scale = 0.0883883476f, .rope_theta = 1000000.0f,
		.qk_scale = 0.0825202391f,
	.routed_scale = 2.5f, .rope_factor = 2.0f, .rope_beta_fast = 32.0f, .rope_beta_slow = 1.0f,
	.full_indexer = Axk2HasIndexer, .pack_geometry = Axk2PackGeometry,
	.tag = "sparkpipe_axk2", .report_tag = "AXK2-STATE", .weightd_model = "axk2_stage",
		.revision = AXK2_MODEL_REVISION, .contract = AXK2_CONTRACT_SHA256
};

static SparkStatus Axk2Open(const SparkStageRunnerModelOpen *request, void **model,
	SparkStageRunnerModelGeometry *geometry)
{
	return GlmOpenWith(&kAxk2Config, request, model, geometry);
}

const SparkStageRunnerModelInterface *SparkAxk2StageModel(void)
{
	static SparkStageRunnerModelInterface iface;
	static uint32_t inited = 0u;
	if ( !inited ) { GlmFillInterface(&iface, &kAxk2Config, Axk2Open);
		inited = 1u; }
	return &iface;
}
