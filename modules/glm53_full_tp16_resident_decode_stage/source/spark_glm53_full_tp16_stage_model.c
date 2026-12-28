#include "sparkpipe/spark_glm53_full_tp16_stage_model.h"
#include "glm52_stage.h"

#ifndef GLM53_FULL_CONTRACT_SHA256
#error "GLM53_FULL_CONTRACT_SHA256 must identify the pack contract"
#endif
#ifndef GLM53_FULL_MODEL_REVISION
#error "GLM53_FULL_MODEL_REVISION must name the checkpoint revision"
#endif
#ifndef GLM53_FULL_LINEAR_CODEC
#error "GLM53_FULL_LINEAR_CODEC must name the linear weight codec of the packs this build serves"
#endif
#ifndef GLM53_FULL_EXPERT_CODEC
#error "GLM53_FULL_EXPERT_CODEC must name the routed-expert weight codec of the packs this build serves"
#endif

GLM_STATIC_ASSERT(SPARK_GLM53_FULL_TP16_STAGE_HIDDEN == SPARK_GLM52_MODEL_HIDDEN_DIMENSION &&
	SPARK_GLM53_FULL_TP16_STAGE_LAYERS == SPARK_GLM52_MODEL_LAYER_COUNT, "stage geometry matches GLM-5.3");
GLM_STATIC_ASSERT(SPARK_GLM53_FULL_TP16_STAGE_KV_SLOT_BYTES == (SPARK_GLM52_MODEL_LATENT_DIMENSION +
	SPARK_GLM52_MODEL_ROPE_DIMENSION) * 2u, "latent slot bytes");
GLM_STATIC_ASSERT(SPARK_GLM53_FULL_TP16_STAGE_INDEX_SLOT_BYTES == SPARK_GLM52_MODEL_DSA_INDEX_HEAD_DIMENSION * 2u,
	"index slot bytes");
GLM_STATIC_ASSERT(SPARK_GLM53_FULL_TP16_STAGE_PAGE_SLOTS == GLM_PAGE_SLOTS, "64-token pages");

static const GlmConfig kGlm53FullConfig = {
	.tp_degree = SPARK_GLM53_FULL_TP16_STAGE_TP_DEGREE, .index_layers = SPARK_GLM53_FULL_TP16_STAGE_INDEX_LAYERS,
	.linear_codec = GLM53_FULL_LINEAR_CODEC, .expert_codec = GLM53_FULL_EXPERT_CODEC,
	.hidden = SPARK_GLM52_MODEL_HIDDEN_DIMENSION, .layers = SPARK_GLM52_MODEL_LAYER_COUNT,
		.first_routed = SPARK_GLM52_MODEL_FIRST_ROUTED_LAYER,
	.vocab = SPARK_GLM52_MODEL_OUTPUT_VOCAB_COUNT, .heads = SPARK_GLM52_MODEL_HEAD_COUNT,
		.latent = SPARK_GLM52_MODEL_LATENT_DIMENSION,
	.rope = SPARK_GLM52_MODEL_ROPE_DIMENSION, .nope = SPARK_GLM52_MODEL_QK_NOPE_HEAD_DIMENSION,
		.value = SPARK_GLM52_MODEL_VALUE_HEAD_DIMENSION,
	.query_a = SPARK_GLM52_MODEL_QUERY_A_DIMENSION, .selected = SPARK_GLM52_MODEL_DSA_SELECTED_TOKEN_COUNT,
		.max_positions = SPARK_GLM52_MODEL_MAXIMUM_CONTEXT_TOKENS,
	.index_heads = SPARK_GLM52_MODEL_DSA_INDEX_HEAD_COUNT, .index_dim = SPARK_GLM52_MODEL_DSA_INDEX_HEAD_DIMENSION,
		.experts = SPARK_GLM52_MODEL_MOE_EXPERT_COUNT,
	.top_k = SPARK_GLM52_MODEL_MOE_TOP_K, .expert_inter = SPARK_GLM52_MODEL_MOE_INTERMEDIATE_DIMENSION,
		.dense_inter = SPARK_GLM52_MODEL_DENSE_INTERMEDIATE_DIMENSION,
	.expert_groups = 1u, .top_groups = 1u, .norm_round_first = 1u, .rope_rounded_terms = 1u,
		.index_pairing = LM_ROPE_INTERLEAVED,
	.rms_epsilon = SPARK_GLM52_MODEL_RMS_NORM_EPSILON, .index_epsilon = SPARK_GLM52_MODEL_DSA_INDEX_NORM_EPSILON,
		.index_scale = SPARK_GLM52_MODEL_DSA_INDEX_SOFTMAX_SCALE,
	.rope_theta = SPARK_GLM52_MODEL_ROPE_THETA, .qk_scale = SPARK_GLM52_MODEL_QK_SCALE,
		.routed_scale = SPARK_GLM52_MODEL_MOE_ROUTED_SCALING_FACTOR, .rope_factor = 1.0f,
	.full_indexer = SparkGlm52StagePackLayerHasFullIndexer, .pack_geometry = SparkGlm52StagePackGeometryGlm52,
	.tag = "sparkpipe_glm53_full", .report_tag = "GLM53-FULL-STATE", .weightd_model = "glm52_stage",
		.revision = GLM53_FULL_MODEL_REVISION, .contract = GLM53_FULL_CONTRACT_SHA256
};

static SparkStatus Glm53FullOpen(const SparkStageRunnerModelOpen *request, void **model,
	SparkStageRunnerModelGeometry *geometry)
{
	return GlmOpenWith(&kGlm53FullConfig, request, model, geometry);
}

const SparkStageRunnerModelInterface *SparkGlm53FullModel(void)
{
	static SparkStageRunnerModelInterface iface;
	static uint32_t inited = 0u;
	if ( !inited ) { GlmFillInterface(&iface, &kGlm53FullConfig, Glm53FullOpen);
		inited = 1u; }
	return &iface;
}
