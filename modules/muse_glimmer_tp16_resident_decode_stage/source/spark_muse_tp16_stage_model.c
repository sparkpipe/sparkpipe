#include "sparkpipe/spark_muse_tp16_stage_model.h"
#include "gemma4_stage.h"

#if !defined(MUSE_TP_DEGREE)
#error "MUSE_TP_DEGREE must name the rank count of this build"
#endif

static const GemmaConfig kMuseGlimmerCfg =
{
	.tp_degree = MUSE_TP_DEGREE, .hidden = SPARK_MUSE_TP16_STAGE_HIDDEN, .layers = SPARK_MUSE_TP16_STAGE_LAYERS,
	.vocab = 202048u, .period = SPARK_MUSE_TP16_STAGE_PERIOD, .phase = 3u, .sliding_heads = 32u, .full_heads = 32u,
	.sliding_kv_heads = SPARK_MUSE_TP16_STAGE_SLIDING_KV_HEADS, .sliding_dim = SPARK_MUSE_TP16_STAGE_SLIDING_DIM,
	.full_kv_heads = SPARK_MUSE_TP16_STAGE_FULL_KV_HEADS, .full_dim = SPARK_MUSE_TP16_STAGE_FULL_DIM,
	.window = 2048u, .page_slots = SPARK_MUSE_TP16_STAGE_PAGE_SLOTS,
	.embed_alias_first = 200091u, .embed_alias_count = 2u, .embed_alias_row = 0u,
	.embed_norm = 1u, .output_gate = 1u, .untied_head = 1u, .norm_round_first = 0u, .qk_norm_weighted = 0u,
		.value_norm = 0u, .full_rope = 0u, .gelu_mlp = 0u, .layer_scalar = 0u, .pre_norm = 0u, .sigmoid_router = 0u,
		.router_float = 0u,
	.sliding_theta = 500000.0f, .full_theta = 500000.0f, .embed_scale = 1.0f, .logit_softcap = 20.0f,
		.logit_scale = 0.19611613513818404f,
	.norm_epsilon = 1e-5f, .post_epsilon = 1e-8f, .query_multiply = 3.87f, .attention_scale = 0.08838834764831845f,
	.routed_scale = 1.0f, .full_rope_scale = 1.0f,
	.tag = "sparkpipe_muse_glimmer", .name = "muse-glimmer-30b", .report_tag = "MUSE-STATE"
};

GEMMA_DEFINE_STAGE(MuseGlimmer, kMuseGlimmerCfg, "sparkpipe_muse_glimmer", "muse-glimmer-30b",
	SparkMuseTp16StageModel)
