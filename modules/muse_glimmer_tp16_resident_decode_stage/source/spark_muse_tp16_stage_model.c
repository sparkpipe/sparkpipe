#include "sparkpipe/spark_muse_tp16_stage_model.h"
#include "gemma4_stage.h"

static const GemmaConfig kMuseGlimmerCfg = {
	MUSE_TP_DEGREE, SPARK_MUSE_TP16_STAGE_HIDDEN, SPARK_MUSE_TP16_STAGE_LAYERS, 202048u,
	SPARK_MUSE_TP16_STAGE_PERIOD, 3u, 32u, 32u,
	SPARK_MUSE_TP16_STAGE_SLIDING_KV_HEADS, SPARK_MUSE_TP16_STAGE_SLIDING_DIM,
	SPARK_MUSE_TP16_STAGE_FULL_KV_HEADS, SPARK_MUSE_TP16_STAGE_FULL_DIM,
	2048u, 0, 64u,
	.embed_alias_first = 200091u, 2u,
	.embed_norm = 1u, 1u, 1u, .norm_round_first = 0u, .qk_norm_weighted = 0u, .value_norm = 0u,
	.full_rope = 0u, .gelu_mlp = 0u, .layer_scalar = 0u, .pre_norm = 0u, .sigmoid_router = 0u, .router_float = 0u,
	.sliding_theta = 500000.0f, 500000.0f, 1.0f, 20.0f, 0.19611613513818404f,
	.norm_epsilon = 1e-5f, .post_epsilon = 1e-8f, .query_multiply = 3.87f, .attention_scale = 0.08838834764831845f,
	.routed_scale = 1.0f, 1.0f,
	.tag = "sparkpipe_muse_glimmer", "muse-glimmer-30b", "MUSE-STATE"
};

GEMMA_DEFINE_STAGE(
	MuseGlimmer,
	kMuseGlimmerCfg,
	"sparkpipe_muse_glimmer",
	"muse-glimmer-30b",
	SparkMuseTp16StageModel
)
