#include "sparkpipe/spark_gemma4_31b_stage_model.h"
#include "gemma4_stage.h"

#if !defined(GEMMA4_31B_TP_DEGREE)
#error "GEMMA4_31B_TP_DEGREE must name the rank count of this build"
#endif

static const GemmaConfig kGemma4_31bCfg =
{
	.tp_degree = GEMMA4_31B_TP_DEGREE, .hidden = SPARK_GEMMA4_31B_STAGE_HIDDEN, .layers = SPARK_GEMMA4_31B_STAGE_LAYERS,
	.vocab = 262144u, .period = SPARK_GEMMA4_31B_STAGE_PERIOD, .phase = 5u, .sliding_heads = 32u, .full_heads = 32u,
	.sliding_kv_heads = SPARK_GEMMA4_31B_STAGE_SLIDING_KV_HEADS, .sliding_dim = SPARK_GEMMA4_31B_STAGE_SLIDING_DIM,
	.full_kv_heads = SPARK_GEMMA4_31B_STAGE_FULL_KV_HEADS, .full_dim = SPARK_GEMMA4_31B_STAGE_FULL_DIM,
	.window = 1024u, .full_rope_pairs = 64u, .page_slots = SPARK_GEMMA4_31B_STAGE_PAGE_SLOTS,
	.key_is_value = 1u, .norm_round_first = 0u, .qk_norm_weighted = 1u, .value_norm = 1u, .full_rope = 1u, .gelu_mlp = 1u, .layer_scalar = 1u, .pre_norm = 0u, .sigmoid_router = 0u, .router_float = 0u,
	.sliding_theta = 10000.0f, .full_theta = 1000000.0f, .embed_scale = 73.5f, .logit_softcap = 30.0f,
	.norm_epsilon = 1e-6f, .post_epsilon = 1e-6f, .query_multiply = 1.0f, .attention_scale = 1.0f, .routed_scale = 1.0f, .full_rope_scale = 1.0f,
	.tag = "sparkpipe_gemma4_31b", .name = "gemma4-31b", .report_tag = "GEMMA4_31B-STATE"
};

GEMMA_DEFINE_STAGE(Gemma4_31b, kGemma4_31bCfg, "sparkpipe_gemma4_31b", "gemma4-31b", SparkGemma4_31bStageModel)
