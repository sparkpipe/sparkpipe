#include "sparkpipe/spark_laguna_tp16_stage_model.h"
#include "gemma4_stage.h"

#if !defined(LAGUNA_TP_DEGREE)
#error "LAGUNA_TP_DEGREE must name the rank count of this build"
#endif

static const GemmaConfig kLagunaCfg =
{
	.tp_degree = LAGUNA_TP_DEGREE, .hidden = SPARK_LAGUNA_TP16_STAGE_HIDDEN,
		.layers = SPARK_LAGUNA_TP16_STAGE_LAYERS,
	.vocab = 100352u, .period = SPARK_LAGUNA_TP16_STAGE_PERIOD, .phase = 0u,
	.sliding_heads = SPARK_LAGUNA_TP16_STAGE_SLIDING_HEADS, .full_heads = SPARK_LAGUNA_TP16_STAGE_FULL_HEADS,
	.sliding_kv_heads = SPARK_LAGUNA_TP16_STAGE_KV_HEADS, .sliding_dim = SPARK_LAGUNA_TP16_STAGE_HEAD_DIM,
	.full_kv_heads = SPARK_LAGUNA_TP16_STAGE_KV_HEADS, .full_dim = SPARK_LAGUNA_TP16_STAGE_HEAD_DIM,
	.window = 512u, .page_slots = SPARK_LAGUNA_TP16_STAGE_PAGE_SLOTS,
	.experts = 256u, .local_experts = 256u / LAGUNA_TP_DEGREE, .top_k = 10u, .moe_inter = 1024u,
	.full_rope_dim = 64u, .first_moe_layer = 1u,
	.untied_head = 1u, .moe = 1u, .head_gate = 1u, .norm_round_first = 1u, .qk_norm_weighted = 1u, .value_norm = 0u,
		.full_rope = 1u, .gelu_mlp = 0u, .layer_scalar = 0u, .pre_norm = 1u, .sigmoid_router = 1u, .router_float = 0u,
	.sliding_theta = 10000.0f, .full_theta = 500000.0f, .embed_scale = 1.0f, .norm_epsilon = 1e-6f,
		.post_epsilon = 1e-6f,
	.query_multiply = 1.0f, .attention_scale = 0.08838834764831845f, .routed_scale = 2.5f,
		.full_rope_scale = 1.4852030263919618f,
	.yarn_factor = 128.0f, .yarn_original = 8192.0f, .yarn_beta_fast = 32.0f, .yarn_beta_slow = 1.0f,
	.tag = "sparkpipe_laguna", .name = "laguna-s-2.1", .report_tag = "LAGUNA-STATE"
};

GEMMA_DEFINE_STAGE(Laguna, kLagunaCfg, "sparkpipe_laguna", "laguna-s-2.1", SparkLagunaTp16StageModel)
