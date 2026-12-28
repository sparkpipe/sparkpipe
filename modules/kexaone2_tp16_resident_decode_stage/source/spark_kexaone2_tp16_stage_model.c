#include "sparkpipe/spark_kexaone2_tp16_stage_model.h"
#include "gemma4_stage.h"

static uint32_t Kexaone2LayerWindow(uint32_t index)
{
	return index == 0u ? 0u : index == 1u ? SPARK_KEXAONE2_TP16_STAGE_WIDE_WINDOW :
		(index % 4u == 1u) ? 0u : SPARK_KEXAONE2_TP16_STAGE_WINDOW;
}

static float Kexaone2LayerSwigluLimit(uint32_t index) { return index >= 62u ? 7.0f : (float)INFINITY; }

#if !defined(KEXAONE2_TP_DEGREE)
#error "KEXAONE2_TP_DEGREE must name the rank count of this build"
#endif

static const GemmaConfig kKexaone2Cfg =
{
	.tp_degree = KEXAONE2_TP_DEGREE, .hidden = SPARK_KEXAONE2_TP16_STAGE_HIDDEN,
		.layers = SPARK_KEXAONE2_TP16_STAGE_LAYERS,
	.vocab = 153600u, .period = 4u, .phase = 1u, .sliding_heads = SPARK_KEXAONE2_TP16_STAGE_HEADS,
		.full_heads = SPARK_KEXAONE2_TP16_STAGE_HEADS,
	.sliding_kv_heads = SPARK_KEXAONE2_TP16_STAGE_KV_HEADS, .sliding_dim = SPARK_KEXAONE2_TP16_STAGE_HEAD_DIM,
	.full_kv_heads = SPARK_KEXAONE2_TP16_STAGE_KV_HEADS, .full_dim = SPARK_KEXAONE2_TP16_STAGE_HEAD_DIM,
	.window = SPARK_KEXAONE2_TP16_STAGE_WINDOW, .page_slots = SPARK_KEXAONE2_TP16_STAGE_PAGE_SLOTS,
	.experts = 256u, .local_experts = 256u, .top_k = 8u, .moe_inter = 2048u / KEXAONE2_TP_DEGREE,
		.first_moe_layer = 2u,
	.untied_head = 1u, .moe = 1u, .norm_round_first = 1u, .qk_norm_weighted = 1u, .value_norm = 0u, .full_rope = 0u,
		.gelu_mlp = 0u, .layer_scalar = 0u, .pre_norm = 1u, .sigmoid_router = 1u, .router_float = 1u, .layer_table = 1u,
	.sliding_theta = 1000000.0f, .full_theta = 1000000.0f, .embed_scale = 1.0f, .norm_epsilon = 1e-5f,
		.post_epsilon = 1e-6f,
	.query_multiply = 1.0f, .attention_scale = 0.08838834764831845f, .routed_scale = 2.5f, .full_rope_scale = 1.0f,
	.layer_window = Kexaone2LayerWindow, .layer_swiglu_limit = Kexaone2LayerSwigluLimit,
	.tag = "sparkpipe_kexaone2", .name = "k-exaone-2.0", .report_tag = "KEXAONE2-STATE"
};

GEMMA_DEFINE_STAGE(Kexaone2, kKexaone2Cfg, "sparkpipe_kexaone2", "k-exaone-2.0", SparkKexaone2Tp16StageModel)
