#include "sparkpipe/spark_kexaone2_tp16_stage_model.h"
#include "gemma4_stage.h"

static uint32_t Kexaone2LayerWindow(uint32_t index)
{
	return !index ? 0u : index == 1u ? SPARK_KEXAONE2_TP16_STAGE_WIDE_WINDOW
		: (index % 4u == 1u) ? 0u : SPARK_KEXAONE2_TP16_STAGE_WINDOW;
}

static float Kexaone2LayerSwigluLimit(uint32_t index)
{
	return index >= 62u ? 7.0f : (float)INFINITY;
}

static const GemmaConfig kKexaone2Cfg = {
	KEXAONE2_TP_DEGREE, 6144u, SPARK_KEXAONE2_TP16_STAGE_LAYERS, 153600u, 4u, 1u,
	SPARK_KEXAONE2_TP16_STAGE_HEADS, SPARK_KEXAONE2_TP16_STAGE_HEADS, SPARK_KEXAONE2_TP16_STAGE_KV_HEADS,
	SPARK_KEXAONE2_TP16_STAGE_HEAD_DIM, SPARK_KEXAONE2_TP16_STAGE_KV_HEADS, SPARK_KEXAONE2_TP16_STAGE_HEAD_DIM,
	SPARK_KEXAONE2_TP16_STAGE_WINDOW, 0, 64u, 256u, 256u, 8u, 2048u / KEXAONE2_TP_DEGREE, 0, 2u,
	.untied_head = 1u, 1u, 0, .norm_round_first = 1u, .qk_norm_weighted = 1u, .value_norm = 0u,
	.full_rope = 0u, .gelu_mlp = 0u, .layer_scalar = 0u, .pre_norm = 1u, .sigmoid_router = 1u, .router_float = 1u,
	1u, 0, 1000000.0f, 1000000.0f, 1.0f,
	.norm_epsilon = 1e-5f, .post_epsilon = 1e-6f, .query_multiply = 1.0f, .attention_scale = 0.08838834764831845f,
	.routed_scale = 2.5f, 1.0f,
	.layer_window = Kexaone2LayerWindow, Kexaone2LayerSwigluLimit, "sparkpipe_kexaone2", "k-exaone-2.0",
	"KEXAONE2-STATE"
};

GEMMA_DEFINE_STAGE(Kexaone2, kKexaone2Cfg, "sparkpipe_kexaone2", "k-exaone-2.0", SparkKexaone2Tp16StageModel)
