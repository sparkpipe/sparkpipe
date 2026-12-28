#include "sparkpipe/spark_laguna_tp16_stage_model.h"
#include "gemma4_stage.h"

static const GemmaConfig kLagunaCfg = {
	LAGUNA_TP_DEGREE, 3072u, SPARK_LAGUNA_TP16_STAGE_LAYERS, 100352u, SPARK_LAGUNA_TP16_STAGE_PERIOD, 0,
	SPARK_LAGUNA_TP16_STAGE_SLIDING_HEADS, SPARK_LAGUNA_TP16_STAGE_FULL_HEADS,
	SPARK_LAGUNA_TP16_STAGE_KV_HEADS, SPARK_LAGUNA_TP16_STAGE_HEAD_DIM,
	SPARK_LAGUNA_TP16_STAGE_KV_HEADS, SPARK_LAGUNA_TP16_STAGE_HEAD_DIM,
	512u, 0, 64u, 256u, 256u / LAGUNA_TP_DEGREE, 10u, 1024u, 64u, 1u,
	.untied_head = 1u, 1u, 1u,
	.norm_round_first = 1u,
	.qk_norm_weighted = 1u, .value_norm = 0u,
	.full_rope = 1u, .gelu_mlp = 0u, .layer_scalar = 0u, .pre_norm = 1u, .sigmoid_router = 1u, .router_float = 0u,
	.sliding_theta = 10000.0f, 500000.0f, 1.0f,
	.norm_epsilon = 1e-6f, .post_epsilon = 1e-6f, .query_multiply = 1.0f, .attention_scale = 0.08838834764831845f,
	.routed_scale = 2.5f, 1.4852030263919618f, 128.0f, 8192.0f, 32.0f, 1.0f,
	.tag = "sparkpipe_laguna", "laguna-s-2.1", "LAGUNA-STATE"
};

GEMMA_DEFINE_STAGE(
	Laguna,
	kLagunaCfg,
	"sparkpipe_laguna",
	"laguna-s-2.1",
	SparkLagunaTp16StageModel
)
