#include "sparkpipe/spark_gemma4_26b_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifdef SPARK_STAGE_LINK_MODEL
#include "gemma4_stage.h"

static const GemmaConfig kGemma4_26bCfg = {
	GEMMA4_26B_TP_DEGREE, 2816u, SPARK_GEMMA4_26B_STAGE_LAYERS, 262144u, SPARK_GEMMA4_26B_STAGE_PERIOD, 5u, 16u, 16u,
	SPARK_GEMMA4_26B_STAGE_SLIDING_KV_HEADS, SPARK_GEMMA4_26B_STAGE_SLIDING_DIM,
	SPARK_GEMMA4_26B_STAGE_FULL_KV_HEADS, SPARK_GEMMA4_26B_STAGE_FULL_DIM,
	1024u, 64u, 64u, 128u, 128u / GEMMA4_26B_TP_DEGREE, 8u, 704u,
	.key_is_value = 1u, .moe = 1u, .norm_round_first = 0u, .qk_norm_weighted = 1u, .value_norm = 1u,
	.full_rope = 1u, .gelu_mlp = 1u, .layer_scalar = 1u, .pre_norm = 0u, .sigmoid_router = 0u, .router_float = 0u,
	.sliding_theta = 10000.0f, 1000000.0f, 53.0f, 30.0f, 0,
	.norm_epsilon = 1e-6f, .post_epsilon = 1e-6f, .query_multiply = 1.0f, .attention_scale = 1.0f,
	.routed_scale = 1.0f, 1.0f,
	.tag = "sparkpipe_gemma4_26b", "gemma4-26b-a4b", "GEMMA4_26B-STATE"
};

GEMMA_DEFINE_STAGE(
	Gemma4_26b,
	kGemma4_26bCfg,
	"sparkpipe_gemma4_26b",
	"gemma4-26b-a4b",
	SparkGemma4_26bStageModel
)
#endif


SPARK_STAGE_KV_SPLIT_FN(Gemma26bKvLayout,
	(uint64_t)64u * SPARK_GEMMA4_26B_STAGE_SLIDING_SLOT_BYTES,
	SPARK_GEMMA4_26B_STAGE_SLIDING_LAYERS, SPARK_GEMMA4_26B_STAGE_SLIDING_KV_HEADS,
	SPARK_GEMMA4_26B_STAGE_SLIDING_DIM, SPARK_GEMMA4_26B_STAGE_SLIDING_DIM,
	(uint64_t)64u * SPARK_GEMMA4_26B_STAGE_FULL_SLOT_BYTES,
	SPARK_GEMMA4_26B_STAGE_FULL_LAYERS)

SPARK_STAGE_COLLECTIVE_WIDTH_FN(Gemma26bCollectiveSeqs, 9216u,
	2816u)

SPARK_STAGE_SERVING_STD_2K(
	GEMMA4_26B_ADAPTER_ID,
	"google/gemma-4-26B-A4B-it",
	GEMMA4_26B_ADAPTER_ID,
	"gemma4_26b",
	GEMMA4_26B_CONTRACT_SHA256,
	GEMMA4_26B_MODULE_TAG,
	SparkGemma4_26bStageModel,
	GEMMA4_26B_TP_DEGREE,
	SPARK_GEMMA4_26B_STAGE_LAYERS,
	2816u,
	GEMMA4_26B_LINEAR_CODEC,
	GEMMA4_26B_EXPERT_CODEC,
	GEMMA4_26B_TP_DEGREE,
	64u,
	Gemma26bKvLayout,
	Gemma26bCollectiveSeqs
)
