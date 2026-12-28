#include "sparkpipe/spark_gemma4_26b_stage_model.h"
#include "gemma4_stage.h"

static const GemmaConfig kGemma4_26bCfg = {
	GEMMA4_26B_TP_DEGREE,
	2816u,
	SPARK_GEMMA4_26B_STAGE_LAYERS,
	262144u,
	SPARK_GEMMA4_26B_STAGE_PERIOD,
	5u,
	16u,
	16u,
	SPARK_GEMMA4_26B_STAGE_SLIDING_KV_HEADS,
	SPARK_GEMMA4_26B_STAGE_SLIDING_DIM,
	SPARK_GEMMA4_26B_STAGE_FULL_KV_HEADS,
	SPARK_GEMMA4_26B_STAGE_FULL_DIM,
	1024u,
	64u,
	64u,
	128u,
	128u / GEMMA4_26B_TP_DEGREE,
	8u,
	704u,
	.key_is_value = 1u,
	.moe = 1u,
	.qk_norm_weighted = 1u,
	1u,
	1u,
	1u,
	1u,
	.sliding_theta = 10000.0f,
	1000000.0f,
	53.0f,
	30.0f,
	0,
	1e-6f,
	1e-6f,
	1.0f,
	1.0f,
	1.0f,
	1.0f,
	.tag = "sparkpipe_gemma4_26b",
	"gemma4-26b-a4b",
	"GEMMA4_26B-STATE"
};

GEMMA_DEFINE_STAGE(
	Gemma4_26b,
	kGemma4_26bCfg,
	"sparkpipe_gemma4_26b",
	"gemma4-26b-a4b",
	SparkGemma4_26bStageModel
)
