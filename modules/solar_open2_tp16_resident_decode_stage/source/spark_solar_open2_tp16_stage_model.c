#include "sparkpipe/spark_solar_open2_tp16_stage_model.h"
#include "ling_stage.h"

static const LingConfig kSolarOpen2Cfg = {
	SOLAR_OPEN2_TP_DEGREE, SPARK_SOLAR_OPEN2_TP16_STAGE_HIDDEN, SPARK_SOLAR_OPEN2_TP16_STAGE_LAYERS, 196608u,
	SPARK_SOLAR_OPEN2_TP16_STAGE_PERIOD,
	.kda_heads = 64u, 128u, 128u, 4u,
	.gqa_heads = SPARK_SOLAR_OPEN2_TP16_STAGE_HEADS, SPARK_SOLAR_OPEN2_TP16_STAGE_KV_HEADS,
	SPARK_SOLAR_OPEN2_TP16_STAGE_HEAD_DIM, 320u, 320u, 8u, 1u, 1u,
	1280u / SOLAR_OPEN2_TP_DEGREE, (1280u / SOLAR_OPEN2_TP_DEGREE + 63u) / 64u * 64u, 256u, 64u,
	.attention = LING_ATTENTION_GQA, .norm_round_first = 1u, .kda_doubled_beta = 1u, .kda_conv_rounded_sum = 1u,
	.kda_norm_round_once = 1u, .ffn_silu_rounded = 1u, .expert_weight_after_down = 1u,
	-5.0f, 0, 1.0f, .norm_epsilon = 1e-5f,
	.tag = "sparkpipe_solar_open2", "solar-open-2", "SOLAR-OPEN2-STATE"
};

LING_DEFINE_STAGE(
	SolarOpen2,
	kSolarOpen2Cfg,
	"sparkpipe_solar_open2",
	"solar-open-2",
	SparkSolarOpen2StageModel
)
