#include "sparkpipe/spark_solar_open2_tp16_stage_model.h"
#include "ling_stage.h"

#if !defined(SOLAR_OPEN2_TP_DEGREE)
#error "SOLAR_OPEN2_TP_DEGREE must name the rank count of this build"
#endif

static const LingConfig kSolarOpen2Cfg =
{
	.tp_degree = SOLAR_OPEN2_TP_DEGREE, .hidden = SPARK_SOLAR_OPEN2_TP16_STAGE_HIDDEN,
		.layers = SPARK_SOLAR_OPEN2_TP16_STAGE_LAYERS,
	.vocab = 196608u, .period = SPARK_SOLAR_OPEN2_TP16_STAGE_PERIOD, .phase = 0u, .dense_layers = 0u,
	.kda_heads = 64u, .kda_dim = 128u, .kda_rank = 128u, .conv = 4u,
	.gqa_heads = SPARK_SOLAR_OPEN2_TP16_STAGE_HEADS, .gqa_kv_heads = SPARK_SOLAR_OPEN2_TP16_STAGE_KV_HEADS,
		.gqa_head_dim = SPARK_SOLAR_OPEN2_TP16_STAGE_HEAD_DIM,
	.experts = 320u, .local_experts = 320u, .top_k = 8u, .groups = 1u, .topk_groups = 1u,
	.moe_inter = 1280u / SOLAR_OPEN2_TP_DEGREE,
	.shared_rows = (1280u / SOLAR_OPEN2_TP_DEGREE + 63u) / 64u * 64u,
	.verify_rows = SPARK_SOLAR_OPEN2_TP16_VERIFY_ROWS, .page_slots = SPARK_SOLAR_OPEN2_TP16_STAGE_PAGE_SLOTS,
	.attention = LING_ATTENTION_GQA, .norm_round_first = 1u, .kda_doubled_beta = 1u, .kda_conv_rounded_sum = 1u,
	.kda_norm_round_once = 1u, .ffn_silu_rounded = 1u, .expert_weight_after_down = 1u,
	.kda_lower_bound = -5.0f, .route_scale = 1.0f, .norm_epsilon = 1e-5f,
	.tag = "sparkpipe_solar_open2", .name = "solar-open-2", .report_tag = "SOLAR-OPEN2-STATE"
};

LING_DEFINE_STAGE(SolarOpen2, kSolarOpen2Cfg, "sparkpipe_solar_open2", "solar-open-2", SparkSolarOpen2StageModel)
