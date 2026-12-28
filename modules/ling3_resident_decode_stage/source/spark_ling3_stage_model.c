#include "sparkpipe/spark_ling3_stage_model.h"
#include "ling_stage.h"

#if !defined(LING3_TP_DEGREE)
#error "LING3_TP_DEGREE must name the rank count of this build"
#endif

#if defined(LING31_FLASH) || defined(LINGSANTE31_FLASH) || defined(LINGSANTE31_FLASH_MXFP4)
static float Ling31RoutedLimit(uint32_t layer) { return layer >= 65u ? 10.0f : 0.0f; }
static float Ling31SharedLimit(uint32_t layer) { return layer >= 64u ? 10.0f : 0.0f; }

#ifdef LINGSANTE31_FLASH_MXFP4
#define LING31_TAG "sparkpipe_lingsante31_flash_mxfp4"
#define LING31_NAME "lingsante-3.1-flash-mxfp4"
#define LING31_REPORT "LINGSANTE31_FLASH_MXFP4-STATE"
#elif defined(LINGSANTE31_FLASH)
#define LING31_TAG "sparkpipe_lingsante31_flash"
#define LING31_NAME "lingsante-3.1-flash"
#define LING31_REPORT "LINGSANTE31_FLASH-STATE"
#else
#define LING31_TAG "sparkpipe_ling31"
#define LING31_NAME "ling-3.1-flash"
#define LING31_REPORT "LING31-STATE"
#endif

static const LingConfig kLing3Cfg =
{
	.tp_degree = LING3_TP_DEGREE, .hidden = 4096u, .layers = 72u, .vocab = 157184u, .period = 8u, .phase = 7u,
		.dense_layers = 4u,
	.kda_heads = 64u, .kda_dim = 128u, .conv = 4u, .mla_heads = 64u, .nope = 128u, .rope = 64u, .value_dim = 128u,
		.latent = 512u, .q_lora = 1536u,
	.experts = 512u, .local_experts = 512u / LING3_TP_DEGREE, .top_k = 8u, .groups = 8u, .topk_groups = 4u,
		.moe_inter = 1280u,
	.shared_rows = (1280u / LING3_TP_DEGREE + 63u) / 64u * 64u, .verify_rows = 256u, .page_slots = 64u,
	.attention = LING_ATTENTION_MLA, .norm_round_first = 1u, .kda_doubled_beta = 0u, .kda_conv_rounded_sum = 0u,
		.kda_norm_round_once = 1u, .ffn_silu_rounded = 1u, .expert_weight_after_down = 1u,
	.kda_lower_bound = -5.0f, .rope_theta = 6000000.0f, .route_scale = 2.5f, .norm_epsilon = LG_EPSILON,
	.routed_limit = Ling31RoutedLimit, .shared_limit = Ling31SharedLimit,
	.tag = LING31_TAG, .name = LING31_NAME, .report_tag = LING31_REPORT
};

LING_DEFINE_STAGE(Ling3, kLing3Cfg, LING31_TAG, LING31_NAME, SparkLing3StageModel)
#else
static float Ling3RoutedLimit(uint32_t layer) { return layer >= 35u ? 4.0f : 0.0f; }
static float Ling3SharedLimit(uint32_t layer) { return layer >= 40u ? 7.0f : layer >= 34u ? 5.0f : 0.0f; }

#ifdef LING32_AIR
#define LING3_TAG "sparkpipe_ling32_air"
#define LING3_NAME "ling-3.2-air"
#define LING3_REPORT "LING32_AIR-STATE"
#elif defined(LINGSANTE31_AIR_MXFP4)
#define LING3_TAG "sparkpipe_lingsante31_air_mxfp4"
#define LING3_NAME "lingsante-3.1-air-vl-mxfp4"
#define LING3_REPORT "LINGSANTE31_AIR_MXFP4-STATE"
#elif defined(LINGSANTE31_AIR_BF16)
#define LING3_TAG "sparkpipe_lingsante31_air_bf16"
#define LING3_NAME "lingsante-3.1-air-vl"
#define LING3_REPORT "LINGSANTE31_AIR_BF16-STATE"
#else
#define LING3_TAG "sparkpipe_ling3"
#define LING3_NAME "ling-3.0-flash"
#define LING3_REPORT "LING3-STATE"
#endif

static const LingConfig kLing3Cfg =
{
	.tp_degree = LING3_TP_DEGREE, .hidden = SPARK_LING3_STAGE_HIDDEN, .layers = SPARK_LING3_STAGE_LAYERS,
		.vocab = 157184u,
	.period = SPARK_LING3_STAGE_PERIOD, .phase = 5u, .dense_layers = 2u, .kda_heads = 32u, .kda_dim = 128u,
		.conv = 4u,
	.mla_heads = 32u, .nope = 128u, .rope = SPARK_LING3_STAGE_ROPE, .value_dim = 128u,
		.latent = SPARK_LING3_STAGE_LATENT,
	.experts = 512u, .local_experts = 512u / LING3_TP_DEGREE, .top_k = 8u, .groups = 8u, .topk_groups = 4u,
		.moe_inter = 768u,
	.shared_rows = (768u / LING3_TP_DEGREE + 63u) / 64u * 64u, .verify_rows = SPARK_LING3_STAGE_VERIFY_ROWS,
		.page_slots = SPARK_LING3_STAGE_PAGE_SLOTS,
	.attention = LING_ATTENTION_MLA, .norm_round_first = 1u, .kda_doubled_beta = 0u, .kda_conv_rounded_sum = 0u,
		.kda_norm_round_once = 1u, .ffn_silu_rounded = 1u, .expert_weight_after_down = 1u,
	.kda_lower_bound = -5.0f, .rope_theta = 6000000.0f, .route_scale = 2.5f, .norm_epsilon = LG_EPSILON,
	.routed_limit = Ling3RoutedLimit, .shared_limit = Ling3SharedLimit,
	.tag = LING3_TAG, .name = LING3_NAME, .report_tag = LING3_REPORT
};

LING_DEFINE_STAGE(Ling3, kLing3Cfg, LING3_TAG, LING3_NAME, SparkLing3StageModel)
#endif
