#include "sparkpipe/spark_ling3_stage_model.h"
#include "ling_stage.h"

#if defined(LING33_FLASH) || defined(LING31_FLASH) || defined(LINGSANTE31_FLASH) || defined(LINGSANTE31_FLASH_MXFP4)
#if defined(LING33_FLASH)
static float LingRoutedLimit(uint32_t layer) { return layer >= 64u ? 10.0f : 0.0f; }
#define L3_THETA 20000000.0f
#define L3_TAG "sparkpipe_ling33_flash"
#define L3_NAME "ling-3.3-flash"
#define L3_REP "LING33_FLASH-STATE"
#else
static float LingRoutedLimit(uint32_t layer) { return layer >= 65u ? 10.0f : 0.0f; }
#define L3_THETA 6000000.0f
#if defined(LINGSANTE31_FLASH_MXFP4)
#define L3_TAG "sparkpipe_lingsante31_flash_mxfp4"
#define L3_NAME "lingsante-3.1-flash-mxfp4"
#define L3_REP "LINGSANTE31_FLASH_MXFP4-STATE"
#elif defined(LINGSANTE31_FLASH)
#define L3_TAG "sparkpipe_lingsante31_flash"
#define L3_NAME "lingsante-3.1-flash"
#define L3_REP "LINGSANTE31_FLASH-STATE"
#else
#define L3_TAG "sparkpipe_ling31"
#define L3_NAME "ling-3.1-flash"
#define L3_REP "LING31-STATE"
#endif
#endif
static float LingSharedLimit(uint32_t layer) { return layer >= 64u ? 10.0f : 0.0f; }
enum { L3_PH = 7u, L3_DL = 4u, L3_KH = 64u, L3_QL = 1536u, L3_MI = 1280u };
#else
static float LingRoutedLimit(uint32_t layer) { return layer >= 35u ? 4.0f : 0.0f; }
static float LingSharedLimit(uint32_t layer) { return layer >= 40u ? 7.0f : layer >= 34u ? 5.0f : 0.0f; }
#define L3_THETA 6000000.0f
enum { L3_PH = 5u, L3_DL = 2u, L3_KH = 32u, L3_QL = 0u, L3_MI = 768u };
#if defined(LING32_AIR)
#define L3_TAG "sparkpipe_ling32_air"
#define L3_NAME "ling-3.2-air"
#define L3_REP "LING32_AIR-STATE"
#elif defined(LINGSANTE31_AIR_MXFP4)
#define L3_TAG "sparkpipe_lingsante31_air_mxfp4"
#define L3_NAME "lingsante-3.1-air-vl-mxfp4"
#define L3_REP "LINGSANTE31_AIR_MXFP4-STATE"
#elif defined(LINGSANTE31_AIR_BF16)
#define L3_TAG "sparkpipe_lingsante31_air_bf16"
#define L3_NAME "lingsante-3.1-air-vl"
#define L3_REP "LINGSANTE31_AIR_BF16-STATE"
#else
#define L3_TAG "sparkpipe_ling3"
#define L3_NAME "ling-3.0-flash"
#define L3_REP "LING3-STATE"
#endif
#endif

static const LingConfig kLing3Cfg = {
	LING3_TP_DEGREE, SPARK_LING3_STAGE_HIDDEN, SPARK_LING3_STAGE_LAYERS, 157184u, SPARK_LING3_STAGE_PERIOD, L3_PH,
	L3_DL, L3_KH, 128u, 0, 4u, L3_KH, 128u, SPARK_LING3_STAGE_ROPE, 128u, SPARK_LING3_STAGE_LATENT, L3_QL,
	.experts = 512u, 512u / LING3_TP_DEGREE, 8u, 8u, 4u, L3_MI, (L3_MI / LING3_TP_DEGREE + 63u) / 64u * 64u,
	256u, 64u, .attention = LING_ATTENTION_MLA, .norm_round_first = 1u, .kda_doubled_beta = 0u,
	.kda_conv_rounded_sum = 0u, .kda_norm_round_once = 1u, .ffn_silu_rounded = 1u, .expert_weight_after_down = 1u,
	-5.0f, L3_THETA, 2.5f, .norm_epsilon = LG_EPSILON,
	LingRoutedLimit, LingSharedLimit, L3_TAG, L3_NAME, L3_REP
};

LING_DEFINE_STAGE(Ling3, kLing3Cfg, L3_TAG, L3_NAME, SparkLing3StageModel)
