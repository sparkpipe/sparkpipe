#include "sparkpipe/spark_ling3_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

SPARK_STAGE_KV_COMP_FN(Ling3ServingKvLayout, SPARK_STAGE_KV_REGION_LAYER_MAJOR,
	(uint64_t)64u * SPARK_LING3_STAGE_KV_SLOT_BYTES,
	SPARK_LING3_STAGE_LATENT + SPARK_LING3_STAGE_ROPE, SPARK_LING3_STAGE_MLA_LAYERS,
	SPARK_LING3_STAGE_LATENT, SPARK_LING3_STAGE_ROPE)

static uint32_t Ling3CollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	const uint64_t ru = (uint64_t)SPARK_LING3_STAGE_HIDDEN * sizeof(uint16_t) / sizeof(float);
	const uint64_t rh = tp_degree ? (uint64_t)SPARK_LING3_STAGE_MLA_HEADS / tp_degree : 0u;
	const uint64_t pt = ((uint64_t)rows * rh * (SPARK_LING3_STAGE_LATENT + 2u) + ru - 1u) / ru;
	const uint64_t gs = (uint64_t)rows * SparkStageGatherParts(tp_degree,
		(uint32_t)(rh * (SPARK_LING3_STAGE_LATENT + SPARK_LING3_STAGE_ROPE)), SPARK_LING3_STAGE_HIDDEN);
	const uint64_t nd = pt > gs ? pt : gs;
	return (uint32_t)(nd > rows ? nd : rows) + 1u;
}

#define L3_SERVE(mid, rev, prog, lc, ec) \
	SPARK_STAGE_SERVING_DEFINE( \
		LING3_ADAPTER_ID, mid, rev, prog, LING3_CONTRACT_SHA256, LING3_MODULE_TAG, SparkLing3StageModel, \
		LING3_TP_DEGREE, SPARK_LING3_STAGE_LAYERS, SPARK_LING3_STAGE_HIDDEN, lc, ec, 2048u, \
		256u, LING3_TP_DEGREE, SPARK_STAGE_SERVING_SPEC_MAX, 64u, \
		16384u, Ling3ServingKvLayout, Ling3CollectiveSeqs)

#ifdef LINGSANTE31_FLASH_MXFP4
L3_SERVE("lingsante-3.1-flash-mxfp4", "56229393c303", "lingsante31_flash_mxfp4",
	SPARK_WEIGHT_CODEC_FP8_E4M3, SPARK_WEIGHT_CODEC_MXFP4_E2M1)
#elif defined(LINGSANTE31_FLASH)
L3_SERVE("lingsante-3.1-flash", "9d92993a197c", "lingsante31_flash",
	SPARK_WEIGHT_CODEC_FP8_E4M3, SPARK_WEIGHT_CODEC_FP8_E4M3)
#elif defined(LINGSANTE31_AIR_MXFP4)
L3_SERVE("lingsante-3.1-air-vl-mxfp4", "be6dd27338cd", "lingsante31_air_mxfp4",
	SPARK_WEIGHT_CODEC_FP8_E4M3, SPARK_WEIGHT_CODEC_MXFP4_E2M1)
#elif defined(LINGSANTE31_AIR_BF16)
L3_SERVE("lingsante-3.1-air-vl", "1f398c937d60", "lingsante31_air_bf16",
	SPARK_WEIGHT_CODEC_BF16, SPARK_WEIGHT_CODEC_BF16)
#elif defined(LING33_FLASH)
L3_SERVE("inclusionAI/Ling-3.3-flash", "5c2161c2c80b", "ling33_flash",
	SPARK_WEIGHT_CODEC_FP8_E4M3, SPARK_WEIGHT_CODEC_FP8_E4M3)
#elif defined(LING31_FLASH)
L3_SERVE("inclusionAI/Ling-3.1-flash-1019", "2109a6863fb14361eecc346ef98b3db88b8cdaee", "ling31_flash",
	SPARK_WEIGHT_CODEC_FP8_E4M3, SPARK_WEIGHT_CODEC_FP8_E4M3)
#elif defined(LING32_AIR)
L3_SERVE("inclusionAI/Ling-3.2-air", "ff099487f6f57165e6fa9386ad61fddfafc78b76", "ling32_air",
	SPARK_WEIGHT_CODEC_FP8_E4M3, SPARK_WEIGHT_CODEC_FP8_E4M3)
#elif defined(LING3_FIN)
L3_SERVE("inclusionAI/Ling-3.0-flash-Fin", LING3_ADAPTER_ID, "ling3_fin",
	SPARK_WEIGHT_CODEC_BF16, SPARK_WEIGHT_CODEC_BF16)
#else
L3_SERVE("inclusionAI/Ling-3.0-flash", LING3_ADAPTER_ID, "ling3_flash",
	SPARK_WEIGHT_CODEC_BF16, SPARK_WEIGHT_CODEC_BF16)
#endif
