#include "sparkpipe/spark_gemma4_31b_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef GEMMA4_31B_LINEAR_CODEC
#define GEMMA4_31B_LINEAR_CODEC SPARK_WEIGHT_CODEC_BF16
#endif

#define G4S_DEF(h, l, sl, fl, skv, sd, fkv, fd, fused, mid, prog) \
	static void Gemma31bKvLayout(uint32_t r, uint32_t d, SparkStageKvConfiguration *kv) \
	{ \
		const uint64_t fp = (uint64_t)64u * (fkv) * (fd) * 4u; \
		if (sl) { \
			SparkStageKvInitFull(kv, r, d, (uint64_t)64u * (skv) * (sd) * 4u, \
				sl, skv, sd, sd); \
			SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR, fp, fl); \
		} else { \
			SparkStageKvInitFull(kv, r, d, fp, fl, fkv, fd, fd); \
		} \
	} \
	SPARK_STAGE_COLLECTIVE_WIDTH_FN(Gemma31bCollectiveSeqs, fused, h) \
	SPARK_STAGE_SERVING_STD_2K(GEMMA4_31B_ADAPTER_ID, mid, GEMMA4_31B_ADAPTER_ID, prog, \
		GEMMA4_31B_CONTRACT_SHA256, GEMMA4_31B_MODULE_TAG, SparkGemma4_31bStageModel, GEMMA4_31B_TP_DEGREE, \
		l, h, GEMMA4_31B_LINEAR_CODEC, GEMMA4_31B_LINEAR_CODEC, GEMMA4_31B_TP_DEGREE, \
		64u, Gemma31bKvLayout, Gemma31bCollectiveSeqs)

#if defined(GEMMA4_12B)
G4S_DEF(3840u, 48u, 40u, 8u, 8u, 256u, 1u, 512u, 8704u, "google/gemma-4-12B-it", "gemma4_12b")
#elif defined(DEEPSEEK_PROVER_V2_7B)
G4S_DEF(4096u, 30u, 0u, 30u, 32u, 128u, 32u, 128u, 12288u, "deepseek-ai/DeepSeek-Prover-V2-7B", "deepseek_prover_v2_7b")
#elif defined(JOYAI_VL_INTERACTION)
G4S_DEF(4096u, 36u, 0u, 36u, 8u, 128u, 8u, 128u, 6144u, "jd-opensource/JoyAI-VL-Interaction", "joyai_vl")
#else
G4S_DEF(5376u, SPARK_GEMMA4_31B_STAGE_LAYERS, SPARK_GEMMA4_31B_STAGE_SLIDING_LAYERS,
	SPARK_GEMMA4_31B_STAGE_FULL_LAYERS, 16u, 256u,
	4u, 512u, 18432u,
	"google/gemma-4-31B-it", "gemma4_31b")
#endif
