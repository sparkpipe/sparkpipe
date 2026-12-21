#include "sparkpipe/spark_gemma4_31b_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(GEMMA4_31B_CONTRACT_SHA256) || !defined(GEMMA4_31B_TP_DEGREE) || !defined(GEMMA4_31B_ADAPTER_ID) || !defined(GEMMA4_31B_MODULE_TAG)
#error "GEMMA4_31B_CONTRACT_SHA256, GEMMA4_31B_TP_DEGREE, GEMMA4_31B_ADAPTER_ID and GEMMA4_31B_MODULE_TAG must identify this build"
#endif

#if defined(GEMMA4_12B)
enum { G4S_H = 3840u, G4S_L = 48u, G4S_SL = 40u, G4S_FL = 8u, G4S_SKV = 8u, G4S_SD = 256u, G4S_FKV = 1u, G4S_FD = 512u, G4S_FUSED = 8704u };
#define G4S_MODEL_ID "google/gemma-4-12B-it"
#define G4S_PROGRAM "gemma4_12b"
#elif defined(DEEPSEEK_PROVER_V2_7B)
enum { G4S_H = 4096u, G4S_L = 30u, G4S_SL = 0u, G4S_FL = 30u, G4S_SKV = 32u, G4S_SD = 128u, G4S_FKV = 32u, G4S_FD = 128u, G4S_FUSED = 12288u };
#define G4S_MODEL_ID "deepseek-ai/DeepSeek-Prover-V2-7B"
#define G4S_PROGRAM "deepseek_prover_v2_7b"
#elif defined(JOYAI_VL_INTERACTION)
enum { G4S_H = 4096u, G4S_L = 36u, G4S_SL = 0u, G4S_FL = 36u, G4S_SKV = 8u, G4S_SD = 128u, G4S_FKV = 8u, G4S_FD = 128u, G4S_FUSED = 6144u };
#define G4S_MODEL_ID "jd-opensource/JoyAI-VL-Interaction"
#define G4S_PROGRAM "joyai_vl"
#else
enum { G4S_H = SPARK_GEMMA4_31B_STAGE_HIDDEN, G4S_L = SPARK_GEMMA4_31B_STAGE_LAYERS, G4S_SL = SPARK_GEMMA4_31B_STAGE_SLIDING_LAYERS, G4S_FL = SPARK_GEMMA4_31B_STAGE_FULL_LAYERS, G4S_SKV = SPARK_GEMMA4_31B_STAGE_SLIDING_KV_HEADS, G4S_SD = SPARK_GEMMA4_31B_STAGE_SLIDING_DIM, G4S_FKV = SPARK_GEMMA4_31B_STAGE_FULL_KV_HEADS, G4S_FD = SPARK_GEMMA4_31B_STAGE_FULL_DIM, G4S_FUSED = SPARK_GEMMA4_31B_STAGE_FULL_FUSED_WIDTH };
#define G4S_MODEL_ID "google/gemma-4-31B-it"
#define G4S_PROGRAM "gemma4_31b"
#endif

static void Gemma4_31bServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	if ( G4S_SL != 0u ) {
		SparkStageKvInitFull(kv, tp_rank, tp_degree, (uint64_t)SPARK_GEMMA4_31B_STAGE_PAGE_SLOTS * G4S_SKV * G4S_SD * 4u, G4S_SL, G4S_SKV, G4S_SD, G4S_SD);
		SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR, (uint64_t)SPARK_GEMMA4_31B_STAGE_PAGE_SLOTS * G4S_FKV * G4S_FD * 4u, G4S_FL);
	} else {
		SparkStageKvInitFull(kv, tp_rank, tp_degree, (uint64_t)SPARK_GEMMA4_31B_STAGE_PAGE_SLOTS * G4S_FKV * G4S_FD * 4u, G4S_FL, G4S_FKV, G4S_FD, G4S_FD);
	}
}

static uint32_t Gemma4_31bServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{ (void)tp_degree; return SparkStageCollectiveWidthRows(rows, G4S_FUSED, G4S_H); }

#if defined(GEMMA4_31B_LINEAR_CODEC)
enum { G4S_LC = GEMMA4_31B_LINEAR_CODEC };
#else
enum { G4S_LC = SPARK_WEIGHT_CODEC_BF16 };
#endif

static const SparkStageServingModel Gemma4_31bStageServing =
{
	.adapter_id = GEMMA4_31B_ADAPTER_ID, .model_id = G4S_MODEL_ID, .model_revision = GEMMA4_31B_ADAPTER_ID,
	.program = G4S_PROGRAM, .contract_sha256 = GEMMA4_31B_CONTRACT_SHA256, .module_tag = GEMMA4_31B_MODULE_TAG,
	.runner_model = SparkGemma4_31bStageModel, .tp_degree = GEMMA4_31B_TP_DEGREE, .layer_count = G4S_L, .hidden = G4S_H,
	.linear_weight_codec = G4S_LC, .expert_weight_codec = G4S_LC, .max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE, .speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = GEMMA4_31B_TP_DEGREE, .cache_block_token_count = SPARK_GEMMA4_31B_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u, .kv_layout = Gemma4_31bServingKvLayout, .collective_sequences = Gemma4_31bServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(Gemma4_31bStageServing)
