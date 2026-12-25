#include "sparkpipe/spark_gemma4_26b_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(GEMMA4_26B_CONTRACT_SHA256) || !defined(GEMMA4_26B_TP_DEGREE) || !defined(GEMMA4_26B_ADAPTER_ID) || !defined(GEMMA4_26B_MODULE_TAG)
#error "GEMMA4_26B_CONTRACT_SHA256, GEMMA4_26B_TP_DEGREE, GEMMA4_26B_ADAPTER_ID and GEMMA4_26B_MODULE_TAG must identify this build"
#endif

static void Gemma4_26bServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitFull(kv, tp_rank, tp_degree, (uint64_t)SPARK_GEMMA4_26B_STAGE_PAGE_SLOTS * SPARK_GEMMA4_26B_STAGE_SLIDING_SLOT_BYTES,
		SPARK_GEMMA4_26B_STAGE_SLIDING_LAYERS, SPARK_GEMMA4_26B_STAGE_SLIDING_KV_HEADS, SPARK_GEMMA4_26B_STAGE_SLIDING_DIM, SPARK_GEMMA4_26B_STAGE_SLIDING_DIM);
	SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR,
		(uint64_t)SPARK_GEMMA4_26B_STAGE_PAGE_SLOTS * SPARK_GEMMA4_26B_STAGE_FULL_SLOT_BYTES, SPARK_GEMMA4_26B_STAGE_FULL_LAYERS);
}

#if defined(GEMMA4_26B_LINEAR_CODEC)
enum { G4_26_LC = GEMMA4_26B_LINEAR_CODEC };
#else
enum { G4_26_LC = SPARK_WEIGHT_CODEC_BF16 };
#endif
#if defined(GEMMA4_26B_EXPERT_CODEC)
enum { G4_26_EC = GEMMA4_26B_EXPERT_CODEC };
#else
enum { G4_26_EC = SPARK_WEIGHT_CODEC_BF16 };
#endif

static uint32_t Gemma4_26bServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{ (void)tp_degree; return SparkStageCollectiveWidthRows(rows, SPARK_GEMMA4_26B_STAGE_FULL_FUSED_WIDTH, SPARK_GEMMA4_26B_STAGE_HIDDEN); }

static const SparkStageServingModel Gemma4_26bStageServing =
{
	.adapter_id = GEMMA4_26B_ADAPTER_ID, .model_id = "google/gemma-4-26B-A4B-it", .model_revision = GEMMA4_26B_ADAPTER_ID,
	.program = "gemma4_26b", .contract_sha256 = GEMMA4_26B_CONTRACT_SHA256, .module_tag = GEMMA4_26B_MODULE_TAG,
	.runner_model = SparkGemma4_26bStageModel, .tp_degree = GEMMA4_26B_TP_DEGREE,
	.layer_count = SPARK_GEMMA4_26B_STAGE_LAYERS, .hidden = SPARK_GEMMA4_26B_STAGE_HIDDEN,
	.linear_weight_codec = G4_26_LC, .expert_weight_codec = G4_26_EC, .max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE, .speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = GEMMA4_26B_TP_DEGREE, .cache_block_token_count = SPARK_GEMMA4_26B_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u, .kv_layout = Gemma4_26bServingKvLayout, .collective_sequences = Gemma4_26bServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(Gemma4_26bStageServing)
