#include "sparkpipe/spark_minimax_m31_flash_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef MINIMAX_M31_FLASH_CONTRACT_SHA256
#error "MINIMAX_M31_FLASH_CONTRACT_SHA256 must identify the model contract"
#endif
#ifndef MINIMAX_M31_FLASH_ADAPTER_ID
#error "MINIMAX_M31_FLASH_ADAPTER_ID must identify the adapter"
#endif
#ifndef MINIMAX_M31_FLASH_MODULE_TAG
#error "MINIMAX_M31_FLASH_MODULE_TAG must identify the module tag"
#endif

static void MinimaxM31FlashServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitFull(kv, tp_rank, tp_degree,
		(uint64_t)SPARK_MINIMAX_M31_FLASH_STAGE_PAGE_SLOTS * SPARK_MINIMAX_M31_FLASH_STAGE_KV_SLOT_BYTES,
		SPARK_MINIMAX_M31_FLASH_STAGE_LAYERS,
		SPARK_MINIMAX_M31_FLASH_STAGE_KV_HEADS,
		SPARK_MINIMAX_M31_FLASH_STAGE_HEAD_DIM,
		SPARK_MINIMAX_M31_FLASH_STAGE_HEAD_DIM);
	SparkStageKvSetShard(kv, 1u, 0u, 1u);
	SparkStageKvSetIndex(kv,
		(uint64_t)SPARK_MINIMAX_M31_FLASH_STAGE_PAGE_SLOTS * SPARK_MINIMAX_M31_FLASH_STAGE_INDEX_SLOT_BYTES,
		SPARK_MINIMAX_M31_FLASH_STAGE_LAYERS,
		SPARK_MINIMAX_M31_FLASH_STAGE_HEAD_DIM,
		sizeof(uint16_t));
}

static const SparkStageServingModel MinimaxM31FlashStageServing =
{
	.adapter_id = MINIMAX_M31_FLASH_ADAPTER_ID,
	.model_id = "MiniMaxAI/MiniMax-M3.1-Flash",
	.model_revision = MINIMAX_M31_FLASH_ADAPTER_ID,
	.program = "minimax_m31_flash",
	.contract_sha256 = MINIMAX_M31_FLASH_CONTRACT_SHA256,
	.module_tag = MINIMAX_M31_FLASH_MODULE_TAG,
	.runner_model = SparkMinimaxM31FlashStageModel,
	.tp_degree = SPARK_MINIMAX_M31_FLASH_STAGE_TP_DEGREE,
	.layer_count = SPARK_MINIMAX_M31_FLASH_STAGE_LAYERS,
	.hidden = SPARK_MINIMAX_M31_FLASH_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_FP8_E4M3,
	.expert_weight_codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.tree_slot_grain = 1u,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.cache_block_token_count = SPARK_MINIMAX_M31_FLASH_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = MinimaxM31FlashServingKvLayout,
	.collective_sequences = SparkStageCollectiveDoubleRows,
};

SPARK_STAGE_SERVING_EXPORT(MinimaxM31FlashStageServing)
