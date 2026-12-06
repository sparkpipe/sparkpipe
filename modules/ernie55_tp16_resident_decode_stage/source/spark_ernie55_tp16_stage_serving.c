#include "sparkpipe/spark_ernie55_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef ERNIE55_FLASH_CONTRACT_SHA256
#error "ERNIE55_FLASH_CONTRACT_SHA256 must identify the pack contract"
#endif
#ifndef ERNIE55_FLASH_MODEL_REVISION
#error "ERNIE55_FLASH_MODEL_REVISION must name the checkpoint revision"
#endif
#ifndef ERNIE55_FLASH_EXPERT_CODEC
#error "ERNIE55_FLASH_EXPERT_CODEC must name the routed-expert weight codec of the packs this build serves"
#endif
#if !defined(ERNIE55_FLASH_ADAPTER_ID) || !defined(ERNIE55_FLASH_MODEL_ID) || !defined(ERNIE55_FLASH_MODULE_TAG)
#error "ERNIE55_FLASH_ADAPTER_ID, ERNIE55_FLASH_MODEL_ID and ERNIE55_FLASH_MODULE_TAG must name this build's adapter, served model and KV label"
#endif

static uint32_t Ernie55Tp16CollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return SparkStageCollectiveWidthRows(rows, SPARK_ERNIE55_TP16_STAGE_HIDDEN * 4u, SPARK_ERNIE55_TP16_STAGE_HIDDEN);
}

static void Ernie55Tp16ServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitCompressed(kv, tp_rank, tp_degree, SPARK_STAGE_KV_REGION_PAGE_MAJOR,
		(uint64_t)SPARK_ERNIE55_TP16_STAGE_PAGE_SLOTS * SPARK_ERNIE55_TP16_STAGE_KV_SLOT_BYTES,
		SPARK_ERNIE55_TP16_STAGE_SLOT, SPARK_ERNIE55_TP16_STAGE_LAYERS,
		SPARK_ERNIE55_TP16_STAGE_LATENT, SPARK_ERNIE55_TP16_STAGE_ROPE, 0u);
	SparkStageKvSetIndex(kv, (uint64_t)SPARK_ERNIE55_TP16_STAGE_PAGE_SLOTS * SPARK_ERNIE55_TP16_STAGE_INDEX_SLOT_BYTES,
		SPARK_ERNIE55_TP16_STAGE_DSA_LAYERS, SPARK_ERNIE55_TP16_STAGE_INDEX_DIM, 2u);
}

static const SparkStageServingModel Ernie55Tp16StageServing =
{
	.adapter_id = ERNIE55_FLASH_ADAPTER_ID,
	.model_id = ERNIE55_FLASH_MODEL_ID,
	.model_revision = ERNIE55_FLASH_MODEL_REVISION,
	.program = "ernie55_flash",
	.contract_sha256 = ERNIE55_FLASH_CONTRACT_SHA256,
	.module_tag = ERNIE55_FLASH_MODULE_TAG,
	.runner_model = SparkErnie55Tp16StageModel,
	.tp_degree = SPARK_ERNIE55_TP16_STAGE_TP_DEGREE,
	.layer_count = SPARK_ERNIE55_TP16_STAGE_LAYERS,
	.hidden = SPARK_ERNIE55_TP16_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_FP8_E4M3,
	.expert_weight_codec = ERNIE55_FLASH_EXPERT_CODEC,
	.max_rows = 16384u,
	.verify_rows = 256u,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = 0u,
	.cache_block_token_count = SPARK_ERNIE55_TP16_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Ernie55Tp16ServingKvLayout,
	.collective_sequences = Ernie55Tp16CollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(Ernie55Tp16StageServing)
