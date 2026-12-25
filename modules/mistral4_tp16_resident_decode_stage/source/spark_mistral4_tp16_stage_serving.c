#include "sparkpipe/spark_mistral4_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef MISTRAL4_1T_CONTRACT_SHA256
#error "MISTRAL4_1T_CONTRACT_SHA256 must identify the pack contract"
#endif
#ifndef MISTRAL4_1T_MODEL_REVISION
#error "MISTRAL4_1T_MODEL_REVISION must name the checkpoint revision"
#endif
#ifndef MISTRAL4_1T_EXPERT_CODEC
#error "MISTRAL4_1T_EXPERT_CODEC must name the routed-expert weight codec of the packs this build serves"
#endif
#if !defined(MISTRAL4_1T_ADAPTER_ID) || !defined(MISTRAL4_1T_MODEL_ID) || !defined(MISTRAL4_1T_MODULE_TAG)
#error "MISTRAL4_1T_ADAPTER_ID, MISTRAL4_1T_MODEL_ID and MISTRAL4_1T_MODULE_TAG must name this build's adapter, served model and KV label"
#endif

static void Mistral4Tp16ServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitCompressed(kv, tp_rank, tp_degree, SPARK_STAGE_KV_REGION_PAGE_MAJOR,
		(uint64_t)SPARK_MISTRAL4_TP16_STAGE_PAGE_SLOTS * SPARK_MISTRAL4_TP16_STAGE_KV_SLOT_BYTES,
		SPARK_MISTRAL4_TP16_STAGE_SLOT, SPARK_MISTRAL4_TP16_STAGE_UNIQUE_KV_LAYERS,
		SPARK_MISTRAL4_TP16_STAGE_LATENT, SPARK_MISTRAL4_TP16_STAGE_ROPE, 0u);
	SparkStageKvSetIndex(kv, (uint64_t)SPARK_MISTRAL4_TP16_STAGE_PAGE_SLOTS * SPARK_MISTRAL4_TP16_STAGE_INDEX_SLOT_BYTES,
		SPARK_MISTRAL4_TP16_STAGE_INDEX_LAYERS, SPARK_MISTRAL4_TP16_STAGE_INDEX_DIM, 2u);
}

static const SparkStageServingModel Mistral4Tp16StageServing =
{
	.adapter_id = MISTRAL4_1T_ADAPTER_ID,
	.model_id = MISTRAL4_1T_MODEL_ID,
	.model_revision = MISTRAL4_1T_MODEL_REVISION,
	.program = "mistral4_1t",
	.contract_sha256 = MISTRAL4_1T_CONTRACT_SHA256,
	.module_tag = MISTRAL4_1T_MODULE_TAG,
	.runner_model = SparkMistral4Tp16StageModel,
	.tp_degree = SPARK_MISTRAL4_TP16_STAGE_TP_DEGREE,
	.layer_count = SPARK_MISTRAL4_TP16_STAGE_LAYERS,
	.hidden = SPARK_MISTRAL4_TP16_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_FP8_E4M3,
	.expert_weight_codec = MISTRAL4_1T_EXPERT_CODEC,
	.max_rows = 16384u,
	.verify_rows = 4096u,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = SPARK_MISTRAL4_TP16_STAGE_TP_DEGREE,
	.cache_block_token_count = SPARK_MISTRAL4_TP16_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Mistral4Tp16ServingKvLayout,
	.collective_sequences = SparkStageCollectiveDoubleRows,
};

SPARK_STAGE_SERVING_EXPORT(Mistral4Tp16StageServing)
