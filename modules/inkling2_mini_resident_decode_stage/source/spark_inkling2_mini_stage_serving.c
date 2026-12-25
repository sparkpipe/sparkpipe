#include "sparkpipe/spark_inkling2_mini_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef INKLING2_MINI_CONTRACT_SHA256
#error "INKLING2_MINI_CONTRACT_SHA256 must identify the model contract"
#endif

static void Inkling2MiniServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitFull(kv, tp_rank, tp_degree,
		(uint64_t)SPARK_INKLING2_MINI_STAGE_PAGE_SLOTS * SPARK_INKLING2_MINI_STAGE_SLOT_BYTES,
		SPARK_INKLING2_MINI_STAGE_LOGICAL_LAYERS,
		SPARK_INKLING2_MINI_STAGE_KV_HEADS,
		SPARK_INKLING2_MINI_STAGE_HEAD_DIM,
		SPARK_INKLING2_MINI_STAGE_HEAD_DIM);
}

static uint32_t Inkling2MiniServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return SparkStageCollectiveWidthRows(rows, SPARK_INKLING2_MINI_STAGE_HIDDEN, SPARK_INKLING2_MINI_STAGE_HIDDEN);
}

static const SparkStageServingModel Inkling2MiniStageServing =
{
	.adapter_id = "inkling2_mini-tp1",
	.model_id = "thinkingmachines/Inkling-2-Mini",
	.model_revision = "inkling2_mini-tp1",
	.program = "inkling2_mini",
	.contract_sha256 = INKLING2_MINI_CONTRACT_SHA256,
	.module_tag = "inkling2_mini_stage",
	.runner_model = SparkInkling2MiniStageModel,
	.tp_degree = SPARK_INKLING2_MINI_STAGE_TP_DEGREE,
	.layer_count = SPARK_INKLING2_MINI_STAGE_LAYERS,
	.hidden = SPARK_INKLING2_MINI_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_BF16,
	.expert_weight_codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.tree_slot_grain = SPARK_INKLING2_MINI_STAGE_TP_DEGREE,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.cache_block_token_count = SPARK_INKLING2_MINI_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Inkling2MiniServingKvLayout,
	.collective_sequences = Inkling2MiniServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(Inkling2MiniStageServing)
