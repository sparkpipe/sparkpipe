#include "sparkpipe/spark_inkling2_small_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(INKLING2_SMALL_TP16_CONTRACT_SHA256) || !defined(INKLING2_SMALL_ADAPTER_ID) || !defined(INKLING2_SMALL_MODULE_TAG)
#error "INKLING2_SMALL_TP16_CONTRACT_SHA256, INKLING2_SMALL_ADAPTER_ID and INKLING2_SMALL_MODULE_TAG must name this build"
#endif

static void Inkling2SmallTp16ServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitFull(kv, tp_rank, tp_degree,
		(uint64_t)SPARK_INKLING2_SMALL_TP16_STAGE_PAGE_SLOTS * SPARK_INKLING2_SMALL_TP16_STAGE_SLOT_BYTES,
		SPARK_INKLING2_SMALL_TP16_STAGE_LAYERS,
		SPARK_INKLING2_SMALL_TP16_STAGE_LOCAL_KV_HEADS,
		SPARK_INKLING2_SMALL_TP16_STAGE_HEAD_DIM,
		SPARK_INKLING2_SMALL_TP16_STAGE_HEAD_DIM);
	SparkStageKvSetShard(kv, 1u, 0u, 1u);
}

static uint32_t Inkling2SmallTp16ServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return SparkStageCollectiveWidthRows(rows, SPARK_INKLING2_SMALL_TP16_STAGE_HIDDEN, SPARK_INKLING2_SMALL_TP16_STAGE_HIDDEN);
}

static const SparkStageServingModel Inkling2SmallTp16StageServing =
{
	.adapter_id = INKLING2_SMALL_ADAPTER_ID,
	.model_id = "thinkingmachines/Inkling-2-Small",
	.model_revision = "inkling2_small-tp16",
	.program = "inkling2_small",
	.contract_sha256 = INKLING2_SMALL_TP16_CONTRACT_SHA256,
	.module_tag = INKLING2_SMALL_MODULE_TAG,
	.runner_model = SparkInkling2SmallTp16StageModel,
	.tp_degree = SPARK_INKLING2_SMALL_TP16_STAGE_TP_DEGREE,
	.layer_count = SPARK_INKLING2_SMALL_TP16_STAGE_LAYERS,
	.hidden = SPARK_INKLING2_SMALL_TP16_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_BF16,
	.expert_weight_codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.tree_slot_grain = 1u,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.cache_block_token_count = SPARK_INKLING2_SMALL_TP16_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Inkling2SmallTp16ServingKvLayout,
	.collective_sequences = Inkling2SmallTp16ServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(Inkling2SmallTp16StageServing)
