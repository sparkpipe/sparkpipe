#include "sparkpipe/spark_step5_preview_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(STEP5_PREVIEW_CONTRACT_SHA256) || !defined(STEP5_PREVIEW_ADAPTER_ID) || !defined(STEP5_PREVIEW_MODULE_TAG)
#error "STEP5_PREVIEW_CONTRACT_SHA256, STEP5_PREVIEW_ADAPTER_ID and STEP5_PREVIEW_MODULE_TAG must identify the Step 5 build"
#endif

static void Step5PreviewServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitFull(kv, tp_rank, tp_degree,
		(uint64_t)SPARK_STEP5_PREVIEW_STAGE_PAGE_SLOTS * SPARK_STEP5_PREVIEW_STAGE_SLOT_BYTES,
		SPARK_STEP5_PREVIEW_STAGE_LAYERS,
		SPARK_STEP5_PREVIEW_STAGE_LOCAL_KV_HEADS,
		SPARK_STEP5_PREVIEW_STAGE_HEAD_DIM,
		SPARK_STEP5_PREVIEW_STAGE_HEAD_DIM); SparkStageKvSetShard(kv, 1u, 0u, 1u);
}

static uint32_t Step5PreviewServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return SparkStageCollectiveWidthRows(rows, SPARK_STEP5_PREVIEW_STAGE_HIDDEN, SPARK_STEP5_PREVIEW_STAGE_HIDDEN);
}

static const SparkStageServingModel Step5PreviewStageServing =
{
	.adapter_id = STEP5_PREVIEW_ADAPTER_ID,
	.model_id = "stepfun-ai/Step-5-Preview-FP8",
	.model_revision = STEP5_PREVIEW_ADAPTER_ID,
	.program = "step5_preview",
	.contract_sha256 = STEP5_PREVIEW_CONTRACT_SHA256,
	.module_tag = STEP5_PREVIEW_MODULE_TAG,
	.runner_model = SparkStep5PreviewStageModel,
	.tp_degree = SPARK_STEP5_PREVIEW_STAGE_TP_DEGREE,
	.layer_count = SPARK_STEP5_PREVIEW_STAGE_LAYERS,
	.hidden = SPARK_STEP5_PREVIEW_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_BF16,
	.expert_weight_codec = SPARK_WEIGHT_CODEC_FP8_E4M3,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.tree_slot_grain = 1u,
	.speculative_tokens = SPARK_STEP5_PREVIEW_STAGE_MTP_LAYERS,
	.cache_block_token_count = SPARK_STEP5_PREVIEW_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Step5PreviewServingKvLayout,
	.collective_sequences = Step5PreviewServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(Step5PreviewStageServing)
