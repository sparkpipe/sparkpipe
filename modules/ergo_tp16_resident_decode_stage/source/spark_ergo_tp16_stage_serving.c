#include "sparkpipe/spark_ergo_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(ERGO_TP16_CONTRACT_SHA256) || !defined(ERGO_ADAPTER_ID) || !defined(ERGO_MODULE_TAG)
#error "ERGO_TP16_CONTRACT_SHA256, ERGO_ADAPTER_ID and ERGO_MODULE_TAG must name this build"
#endif

static void ErgoTp16ServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	const uint64_t page_bytes = (uint64_t)SPARK_ERGO_TP16_STAGE_PAGE_SLOTS * SPARK_ERGO_TP16_STAGE_SLOT_BYTES;
	SparkStageKvInitFull(kv, tp_rank, tp_degree, page_bytes, SPARK_ERGO_TP16_STAGE_SLIDING_LAYERS,
		SPARK_ERGO_TP16_STAGE_KV_HEADS, SPARK_ERGO_TP16_STAGE_HEAD_DIM, SPARK_ERGO_TP16_STAGE_HEAD_DIM);
	SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR, page_bytes, SPARK_ERGO_TP16_STAGE_FULL_LAYERS);
}

static uint32_t ErgoTp16ServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	const uint32_t qkv_rows = SparkStageCollectiveWidthRows(rows, SPARK_ERGO_TP16_STAGE_FUSED_QKV, SPARK_ERGO_TP16_STAGE_HIDDEN);
	const uint32_t moe_rows = rows * 2u;
	(void)tp_degree;
	return moe_rows > qkv_rows ? moe_rows : qkv_rows;
}

static const SparkStageServingModel ErgoTp16StageServing =
{
	.adapter_id = ERGO_ADAPTER_ID,
	.model_id = "Amazon-FMR/Ergo",
	.model_revision = "5700ec7df58e",
	.program = "ergo",
	.contract_sha256 = ERGO_TP16_CONTRACT_SHA256,
	.module_tag = ERGO_MODULE_TAG,
	.runner_model = SparkErgoTp16StageModel,
	.tp_degree = SPARK_ERGO_TP16_STAGE_TP_DEGREE,
	.layer_count = SPARK_ERGO_TP16_STAGE_LAYERS,
	.hidden = SPARK_ERGO_TP16_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_BF16,
	.expert_weight_codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = SPARK_ERGO_TP16_STAGE_TP_DEGREE,
	.cache_block_token_count = SPARK_ERGO_TP16_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = ErgoTp16ServingKvLayout,
	.collective_sequences = ErgoTp16ServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(ErgoTp16StageServing)
