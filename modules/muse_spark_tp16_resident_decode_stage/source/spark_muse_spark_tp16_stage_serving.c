#include "sparkpipe/spark_muse_spark_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(MUSE_SPARK_TP16_CONTRACT_SHA256) || !defined(MUSE_SPARK_ADAPTER_ID) || !defined(MUSE_SPARK_MODULE_TAG)
#error "MUSE_SPARK_TP16_CONTRACT_SHA256, MUSE_SPARK_ADAPTER_ID and MUSE_SPARK_MODULE_TAG must name this build"
#endif

static void MuseSparkTp16ServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	const uint64_t page_bytes = (uint64_t)SPARK_MUSE_SPARK_TP16_STAGE_PAGE_SLOTS * SPARK_MUSE_SPARK_TP16_STAGE_SLOT_BYTES;
	SparkStageKvInitFull(kv, tp_rank, tp_degree, page_bytes,
		SPARK_MUSE_SPARK_TP16_STAGE_SLIDING_LAYERS,
		SPARK_MUSE_SPARK_TP16_STAGE_LOCAL_KV_HEADS,
		SPARK_MUSE_SPARK_TP16_STAGE_HEAD_DIM,
		SPARK_MUSE_SPARK_TP16_STAGE_HEAD_DIM);
	SparkStageKvSetShard(kv, 1u, 0u, 1u);
	SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR, page_bytes, SPARK_MUSE_SPARK_TP16_STAGE_FULL_LAYERS);
}

static uint32_t MuseSparkTp16ServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return SparkStageCollectiveWidthRows(rows, SPARK_MUSE_SPARK_TP16_STAGE_HIDDEN, SPARK_MUSE_SPARK_TP16_STAGE_HIDDEN);
}

static const SparkStageServingModel MuseSparkTp16StageServing =
{
	.adapter_id = MUSE_SPARK_ADAPTER_ID,
	.model_id = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
	.model_revision = MUSE_SPARK_ADAPTER_ID,
	.program = "muse_spark",
	.contract_sha256 = MUSE_SPARK_TP16_CONTRACT_SHA256,
	.module_tag = MUSE_SPARK_MODULE_TAG,
	.runner_model = SparkMuseSparkTp16StageModel,
	.tp_degree = SPARK_MUSE_SPARK_TP16_STAGE_TP_DEGREE,
	.layer_count = SPARK_MUSE_SPARK_TP16_STAGE_LAYERS,
	.hidden = SPARK_MUSE_SPARK_TP16_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_BF16,
	.expert_weight_codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = 1u,
	.cache_block_token_count = SPARK_MUSE_SPARK_TP16_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = MuseSparkTp16ServingKvLayout,
	.collective_sequences = MuseSparkTp16ServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(MuseSparkTp16StageServing)
