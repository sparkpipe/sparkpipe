#include "sparkpipe/spark_qwen4_35b_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef QWEN4_35B_CONTRACT_SHA256
#error "QWEN4_35B_CONTRACT_SHA256 must identify the model contract"
#endif
#ifndef QWEN4_35B_EXPERT_CODEC
#error "QWEN4_35B_EXPERT_CODEC must name the routed-expert weight codec of the packs this build serves"
#endif
#if !defined(QWEN4_35B_ADAPTER_ID) || !defined(QWEN4_35B_MODULE_TAG)
#error "QWEN4_35B_ADAPTER_ID and QWEN4_35B_MODULE_TAG must name this build's adapter and KV label"
#endif

static void Qwen4_35bServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitFull(kv, tp_rank, tp_degree, (uint64_t)SPARK_QWEN4_35B_STAGE_PAGE_SLOTS * SPARK_QWEN4_35B_STAGE_KV_SLOT_BYTES,
		SPARK_QWEN4_35B_STAGE_KV_LAYERS, SPARK_QWEN4_35B_STAGE_KV_HEADS, SPARK_QWEN4_35B_STAGE_HEAD_DIM, SPARK_QWEN4_35B_STAGE_HEAD_DIM);
	SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR,
		(uint64_t)(SPARK_QWEN4_35B_STAGE_PAGE_SLOTS / SPARK_QWEN4_35B_STAGE_INDEX_RATIO) * SPARK_QWEN4_35B_STAGE_INDEX_DIM * 2u,
		SPARK_QWEN4_35B_STAGE_KV_LAYERS);
}

static uint32_t Qwen4_35bServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	const uint64_t attention = (uint64_t)rows * SPARK_QWEN4_35B_STAGE_QKV_WIDTH;
	const uint64_t candidates = (uint64_t)rows * tp_degree * SPARK_QWEN4_35B_STAGE_INDEX_BLOCKS * 4u;
	const uint64_t gathered = ((attention > candidates ? attention : candidates) + SPARK_QWEN4_35B_STAGE_HIDDEN - 1u) /
		SPARK_QWEN4_35B_STAGE_HIDDEN;
	return (uint32_t)(gathered > rows ? gathered : rows) + 1u;
}

static const SparkStageServingModel Qwen4_35bStageServing =
{
	.adapter_id = QWEN4_35B_ADAPTER_ID,
	.model_id = "Qwen/Qwen4-35B-A3B",
	.model_revision = QWEN4_35B_ADAPTER_ID,
	.program = "qwen4_35b",
	.contract_sha256 = QWEN4_35B_CONTRACT_SHA256,
	.module_tag = QWEN4_35B_MODULE_TAG,
	.runner_model = SparkQwen4_35bStageModel,
	.tp_degree = SPARK_QWEN4_35B_STAGE_TP_DEGREE,
	.layer_count = SPARK_QWEN4_35B_STAGE_LAYERS,
	.hidden = SPARK_QWEN4_35B_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_BF16,
	.expert_weight_codec = QWEN4_35B_EXPERT_CODEC,
	.max_rows = 2048u,
	.verify_rows = SPARK_QWEN4_35B_STAGE_VERIFY_ROWS,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.cache_block_token_count = SPARK_QWEN4_35B_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Qwen4_35bServingKvLayout,
	.collective_sequences = Qwen4_35bServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(Qwen4_35bStageServing)
