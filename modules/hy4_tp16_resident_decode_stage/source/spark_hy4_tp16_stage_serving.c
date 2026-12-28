#include "sparkpipe/spark_hy4_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef HY4_TP16_CONTRACT_SHA256
#error "HY4_TP16_CONTRACT_SHA256 must identify the model contract"
#endif

#ifdef HY4_FLASH
#ifdef HY4_FLASH_BF16
#define SPARK_HY4_TP16_ADAPTER_ID "hy4_flash_bf16-tp16"
#define SPARK_HY4_TP16_MODEL_ID "tencent/Hy4-flash"
#define SPARK_HY4_TP16_MODEL_REVISION "b2498eba6a1a3f9bbcab4190bc1313a3c7010c2f"
#define SPARK_HY4_TP16_PROGRAM "hy4_flash_bf16"
#define SPARK_HY4_TP16_MODULE_TAG "hy4_flash_bf16_tp16_stage"
#define SPARK_HY4_TP16_CODEC SPARK_WEIGHT_CODEC_BF16
#else
#define SPARK_HY4_TP16_ADAPTER_ID "hy4_flash_fp8-tp16"
#define SPARK_HY4_TP16_MODEL_ID "tencent/Hy4-flash-FP8"
#define SPARK_HY4_TP16_MODEL_REVISION "bd0e136e89a9ecd5ea17668cd89cf54fa127e795"
#define SPARK_HY4_TP16_PROGRAM "hy4_flash_fp8"
#define SPARK_HY4_TP16_MODULE_TAG "hy4_flash_fp8_tp16_stage"
#define SPARK_HY4_TP16_CODEC SPARK_WEIGHT_CODEC_FP8_E4M3
#endif
#define SPARK_HY4_SERVING_HIDDEN SPARK_HY4_FLASH_TP16_STAGE_HIDDEN
#define SPARK_HY4_SERVING_LAYERS SPARK_HY4_FLASH_TP16_STAGE_LAYERS
#define SPARK_HY4_SERVING_INDEX_LAYERS SPARK_HY4_FLASH_TP16_STAGE_INDEX_KV_LAYERS
#define SPARK_HY4_SERVING_TREE_GRAIN (SPARK_HY4_TP16_STAGE_TP_DEGREE * SPARK_HY4_FLASH_TP16_STAGE_INDEX_KPOOL)
#else
#ifdef HY4_FP8
#define SPARK_HY4_TP16_ADAPTER_ID "hy4_fp8-tp16"
#define SPARK_HY4_TP16_MODEL_ID "tencent/Hy4-FP8"
#define SPARK_HY4_TP16_MODEL_REVISION "d063b5853ecf56e0776266dab28305fc17a137cc"
#define SPARK_HY4_TP16_PROGRAM "hy4_fp8"
#define SPARK_HY4_TP16_MODULE_TAG "hy4_fp8_tp16_stage"
#else
#define SPARK_HY4_TP16_ADAPTER_ID "hy4-tp16"
#define SPARK_HY4_TP16_MODEL_ID "tencent/Hy4-preview-FP8"
#define SPARK_HY4_TP16_MODEL_REVISION SPARK_HY4_TP16_ADAPTER_ID
#define SPARK_HY4_TP16_PROGRAM "hy4"
#define SPARK_HY4_TP16_MODULE_TAG "hy4_tp16_stage"
#endif
#define SPARK_HY4_TP16_CODEC SPARK_WEIGHT_CODEC_FP8_E4M3
#define SPARK_HY4_SERVING_HIDDEN SPARK_HY4_TP16_STAGE_HIDDEN
#define SPARK_HY4_SERVING_LAYERS SPARK_HY4_TP16_STAGE_LAYERS
#define SPARK_HY4_SERVING_INDEX_LAYERS SPARK_HY4_TP16_STAGE_INDEX_LAYERS
#define SPARK_HY4_SERVING_TREE_GRAIN SPARK_HY4_TP16_STAGE_TP_DEGREE
#endif

static uint32_t Hy4CollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	const uint32_t deg = tp_degree != 0u ? tp_degree : 1u;
	const uint32_t rank_heads = (64u + deg - 1u) / deg;
	const uint32_t base = SparkStageCollectiveDoubleRows(rows, deg);
	const uint64_t unit_bytes = (uint64_t)SPARK_HY4_SERVING_HIDDEN * 2u;
	const uint64_t raw_bytes = (uint64_t)rows * rank_heads * SPARK_HY4_TP16_STAGE_KV_SLOT_BYTES +
		(uint64_t)rows * 2048u * 8u;
	const uint32_t idx_units = (uint32_t)((raw_bytes + unit_bytes - 1u) / unit_bytes);
	return idx_units > base ? idx_units : base;
}

static void Hy4KvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	const uint64_t kv_page = (uint64_t)SPARK_HY4_TP16_STAGE_PAGE_SLOTS * SPARK_HY4_TP16_STAGE_KV_SLOT_BYTES;
	const uint64_t idx_page = (uint64_t)SPARK_HY4_TP16_STAGE_PAGE_SLOTS * SPARK_HY4_TP16_STAGE_INDEX_SLOT_BYTES;
	SparkStageKvInitCompressed(kv, tp_rank, tp_degree, SPARK_STAGE_KV_REGION_LAYER_MAJOR,
		kv_page, SPARK_HY4_TP16_STAGE_LATENT + SPARK_HY4_TP16_STAGE_ROPE, SPARK_HY4_SERVING_LAYERS,
		SPARK_HY4_TP16_STAGE_LATENT, SPARK_HY4_TP16_STAGE_ROPE, 0u);
	SparkStageKvSetIndex(kv, idx_page, SPARK_HY4_SERVING_INDEX_LAYERS,
		SPARK_HY4_TP16_STAGE_INDEX_DIM, (uint32_t)sizeof(uint16_t));
}

static const SparkStageServingModel Hy4Tp16StageServing =
{
	.adapter_id = SPARK_HY4_TP16_ADAPTER_ID,
	.model_id = SPARK_HY4_TP16_MODEL_ID,
	.model_revision = SPARK_HY4_TP16_MODEL_REVISION,
	.program = SPARK_HY4_TP16_PROGRAM,
	.contract_sha256 = HY4_TP16_CONTRACT_SHA256,
	.module_tag = SPARK_HY4_TP16_MODULE_TAG,
	.runner_model = SparkHy4Tp16StageModel,
	.tp_degree = SPARK_HY4_TP16_STAGE_TP_DEGREE,
	.layer_count = SPARK_HY4_SERVING_LAYERS,
	.hidden = SPARK_HY4_SERVING_HIDDEN,
	.linear_weight_codec = SPARK_HY4_TP16_CODEC,
	.expert_weight_codec = SPARK_HY4_TP16_CODEC,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = SPARK_HY4_SERVING_TREE_GRAIN,
	.cache_block_token_count = SPARK_HY4_TP16_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Hy4KvLayout,
	.collective_sequences = Hy4CollectiveSeqs,
};

SPARK_STAGE_SERVING_EXPORT(Hy4Tp16StageServing)
