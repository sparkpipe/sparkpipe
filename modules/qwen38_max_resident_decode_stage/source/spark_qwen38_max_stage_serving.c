#include "sparkpipe/spark_qwen38_max_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(QWEN38_MAX_CONTRACT_SHA256) || !defined(QWEN38_MAX_TP_DEGREE) || !defined(QWEN38_MAX_ADAPTER_ID) || !defined(QWEN38_MAX_MODULE_TAG)
#error "QWEN38_MAX_CONTRACT_SHA256, QWEN38_MAX_TP_DEGREE, QWEN38_MAX_ADAPTER_ID and QWEN38_MAX_MODULE_TAG must identify this build"
#endif

static void Qwen38MaxServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitFull(kv, tp_rank, tp_degree, (uint64_t)SPARK_QWEN38_MAX_STAGE_PAGE_SLOTS * SPARK_QWEN38_MAX_STAGE_KV_SLOT_BYTES,
		SPARK_QWEN38_MAX_STAGE_KV_LAYERS, SPARK_QWEN38_MAX_STAGE_KV_HEADS, SPARK_QWEN38_MAX_STAGE_HEAD_DIM, SPARK_QWEN38_MAX_STAGE_HEAD_DIM);
}

static uint32_t Qwen38MaxServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return SparkStageCollectiveWidthRows(rows, SPARK_QWEN38_MAX_STAGE_QKV_WIDTH, SPARK_QWEN38_MAX_STAGE_HIDDEN);
}

#ifdef INTERN_S2_397B
#define SPARK_QWEN38_MAX_MODEL_ID "intern-s2-397b-bf16"
#define SPARK_QWEN38_MAX_MODEL_REVISION "85c1f58844e6"
#define SPARK_QWEN38_MAX_PROGRAM "intern_s2_397b_bf16"
#define SPARK_QWEN38_MAX_EXPERT_CODEC SPARK_WEIGHT_CODEC_BF16
#else
#define SPARK_QWEN38_MAX_MODEL_ID "Qwen/Qwen3.8-Max"
#define SPARK_QWEN38_MAX_MODEL_REVISION QWEN38_MAX_ADAPTER_ID
#define SPARK_QWEN38_MAX_PROGRAM "qwen38_max"
#define SPARK_QWEN38_MAX_EXPERT_CODEC SPARK_WEIGHT_CODEC_NVFP4_E2M1
#endif

static const SparkStageServingModel Qwen38MaxStageServing =
{
	.adapter_id = QWEN38_MAX_ADAPTER_ID,
	.model_id = SPARK_QWEN38_MAX_MODEL_ID,
	.model_revision = SPARK_QWEN38_MAX_MODEL_REVISION,
	.program = SPARK_QWEN38_MAX_PROGRAM,
	.contract_sha256 = QWEN38_MAX_CONTRACT_SHA256,
	.module_tag = QWEN38_MAX_MODULE_TAG,
	.runner_model = SparkQwen38MaxStageModel,
	.tp_degree = QWEN38_MAX_TP_DEGREE,
	.layer_count = SPARK_QWEN38_MAX_STAGE_LAYERS,
	.hidden = SPARK_QWEN38_MAX_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_BF16,
	.expert_weight_codec = SPARK_QWEN38_MAX_EXPERT_CODEC,
	.max_rows = 2048u,
	.verify_rows = SPARK_QWEN38_MAX_STAGE_VERIFY_ROWS,
	.tree_slot_grain = QWEN38_MAX_TP_DEGREE,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.cache_block_token_count = SPARK_QWEN38_MAX_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Qwen38MaxServingKvLayout,
	.collective_sequences = Qwen38MaxServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(Qwen38MaxStageServing)
