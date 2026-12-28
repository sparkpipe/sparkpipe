#include "sparkpipe/spark_glm53_flash_tp16_stage_model.h"
#include "sparkpipe/spark_glm5_next_kv_shard.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef GLM53_FLASH_TP16_CONTRACT_SHA256
#error "GLM53_FLASH_TP16_CONTRACT_SHA256 must identify the model contract"
#endif
#ifndef GLM53_FLASH_EXPERT_CODEC
#error "GLM53_FLASH_EXPERT_CODEC must name the routed-expert weight codec"
#endif
#if !defined(GLM53_FLASH_ADAPTER_ID) || !defined(GLM53_FLASH_MODULE_TAG)
#error "GLM53_FLASH_ADAPTER_ID and GLM53_FLASH_MODULE_TAG must name this build"
#endif
#if !defined(GLM53_FLASH_MODEL_ID) || !defined(GLM53_FLASH_MODEL_REVISION)
#error "GLM53_FLASH_MODEL_ID and GLM53_FLASH_MODEL_REVISION must name the checkpoint"
#endif
#if !defined(GLM53_FLASH_PROGRAM) || !defined(GLM53_FLASH_TP_DEGREE)
#error "GLM53_FLASH_PROGRAM and GLM53_FLASH_TP_DEGREE must be defined by the Makefile"
#endif

static uint32_t Glm53CollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	if (tp_degree <= 1u) {
		return rows;
	}
	const uint32_t q = SparkGlm5NextKvShardQuerySequences(rows, tp_degree);
	const uint32_t p = SparkGlm5NextKvShardPartialSequences(rows, tp_degree, UINT32_MAX);
	const uint32_t d = 2u * rows;
	const uint32_t m = q > p ? q : p;
	return m > d ? m : d;
}

static void Glm53KvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	const uint64_t kv_page = (uint64_t)SPARK_GLM53_FLASH_TP16_STAGE_PAGE_SLOTS *
		SPARK_GLM53_FLASH_TP16_STAGE_KV_SLOT_BYTES;
	const uint64_t idx_page = (uint64_t)SPARK_GLM53_FLASH_TP16_STAGE_PAGE_SLOTS *
		SPARK_GLM53_FLASH_TP16_STAGE_INDEX_SLOT_BYTES;
	SparkStageKvInitCompressed(kv, tp_rank, tp_degree, SPARK_STAGE_KV_REGION_LAYER_MAJOR,
		kv_page, SPARK_GLM53_FLASH_TP16_STAGE_LATENT, SPARK_GLM53_FLASH_TP16_STAGE_KV_LAYERS,
		SPARK_GLM5_NEXT_MODEL_MLA_LATENT_DIMENSION,
		SPARK_GLM5_NEXT_MODEL_MLA_QK_ROPE_HEAD_DIMENSION, 0u);
	SparkStageKvSetIndex(kv, idx_page, SPARK_GLM53_FLASH_TP16_STAGE_KV_LAYERS,
		SPARK_GLM53_FLASH_TP16_STAGE_INDEX_DIMENSION, (uint32_t)sizeof(uint16_t));
}

static const SparkStageServingModel Glm53FlashTp16StageServing =
{
	.adapter_id = GLM53_FLASH_ADAPTER_ID,
	.model_id = GLM53_FLASH_MODEL_ID,
	.model_revision = GLM53_FLASH_MODEL_REVISION,
	.program = GLM53_FLASH_PROGRAM,
	.contract_sha256 = GLM53_FLASH_TP16_CONTRACT_SHA256,
	.module_tag = GLM53_FLASH_MODULE_TAG,
	.runner_model = SparkGlm53FlashTp16StageModel,
	.tp_degree = GLM53_FLASH_TP_DEGREE,
	.layer_count = SPARK_GLM53_FLASH_TP16_STAGE_LAYERS,
	.hidden = SPARK_GLM53_FLASH_TP16_STAGE_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_BF16,
	.expert_weight_codec = GLM53_FLASH_EXPERT_CODEC,
	.max_rows = 4096u,
	.verify_rows = SPARK_GLM53_FLASH_TP16_VERIFY_ROWS,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL * GLM53_FLASH_TP_DEGREE,
	.cache_block_token_count = SPARK_GLM53_FLASH_TP16_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 4096u,
	.kv_layout = Glm53KvLayout,
	.collective_sequences = Glm53CollectiveSeqs,
};

SPARK_STAGE_SERVING_EXPORT(Glm53FlashTp16StageServing)
