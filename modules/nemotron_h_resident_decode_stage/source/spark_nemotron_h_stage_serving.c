#include "sparkpipe/spark_nemotron_h_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(NEMOTRON_H_CONTRACT_SHA256) || !defined(NEMOTRON_H_ADAPTER_ID) || !defined(NEMOTRON_H_MODULE_TAG)
#error "NEMOTRON_H_CONTRACT_SHA256, NEMOTRON_H_ADAPTER_ID and NEMOTRON_H_MODULE_TAG must identify the Nemotron-H build"
#endif

static void NemotronHServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitFull(kv, tp_rank, tp_degree,
		(uint64_t)SPARK_NEMOTRON_H_STAGE_PAGE_SLOTS * SPARK_NEMOTRON_H_STAGE_SLOT_BYTES,
		SPARK_NEMOTRON_H_STAGE_DEFAULT_ATTN_LAYERS,
		SPARK_NEMOTRON_H_STAGE_LOCAL_KV_HEADS,
		SPARK_NEMOTRON_H_STAGE_HEAD_DIM,
		SPARK_NEMOTRON_H_STAGE_HEAD_DIM);
}

static uint32_t NemotronHServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return SparkStageCollectiveWidthRows(rows, SPARK_NEMOTRON_H_STAGE_DEFAULT_HIDDEN, SPARK_NEMOTRON_H_STAGE_DEFAULT_HIDDEN);
}

static const SparkStageServingModel NemotronHStageServing =
{
	.adapter_id = NEMOTRON_H_ADAPTER_ID,
	.model_id = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
	.model_revision = NEMOTRON_H_ADAPTER_ID,
	.program = "nemotron_h",
	.contract_sha256 = NEMOTRON_H_CONTRACT_SHA256,
	.module_tag = NEMOTRON_H_MODULE_TAG,
	.runner_model = SparkNemotronHStageModel,
	.tp_degree = SPARK_NEMOTRON_H_STAGE_TP_DEGREE,
	.layer_count = SPARK_NEMOTRON_H_STAGE_DEFAULT_LAYERS,
	.hidden = SPARK_NEMOTRON_H_STAGE_DEFAULT_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_FP8_E4M3,
	.expert_weight_codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.tree_slot_grain = SPARK_NEMOTRON_H_STAGE_TP_DEGREE,
	.speculative_tokens = 1u,
	.cache_block_token_count = SPARK_NEMOTRON_H_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = NemotronHServingKvLayout,
	.collective_sequences = NemotronHServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(NemotronHStageServing)
