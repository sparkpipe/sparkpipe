#include "sparkpipe/spark_keye_vl_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef KEYE_VL_CONTRACT_SHA256
#error "KEYE_VL_CONTRACT_SHA256 must identify the model contract"
#endif

static void KeyeVlTp16ServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitCompressed(kv, tp_rank, tp_degree, SPARK_STAGE_KV_REGION_PAGE_MAJOR,
		(uint64_t)SPARK_KEYE_VL_MODEL_PAGE_SLOTS * SPARK_KEYE_VL_MODEL_KV_SLOT_BYTES,
		SPARK_KEYE_VL_MODEL_SLOT, SPARK_KEYE_VL_MODEL_LAYERS,
		SPARK_KEYE_VL_MODEL_KV_LORA, SPARK_KEYE_VL_MODEL_QK_ROPE, 0u);
}

static const SparkStageServingModel KeyeVlTp16StageServing =
{
	.adapter_id = "keye_vl-tp16",
	.model_id = "Kwai-Keye/Keye-VL-671B-A37B",
	.model_revision = "dfbf86e7942f",
	.program = "keye_vl",
	.contract_sha256 = KEYE_VL_CONTRACT_SHA256,
	.module_tag = "keye_vl_tp16_stage",
	.runner_model = SparkKeyeVlTp16StageModel,
	.tp_degree = SPARK_KEYE_VL_TP16_STAGE_TP_DEGREE,
	.layer_count = SPARK_KEYE_VL_MODEL_LAYERS,
	.hidden = SPARK_KEYE_VL_MODEL_HIDDEN,
	.linear_weight_codec = SPARK_WEIGHT_CODEC_FP8_E4M3,
	.expert_weight_codec = SPARK_WEIGHT_CODEC_FP8_E4M3,
	.max_rows = 16384u,
	.verify_rows = 4096u,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = SPARK_KEYE_VL_TP16_STAGE_TP_DEGREE,
	.cache_block_token_count = SPARK_KEYE_VL_MODEL_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = KeyeVlTp16ServingKvLayout,
	.collective_sequences = SparkStageCollectiveDoubleRows,
};

SPARK_STAGE_SERVING_EXPORT(KeyeVlTp16StageServing)
