#include "sparkpipe/spark_raon1_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(RAON1_CONTRACT_SHA256) || !defined(RAON1_ADAPTER_ID) || !defined(RAON1_MODULE_TAG) || \
	!defined(RAON1_MODEL_ID) || !defined(RAON1_PROGRAM) || !defined(RAON1_LAYERS) || !defined(RAON1_MLA_LAYERS) || \
	!defined(RAON1_HIDDEN) || !defined(RAON1_LINEAR_CODEC) || !defined(RAON1_EXPERT_CODEC) || \
	!defined(RAON1_COLLECTIVE_MULT)
#error "RAON1_* build defines must identify the Raon-1 variant"
#endif

static void Raon1ServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitCompressed(kv, tp_rank, tp_degree, SPARK_STAGE_KV_REGION_LAYER_MAJOR,
		SPARK_RAON1_STAGE_KV_PAGE_BYTES, SPARK_RAON1_STAGE_KV_SLOT, RAON1_MLA_LAYERS, 512u, 64u, 0u);
	SparkStageKvSetShard(kv, 1u, 0u, 1u);
}

static uint32_t Raon1ServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return SparkStageCollectiveWidthRows(rows, RAON1_HIDDEN * RAON1_COLLECTIVE_MULT, RAON1_HIDDEN);
}

static const SparkStageServingModel Raon1StageServing = {
	.adapter_id = RAON1_ADAPTER_ID,
	.model_id = RAON1_MODEL_ID,
	.model_revision = RAON1_ADAPTER_ID,
	.program = RAON1_PROGRAM,
	.contract_sha256 = RAON1_CONTRACT_SHA256,
	.module_tag = RAON1_MODULE_TAG,
	.runner_model = SparkRaon1StageModel,
	.tp_degree = SPARK_RAON1_STAGE_TP_DEGREE,
	.layer_count = RAON1_LAYERS,
	.hidden = RAON1_HIDDEN,
	.linear_weight_codec = RAON1_LINEAR_CODEC,
	.expert_weight_codec = RAON1_EXPERT_CODEC,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.tree_slot_grain = 1u,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.cache_block_token_count = SPARK_RAON1_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Raon1ServingKvLayout,
	.collective_sequences = Raon1ServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(Raon1StageServing)
