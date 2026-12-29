#include "sparkpipe/spark_nemotron_h_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if !defined(NEMOTRON_H_CONTRACT_SHA256) || !defined(NEMOTRON_H_ADAPTER_ID) || \
    !defined(NEMOTRON_H_MODULE_TAG) || !defined(NEMOTRON_H_MODEL_ID) || \
    !defined(NEMOTRON_H_PROGRAM) || !defined(NEMOTRON_H_LAYERS) || \
    !defined(NEMOTRON_H_ATTN_LAYERS) || !defined(NEMOTRON_H_HIDDEN) || \
    !defined(NEMOTRON_H_LINEAR_CODEC) || !defined(NEMOTRON_H_EXPERT_CODEC)
#error "NEMOTRON_H_* build defines must identify the Nemotron-H variant"
#endif

static void NemotronHServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	const uint64_t page_bytes =
		(uint64_t)SPARK_NEMOTRON_H_STAGE_PAGE_SLOTS * SPARK_NEMOTRON_H_STAGE_SLOT_BYTES;
	SparkStageKvInitFull(
		kv, tp_rank, tp_degree, page_bytes, NEMOTRON_H_ATTN_LAYERS,
		SPARK_NEMOTRON_H_STAGE_LOCAL_KV_HEADS,
		SPARK_NEMOTRON_H_STAGE_HEAD_DIM, SPARK_NEMOTRON_H_STAGE_HEAD_DIM);
	SparkStageKvSetShard(kv, 1u, 0u, 1u);
}

static uint32_t NemotronHServingCollectiveSequences(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return SparkStageCollectiveWidthRows(rows, NEMOTRON_H_HIDDEN, NEMOTRON_H_HIDDEN);
}

static const SparkStageServingModel NemotronHStageServing = {
	.adapter_id = NEMOTRON_H_ADAPTER_ID,
	.model_id = NEMOTRON_H_MODEL_ID,
	.model_revision = NEMOTRON_H_ADAPTER_ID,
	.program = NEMOTRON_H_PROGRAM,
	.contract_sha256 = NEMOTRON_H_CONTRACT_SHA256,
	.module_tag = NEMOTRON_H_MODULE_TAG,
	.runner_model = SparkNemotronHStageModel,
	.tp_degree = SPARK_NEMOTRON_H_STAGE_TP_DEGREE,
	.layer_count = NEMOTRON_H_LAYERS,
	.hidden = NEMOTRON_H_HIDDEN,
	.linear_weight_codec = NEMOTRON_H_LINEAR_CODEC,
	.expert_weight_codec = NEMOTRON_H_EXPERT_CODEC,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.tree_slot_grain = 1u,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.cache_block_token_count = SPARK_NEMOTRON_H_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = NemotronHServingKvLayout,
	.collective_sequences = NemotronHServingCollectiveSequences,
};

SPARK_STAGE_SERVING_EXPORT(NemotronHStageServing)
