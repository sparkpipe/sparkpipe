#include "sparkpipe/spark_gigachat4_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef GIGACHAT4_CONTRACT_SHA256
#error "GIGACHAT4_CONTRACT_SHA256 must identify the pack contract"
#endif
#ifndef GIGACHAT4_MODEL_REVISION
#error "GIGACHAT4_MODEL_REVISION must name the checkpoint revision"
#endif
#ifndef GIGACHAT4_WEIGHT_CODEC
#error "GIGACHAT4_WEIGHT_CODEC must name the linear and expert weight codec of the packs this build serves"
#endif
#if !defined(GIGACHAT4_ADAPTER_ID) || !defined(GIGACHAT4_MODEL_ID) || !defined(GIGACHAT4_MODULE_TAG) || !defined(GIGACHAT4_PROGRAM)
#error "GIGACHAT4_ADAPTER_ID, GIGACHAT4_MODEL_ID, GIGACHAT4_MODULE_TAG and GIGACHAT4_PROGRAM must name this build"
#endif
#if !defined(GIGACHAT4_VARIANT_HIDDEN) || !defined(GIGACHAT4_VARIANT_LAYERS) || !defined(GIGACHAT4_VARIANT_FULL_LAYERS) || !defined(GIGACHAT4_VARIANT_RUNNER)
#error "GIGACHAT4_VARIANT_HIDDEN, GIGACHAT4_VARIANT_LAYERS, GIGACHAT4_VARIANT_FULL_LAYERS and GIGACHAT4_VARIANT_RUNNER must select the model size"
#endif

static void Gc4Tp16ServingKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitCompressed(kv, tp_rank, tp_degree, SPARK_STAGE_KV_REGION_PAGE_MAJOR,
		(uint64_t)SPARK_GIGACHAT4_TP16_STAGE_PAGE_SLOTS * SPARK_GIGACHAT4_TP16_STAGE_KV_SLOT_BYTES,
		SPARK_GIGACHAT4_TP16_STAGE_SLOT, GIGACHAT4_VARIANT_FULL_LAYERS,
		SPARK_GIGACHAT4_TP16_STAGE_LATENT, SPARK_GIGACHAT4_TP16_STAGE_ROPE, 0u);
	SparkStageKvSetIndex(kv, (uint64_t)SPARK_GIGACHAT4_TP16_STAGE_PAGE_SLOTS * SPARK_GIGACHAT4_TP16_STAGE_INDEX_SLOT_BYTES,
		GIGACHAT4_VARIANT_FULL_LAYERS, SPARK_GIGACHAT4_TP16_STAGE_INDEX_DIM, 2u);
}

static const SparkStageServingModel GigaChat4Tp16StageServing =
{
	.adapter_id = GIGACHAT4_ADAPTER_ID,
	.model_id = GIGACHAT4_MODEL_ID,
	.model_revision = GIGACHAT4_MODEL_REVISION,
	.program = GIGACHAT4_PROGRAM,
	.contract_sha256 = GIGACHAT4_CONTRACT_SHA256,
	.module_tag = GIGACHAT4_MODULE_TAG,
	.runner_model = GIGACHAT4_VARIANT_RUNNER,
	.tp_degree = SPARK_GIGACHAT4_TP16_STAGE_TP_DEGREE,
	.layer_count = GIGACHAT4_VARIANT_LAYERS,
	.hidden = GIGACHAT4_VARIANT_HIDDEN,
	.linear_weight_codec = GIGACHAT4_WEIGHT_CODEC,
	.expert_weight_codec = GIGACHAT4_WEIGHT_CODEC,
	.max_rows = 16384u,
	.verify_rows = 256u,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = 0u,
	.cache_block_token_count = SPARK_GIGACHAT4_TP16_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Gc4Tp16ServingKvLayout,
	.collective_sequences = SparkStageCollectiveDoubleRows,
};

SPARK_STAGE_SERVING_EXPORT(GigaChat4Tp16StageServing)
