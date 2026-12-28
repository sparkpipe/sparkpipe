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
#if !defined(GIGACHAT4_ADAPTER_ID) || !defined(GIGACHAT4_MODEL_ID) || \
	!defined(GIGACHAT4_MODULE_TAG) || !defined(GIGACHAT4_PROGRAM) || \
	!defined(GIGACHAT4_TP_DEGREE)
#error "GIGACHAT4_ADAPTER_ID, GIGACHAT4_MODEL_ID, GIGACHAT4_MODULE_TAG, GIGACHAT4_PROGRAM and GIGACHAT4_TP_DEGREE must name this build"
#endif
#if !defined(GIGACHAT4_VARIANT_HIDDEN) || !defined(GIGACHAT4_VARIANT_LAYERS) || \
	!defined(GIGACHAT4_VARIANT_FULL_LAYERS) || !defined(GIGACHAT4_VARIANT_RUNNER)
#error "GIGACHAT4_VARIANT_HIDDEN, GIGACHAT4_VARIANT_LAYERS, GIGACHAT4_VARIANT_FULL_LAYERS and GIGACHAT4_VARIANT_RUNNER must select the model size"
#endif

static uint32_t Gc4CollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	if ( tp_degree <= 1u ) return rows;
	const uint32_t heads = GIGACHAT4_VARIANT_HIDDEN == SPARK_GIGACHAT4_37B_HIDDEN
		? SPARK_GIGACHAT4_37B_HEADS
		: SPARK_GIGACHAT4_708B_HEADS;
	const uint32_t lh = heads / tp_degree;
	const uint32_t su = 4u * ((rows + tp_degree - 1u) / tp_degree);
	const uint32_t gp = SparkStageGatherParts(
		tp_degree, lh * SPARK_GIGACHAT4_TP16_STAGE_SLOT, GIGACHAT4_VARIANT_HIDDEN);
	const uint32_t du = (gp > 2u ? gp : 2u) * rows + 1u;
	const uint64_t ub = (uint64_t)GIGACHAT4_VARIANT_HIDDEN * sizeof(uint16_t);
	const uint64_t gb = (uint64_t)rows * lh * SPARK_GIGACHAT4_TP16_STAGE_KV_SLOT_BYTES +
		(uint64_t)rows * SPARK_GIGACHAT4_MODEL_INDEX_TOPK * 8u;
	const uint32_t gu = (uint32_t)((gb + ub - 1u) / ub);
	const uint64_t pb = (uint64_t)rows * lh *
		(SPARK_GIGACHAT4_TP16_STAGE_LATENT + 2u) * sizeof(float);
	const uint32_t pu = (uint32_t)((pb + ub - 1u) / ub);
	const uint32_t m0 = gu > pu ? gu : pu;
	const uint32_t m1 = su > du ? su : du;
	return m0 > m1 ? m0 : m1;
}

static void Gc4KvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	const uint64_t kv_page = (uint64_t)SPARK_GIGACHAT4_TP16_STAGE_PAGE_SLOTS *
		SPARK_GIGACHAT4_TP16_STAGE_KV_SLOT_BYTES;
	const uint64_t idx_page = (uint64_t)SPARK_GIGACHAT4_TP16_STAGE_PAGE_SLOTS *
		SPARK_GIGACHAT4_TP16_STAGE_INDEX_SLOT_BYTES;
	SparkStageKvInitCompressed(kv, tp_rank, tp_degree, SPARK_STAGE_KV_REGION_PAGE_MAJOR,
		kv_page, SPARK_GIGACHAT4_TP16_STAGE_SLOT, GIGACHAT4_VARIANT_FULL_LAYERS,
		SPARK_GIGACHAT4_TP16_STAGE_LATENT, SPARK_GIGACHAT4_TP16_STAGE_ROPE, 0u);
	SparkStageKvSetIndex(kv, idx_page, GIGACHAT4_VARIANT_FULL_LAYERS,
		SPARK_GIGACHAT4_TP16_STAGE_INDEX_DIM, 2u);
}

#if defined(GIGACHAT4_EXPERT_CODEC)
enum { GC4_EC = GIGACHAT4_EXPERT_CODEC };
#else
enum { GC4_EC = GIGACHAT4_WEIGHT_CODEC };
#endif

static const SparkStageServingModel GigaChat4Tp16StageServing =
{
	.adapter_id = GIGACHAT4_ADAPTER_ID,
	.model_id = GIGACHAT4_MODEL_ID,
	.model_revision = GIGACHAT4_MODEL_REVISION,
	.program = GIGACHAT4_PROGRAM,
	.contract_sha256 = GIGACHAT4_CONTRACT_SHA256,
	.module_tag = GIGACHAT4_MODULE_TAG,
	.runner_model = GIGACHAT4_VARIANT_RUNNER,
	.tp_degree = GIGACHAT4_TP_DEGREE,
	.layer_count = GIGACHAT4_VARIANT_LAYERS,
	.hidden = GIGACHAT4_VARIANT_HIDDEN,
	.linear_weight_codec = GIGACHAT4_WEIGHT_CODEC,
	.expert_weight_codec = GC4_EC,
	.max_rows = 16384u,
	.verify_rows = 256u,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = GIGACHAT4_TP_DEGREE,
	.cache_block_token_count = SPARK_GIGACHAT4_TP16_STAGE_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = Gc4KvLayout,
	.collective_sequences = Gc4CollectiveSeqs,
};

SPARK_STAGE_SERVING_EXPORT(GigaChat4Tp16StageServing)
