#include "sparkpipe/spark_beam_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifndef BEAM_TP16_CONTRACT_SHA256
#error "BEAM_TP16_CONTRACT_SHA256 must identify the model contract"
#endif
#ifndef BEAM_TP16_WEIGHT_CODEC
#error "BEAM_TP16_WEIGHT_CODEC must name the linear and expert weight codec of the packs this build serves"
#endif
#if !defined(BEAM_TP16_ADAPTER_ID) || !defined(BEAM_TP16_MODULE_TAG)
#error "BEAM_TP16_ADAPTER_ID and BEAM_TP16_MODULE_TAG must name this build"
#endif

static void BeamKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	const uint64_t page_bytes =
		(uint64_t)SPARK_BEAM_MODEL_PAGE_SLOTS * SPARK_BEAM_MODEL_KV_SLOT_BYTES;
	SparkStageKvInitFull(kv, tp_rank, tp_degree, page_bytes,
		SPARK_BEAM_MODEL_SLIDING_LAYERS, SPARK_BEAM_MODEL_KV_HEADS,
		SPARK_BEAM_MODEL_HEAD_DIM, SPARK_BEAM_MODEL_HEAD_DIM);
	SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR,
		page_bytes, SPARK_BEAM_MODEL_FULL_LAYERS);
}

static uint32_t BeamCollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	const uint32_t qkv_rows = SparkStageCollectiveWidthRows(
		rows, SPARK_BEAM_MODEL_FUSED_QKV, SPARK_BEAM_MODEL_HIDDEN);
	if ( tp_degree == 0u ) return qkv_rows;
	const uint64_t unit_bytes = (uint64_t)SPARK_BEAM_MODEL_HIDDEN * sizeof(uint16_t);
	const uint64_t rec_width = (uint64_t)SPARK_BEAM_MODEL_Q_WIDTH / tp_degree;
	const uint64_t rec_groups =
		(rec_width + SPARK_BEAM_MODEL_HEAD_DIM - 1u) / SPARK_BEAM_MODEL_HEAD_DIM + 1u;
	const uint64_t rec_floats = rec_width + 2u * rec_groups;
	const uint64_t a2a_units =
		((uint64_t)rows * rec_floats * sizeof(float) + unit_bytes - 1u) / unit_bytes;
	const uint32_t a2a_rows = tp_degree * (uint32_t)a2a_units;
	return a2a_rows > qkv_rows ? a2a_rows : qkv_rows;
}

static const SparkStageServingModel BeamTp16StageServing =
{
	.adapter_id = BEAM_TP16_ADAPTER_ID,
	.model_id = "reflection/Beam-1.0-501B-A23B",
	.model_revision = "d98eeedd9db4",
	.program = "beam",
	.contract_sha256 = BEAM_TP16_CONTRACT_SHA256,
	.module_tag = BEAM_TP16_MODULE_TAG,
	.runner_model = SparkBeamTp16StageModel,
	.tp_degree = SPARK_BEAM_TP16_STAGE_TP_DEGREE,
	.layer_count = SPARK_BEAM_MODEL_LAYERS,
	.hidden = SPARK_BEAM_MODEL_HIDDEN,
	.linear_weight_codec = BEAM_TP16_WEIGHT_CODEC,
	.expert_weight_codec = BEAM_TP16_WEIGHT_CODEC,
	.max_rows = 2048u,
	.verify_rows = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE,
	.speculative_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u,
	.tree_slot_grain = SPARK_BEAM_TP16_STAGE_TP_DEGREE,
	.cache_block_token_count = SPARK_BEAM_MODEL_PAGE_SLOTS,
	.cache_checkpoint_token_count = 16384u,
	.kv_layout = BeamKvLayout,
	.collective_sequences = BeamCollectiveSeqs,
};

SPARK_STAGE_SERVING_EXPORT(BeamTp16StageServing)
