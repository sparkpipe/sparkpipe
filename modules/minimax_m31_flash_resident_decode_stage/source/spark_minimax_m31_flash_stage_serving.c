#include "sparkpipe/spark_minimax_m31_flash_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifdef SPARK_STAGE_LINK_MODEL
#include "minimax_m3_stage.h"

_Static_assert(MM3_KV_SLOT_BYTES == SPARK_MINIMAX_M31_FLASH_STAGE_KV_SLOT_BYTES, "");
_Static_assert(MM3_IDX_SLOT_BYTES == SPARK_MINIMAX_M31_FLASH_STAGE_INDEX_SLOT_BYTES, "");

SPARK_GPU_STAGE_DEFINE_INTERFACE(
	SparkMinimaxM31FlashStageModel,
	MM3_TAG,
	MM3_NAME,
	"official",
	Mm3Open,
	Mm3Step,
	Mm3StepBegin,
	Mm3StepLayer,
	Mm3StepEnd,
	MinimaxM3Frame,
	.tap_plan = Mm3TapPlan,
	.keep_rows = Mm3KeepRows
)
#endif

static void MinimaxKvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	SparkStageKvInitFull(kv, tp_rank, tp_degree,
		(uint64_t)128u * SPARK_MINIMAX_M31_FLASH_STAGE_KV_SLOT_BYTES,
		60u, SPARK_MINIMAX_M31_FLASH_STAGE_KV_HEADS,
		SPARK_MINIMAX_M31_FLASH_STAGE_HEAD_DIM, SPARK_MINIMAX_M31_FLASH_STAGE_HEAD_DIM);
	SparkStageKvSetShard(kv, 1u, 0u, 1u);
	SparkStageKvSetIndex(kv,
		(uint64_t)128u * SPARK_MINIMAX_M31_FLASH_STAGE_INDEX_SLOT_BYTES,
		60u, SPARK_MINIMAX_M31_FLASH_STAGE_HEAD_DIM, (uint32_t)sizeof(uint16_t));
}

SPARK_STAGE_SERVING_STD_2K(
	MINIMAX_M31_FLASH_ADAPTER_ID,
	"MiniMaxAI/MiniMax-M3.1-Flash",
	MINIMAX_M31_FLASH_ADAPTER_ID,
	"minimax_m31_flash",
	MINIMAX_M31_FLASH_CONTRACT_SHA256,
	MINIMAX_M31_FLASH_MODULE_TAG,
	SparkMinimaxM31FlashStageModel,
	SPARK_MINIMAX_M31_FLASH_STAGE_TP_DEGREE,
	60u,
	SPARK_MINIMAX_M31_FLASH_STAGE_HIDDEN,
	SPARK_WEIGHT_CODEC_FP8_E4M3,
	SPARK_WEIGHT_CODEC_NVFP4_E2M1,
	1u,
	128u,
	MinimaxKvLayout,
	SparkStageCollectiveDoubleRows
)
