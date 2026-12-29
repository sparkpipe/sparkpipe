#include "sparkpipe/spark_qwen38_flash_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

SPARK_STAGE_KV_SPLIT_FN(QwenFlashKvLayout,
	(uint64_t)64u * SPARK_QWEN38_FLASH_STAGE_KV_SLOT_BYTES,
	12u, SPARK_QWEN38_FLASH_STAGE_KV_HEADS, SPARK_QWEN38_FLASH_STAGE_HEAD_DIM,
	SPARK_QWEN38_FLASH_STAGE_HEAD_DIM,
	(uint64_t)(64u / SPARK_QWEN38_FLASH_STAGE_INDEX_RATIO) *
		SPARK_QWEN38_FLASH_STAGE_INDEX_DIM * 2u, 12u)

static uint32_t QwenFlashCollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	const uint32_t c = tp_degree * 512u * 4u;
	return SparkStageCollectiveWidthRows(rows,
		13312u > c ? 13312u : c,
		SPARK_QWEN38_FLASH_STAGE_HIDDEN);
}

SPARK_STAGE_SERVING_DEFINE(
	QWEN38_FLASH_ADAPTER_ID,
	"Qwen/Qwen3.8-Flash-Next",
	QWEN38_FLASH_ADAPTER_ID,
	"qwen38_flash",
	QWEN38_FLASH_CONTRACT_SHA256,
	QWEN38_FLASH_MODULE_TAG,
	SparkQwen38FlashStageModel,
	QWEN38_FLASH_TP_DEGREE,
	SPARK_QWEN38_FLASH_STAGE_LAYERS,
	SPARK_QWEN38_FLASH_STAGE_HIDDEN,
	SPARK_WEIGHT_CODEC_BF16,
	QWEN38_FLASH_EXPERT_CODEC,
	2048u,
	256u,
	0u,
	SPARK_STAGE_SERVING_SPEC_MAX,
	64u,
	16384u,
	QwenFlashKvLayout,
	QwenFlashCollectiveSeqs
)
