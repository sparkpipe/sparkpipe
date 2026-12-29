#include "sparkpipe/spark_qwen38_flash_stage_model.h"
#include "qwen38_hybrid_stage.h"

static const QwenHybridConfig kQwen38FlashCfg = {
	QWEN38_FLASH_TP_DEGREE, SPARK_QWEN38_FLASH_STAGE_HIDDEN, SPARK_QWEN38_FLASH_STAGE_LAYERS, 248320u,
	4u, 3u, 16u, 48u, 24u, SPARK_QWEN38_FLASH_STAGE_KV_HEADS, SPARK_QWEN38_FLASH_STAGE_HEAD_DIM,
	64u, 64u, 256u, 512u, 512u / QWEN38_FLASH_TP_DEGREE, 10u, 640u,
	(640u / QWEN38_FLASH_TP_DEGREE + 63u) / 64u * 64u,
	4u, 320u, 1u, 2u, 8u, 160u, 4u, 3u, 248044u,
	4u, 128u, 2048u, 4u, QWEN38_FLASH_EXPERT_CODEC, QWEN38_FLASH_PLE_TABLE_CODEC, 0, 1u,
	.gdn_sigmoid_gate = 1u, .rope_rounded_terms = 0u,
	.rope_theta = 10000000.0f,
	"sparkpipe_qwen38_flash", "qwen3.8-flash", "SPARK_QWEN38_FLASH_LAYER_DUMP", "QWEN38_FLASH-STATE"
};

QWEN_DEFINE_STAGE(
	Qwen38Flash,
	kQwen38FlashCfg,
	"sparkpipe_qwen38_flash",
	"qwen3.8-flash",
	SparkQwen38FlashStageModel,
	QH_MOE_LANE_ROWS,
	1u,
	1u
)
