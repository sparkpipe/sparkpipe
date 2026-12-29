#include "sparkpipe/spark_inkling2_mini_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

SPARK_STAGE_KV_FULL_FN(InklingMiniKvLayout,
	(uint64_t)64u * SPARK_INKLING2_MINI_STAGE_SLOT_BYTES,
	48u, SPARK_INKLING2_MINI_STAGE_KV_HEADS,
	SPARK_INKLING2_MINI_STAGE_HEAD_DIM, SPARK_INKLING2_MINI_STAGE_HEAD_DIM)

SPARK_STAGE_SERVING_STD_2K(
	"inkling2_mini-tp1",
	"thinkingmachines/Inkling-2-Mini",
	"inkling2_mini-tp1",
	"inkling2_mini",
	INKLING2_MINI_CONTRACT_SHA256,
	"inkling2_mini_stage",
	SparkInkling2MiniStageModel,
	1u,
	24u,
	2304u,
	SPARK_WEIGHT_CODEC_BF16,
	SPARK_WEIGHT_CODEC_NVFP4_E2M1,
	1u,
	64u,
	InklingMiniKvLayout,
	SparkStageCollectivePlusOne
)
