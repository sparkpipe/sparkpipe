#include "sparkpipe/spark_inkling2_small_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

SPARK_STAGE_KV_FN(InklingSmallKvLayout,
	SparkStageKvInitFull(kv, r, d,
		(uint64_t)64u * SPARK_INKLING2_SMALL_TP16_STAGE_SLOT_BYTES,
		48u, SPARK_INKLING2_SMALL_TP16_STAGE_LOCAL_KV_HEADS,
		SPARK_INKLING2_SMALL_TP16_STAGE_HEAD_DIM, SPARK_INKLING2_SMALL_TP16_STAGE_HEAD_DIM);
	SparkStageKvSetShard(kv, 1u, 0u, 1u))

SPARK_STAGE_SERVING_STD_2K(
	INKLING2_SMALL_ADAPTER_ID,
	"thinkingmachines/Inkling-2-Small",
	"inkling2_small-tp16",
	"inkling2_small",
	INKLING2_SMALL_TP16_CONTRACT_SHA256,
	INKLING2_SMALL_MODULE_TAG,
	SparkInkling2SmallTp16StageModel,
	SPARK_INKLING2_SMALL_TP16_STAGE_TP_DEGREE,
	48u,
	4608u,
	SPARK_WEIGHT_CODEC_BF16,
	SPARK_WEIGHT_CODEC_NVFP4_E2M1,
	1u,
	64u,
	InklingSmallKvLayout,
	SparkStageCollectivePlusOne
)
