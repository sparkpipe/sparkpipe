#include "sparkpipe/spark_muse_spark_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifdef SPARK_STAGE_LINK_MODEL
#include "muse_spark_stage.h"

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkMuseSparkTp16StageModel, MS_TAG, MS_NAME, "official",
	MsOpen, MsStep, MsStepBegin, MsStepLayer, MsStepEnd, MuseSparkFrame,
	.lane = SparkGpuStageLane, .keep_rows = MsKeepRows, .tap_plan = MsTapPlan)
#endif

SPARK_STAGE_KV_FN(MuseSparkKvLayout,
	const uint64_t pb = (uint64_t)SPARK_MUSE_SPARK_TP16_STAGE_PAGE_SLOTS * SPARK_MUSE_SPARK_TP16_STAGE_SLOT_BYTES;
	SparkStageKvInitFull(kv, r, d, pb, SPARK_MUSE_SPARK_TP16_STAGE_SLIDING_LAYERS,
		SPARK_MUSE_SPARK_TP16_STAGE_LOCAL_KV_HEADS, SPARK_MUSE_SPARK_TP16_STAGE_HEAD_DIM,
		SPARK_MUSE_SPARK_TP16_STAGE_HEAD_DIM);
	SparkStageKvSetShard(kv, 1u, 0u, 1u);
	SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR, pb, SPARK_MUSE_SPARK_TP16_STAGE_FULL_LAYERS))

SPARK_STAGE_SERVING_STD_2K(
	MUSE_SPARK_ADAPTER_ID,
	"meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
	MUSE_SPARK_ADAPTER_ID,
	"muse_spark",
	MUSE_SPARK_TP16_CONTRACT_SHA256,
	MUSE_SPARK_MODULE_TAG,
	SparkMuseSparkTp16StageModel,
	SPARK_MUSE_SPARK_TP16_STAGE_TP_DEGREE,
	SPARK_MUSE_SPARK_TP16_STAGE_LAYERS,
	SPARK_MUSE_SPARK_TP16_STAGE_HIDDEN,
	SPARK_WEIGHT_CODEC_BF16,
	SPARK_WEIGHT_CODEC_NVFP4_E2M1,
	1u,
	SPARK_MUSE_SPARK_TP16_STAGE_PAGE_SLOTS,
	MuseSparkKvLayout,
	SparkStageCollectivePlusOne
)
