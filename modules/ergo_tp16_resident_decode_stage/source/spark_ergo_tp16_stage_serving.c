#include "sparkpipe/spark_ergo_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifdef SPARK_STAGE_LINK_MODEL
#include "ergo_stage.h"

_Static_assert(ERGO_KV_SLOT_BYTES == SPARK_ERGO_TP16_STAGE_SLOT_BYTES, "");
_Static_assert(ERGO_FULL_LAYERS == SPARK_ERGO_TP16_STAGE_FULL_LAYERS, "");
_Static_assert(sizeof(ErgoPrefillSeqPlan) == 2572u, "");

SPARK_GPU_STAGE_DEFINE_INTERFACE(
	SparkErgoTp16StageModel,
	ERGO_TAG,
	ERGO_NAME,
	"official",
	ErgoOpen,
	ErgoStep,
	ErgoStepBegin,
	ErgoStepLayer,
	ErgoStepEnd,
	ErgoFrame,
	.lane = SparkGpuStageLane,
	.keep_rows = ErgoKeepRows,
	.tap_plan = ErgoTapPlan
)
#endif

SPARK_STAGE_KV_SPLIT_FN(ErgoKvLayout,
	(uint64_t)SPARK_ERGO_TP16_STAGE_PAGE_SLOTS * SPARK_ERGO_TP16_STAGE_SLOT_BYTES,
	SPARK_ERGO_TP16_STAGE_SLIDING_LAYERS, SPARK_ERGO_TP16_STAGE_KV_HEADS, SPARK_ERGO_TP16_STAGE_HEAD_DIM,
	SPARK_ERGO_TP16_STAGE_HEAD_DIM,
	(uint64_t)SPARK_ERGO_TP16_STAGE_PAGE_SLOTS * SPARK_ERGO_TP16_STAGE_SLOT_BYTES, SPARK_ERGO_TP16_STAGE_FULL_LAYERS)

static uint32_t ErgoCollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	const uint32_t qkv = SparkStageCollectiveWidthRows(rows, SPARK_ERGO_TP16_STAGE_FUSED_QKV,
		SPARK_ERGO_TP16_STAGE_HIDDEN);
	(void)tp_degree;
	return rows * 2u > qkv ? rows * 2u : qkv;
}

SPARK_STAGE_SERVING_STD_2K(
	ERGO_ADAPTER_ID,
	"Amazon-FMR/Ergo",
	"5700ec7df58e",
	"ergo",
	ERGO_TP16_CONTRACT_SHA256,
	ERGO_MODULE_TAG,
	SparkErgoTp16StageModel,
	SPARK_ERGO_TP16_STAGE_TP_DEGREE,
	SPARK_ERGO_TP16_STAGE_LAYERS,
	SPARK_ERGO_TP16_STAGE_HIDDEN,
	SPARK_WEIGHT_CODEC_BF16,
	SPARK_WEIGHT_CODEC_MXFP4_E2M1,
	SPARK_ERGO_TP16_STAGE_TP_DEGREE,
	SPARK_ERGO_TP16_STAGE_PAGE_SLOTS,
	ErgoKvLayout,
	ErgoCollectiveSeqs
)
