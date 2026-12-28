#include "sparkpipe/spark_keye_vl_tp16_stage_model.h"
#include "keye_vl_stage.h"

static const CudaStageKvViewDesc kKeyeKv[1] = {
	{ 0u, KEYE_LAYERS, 0u, KEYE_PAGE_SLOTS, KEYE_KV_PAGE_BYTES, KEYE_KV_SLOT_BYTES, 0u, offsetof(KeyeState,
		kv_views), 0 }
};

static const SparkGpuStageSpec kKeyeSpec = {
	KEYE_TAG, KEYE_REPORT_TAG, 0, KEYE_TP, KEYE_HIDDEN, KEYE_VOCAB, KEYE_LAYERS, KEYE_EPS,
	SPARK_NAMED_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(KeyeState), SPARK_STATUS_UNSUPPORTED, kKeyeKv, 1u,
	KeyeAccepts, KeyePrepare, KeyeConfigCheck, KeyeShapeFn, KeyePlan, KeyeHead, KeyeGlobalTensors, KeyeLayerTensors,
		0, KeyeBindRefusal,
	KeyeArrange, 0, 0, 0, KeyeReportFields, 0, 0, KeyeLaneSharedCopy, 0, 0
};

static SparkStatus KeyeOpen(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *g)
{
	return SparkGpuStageOpen(&kKeyeSpec, req, model, g);
}

_Static_assert(KEYE_KV_SLOT_BYTES == SPARK_KEYE_VL_MODEL_KV_SLOT_BYTES,
	"Keye-VL KV slot is 512 latent + 64 rope bf16");

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkKeyeVlTp16StageModel, KEYE_REPORT_TAG, "keye_vl", "official",
	KeyeOpen, KeyeStepRun, KeyeStepBegin, KeyeStepLayer, KeyeStepEnd, KeyeFrame, .lane = SparkGpuStageLane,
		.keep_rows = KeyeKeepRows, .tap_plan = KeyeTapPlan)
