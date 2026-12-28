#include "sparkpipe/spark_gigachat4_tp16_stage_model.h"
#include "gigachat4_stage.h"

#ifndef GIGACHAT4_TP_DEGREE
#error "GIGACHAT4_TP_DEGREE must name the rank count of this build"
#endif

static const Gc4Variant kGc4Var37b = {
	SPARK_GIGACHAT4_37B_HIDDEN, SPARK_GIGACHAT4_37B_LAYERS, SPARK_GIGACHAT4_37B_FULL_LAYERS,
	SPARK_GIGACHAT4_37B_GDN_LAYERS, SPARK_GIGACHAT4_37B_DENSE_LAYERS, SPARK_GIGACHAT4_37B_DENSE_INTER,
	SPARK_GIGACHAT4_37B_MOE_INTER, SPARK_GIGACHAT4_37B_EXPERTS, SPARK_GIGACHAT4_37B_HEADS,
	SPARK_GIGACHAT4_37B_GDN_K_HEADS, SPARK_GIGACHAT4_37B_GDN_V_HEADS,
	1.2909944487358056f, 2.23606797749979f, "sparkpipe_gigachat4_37b", "GC4-37B-STATE"
};

static const Gc4Variant kGc4Var708b = {
	SPARK_GIGACHAT4_708B_HIDDEN, SPARK_GIGACHAT4_708B_LAYERS, SPARK_GIGACHAT4_708B_FULL_LAYERS,
	SPARK_GIGACHAT4_708B_GDN_LAYERS, SPARK_GIGACHAT4_708B_DENSE_LAYERS, SPARK_GIGACHAT4_708B_DENSE_INTER,
	SPARK_GIGACHAT4_708B_MOE_INTER, SPARK_GIGACHAT4_708B_EXPERTS, SPARK_GIGACHAT4_708B_HEADS,
	SPARK_GIGACHAT4_708B_GDN_K_HEADS, SPARK_GIGACHAT4_708B_GDN_V_HEADS,
	2.160246899469287f, 3.7416573867739413f, "sparkpipe_gigachat4_708b", "GC4-708B-STATE"
};

static const CudaStageKvViewDesc kGc4Kv37b[2] = {
	{ 0u, SPARK_GIGACHAT4_37B_FULL_LAYERS, 0u, GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, 0u,
		offsetof(Gc4State, kv_views), 0 },
	{ 1u, SPARK_GIGACHAT4_37B_FULL_LAYERS, 0u, GC4_PAGE_SLOTS, GC4_IDX_PAGE_BYTES, GC4_IDX_SLOT_BYTES, 0u,
		offsetof(Gc4State, idx_views), 0 }
};

static const CudaStageKvViewDesc kGc4Kv708b[2] = {
	{ 0u, SPARK_GIGACHAT4_708B_FULL_LAYERS, 0u, GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, 0u,
		offsetof(Gc4State, kv_views), 0 },
	{ 1u, SPARK_GIGACHAT4_708B_FULL_LAYERS, 0u, GC4_PAGE_SLOTS, GC4_IDX_PAGE_BYTES, GC4_IDX_SLOT_BYTES, 0u,
		offsetof(Gc4State, idx_views), 0 }
};

static const SparkGpuStageSpec kGc4Spec37b = {
	"sparkpipe_gigachat4_37b", "GC4-37B-STATE", &kGc4Var37b, GIGACHAT4_TP_DEGREE,
	SPARK_GIGACHAT4_37B_HIDDEN, GC4_VOCAB, SPARK_GIGACHAT4_37B_LAYERS, GC4_EPS,
	SPARK_NAMED_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(Gc4State), SPARK_STATUS_UNSUPPORTED, kGc4Kv37b, 2u,
	Gc4Accepts, Gc4Prepare, Gc4ConfigCheck, Gc4ShapeFn, Gc4Plan, Gc4Head, Gc4GlobalTensors, Gc4LayerTensors, 0,
		Gc4BindRefusal,
	Gc4Arrange, 0, 0, Gc4RecurrentParts, Gc4ReportFields, 0, 0, Gc4LaneSharedCopy, 0, 0
};

static const SparkGpuStageSpec kGc4Spec708b = {
	"sparkpipe_gigachat4_708b", "GC4-708B-STATE", &kGc4Var708b, GIGACHAT4_TP_DEGREE,
	SPARK_GIGACHAT4_708B_HIDDEN, GC4_VOCAB, SPARK_GIGACHAT4_708B_LAYERS, GC4_EPS,
	SPARK_NAMED_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(Gc4State), SPARK_STATUS_UNSUPPORTED, kGc4Kv708b, 2u,
	Gc4Accepts, Gc4Prepare, Gc4ConfigCheck, Gc4ShapeFn, Gc4Plan, Gc4Head, Gc4GlobalTensors, Gc4LayerTensors, 0,
		Gc4BindRefusal,
	Gc4Arrange, 0, 0, Gc4RecurrentParts, Gc4ReportFields, 0, 0, Gc4LaneSharedCopy, 0, 0
};

static SparkStatus Gc4Open37b(const SparkStageRunnerModelOpen *req, void **model,
	SparkStageRunnerModelGeometry *g)
{
	const SparkStatus st = SparkGpuStageOpen(&kGc4Spec37b, req, model, g);
	if ( st == SPARK_STATUS_OK ) g->sparse_context_threshold = GC4_IDX_TOPK;
	return st;
}

static SparkStatus Gc4Open708b(const SparkStageRunnerModelOpen *req, void **model,
	SparkStageRunnerModelGeometry *g)
{
	const SparkStatus st = SparkGpuStageOpen(&kGc4Spec708b, req, model, g);
	if ( st == SPARK_STATUS_OK ) g->sparse_context_threshold = GC4_IDX_TOPK;
	return st;
}

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkGigaChat437bTp16StageModel, "GC4-37B-STATE", "gigachat4_37b", "official",
	Gc4Open37b, Gc4StepRun, Gc4StepBegin, Gc4StepLayer, Gc4StepEnd, Gc4Frame, .lane = SparkGpuStageLane,
		.keep_rows = Gc4KeepRows, .tap_plan = Gc4TapPlan)

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkGigaChat4708bTp16StageModel, "GC4-708B-STATE", "gigachat4_708b", "official",
	Gc4Open708b, Gc4StepRun, Gc4StepBegin, Gc4StepLayer, Gc4StepEnd, Gc4Frame, .lane = SparkGpuStageLane,
		.keep_rows = Gc4KeepRows, .tap_plan = Gc4TapPlan)
