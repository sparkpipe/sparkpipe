#include "sparkpipe/spark_gigachat4_tp16_stage_model.h"
#include "gigachat4_stage.h"

#ifndef GIGACHAT4_TP_DEGREE
#error "GIGACHAT4_TP_DEGREE must name the rank count of this build"
#endif

#define GC4_STAGE(V, o_fn, m_fn, s0, s1, tag, rep, name) \
	static const Gc4Variant o_fn##Var = { \
		SPARK_GIGACHAT4_##V##_HIDDEN, SPARK_GIGACHAT4_##V##_LAYERS, SPARK_GIGACHAT4_##V##_FULL_LAYERS, \
		SPARK_GIGACHAT4_##V##_GDN_LAYERS, SPARK_GIGACHAT4_##V##_DENSE_LAYERS, SPARK_GIGACHAT4_##V##_DENSE_INTER, \
		SPARK_GIGACHAT4_##V##_MOE_INTER, SPARK_GIGACHAT4_##V##_EXPERTS, SPARK_GIGACHAT4_##V##_HEADS, \
		SPARK_GIGACHAT4_##V##_GDN_K_HEADS, SPARK_GIGACHAT4_##V##_GDN_V_HEADS, s0, s1, tag, rep \
	}; \
	static const CudaStageKvViewDesc o_fn##Kv[2] = { \
		{ 0u, SPARK_GIGACHAT4_##V##_FULL_LAYERS, 0u, GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, 0u, \
			offsetof(Gc4State, kv_views), 0 }, \
		{ 1u, SPARK_GIGACHAT4_##V##_FULL_LAYERS, 0u, GC4_PAGE_SLOTS, GC4_IDX_PAGE_BYTES, GC4_IDX_SLOT_BYTES, 0u, \
			offsetof(Gc4State, idx_views), 0 } \
	}; \
	static const SparkGpuStageSpec o_fn##Spec = { \
		tag, rep, &o_fn##Var, GIGACHAT4_TP_DEGREE, SPARK_GIGACHAT4_##V##_HIDDEN, GC4_VOCAB, \
		SPARK_GIGACHAT4_##V##_LAYERS, GC4_EPS, SPARK_NAMED_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(Gc4State), \
		SPARK_STATUS_UNSUPPORTED, o_fn##Kv, 2u, Gc4Accepts, Gc4Prepare, Gc4ConfigCheck, Gc4ShapeFn, Gc4Plan, Gc4Head, \
		Gc4GlobalTensors, Gc4LayerTensors, 0, Gc4BindRefusal, Gc4Arrange, 0, 0, Gc4RecurrentParts, Gc4ReportFields, \
		0, 0, Gc4LaneSharedCopy, 0, 0 \
	}; \
	static SparkStatus o_fn(const SparkStageRunnerModelOpen *req, void **m, SparkStageRunnerModelGeometry *g) \
	{ \
		const SparkStatus st = SparkGpuStageOpen(&o_fn##Spec, req, m, g); \
		if (st == SPARK_STATUS_OK) \
			g->sparse_context_threshold = GC4_IDX_TOPK; \
		return st; \
	} \
	SPARK_GPU_STAGE_DEFINE_INTERFACE(m_fn, rep, name, "official", o_fn, Gc4StepRun, Gc4StepBegin, Gc4StepLayer, \
		Gc4StepEnd, Gc4Frame, .lane = SparkGpuStageLane, .keep_rows = Gc4KeepRows, .tap_plan = Gc4TapPlan)

GC4_STAGE(37B, Gc4Open37b, SparkGigaChat437bTp16StageModel,
	1.2909944487358056f, 2.23606797749979f, "sparkpipe_gigachat4_37b", "GC4-37B-STATE", "gigachat4_37b")
GC4_STAGE(708B, Gc4Open708b, SparkGigaChat4708bTp16StageModel,
	2.160246899469287f, 3.7416573867739413f, "sparkpipe_gigachat4_708b", "GC4-708B-STATE", "gigachat4_708b")
