#include "sparkpipe/spark_gigachat4_tp16_stage_model.h"
#include "gigachat4_stage.h"

#define GC4_STAGE(o_fn, m_fn, h, l, fl, gdn, dl, di, mi, ex, qh, kh, vh, s0, s1, tag, rep, name) \
	static const Gc4Variant o_fn##Var = { h, l, fl, gdn, dl, di, mi, ex, qh, kh, vh, s0, s1, tag, rep }; \
	static const CudaStageKvViewDesc o_fn##Kv[2] = { \
		{ 0u, fl, 0u, GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, 0u, offsetof(Gc4State, kv_views), 0 }, \
		{ 1u, fl, 0u, GC4_PAGE_SLOTS, GC4_IDX_PAGE_BYTES, GC4_IDX_SLOT_BYTES, 0u, offsetof(Gc4State, idx_views), 0 } \
	}; \
	static const SparkGpuStageSpec o_fn##Spec = { \
		tag, rep, &o_fn##Var, GIGACHAT4_TP_DEGREE, h, GC4_VOCAB, l, GC4_EPS, SPARK_NAMED_PACK_ALIGNMENT, 1u, 1u, \
		(uint32_t)sizeof(Gc4State), SPARK_STATUS_UNSUPPORTED, o_fn##Kv, 2u, Gc4Accepts, Gc4Prepare, \
		Gc4ConfigCheck, Gc4ShapeFn, Gc4Plan, Gc4Head, Gc4GlobalTensors, Gc4LayerTensors, 0, Gc4BindRefusal, \
		Gc4Arrange, 0, 0, Gc4RecurrentParts, Gc4ReportFields, 0, 0, Gc4LaneSharedCopy, 0, 0 \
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

GC4_STAGE(Gc4Open37b, SparkGigaChat437bTp16StageModel, 2048u, 45u, 11u, 34u, 2u, 12288u, 1024u, 160u, 32u, 8u, 32u,
	1.2909944487358056f, 2.23606797749979f, "sparkpipe_gigachat4_37b", "GC4-37B-STATE", "gigachat4_37b")
GC4_STAGE(Gc4Open708b, SparkGigaChat4708bTp16StageModel, 4096u, 60u, 15u, 45u, 1u, 16384u, 1536u, 256u, 64u, 16u, 64u,
	2.160246899469287f, 3.7416573867739413f, "sparkpipe_gigachat4_708b", "GC4-708B-STATE", "gigachat4_708b")
