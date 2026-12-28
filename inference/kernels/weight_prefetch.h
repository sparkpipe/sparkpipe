#pragma once

#include <stdint.h>
#include <string.h>
#include "sparkpipe/spark_gpu.h"

#define LM_WEIGHT_PREFETCH_SPANS 8u
#define LM_WEIGHT_PREFETCH_GROUPS 1024u
#define LM_WEIGHT_PREFETCH_PIECE_BYTES 16384u
#define LM_WEIGHT_PREFETCH_BUDGET_BYTES (12u << 20)

typedef struct LmWeightPrefetchGroup
{
	uint64_t address[LM_WEIGHT_PREFETCH_SPANS];
	uint32_t bytes[LM_WEIGHT_PREFETCH_SPANS];
	uint32_t count, total;
	uint64_t progress;
} LmWeightPrefetchGroup;

typedef struct LmWeightPrefetchPlan
{
	SparkGpuStream stream;
	LmWeightPrefetchGroup *host, *device;
	uint32_t capacity, groups, dropped, budget, current_dropped;
} LmWeightPrefetchPlan;

#define SPARK_TP_MESH_AR_EPILOGUE_NONE 0u
#define SPARK_TP_MESH_AR_EPILOGUE_ADD_BF16 1u
#define SPARK_TP_MESH_AR_EPILOGUE_HC_POST4 2u

typedef struct SparkTpMeshArEpilogue
{
	uint32_t kind, width;
	uint16_t *dst;
	const float *hc_post, *hc_comb;
} SparkTpMeshArEpilogue;

typedef struct SparkTpMeshArEpilogueSlot
{
	SparkGpuStream stream;
	uint64_t elements;
	uint32_t consumed;
	SparkTpMeshArEpilogue ep;
} SparkTpMeshArEpilogueSlot;

typedef struct SparkArHcArmReq
{
	SparkGpuStream stream;
	uint64_t elements;
	uint32_t width;
	const float *post, *comb;
	uint16_t *streams;
} SparkArHcArmReq;

#ifdef __cplusplus
extern "C" {
#endif
__attribute__((weak, noinline)) LmWeightPrefetchPlan **LmWeightPrefetchActiveSlot(void)
{
	static __thread LmWeightPrefetchPlan *active = 0;
	return &active;
}

__attribute__((weak, noinline)) SparkTpMeshArEpilogueSlot *SparkArEpilogueTls(void)
{
	static __thread SparkTpMeshArEpilogueSlot slot;
	return &slot;
}
#ifdef __cplusplus
}
#endif

#define SparkTpMeshArEpilogueSlotPtr SparkArEpilogueTls

static inline void LmWeightPrefetchArm(LmWeightPrefetchPlan *plan, SparkGpuStream stream)
{
	if (plan == 0 || plan->host == 0 || plan->device == 0 || plan->capacity == 0u) {
		return;
	}
	plan->stream = stream;
	plan->groups = 0u;
	plan->dropped = 0u;
	plan->current_dropped = 0u;
	plan->budget = LM_WEIGHT_PREFETCH_BUDGET_BYTES;
	memset(plan->host, 0, (size_t)plan->capacity * sizeof(*plan->host));
	*LmWeightPrefetchActiveSlot() = plan;
}

static inline SparkGpuError LmWeightPrefetchDisarm(LmWeightPrefetchPlan *plan, uint32_t publish)
{
	LmWeightPrefetchPlan **slot = LmWeightPrefetchActiveSlot();
	if (plan == 0 || *slot != plan) {
		return SPARK_GPU_SUCCESS;
	}
	*slot = 0;
	if (publish == 0u || plan->groups == 0u) {
		return SPARK_GPU_SUCCESS;
	}
	return SparkGpuMemcpy(
		plan->device, plan->host, (size_t)plan->groups * sizeof(*plan->host), SPARK_GPU_COPY_HOST_TO_DEVICE);
}

static inline LmWeightPrefetchGroup *LmWeightPrefetchSlot(SparkGpuStream stream, uint32_t *resume)
{
	LmWeightPrefetchPlan *plan = *LmWeightPrefetchActiveSlot();
	*resume = 0u;
	if (plan == 0 || plan->stream != stream) {
		return 0;
	}
	if (plan->groups != 0u && plan->host[plan->groups - 1u].count == 0u) {
		*resume = 1u;
		plan->current_dropped = 0u;
		return plan->device + plan->groups - 1u;
	}
	if (plan->groups == plan->capacity) {
		plan->dropped++;
		plan->current_dropped = 1u;
		return 0;
	}
	plan->current_dropped = 0u;
	plan->groups++;
	return plan->device + plan->groups - 1u;
}

static inline uint32_t LmPrefetchReady(const LmWeightPrefetchPlan *plan, SparkGpuStream stream)
{
	if (plan == 0 || plan->stream != stream) {
		return 0u;
	}
	return (plan->groups != 0u && plan->current_dropped == 0u) ? 1u : 0u;
}

static inline void LmWeightPrefetchNote(SparkGpuStream stream, const void *address, uint64_t bytes)
{
	const LmWeightPrefetchPlan *plan = *LmWeightPrefetchActiveSlot();
	const uint64_t start = (uint64_t)(uintptr_t)address;
	if (LmPrefetchReady(plan, stream) == 0u || address == 0 || (start & 15u) != 0u) {
		return;
	}
	LmWeightPrefetchGroup *group = &plan->host[plan->groups - 1u];
	const uint64_t room = plan->budget > group->total ? plan->budget - group->total : 0u;
	const uint64_t take = (bytes < room ? bytes : room) & ~(uint64_t)15u;
	if (take == 0u) {
		return;
	}
	if (group->count != 0u && group->address[group->count - 1u] + group->bytes[group->count - 1u] == start) {
		group->bytes[group->count - 1u] += (uint32_t)take;
	} else if (group->count == LM_WEIGHT_PREFETCH_SPANS) {
		return;
	} else {
		group->address[group->count] = start;
		group->bytes[group->count] = (uint32_t)take;
		group->count++;
	}
	group->total += (uint32_t)take;
}

static inline void SparkArEpilogueArmAdd(SparkGpuStream stream, uint64_t elements, uint16_t *dst)
{
	SparkTpMeshArEpilogueSlot *s = SparkArEpilogueTls();
	s->stream = stream;
	s->elements = elements;
	s->consumed = 0u;
	s->ep.kind = dst != 0 ? SPARK_TP_MESH_AR_EPILOGUE_ADD_BF16 : 0u;
	s->ep.width = 0u;
	s->ep.dst = dst;
	s->ep.hc_post = 0;
	s->ep.hc_comb = 0;
}

#define SparkTpMeshArEpilogueArmAdd SparkArEpilogueArmAdd

static inline void SparkArEpilogueArmHc(const SparkArHcArmReq *r)
{
	SparkTpMeshArEpilogueSlot *s = SparkArEpilogueTls();
	const uint32_t ok = (r->post != 0 && r->comb != 0 && r->streams != 0 && r->width != 0u) ? 1u : 0u;
	s->stream = r->stream;
	s->elements = r->elements;
	s->consumed = 0u;
	s->ep.kind = ok != 0u ? SPARK_TP_MESH_AR_EPILOGUE_HC_POST4 : 0u;
	s->ep.width = r->width;
	s->ep.dst = r->streams;
	s->ep.hc_post = r->post;
	s->ep.hc_comb = r->comb;
}

#define SparkTpMeshArEpilogueArmHc4(sm, el, wd, pst, cmb, sts) \
	SparkArEpilogueArmHc(&(const SparkArHcArmReq){ (sm), (el), (wd), (pst), (cmb), (sts) })

static inline uint32_t SparkArHcValid(const SparkTpMeshArEpilogue *ep, uint64_t elements)
{
	if (ep->kind != SPARK_TP_MESH_AR_EPILOGUE_HC_POST4) {
		return 1u;
	}
	if (ep->width == 0u || (ep->width & 7u) != 0u) {
		return 0u;
	}
	return (elements % ep->width) == 0u ? 1u : 0u;
}

static inline uint32_t SparkArGatherValid(const SparkTpMeshArEpilogue *ep, uint64_t slice, uint32_t deg)
{
	if (deg == 0u) {
		return 1u;
	}
	if (ep->kind != SPARK_TP_MESH_AR_EPILOGUE_HC_POST4 || (ep->width % deg) != 0u) {
		return 0u;
	}
	const uint32_t part = ep->width / deg;
	return ((part & 7u) == 0u && (slice % part) == 0u) ? 1u : 0u;
}

static inline SparkTpMeshArEpilogue SparkArEpilogueTake(
	SparkGpuStream stream,
	uint64_t elements,
	uint64_t slice,
	uint32_t gather_deg)
{
	SparkTpMeshArEpilogueSlot *s = SparkArEpilogueTls();
	SparkTpMeshArEpilogue out = { 0u, 0u, 0, 0, 0 };
	if (s->ep.kind == 0u || s->stream != stream || s->elements != elements) {
		return out;
	}
	if ((elements & 7u) != 0u || (slice & 7u) != 0u || (((uintptr_t)s->ep.dst) & 15u) != 0u) {
		return out;
	}
	if (SparkArHcValid(&s->ep, elements) == 0u || SparkArGatherValid(&s->ep, slice, gather_deg) == 0u) {
		return out;
	}
	out = s->ep;
	s->ep.kind = 0u;
	s->consumed = 1u;
	return out;
}

#define SparkTpMeshArEpilogueTake SparkArEpilogueTake

static inline uint32_t SparkArEpilogueDone(void)
{
	SparkTpMeshArEpilogueSlot *s = SparkArEpilogueTls();
	const uint32_t c = s->consumed;
	s->ep.kind = 0u;
	s->consumed = 0u;
	return c;
}

#define SparkTpMeshArEpilogueConsumed SparkArEpilogueDone
