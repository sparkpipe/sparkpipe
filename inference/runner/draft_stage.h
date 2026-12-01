#ifndef SPARKPIPE_INFERENCE_RUNNER_DRAFT_STAGE_H
#define SPARKPIPE_INFERENCE_RUNNER_DRAFT_STAGE_H

#include "inference/kernels/dspark_draft_stage_common.h"

typedef struct SparkDraftProposePlan
{
	uint32_t source;
	uint32_t requested;
	uint32_t limit;
	uint32_t drafts;
	uint32_t tree;
	uint64_t checked;
} SparkDraftProposePlan;

static inline SparkStatus SparkDraftStageClose(void *state, SparkGpuStream stream, SparkDrafterGraphCache *graphs,
	SparkDrafterTopkBf16Workspace *topk, void *const *dev_bufs, uint32_t dev_count, void *const *host_bufs, uint32_t host_count,
	SparkWeightdLazyPack *pack, DsparkRingPool *ring, DsparkPagedPool *paged)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( state == 0 )
		return SPARK_STATUS_OK;
	if ( stream != 0 )
		(void)SparkGpuStreamSynchronize(stream);
	if ( graphs != 0 )
		SparkDrafterGraphCacheDestroy(graphs);
	if ( paged != 0 )
		DsparkPagedFreeAll(paged);
	if ( topk != 0 )
		SparkDrafterTopkBf16Free(topk);
	if ( dev_bufs != 0 && dev_count != 0u )
		DsparkFreeDeviceBuffers(dev_bufs, dev_count);
	if ( host_bufs != 0 && host_count != 0u )
		DsparkFreeHostBuffers(host_bufs, host_count);
	if ( stream != 0 )
		(void)SparkGpuStreamDestroy(stream);
	if ( pack != 0 )
		status = SparkWeightdLazyPackDestroy(pack);
	if ( ring != 0 )
		DsparkRingPoolDestroy(ring);
	free(state);
	return status;
}

static inline SparkStatus SparkDraftStageProposeRingBegin(DsparkRingPool *ring, const SparkDraftServerRequest *request, uint64_t first,
	uint32_t max_drafts, uint32_t capacity, SparkGpuStream stream, DsparkRingCopySlotsFn copy_fn, void *copy_ctx,
	DsparkRingSequence **seq_out, SparkDraftProposePlan *plan, uint32_t *count)
{
	SparkStatus status;
	*count = 0u;
	plan->source = request->speculator_mask & (~request->speculator_mask + 1u);
	plan->requested = request->depth < request->max_depth ? request->depth : request->max_depth;
	plan->limit = request->node_capacity != 0u && request->node_capacity < capacity ? request->node_capacity : capacity;
	plan->checked = first;
	if ( plan->limit == 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = DsparkRingPrepareProposeContext(ring, request, first, stream, seq_out, &plan->checked, copy_fn, copy_ctx);
	if ( status != SPARK_STATUS_OK )
		return status;
	plan->drafts = plan->requested < max_drafts ? plan->requested : max_drafts;
	if ( plan->drafts > plan->limit - 1u )
		plan->drafts = plan->limit - 1u;
	plan->tree = plan->limit > (plan->requested > plan->drafts ? plan->requested : plan->drafts) + 1u ? 1u : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkDraftStageProposePagedBegin(DsparkPagedPool *paged, const SparkDraftServerRequest *request, uint32_t max_drafts,
	uint32_t capacity, SparkGpuStream settle_stream, DsparkPagedCopyRowsFn copy_fn, void *copy_ctx, DsparkPagedSequence **seq_out, SparkDraftProposePlan *plan, uint32_t *count)
{
	DsparkPagedSequence *sequence = DsparkPagedFind(paged, request->sequence_id, 0u);
	*count = 0u;
	plan->source = request->speculator_mask & (~request->speculator_mask + 1u);
	plan->requested = request->depth < request->max_depth ? request->depth : request->max_depth;
	plan->limit = request->node_capacity != 0u && request->node_capacity < capacity ? request->node_capacity : capacity;
	plan->checked = 0u;
	if ( plan->limit == 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( DsparkPagedCovers(paged, sequence, request->position) == 0u )
		return SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS;
	if ( sequence != 0 && DsparkPagedComplete(paged, sequence, request->position) == 0u )
	{
		const SparkStatus fill = DsparkPagedFillFromDonors(paged, sequence, request, copy_fn, copy_ctx);
		if ( fill != SPARK_STATUS_OK )
			return settle_stream != 0 ? DsparkSettle(settle_stream, fill) : SPARK_STATUS_IO_ERROR;
	}
	if ( sequence != 0 && DsparkPagedTokensMatch(paged, sequence, request) == 0u )
		return settle_stream != 0 ? DsparkSettle(settle_stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT) : SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT;
	*seq_out = sequence;
	plan->drafts = plan->requested < max_drafts ? plan->requested : max_drafts;
	if ( plan->drafts > plan->limit - 1u )
		plan->drafts = plan->limit - 1u;
	plan->tree = plan->limit > (plan->requested > plan->drafts ? plan->requested : plan->drafts) + 1u ? 1u : 0u;
	return SPARK_STATUS_OK;
}

#define SPARK_DRAFT_STAGE_EXPORT(PREFIX, NAME_STR, OPEN_FN, INGEST_FN, PROPOSE_FN, CLOSE_FN) \
	static const SparkDrafterModuleInterface PREFIX##_interface = { \
		SPARK_DRAFTER_MODULE_ABI_VERSION, (uint32_t)sizeof(SparkDrafterModuleInterface), NAME_STR, \
		OPEN_FN, INGEST_FN, PROPOSE_FN, CLOSE_FN, \
	}; \
	__attribute__((visibility("default"))) const SparkDrafterModuleInterface *spark_drafter_module_interface(void) \
	{ \
		return &PREFIX##_interface; \
	}

#define SPARK_DRAFT_STAGE_RING_OPEN(PREFIX, STATE_TYPE, RING_BYTES, PACK_MSG, CLOSE_FN, INIT_FN) \
	static uint32_t PREFIX##CapCb(const void *opaque) { return ((const STATE_TYPE *)opaque)->ring.capacity; } \
	static SparkStatus PREFIX##Open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind) \
	{ \
		STATE_TYPE *state = (STATE_TYPE *)calloc(1u, sizeof(*state)); \
		return DsparkDrafterOpen(lane, (RING_BYTES), "lane %s has a context cap below one sequence's window", \
			PACK_MSG, true, state_out, bind, state, state != 0 ? &state->pack : 0, state != 0 ? &state->stream : 0, \
			CLOSE_FN, INIT_FN, PREFIX##CapCb); \
	}

#define SPARK_DRAFT_STAGE_RING_CACHE_EXPORT(FN_NAME, STATE_TYPE, LAYERS, LAYER_KV) \
	__attribute__((visibility("default"))) SparkStatus FN_NAME(void *opaque, uint64_t sequence_id, uint32_t layer, \
		uint16_t *keys, uint16_t *values, int64_t *positions) \
	{ \
		STATE_TYPE *state = (STATE_TYPE *)opaque; \
		if ( state == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND); \
		return DsparkRingCacheReadback(&state->ring, (LAYERS), (LAYER_KV), sequence_id, layer, keys, values, positions); \
	}

#define SPARK_DRAFT_STAGE_EXPORT_STANDARD_COMMON(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
	static SparkStatus PREFIX##Open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind) \
	{ return DsparkStandardOpen(&(CFG), lane, state_out, bind); } \
	SPARK_DRAFT_STAGE_EXPORT(PREFIX, NAME_STR, PREFIX##Open, DsparkStandardIngest, DsparkStandardPropose, DsparkStandardClose) \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_forward(void *opaque, uint64_t sequence_id, uint32_t anchor, \
		uint64_t position, uint16_t *y, uint64_t *elapsed_ns) \
	{ return DsparkStandardForwardDiag(opaque, sequence_id, anchor, position, y, elapsed_ns); } \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_trace(void *opaque, uint64_t sequence_id, uint32_t anchor, \
		uint64_t position, uint32_t layers, uint16_t *hidden) \
	{ return DsparkStandardTraceDiag(opaque, sequence_id, anchor, position, layers, hidden); }

#define SPARK_DRAFT_STAGE_EXPORT_STANDARD_RING(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
	SPARK_DRAFT_STAGE_EXPORT_STANDARD_COMMON(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_cache(void *opaque, uint64_t sequence_id, uint32_t layer, \
		uint16_t *keys, uint16_t *values, int64_t *positions) \
	{ return DsparkStandardCacheRing(opaque, sequence_id, layer, keys, values, positions); }

#define SPARK_DRAFT_STAGE_EXPORT_STANDARD_PAGED(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
	SPARK_DRAFT_STAGE_EXPORT_STANDARD_COMMON(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_cache(void *opaque, uint64_t sequence_id, uint32_t layer, \
		uint64_t first, uint32_t count, uint16_t *keys, uint16_t *values) \
	{ return DsparkStandardCachePaged(opaque, sequence_id, layer, first, count, keys, values); }

#endif
