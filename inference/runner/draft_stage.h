#ifndef SPARKPIPE_INFERENCE_RUNNER_DRAFT_STAGE_H
#define SPARKPIPE_INFERENCE_RUNNER_DRAFT_STAGE_H

#include "inference/kernels/dspark_draft_stage_common.h"
#define DSPARK_A256 _Alignas(256)
#define DSPARK_Z0 DA_P(0)
#define DSPARK_U0 DA_U32(0u)
#define DSPARK_F0 DA_F32(0.0f)
#define DSPARK_FP(x) DA_P(f->x)
#define DSPARK_SDP(x) DA_P(st->dev->x)
static inline const uint64_t *DsparkDevPtrAddr(const void *slot) {
	const uint64_t *p = 0;
	memcpy(&p, &slot, sizeof(p));
	return p;
}
#define DSPARK_SKL2_1D(fn, id, gx, gy, bx, s, ...) \
	fn##SKL2_LAUNCH((id), (gx), (gy), 1u, (bx), 1u, 0u, (s), __VA_ARGS__)
#define DSPARK_HOST_STAGE_STRUCT(Name, Rows, Width, DraftT, PicksT) \
	typedef struct Name { \
		uint16_t taps[(uint64_t)(Rows) * (Width)]; \
		uint32_t positions[(Rows)]; \
		DraftT draft; \
		PicksT picks; \
	} Name

#define DSPARK_STAGE_INGEST_RING(st, taps_n, hid, rows_cap, fr, fn) \
	DsparkRingIngestFrame(&(st)->ring, (taps_n), (hid), (rows_cap), (fr), (st)->host->taps, \
		(st)->host->positions, (st)->dev->taps, (st)->dev->positions, (st)->stream, &(st)->frames, &(st)->rows, (fn), (st))

typedef struct SparkDraftProposePlan {
    uint32_t source;
    uint32_t requested;
    uint32_t limit;
    uint32_t drafts;
    uint32_t tree;
    uint64_t checked;
} SparkDraftProposePlan;

typedef struct SparkDraftCloseCtx {
    void *state;
    SparkGpuStream stream;
    SparkDrafterGraphCache *graphs;
    SparkDrafterTopkBf16Workspace *topk;
    void *const *dev_bufs;
    uint32_t dev_count;
    void *const *host_bufs;
    uint32_t host_count;
    SparkWeightdLazyPack *pack;
    DsparkRingPool *ring;
    DsparkPagedPool *paged;
} SparkDraftCloseCtx;

typedef struct SparkDraftRingBeginCtx {
    DsparkRingPool *ring;
    const SparkDraftServerRequest *req;
    uint64_t first;
    uint32_t max_drafts;
    uint32_t cap;
    SparkGpuStream stream;
    DsparkRingCopySlotsFn copy_fn;
    void *ctx;
    DsparkRingSequence **seq_out;
    SparkDraftProposePlan *plan;
    uint32_t *count;
} SparkDraftRingBeginCtx;

typedef struct SparkDraftPagedBeginCtx {
    DsparkPagedPool *paged;
    const SparkDraftServerRequest *req;
    uint32_t max_drafts;
    uint32_t cap;
    SparkGpuStream settle;
    DsparkPagedCopyRowsFn copy_fn;
    void *ctx;
    DsparkPagedSequence **seq_out;
    SparkDraftProposePlan *plan;
    uint32_t *count;
} SparkDraftPagedBeginCtx;

static inline void spark_draft_free_state(void *state)
{
    free(state);
}

static inline SparkStatus SparkDraftCloseRun(const SparkDraftCloseCtx *c)
{
    SparkStatus st = SPARK_STATUS_OK;
    if (c->state == 0) {
        return SPARK_STATUS_OK;
    }
    if (c->stream != 0) {
        (void)SparkGpuStreamSynchronize(c->stream);
    }
    if (c->graphs != 0) {
        SparkDrafterGraphCacheDestroy(c->graphs);
    }
    if (c->paged != 0) {
        DsparkPagedFreeAll(c->paged);
    }
    if (c->topk != 0) {
        SparkDrafterTopkBf16Free(c->topk);
    }
    if (c->dev_bufs != 0 && c->dev_count != 0u) {
        DsparkFreeDeviceBuffers(c->dev_bufs, c->dev_count);
    }
    if (c->host_bufs != 0 && c->host_count != 0u) {
        DsparkFreeHostBuffers(c->host_bufs, c->host_count);
    }
    if (c->stream != 0) {
        (void)SparkGpuStreamDestroy(c->stream);
    }
    if (c->pack != 0) {
        st = SparkWeightdLazyPackDestroy(c->pack);
    }
    if (c->ring != 0) {
        DsparkRingPoolDestroy(c->ring);
    }
    spark_draft_free_state(c->state);
    return st;
}

#define SparkDraftStageClose(st_, str_, gr_, tk_, db_, dc_, hb_, hc_, pk_, rg_, pg_) \
    SparkDraftCloseRun(&(const SparkDraftCloseCtx){ \
        (st_), (str_), (gr_), (tk_), (db_), (dc_), (hb_), (hc_), (pk_), (rg_), (pg_) })

static inline SparkStatus SparkDraftPlanInit(
    const SparkDraftServerRequest *req,
    uint32_t cap,
    uint64_t checked,
    SparkDraftProposePlan *plan,
    uint32_t *count)
{
    *count = 0u;
    plan->source = req->speculator_mask & (~req->speculator_mask + 1u);
    plan->requested = req->depth < req->max_depth ? req->depth : req->max_depth;
    plan->limit = (req->node_capacity != 0u && req->node_capacity < cap)
        ? req->node_capacity
        : cap;
    plan->checked = checked;
    if (plan->limit == 0u) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

static inline void SparkDraftPlanFinish(uint32_t max_drafts, SparkDraftProposePlan *plan)
{
    uint32_t span;
    plan->drafts = plan->requested < max_drafts ? plan->requested : max_drafts;
    if (plan->drafts > plan->limit - 1u) {
        plan->drafts = plan->limit - 1u;
    }
    span = plan->requested > plan->drafts ? plan->requested : plan->drafts;
    plan->tree = (uint64_t)plan->limit > (uint64_t)span + 1u ? 1u : 0u;
}

static inline SparkStatus SparkDraftRingBegin(const SparkDraftRingBeginCtx *a)
{
    SparkStatus st = SparkDraftPlanInit(a->req, a->cap, a->first, a->plan, a->count);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = DsparkRingPrepareProposeContext(
        a->ring, a->req, a->first, a->stream, a->seq_out, &a->plan->checked, a->copy_fn, a->ctx);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    SparkDraftPlanFinish(a->max_drafts, a->plan);
    return SPARK_STATUS_OK;
}

#define SparkDraftStageProposeRingBegin(rg_, rq_, fi_, md_, cp_, st_, cf_, cx_, so_, pl_, cn_) \
    SparkDraftRingBegin(&(const SparkDraftRingBeginCtx){ \
        (rg_), (rq_), (fi_), (md_), (cp_), (st_), (cf_), (cx_), (so_), (pl_), (cn_) })

static inline SparkStatus SparkDraftPagedSettle(SparkGpuStream settle, SparkStatus fallback, SparkStatus err)
{
    return settle != 0 ? DsparkSettle(settle, fallback) : err;
}

static inline SparkStatus SparkDraftPagedBegin(const SparkDraftPagedBeginCtx *a)
{
    SparkStatus st = SparkDraftPlanInit(a->req, a->cap, 0u, a->plan, a->count);
    DsparkPagedSequence *s;
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    s = DsparkPagedFind(a->paged, a->req->sequence_id, 0u);
    if (DsparkPagedCovers(a->paged, s, a->req->position) == 0u) {
        return SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS;
    }
    if (s != 0 && DsparkPagedComplete(a->paged, s, a->req->position) == 0u) {
        SparkStatus fill = DsparkPagedFillFromDonors(a->paged, s, a->req, a->copy_fn, a->ctx);
        if (fill != SPARK_STATUS_OK) {
            return SparkDraftPagedSettle(a->settle, fill, SPARK_STATUS_IO_ERROR);
        }
    }
    if (s != 0 && DsparkPagedTokensMatch(a->paged, s, a->req) == 0u) {
        return SparkDraftPagedSettle(
            a->settle,
            SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT,
            SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
    }
    *a->seq_out = s;
    SparkDraftPlanFinish(a->max_drafts, a->plan);
    return SPARK_STATUS_OK;
}

#define SparkDraftStageProposePagedBegin(pg_, rq_, md_, cp_, st_, cf_, cx_, so_, pl_, cn_) \
    SparkDraftPagedBegin(&(const SparkDraftPagedBeginCtx){ \
        (pg_), (rq_), (md_), (cp_), (st_), (cf_), (cx_), (so_), (pl_), (cn_) })

#define DSPARK_GRID_DRAFT_STRUCT(Name, Block, Window) \
    typedef struct Name { \
        uint16_t *cache; \
        uint64_t seed; \
        uint32_t positions[(Block)], anchor, mask, greedy, top_k; \
        float inverse_temperature, nucleus; \
        uint32_t start, block_at, masked, splits, tree; \
        uint8_t valid[(Window)]; \
    } Name

#define DSPARK_GRID_PICKS_STRUCT(Name, Drafts, BranchLen) \
    typedef struct Name { \
        uint32_t tokens[(Drafts)]; \
        float scores[(Drafts)]; \
        uint32_t branch_tokens[(Drafts)][(BranchLen)]; \
        float branch_scores[(Drafts)][(BranchLen)]; \
    } Name

#define DSPARK_GRID_PREPARE_RING(FN, STATE_T, DRAFT_T, VOCAB, BLK, WIN, SLID, PER_ROW, SPL_KEYS) \
    static SparkStatus FN( \
        STATE_T *st, DsparkRingSequence *seq, uint32_t anchor, uint64_t pos, \
        uint64_t chk, const SparkRowSampling *samp, uint32_t tree, uint32_t *spl_out) \
    { \
        DRAFT_T *d = st->forward.host_draft; \
        if (anchor >= (VOCAB) || pos > UINT32_MAX - (uint32_t)(BLK)) { \
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); \
        } \
        memset(d, 0, offsetof(DRAFT_T, valid)); \
        d->cache = seq->cache; \
        for (uint32_t r = 0u; r < (BLK); r++) { \
            d->positions[r] = (uint32_t)(pos + r); \
        } \
        d->anchor = anchor; \
        d->mask = st->mask_token; \
        d->greedy = samp->inverse_temperature > 0.0f ? 0u : 1u; \
        d->seed = samp->seed; \
        d->inverse_temperature = samp->inverse_temperature; \
        d->nucleus = samp->nucleus < 1.0f ? samp->nucleus : 0.0f; \
        d->top_k = samp->top_k; \
        d->tree = tree; \
        DsparkRingSpan( \
            (WIN), (BLK), (SLID), (PER_ROW), seq, chk, pos, \
            &d->start, &d->block_at, &d->masked, d->valid, sizeof(d->valid)); \
        d->splits = (d->block_at - d->start + (SPL_KEYS) - 1u) / (SPL_KEYS); \
        if (spl_out != 0) { \
            *spl_out = d->splits; \
        } \
        if (SparkGpuMemcpyAsync( \
                st->forward.draft, d, sizeof(*d), \
                SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS) { \
            SPARK_FAIL(SPARK_STATUS_IO_ERROR); \
        } \
        return SPARK_STATUS_OK; \
    }

#define SPARK_DRAFT_STAGE_EXPORT(PREFIX, NAME_STR, OPEN_FN, INGEST_FN, PROPOSE_FN, CLOSE_FN) \
    static const SparkDrafterModuleInterface PREFIX##_interface = { \
        SPARK_DRAFTER_MODULE_ABI_VERSION, \
        (uint32_t)sizeof(SparkDrafterModuleInterface), \
        NAME_STR, OPEN_FN, INGEST_FN, PROPOSE_FN, CLOSE_FN \
    }; \
    __attribute__((visibility("default"))) \
    const SparkDrafterModuleInterface *spark_drafter_module_interface(void) \
    { \
        return &PREFIX##_interface; \
    }

static inline SparkStatus SparkDraftSettleInit(SparkGpuStream stream, SparkStatus status)
{
    return status == SPARK_STATUS_OK ? DsparkSettle(stream, SPARK_STATUS_OK) : status;
}

typedef struct SparkDraftOpenSpec {
    uint64_t ring_bytes;
    size_t state_bytes;
    size_t pack_off;
    size_t stream_off;
    const char *cap_msg;
    const char *pack_msg;
    DsparkCloseFn close_fn;
    DsparkInitFn init_fn;
    DsparkCapFn cap_fn;
} SparkDraftOpenSpec;

static inline SparkStatus SparkDraftOpenRing(
    const SparkDraftOpenSpec *spec,
    const SparkDrafterModuleLane *lane,
    void **state_out,
    SparkDrafterModuleBind *bind)
{
    uint8_t *st = (uint8_t *)calloc(1u, spec->state_bytes);
    SparkWeightdLazyPack **pk = st != 0 ? (SparkWeightdLazyPack **)(void *)(st + spec->pack_off) : 0;
    SparkGpuStream *sm = st != 0 ? (SparkGpuStream *)(void *)(st + spec->stream_off) : 0;
    return DsparkDrafterOpen(
        lane, spec->ring_bytes, spec->cap_msg, spec->pack_msg,
        true, state_out, bind, st, pk, sm, spec->close_fn, spec->init_fn, spec->cap_fn);
}

#define SPARK_DRAFT_STAGE_INIT_STEPS(FN_NAME, STATE_T, WEIGHTS_FN, SCRATCH_FN, TAIL_FN) \
    static SparkStatus FN_NAME(void *o, const SparkDrafterModuleLane *l) \
    { \
        STATE_T *st = (STATE_T *)o; \
        SparkStatus s = WEIGHTS_FN(st, l->pack_path); \
        if (s == SPARK_STATUS_OK) { \
            s = SCRATCH_FN(st, l->context_bytes); \
        } \
        return s == SPARK_STATUS_OK ? TAIL_FN(st) : s; \
    }

#define SPARK_DRAFT_STAGE_RING_OPEN(PREFIX, STATE_TYPE, RING_BYTES, PACK_MSG, CLOSE_FN, INIT_FN) \
    static uint32_t PREFIX##CapCb(const void *opaque) \
    { \
        return ((const STATE_TYPE *)opaque)->ring.capacity; \
    } \
    static SparkStatus PREFIX##Open( \
        const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind) \
    { \
        const SparkDraftOpenSpec spec = { \
            (RING_BYTES), sizeof(STATE_TYPE), offsetof(STATE_TYPE, pack), offsetof(STATE_TYPE, stream), \
            "lane %s has a context cap below one sequence's window", PACK_MSG, CLOSE_FN, INIT_FN, PREFIX##CapCb \
        }; \
        return SparkDraftOpenRing(&spec, lane, state_out, bind); \
    }

#define SPARK_DRAFT_STAGE_RING_CACHE_EXPORT(FN_NAME, STATE_TYPE, LAYERS, LAYER_KV) \
    __attribute__((visibility("default"))) SparkStatus FN_NAME( \
        void *opaque, uint64_t seq_id, uint32_t l, uint16_t *k, uint16_t *v, int64_t *pos) \
    { \
        STATE_TYPE *st = (STATE_TYPE *)opaque; \
        if (st == 0) { \
            SPARK_FAIL(SPARK_STATUS_NOT_FOUND); \
        } \
        return DsparkRingCacheReadback(&st->ring, (LAYERS), (LAYER_KV), seq_id, l, k, v, pos); \
    }

#define SPARK_DRAFT_STAGE_EXPORT_STANDARD_COMMON(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
    static SparkStatus PREFIX##Open( \
        const SparkDrafterModuleLane *l, void **s, SparkDrafterModuleBind *b) \
    { \
        return DsparkStandardOpen(&(CFG), l, s, b); \
    } \
    SPARK_DRAFT_STAGE_EXPORT( \
        PREFIX, NAME_STR, PREFIX##Open, \
        DsparkStandardIngest, DsparkStandardPropose, DsparkStandardClose) \
    __attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_forward( \
        void *o, uint64_t id, uint32_t a, uint64_t p, uint16_t *y, uint64_t *ns) \
    { \
        return DsparkStandardForwardDiag(o, id, a, p, y, ns); \
    } \
    __attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_trace( \
        void *o, uint64_t id, uint32_t a, uint64_t p, uint32_t l, uint16_t *h) \
    { \
        return DsparkStandardTraceDiag(o, id, a, p, l, h); \
    }

#define SPARK_DRAFT_STAGE_EXPORT_STANDARD_RING(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
    SPARK_DRAFT_STAGE_EXPORT_STANDARD_COMMON(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
    __attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_cache( \
        void *o, uint64_t id, uint32_t l, uint16_t *k, uint16_t *v, int64_t *p) \
    { \
        return DsparkStandardCacheRing(o, id, l, k, v, p); \
    }

#define SPARK_DRAFT_STAGE_EXPORT_STANDARD_PAGED(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
    SPARK_DRAFT_STAGE_EXPORT_STANDARD_COMMON(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
    __attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_cache( \
        void *o, uint64_t id, uint32_t l, uint64_t f, uint32_t c, uint16_t *k, uint16_t *v) \
    { \
        return DsparkStandardCachePaged(o, id, l, f, c, k, v); \
    }


static inline SparkDrafterGraphSlot *SparkDraftGraphFind(SparkDrafterGraphCache *cache, uint64_t key)
{
    for (uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS; ++i) {
        SparkDrafterGraphSlot *sl = &cache->slots[i];
        if ((sl->valid != 0u || sl->warmed != 0u) && sl->key == key) {
            return sl;
        }
    }
    return 0;
}

static inline SparkDrafterGraphSlot *SparkDraftGraphClaim(SparkDrafterGraphCache *cache, uint64_t key)
{
    SparkDrafterGraphSlot *slot = 0;
    for (uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS; ++i) {
        if (cache->slots[i].valid == 0u && cache->slots[i].warmed == 0u) {
            slot = &cache->slots[i];
            break;
        }
    }
    if (slot == 0) {
        slot = &cache->slots[0];
        for (uint32_t i = 1u; i < SPARK_DRAFTER_GRAPH_SLOTS; ++i) {
            if (cache->slots[i].last_used < slot->last_used) {
                slot = &cache->slots[i];
            }
        }
        if (slot->valid != 0u && slot->exec != 0) {
            (void)SparkGpuGraphExecDestroy(slot->exec);
        }
        memset(slot, 0, sizeof(*slot));
    }
    slot->key = key;
    slot->warmed = 1u;
    slot->last_used = ++cache->clock;
    return slot;
}

static inline SparkStatus SparkDraftGraphCapture(
    SparkDrafterGraphCache *cache,
    SparkDrafterGraphSlot *slot,
    SparkGpuStream stream,
    SparkDrafterReplayFn replay,
    void *ctx)
{
    SparkGpuGraph graph = 0;
    SparkGpuGraphExec exec = 0;
    slot->last_used = ++cache->clock;
    if (SparkGpuStreamBeginCapture(stream, SPARK_GPU_CAPTURE_MODE_THREAD_LOCAL) != SPARK_GPU_SUCCESS) {
        cache->disabled = 1u;
        return replay(ctx);
    }
    SparkStatus st = replay(ctx);
    SparkGpuError end_err = SparkGpuStreamEndCapture(stream, &graph);
    if (st != SPARK_STATUS_OK || end_err != SPARK_GPU_SUCCESS || graph == 0) {
        if (graph != 0) {
            (void)SparkGpuGraphDestroy(graph);
        }
        cache->disabled = 1u;
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    SparkGpuError inst_err = SparkGpuGraphInstantiate(&exec, graph, 0ull);
    (void)SparkGpuGraphDestroy(graph);
    if (inst_err != SPARK_GPU_SUCCESS || exec == 0) {
        cache->disabled = 1u;
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (SparkGpuGraphUpload(exec, stream) != SPARK_GPU_SUCCESS ||
        SparkGpuGraphLaunch(exec, stream) != SPARK_GPU_SUCCESS) {
        (void)SparkGpuGraphExecDestroy(exec);
        cache->disabled = 1u;
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    slot->exec = exec;
    slot->valid = 1u;
    return SPARK_STATUS_OK;
}

static inline SparkStatus SparkDraftStageGraphRun(
    SparkDrafterGraphCache *cache,
    SparkGpuStream stream,
    uint64_t key,
    SparkDrafterReplayFn replay,
    void *ctx)
{
    if (replay == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (cache == 0 || cache->disabled != 0u) {
        return replay(ctx);
    }
    SparkDrafterGraphSlot *slot = SparkDraftGraphFind(cache, key);
    if (slot != 0 && slot->valid != 0u) {
        slot->last_used = ++cache->clock;
        return SparkGpuGraphLaunch(slot->exec, stream) == SPARK_GPU_SUCCESS
            ? SPARK_STATUS_OK
            : SPARK_STATUS_INTERNAL_ERROR;
    }
    if (slot == 0) {
        slot = SparkDraftGraphClaim(cache, key);
        SparkStatus st = replay(ctx);
        if (st != SPARK_STATUS_OK) {
            memset(slot, 0, sizeof(*slot));
        }
        return st;
    }
    return SparkDraftGraphCapture(cache, slot, stream, replay, ctx);
}

#undef SparkDrafterGraphRun
#define SparkDrafterGraphRun SparkDraftStageGraphRun

static inline SparkStatus SparkDraftCheckTapVocab(
    const void *state,
    const SparkTapStreamReaderFrame *fr,
    uint32_t vocab)
{
    if (state == 0 || fr == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (fr->tokens != 0) {
        for (uint32_t r = 0u; r < fr->header.row_count; ++r) {
            if (fr->tokens[r] >= vocab) {
                SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
            }
        }
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus SparkDraftCheckProposeBounds(
    const void *state,
    const SparkDraftServerRequest *req,
    const SparkDraftBridgeNode *nodes,
    const uint32_t *count,
    uint64_t vocab_and_block)
{
    const uint32_t vocab = (uint32_t)(vocab_and_block >> 32u);
    const uint32_t block = (uint32_t)(vocab_and_block & 0xffffffffu);
    if (state == 0 || req == 0 || nodes == 0 || count == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (req->anchor_token_id >= vocab || req->position > UINT32_MAX - block) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus SparkDraftCheckPickedVocab(
    const uint32_t *tokens,
    const uint32_t *alt_tokens,
    uint32_t count,
    uint32_t vocab)
{
    for (uint32_t i = 0u; i < count; ++i) {
        if (tokens[i] >= vocab || (alt_tokens != 0 && alt_tokens[i] >= vocab)) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
    }
    return SPARK_STATUS_OK;
}

typedef struct SparkDraftRingHead {
    const uint16_t *ring;
    float inverse_temperature;
    uint32_t anchor;
    uint32_t start;
    uint32_t block_at;
    uint32_t masked;
} SparkDraftRingHead;

#define SPARK_DRAFT_RING_BLOCK_TYPE(Name_, Block_, Win_) \
    typedef struct Name_ { \
        SparkDraftRingHead h; \
        uint32_t positions[(Block_)]; \
        uint8_t valid[(Win_)]; \
    } Name_

typedef struct SparkDraftRingOut {
    SparkDraftRingHead *hd;
    uint32_t *positions;
    uint8_t *valid;
    uint64_t checked_and_dims;
} SparkDraftRingOut;

static inline void SparkDraftFillRingHead(
    const SparkDraftRingOut *out,
    DsparkRingSequence *seq,
    const SparkDraftServerRequest *req)
{
    const uint32_t block = (uint32_t)(out->checked_and_dims & 0xffffu);
    const uint32_t win = (uint32_t)((out->checked_and_dims >> 16u) & 0xffffu);
    const uint64_t checked = out->checked_and_dims >> 32u;
    memset(out->hd, 0, sizeof(*out->hd));
    memset(out->valid, 0, win);
    out->hd->ring = seq->cache;
    out->hd->anchor = req->anchor_token_id;
    out->hd->inverse_temperature = req->sampling.inverse_temperature;
    for (uint32_t i = 0u; i < block; ++i) {
        out->positions[i] = (uint32_t)(req->position + i);
    }
    DsparkRingSpan(
        win, block, win, true, seq, checked, req->position,
        &out->hd->start, &out->hd->block_at, &out->hd->masked, out->valid, win);
}

static inline SparkStatus SparkDraftCopyRingLayers(
    DsparkRingSequence *dst,
    const DsparkRingSequence *src,
    SparkGpuStream stream,
    uint64_t slot_and_count,
    const uint64_t dims[2])
{
    const uint32_t slot = (uint32_t)(slot_and_count >> 32u);
    const uint32_t count = (uint32_t)(slot_and_count & 0xffffffffu);
    const uint32_t layers = (uint32_t)(dims[0] >> 32u);
    const uint32_t slot_el = (uint32_t)(dims[0] & 0xffffffffu);
    const uint64_t layer_ring = dims[1];
    const size_t bytes = (size_t)count * slot_el * sizeof(uint16_t);
    for (uint32_t l = 0u; l < layers; ++l) {
        const uint64_t off = (uint64_t)l * layer_ring + (uint64_t)slot * slot_el;
        if (SparkGpuMemcpyAsync(
                dst->cache + off, src->cache + off, bytes,
                SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
    }
    return SPARK_STATUS_OK;
}

typedef struct SparkDraftTapDesc {
    SparkStatus (*ingest_fn)(DsparkRingSequence *, uint32_t, void *);
    size_t ring_off;
    size_t stream_off;
    size_t host_taps_off;
    size_t host_pos_off;
    size_t dev_taps_off;
    size_t dev_pos_off;
    size_t frames_off;
    size_t rows_off;
    uint32_t vocab;
    uint32_t taps;
    uint32_t hidden;
    uint32_t max_rows;
} SparkDraftTapDesc;

static inline SparkStatus SparkDraftIngestTapRing(
    const SparkDraftTapDesc *desc,
    void *state,
    const SparkTapStreamReaderFrame *fr)
{
    if (desc == 0 || state == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    SparkStatus chk = SparkDraftCheckTapVocab(state, fr, desc->vocab);
    if (chk != SPARK_STATUS_OK) {
        return chk;
    }
    uint8_t *base = (uint8_t *)state;
    DsparkRingPool *ring = (DsparkRingPool *)(void *)(base + desc->ring_off);
    SparkGpuStream sm = *(SparkGpuStream *)(void *)(base + desc->stream_off);
    uint16_t *ht = *(uint16_t **)(void *)(base + desc->host_taps_off);
    uint32_t *hp = *(uint32_t **)(void *)(base + desc->host_pos_off);
    uint16_t *dt = *(uint16_t **)(void *)(base + desc->dev_taps_off);
    uint32_t *dp = *(uint32_t **)(void *)(base + desc->dev_pos_off);
    uint64_t *fm = (uint64_t *)(void *)(base + desc->frames_off);
    uint64_t *rw = (uint64_t *)(void *)(base + desc->rows_off);
    return DsparkRingIngestFrame(
        ring, desc->taps, desc->hidden, desc->max_rows, fr,
        ht, hp, dt, dp, sm, fm, rw, desc->ingest_fn, state);
}

typedef struct SparkDraftMarkovDesc {
    SparkDrafterReplayFn replay;
    size_t ring_off;
    size_t graphs_off;
    size_t stream_off;
    size_t host_draft_off;
    size_t draft_pos_off;
    size_t draft_valid_off;
    size_t host_picks_off;
    size_t alt_tok_off;
    size_t scores_off;
    size_t alt_scores_off;
    uint64_t graph_key;
    uint64_t copy_layers_slot;
    uint64_t copy_layer_ring;
    uint32_t vocab;
    uint32_t window;
    uint32_t block;
} SparkDraftMarkovDesc;

typedef struct SparkDraftMarkovCopyCtx {
    const SparkDraftMarkovDesc *desc;
    SparkGpuStream stream;
} SparkDraftMarkovCopyCtx;

static inline SparkStatus SparkDraftMarkovCopy(
    DsparkRingSequence *dst,
    const DsparkRingSequence *src,
    uint32_t slot,
    uint32_t count,
    void *raw_ctx)
{
    const SparkDraftMarkovCopyCtx *c = (const SparkDraftMarkovCopyCtx *)raw_ctx;
    const uint64_t dims[2] = { c->desc->copy_layers_slot, c->desc->copy_layer_ring };
    return SparkDraftCopyRingLayers(dst, src, c->stream, ((uint64_t)slot << 32u) | count, dims);
}

typedef struct SparkDraftNodeBuf {
    SparkDraftBridgeNode *nodes;
    uint32_t *count;
    uint64_t cap;
} SparkDraftNodeBuf;

static inline SparkStatus SparkDraftRunMarkovTail(
    const SparkDraftMarkovDesc *desc,
    uint8_t *base,
    const SparkDraftServerRequest *req,
    const SparkDraftProposePlan *plan,
    const SparkDraftNodeBuf *out)
{
    SparkDrafterGraphCache *graphs = (SparkDrafterGraphCache *)(void *)(base + desc->graphs_off);
    SparkGpuStream sm = *(SparkGpuStream *)(void *)(base + desc->stream_off);
    SparkStatus s = DsparkSettle(
        sm, SparkDrafterGraphRun(graphs, sm, desc->graph_key, desc->replay, base));
    if (s != SPARK_STATUS_OK) {
        return s;
    }
    const uint8_t *pk = *(const uint8_t *const *)(const void *)(base + desc->host_picks_off);
    if (pk == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    const uint32_t *toks = (const uint32_t *)(const void *)pk;
    const uint32_t *alt_t = (const uint32_t *)(const void *)(pk + desc->alt_tok_off);
    const float *scs = (const float *)(const void *)(pk + desc->scores_off);
    const float *alt_s = (const float *)(const void *)(pk + desc->alt_scores_off);
    s = SparkDraftCheckPickedVocab(toks, alt_t, plan->drafts, desc->vocab);
    if (s != SPARK_STATUS_OK) {
        return s;
    }
    *out->count = DsparkPackMarkovTree(
        req->anchor_token_id, plan->source, toks, scs,
        alt_t, alt_s, 0, 0, 0, 0, 0u, 0u,
        plan->tree, plan->drafts, plan->requested, plan->limit, out->nodes);
    return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

static inline SparkStatus SparkDraftProposeMarkov(
    const SparkDraftMarkovDesc *desc,
    void *state,
    const SparkDraftServerRequest *req,
    const SparkDraftNodeBuf *out)
{
    DsparkRingSequence *seq = 0;
    SparkDraftProposePlan plan;
    if (desc == 0 || out == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    SparkStatus s = SparkDraftCheckProposeBounds(
        state, req, out->nodes, out->count, ((uint64_t)desc->vocab << 32u) | desc->block);
    if (s != SPARK_STATUS_OK) {
        return s;
    }
    uint8_t *base = (uint8_t *)state;
    DsparkRingPool *ring = (DsparkRingPool *)(void *)(base + desc->ring_off);
    SparkGpuStream sm = *(SparkGpuStream *)(void *)(base + desc->stream_off);
    const uint64_t first = req->position > desc->window ? req->position - desc->window : 0u;
    SparkDraftMarkovCopyCtx copy_ctx = { desc, sm };
    s = SparkDraftStageProposeRingBegin(
        ring, req, first, desc->block, (uint32_t)out->cap, sm,
        SparkDraftMarkovCopy, &copy_ctx, &seq, &plan, out->count);
    if (s != SPARK_STATUS_OK) {
        return s;
    }
    uint8_t *hd = *(uint8_t **)(void *)(base + desc->host_draft_off);
    const SparkDraftRingOut ring_out = {
        (SparkDraftRingHead *)(void *)hd,
        (uint32_t *)(void *)(hd + desc->draft_pos_off),
        hd + desc->draft_valid_off,
        (plan.checked << 32u) | ((uint64_t)desc->window << 16u) | desc->block,
    };
    SparkDraftFillRingHead(&ring_out, seq, req);
    return SparkDraftRunMarkovTail(desc, base, req, &plan, out);
}

#endif
