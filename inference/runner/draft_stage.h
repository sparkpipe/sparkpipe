#ifndef SPARKPIPE_INFERENCE_RUNNER_DRAFT_STAGE_H
#define SPARKPIPE_INFERENCE_RUNNER_DRAFT_STAGE_H

#include "inference/kernels/dspark_draft_stage_common.h"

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

#define SPARK_DRAFT_STAGE_RING_OPEN(PREFIX, STATE_TYPE, RING_BYTES, PACK_MSG, CLOSE_FN, INIT_FN) \
    static uint32_t PREFIX##CapCb(const void *opaque) \
    { \
        return ((const STATE_TYPE *)opaque)->ring.capacity; \
    } \
    static SparkStatus PREFIX##Open( \
        const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind) \
    { \
        STATE_TYPE *state = (STATE_TYPE *)calloc(1u, sizeof(*state)); \
        return DsparkDrafterOpen( \
            lane, (RING_BYTES), \
            "lane %s has a context cap below one sequence's window", \
            PACK_MSG, true, state_out, bind, state, \
            state != 0 ? &state->pack : 0, \
            state != 0 ? &state->stream : 0, \
            CLOSE_FN, INIT_FN, PREFIX##CapCb); \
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

#endif
