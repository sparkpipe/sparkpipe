#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct SparkTpPfStep {
    const uint8_t *local;
    void *out;
    uint64_t total;
    uint64_t width;
    uint64_t chunks;
    uint64_t rounds;
    uint32_t gather;
} SparkTpPfStep;

static inline SparkGpuError tp_pf_scatter(
    const SparkTpHwCtx *c,
    const SparkTpPfStep *p,
    uint64_t round,
    uint64_t *db_out)
{
    const uint64_t s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    const uint64_t pair = round < p->chunks ? SparkTpMin64(p->total - round * p->width, p->width) : 0u;
    const uint64_t grp = round >= 2u ? SparkTpMin64(p->total - (round - 2u) * p->width, p->width) : 0u;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    if (pair != 0u) {
        st = ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_pf_stage, 0, SparkTpMeshCopyBlocks(pair, c->degree / 2u), c->degree / 2u, 1u,
            SPARK_TP_MESH_THREADS, c->stream, SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_U64(s_elems),
            SG_P((const uint16_t *)p->local + round * p->width), SG_U32(c->rank), SG_U64(p->total), SG_U64(pair));
    }
    *db_out = SPARK_WEIGHTD_MESH_PAIR_FIRST_BYTES(grp * sizeof(float), pair * sizeof(uint16_t));
    return st;
}

static inline SparkGpuError tp_pf_gather(
    const SparkTpHwCtx *c,
    const SparkTpPfStep *p,
    uint64_t round,
    uint32_t view,
    uint64_t *db_out)
{
    const uint64_t s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    uint64_t grp = 0u;
    if (round < p->chunks) {
        grp = SparkTpMin64(p->total - round * p->width, p->width);
    } else if (round >= p->chunks + 2u) {
        grp = 4u;
    }
    uint64_t pair = 0u;
    if (round >= 2u && round < p->chunks + 2u) {
        pair = SparkTpMin64(p->total - (round - 2u) * p->width, p->width);
    }
    const uint16_t *gsrc = (const uint16_t *)p->local + (round < p->chunks ? round * p->width : 0u);
    const uint16_t *psrc = (const uint16_t *)p->local + (pair != 0u ? (round - 2u) * p->width : 0u);
    SparkGpuError st = ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_pf_gather_stage, 0, SparkTpMeshCopyBlocks(p->width, c->degree), c->degree, 1u,
        SPARK_TP_MESH_THREADS, c->stream, SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank),
        SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_U64(s_elems), SG_P(gsrc), SG_P(psrc),
        SG_U32(c->rank), SG_U64(grp), SG_U64(pair), SG_U32(view));
    *db_out = SPARK_WEIGHTD_MESH_PAIR_FIRST_BYTES(grp * sizeof(uint16_t), pair * sizeof(uint16_t));
    return st;
}

static inline SparkGpuError tp_pf_publish(
    const SparkTpHwCtx *c,
    const SparkTpPfStep *step,
    uint64_t round,
    uint32_t view)
{
    uint64_t db = 0u;
    SparkWeightdMeshRoute r = {0};
    r.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    r.fields.pair_first = 1u;
    uint32_t gmode = SPARK_TP_MESH_SHIP_GUARD | (round != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u);
    SparkGpuError st = SparkTpMeshPublishGate(c->stream, c->req, c->ctrl, gmode, c->timeout_ns);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    st = step->gather != 0u
        ? tp_pf_gather(c, step, round, view, &db)
        : tp_pf_scatter(c, step, round, &db);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    uint32_t pmode = SPARK_TP_MESH_PUBLISH_HALF | SPARK_TP_MESH_PUBLISH_ARRIVAL;
    SparkTpPublishSpec ps = {
        step->local, 0u, 0u, db, r.word, 1u, 1u, c->req, pmode, r.fields.peer_mask, c->timeout_ns
    };
    return SparkTpHwPublishSingle(c, &ps);
}

static inline SparkGpuError tp_pf_pair(
    const SparkTpHwCtx *c,
    const SparkTpPfStep *p,
    uint64_t round,
    uint32_t view)
{
    const uint64_t cnt = SparkTpMin64(p->total - round * p->width, p->width);
    uint32_t gmode = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_SHIP_PRIOR;
    SparkGpuError st = SparkTpMeshPublishGate(c->stream, c->req, c->ctrl, gmode, c->timeout_ns);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    uint64_t s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_pf_pair, 0, SparkTpMeshCopyBlocks(cnt, c->degree / 2u), c->degree / 2u, 1u,
        SPARK_TP_MESH_THREADS, c->stream, SG_P(c->band), SG_U64(c->slot_bytes),
        SG_U64(c->slots_per_rank), SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_U64(s_elems),
        SG_P((const uint16_t *)p->local + round * p->width), SG_U32(c->rank),
        SG_U64(p->total), SG_U64(cnt), SG_U32(view));
}

static inline SparkGpuError tp_pf_work(
    const SparkTpHwCtx *c,
    const SparkTpPfStep *p,
    uint64_t round,
    uint32_t view)
{
    const uint32_t is_last = round + 1u == p->rounds ? 1u : 0u;
    if (p->gather != 0u) {
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_pf_gather, 1, SparkTpMeshDirectBlocks(p->width, c->degree), c->degree, 1u,
            SPARK_TP_MESH_DIRECT_THREADS, c->stream, SG_P(c->band), SG_U64(c->slot_bytes),
            SG_U64(c->slots_per_rank), SG_P(c->ctrl), SG_P((uint16_t *)p->out), SG_P((const uint16_t *)p->local),
            SG_U64(p->total), SG_U64(round), SG_U64(p->chunks), SG_U32(is_last), SG_U32(c->rank), SG_U32(view));
    }
    SparkGpuError st = SPARK_GPU_SUCCESS;
    if (round < p->chunks) {
        st = tp_pf_pair(c, p, round, view);
    }
    if (st == SPARK_GPU_SUCCESS && round >= 2u) {
        const uint64_t beg = (round - 2u) * p->width;
        const uint64_t cnt = SparkTpMin64(p->total - beg, p->width);
        st = ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_pf_group, 1, SparkTpMeshDirectBlocks(cnt, 1u), 1u, 1u,
            SPARK_TP_MESH_DIRECT_THREADS, c->stream, SG_P(c->band), SG_U64(c->slot_bytes),
            SG_U64(c->slots_per_rank), SG_P(c->ctrl), SG_U32(c->degree), SG_P((uint16_t *)p->out + beg),
            SG_U64(cnt), SG_U32(is_last), SG_U32(c->rank), SG_U32(view));
    }
    return st;
}

static inline uint32_t tp_pf_valid(
    const SparkTpHwCtx *c,
    uint64_t chunks,
    uint64_t total,
    uint32_t gather)
{
    if (c->slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES ||
        c->slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK) {
        return 0u;
    }
    if (chunks < 3u || c->staging == 0 || c->degree < 4u) {
        return 0u;
    }
    return ((c->degree & 1u) == 0u && (!gather || total % 4u == 0u)) ? 1u : 0u;
}

static inline SparkGpuError tp_pf_step(
    const SparkTpHwCtx *c,
    const SparkTpPfStep *step,
    uint64_t round,
    uint64_t *published)
{
    uint64_t lag = *published - 1u - round;
    if (lag > 1u) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    uint32_t view = SPARK_TP_MESH_VIEW_HALF | (lag != 0u ? SPARK_TP_MESH_VIEW_LAG : 0u);
    SparkGpuError st = SparkTpHwArrivalView(c, view);
    uint64_t early = SparkTpMeshPipelineEarly(round, step->rounds);
    if (st == SPARK_GPU_SUCCESS && early != SPARK_TP_MESH_PIPELINE_NONE) {
        st = tp_pf_publish(c, step, early, view);
        (*published)++;
        lag = *published - 1u - round;
        view = SPARK_TP_MESH_VIEW_HALF | (lag != 0u ? SPARK_TP_MESH_VIEW_LAG : 0u);
    }
    if (st == SPARK_GPU_SUCCESS) {
        st = tp_pf_work(c, step, round, view);
    }
    uint64_t late = SparkTpMeshPipelineLate(round, step->rounds);
    if (st == SPARK_GPU_SUCCESS && late != SPARK_TP_MESH_PIPELINE_NONE) {
        st = tp_pf_publish(c, step, late, view);
        (*published)++;
    }
    return st;
}

static inline SparkGpuError SparkTpHwPfRound(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t total,
    uint32_t gather)
{
    const uint64_t hb = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES;
    const uint64_t width = gather ? hb / sizeof(uint16_t) : TpMeshScatterWidth(hb);
    const uint64_t chunks = gather
        ? SparkTpMeshPipelineChunks(total, hb) : TpMeshScatterChunks(total, hb);
    const uint64_t rounds = chunks + (gather ? SPARK_TP_MESH_PAIR_FIRST_GATHER_EXTRA_ROUNDS : 2u);
    uint64_t published = 0u;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    if (tp_pf_valid(c, chunks, total, gather) == 0u) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    SparkTpPfStep step = {local, out, total, width, chunks, rounds, gather};
    for (published = 0u; published < SPARK_TP_MESH_PIPELINE_LEAD && st == SPARK_GPU_SUCCESS; published++) {
        st = tp_pf_publish(c, &step, published, 0u);
    }
    for (uint64_t round = 0u; round < rounds && st == SPARK_GPU_SUCCESS; round++) {
        st = tp_pf_step(c, &step, round, &published);
    }
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    return published == rounds ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_INVALID_VALUE;
}
