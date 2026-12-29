#pragma once
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_tp_mesh_round_control.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "inference/kernels/weight_prefetch.h"
#include "inference/runner/allreduce_skl2.h"

#define SPARK_TP_MESH_THREADS 256u
#define SPARK_TP_MESH_COPY_BLOCKS 192u
#define SPARK_TP_MESH_DIRECT_THREADS 128u
#define SPARK_TP_MESH_PIECE_RESIDENCY 4u
#define SPARK_TP_MESH_DEPENDENT_ELEMENTS 65536u
#define SPARK_TP_MESH_SMALL_MESSAGE_ELEMENTS 131072u
#define SPARK_TP_MESH_EARLY_ELEMENTS 16384u
#define SPARK_TP_MESH_FUSED_GATHER_ELEMENTS 131072u
#define SPARK_TP_MESH_FUSED_STAGE_ELEMENTS 131072u
#define SPARK_TP_MESH_EARLY_BLOCKS 4u
#define SPARK_TP_MESH_PREFETCH_THREADS 32u
#define SPARK_TP_MESH_WIDE_PUBLISH_BYTES 65536u
#define SPARK_TP_MESH_WIDE_PUBLISH_UNIT (SPARK_TP_MESH_THREADS * 16u * 4u)
#define SPARK_TP_MESH_PUBLISH_GUARD 1u
#define SPARK_TP_MESH_PUBLISH_REQUEST 2u
#define SPARK_TP_MESH_PUBLISH_SHIP 4u
#define SPARK_TP_MESH_PUBLISH_ARRIVAL 8u
#define SPARK_TP_MESH_PUBLISH_HALF 16u
#define SPARK_TP_MESH_PUBLISH_SHIP_PRIOR 32u
#define SPARK_TP_MESH_VIEW_HALF 1u
#define SPARK_TP_MESH_VIEW_LAG 2u
#define SPARK_TP_MESH_PIECE_PUBLISH_GATHER 1u
#define SPARK_TP_MESH_PIECE_PUBLISH_SCATTER 2u
#define SPARK_TP_MESH_PIECE_COMBINE_GATHER 1u
#define SPARK_TP_MESH_PIECE_COMBINE_SUM 2u
#define SPARK_TP_MESH_SHIP_GUARD (SPARK_TP_MESH_PUBLISH_SHIP | SPARK_TP_MESH_PUBLISH_GUARD)
#define TP_BAND_ARGS(c) SG_P((c)->band), SG_U64((c)->slot_bytes), SG_U64((c)->slots_per_rank)
#define SG_Z64 SG_U64(0ull)
typedef struct SparkTpGrid {
    uint32_t x, y, z;
    uint8_t tag;
} SparkTpGrid;
typedef struct SparkTpRankSources {
    const void *pointer[16u];
} SparkTpRankSources;
typedef struct SparkTpHwCtx {
    SparkGpuStream stream;
    uint8_t *band;
    uint8_t *staging;
    uint64_t slot_bytes;
    uint64_t slots_per_rank;
    uint64_t timeout_ns;
    volatile uint64_t *entry;
    SparkWeightdMeshWaitRequest *req;
    SparkTpMeshRoundControl *ctrl;
    uint32_t rank;
    uint32_t degree;
} SparkTpHwCtx;
typedef struct SparkTpCombineSpec {
    void *out;
    uint64_t loc_e;
    uint64_t begin;
    uint64_t count;
    uint32_t op;
    uint64_t first;
    uint64_t span;
    uint32_t last;
    uint64_t pfirst;
    uint32_t skip;
    uint32_t pub_next;
    uint64_t noff;
    uint64_t ndb;
    uint64_t nroute;
    uint64_t npmask;
} SparkTpCombineSpec;
typedef struct SparkTpPubReq {
    const void *src;
    SparkWeightdMeshWaitRequest *gate;
    uint64_t bytes;
    uint64_t off;
    uint64_t db;
    uint64_t route;
    uint64_t pmask;
    uint64_t tns;
    uint32_t poff;
    uint32_t adv;
    uint32_t mode;
} SparkTpPubReq;
typedef struct SparkTpChunkReq {
    const uint8_t *local;
    void *out;
    void *scratch;
    uint64_t loc_e;
    uint64_t begin;
    uint64_t count;
    uint32_t op;
    uint32_t stage;
} SparkTpChunkReq;
static inline SparkTpGrid SparkTpGrid3(uint32_t x, uint32_t y, uint32_t z)
{
    SparkTpGrid g = {x, y, z, 0u};
    return g;
}
static inline uint64_t SparkTpMin64(uint64_t a, uint64_t b)
{
    return a < b ? a : b;
}
static inline uint32_t SparkTpPeerMask(uint32_t degree, uint32_t rank)
{
    return ((1u << degree) - 1u) & ~(1u << rank);
}
static inline uint32_t SparkTpMeshMultiprocessors(void)
{
    static _Atomic int32_t mps = 0;
    int32_t cached = atomic_load_explicit(&mps, memory_order_relaxed);
    int32_t dev = 0;
    int32_t cnt = 0;
    if (!cached && SparkGpuGetDevice(&dev) == SPARK_GPU_SUCCESS) {
        if (SparkGpuDeviceGetAttribute(&cnt, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == SPARK_GPU_SUCCESS &&
            cnt > 0) {
            atomic_store_explicit(&mps, cnt, memory_order_relaxed);
            cached = cnt;
        }
    }
    return cached > 0 ? (uint32_t)cached : 1u;
}
static inline uint32_t SparkTpMeshDirectBlocks(uint64_t elems, uint32_t peers)
{
    uint64_t need = (elems / 8u + SPARK_TP_MESH_DIRECT_THREADS - 1u) / SPARK_TP_MESH_DIRECT_THREADS;
    uint64_t lim = SPARK_TP_MESH_PIECE_RESIDENCY * SparkTpMeshMultiprocessors() / (peers ? peers : 1u);
    lim = lim ? lim : 1u;
    return (uint32_t)(!need ? 1u : SparkTpMin64(need, lim));
}
static inline uint32_t SparkTpMeshPieceBlocks(uint64_t elems, uint32_t peers)
{
    return SparkTpMeshDirectBlocks(elems, peers);
}
static inline uint32_t SparkTpMeshCopyBlocks(uint64_t elems, uint32_t peers)
{
    uint64_t need = (elems + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS;
    uint64_t lim = SPARK_TP_MESH_COPY_BLOCKS / (peers ? peers : 1u);
    lim = lim ? lim : 1u;
    return (uint32_t)(!need ? 1u : SparkTpMin64(need, lim));
}
static inline uint32_t SparkTpMeshCombineFused(uint32_t op, uint64_t count, uint64_t span, uint32_t degree)
{
    if (op == SPARK_TP_MESH_OPERATION_ALL_GATHER || op == SPARK_TP_MESH_OPERATION_SLICE_GATHER) {
        uint64_t work = op == SPARK_TP_MESH_OPERATION_ALL_GATHER ? count * degree : count;
        return work <= SPARK_TP_MESH_FUSED_GATHER_ELEMENTS ? 1u : 0u;
    }
    return span <= SPARK_TP_MESH_EARLY_ELEMENTS ? 1u : 0u;
}
static inline SparkTpGrid SparkTpMeshFusedGrid(uint32_t op, uint64_t span, uint32_t degree)
{
    if (op == SPARK_TP_MESH_OPERATION_ALL_GATHER || op == SPARK_TP_MESH_OPERATION_SLICE_GATHER) {
        uint32_t lim = span > 32768u ? 8u : SPARK_TP_MESH_EARLY_BLOCKS;
        return SparkTpGrid3(1u, degree < lim ? degree : lim, 1u);
    }
    uint64_t need = (span / 8u + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS;
    return SparkTpGrid3((uint32_t)(!need ? 1u : SparkTpMin64(need, SPARK_TP_MESH_EARLY_BLOCKS)), 1u, 1u);
}
static inline SparkGpuError SparkTpHwGate(
    SparkGpuStream stream,
    SparkWeightdMeshWaitRequest *gate,
    SparkTpMeshRoundControl *control,
    uint32_t mode,
    uint64_t timeout_ns)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_gate_op, 1, 1u, 1u, 1u, 32u, stream,
        SG_U32(2u), SG_P(gate), SG_P(control), SG_Z64, SG_Z64,
        SG_Z64, SG_U32(mode), SG_U64(timeout_ns));
}
#define SparkTpMeshLaunchPublishGate SparkTpHwGate
static inline SparkGpuError SparkTpHwPubOne(const SparkTpHwCtx *c, const SparkTpPubReq *p)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_publish, 1, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
        TP_BAND_ARGS(c), SG_P((void *)c->entry),
        SG_P(c->ctrl), SG_U32(c->rank), SG_P(p->src), SG_U64(p->bytes), SG_U64(p->off),
        SG_U64(p->db), SG_U64(p->route), SG_U32(p->poff), SG_U32(p->adv),
        SG_P(p->gate), SG_U32(p->mode), SG_U64(p->pmask), SG_U64(p->tns));
}
#define SparkTpHwPublishSingle(c, s, b, o, d, rt, po, ad, g, m, pm, t) \
    SparkTpHwPubOne((c), &(const SparkTpPubReq){(s), (g), (b), (o), (d), (rt), (pm), (t), (po), (ad), (m)})
static inline SparkGpuError SparkTpHwPieceArrive(
    const SparkTpHwCtx *c,
    uint32_t arrive_lag,
    uint32_t ring_publish,
    uint64_t doorbell_bytes,
    uint64_t route)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_piece_arrive_ring, 1, 1u, 1u, 1u, 32u, c->stream,
        TP_BAND_ARGS(c), SG_P((void *)c->entry),
        SG_P(c->ctrl), SG_U32(c->rank), SG_U32(c->degree), SG_U64(c->timeout_ns),
        SG_U32(arrive_lag), SG_U32(ring_publish), SG_U64(doorbell_bytes), SG_U64(route));
}
static inline SparkGpuError SparkTpHwArrivalView(const SparkTpHwCtx *c, uint32_t view)
{
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(c->stream, &resume);
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_arrival, 1, 1u, 1u, 1u, 64u, c->stream,
        TP_BAND_ARGS(c), SG_P(c->ctrl),
        SG_U32(c->rank), SG_U32(c->degree), SG_U64(c->timeout_ns),
        SG_P(prefetch), SG_U32(resume), SG_U32(view));
}
static inline SparkGpuError SparkTpHwArrival(const SparkTpHwCtx *c)
{
    return SparkTpHwArrivalView(c, 0u);
}
static inline SparkGpuError SparkTpHwWaitGate(
    const SparkTpHwCtx *c,
    uint64_t kind,
    uint64_t peer_mask,
    uint64_t phase_offset)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_gate_op, 1, 1u, 1u, 1u, 32u, c->stream,
        SG_U32(1u), SG_P(c->req), SG_P(c->ctrl), SG_U64(kind), SG_U64(peer_mask),
        SG_U64(phase_offset), SG_U32(0u), SG_U64(c->timeout_ns));
}
static inline SparkGpuError SparkTpHwPub(const SparkTpHwCtx *c, const SparkTpPubReq *p)
{
    if (p->bytes < SPARK_TP_MESH_WIDE_PUBLISH_BYTES) {
        return SparkTpHwPublishSingle(
            c, p->src, p->bytes, p->off, p->db, p->route, 1u, 1u, c->req, p->mode, p->pmask, c->timeout_ns);
    }
    if ((p->mode & SPARK_TP_MESH_SHIP_GUARD) != 0u) {
        SparkGpuError st = SparkTpHwGate(c->stream, c->req, c->ctrl, p->mode, c->timeout_ns);
        if (st != SPARK_GPU_SUCCESS) 
            return st;
    }
    uint64_t unit = SPARK_TP_MESH_WIDE_PUBLISH_UNIT;
    uint64_t blocks = SparkTpMin64((p->bytes + unit - 1u) / unit, SPARK_TP_MESH_COPY_BLOCKS);
    uint32_t wide_mode = p->mode &
        (SPARK_TP_MESH_PUBLISH_REQUEST | SPARK_TP_MESH_PUBLISH_ARRIVAL | SPARK_TP_MESH_PUBLISH_HALF);
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_publish_wide, 1, (uint32_t)blocks, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
        TP_BAND_ARGS(c), SG_P((void *)c->entry),
        SG_P(c->ctrl), SG_U32(c->rank), SG_P(p->src), SG_U64(p->bytes), SG_U64(p->off), SG_U64(p->db),
        SG_U64(p->route), SG_U32(1u), SG_U32(1u), SG_P(c->req), SG_U32(wide_mode),
        SG_U64(p->pmask), SG_U64(c->timeout_ns));
}
#define SparkTpHwPublish(c, s, b, o, d, rt, m, pm) \
    SparkTpHwPub((c), &(const SparkTpPubReq){(s), 0, (b), (o), (d), (rt), (pm), 0u, 1u, 1u, (m)})
static inline SparkGpuError SparkTpHwDirect128(
    const SparkTpHwCtx *c,
    int32_t pdl,
    SparkTpGrid g,
    const SparkTpCombineSpec *s)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_direct_128, pdl, g.x, g.y, g.z, SPARK_TP_MESH_DIRECT_THREADS, c->stream,
        TP_BAND_ARGS(c), SG_P(c->ctrl),
        SG_U32(c->degree), SG_P(s->out), SG_U64(s->loc_e), SG_U64(s->begin), SG_U64(s->count),
        SG_U32(s->op), SG_U64(s->first), SG_U64(s->span), SG_U32(s->last), SG_U64(s->pfirst),
        SG_U32(s->skip), SG_U32(c->rank));
}
static inline SparkTpGrid tp_unfused_grid(
    const SparkTpCombineSpec *s,
    uint32_t degree,
    uint32_t copy_mode)
{
    if (s->op == SPARK_TP_MESH_OPERATION_ALL_GATHER) {
        uint32_t b = copy_mode
            ? SparkTpMeshCopyBlocks(s->count, degree) : SparkTpMeshDirectBlocks(s->count, degree);
        return SparkTpGrid3(b, degree, 1u);
    }
    if (s->op == SPARK_TP_MESH_OPERATION_SLICE_GATHER) {
        uint32_t b = copy_mode
            ? SparkTpMeshCopyBlocks(s->loc_e, degree) : SparkTpMeshDirectBlocks(s->loc_e, degree);
        return SparkTpGrid3(b, degree, 1u);
    }
    uint32_t b = copy_mode ? SparkTpMeshCopyBlocks(s->span, 1u) : SparkTpMeshDirectBlocks(s->span, 1u);
    return SparkTpGrid3(b, 1u, 1u);
}
static inline SparkGpuError SparkTpHwLaunchUnfused(const SparkTpHwCtx *c, const SparkTpCombineSpec *s)
{
    uint32_t ag = s->op == SPARK_TP_MESH_OPERATION_ALL_GATHER ? 1u : 0u;
    uint32_t sg = s->op == SPARK_TP_MESH_OPERATION_SLICE_GATHER ? 1u : 0u;
    uint64_t msg = ag ? s->count * c->degree : s->count;
    if (msg <= SPARK_TP_MESH_SMALL_MESSAGE_ELEMENTS) {
        SparkTpGrid g = tp_unfused_grid(s, c->degree, 1u);
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_hw_direct_256, 1, g.x, g.y, g.z, SPARK_TP_MESH_THREADS, c->stream,
            TP_BAND_ARGS(c), SG_P(c->ctrl),
            SG_U32(c->degree), SG_P(s->out), SG_U64(s->loc_e), SG_U64(s->begin), SG_U64(s->count),
            SG_U32(s->op), SG_U64(s->first), SG_U64(s->span), SG_U32(s->last), SG_U64(s->pfirst),
            SG_U32(s->skip), SG_U32(c->rank));
    }
    uint64_t work = s->span;
    if (ag) 
        work = s->count * c->degree; else if (sg) 
        work = s->loc_e * c->degree;
    SparkTpGrid g = tp_unfused_grid(s, c->degree, 0u);
    return SparkTpHwDirect128(c, work <= SPARK_TP_MESH_DEPENDENT_ELEMENTS ? 1 : 0, g, s);
}
static inline SparkGpuError SparkTpHwCombineSpec(const SparkTpHwCtx *c, const SparkTpCombineSpec *s)
{
    if (SparkTpMeshCombineFused(s->op, s->count, s->span, c->degree) != 0u) {
        uint32_t resume = 0u;
        LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(c->stream, &resume);
        SparkTpGrid fg = SparkTpMeshFusedGrid(s->op, s->span, c->degree);
        void *ent = s->pub_next ? (void *)c->entry : 0;
        void *req = s->pub_next ? c->req : 0;
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_hw_fused_direct, 1, fg.x, fg.y, fg.z, SPARK_TP_MESH_THREADS, c->stream,
            TP_BAND_ARGS(c), SG_P(c->ctrl),
            SG_U32(c->rank), SG_U32(c->degree), SG_U64(c->timeout_ns), SG_P(prefetch), SG_U32(resume),
            SG_P(s->out), SG_U64(s->loc_e), SG_U64(s->begin), SG_U64(s->count), SG_U32(s->op),
            SG_U64(s->first), SG_U64(s->span), SG_U32(s->last), SG_U64(s->pfirst), SG_U32(s->skip),
            SG_P(ent), SG_P(req), SG_U64(s->noff), SG_U64(s->ndb), SG_U64(s->nroute));
    }
    SparkGpuError st = SparkTpHwArrival(c);
    if (st == SPARK_GPU_SUCCESS) 
        st = SparkTpHwLaunchUnfused(c, s);
    if (st == SPARK_GPU_SUCCESS && s->pub_next) {
        const uint8_t *src = (const uint8_t *)s->out + (s->begin + s->first) * sizeof(uint16_t);
        uint32_t mode = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL;
        st = SparkTpHwPublish(c, src, s->span * sizeof(uint16_t), s->noff, s->ndb, s->nroute, mode, s->npmask);
    }
    return st;
}
static inline SparkGpuError SparkTpHwDirectBlk(const SparkTpHwCtx *c, const SparkTpChunkReq *q)
{
    SparkWeightdMeshRoute r = {0};
    uint32_t w = q->op == 2u ? 8u : 2u;
    uint64_t span = !q->op ? q->count * c->degree : q->count;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    r.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    if (q->stage != SPARK_TP_MESH_STAGE_COMPLETE) {
        uint32_t m = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL;
        st = SparkTpHwPublish(
            c, q->local + q->begin * w, q->count * w, 0u, q->count * w, r.word, m, r.fields.peer_mask);
    }
    if (st != SPARK_GPU_SUCCESS || q->stage == SPARK_TP_MESH_STAGE_PUBLISH) 
        return st;
    SparkTpCombineSpec s = {
        q->out, q->loc_e, q->begin, q->count, q->op, 0u, span,
        q->begin + q->count == q->loc_e ? 1u : 0u, UINT64_MAX, UINT32_MAX, 0u, 0u, 0u, 0u, 0u
    };
    return SparkTpHwCombineSpec(c, &s);
}
#define SparkTpHwDirectChunk(c, l, o, le, bg, cn, op, st) \
    SparkTpHwDirectBlk((c), &(const SparkTpChunkReq){(l), (o), 0, (le), (bg), (cn), (op), (st)})
static inline SparkGpuError SparkTpHwRsagPub(
    const SparkTpHwCtx *c, const SparkTpChunkReq *q, uint64_t slice, SparkWeightdMeshRoute r)
{
    uint64_t s_el = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    const uint16_t *loc16 = (const uint16_t *)q->local + q->begin;
    if (!q->op) {
        uint64_t nb = q->count * sizeof(uint16_t);
        uint32_t m = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL;
        return SparkTpHwPublish(c, loc16, nb, 0u, nb, r.word, m, r.fields.peer_mask);
    }
    if (q->count <= SPARK_TP_MESH_FUSED_STAGE_ELEMENTS) {
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_rsag_stage_publish, 1, 1u, 1u, 1u, 512u, c->stream,
            TP_BAND_ARGS(c), SG_P((void *)c->entry),
            SG_P(c->req), SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_U64(s_el),
            SG_P(loc16), SG_U32(c->rank), SG_U32(c->degree), SG_U64(q->count), SG_U64(slice),
            SG_U64(r.fields.slice_bytes), SG_U64(r.word), SG_U64(c->timeout_ns));
    }
    SparkGpuError st = SparkTpHwWaitGate(c, SPARK_WEIGHTD_MESH_WAIT_SHIPPED, 0u, 0u);
    if (st != SPARK_GPU_SUCCESS) 
        return st;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_rsag_stage, 1, SparkTpMeshCopyBlocks(slice, c->degree), c->degree, 1u,
        SPARK_TP_MESH_THREADS, c->stream, TP_BAND_ARGS(c),
        SG_P((void *)c->entry), SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_U64(s_el),
        SG_P(loc16), SG_U32(c->rank), SG_U64(q->count), SG_U64(slice), SG_Z64,
        SG_U64(r.fields.slice_bytes), SG_U64(r.word));
}
static inline SparkGpuError tp_rsag_combine(
    const SparkTpHwCtx *c, const SparkTpChunkReq *q, uint64_t slice, uint64_t first, SparkWeightdMeshRoute r)
{
    uint64_t span = SparkTpMin64(q->count - first, slice);
    uint64_t gbytes = (span * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
    uint64_t pdb = gbytes ? gbytes : 8u;
    uint64_t ndb = q->op ? pdb : q->count * sizeof(uint16_t);
    r.fields.mode = q->op ? SPARK_WEIGHTD_MESH_ROUTE_FULL : SPARK_WEIGHTD_MESH_ROUTE_GATHER;
    r.fields.slice_bytes = 0u;
    SparkTpCombineSpec s1 = {
        q->out, q->loc_e, q->begin, q->count, 1u, first, span, 0u,
        q->op ? first : UINT64_MAX, UINT32_MAX, 1u,
        q->op ? 0u : first * sizeof(uint16_t), ndb, r.word, r.fields.peer_mask
    };
    SparkGpuError st = SparkTpHwCombineSpec(c, &s1);
    if (st != SPARK_GPU_SUCCESS) 
        return st;
    SparkTpCombineSpec s2 = {
        q->out, slice, q->begin, q->count, SPARK_TP_MESH_OPERATION_SLICE_GATHER, 0u, q->count,
        q->begin + q->count == q->loc_e ? 1u : 0u, q->op ? 0u : UINT64_MAX, c->rank, 0u, 0u, 0u, 0u, 0u
    };
    return SparkTpHwCombineSpec(c, &s2);
}
static inline SparkGpuError SparkTpHwRsagBlk(const SparkTpHwCtx *c, const SparkTpChunkReq *q)
{
    SparkWeightdMeshRoute r = {0};
    uint64_t slice = SparkTpMeshRsagSlice(q->count, c->degree);
    uint64_t s_el = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    if (q->op && (!c->staging || slice > s_el)) 
        return SPARK_GPU_ERROR_INVALID_VALUE;
    r.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    r.fields.slice_bytes = slice * sizeof(uint16_t);
    r.fields.mode = q->op ? SPARK_WEIGHTD_MESH_ROUTE_PEER : SPARK_WEIGHTD_MESH_ROUTE_SCATTER;
    if (q->stage != SPARK_TP_MESH_STAGE_COMPLETE) {
        SparkGpuError st = SparkTpHwRsagPub(c, q, slice, r);
        if (st != SPARK_GPU_SUCCESS || q->stage == SPARK_TP_MESH_STAGE_PUBLISH) 
            return st;
    }
    return tp_rsag_combine(c, q, slice, SparkTpMin64((uint64_t)c->rank * slice, q->count), r);
}
#define SparkTpHwRsagChunk(c, l, o, le, bg, cn, pr, st) \
    SparkTpHwRsagBlk((c), &(const SparkTpChunkReq){(l), (o), 0, (le), (bg), (cn), (pr), (st)})
typedef struct SparkTpPipeStep {
    const uint8_t *local;
    void *out;
    uint64_t elems;
    uint64_t width;
    uint64_t chunks;
    uint32_t publish;
    uint32_t combine;
    SparkWeightdMeshRoute route;
    uint64_t last_db;
    uint64_t last_r;
} SparkTpPipeStep;
static inline SparkGpuError SparkTpHwPipePublish(
    const SparkTpHwCtx *c,
    SparkTpPipeStep *p,
    uint64_t launch,
    uint32_t hc)
{
    uint64_t begin = launch * p->width;
    uint64_t count = SparkTpMin64(p->elems - begin, p->width);
    SparkTpGrid sg = p->publish == SPARK_TP_MESH_PIECE_PUBLISH_GATHER
        ? SparkTpGrid3(SparkTpMeshDirectBlocks(count, 1u), 1u, 1u)
        : SparkTpGrid3(SparkTpMeshPieceBlocks(count, c->degree), c->degree, 1u);
    p->route.fields.slice_bytes = p->publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER
        ? (count * sizeof(uint16_t) + 7u) & ~UINT64_C(7)
        : 0u;
    p->last_r = p->route.word;
    p->last_db = p->publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER
        ? p->route.fields.slice_bytes
        : count * sizeof(uint16_t);
    uint32_t gmode = SPARK_TP_MESH_SHIP_GUARD | (launch ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u);
    SparkGpuError st = SparkTpMeshLaunchPublishGate(c->stream, c->req, c->ctrl, gmode, c->timeout_ns);
    if (st != SPARK_GPU_SUCCESS) 
        return st;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_piece_stage, 1, sg.x, sg.y, sg.z, SPARK_TP_MESH_DIRECT_THREADS, c->stream,
        TP_BAND_ARGS(c), SG_P((void *)c->entry),
        SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_P((const uint16_t *)p->local + begin),
        SG_U64(p->elems), SG_U64(count), SG_U64(p->last_r), SG_U64(p->last_db),
        SG_U32(c->rank), SG_U32(p->publish), SG_U32(!hc ? 1u : 0u));
}
static inline SparkGpuError SparkTpHwPipeCombine(
    const SparkTpHwCtx *c,
    const SparkTpPipeStep *p,
    uint64_t launch,
    uint64_t taken,
    uint32_t hp)
{
    uint32_t alag = (uint32_t)((hp ? launch : p->chunks) - 1u - taken);
    uint32_t clag = (uint32_t)((hp ? launch : p->chunks - 1u) - taken);
    uint32_t clast = taken + 1u == p->chunks ? 1u : 0u;
    uint64_t cb = taken * p->width;
    uint64_t cc = SparkTpMin64(p->elems - cb, p->width);
    if (!hp && p->combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER) {
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_piece_stream_gather, 0, SparkTpMeshCopyBlocks(cc, c->degree), c->degree, 1u,
            SPARK_TP_MESH_THREADS, c->stream, TP_BAND_ARGS(c),
            SG_P(c->ctrl), SG_P((uint16_t *)p->out), SG_U64(p->elems), SG_U64(cb), SG_U64(cc),
            SG_U64(c->timeout_ns), SG_U32(c->rank), SG_U32(c->degree), SG_U32(clag), SG_U32(clast));
    }
    SparkTpGrid cg = p->combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER
        ? SparkTpGrid3(SparkTpMeshPieceBlocks(cc, c->degree), c->degree, 1u)
        : SparkTpGrid3(SparkTpMeshDirectBlocks(cc, 1u), 1u, 1u);
    SparkGpuError st = SparkTpHwPieceArrive(c, alag, hp, p->last_db, p->last_r);
    if (st != SPARK_GPU_SUCCESS) 
        return st;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_piece_combine, 1, cg.x, cg.y, cg.z, SPARK_TP_MESH_DIRECT_THREADS, c->stream,
        TP_BAND_ARGS(c), SG_P(c->ctrl),
        SG_P((uint16_t *)p->out), SG_U64(p->elems), SG_U64(cb), SG_U64(cc),
        SG_U32(c->degree), SG_U32(p->combine), SG_U32(clag), SG_U32(clast));
}
static inline SparkGpuError tp_pipe_step(
    const SparkTpHwCtx *c,
    SparkTpPipeStep *step,
    uint64_t launch)
{
    uint64_t taken = SparkTpMeshPipelineTaken(launch, SPARK_WEIGHTD_MESH_PIPELINE_DEPTH);
    uint32_t hp = launch < step->chunks ? 1u : 0u;
    uint32_t hc = taken != SPARK_TP_MESH_PIPELINE_NONE ? 1u : 0u;
    if (hp) {
        SparkGpuError st = SparkTpHwPipePublish(c, step, launch, hc);
        if (st != SPARK_GPU_SUCCESS) 
            return st;
    }
    if (hc) 
        return SparkTpHwPipeCombine(c, step, launch, taken, hp);
    return SPARK_GPU_SUCCESS;
}
static inline SparkGpuError SparkTpHwPipeRound(const SparkTpHwCtx *c, const SparkTpChunkReq *q)
{
    const uint8_t *local = q->local;
    void *out = q->out;
    uint64_t elems = q->loc_e;
    uint32_t publish = q->op;
    uint32_t combine = q->stage;
    uint64_t width = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / sizeof(uint16_t);
    uint64_t chunks = SparkTpMeshPipelineChunks(elems, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    if (c->slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || c->slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK) 
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if (chunks < 3u || (publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER && !c->staging)) 
        return SPARK_GPU_ERROR_INVALID_VALUE;
    SparkTpPipeStep step = {local, out, elems, width, chunks, publish, combine, {0}, 0u, 0u};
    step.route.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    if (publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER) 
        step.route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    for (uint64_t launch = 0u; launch < chunks + SPARK_WEIGHTD_MESH_PIPELINE_DEPTH; launch++) {
        SparkGpuError st = tp_pipe_step(c, &step, launch);
        if (st != SPARK_GPU_SUCCESS) 
            return st;
    }
    step.route.fields.slice_bytes = 0u;
    step.route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
    uint32_t fmode = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_HALF;
    uint64_t mbytes = SPARK_TP_MESH_PIPELINE_MARKER_BYTES;
    SparkGpuError st = SparkTpHwPublishSingle(
        c, local, mbytes, 0u, mbytes, step.route.word, 1u, 1u, c->req,
        fmode, step.route.fields.peer_mask, c->timeout_ns);
    return st != SPARK_GPU_SUCCESS ? st : SparkTpHwArrivalView(c, SPARK_TP_MESH_VIEW_HALF);
}
#define SparkTpHwPipelineRound(c, l, o, el, pub, cmb) \
    SparkTpHwPipeRound((c), &(const SparkTpChunkReq){(l), (o), 0, (el), 0u, 0u, (pub), (cmb)})
#include "sparkpipe/spark_tp_mesh_hw_pf.h"
static inline SparkGpuError SparkTpHwScatterBlk(const SparkTpHwCtx *c, const SparkTpChunkReq *q)
{
    const uint8_t *local = q->local;
    void *out = q->out;
    uint64_t seg = q->loc_e;
    uint64_t beg = q->begin;
    uint64_t cnt = q->count;
    uint64_t s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    if (!c->staging || !cnt || cnt > s_elems || (cnt % 4u) != 0u) 
        return SPARK_GPU_ERROR_INVALID_VALUE;
    SparkWeightdMeshRoute r = {0};
    r.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    r.fields.slice_bytes = cnt * sizeof(uint16_t);
    SparkGpuError st = SparkTpMeshLaunchPublishGate(
        c->stream, c->req, c->ctrl, SPARK_TP_MESH_SHIP_GUARD, c->timeout_ns);
    if (st == SPARK_GPU_SUCCESS) {
        st = ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_scatter_stage, 1, SparkTpMeshCopyBlocks(cnt, c->degree), c->degree, 1u,
            SPARK_TP_MESH_THREADS, c->stream, TP_BAND_ARGS(c),
            SG_P((void *)c->entry), SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_U64(s_elems),
            SG_P((const uint16_t *)local + beg), SG_U32(c->rank), SG_U64(seg), SG_U64(cnt), SG_Z64,
            SG_U64(r.fields.slice_bytes), SG_U64(r.word));
    }
    if (st != SPARK_GPU_SUCCESS) 
        return st;
    SparkTpCombineSpec s = {
        out, seg, beg, cnt, 1u, 0u, cnt, beg + cnt == seg ? 1u : 0u, 0u, UINT32_MAX, 0u, 0u, 0u, 0u, 0u
    };
    if (SparkTpMeshCombineFused(1u, cnt, cnt, c->degree) != 0u) 
        return SparkTpHwCombineSpec(c, &s);
    st = SparkTpHwArrival(c);
    if (st != SPARK_GPU_SUCCESS) 
        return st;
    return SparkTpHwDirect128(c, 1, SparkTpGrid3(SparkTpMeshDirectBlocks(cnt, 1u), 1u, 1u), &s);
}
static inline SparkGpuError SparkTpHwScatterRound(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t elems,
    uint32_t sroutes)
{
    uint64_t seg = elems / c->degree;
    uint64_t cap = SparkTpMeshScatterCapacity(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
    uint64_t hb = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES;
    if ((sroutes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u) {
        return SparkTpMeshScatterPairFirst(elems, c->degree, hb) != 0u
            ? SparkTpHwPfRound(c, local, out, seg, 0u)
            : SPARK_GPU_ERROR_INVALID_VALUE;
    }
    if (SparkTpMeshScatterPipelined(elems, c->degree, hb) != 0u) {
        return SparkTpHwPipelineRound(
            c, local, out, seg, SPARK_TP_MESH_PIECE_PUBLISH_SCATTER, SPARK_TP_MESH_PIECE_COMBINE_SUM);
    }
    SparkGpuError st = SPARK_GPU_SUCCESS;
    for (uint64_t beg = 0u, cnt = 0u; beg < seg && st == SPARK_GPU_SUCCESS; beg += cnt) {
        cnt = SparkTpMin64(seg - beg, cap);
        st = SparkTpHwScatterBlk(c, &(const SparkTpChunkReq){local, out, 0, seg, beg, cnt, 0u, 0u});
    }
    return st;
}
static inline SparkGpuError SparkTpHwPairGather(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t loc_e)
{
    uint64_t cap = SparkTpMeshDirectCapacity(c->slot_bytes, SPARK_TP_MESH_OPERATION_ALL_GATHER);
    SparkWeightdMeshRoute r = {0};
    SparkGpuError st = SPARK_GPU_SUCCESS;
    r.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    r.fields.pair = 1u;
    for (uint64_t beg = 0u, cnt = 0u; beg < loc_e && st == SPARK_GPU_SUCCESS; beg += cnt) {
        cnt = SparkTpMin64(loc_e - beg, cap);
        uint64_t bytes = cnt * sizeof(uint16_t);
        uint32_t mode = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL;
        st = SparkTpHwPublish(c, local + beg * sizeof(uint16_t), bytes, 0u, bytes, r.word, mode,
            r.fields.peer_mask);
        if (st == SPARK_GPU_SUCCESS) 
            st = SparkTpHwArrival(c);
        if (st == SPARK_GPU_SUCCESS) {
            SparkTpCombineSpec s = {
                out, loc_e, beg, cnt, SPARK_TP_MESH_OPERATION_PAIR_GATHER, 0u, cnt,
                beg + cnt == loc_e ? 1u : 0u, UINT64_MAX, UINT32_MAX, 0u, 0u, 0u, 0u, 0u
            };
            st = SparkTpHwDirect128(c, 1, SparkTpGrid3(SparkTpMeshDirectBlocks(cnt, 2u), 2u, 1u), &s);
        }
    }
    return st;
}
static inline SparkGpuError SparkTpHwDirectRun(const SparkTpHwCtx *c, const SparkTpChunkReq *q)
{
    const uint8_t *local = q->local;
    void *out = q->out;
    uint64_t elems = q->loc_e;
    uint32_t op = q->op;
    uint32_t sroutes = q->stage;
    uint64_t loc_e = SparkTpMeshDirectLocalElements(elems, c->degree, op);
    uint64_t hb = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES;
    if (op == SPARK_TP_MESH_OPERATION_ALL_GATHER && (sroutes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u) {
        return SparkTpMeshGatherPairFirst(elems, c->degree, c->slot_bytes, hb) != 0u
            ? SparkTpHwPfRound(c, local, out, loc_e, 1u)
            : SPARK_GPU_ERROR_INVALID_VALUE;
    }
    if (op == SPARK_TP_MESH_OPERATION_ALL_GATHER && (sroutes & SPARK_TP_MESH_ROUTES_PAIR) != 0u) 
        return SparkTpHwPairGather(c, local, out, loc_e);
    if (SparkTpMeshDirectPipelined(elems, c->degree, op, c->slot_bytes) != 0u) {
        return SparkTpHwPipelineRound(
            c, local, out, loc_e, SPARK_TP_MESH_PIECE_PUBLISH_GATHER, SPARK_TP_MESH_PIECE_COMBINE_GATHER);
    }
    uint32_t rsag = SparkTpMeshDirectPhasesPerChunk(elems, c->degree, op, sroutes) == 2u ? 1u : 0u;
    uint32_t peer = rsag && (sroutes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u;
    uint64_t cap = peer
        ? SparkTpMeshDirectPeerCapacity(c->degree, SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES)
        : SparkTpMeshDirectCapacity(c->slot_bytes, op);
    SparkGpuError st = SPARK_GPU_SUCCESS;
    for (uint64_t beg = 0u, cnt = 0u; beg < loc_e && st == SPARK_GPU_SUCCESS; beg += cnt) {
        cnt = SparkTpMin64(loc_e - beg, cap);
        st = rsag
            ? SparkTpHwRsagChunk(c, local, out, loc_e, beg, cnt, peer, SPARK_TP_MESH_STAGE_ALL)
            : SparkTpHwDirectChunk(c, local, out, loc_e, beg, cnt, op, SPARK_TP_MESH_STAGE_ALL);
    }
    return st;
}
#define SparkTpHwDirectRound(c, l, o, el, op, sr) \
    SparkTpHwDirectRun((c), &(const SparkTpChunkReq){(l), (o), 0, (el), 0u, 0u, (op), (sr)})
typedef struct SparkTpA2aStep {
    const uint8_t *local;
    void *out;
    void *scratch;
    uint64_t per_peer;
    uint64_t slice;
    SparkWeightdMeshRoute route;
} SparkTpA2aStep;
static inline SparkGpuError tp_a2a_peer(
    const SparkTpHwCtx *c,
    SparkTpA2aStep *a,
    uint64_t beg,
    uint64_t cnt)
{
    a->route.fields.slice_bytes = (cnt * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
    SparkGpuError st = SparkTpHwWaitGate(c, SPARK_WEIGHTD_MESH_WAIT_SHIPPED, 0u, 0u);
    if (st == SPARK_GPU_SUCCESS) {
        st = ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_a2a_stage, 1, SparkTpMeshCopyBlocks(cnt, c->degree), c->degree, 1u,
            SPARK_TP_MESH_THREADS, c->stream, TP_BAND_ARGS(c),
                SG_P((void *)c->entry), SG_P(c->ctrl),
                SG_P((uint16_t *)c->staging),
            SG_U64(a->slice), SG_P((const uint16_t *)a->local), SG_U32(c->rank), SG_U64(a->per_peer),
            SG_U64(beg), SG_U64(cnt), SG_Z64, SG_Z64);
    }
    if (st == SPARK_GPU_SUCCESS) {
        st = SparkTpHwPublishSingle(
            c, a->local, 0u, 0u, a->route.fields.slice_bytes, a->route.word, 1u, 1u, c->req,
            SPARK_TP_MESH_PUBLISH_ARRIVAL, a->route.fields.peer_mask, c->timeout_ns);
    }
    if (st == SPARK_GPU_SUCCESS) 
        st = SparkTpHwArrival(c);
    if (st != SPARK_GPU_SUCCESS) 
        return st;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_alltoall, 0, SparkTpMeshCopyBlocks(cnt, c->degree), c->degree, 1u,
        SPARK_TP_MESH_THREADS, c->stream, TP_BAND_ARGS(c),
            SG_P(c->ctrl), SG_U32(c->rank), SG_P((uint16_t *)a->out),
        SG_U64(a->per_peer), SG_U64(beg), SG_U64(cnt), SG_Z64,
        SG_U32(beg + cnt == a->per_peer ? 1u : 0u));
}
static inline SparkGpuError tp_peer_all(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t per_peer)
{
    uint64_t slice = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    if (!c->staging || slice * sizeof(uint16_t) > c->slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES) 
        return SPARK_GPU_ERROR_INVALID_VALUE;
    if (SparkTpMeshAllToAllPipelined(per_peer, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u) {
        return SparkTpHwPipelineRound(
            c, local, out, per_peer, SPARK_TP_MESH_PIECE_PUBLISH_SCATTER, SPARK_TP_MESH_PIECE_COMBINE_GATHER);
    }
    SparkTpA2aStep step = {local, out, 0, per_peer, slice, {0}};
    step.route.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    step.route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    for (uint64_t beg = 0u, cnt = 0u; beg < per_peer && st == SPARK_GPU_SUCCESS; beg += cnt) {
        cnt = SparkTpMin64(per_peer - beg, slice);
        st = tp_a2a_peer(c, &step, beg, cnt);
    }
    return st;
}
static inline SparkGpuError tp_a2a_scatter(
    const SparkTpHwCtx *c,
    const SparkTpA2aStep *a,
    uint64_t beg,
    uint64_t cnt)
{
    uint64_t span = (uint64_t)c->degree * a->slice;
    uint32_t pblocks = (uint32_t)((a->slice + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS);
    SparkGpuError st = ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_a2a_pack, 0, pblocks, c->degree, 1u, SPARK_TP_MESH_THREADS, c->stream,
        SG_P((uint16_t *)a->scratch), SG_P((const uint16_t *)a->local), SG_U64(a->per_peer),
        SG_U64(beg), SG_U64(cnt), SG_U64(a->slice));
    if (st == SPARK_GPU_SUCCESS) {
        uint32_t pmode = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_REQUEST;
        uint64_t sbytes = span * sizeof(uint16_t);
        st = SparkTpHwPublish(c, a->scratch, sbytes, 0u, sbytes, a->route.word, pmode, a->route.fields.peer_mask);
    }
    if (st == SPARK_GPU_SUCCESS) {
        st = ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_hw_gate_op, 1, 1u, 1u, 1u, 32u, c->stream,
            SG_U32(0u), SG_P(c->req), SG_P(c->ctrl), SG_Z64, SG_Z64,
            SG_Z64, SG_U32(0u), SG_Z64);
    }
    if (st != SPARK_GPU_SUCCESS) 
        return st;
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_alltoall, 0, SparkTpMeshCopyBlocks(cnt, c->degree), c->degree, 1u,
        SPARK_TP_MESH_THREADS, c->stream, TP_BAND_ARGS(c),
            SG_P(c->ctrl), SG_U32(c->rank), SG_P((uint16_t *)a->out),
        SG_U64(a->per_peer), SG_U64(beg), SG_U64(cnt), SG_U64(a->slice),
        SG_U32(beg + cnt == a->per_peer ? 1u : 0u));
}
static inline SparkGpuError SparkTpHwAllRun(const SparkTpHwCtx *c, const SparkTpChunkReq *q)
{
    const uint8_t *local = q->local;
    void *out = q->out;
    void *scratch = q->scratch;
    uint64_t per_peer = q->loc_e;
    uint32_t peer = q->op;
    if (peer) 
        return tp_peer_all(c, local, out, per_peer);
    uint64_t slice = SparkTpMeshAllToAllSliceElements(c->slot_bytes, c->degree);
    if (!slice || slice * sizeof(uint16_t) >= (1u << 24u)) 
        return SPARK_GPU_ERROR_INVALID_VALUE;
    SparkTpA2aStep step = {local, out, scratch, per_peer, slice, {0}};
    step.route.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    step.route.fields.slice_bytes = slice * sizeof(uint16_t);
    step.route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_SCATTER;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    for (uint64_t beg = 0u, cnt = 0u; beg < per_peer && st == SPARK_GPU_SUCCESS; beg += cnt) {
        cnt = SparkTpMin64(per_peer - beg, slice);
        st = tp_a2a_scatter(c, &step, beg, cnt);
    }
    return st;
}
#define SparkTpHwAllToAllRound(c, l, o, sc, pp, pr) \
    SparkTpHwAllRun((c), &(const SparkTpChunkReq){(l), (o), (sc), (pp), 0u, 0u, (pr), 0u})
typedef struct SparkTpTreeSpec {
    const void *local;
    void *output;
    void *scratch;
    uint64_t elements;
    uint64_t per_rank;
    uint64_t cap;
    uint32_t operation;
    uint32_t levels;
    uint32_t width;
} SparkTpTreeSpec;
static inline SparkGpuError tp_tree_step(
    const SparkTpHwCtx *c,
    const SparkTpTreeSpec *t,
    uint64_t cnt,
    uint32_t phase)
{
    uint32_t rt = SparkTpMeshTreeRoute(c->rank, c->degree, phase);
    uint32_t send = rt >> 16u;
    uint32_t recv = rt & 0xffffu;
    if (send) {
        SparkGpuError st = SparkTpHwWaitGate(c, SPARK_WEIGHTD_MESH_WAIT_SHIPPED, 0u, 0u);
        if (st != SPARK_GPU_SUCCESS) 
            return st;
        uint64_t bytes = cnt * t->width;
        return SparkTpHwPublishSingle(
            c, t->scratch, bytes, 0u, bytes, 1ull << (send - 1u), phase + 1u, 0u, 0, 0u, 0u, 0u);
    }
    if (recv) {
        SparkGpuError st = SparkTpHwWaitGate(c, SPARK_WEIGHTD_MESH_WAIT_PEERS, 1ull << (recv - 1u), phase + 1u);
        if (st != SPARK_GPU_SUCCESS) 
            return st;
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_hw_tree_phase, 0, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
            SG_U32(1u), TP_BAND_ARGS(c),
            SG_P(c->ctrl), SG_P(t->scratch), SG_P(0), SG_Z64, SG_Z64,
            SG_U64(cnt), SG_U32(t->operation), SG_U32(recv - 1u), SG_U32(phase), SG_U32(t->levels));
    }
    return SPARK_GPU_SUCCESS;
}
static inline SparkGpuError SparkTpHwTreePhases(
    const SparkTpHwCtx *c,
    const SparkTpTreeSpec *t,
    uint64_t cnt)
{
    SparkGpuError st = SPARK_GPU_SUCCESS;
    for (uint32_t phase = 0u; phase < 2u * t->levels && st == SPARK_GPU_SUCCESS; phase++) 
        st = tp_tree_step(c, t, cnt, phase);
    return st;
}
static inline SparkGpuError SparkTpHwTreeRound(const SparkTpHwCtx *c, const SparkTpTreeSpec *t)
{
    for (uint64_t beg = 0u; beg < t->elements; beg += t->cap) {
        uint64_t cnt = SparkTpMin64(t->elements - beg, t->cap);
        SparkGpuError st = ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_hw_tree_phase, 0, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
            SG_U32(0u), TP_BAND_ARGS(c),
            SG_P(c->ctrl), SG_P(t->scratch), SG_P(t->local), SG_U64(t->per_rank), SG_U64(beg),
            SG_U64(cnt), SG_U32(t->operation), SG_U32(c->rank), SG_U32(2u * t->levels), SG_U32(0u));
        if (st == SPARK_GPU_SUCCESS) 
            st = SparkTpHwTreePhases(c, t, cnt);
        if (st == SPARK_GPU_SUCCESS) {
            st = ALLREDUCE_SKL2_LAUNCH(
                ALLREDUCESKL2_tp_hw_tree_phase, 0, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
                SG_U32(2u), TP_BAND_ARGS(c),
                SG_P(c->ctrl), SG_P(t->scratch), SG_P(t->output), SG_Z64, SG_U64(beg),
                SG_U64(cnt), SG_U32(t->operation), SG_U32(2u * t->levels),
                SG_U32(beg + cnt == t->elements ? 1u : 0u), SG_U32(0u));
        }
        if (st != SPARK_GPU_SUCCESS) 
            return st;
    }
    return SPARK_GPU_SUCCESS;
}
#define SparkTpHwRsagStage(c, g, se, loc, cnt, sl, db, rt) \
    ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_tp_rsag_stage, 1, (g).x, (g).y, (g).z, \
        SPARK_TP_MESH_THREADS, (c)->stream, SG_P((c)->band), SG_U64((c)->slot_bytes), \
        SG_U64((c)->slots_per_rank), SG_P((void *)(c)->entry), SG_P((c)->ctrl), \
        SG_P((uint16_t *)(c)->staging), SG_U64(se), SG_P(loc), SG_U32((c)->rank), \
        SG_U64(cnt), SG_U64(sl), SG_U64(0ull), SG_U64(db), SG_U64(rt))
