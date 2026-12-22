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
typedef struct SparkTpGrid {
    uint32_t x;
    uint32_t y;
    uint32_t z;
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
static inline SparkTpGrid SparkTpGrid3(uint32_t x, uint32_t y, uint32_t z)
{
    SparkTpGrid g = {x, y, z};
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
    if (cached == 0 && SparkGpuGetDevice(&dev) == SPARK_GPU_SUCCESS) {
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
    uint64_t lim = SPARK_TP_MESH_PIECE_RESIDENCY * SparkTpMeshMultiprocessors() / (peers != 0u ? peers : 1u);
    lim = lim != 0u ? lim : 1u;
    return (uint32_t)(need == 0u ? 1u : SparkTpMin64(need, lim));
}
static inline uint32_t SparkTpMeshPieceBlocks(uint64_t elems, uint32_t peers)
{
    return SparkTpMeshDirectBlocks(elems, peers);
}
static inline uint32_t SparkTpMeshCopyBlocks(uint64_t elems, uint32_t peers)
{
    uint64_t need = (elems + SPARK_TP_MESH_THREADS - 1u) / SPARK_TP_MESH_THREADS;
    uint64_t lim = SPARK_TP_MESH_COPY_BLOCKS / (peers != 0u ? peers : 1u);
    lim = lim != 0u ? lim : 1u;
    return (uint32_t)(need == 0u ? 1u : SparkTpMin64(need, lim));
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
    return SparkTpGrid3((uint32_t)(need == 0u ? 1u : SparkTpMin64(need, SPARK_TP_MESH_EARLY_BLOCKS)), 1u, 1u);
}
static inline SparkGpuError SparkTpMeshLaunchPublishGate(
    SparkGpuStream stream,
    SparkWeightdMeshWaitRequest *gate,
    SparkTpMeshRoundControl *control,
    uint32_t mode,
    uint64_t timeout_ns)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_gate_op, 1, 1u, 1u, 1u, 32u, stream,
        SG_U32(2u), SG_P(gate), SG_P(control), SG_U64(0ull), SG_U64(0ull),
        SG_U64(0ull), SG_U32(mode), SG_U64(timeout_ns));
}
static inline SparkGpuError SparkTpHwPublishSingle(
    const SparkTpHwCtx *c,
    const void *source,
    uint64_t bytes,
    uint64_t offset,
    uint64_t doorbell_bytes,
    uint64_t route,
    uint32_t phase_offset,
    uint32_t advance,
    SparkWeightdMeshWaitRequest *gate,
    uint32_t mode,
    uint64_t peer_mask,
    uint64_t timeout_ns)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_publish, 1, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
        SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P((void *)c->entry),
        SG_P(c->ctrl), SG_U32(c->rank), SG_P(source), SG_U64(bytes), SG_U64(offset),
        SG_U64(doorbell_bytes), SG_U64(route), SG_U32(phase_offset), SG_U32(advance),
        SG_P(gate), SG_U32(mode), SG_U64(peer_mask), SG_U64(timeout_ns));
}
static inline SparkGpuError SparkTpHwRsagStage(
    const SparkTpHwCtx *c,
    SparkTpGrid g,
    uint64_t s_elems,
    const uint16_t *local,
    uint64_t count,
    uint64_t slice,
    uint64_t doorbell_bytes,
    uint64_t route)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_rsag_stage, 1, g.x, g.y, g.z, SPARK_TP_MESH_THREADS, c->stream,
        SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P((void *)c->entry),
        SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_U64(s_elems), SG_P(local), SG_U32(c->rank),
        SG_U64(count), SG_U64(slice), SG_U64(0ull), SG_U64(doorbell_bytes), SG_U64(route));
}
static inline SparkGpuError SparkTpHwPieceArrive(
    const SparkTpHwCtx *c,
    uint32_t arrive_lag,
    uint32_t ring_publish,
    uint64_t doorbell_bytes,
    uint64_t route)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_piece_arrive_ring, 1, 1u, 1u, 1u, 32u, c->stream,
        SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P((void *)c->entry),
        SG_P(c->ctrl), SG_U32(c->rank), SG_U32(c->degree), SG_U64(c->timeout_ns),
        SG_U32(arrive_lag), SG_U32(ring_publish), SG_U64(doorbell_bytes), SG_U64(route));
}
static inline SparkGpuError SparkTpHwArrivalView(const SparkTpHwCtx *c, uint32_t view)
{
    uint32_t resume = 0u;
    LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(c->stream, &resume);
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_arrival, 1, 1u, 1u, 1u, 64u, c->stream,
        SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P(c->ctrl),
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
static inline SparkGpuError SparkTpHwPublish(
    const SparkTpHwCtx *c,
    const void *src,
    uint64_t bytes,
    uint64_t off,
    uint64_t db,
    uint64_t route,
    uint32_t mode,
    uint64_t pmask)
{
    if (bytes < SPARK_TP_MESH_WIDE_PUBLISH_BYTES) {
        return SparkTpHwPublishSingle(
            c, src, bytes, off, db, route, 1u, 1u, c->req, mode, pmask, c->timeout_ns);
    }
    if ((mode & SPARK_TP_MESH_SHIP_GUARD) != 0u) {
        SparkGpuError st = SparkTpMeshLaunchPublishGate(c->stream, c->req, c->ctrl, mode, c->timeout_ns);
        if (st != SPARK_GPU_SUCCESS) {
            return st;
        }
    }
    uint64_t unit = SPARK_TP_MESH_WIDE_PUBLISH_UNIT;
    uint64_t blocks = SparkTpMin64((bytes + unit - 1u) / unit, SPARK_TP_MESH_COPY_BLOCKS);
    uint32_t wide_mode = mode &
        (SPARK_TP_MESH_PUBLISH_REQUEST | SPARK_TP_MESH_PUBLISH_ARRIVAL | SPARK_TP_MESH_PUBLISH_HALF);
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_publish_wide, 1, (uint32_t)blocks, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
        SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P((void *)c->entry),
        SG_P(c->ctrl), SG_U32(c->rank), SG_P(src), SG_U64(bytes), SG_U64(off), SG_U64(db),
        SG_U64(route), SG_U32(1u), SG_U32(1u), SG_P(c->req), SG_U32(wide_mode),
        SG_U64(pmask), SG_U64(c->timeout_ns));
}
static inline SparkGpuError SparkTpHwDirect128(
    const SparkTpHwCtx *c,
    int32_t pdl,
    SparkTpGrid g,
    const SparkTpCombineSpec *s)
{
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_direct_128, pdl, g.x, g.y, g.z, SPARK_TP_MESH_DIRECT_THREADS, c->stream,
        SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P(c->ctrl),
        SG_U32(c->degree), SG_P(s->out), SG_U64(s->loc_e), SG_U64(s->begin), SG_U64(s->count),
        SG_U32(s->op), SG_U64(s->first), SG_U64(s->span), SG_U32(s->last), SG_U64(s->pfirst),
        SG_U32(s->skip), SG_U32(c->rank));
}
static inline SparkTpGrid SparkTpHwUnfusedGrid(
    const SparkTpCombineSpec *s,
    uint32_t degree,
    uint32_t copy_mode)
{
    if (s->op == SPARK_TP_MESH_OPERATION_ALL_GATHER) {
        uint32_t b = copy_mode != 0u
            ? SparkTpMeshCopyBlocks(s->count, degree) : SparkTpMeshDirectBlocks(s->count, degree);
        return SparkTpGrid3(b, degree, 1u);
    }
    if (s->op == SPARK_TP_MESH_OPERATION_SLICE_GATHER) {
        uint32_t b = copy_mode != 0u
            ? SparkTpMeshCopyBlocks(s->loc_e, degree) : SparkTpMeshDirectBlocks(s->loc_e, degree);
        return SparkTpGrid3(b, degree, 1u);
    }
    uint32_t b = copy_mode != 0u ? SparkTpMeshCopyBlocks(s->span, 1u) : SparkTpMeshDirectBlocks(s->span, 1u);
    return SparkTpGrid3(b, 1u, 1u);
}
static inline SparkGpuError SparkTpHwLaunchUnfused(const SparkTpHwCtx *c, const SparkTpCombineSpec *s)
{
    const uint32_t ag = s->op == SPARK_TP_MESH_OPERATION_ALL_GATHER ? 1u : 0u;
    const uint32_t sg = s->op == SPARK_TP_MESH_OPERATION_SLICE_GATHER ? 1u : 0u;
    uint64_t msg = ag != 0u ? s->count * c->degree : s->count;
    if (msg <= SPARK_TP_MESH_SMALL_MESSAGE_ELEMENTS) {
        SparkTpGrid g = SparkTpHwUnfusedGrid(s, c->degree, 1u);
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_hw_direct_256, 1, g.x, g.y, g.z, SPARK_TP_MESH_THREADS, c->stream,
            SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P(c->ctrl),
            SG_U32(c->degree), SG_P(s->out), SG_U64(s->loc_e), SG_U64(s->begin), SG_U64(s->count),
            SG_U32(s->op), SG_U64(s->first), SG_U64(s->span), SG_U32(s->last), SG_U64(s->pfirst),
            SG_U32(s->skip), SG_U32(c->rank));
    }
    uint64_t work = s->span;
    if (ag != 0u) {
        work = s->count * c->degree;
    } else if (sg != 0u) {
        work = s->loc_e * c->degree;
    }
    SparkTpGrid g = SparkTpHwUnfusedGrid(s, c->degree, 0u);
    return SparkTpHwDirect128(c, work <= SPARK_TP_MESH_DEPENDENT_ELEMENTS ? 1 : 0, g, s);
}
static inline SparkGpuError SparkTpHwCombineSpec(const SparkTpHwCtx *c, const SparkTpCombineSpec *s)
{
    if (SparkTpMeshCombineFused(s->op, s->count, s->span, c->degree) != 0u) {
        uint32_t resume = 0u;
        LmWeightPrefetchGroup *prefetch = LmWeightPrefetchSlot(c->stream, &resume);
        SparkTpGrid fg = SparkTpMeshFusedGrid(s->op, s->span, c->degree);
        void *ent = s->pub_next != 0u ? (void *)c->entry : 0;
        void *req = s->pub_next != 0u ? c->req : 0;
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_hw_fused_direct, 1, fg.x, fg.y, fg.z, SPARK_TP_MESH_THREADS, c->stream,
            SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P(c->ctrl),
            SG_U32(c->rank), SG_U32(c->degree), SG_U64(c->timeout_ns), SG_P(prefetch), SG_U32(resume),
            SG_P(s->out), SG_U64(s->loc_e), SG_U64(s->begin), SG_U64(s->count), SG_U32(s->op),
            SG_U64(s->first), SG_U64(s->span), SG_U32(s->last), SG_U64(s->pfirst), SG_U32(s->skip),
            SG_P(ent), SG_P(req), SG_U64(s->noff), SG_U64(s->ndb), SG_U64(s->nroute));
    }
    SparkGpuError st = SparkTpHwArrival(c);
    if (st == SPARK_GPU_SUCCESS) {
        st = SparkTpHwLaunchUnfused(c, s);
    }
    if (st == SPARK_GPU_SUCCESS && s->pub_next != 0u) {
        const uint8_t *src = (const uint8_t *)s->out + (s->begin + s->first) * sizeof(uint16_t);
        uint32_t mode = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL;
        st = SparkTpHwPublish(c, src, s->span * sizeof(uint16_t), s->noff, s->ndb, s->nroute, mode, s->npmask);
    }
    return st;
}
static inline SparkGpuError SparkTpHwDirectChunk(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t loc_e,
    uint64_t begin,
    uint64_t count,
    uint32_t op,
    uint32_t stage)
{
    SparkWeightdMeshRoute r = {0};
    uint32_t w = op == 2u ? 8u : 2u;
    uint64_t span = op == 0u ? count * c->degree : count;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    r.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    if (stage != SPARK_TP_MESH_STAGE_COMPLETE) {
        uint32_t mode = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL;
        st = SparkTpHwPublish(c, local + begin * w, count * w, 0u, count * w, r.word, mode, r.fields.peer_mask);
    }
    if (st != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH) {
        return st;
    }
    SparkTpCombineSpec s = {
        out, loc_e, begin, count, op, 0u, span,
        begin + count == loc_e ? 1u : 0u, UINT64_MAX, UINT32_MAX, 0u, 0u, 0u, 0u, 0u
    };
    return SparkTpHwCombineSpec(c, &s);
}
static inline SparkGpuError SparkTpHwRsagPublish(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    uint64_t begin,
    uint64_t count,
    uint64_t slice,
    uint32_t peer,
    SparkWeightdMeshRoute r)
{
    uint64_t s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    if (peer == 0u) {
        uint64_t bytes = count * sizeof(uint16_t);
        uint32_t mode = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_ARRIVAL;
        return SparkTpHwPublish(
            c, local + begin * sizeof(uint16_t), bytes, 0u, bytes, r.word, mode, r.fields.peer_mask);
    }
    if (count <= SPARK_TP_MESH_FUSED_STAGE_ELEMENTS) {
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_rsag_stage_publish, 1, 1u, 1u, 1u, 512u, c->stream,
            SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P((void *)c->entry),
            SG_P(c->req), SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_U64(s_elems),
            SG_P((const uint16_t *)local + begin), SG_U32(c->rank), SG_U32(c->degree),
            SG_U64(count), SG_U64(slice), SG_U64(r.fields.slice_bytes), SG_U64(r.word), SG_U64(c->timeout_ns));
    }
    SparkGpuError st = SparkTpHwWaitGate(c, SPARK_WEIGHTD_MESH_WAIT_SHIPPED, 0u, 0u);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    SparkTpGrid g = SparkTpGrid3(SparkTpMeshCopyBlocks(slice, c->degree), c->degree, 1u);
    return SparkTpHwRsagStage(
        c, g, s_elems, (const uint16_t *)local + begin, count, slice, r.fields.slice_bytes, r.word);
}
static inline SparkGpuError SparkTpHwRsagChunk(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t loc_e,
    uint64_t begin,
    uint64_t count,
    uint32_t peer,
    uint32_t stage)
{
    SparkWeightdMeshRoute r = {0};
    uint64_t slice = SparkTpMeshRsagSlice(count, c->degree);
    uint64_t s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    uint64_t first = SparkTpMin64((uint64_t)c->rank * slice, count);
    uint64_t span = SparkTpMin64(count - first, slice);
    if (peer != 0u && (c->staging == 0 || slice > s_elems)) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    r.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    r.fields.slice_bytes = slice * sizeof(uint16_t);
    r.fields.mode = peer != 0u ? SPARK_WEIGHTD_MESH_ROUTE_PEER : SPARK_WEIGHTD_MESH_ROUTE_SCATTER;
    if (stage != SPARK_TP_MESH_STAGE_COMPLETE) {
        SparkGpuError st = SparkTpHwRsagPublish(c, local, begin, count, slice, peer, r);
        if (st != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH) {
            return st;
        }
    }
    if (peer != 0u) {
        r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_FULL;
        r.fields.slice_bytes = 0u;
    } else {
        r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_GATHER;
    }
    uint64_t gbytes = (span * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
    uint64_t peer_db = gbytes != 0u ? gbytes : 8u;
    uint64_t ndb = peer != 0u ? peer_db : count * sizeof(uint16_t);
    SparkTpCombineSpec s1 = {
        out, loc_e, begin, count, 1u, first, span, 0u,
        peer != 0u ? first : UINT64_MAX, UINT32_MAX, 1u,
        peer != 0u ? 0u : first * sizeof(uint16_t), ndb, r.word, r.fields.peer_mask
    };
    SparkGpuError st = SparkTpHwCombineSpec(c, &s1);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    SparkTpCombineSpec s2 = {
        out, slice, begin, count, SPARK_TP_MESH_OPERATION_SLICE_GATHER, 0u, count,
        begin + count == loc_e ? 1u : 0u, peer != 0u ? 0u : UINT64_MAX, c->rank, 0u, 0u, 0u, 0u, 0u
    };
    return SparkTpHwCombineSpec(c, &s2);
}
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
    const uint64_t begin = launch * p->width;
    const uint64_t count = SparkTpMin64(p->elems - begin, p->width);
    const SparkTpGrid sg = p->publish == SPARK_TP_MESH_PIECE_PUBLISH_GATHER
        ? SparkTpGrid3(SparkTpMeshDirectBlocks(count, 1u), 1u, 1u)
        : SparkTpGrid3(SparkTpMeshPieceBlocks(count, c->degree), c->degree, 1u);
    p->route.fields.slice_bytes = p->publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER
        ? (count * sizeof(uint16_t) + 7u) & ~UINT64_C(7)
        : 0u;
    p->last_r = p->route.word;
    p->last_db = p->publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER
        ? p->route.fields.slice_bytes
        : count * sizeof(uint16_t);
    uint32_t gmode = SPARK_TP_MESH_SHIP_GUARD | (launch != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u);
    SparkGpuError st = SparkTpMeshLaunchPublishGate(c->stream, c->req, c->ctrl, gmode, c->timeout_ns);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_piece_stage, 1, sg.x, sg.y, sg.z, SPARK_TP_MESH_DIRECT_THREADS, c->stream,
        SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P((void *)c->entry),
        SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_P((const uint16_t *)p->local + begin),
        SG_U64(p->elems), SG_U64(count), SG_U64(p->last_r), SG_U64(p->last_db),
        SG_U32(c->rank), SG_U32(p->publish), SG_U32(hc == 0u ? 1u : 0u));
}
static inline SparkGpuError SparkTpHwPipeCombine(
    const SparkTpHwCtx *c,
    const SparkTpPipeStep *p,
    uint64_t launch,
    uint64_t taken,
    uint32_t hp)
{
    const uint32_t alag = (uint32_t)((hp != 0u ? launch : p->chunks) - 1u - taken);
    const uint32_t clag = (uint32_t)((hp != 0u ? launch : p->chunks - 1u) - taken);
    const uint32_t clast = taken + 1u == p->chunks ? 1u : 0u;
    const uint64_t cb = taken * p->width;
    const uint64_t cc = SparkTpMin64(p->elems - cb, p->width);
    if (hp == 0u && p->combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER) {
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_piece_stream_gather, 0, SparkTpMeshCopyBlocks(cc, c->degree), c->degree, 1u,
            SPARK_TP_MESH_THREADS, c->stream, SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank),
            SG_P(c->ctrl), SG_P((uint16_t *)p->out), SG_U64(p->elems), SG_U64(cb), SG_U64(cc),
            SG_U64(c->timeout_ns), SG_U32(c->rank), SG_U32(c->degree), SG_U32(clag), SG_U32(clast));
    }
    const SparkTpGrid cg = p->combine == SPARK_TP_MESH_PIECE_COMBINE_GATHER
        ? SparkTpGrid3(SparkTpMeshPieceBlocks(cc, c->degree), c->degree, 1u)
        : SparkTpGrid3(SparkTpMeshDirectBlocks(cc, 1u), 1u, 1u);
    SparkGpuError st = SparkTpHwPieceArrive(c, alag, hp, p->last_db, p->last_r);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_piece_combine, 1, cg.x, cg.y, cg.z, SPARK_TP_MESH_DIRECT_THREADS, c->stream,
        SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank), SG_P(c->ctrl),
        SG_P((uint16_t *)p->out), SG_U64(p->elems), SG_U64(cb), SG_U64(cc),
        SG_U32(c->degree), SG_U32(p->combine), SG_U32(clag), SG_U32(clast));
}
static inline SparkGpuError SparkTpHwPipeStepRun(
    const SparkTpHwCtx *c,
    SparkTpPipeStep *step,
    uint64_t launch)
{
    const uint64_t taken = SparkTpMeshPipelineTaken(launch, SPARK_WEIGHTD_MESH_PIPELINE_DEPTH);
    const uint32_t hp = launch < step->chunks ? 1u : 0u;
    const uint32_t hc = taken != SPARK_TP_MESH_PIPELINE_NONE ? 1u : 0u;
    if (hp != 0u) {
        SparkGpuError st = SparkTpHwPipePublish(c, step, launch, hc);
        if (st != SPARK_GPU_SUCCESS) {
            return st;
        }
    }
    if (hc != 0u) {
        return SparkTpHwPipeCombine(c, step, launch, taken, hp);
    }
    return SPARK_GPU_SUCCESS;
}
static inline SparkGpuError SparkTpHwPipelineRound(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t elems,
    uint32_t publish,
    uint32_t combine)
{
    const uint64_t width = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / sizeof(uint16_t);
    const uint64_t chunks = SparkTpMeshPipelineChunks(elems, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    if (c->slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || c->slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    if (chunks < 3u || (publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER && c->staging == 0)) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    SparkTpPipeStep step = {local, out, elems, width, chunks, publish, combine, {0}, 0u, 0u};
    step.route.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    if (publish == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER) {
        step.route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    }
    for (uint64_t launch = 0u; launch < chunks + SPARK_WEIGHTD_MESH_PIPELINE_DEPTH; launch++) {
        SparkGpuError st = SparkTpHwPipeStepRun(c, &step, launch);
        if (st != SPARK_GPU_SUCCESS) {
            return st;
        }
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
typedef struct SparkTpPfStep {
    const uint8_t *local;
    void *out;
    uint64_t total;
    uint64_t width;
    uint64_t chunks;
    uint64_t rounds;
    uint32_t gather;
} SparkTpPfStep;
static inline SparkGpuError SparkTpHwPfStageScatter(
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
static inline SparkGpuError SparkTpHwPfStageGather(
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
static inline SparkGpuError SparkTpHwPfPublish(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    uint64_t total,
    uint64_t round,
    uint64_t chunks,
    uint32_t gather,
    uint32_t view)
{
    const uint64_t width = gather != 0u
        ? SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / sizeof(uint16_t)
        : SparkTpMeshPairFirstScatterWidth(SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES);
    SparkTpPfStep step = {local, 0, total, width, chunks, 0u, gather};
    uint64_t db = 0u;
    SparkWeightdMeshRoute r = {0};
    r.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    r.fields.pair_first = 1u;
    uint32_t gmode = SPARK_TP_MESH_SHIP_GUARD | (round != 0u ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u);
    SparkGpuError st = SparkTpMeshLaunchPublishGate(c->stream, c->req, c->ctrl, gmode, c->timeout_ns);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    st = gather != 0u
        ? SparkTpHwPfStageGather(c, &step, round, view, &db)
        : SparkTpHwPfStageScatter(c, &step, round, &db);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    uint32_t pmode = SPARK_TP_MESH_PUBLISH_HALF | SPARK_TP_MESH_PUBLISH_ARRIVAL;
    return SparkTpHwPublishSingle(
        c, local, 0u, 0u, db, r.word, 1u, 1u, c->req, pmode, r.fields.peer_mask, c->timeout_ns);
}
static inline SparkGpuError SparkTpHwPfWorkPair(
    const SparkTpHwCtx *c,
    const SparkTpPfStep *p,
    uint64_t round,
    uint32_t view)
{
    const uint64_t cnt = SparkTpMin64(p->total - round * p->width, p->width);
    uint32_t gmode = SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_SHIP_PRIOR;
    SparkGpuError st = SparkTpMeshLaunchPublishGate(c->stream, c->req, c->ctrl, gmode, c->timeout_ns);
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
static inline SparkGpuError SparkTpHwPfWork(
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
        st = SparkTpHwPfWorkPair(c, p, round, view);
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
static inline uint32_t SparkTpHwPfArgsValid(const SparkTpHwCtx *c, uint64_t chunks, uint64_t total, uint32_t gather)
{
    if (c->slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES || c->slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK) {
        return 0u;
    }
    if (chunks < 3u || c->staging == 0 || c->degree < 4u) {
        return 0u;
    }
    return ((c->degree & 1u) == 0u && (!gather || total % 4u == 0u)) ? 1u : 0u;
}
static inline SparkGpuError SparkTpHwPfStepRound(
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
        st = SparkTpHwPfPublish(c, step->local, step->total, early, step->chunks, step->gather, view);
        (*published)++;
        lag = *published - 1u - round;
        view = SPARK_TP_MESH_VIEW_HALF | (lag != 0u ? SPARK_TP_MESH_VIEW_LAG : 0u);
    }
    if (st == SPARK_GPU_SUCCESS) {
        st = SparkTpHwPfWork(c, step, round, view);
    }
    uint64_t late = SparkTpMeshPipelineLate(round, step->rounds);
    if (st == SPARK_GPU_SUCCESS && late != SPARK_TP_MESH_PIPELINE_NONE) {
        st = SparkTpHwPfPublish(c, step->local, step->total, late, step->chunks, step->gather, view);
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
    const uint64_t width = gather ? hb / sizeof(uint16_t) : SparkTpMeshPairFirstScatterWidth(hb);
    const uint64_t chunks = gather
        ? SparkTpMeshPipelineChunks(total, hb) : SparkTpMeshPairFirstScatterChunks(total, hb);
    const uint64_t rounds = chunks + (gather ? SPARK_TP_MESH_PAIR_FIRST_GATHER_EXTRA_ROUNDS : 2u);
    uint64_t published = 0u;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    if (SparkTpHwPfArgsValid(c, chunks, total, gather) == 0u) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    for (published = 0u; published < SPARK_TP_MESH_PIPELINE_LEAD && st == SPARK_GPU_SUCCESS; published++) {
        st = SparkTpHwPfPublish(c, local, total, published, chunks, gather, 0u);
    }
    SparkTpPfStep step = {local, out, total, width, chunks, rounds, gather};
    for (uint64_t round = 0u; round < rounds && st == SPARK_GPU_SUCCESS; round++) {
        st = SparkTpHwPfStepRound(c, &step, round, &published);
    }
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    return published == rounds ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_INVALID_VALUE;
}
static inline SparkGpuError SparkTpHwScatterChunk(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t seg,
    uint64_t beg,
    uint64_t cnt)
{
    const uint64_t s_elems = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    if (c->staging == 0 || cnt == 0u || cnt > s_elems || (cnt % 4u) != 0u) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    SparkWeightdMeshRoute r = {0};
    r.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    r.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_PEER;
    r.fields.slice_bytes = cnt * sizeof(uint16_t);
    SparkGpuError st = SparkTpMeshLaunchPublishGate(
        c->stream, c->req, c->ctrl, SPARK_TP_MESH_SHIP_GUARD, c->timeout_ns);
    if (st == SPARK_GPU_SUCCESS) {
        st = ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_scatter_stage, 1, SparkTpMeshCopyBlocks(cnt, c->degree), c->degree, 1u,
            SPARK_TP_MESH_THREADS, c->stream, SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank),
            SG_P((void *)c->entry), SG_P(c->ctrl), SG_P((uint16_t *)c->staging), SG_U64(s_elems),
            SG_P((const uint16_t *)local + beg), SG_U32(c->rank), SG_U64(seg), SG_U64(cnt), SG_U64(0ull),
            SG_U64(r.fields.slice_bytes), SG_U64(r.word));
    }
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    SparkTpCombineSpec s = {
        out, seg, beg, cnt, 1u, 0u, cnt, beg + cnt == seg ? 1u : 0u, 0u, UINT32_MAX, 0u, 0u, 0u, 0u, 0u
    };
    if (SparkTpMeshCombineFused(1u, cnt, cnt, c->degree) != 0u) {
        return SparkTpHwCombineSpec(c, &s);
    }
    st = SparkTpHwArrival(c);
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    return SparkTpHwDirect128(c, 1, SparkTpGrid3(SparkTpMeshDirectBlocks(cnt, 1u), 1u, 1u), &s);
}
static inline SparkGpuError SparkTpHwScatterRound(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t elems,
    uint32_t sroutes)
{
    const uint64_t seg = elems / c->degree;
    const uint64_t cap = SparkTpMeshScatterCapacity(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
    const uint64_t hb = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES;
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
        st = SparkTpHwScatterChunk(c, local, out, seg, beg, cnt);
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
        st = SparkTpHwPublish(c, local + beg * sizeof(uint16_t), bytes, 0u, bytes, r.word, mode, r.fields.peer_mask);
        if (st == SPARK_GPU_SUCCESS) {
            st = SparkTpHwArrival(c);
        }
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
static inline SparkGpuError SparkTpHwDirectRound(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t elems,
    uint32_t op,
    uint32_t sroutes)
{
    uint64_t loc_e = SparkTpMeshDirectLocalElements(elems, c->degree, op);
    uint64_t hb = SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES;
    if (op == SPARK_TP_MESH_OPERATION_ALL_GATHER && (sroutes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u) {
        return SparkTpMeshGatherPairFirst(elems, c->degree, c->slot_bytes, hb) != 0u
            ? SparkTpHwPfRound(c, local, out, loc_e, 1u)
            : SPARK_GPU_ERROR_INVALID_VALUE;
    }
    if (op == SPARK_TP_MESH_OPERATION_ALL_GATHER && (sroutes & SPARK_TP_MESH_ROUTES_PAIR) != 0u) {
        return SparkTpHwPairGather(c, local, out, loc_e);
    }
    if (SparkTpMeshDirectPipelined(elems, c->degree, op, c->slot_bytes) != 0u) {
        return SparkTpHwPipelineRound(
            c, local, out, loc_e, SPARK_TP_MESH_PIECE_PUBLISH_GATHER, SPARK_TP_MESH_PIECE_COMBINE_GATHER);
    }
    uint32_t rsag = SparkTpMeshDirectPhasesPerChunk(elems, c->degree, op, sroutes) == 2u ? 1u : 0u;
    uint32_t peer = rsag != 0u && (sroutes & SPARK_TP_MESH_ROUTES_PEER) != 0u ? 1u : 0u;
    uint64_t cap = peer != 0u
        ? SparkTpMeshDirectPeerCapacity(c->degree, SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES)
        : SparkTpMeshDirectCapacity(c->slot_bytes, op);
    SparkGpuError st = SPARK_GPU_SUCCESS;
    for (uint64_t beg = 0u, cnt = 0u; beg < loc_e && st == SPARK_GPU_SUCCESS; beg += cnt) {
        cnt = SparkTpMin64(loc_e - beg, cap);
        st = rsag != 0u
            ? SparkTpHwRsagChunk(c, local, out, loc_e, beg, cnt, peer, SPARK_TP_MESH_STAGE_ALL)
            : SparkTpHwDirectChunk(c, local, out, loc_e, beg, cnt, op, SPARK_TP_MESH_STAGE_ALL);
    }
    return st;
}
typedef struct SparkTpA2aStep {
    const uint8_t *local;
    void *out;
    void *scratch;
    uint64_t per_peer;
    uint64_t slice;
    SparkWeightdMeshRoute route;
} SparkTpA2aStep;
static inline SparkGpuError SparkTpHwA2aPeerChunk(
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
            SPARK_TP_MESH_THREADS, c->stream, SG_P(c->band), SG_U64(c->slot_bytes),
            SG_U64(c->slots_per_rank), SG_P((void *)c->entry), SG_P(c->ctrl), SG_P((uint16_t *)c->staging),
            SG_U64(a->slice), SG_P((const uint16_t *)a->local), SG_U32(c->rank), SG_U64(a->per_peer),
            SG_U64(beg), SG_U64(cnt), SG_U64(0ull), SG_U64(0ull));
    }
    if (st == SPARK_GPU_SUCCESS) {
        st = SparkTpHwPublishSingle(
            c, a->local, 0u, 0u, a->route.fields.slice_bytes, a->route.word, 1u, 1u, c->req,
            SPARK_TP_MESH_PUBLISH_ARRIVAL, a->route.fields.peer_mask, c->timeout_ns);
    }
    if (st == SPARK_GPU_SUCCESS) {
        st = SparkTpHwArrival(c);
    }
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_alltoall, 0, SparkTpMeshCopyBlocks(cnt, c->degree), c->degree, 1u,
        SPARK_TP_MESH_THREADS, c->stream, SG_P(c->band), SG_U64(c->slot_bytes),
        SG_U64(c->slots_per_rank), SG_P(c->ctrl), SG_U32(c->rank), SG_P((uint16_t *)a->out),
        SG_U64(a->per_peer), SG_U64(beg), SG_U64(cnt), SG_U64(0ull),
        SG_U32(beg + cnt == a->per_peer ? 1u : 0u));
}
static inline SparkGpuError SparkTpHwA2aPeer(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    uint64_t per_peer)
{
    uint64_t slice = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / sizeof(uint16_t);
    if (c->staging == 0 || slice * sizeof(uint16_t) > c->slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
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
        st = SparkTpHwA2aPeerChunk(c, &step, beg, cnt);
    }
    return st;
}
static inline SparkGpuError SparkTpHwA2aScatterChunk(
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
            SG_U32(0u), SG_P(c->req), SG_P(c->ctrl), SG_U64(0ull), SG_U64(0ull),
            SG_U64(0ull), SG_U32(0u), SG_U64(0ull));
    }
    if (st != SPARK_GPU_SUCCESS) {
        return st;
    }
    return ALLREDUCE_SKL2_LAUNCH(
        ALLREDUCESKL2_tp_hw_alltoall, 0, SparkTpMeshCopyBlocks(cnt, c->degree), c->degree, 1u,
        SPARK_TP_MESH_THREADS, c->stream, SG_P(c->band), SG_U64(c->slot_bytes),
        SG_U64(c->slots_per_rank), SG_P(c->ctrl), SG_U32(c->rank), SG_P((uint16_t *)a->out),
        SG_U64(a->per_peer), SG_U64(beg), SG_U64(cnt), SG_U64(a->slice),
        SG_U32(beg + cnt == a->per_peer ? 1u : 0u));
}
static inline SparkGpuError SparkTpHwAllToAllRound(
    const SparkTpHwCtx *c,
    const uint8_t *local,
    void *out,
    void *scratch,
    uint64_t per_peer,
    uint32_t peer)
{
    if (peer != 0u) {
        return SparkTpHwA2aPeer(c, local, out, per_peer);
    }
    uint64_t slice = SparkTpMeshAllToAllSliceElements(c->slot_bytes, c->degree);
    if (slice == 0u || slice * sizeof(uint16_t) >= (1u << 24u)) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    SparkTpA2aStep step = {local, out, scratch, per_peer, slice, {0}};
    step.route.fields.peer_mask = SparkTpPeerMask(c->degree, c->rank);
    step.route.fields.slice_bytes = slice * sizeof(uint16_t);
    step.route.fields.mode = SPARK_WEIGHTD_MESH_ROUTE_SCATTER;
    SparkGpuError st = SPARK_GPU_SUCCESS;
    for (uint64_t beg = 0u, cnt = 0u; beg < per_peer && st == SPARK_GPU_SUCCESS; beg += cnt) {
        cnt = SparkTpMin64(per_peer - beg, slice);
        st = SparkTpHwA2aScatterChunk(c, &step, beg, cnt);
    }
    return st;
}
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
static inline SparkGpuError SparkTpHwTreeStep(
    const SparkTpHwCtx *c,
    const SparkTpTreeSpec *t,
    uint64_t cnt,
    uint32_t phase)
{
    uint32_t rt = SparkTpMeshTreeRoute(c->rank, c->degree, phase);
    uint32_t send = rt >> 16u;
    uint32_t recv = rt & 0xffffu;
    if (send != 0u) {
        SparkGpuError st = SparkTpHwWaitGate(c, SPARK_WEIGHTD_MESH_WAIT_SHIPPED, 0u, 0u);
        if (st != SPARK_GPU_SUCCESS) {
            return st;
        }
        uint64_t bytes = cnt * t->width;
        return SparkTpHwPublishSingle(
            c, t->scratch, bytes, 0u, bytes, 1ull << (send - 1u), phase + 1u, 0u, 0, 0u, 0u, 0u);
    }
    if (recv != 0u) {
        SparkGpuError st = SparkTpHwWaitGate(c, SPARK_WEIGHTD_MESH_WAIT_PEERS, 1ull << (recv - 1u), phase + 1u);
        if (st != SPARK_GPU_SUCCESS) {
            return st;
        }
        return ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_hw_tree_phase, 0, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
            SG_U32(1u), SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank),
            SG_P(c->ctrl), SG_P(t->scratch), SG_P(0), SG_U64(0ull), SG_U64(0ull),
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
    for (uint32_t phase = 0u; phase < 2u * t->levels && st == SPARK_GPU_SUCCESS; phase++) {
        st = SparkTpHwTreeStep(c, t, cnt, phase);
    }
    return st;
}
static inline SparkGpuError SparkTpHwTreeRound(const SparkTpHwCtx *c, const SparkTpTreeSpec *t)
{
    for (uint64_t beg = 0u; beg < t->elements; beg += t->cap) {
        uint64_t cnt = SparkTpMin64(t->elements - beg, t->cap);
        SparkGpuError st = ALLREDUCE_SKL2_LAUNCH(
            ALLREDUCESKL2_tp_hw_tree_phase, 0, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
            SG_U32(0u), SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank),
            SG_P(c->ctrl), SG_P(t->scratch), SG_P(t->local), SG_U64(t->per_rank), SG_U64(beg),
            SG_U64(cnt), SG_U32(t->operation), SG_U32(c->rank), SG_U32(2u * t->levels), SG_U32(0u));
        if (st == SPARK_GPU_SUCCESS) {
            st = SparkTpHwTreePhases(c, t, cnt);
        }
        if (st == SPARK_GPU_SUCCESS) {
            st = ALLREDUCE_SKL2_LAUNCH(
                ALLREDUCESKL2_tp_hw_tree_phase, 0, 1u, 1u, 1u, SPARK_TP_MESH_THREADS, c->stream,
                SG_U32(2u), SG_P(c->band), SG_U64(c->slot_bytes), SG_U64(c->slots_per_rank),
                SG_P(c->ctrl), SG_P(t->scratch), SG_P(t->output), SG_U64(0ull), SG_U64(beg),
                SG_U64(cnt), SG_U32(t->operation), SG_U32(2u * t->levels),
                SG_U32(beg + cnt == t->elements ? 1u : 0u), SG_U32(0u));
        }
        if (st != SPARK_GPU_SUCCESS) {
            return st;
        }
    }
    return SPARK_GPU_SUCCESS;
}
