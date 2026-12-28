#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_pack_window.h"

uint64_t SparkPackWindowRegionBytes(
    uint32_t ranks,
    uint32_t dense_buffers,
    uint64_t dense_capacity,
    uint32_t expert_slots,
    uint64_t expert_capacity)
{
    const uint64_t dc = (uint64_t)dense_buffers * ranks;
    const uint64_t ec = (uint64_t)expert_slots + 2u * SPARK_PACK_WINDOW_STAGES;
    if (dense_capacity && dc > UINT64_MAX / dense_capacity)
        return UINT64_MAX;
    if (expert_capacity && ec > (UINT64_MAX - dc * dense_capacity) / expert_capacity)
        return UINT64_MAX;
    return dc * dense_capacity + ec * expert_capacity;
}

static uint32_t SparkPackExpertConfigValid(const SparkPackWindowConfig *c)
{
    if (!c->expert_slots)
        return !c->expert_capacity;
    if (c->expert_slots < 2u || c->expert_slots > SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS)
        return 0u;
    if (!c->expert_capacity || (c->expert_capacity & 1u))
        return 0u;
    return c->read_partner != 0;
}

static uint32_t SparkPackConfigValid(const SparkPackWindowConfig *c)
{
    if (!c || !c->stream || !c->region)
        return 0u;
    if (c->ranks < 2u || c->rank >= c->ranks)
        return 0u;
    if (!c->dense_buffers || c->dense_buffers > SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS)
        return 0u;
    if (!c->dense_capacity || !c->read_own || !SparkPackExpertConfigValid(c))
        return 0u;
    const uint64_t req = SparkPackWindowRegionBytes(
        c->ranks, c->dense_buffers, c->dense_capacity, c->expert_slots, c->expert_capacity);
    return req != UINT64_MAX && c->region_bytes >= req;
}

SparkStatus SparkPackWindowInitialize(SparkPackWindow *w, const SparkPackWindowConfig *c)
{
    uint64_t cur = 0u, cap;
    if (!w || !SparkPackConfigValid(c))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(w, 0, sizeof(*w));
    w->config = *c;
    cap = c->expert_capacity;
    for (uint32_t buf = 0u; buf < c->dense_buffers; buf++) {
        w->dense_base[buf] = cur;
        cur += (uint64_t)c->ranks * c->dense_capacity;
    }
    for (uint32_t sl = 0u; sl < c->expert_slots; sl++) {
        w->expert_slot[sl] = cur;
        cur += cap;
    }
    for (uint32_t st = 0u; st < SPARK_PACK_WINDOW_STAGES; st++) {
        w->stage_own[st] = cur;
        cur += cap;
        w->stage_partner[st] = cur;
        cur += cap;
    }
    w->own_staging = w->stage_own[0];
    w->partner_staging = w->stage_partner[0];
    return SPARK_STATUS_OK;
}

void SparkPackWindowMarkStage(SparkPackWindow *w, uint32_t stage, uint64_t layer_offset)
{
    if (!w || stage >= SPARK_PACK_WINDOW_STAGES || layer_offset == UINT64_MAX)
        return;
    atomic_store_explicit(&w->stage_cookie[stage], layer_offset + 1u, memory_order_release);
}

void SparkPackWindowClearStage(SparkPackWindow *w, uint32_t stage)
{
    if (!w || stage >= SPARK_PACK_WINDOW_STAGES)
        return;
    atomic_store_explicit(&w->stage_cookie[stage], 0u, memory_order_release);
    if (atomic_load_explicit(&w->active_stage, memory_order_acquire) == stage)
        atomic_store_explicit(&w->staged, 0u, memory_order_release);
}

static uint32_t SparkPackSyncStage(SparkPackWindow *w, uint32_t stage, uint64_t off)
{
    const uint64_t want = off != UINT64_MAX ? off + 1u : 0u;
    uint64_t got = atomic_load_explicit(&w->stage_cookie[stage], memory_order_acquire);
    if (want && got == want) {
        w->staged_layer_offset = off;
        atomic_store_explicit(&w->staged, 1u, memory_order_release);
        return 1u;
    }
    if (got)
        atomic_compare_exchange_strong_explicit(
            &w->stage_cookie[stage], &got, 0u, memory_order_acq_rel, memory_order_relaxed);
    atomic_store_explicit(&w->staged, 0u, memory_order_release);
    return 0u;
}

void SparkPackWindowUseStage(SparkPackWindow *w, const SparkPackWindowLayer *layer, uint32_t stage)
{
    if (!w || !layer || stage >= SPARK_PACK_WINDOW_STAGES)
        return;
    atomic_store_explicit(&w->active_stage, stage, memory_order_release);
    w->own_staging = w->stage_own[stage];
    w->partner_staging = w->stage_partner[stage];
    SparkPackSyncStage(w, stage, layer->experts.offset);
}

uint64_t SparkPackWindowDenseBytes(const SparkPackWindowLayer *layer)
{
    uint64_t bytes = 0u;
    if (!layer)
        return 0u;
    for (uint32_t r = 0u; r < layer->dense_count && r < SPARK_PACK_WINDOW_MAX_DENSE_RANGES; r++) {
        const uint64_t b = layer->dense[r].bytes;
        if (b > UINT64_MAX - bytes)
            return UINT64_MAX;
        bytes += b;
    }
    return bytes;
}

static uint32_t SparkPackDenseArgsValid(
    const SparkPackWindow *w, const SparkPackWindowLayer *l, uint32_t buf, uint64_t bytes)
{
    if (!w || !l || buf >= w->config.dense_buffers)
        return 0u;
    if (!l->dense_count || l->dense_count > SPARK_PACK_WINDOW_MAX_DENSE_RANGES)
        return 0u;
    return bytes && bytes != UINT64_MAX && bytes <= w->config.dense_capacity;
}

SparkStatus SparkPackWindowDense(
    SparkPackWindow *w,
    const SparkPackWindowLayer *l,
    uint32_t buf,
    uint32_t tag,
    uint8_t **rank_base)
{
    const uint64_t bytes = SparkPackWindowDenseBytes(l);
    if (!rank_base || !SparkPackDenseArgsValid(w, l, buf, bytes))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    const SparkPackWindowConfig *c = &w->config;
    const uint64_t base = w->dense_base[buf], own = base + (uint64_t)c->rank * bytes;
    uint64_t placed = 0u;
    SparkStatus st;
    for (uint32_t r = 0u; r < l->dense_count; r++) {
        const SparkPackWindowRange rg = l->dense[r];
        st = c->read_own(c->own_context, rg.offset, rg.bytes, c->region + own + placed);
        if (st != SPARK_STATUS_OK)
            SPARK_RETURN(st);
        placed += rg.bytes;
    }
    st = SparkWeightStreamBroadcast(c->stream, own, bytes, base, tag);
    if (st != SPARK_STATUS_OK)
        SPARK_RETURN(st);
    for (uint32_t r = 0u; r < c->ranks; r++)
        rank_base[r] = c->region + base + (uint64_t)r * bytes;
    return SPARK_STATUS_OK;
}

static uint32_t SparkPackExpertArgsValid(
    const SparkPackWindow *w, const SparkPackWindowLayer *l, uint32_t slot)
{
    if (!w || !l || slot >= w->config.expert_slots)
        return 0u;
    const SparkPackWindowRange ex = l->experts;
    if (!ex.bytes || (ex.bytes & 1u) || ex.bytes > w->config.expert_capacity)
        return 0u;
    return ex.offset <= UINT64_MAX - ex.bytes;
}

static SparkStatus SparkPackStageExperts(SparkPackWindow *w, const SparkPackWindowLayer *l)
{
    const SparkPackWindowConfig *c = &w->config;
    const uint32_t stage = atomic_load_explicit(&w->active_stage, memory_order_acquire);
    const uint64_t off = l->experts.offset, half = l->experts.bytes >> 1u;
    if (SparkPackSyncStage(w, stage, off))
        return SPARK_STATUS_OK;
    SparkStatus st = c->read_own(c->own_context, off, half, c->region + w->own_staging);
    if (st == SPARK_STATUS_OK)
        st = c->read_partner(c->partner_context, off + half, half, c->region + w->partner_staging + half);
    if (st != SPARK_STATUS_OK) {
        SparkPackWindowClearStage(w, stage);
        SPARK_RETURN(st);
    }
    SparkPackWindowMarkStage(w, stage, off);
    w->staged_layer_offset = off;
    atomic_store_explicit(&w->staged, 1u, memory_order_release);
    return SPARK_STATUS_OK;
}

SparkStatus SparkPackWindowStep(
    SparkPackWindow *w,
    const SparkPackExpertStep *a,
    uint32_t *source,
    const uint8_t **block)
{
    if (!a || !source || !block || !SparkPackExpertArgsValid(w, a->layer, a->slot))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkStatus st = SparkPackStageExperts(w, a->layer);
    if (st != SPARK_STATUS_OK)
        SPARK_RETURN(st);
    const SparkPackWindowConfig *c = &w->config;
    SparkWeightStreamBlock got;
    st = SparkWeightStreamRotate(
        c->stream, a->step, w->own_staging, w->partner_staging,
        a->layer->experts.bytes, w->expert_slot[a->slot], w->partner_staging, a->tag, &got);
    if (st != SPARK_STATUS_OK)
        SPARK_RETURN(st);
    w->last_rotation = got;
    *source = got.source;
    *block = got.source == c->rank ? 0 : c->region + got.half_offset[0];
    return SPARK_STATUS_OK;
}
