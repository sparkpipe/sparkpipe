#ifndef SPARKPIPE_RUNTIME_ARENA_H
#define SPARKPIPE_RUNTIME_ARENA_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SPARK_ARENA_MAX_CLASS_COUNT 8u
#define SPARK_ARENA_ALIGNMENT 16u
#define SPARK_ARENA_NO_SLOT 0xffffffffu
#define SPARK_ARENA_IN_USE 0xfffffffeu

typedef struct SparkArenaClassDescriptor {
    uint32_t slot_bytes;
    uint32_t slot_count;
} SparkArenaClassDescriptor;

typedef struct SparkArenaAllocation {
    void *pointer;
    uint64_t generation;
    uint32_t class_index;
    uint32_t slot_index;
    uint32_t usable_bytes;
    uint32_t reserved0;
} SparkArenaAllocation;

typedef struct SparkArenaClass {
    uint8_t *slots;
    uint32_t *links;
    uint64_t *slot_generations;
    uint32_t slot_bytes;
    uint32_t slot_count;
    uint32_t free_head;
    uint32_t free_count;
    uint64_t generation;
} SparkArenaClass;

typedef struct SparkArena {
    uint8_t *backing;
    uint64_t backing_bytes;
    SparkArenaClass classes[SPARK_ARENA_MAX_CLASS_COUNT];
    uint32_t class_count;
    uint32_t reserved0;
} SparkArena;

static inline uint64_t SparkArenaRoundSlotBytes(uint32_t bytes)
{
    return ((uint64_t)bytes + 15u) & ~15ull;
}

static inline uint64_t SparkArenaAlignBytes(uint64_t val, uint64_t align)
{
    if (!align || (align & (align - 1u)) || val > UINT64_MAX - (align - 1u))
        return UINT64_MAX;
    return (val + align - 1u) & ~(align - 1u);
}

static inline int32_t SparkArenaAddRegionBytes(uint64_t *tot, uint64_t cnt, uint64_t elem)
{
    if (!tot || !elem || cnt > (UINT64_MAX - *tot) / elem)
        return -1;
    *tot += cnt * elem;
    return 0;
}

static inline int32_t SparkArenaMeasureLayout(
    const SparkArenaClassDescriptor *desc, uint32_t count, uint64_t *gen_out, uint64_t *tot_out)
{
    uint64_t sreg = 0u, lreg = 0u, greg = 0u, prev = 0u, goff;
    for (uint32_t i = 0u; i < count; ++i) {
        uint64_t sb = SparkArenaRoundSlotBytes(desc[i].slot_bytes), sc = desc[i].slot_count;
        if (!desc[i].slot_bytes || !sc)
            return -30902;
        if (i && sb <= prev)
            return -30903;
        if (sb > UINT32_MAX || SparkArenaAddRegionBytes(&sreg, sc, sb) ||
            SparkArenaAddRegionBytes(&lreg, sc, 4u) || SparkArenaAddRegionBytes(&greg, sc, 8u))
            return -30904;
        prev = sb;
    }
    if (sreg > UINT64_MAX - lreg)
        return -30904;
    goff = SparkArenaAlignBytes(sreg + lreg, 8u);
    if (goff == UINT64_MAX || greg > UINT64_MAX - goff)
        return -30904;
    *gen_out = goff;
    *tot_out = goff + greg;
    return 0;
}

static inline int32_t SparkArenaBindRegions(
    SparkArena *a, const SparkArenaClassDescriptor *desc, uint32_t count, uint64_t gen_off)
{
    uint64_t off = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        a->classes[i].slots = a->backing + off;
        off += desc[i].slot_count * SparkArenaRoundSlotBytes(desc[i].slot_bytes);
    }
    for (uint32_t i = 0u; i < count; ++i) {
        a->classes[i].links = (void *)(a->backing + off);
        off += (uint64_t)desc[i].slot_count * 4u;
    }
    off = SparkArenaAlignBytes(off, 8u);
    if (off != gen_off)
        return -30911;
    for (uint32_t i = 0u; i < count; ++i) {
        SparkArenaClass *cls = &a->classes[i];
        uint32_t sc = desc[i].slot_count;
        cls->slot_generations = (void *)(a->backing + off);
        off += (uint64_t)sc * 8u;
        cls->slot_bytes = (uint32_t)SparkArenaRoundSlotBytes(desc[i].slot_bytes);
        cls->slot_count = sc;
        cls->free_head = 0u;
        cls->free_count = sc;
        cls->generation = 0u;
        for (uint32_t s = 0u; s < sc; ++s) {
            cls->links[s] = s + 1u;
            cls->slot_generations[s] = 0u;
        }
        cls->links[sc - 1u] = SPARK_ARENA_NO_SLOT;
    }
    return off == a->backing_bytes ? 0 : -30911;
}

static inline int32_t spark_arena_init_backing(SparkArena *a, uint64_t tot)
{
    uint64_t aligned = SparkArenaAlignBytes(tot, SPARK_ARENA_ALIGNMENT);
    if (!tot || aligned == UINT64_MAX || aligned > SIZE_MAX)
        return -30910;
    a->backing = aligned_alloc(SPARK_ARENA_ALIGNMENT, (size_t)aligned);
    return a->backing ? 0 : -30905;
}

static inline void spark_arena_destroy_backing(SparkArena *a)
{
    free(a->backing);
    memset(a, 0, sizeof(*a));
}

static inline int32_t SparkArenaInitialize(
    SparkArena *a, const SparkArenaClassDescriptor *desc, uint32_t count)
{
    uint64_t gen_off = 0u, tot = 0u;
    int32_t st;
    if (!a || !desc || !count || count > SPARK_ARENA_MAX_CLASS_COUNT)
        return -30901;
    memset(a, 0, sizeof(*a));
    st = SparkArenaMeasureLayout(desc, count, &gen_off, &tot);
    if (st)
        return st;
    st = spark_arena_init_backing(a, tot);
    if (st)
        return st;
    a->backing_bytes = tot;
    a->class_count = count;
    st = SparkArenaBindRegions(a, desc, count, gen_off);
    if (st)
        spark_arena_destroy_backing(a);
    return st;
}

static inline void SparkArenaDestroy(SparkArena *a)
{
    if (a)
        spark_arena_destroy_backing(a);
}

static inline int32_t SparkArenaAcquire(SparkArena *a, uint32_t bytes, SparkArenaAllocation *out)
{
    uint32_t fit = 0u;
    if (!a || !bytes || !out)
        return -30912;
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0u; i < a->class_count; ++i) {
        SparkArenaClass *cls = &a->classes[i];
        uint32_t slot;
        if (bytes > cls->slot_bytes)
            continue;
        fit = 1u;
        if (!cls->free_count)
            continue;
        slot = cls->free_head;
        if (slot >= cls->slot_count)
            return -30914;
        if (cls->slot_generations[slot] == UINT64_MAX)
            return -30918;
        cls->free_head = cls->links[slot];
        cls->links[slot] = SPARK_ARENA_IN_USE;
        cls->free_count -= 1u;
        if (cls->generation != UINT64_MAX)
            cls->generation += 1u;
        out->generation = ++cls->slot_generations[slot];
        out->pointer = cls->slots + (uint64_t)slot * cls->slot_bytes;
        out->class_index = i;
        out->slot_index = slot;
        out->usable_bytes = cls->slot_bytes;
        return 0;
    }
    return fit ? -30913 : -30915;
}

static inline int32_t SparkArenaRelease(SparkArena *a, const SparkArenaAllocation *al)
{
    SparkArenaClass *cls;
    if (!a || !al || !al->pointer)
        return -30906;
    if (al->class_index >= a->class_count)
        return -30909;
    cls = &a->classes[al->class_index];
    if (al->slot_index >= cls->slot_count)
        return -30909;
    if (al->pointer != cls->slots + (uint64_t)al->slot_index * cls->slot_bytes)
        return -30907;
    if (al->usable_bytes != cls->slot_bytes)
        return -30916;
    if (cls->links[al->slot_index] != SPARK_ARENA_IN_USE)
        return -30908;
    if (!al->generation || cls->slot_generations[al->slot_index] != al->generation)
        return -30917;
    cls->links[al->slot_index] = cls->free_head;
    cls->free_head = al->slot_index;
    cls->free_count += 1u;
    return 0;
}

static inline uint64_t SparkArenaReservedBytes(const SparkArena *a)
{
    return a ? a->backing_bytes : 0u;
}

static inline uint64_t SparkArenaClassGeneration(const SparkArena *a, uint32_t idx)
{
    return (!a || idx >= a->class_count) ? 0u : a->classes[idx].generation;
}

#endif
