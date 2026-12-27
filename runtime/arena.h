#ifndef SPARKPIPE_RUNTIME_ARENA_H
#define SPARKPIPE_RUNTIME_ARENA_H

#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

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

static inline uint64_t SparkArenaRoundSlotBytes(uint32_t slot_bytes)
{
    return ((uint64_t)slot_bytes + 15u) & ~15ULL;
}

static inline uint64_t SparkArenaAlignBytes(uint64_t v, uint64_t a)
{
    if (!a || (a & (a - 1u)) || v > UINT64_MAX - (a - 1u))
        return UINT64_MAX;
    return (v + a - 1u) & ~(a - 1u);
}

static inline int32_t SparkArenaAddRegionBytes(uint64_t *tot, uint64_t n, uint64_t elem)
{
    if (!tot || !elem || n > (UINT64_MAX - *tot) / elem)
        return -1;
    *tot += n * elem;
    return 0;
}

static inline int32_t SparkArenaMeasureLayout(
    const SparkArenaClassDescriptor *d, uint32_t n, uint64_t *gen_off, uint64_t *tot_out)
{
    uint64_t sb = 0, lb = 0, gb = 0, prev = 0;
    for (uint32_t i = 0u; i < n; ++i) {
        uint64_t b = SparkArenaRoundSlotBytes(d[i].slot_bytes);
        uint64_t c = d[i].slot_count;
        if (!d[i].slot_bytes || !c)
            return -30902;
        if (i && b <= prev)
            return -30903;
        if (b > UINT32_MAX || SparkArenaAddRegionBytes(&sb, c, b)
            || SparkArenaAddRegionBytes(&lb, c, 4u) || SparkArenaAddRegionBytes(&gb, c, 8u))
            return -30904;
        prev = b;
    }
    if (sb > UINT64_MAX - lb)
        return -30904;
    uint64_t go = SparkArenaAlignBytes(sb + lb, 8u);
    if (go == UINT64_MAX || gb > UINT64_MAX - go)
        return -30904;
    *gen_off = go;
    *tot_out = go + gb;
    return 0;
}

static inline int32_t SparkArenaBindRegions(
    SparkArena *a, const SparkArenaClassDescriptor *d, uint32_t n, uint64_t gen_off)
{
    uint64_t off = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        a->classes[i].slots = a->backing + off;
        off += d[i].slot_count * SparkArenaRoundSlotBytes(d[i].slot_bytes);
    }
    for (uint32_t i = 0u; i < n; ++i) {
        a->classes[i].links = (uint32_t *)(void *)(a->backing + off);
        off += d[i].slot_count * 4ULL;
    }
    off = SparkArenaAlignBytes(off, 8u);
    if (off != gen_off)
        return -30911;
    for (uint32_t i = 0u; i < n; ++i) {
        SparkArenaClass *c = &a->classes[i];
        uint32_t cnt = d[i].slot_count;
        c->slot_generations = (uint64_t *)(void *)(a->backing + off);
        off += cnt * 8ULL;
        c->slot_bytes = (uint32_t)SparkArenaRoundSlotBytes(d[i].slot_bytes);
        c->slot_count = c->free_count = cnt;
        c->free_head = 0u;
        c->generation = 0u;
        for (uint32_t s = 0u; s < cnt; ++s) {
            c->links[s] = s + 1u;
            c->slot_generations[s] = 0u;
        }
        c->links[cnt - 1u] = SPARK_ARENA_NO_SLOT;
    }
    return off == a->backing_bytes ? 0 : -30911;
}

static inline int32_t SparkArenaInitialize(
    SparkArena *a, const SparkArenaClassDescriptor *d, uint32_t n)
{
    uint64_t go = 0, tot = 0;
    if (!a || !d || !n || n > SPARK_ARENA_MAX_CLASS_COUNT)
        return -30901;
    memset(a, 0, sizeof(*a));
    int32_t st = SparkArenaMeasureLayout(d, n, &go, &tot);
    if (st)
        return st;
    if (tot > SIZE_MAX)
        return -30910;
    void *m = mmap(0, tot, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED)
        return -30905;
    a->backing = m;
    a->backing_bytes = tot;
    a->class_count = n;
    st = SparkArenaBindRegions(a, d, n, go);
    if (st) {
        munmap(a->backing, tot);
        memset(a, 0, sizeof(*a));
    }
    return st;
}

static inline void SparkArenaDestroy(SparkArena *a)
{
    if (!a)
        return;
    if (a->backing && a->backing_bytes)
        munmap(a->backing, a->backing_bytes);
    memset(a, 0, sizeof(*a));
}

static inline int32_t SparkArenaAcquire(SparkArena *a, uint32_t bytes, SparkArenaAllocation *out)
{
    if (!a || !bytes || !out)
        return -30912;
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0u; i < a->class_count; ++i) {
        SparkArenaClass *c = &a->classes[i];
        if (bytes > c->slot_bytes)
            continue;
        if (!c->free_count)
            return -30913;
        uint32_t s = c->free_head;
        if (s >= c->slot_count)
            return -30914;
        if (c->slot_generations[s] == UINT64_MAX)
            return -30918;
        c->free_head = c->links[s];
        c->links[s] = SPARK_ARENA_IN_USE;
        c->free_count--;
        if (c->generation != UINT64_MAX)
            c->generation++;
        out->pointer = c->slots + (uint64_t)s * c->slot_bytes;
        out->class_index = i;
        out->slot_index = s;
        out->generation = ++c->slot_generations[s];
        out->usable_bytes = c->slot_bytes;
        return 0;
    }
    return -30915;
}

static inline int32_t SparkArenaRelease(SparkArena *a, const SparkArenaAllocation *al)
{
    if (!a || !al || !al->pointer)
        return -30906;
    if (al->class_index >= a->class_count)
        return -30909;
    SparkArenaClass *c = &a->classes[al->class_index];
    uint32_t s = al->slot_index;
    if (s >= c->slot_count)
        return -30909;
    if ((uint8_t *)al->pointer != c->slots + (uint64_t)s * c->slot_bytes)
        return -30907;
    if (al->usable_bytes != c->slot_bytes)
        return -30916;
    if (c->links[s] != SPARK_ARENA_IN_USE)
        return -30908;
    if (!al->generation || c->slot_generations[s] != al->generation)
        return -30917;
    c->links[s] = c->free_head;
    c->free_head = s;
    c->free_count++;
    return 0;
}

static inline uint64_t SparkArenaReservedBytes(const SparkArena *a)
{
    return a ? a->backing_bytes : 0u;
}

static inline uint64_t SparkArenaClassGeneration(const SparkArena *a, uint32_t i)
{
    return (a && i < a->class_count) ? a->classes[i].generation : 0u;
}

#endif
