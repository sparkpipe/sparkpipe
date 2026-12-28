#ifndef SPARKPIPE_PREFIX_CACHE_RING_H
#define SPARKPIPE_PREFIX_CACHE_RING_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <string.h>
#include <time.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_prefix_cache.h"
#include "sparkpipe/spark_sha256.h"

typedef struct SparkPrefixDigestSrc {
    const uint32_t *token_ids;
    uint32_t token_count;
    uint32_t ready;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
} SparkPrefixDigestSrc;

typedef struct SparkPrefixEntryKey {
    uint64_t parent_hash;
    uint32_t first_token_index;
    uint32_t token_count;
    uint64_t block_hash;
    uint64_t content_hash;
} SparkPrefixEntryKey;

typedef struct SparkPrefixInstallSpec {
    SparkPrefixEntryKey key;
    const uint8_t *content_digest;
    uint64_t operation_epoch;
    uint32_t entry_flags;
    uint32_t reserved_pad;
} SparkPrefixInstallSpec;

static inline uint32_t pfx_min_word(uint32_t left, uint32_t right)
{
    return left < right ? left : right;
}

static inline uint32_t pfx_ceil_div(uint32_t num, uint32_t den)
{
    return (uint32_t)(((uint64_t)num + (uint64_t)den - 1ull) / (uint64_t)den);
}

static inline uint32_t pfx_max_reusable(const SparkPrefixCache *cache, uint32_t token_count)
{
    if (cache == 0 || token_count <= 1u)
        return 0u;
    return token_count - 1u;
}

static inline uint64_t pfx_mix_wide(uint64_t hash_val, uint64_t val)
{
    hash_val ^= val;
    hash_val *= 1099511628211ull;
    hash_val ^= hash_val >> 32u;
    return hash_val;
}

static inline uint32_t pfx_bucket_idx(uint64_t hash_val, uint32_t bucket_count)
{
    hash_val ^= hash_val >> 33u;
    hash_val *= UINT64_C(0xff51afd7ed558ccd);
    hash_val ^= hash_val >> 33u;
    return (uint32_t)(hash_val % bucket_count);
}

static inline uint32_t pfx_entry_bucket(
    const SparkPrefixCache *cache, const SparkPrefixEntryKey *key)
{
    uint64_t h = pfx_mix_wide(key->parent_hash, key->block_hash);
    h = pfx_mix_wide(h, key->content_hash);
    h = pfx_mix_wide(h, ((uint64_t)key->first_token_index << 32u) | key->token_count);
    return pfx_bucket_idx(h, cache->entry_hash_bucket_count);
}

static inline uint32_t pfx_bind_lookup_bucket(
    const SparkPrefixCache *cache, uint64_t seq_id, uint32_t first_tok)
{
    return pfx_bucket_idx(pfx_mix_wide(seq_id, first_tok), cache->binding_hash_bucket_count);
}

static inline uint32_t pfx_bind_seq_bucket(const SparkPrefixCache *cache, uint64_t seq_id)
{
    return pfx_bucket_idx(seq_id, cache->binding_hash_bucket_count);
}

static inline uint64_t pfx_hash_content(const uint32_t *token_ids, uint32_t token_count)
{
    uint64_t h = 7809847782465536322ull;
    for (uint32_t i = 0u; i < token_count; ++i) {
        uint64_t mixed = ((uint64_t)token_ids[i] << 1u) ^ (uint64_t)(i + 0x9e3779b9u);
        h = pfx_mix_wide(h, mixed);
    }
    return pfx_mix_wide(h, token_count);
}

static inline void pfx_init_entry(SparkPrefixCacheEntry *entry)
{
    memset(entry, 0, sizeof(*entry));
    entry->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    entry->descriptor_bytes = SPARK_PREFIX_CACHE_ENTRY_DESCRIPTOR_BYTES;
    entry->logical_block_index = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    entry->hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
}

static inline void pfx_init_binding(SparkPrefixCacheSequenceBinding *binding)
{
    memset(binding, 0, sizeof(*binding));
    binding->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    binding->descriptor_bytes = SPARK_PREFIX_CACHE_BINDING_DESCRIPTOR_BYTES;
    binding->entry_index = SPARK_PREFIX_CACHE_NO_ENTRY;
    binding->logical_block_index = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    binding->lookup_hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    binding->sequence_hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
}

static inline uint32_t pfx_hash_tables_valid(
    uint32_t entry_buckets, const void *entry_heads,
    uint32_t bind_buckets, const void *lookup_heads, const void *seq_heads)
{
    if ((entry_buckets != 0u) != (entry_heads != 0))
        return 0u;
    if ((bind_buckets != 0u) != (lookup_heads != 0))
        return 0u;
    return (bind_buckets != 0u) == (seq_heads != 0) ? 1u : 0u;
}

#define PFX_LAYOUT_FIELDS_VALID(obj) \
    (((obj)->block_token_count != 0u && \
      (obj)->block_token_count <= SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS && \
      (obj)->entry_count != 0u && (obj)->logical_block_count != 0u && \
      (obj)->sequence_binding_count != 0u && \
      (obj)->entries != 0 && (obj)->sequence_bindings != 0) \
        ? pfx_hash_tables_valid((obj)->entry_hash_bucket_count, (obj)->entry_hash_bucket_heads, \
            (obj)->binding_hash_bucket_count, (obj)->binding_lookup_hash_bucket_heads, \
            (obj)->binding_sequence_hash_bucket_heads) \
        : 0u)

static inline uint32_t pfx_config_layout_valid(const SparkPrefixCacheConfiguration *cfg)
{
    return PFX_LAYOUT_FIELDS_VALID(cfg);
}

static inline uint32_t pfx_cache_layout_valid(const SparkPrefixCache *cache)
{
    return PFX_LAYOUT_FIELDS_VALID(cache);
}

static inline SparkStatus pfx_validate(const SparkPrefixCache *cache)
{
    if (cache == 0 || cache->abi_version != SPARK_PREFIX_CACHE_ABI_VERSION ||
        cache->descriptor_bytes != SPARK_PREFIX_CACHE_DESCRIPTOR_BYTES)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!pfx_cache_layout_valid(cache))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SPARK_STATUS_OK;
}

static inline uint32_t pfx_arena_block_backed(const SparkPrefixCache *cache, uint32_t logical_idx)
{
    const SparkKvCacheArena *arena = cache->kv_cache_arena;
    uint32_t mask = SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT | SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
    if (arena == 0)
        return 1u;
    if (logical_idx >= arena->logical_block_count || arena->blocks == 0)
        return 0u;
    return (arena->blocks[logical_idx].flags & mask) != 0u ? 1u : 0u;
}

static inline uint32_t pfx_entry_reusable(const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry)
{
    uint32_t want = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE;
    uint32_t mask = want | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if (cache == 0 || entry == 0 || (entry->flags & mask) != want)
        return 0u;
    if (entry->token_count == 0u || entry->token_count > cache->block_token_count)
        return 0u;
    return pfx_arena_block_backed(cache, entry->logical_block_index);
}

static inline uint32_t pfx_entry_committed(const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry)
{
    uint32_t stale_want = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE;
    uint32_t stale_mask = stale_want | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if (pfx_entry_reusable(cache, entry) != 0u)
        return 1u;
    return entry != 0 && (entry->flags & stale_mask) == stale_want ? 1u : 0u;
}

static inline uint32_t pfx_entry_index(const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry)
{
    if (cache == 0 || entry == 0 || entry < cache->entries)
        return SPARK_PREFIX_CACHE_NO_ENTRY;
    if (entry >= cache->entries + cache->entry_count)
        return SPARK_PREFIX_CACHE_NO_ENTRY;
    return (uint32_t)(entry - cache->entries);
}

static inline void pfx_digest_block(
    const uint32_t *token_ids, uint32_t token_count, uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
    SparkSha256Context ctx;
    SparkSha256Initialize(&ctx);
    SparkSha256Update(&ctx, token_ids, (size_t)token_count * sizeof(uint32_t));
    SparkSha256Finalize(&ctx, digest);
}

static inline void pfx_digest_from_tokens(
    SparkPrefixDigestSrc *src, const uint32_t *token_ids, uint32_t token_count)
{
    src->token_ids = token_ids;
    src->token_count = token_count;
    src->ready = 0u;
}

static inline void pfx_digest_from_val(
    SparkPrefixDigestSrc *src, const uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
    src->token_ids = 0;
    src->token_count = 0u;
    memcpy(src->digest, digest, SPARK_SHA256_DIGEST_BYTES);
    src->ready = 1u;
}

static inline const uint8_t *pfx_digest_val(SparkPrefixDigestSrc *src)
{
    if (src->ready == 0u) {
        pfx_digest_block(src->token_ids, src->token_count, src->digest);
        src->ready = 1u;
    }
    return src->digest;
}

static inline uint32_t pfx_entry_matches(const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry,
    const SparkPrefixEntryKey *key, SparkPrefixDigestSrc *digest, uint32_t reusable_only)
{
    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u)
        return 0u;
    if (entry->parent_hash != key->parent_hash || entry->block_hash != key->block_hash ||
        entry->content_hash != key->content_hash)
        return 0u;
    if (entry->first_token_index != key->first_token_index || entry->token_count != key->token_count)
        return 0u;
    if (reusable_only != 0u && !pfx_entry_reusable(cache, entry))
        return 0u;
    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) != 0u)
        return 1u;
    return memcmp(entry->content_digest, pfx_digest_val(digest), SPARK_SHA256_DIGEST_BYTES) == 0 ? 1u : 0u;
}

static inline SparkPrefixCacheEntry *pfx_find_entry(SparkPrefixCache *cache,
    const SparkPrefixEntryKey *key, SparkPrefixDigestSrc *digest, uint32_t reusable_only)
{
    if (cache->entry_hash_bucket_count != 0u) {
        uint32_t idx = cache->entry_hash_bucket_heads[pfx_entry_bucket(cache, key)];
        for (uint32_t vis = 0u; idx != SPARK_PREFIX_CACHE_NO_ENTRY && vis < cache->entry_count; ++vis) {
            if (idx >= cache->entry_count)
                return 0;
            SparkPrefixCacheEntry *entry = &cache->entries[idx];
            if (pfx_entry_matches(cache, entry, key, digest, reusable_only))
                return entry;
            idx = entry->hash_next;
        }
        return 0;
    }
    for (uint32_t idx = 0u; idx < cache->entry_count; ++idx) {
        SparkPrefixCacheEntry *entry = &cache->entries[idx];
        if (pfx_entry_matches(cache, entry, key, digest, reusable_only))
            return entry;
    }
    return 0;
}

static inline SparkPrefixCacheSequenceBinding *pfx_find_binding_at(
    SparkPrefixCache *cache, uint64_t seq_id, uint32_t first_tok)
{
    if (cache->binding_hash_bucket_count != 0u) {
        uint32_t idx = cache->binding_lookup_hash_bucket_heads[pfx_bind_lookup_bucket(cache, seq_id, first_tok)];
        for (uint32_t vis = 0u; idx != SPARK_PREFIX_CACHE_NO_ENTRY && vis < cache->sequence_binding_count; ++vis) {
            if (idx >= cache->sequence_binding_count)
                return 0;
            SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[idx];
            if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u &&
                b->sequence_id == seq_id && b->first_token_index == first_tok)
                return b;
            idx = b->lookup_hash_next;
        }
        return 0;
    }
    for (uint32_t idx = 0u; idx < cache->sequence_binding_count; ++idx) {
        SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[idx];
        if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u &&
            b->sequence_id == seq_id && b->first_token_index == first_tok)
            return b;
    }
    return 0;
}

static inline void pfx_link_entry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    if (cache->entry_hash_bucket_count == 0u)
        return;
    SparkPrefixEntryKey key = {
        .parent_hash = entry->parent_hash,
        .block_hash = entry->block_hash,
        .content_hash = entry->content_hash,
        .first_token_index = entry->first_token_index,
        .token_count = entry->token_count,
    };
    uint32_t idx = pfx_entry_index(cache, entry);
    uint32_t bucket = pfx_entry_bucket(cache, &key);
    entry->hash_next = cache->entry_hash_bucket_heads[bucket];
    cache->entry_hash_bucket_heads[bucket] = idx;
}

static inline SparkStatus pfx_unlink_entry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    if (cache->entry_hash_bucket_count == 0u)
        return SPARK_STATUS_OK;
    uint32_t idx = pfx_entry_index(cache, entry);
    if (idx == SPARK_PREFIX_CACHE_NO_ENTRY)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixEntryKey key = {
        .parent_hash = entry->parent_hash,
        .block_hash = entry->block_hash,
        .content_hash = entry->content_hash,
        .first_token_index = entry->first_token_index,
        .token_count = entry->token_count,
    };
    uint32_t bucket = pfx_entry_bucket(cache, &key);
    uint32_t prev = SPARK_PREFIX_CACHE_NO_ENTRY;
    uint32_t cur = cache->entry_hash_bucket_heads[bucket];
    for (uint32_t vis = 0u; cur != SPARK_PREFIX_CACHE_NO_ENTRY && vis < cache->entry_count; ++vis) {
        if (cur >= cache->entry_count)
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        if (cur == idx) {
            if (prev == SPARK_PREFIX_CACHE_NO_ENTRY)
                cache->entry_hash_bucket_heads[bucket] = entry->hash_next;
            else
                cache->entries[prev].hash_next = entry->hash_next;
            entry->hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
            return SPARK_STATUS_OK;
        }
        prev = cur;
        cur = cache->entries[cur].hash_next;
    }
    SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static inline void pfx_link_binding(SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *binding)
{
    if (cache->binding_hash_bucket_count == 0u)
        return;
    uint32_t idx = (uint32_t)(binding - cache->sequence_bindings);
    uint32_t lbucket = pfx_bind_lookup_bucket(cache, binding->sequence_id, binding->first_token_index);
    binding->lookup_hash_next = cache->binding_lookup_hash_bucket_heads[lbucket];
    cache->binding_lookup_hash_bucket_heads[lbucket] = idx;
    uint32_t sbucket = pfx_bind_seq_bucket(cache, binding->sequence_id);
    binding->sequence_hash_next = cache->binding_sequence_hash_bucket_heads[sbucket];
    cache->binding_sequence_hash_bucket_heads[sbucket] = idx;
}

static inline SparkStatus pfx_unlink_bind_chain(SparkPrefixCacheSequenceBinding *bindings,
    uint32_t count, uint32_t *head, uint32_t target_idx, uint32_t seq_chain)
{
    uint32_t prev = SPARK_PREFIX_CACHE_NO_ENTRY;
    uint32_t cur = *head;
    for (uint32_t vis = 0u; cur != SPARK_PREFIX_CACHE_NO_ENTRY && vis < count; ++vis) {
        if (cur >= count)
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        uint32_t next = seq_chain != 0u ? bindings[cur].sequence_hash_next : bindings[cur].lookup_hash_next;
        if (cur == target_idx) {
            if (prev == SPARK_PREFIX_CACHE_NO_ENTRY)
                *head = next;
            else if (seq_chain != 0u)
                bindings[prev].sequence_hash_next = next;
            else
                bindings[prev].lookup_hash_next = next;
            return SPARK_STATUS_OK;
        }
        prev = cur;
        cur = next;
    }
    SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static inline SparkStatus pfx_unlink_binding(SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *binding)
{
    if (cache->binding_hash_bucket_count == 0u)
        return SPARK_STATUS_OK;
    uint32_t idx = (uint32_t)(binding - cache->sequence_bindings);
    if (idx >= cache->sequence_binding_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    uint32_t lbucket = pfx_bind_lookup_bucket(cache, binding->sequence_id, binding->first_token_index);
    SparkStatus st = pfx_unlink_bind_chain(cache->sequence_bindings,
        cache->sequence_binding_count, &cache->binding_lookup_hash_bucket_heads[lbucket], idx, 0u);
    if (st != SPARK_STATUS_OK)
        return st;
    uint32_t sbucket = pfx_bind_seq_bucket(cache, binding->sequence_id);
    return pfx_unlink_bind_chain(cache->sequence_bindings,
        cache->sequence_binding_count, &cache->binding_sequence_hash_bucket_heads[sbucket], idx, 1u);
}

static inline SparkPrefixCacheSequenceBinding *pfx_find_free_binding(SparkPrefixCache *cache)
{
    if (cache == 0 || cache->free_binding_head == SPARK_PREFIX_CACHE_NO_ENTRY)
        return 0;
    if (cache->free_binding_head >= cache->sequence_binding_count)
        return 0;
    SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[cache->free_binding_head];
    return (b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) == 0u ? b : 0;
}

static inline SparkStatus pfx_acquire_block(
    SparkPrefixCache *cache, uint32_t preferred_idx, uint32_t *out_idx)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaAcquireBlock(cache->kv_cache_arena, out_idx);
    if (preferred_idx >= cache->logical_block_count) {
        *out_idx = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    *out_idx = preferred_idx;
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_recycle_block(SparkPrefixCache *cache, uint32_t block_idx)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaRecycleBlock(cache->kv_cache_arena, block_idx);
    return block_idx < cache->logical_block_count ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

static inline SparkStatus pfx_retain_block(SparkPrefixCache *cache, uint32_t block_idx)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaRetainBlock(cache->kv_cache_arena, block_idx);
    return block_idx < cache->logical_block_count ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

static inline SparkStatus pfx_release_block_ref(SparkPrefixCache *cache, uint32_t block_idx)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaReleaseBlockReference(cache->kv_cache_arena, block_idx);
    return block_idx < cache->logical_block_count ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

static inline SparkStatus pfx_mark_block_resident(SparkPrefixCache *cache, uint32_t block_idx)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaMarkBlockResident(cache->kv_cache_arena, block_idx);
    return block_idx < cache->logical_block_count ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

static inline SparkStatus pfx_free_block(SparkPrefixCache *cache, uint32_t block_idx)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaFreeBlock(cache->kv_cache_arena, block_idx);
    return block_idx < cache->logical_block_count ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

static inline uint32_t pfx_now_seconds(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_REALTIME, &now) != 0 || now.tv_sec <= 0)
        return 0u;
    return (uint32_t)now.tv_sec;
}

static inline uint32_t pfx_entry_evictable(const SparkPrefixCacheEntry *entry)
{
    uint32_t mask = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if (entry == 0 || (entry->flags & mask) != SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID)
        return 0u;
    return entry->reference_count == 0u ? 1u : 0u;
}

static inline uint32_t pfx_entry_protected(
    const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry)
{
    if (cache == 0 || entry == 0 || cache->lookahead_protection_epoch == 0u)
        return 0u;
    return entry->lookahead_protection_epoch == cache->lookahead_protection_epoch ? 1u : 0u;
}

static inline uint32_t pfx_protected_better(
    const SparkPrefixCacheEntry *cand, const SparkPrefixCacheEntry *cur)
{
    if (cur == 0)
        return 1u;
    if (cand->lookahead_priority != cur->lookahead_priority)
        return cand->lookahead_priority < cur->lookahead_priority ? 1u : 0u;
    return cand->last_used_tick < cur->last_used_tick ? 1u : 0u;
}

static inline void pfx_consider_victim(const SparkPrefixCache *cache,
    SparkPrefixCacheEntry *e, SparkPrefixCacheEntry **unprot, SparkPrefixCacheEntry **prot)
{
    if (!pfx_entry_evictable(e))
        return;
    if (pfx_entry_protected(cache, e)) {
        if (pfx_protected_better(e, *prot))
            *prot = e;
        return;
    }
    if (*unprot == 0 || e->last_used_tick < (*unprot)->last_used_tick)
        *unprot = e;
}

static inline SparkPrefixCacheEntry *pfx_select_victim(SparkPrefixCache *cache)
{
    if (cache->free_entry_head != SPARK_PREFIX_CACHE_NO_ENTRY) {
        if (cache->free_entry_head >= cache->entry_count)
            return 0;
        SparkPrefixCacheEntry *head = &cache->entries[cache->free_entry_head];
        return (head->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u ? head : 0;
    }
    SparkPrefixCacheEntry *unprot = 0;
    SparkPrefixCacheEntry *prot = 0;
    for (uint32_t i = 0u; i < cache->entry_count; ++i) {
        SparkPrefixCacheEntry *e = &cache->entries[i];
        if ((e->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u)
            return e;
        pfx_consider_victim(cache, e, &unprot, &prot);
    }
    if (unprot != 0)
        return unprot;
    if (prot != 0)
        cache->lookahead_protected_eviction_skip_count += 1u;
    return prot;
}

static inline SparkStatus pfx_invalidate_entry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    if (entry == 0 || (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u)
        return SPARK_STATUS_OK;
    if (entry->reference_count != 0u)
        SPARK_FAIL(SPARK_STATUS_BUSY);
    uint32_t idx = pfx_entry_index(cache, entry);
    if (idx == SPARK_PREFIX_CACHE_NO_ENTRY)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    uint32_t was_partial = entry->token_count < cache->block_token_count ? 1u : 0u;
    if (entry->logical_block_index != SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK) {
        SparkStatus st = pfx_free_block(cache, entry->logical_block_index);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    SparkStatus st = pfx_unlink_entry(cache, entry);
    if (st != SPARK_STATUS_OK)
        return st;
    if (was_partial != 0u && cache->partial_entry_count != 0u)
        cache->partial_entry_count -= 1u;
    pfx_init_entry(entry);
    entry->reserved = cache->free_entry_head;
    cache->free_entry_head = idx;
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_prepare_slot(
    SparkPrefixCache *cache, SparkPrefixCacheEntry *entry, uint32_t idx, uint32_t *block_out)
{
    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u) {
        if (entry->reference_count != 0u)
            SPARK_FAIL(SPARK_STATUS_BUSY);
        uint32_t was_partial = entry->token_count < cache->block_token_count ? 1u : 0u;
        uint32_t blk = entry->logical_block_index;
        SparkStatus st = pfx_recycle_block(cache, blk);
        if (st != SPARK_STATUS_OK)
            return st;
        st = pfx_unlink_entry(cache, entry);
        if (st != SPARK_STATUS_OK)
            return st;
        if (was_partial != 0u && cache->partial_entry_count != 0u)
            cache->partial_entry_count -= 1u;
        cache->evicted_block_count += 1u;
        *block_out = blk;
        return SPARK_STATUS_OK;
    }
    if (cache->free_entry_head != idx)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    uint32_t next_free = entry->reserved;
    SparkStatus st = pfx_acquire_block(cache, idx, block_out);
    if (st != SPARK_STATUS_OK)
        return st;
    cache->free_entry_head = next_free;
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_install_entry(SparkPrefixCache *cache,
    SparkPrefixCacheEntry *entry, const SparkPrefixInstallSpec *spec)
{
    uint32_t idx = pfx_entry_index(cache, entry);
    if (idx == SPARK_PREFIX_CACHE_NO_ENTRY)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    uint32_t logical_idx = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    SparkStatus st = pfx_prepare_slot(cache, entry, idx, &logical_idx);
    if (st != SPARK_STATUS_OK)
        return st;
    entry->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    entry->descriptor_bytes = SPARK_PREFIX_CACHE_ENTRY_DESCRIPTOR_BYTES;
    entry->flags = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | spec->entry_flags;
    entry->token_count = spec->key.token_count;
    entry->first_token_index = spec->key.first_token_index;
    entry->logical_block_index = logical_idx;
    entry->reference_count = 0u;
    entry->reserved = 0u;
    entry->parent_hash = spec->key.parent_hash;
    entry->block_hash = spec->key.block_hash;
    entry->content_hash = spec->key.content_hash;
    memcpy(entry->content_digest, spec->content_digest, SPARK_SHA256_DIGEST_BYTES);
    entry->reservation_epoch = spec->operation_epoch;
    entry->committed_epoch = 0u;
    entry->lookahead_priority = 0u;
    entry->lookahead_request_count = 0u;
    entry->lookahead_protection_epoch = 0u;
    entry->parent_chain_next = 0u;
    cache->tick += 1u;
    entry->last_used_tick = cache->tick;
    entry->used_seconds = pfx_now_seconds();
    cache->inserted_block_count += 1u;
    if (spec->key.token_count < cache->block_token_count)
        cache->partial_entry_count += 1u;
    if ((spec->entry_flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) != 0u)
        cache->live_only_block_count += 1u;
    pfx_link_entry(cache, entry);
    return SPARK_STATUS_OK;
}

static inline uint32_t pfx_scan_limit(const SparkPrefixCache *cache)
{
    if (cache->inserted_block_count < cache->entry_count)
        return (uint32_t)cache->inserted_block_count;
    return cache->entry_count;
}

#endif
