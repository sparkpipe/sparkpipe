#ifndef SPARKPIPE_PREFIX_CACHE_WALK_H
#define SPARKPIPE_PREFIX_CACHE_WALK_H

#include "prefix_cache_ring.h"

typedef struct SparkPrefixWalk {
    uint64_t parent_hash;
    uint32_t token_offset;
    uint32_t matched_block_count;
    uint32_t partial;
    uint32_t clock_read;
    uint32_t now_seconds;
} SparkPrefixWalk;

static inline void pfx_init_lookup(
    SparkPrefixCacheLookup *lookup, uint64_t seq_id, uint32_t requested_tokens)
{
    memset(lookup, 0, sizeof(*lookup));
    lookup->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    lookup->descriptor_bytes = SPARK_PREFIX_CACHE_LOOKUP_DESCRIPTOR_BYTES;
    lookup->requested_token_count = requested_tokens;
    lookup->logical_block_index = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    lookup->sequence_id = seq_id;
    lookup->last_block_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
}

static inline void pfx_hash_prefix_states(const uint32_t *token_ids, uint32_t token_count,
    uint64_t parent_hash, uint64_t *block_states, uint64_t *content_states)
{
    block_states[0] = parent_hash ^ 1099511628211ull;
    content_states[0] = 7809847782465536322ull;
    for (uint32_t i = 0u; i < token_count; ++i) {
        block_states[i + 1u] = pfx_mix_wide(
            block_states[i], (uint64_t)token_ids[i] + ((uint64_t)i << 32u));
        content_states[i + 1u] = pfx_mix_wide(
            content_states[i], ((uint64_t)token_ids[i] << 1u) ^ (uint64_t)(i + 0x9e3779b9u));
    }
}

static inline void pfx_touch_entry(SparkPrefixCache *cache,
    SparkPrefixCacheEntry *entry, SparkPrefixWalk *walk, uint64_t block_hash, uint32_t count)
{
    if (walk->clock_read == 0u) {
        walk->now_seconds = pfx_now_seconds();
        walk->clock_read = 1u;
    }
    cache->tick += 1u;
    entry->last_used_tick = cache->tick;
    entry->used_seconds = walk->now_seconds;
    walk->parent_hash = block_hash;
    walk->token_offset += count;
    walk->matched_block_count += 1u;
    walk->partial = count != cache->block_token_count ? 1u : 0u;
}

static inline SparkPrefixCacheEntry *pfx_walk_subblock(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t count, SparkPrefixWalk *walk)
{
    uint64_t block_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    uint64_t content_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    SparkPrefixDigestSrc digest;
    pfx_hash_prefix_states(
        &token_ids[walk->token_offset], count - 1u, walk->parent_hash, block_states, content_states);
    for (uint32_t sub = count - 1u; sub != 0u; --sub) {
        SparkPrefixEntryKey key = {
            .parent_hash = walk->parent_hash,
            .block_hash = pfx_mix_wide(block_states[sub], sub),
            .content_hash = pfx_mix_wide(content_states[sub], sub),
            .first_token_index = walk->token_offset,
            .token_count = sub,
        };
        pfx_digest_from_tokens(&digest, &token_ids[walk->token_offset], sub);
        SparkPrefixCacheEntry *entry = pfx_find_entry(cache, &key, &digest, 1u);
        if (entry != 0) {
            pfx_touch_entry(cache, entry, walk, key.block_hash, sub);
            return entry;
        }
    }
    return 0;
}

static inline SparkPrefixCacheEntry *pfx_walk_bounded(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t maximum, SparkPrefixWalk *walk)
{
    if (walk->partial != 0u || walk->token_offset >= maximum)
        return 0;
    if (walk->matched_block_count == 0u)
        walk->parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    uint32_t count = pfx_min_word(cache->block_token_count, maximum - walk->token_offset);
    const uint32_t *slice = &token_ids[walk->token_offset];
    SparkPrefixEntryKey key = {
        .parent_hash = walk->parent_hash,
        .block_hash = SparkPrefixCacheHashBlock(slice, count, walk->parent_hash),
        .content_hash = pfx_hash_content(slice, count),
        .first_token_index = walk->token_offset,
        .token_count = count,
    };
    SparkPrefixDigestSrc digest;
    pfx_digest_from_tokens(&digest, slice, count);
    SparkPrefixCacheEntry *entry = pfx_find_entry(cache, &key, &digest, 1u);
    if (entry != 0) {
        pfx_touch_entry(cache, entry, walk, key.block_hash, count);
        return entry;
    }
    if (count <= 1u || cache->partial_entry_count == 0u)
        return 0;
    return pfx_walk_subblock(cache, token_ids, count, walk);
}

static inline SparkPrefixCacheEntry *pfx_walk_next(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count, SparkPrefixWalk *walk)
{
    return pfx_walk_bounded(cache, token_ids, pfx_max_reusable(cache, token_count), walk);
}

static inline SparkStatus pfx_fill_prefetch_src(SparkPrefixCache *cache,
    const SparkPrefixCacheEntry *entry, SparkKvCachePrefetchSourceBlock *dst)
{
    if (cache == 0 || entry == 0 || dst == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u ||
        entry->logical_block_index >= cache->logical_block_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(dst, 0, sizeof(*dst));
    dst->abi_version = SPARK_KV_CACHE_ABI_VERSION;
    dst->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_SOURCE_BLOCK_DESCRIPTOR_BYTES;
    dst->logical_block_index = entry->logical_block_index;
    dst->token_capacity = cache->block_token_count;
    dst->first_token_index = entry->first_token_index;
    dst->token_count = entry->token_count;
    dst->flags = SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS;
    dst->parent_hash = entry->parent_hash;
    dst->block_hash = entry->block_hash;
    dst->content_hash = entry->content_hash;
    if (cache->kv_cache_arena != 0 && entry->logical_block_index < cache->kv_cache_arena->logical_block_count)
        dst->generation = cache->kv_cache_arena->blocks[entry->logical_block_index].generation;
    return SPARK_STATUS_OK;
}

static inline void pfx_apply_lookahead(
    SparkPrefixCache *cache, SparkPrefixCacheEntry *entry, uint32_t demand_weight)
{
    if (entry->lookahead_protection_epoch != cache->lookahead_protection_epoch) {
        entry->lookahead_protection_epoch = cache->lookahead_protection_epoch;
        entry->lookahead_priority = demand_weight;
        entry->lookahead_request_count = 1u;
        cache->lookahead_protected_block_count += 1u;
        return;
    }
    if (demand_weight > entry->lookahead_priority)
        entry->lookahead_priority = demand_weight;
    if (entry->lookahead_request_count != UINT32_MAX)
        entry->lookahead_request_count += 1u;
}

#endif
