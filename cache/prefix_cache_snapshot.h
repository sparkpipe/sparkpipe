#ifndef SPARKPIPE_PREFIX_CACHE_SNAPSHOT_H
#define SPARKPIPE_PREFIX_CACHE_SNAPSHOT_H

#include "prefix_cache_tx.h"

static inline SparkPrefixCacheEntry *pfx_find_prompt_block(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t offset, uint32_t blk_tokens, uint64_t *parent_io)
{
    const uint32_t *slice = &token_ids[offset];
    SparkPrefixEntryKey key = {
        .parent_hash = *parent_io,
        .block_hash = SparkPrefixCacheHashBlock(slice, blk_tokens, *parent_io),
        .content_hash = pfx_hash_content(slice, blk_tokens),
        .first_token_index = offset,
        .token_count = blk_tokens,
    };
    SparkPrefixDigestSrc digest;
    pfx_digest_from_tokens(&digest, slice, blk_tokens);
    *parent_io = key.block_hash;
    return pfx_find_entry(cache, &key, &digest, 1u);
}

static inline uint32_t pfx_resume_in_block(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t offset, uint32_t longest, uint64_t parent_hash)
{
    if (longest == 0u || cache->partial_entry_count == 0u)
        return 0u;
    uint64_t block_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    uint64_t content_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    SparkPrefixDigestSrc digest;
    pfx_hash_prefix_states(&token_ids[offset], longest, parent_hash, block_states, content_states);
    for (uint32_t sub = longest; sub != 0u; --sub) {
        SparkPrefixEntryKey key = {
            .parent_hash = parent_hash,
            .block_hash = pfx_mix_wide(block_states[sub], sub),
            .content_hash = pfx_mix_wide(content_states[sub], sub),
            .first_token_index = offset,
            .token_count = sub,
        };
        pfx_digest_from_tokens(&digest, &token_ids[offset], sub);
        SparkPrefixCacheEntry *entry = pfx_find_entry(cache, &key, &digest, 1u);
        if (entry != 0 && (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u)
            return offset + sub;
    }
    return 0u;
}

static inline void pfx_sift_down(
    SparkPrefixCacheCommittedRecord *recs, uint32_t start, uint32_t end)
{
    uint32_t root = start;
    for (;;) {
        uint32_t child = root * 2u + 1u;
        if (child >= end)
            return;
        uint32_t swap_idx = root;
        if (recs[swap_idx].first_token_index < recs[child].first_token_index)
            swap_idx = child;
        if (child + 1u < end &&
            recs[swap_idx].first_token_index < recs[child + 1u].first_token_index)
            swap_idx = child + 1u;
        if (swap_idx == root)
            return;
        SparkPrefixCacheCommittedRecord tmp = recs[root];
        recs[root] = recs[swap_idx];
        recs[swap_idx] = tmp;
        root = swap_idx;
    }
}

static inline void pfx_sort_records(SparkPrefixCacheCommittedRecord *recs, uint32_t count)
{
    if (count <= 1u)
        return;
    for (uint32_t start = count / 2u; start > 0u; --start)
        pfx_sift_down(recs, start - 1u, count);
    for (uint32_t end = count - 1u; end > 0u; --end) {
        SparkPrefixCacheCommittedRecord tmp = recs[end];
        recs[end] = recs[0];
        recs[0] = tmp;
        pfx_sift_down(recs, 0u, end);
    }
}

static inline uint32_t pfx_parent_bucket(
    const SparkPrefixCache *cache, uint64_t block_hash, uint32_t first_tok)
{
    uint64_t h = block_hash ^ ((uint64_t)first_tok * UINT64_C(0x9E3779B97F4A7C15));
    return pfx_bucket_idx(h, cache->entry_count);
}

static inline void pfx_parent_add(SparkPrefixCache *cache, uint32_t entry_idx)
{
    SparkPrefixCacheEntry *entry = &cache->entries[entry_idx];
    if (entry->token_count != cache->block_token_count)
        return;
    uint32_t bucket = pfx_parent_bucket(cache, entry->block_hash, entry->first_token_index);
    uint32_t cur = cache->entries[bucket].parent_bucket_head;
    for (uint32_t vis = 0u; cur != 0u && vis < cache->entry_count; ++vis) {
        const SparkPrefixCacheEntry *held = &cache->entries[cur - 1u];
        if (held->block_hash == entry->block_hash &&
            held->first_token_index == entry->first_token_index)
            return;
        cur = held->parent_chain_next;
    }
    entry->parent_chain_next = cache->entries[bucket].parent_bucket_head;
    cache->entries[bucket].parent_bucket_head = entry_idx + 1u;
}

static inline SparkPrefixCacheEntry *pfx_parent_find(
    SparkPrefixCache *cache, const SparkPrefixCacheCommittedRecord *rec)
{
    if (rec->first_token_index < cache->block_token_count)
        return 0;
    uint32_t parent_tok = rec->first_token_index - cache->block_token_count;
    uint32_t bucket = pfx_parent_bucket(cache, rec->parent_hash, parent_tok);
    uint32_t cur = cache->entries[bucket].parent_bucket_head;
    for (uint32_t vis = 0u; cur != 0u && vis < cache->entry_count; ++vis) {
        SparkPrefixCacheEntry *e = &cache->entries[cur - 1u];
        if (e->block_hash == rec->parent_hash && e->first_token_index == parent_tok)
            return e;
        cur = e->parent_chain_next;
    }
    return 0;
}

static inline void pfx_parent_clear(SparkPrefixCache *cache, uint32_t limit)
{
    for (uint32_t i = 0u; i < limit; ++i) {
        SparkPrefixCacheEntry *e = &cache->entries[i];
        if ((e->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u &&
            e->token_count == cache->block_token_count) {
            uint32_t bucket = pfx_parent_bucket(cache, e->block_hash, e->first_token_index);
            cache->entries[bucket].parent_bucket_head = 0u;
        }
        e->parent_chain_next = 0u;
    }
}

static inline uint32_t pfx_import_record_valid(
    SparkPrefixCache *cache, const SparkPrefixCacheCommittedRecord *rec)
{
    if (rec->token_count == 0u || rec->token_count > cache->block_token_count)
        return 0u;
    if (rec->first_token_index % cache->block_token_count != 0u || rec->used_seconds == 0u)
        return 0u;
    if ((rec->flags & ~SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u)
        return 0u;
    if (cache->free_entry_head == SPARK_PREFIX_CACHE_NO_ENTRY)
        return 0u;
    SparkPrefixEntryKey key = {
        .parent_hash = rec->parent_hash,
        .block_hash = rec->block_hash,
        .content_hash = rec->content_hash,
        .first_token_index = rec->first_token_index,
        .token_count = rec->token_count,
    };
    SparkPrefixDigestSrc digest;
    pfx_digest_from_val(&digest, rec->content_digest);
    return pfx_find_entry(cache, &key, &digest, 0u) == 0 ? 1u : 0u;
}

static inline uint32_t pfx_import_one(
    SparkPrefixCache *cache, const SparkPrefixCacheCommittedRecord *rec)
{
    if (!pfx_import_record_valid(cache, rec))
        return 0u;
    SparkPrefixCacheEntry *parent = 0;
    if (rec->first_token_index != 0u) {
        parent = pfx_parent_find(cache, rec);
        if (parent == 0)
            return 0u;
    }
    SparkPrefixCacheEntry *entry = &cache->entries[cache->free_entry_head];
    cache->operation_epoch += 1u;
    uint64_t epoch = cache->operation_epoch;
    SparkPrefixInstallSpec spec = {
        .key = {
            .parent_hash = rec->parent_hash,
            .block_hash = rec->block_hash,
            .content_hash = rec->content_hash,
            .first_token_index = rec->first_token_index,
            .token_count = rec->token_count,
        },
        .content_digest = rec->content_digest,
        .operation_epoch = epoch,
        .entry_flags = SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE | rec->flags,
    };
    if (pfx_install_entry(cache, entry, &spec) != SPARK_STATUS_OK)
        return 0u;
    if (cache->kv_cache_arena != 0 &&
        entry->logical_block_index < cache->kv_cache_arena->logical_block_count) {
        cache->kv_cache_arena->blocks[entry->logical_block_index].flags |=
            SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
    }
    entry->committed_epoch = epoch;
    entry->used_seconds = rec->used_seconds;
    if ((rec->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u &&
        rec->token_count < cache->block_token_count && parent != 0)
        parent->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD;
    pfx_parent_add(cache, (uint32_t)(entry - cache->entries));
    return 1u;
}

#endif
