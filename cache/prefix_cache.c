#include "prefix_cache_snapshot.h"

uint64_t SparkPrefixCacheHashBlock(
    const uint32_t *token_ids, uint32_t token_count, uint64_t parent_hash)
{
    uint64_t h = parent_hash ^ 1099511628211ull;
    for (uint32_t i = 0u; i < token_count; ++i)
        h = pfx_mix_wide(h, (uint64_t)token_ids[i] + ((uint64_t)i << 32u));
    return pfx_mix_wide(h, token_count);
}

static void pfx_reset_tables(SparkPrefixCache *cache)
{
    for (uint32_t b = 0u; b < cache->entry_hash_bucket_count; ++b)
        cache->entry_hash_bucket_heads[b] = SPARK_PREFIX_CACHE_NO_ENTRY;
    for (uint32_t b = 0u; b < cache->binding_hash_bucket_count; ++b) {
        cache->binding_lookup_hash_bucket_heads[b] = SPARK_PREFIX_CACHE_NO_ENTRY;
        cache->binding_sequence_hash_bucket_heads[b] = SPARK_PREFIX_CACHE_NO_ENTRY;
    }
    for (uint32_t i = 0u; i < cache->entry_count; ++i) {
        pfx_init_entry(&cache->entries[i]);
        cache->entries[i].reserved =
            i + 1u < cache->entry_count ? i + 1u : SPARK_PREFIX_CACHE_NO_ENTRY;
    }
    for (uint32_t i = 0u; i < cache->sequence_binding_count; ++i) {
        pfx_init_binding(&cache->sequence_bindings[i]);
        cache->sequence_bindings[i].reserved =
            i + 1u < cache->sequence_binding_count ? i + 1u : SPARK_PREFIX_CACHE_NO_ENTRY;
    }
    cache->free_entry_head = 0u;
    cache->free_binding_head = 0u;
}

static uint32_t pfx_init_arena_ok(const SparkPrefixCacheConfiguration *cfg)
{
    if (cfg->kv_cache_arena == 0)
        return cfg->logical_block_count >= cfg->entry_count ? 1u : 0u;
    if (cfg->kv_cache_arena->logical_block_count < cfg->logical_block_count)
        return 0u;
    return cfg->kv_cache_arena->block_token_count == cfg->block_token_count ? 1u : 0u;
}

SparkStatus SparkPrefixCacheInitialize(
    SparkPrefixCache *cache, const SparkPrefixCacheConfiguration *cfg)
{
    if (cache == 0 || cfg == 0 || cfg->abi_version != SPARK_PREFIX_CACHE_ABI_VERSION ||
        cfg->descriptor_bytes != SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!pfx_config_layout_valid(cfg) || !pfx_init_arena_ok(cfg))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(cache, 0, sizeof(*cache));
    cache->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    cache->descriptor_bytes = SPARK_PREFIX_CACHE_DESCRIPTOR_BYTES;
    cache->block_token_count = cfg->block_token_count;
    cache->entry_count = cfg->entry_count;
    cache->logical_block_count = cfg->logical_block_count;
    cache->sequence_binding_count = cfg->sequence_binding_count;
    cache->entries = cfg->entries;
    cache->sequence_bindings = cfg->sequence_bindings;
    cache->kv_cache_arena = cfg->kv_cache_arena;
    cache->entry_hash_bucket_count = cfg->entry_hash_bucket_count;
    cache->binding_hash_bucket_count = cfg->binding_hash_bucket_count;
    cache->entry_hash_bucket_heads = cfg->entry_hash_bucket_heads;
    cache->binding_lookup_hash_bucket_heads = cfg->binding_lookup_hash_bucket_heads;
    cache->binding_sequence_hash_bucket_heads = cfg->binding_sequence_hash_bucket_heads;
    pfx_reset_tables(cache);
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheProbePrompt(SparkPrefixCache *cache, uint64_t sequence_id,
    const uint32_t *token_ids, uint32_t token_count, SparkPrefixCacheLookup *lookup)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (token_ids == 0 || lookup == 0 || token_count == 0u || sequence_id == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    pfx_init_lookup(lookup, sequence_id, token_count);
    cache->lookup_count += 1u;
    SparkPrefixWalk walk = {0};
    for (;;) {
        SparkPrefixCacheEntry *e = pfx_walk_next(cache, token_ids, token_count, &walk);
        if (e == 0)
            break;
        lookup->logical_block_index = e->logical_block_index;
        lookup->last_block_hash = e->block_hash;
    }
    lookup->matched_token_count = walk.token_offset;
    lookup->next_token_index = walk.token_offset;
    lookup->matched_block_count = walk.matched_block_count;
    if (walk.token_offset != 0u)
        cache->hit_count += 1u;
    else
        cache->miss_count += 1u;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixProbeTable(
    SparkPrefixCache *cache, const SparkPrefixTableProbe *req)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (req == 0 || req->token_ids == 0 || req->token_count == 0u || req->logical_block_indices == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (req->matched_token_count_out == 0 || req->logical_block_count_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *req->matched_token_count_out = 0u;
    *req->logical_block_count_out = 0u;
    uint32_t count = 0u;
    SparkPrefixWalk walk = {0};
    for (;;) {
        SparkPrefixCacheEntry *e = pfx_walk_next(cache, req->token_ids, req->token_count, &walk);
        if (e == 0)
            break;
        if (count >= req->logical_block_capacity)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        req->logical_block_indices[count] = e->logical_block_index;
        count += 1u;
    }
    *req->matched_token_count_out = walk.token_offset;
    *req->logical_block_count_out = count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixProbeSources(
    SparkPrefixCache *cache, const SparkPrefixPrefetchProbe *req)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (req == 0 || req->token_ids == 0 || req->token_count == 0u || req->source_blocks == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (req->matched_token_count_out == 0 || req->source_block_count_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *req->matched_token_count_out = 0u;
    *req->source_block_count_out = 0u;
    uint32_t count = 0u;
    SparkPrefixWalk walk = {0};
    for (;;) {
        SparkPrefixCacheEntry *e = pfx_walk_next(cache, req->token_ids, req->token_count, &walk);
        if (e == 0)
            break;
        if (count >= req->source_block_capacity)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        st = pfx_fill_prefetch_src(cache, e, &req->source_blocks[count]);
        if (st != SPARK_STATUS_OK)
            return st;
        count += 1u;
    }
    *req->matched_token_count_out = walk.token_offset;
    *req->source_block_count_out = count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixResetLookahead(SparkPrefixCache *cache)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    cache->lookahead_protection_epoch += 1u;
    if (cache->lookahead_protection_epoch == 0u) {
        cache->lookahead_protection_epoch = 1u;
        for (uint32_t i = 0u; i < cache->entry_count; ++i) {
            cache->entries[i].lookahead_protection_epoch = 0u;
            cache->entries[i].lookahead_priority = 0u;
            cache->entries[i].lookahead_request_count = 0u;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixProtectPrompt(
    SparkPrefixCache *cache, const SparkPrefixLookaheadReq *req)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (req == 0 || req->token_ids == 0 || req->token_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (req->protected_token_count_out == 0 || req->protected_block_count_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cache->lookahead_protection_epoch == 0u) {
        st = SparkPrefixResetLookahead(cache);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    uint32_t count = 0u;
    SparkPrefixWalk walk = {0};
    for (;;) {
        SparkPrefixCacheEntry *e = pfx_walk_next(cache, req->token_ids, req->token_count, &walk);
        if (e == 0)
            break;
        pfx_apply_lookahead(cache, e, req->demand_weight);
        count += 1u;
    }
    *req->protected_block_count_out = count;
    *req->protected_token_count_out = walk.token_offset;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheLookupPrompt(SparkPrefixCache *cache, uint64_t sequence_id,
    const uint32_t *token_ids, uint32_t token_count, SparkPrefixCacheLookup *lookup)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (token_ids == 0 || token_count == 0u || sequence_id == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixCacheLookup probe;
    pfx_init_lookup(&probe, sequence_id, token_count);
    cache->lookup_count += 1u;
    cache->operation_epoch += 1u;
    uint64_t epoch = cache->operation_epoch;
    SparkPrefixWalk walk = {0};
    for (;;) {
        SparkPrefixCacheEntry *e = pfx_walk_next(cache, token_ids, token_count, &walk);
        if (e == 0)
            break;
        st = pfx_acquire_for_seq(cache, sequence_id, e, epoch, 0u);
        if (st != SPARK_STATUS_OK) {
            cache->hit_count += 1u;
            (void)pfx_rollback_epoch(cache, sequence_id, epoch, SPARK_PREFIX_CACHE_NO_ENTRY);
            return st;
        }
        probe.logical_block_index = e->logical_block_index;
        probe.last_block_hash = e->block_hash;
    }
    probe.matched_token_count = walk.token_offset;
    probe.next_token_index = walk.token_offset;
    probe.matched_block_count = walk.matched_block_count;
    if (walk.token_offset != 0u)
        cache->hit_count += 1u;
    else
        cache->miss_count += 1u;
    if (lookup != 0)
        *lookup = probe;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheCommitReservation(
    SparkPrefixCache *cache, uint64_t sequence_id, uint64_t reservation_epoch)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (sequence_id == 0u || reservation_epoch == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    st = pfx_commit_pass(cache, sequence_id, reservation_epoch, 0u);
    if (st != SPARK_STATUS_OK) {
        (void)pfx_commit_pass(cache, sequence_id, reservation_epoch, 2u);
        return st;
    }
    return pfx_commit_pass(cache, sequence_id, reservation_epoch, 1u);
}

SparkStatus SparkPrefixCacheCancelReservation(
    SparkPrefixCache *cache, uint64_t sequence_id, uint64_t reservation_epoch)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (sequence_id == 0u || reservation_epoch == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return pfx_rollback_epoch(cache, sequence_id, reservation_epoch, SPARK_PREFIX_CACHE_NO_ENTRY);
}

SparkStatus SparkPrefixCacheCommitPrompt(SparkPrefixCache *cache, uint64_t sequence_id,
    const uint32_t *token_ids, uint32_t token_count, SparkPrefixCacheLookup *lookup)
{
    SparkPrefixCommitReq req = {
        .sequence_id = sequence_id,
        .token_ids = token_ids,
        .lookup = lookup,
        .committed_token_count = 0u,
        .token_count = token_count,
    };
    return pfx_commit_prompt_internal(cache, &req);
}

SparkStatus SparkPrefixCommitAfter(
    SparkPrefixCache *cache, const SparkPrefixCommitReq *request)
{
    return pfx_commit_prompt_internal(cache, request);
}

SparkStatus SparkPrefixBuildTable(
    SparkPrefixCache *cache, const SparkPrefixTableBuild *req)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (req == 0 || req->sequence_id == 0u || req->token_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (req->logical_block_indices == 0 || req->logical_block_count_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    uint32_t blocks = pfx_ceil_div(req->token_count, cache->block_token_count);
    if (req->logical_block_capacity < blocks)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (uint32_t b = 0u; b < blocks; ++b) {
        uint32_t off = b * cache->block_token_count;
        uint32_t need = pfx_min_word(cache->block_token_count, req->token_count - off);
        SparkPrefixCacheSequenceBinding *bind = pfx_find_binding_at(cache, req->sequence_id, off);
        if (bind == 0 || bind->token_count < need)
            SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
        req->logical_block_indices[b] = bind->logical_block_index;
    }
    *req->logical_block_count_out = blocks;
    return SPARK_STATUS_OK;
}

static SparkStatus pfx_release_nonreusable(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u)
        return SPARK_STATUS_OK;
    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE) != 0u || entry->reference_count != 0u)
        return SPARK_STATUS_OK;
    return pfx_invalidate_entry(cache, entry);
}

static SparkStatus pfx_release_hashed_one(
    SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *b, uint64_t seq_id)
{
    if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) == 0u || b->sequence_id != seq_id)
        return SPARK_STATUS_OK;
    uint32_t eidx = b->entry_index;
    SparkStatus st = pfx_release_binding(cache, b);
    if (st != SPARK_STATUS_OK)
        return st;
    return pfx_release_nonreusable(cache, &cache->entries[eidx]);
}

static SparkStatus pfx_release_seq_hashed(SparkPrefixCache *cache, uint64_t seq_id)
{
    uint32_t idx = cache->binding_sequence_hash_bucket_heads[pfx_bind_seq_bucket(cache, seq_id)];
    for (uint32_t vis = 0u; idx != SPARK_PREFIX_CACHE_NO_ENTRY && vis < cache->sequence_binding_count; ++vis) {
        if (idx >= cache->sequence_binding_count)
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[idx];
        uint32_t next = b->sequence_hash_next;
        SparkStatus st = pfx_release_hashed_one(cache, b, seq_id);
        if (st != SPARK_STATUS_OK)
            return st;
        idx = next;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus pfx_release_seq_scan(SparkPrefixCache *cache, uint64_t seq_id)
{
    for (uint32_t i = 0u; i < cache->sequence_binding_count; ++i) {
        SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[i];
        if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && b->sequence_id == seq_id) {
            SparkStatus st = pfx_release_binding(cache, b);
            if (st != SPARK_STATUS_OK)
                return st;
        }
    }
    for (uint32_t i = 0u; i < cache->entry_count; ++i) {
        SparkStatus st = pfx_release_nonreusable(cache, &cache->entries[i]);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheReleaseSequence(SparkPrefixCache *cache, uint64_t sequence_id)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (sequence_id == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cache->binding_hash_bucket_count != 0u)
        return pfx_release_seq_hashed(cache, sequence_id);
    return pfx_release_seq_scan(cache, sequence_id);
}

SparkStatus SparkPrefixCacheTombstonePrompt(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (token_ids == 0 || token_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixWalk walk = {0};
    SparkPrefixCacheEntry *terminal = 0;
    for (;;) {
        SparkPrefixCacheEntry *e = pfx_walk_bounded(cache, token_ids, token_count, &walk);
        if (e == 0)
            break;
        terminal = e;
    }
    if (terminal == 0 || walk.token_offset != token_count)
        return SPARK_STATUS_NOT_FOUND;
    terminal->flags = (terminal->flags & ~SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE) |
        SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE;
    return terminal->reference_count == 0u ? pfx_invalidate_entry(cache, terminal) : SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheReset(SparkPrefixCache *cache)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    pfx_reset_tables(cache);
    if (cache->kv_cache_arena != 0) {
        st = SparkKvCacheArenaReset(cache->kv_cache_arena);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    cache->tick = 0u;
    cache->operation_epoch = 0u;
    cache->lookup_count = 0u;
    cache->hit_count = 0u;
    cache->miss_count = 0u;
    cache->inserted_block_count = 0u;
    cache->evicted_block_count = 0u;
    cache->acquired_block_count = 0u;
    cache->released_block_count = 0u;
    cache->reserved_block_count = 0u;
    cache->committed_reserved_block_count = 0u;
    cache->cancelled_reserved_block_count = 0u;
    cache->live_only_block_count = 0u;
    cache->lookahead_protection_epoch = 0u;
    cache->lookahead_protected_block_count = 0u;
    cache->lookahead_protected_eviction_skip_count = 0u;
    cache->partial_entry_count = 0u;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheMarkResume(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (token_ids == 0 || token_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixCacheEntry *entry = 0;
    SparkPrefixCacheEntry *parent = 0;
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    for (uint32_t off = 0u; off < token_count; off += cache->block_token_count) {
        parent = entry;
        uint32_t n = pfx_min_word(cache->block_token_count, token_count - off);
        entry = pfx_find_prompt_block(cache, token_ids, off, n, &parent_hash);
        if (entry == 0)
            SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    entry->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
    if (entry->token_count < cache->block_token_count && parent != 0)
        parent->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheClearResume(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (token_ids == 0 || token_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixCacheEntry *entry = 0;
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    for (uint32_t off = 0u; off < token_count; off += cache->block_token_count) {
        uint32_t n = pfx_min_word(cache->block_token_count, token_count - off);
        entry = pfx_find_prompt_block(cache, token_ids, off, n, &parent_hash);
        if (entry == 0)
            return SPARK_STATUS_NOT_FOUND;
    }
    entry->flags &= ~SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
    return SPARK_STATUS_OK;
}

static uint32_t pfx_supersede_valid(const SparkPrefixCache *cache, const SparkPrefixSupersedeReq *req)
{
    if (req == 0 || req->token_ids == 0 || req->token_count == 0u || req->superseded_out == 0)
        return 0u;
    if (req->recent_count == 0u || req->recent_count > SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM)
        return 0u;
    return req->anchor_token_count != 0u &&
        req->anchor_token_count % cache->block_token_count == 0u ? 1u : 0u;
}

typedef struct SparkPrefixSupersedeWin {
    SparkPrefixCacheEntry *kept[SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM];
    uint32_t kept_end[SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM];
    uint32_t window;
    uint32_t anchor;
    uint32_t held;
    uint32_t head;
} SparkPrefixSupersedeWin;

static uint32_t pfx_supersede_push(
    SparkPrefixSupersedeWin *win, SparkPrefixCacheEntry *e, uint32_t end_tok)
{
    if ((e->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) == 0u)
        return 0u;
    if (win->window != 0u && win->held < win->window) {
        win->kept[win->held] = e;
        win->kept_end[win->held] = end_tok;
        win->held += 1u;
        return 0u;
    }
    SparkPrefixCacheEntry *victim = e;
    uint32_t victim_end = end_tok;
    if (win->window != 0u) {
        victim = win->kept[win->head];
        victim_end = win->kept_end[win->head];
        win->kept[win->head] = e;
        win->kept_end[win->head] = end_tok;
        win->head = (win->head + 1u) % win->window;
    }
    if (victim_end % win->anchor == 0u)
        return 0u;
    victim->flags &= ~SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
    return 1u;
}

SparkStatus SparkPrefixSupersede(
    SparkPrefixCache *cache, const SparkPrefixSupersedeReq *req)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (!pfx_supersede_valid(cache, req))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixSupersedeWin win = {
        .window = req->recent_count - 1u,
        .anchor = req->anchor_token_count,
    };
    uint32_t limit = (req->token_count - 1u) / cache->block_token_count * cache->block_token_count;
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    uint32_t superseded = 0u;
    for (uint32_t off = 0u; off < limit; off += cache->block_token_count) {
        SparkPrefixCacheEntry *e = pfx_find_prompt_block(
            cache, req->token_ids, off, cache->block_token_count, &parent_hash);
        if (e == 0)
            break;
        superseded += pfx_supersede_push(&win, e, off + cache->block_token_count);
    }
    *req->superseded_out = superseded;
    return SPARK_STATUS_OK;
}

typedef struct SparkPrefixResumeCursor {
    SparkPrefixCacheEntry *parent_entry;
    SparkPrefixCacheEntry *last_parent_entry;
    uint64_t parent_hash;
    uint64_t last_parent_hash;
    uint32_t last_offset;
    uint32_t last_tokens;
    uint32_t resume;
    uint32_t reserved_pad;
} SparkPrefixResumeCursor;

static void pfx_resume_step(SparkPrefixCache *cache, const uint32_t *token_ids,
    uint32_t matched_tokens, uint32_t off, SparkPrefixResumeCursor *cur)
{
    uint32_t blk_tokens = pfx_min_word(cache->block_token_count, matched_tokens - off);
    uint64_t prev_parent = cur->parent_hash;
    SparkPrefixCacheEntry *e = pfx_find_prompt_block(
        cache, token_ids, off, blk_tokens, &cur->parent_hash);
    if (e == 0) {
        cur->parent_entry = 0;
        return;
    }
    if ((e->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u)
        cur->resume = off + blk_tokens;
    uint32_t child_off = off + blk_tokens;
    if ((e->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD) != 0u && child_off < matched_tokens) {
        uint32_t span = pfx_min_word(cache->block_token_count - 1u, matched_tokens - child_off);
        uint32_t found = pfx_resume_in_block(cache, token_ids, child_off, span, cur->parent_hash);
        if (found > cur->resume)
            cur->resume = found;
    }
    cur->last_parent_hash = prev_parent;
    cur->last_parent_entry = cur->parent_entry;
    cur->last_offset = off;
    cur->last_tokens = blk_tokens;
    cur->parent_entry = e;
}

uint32_t SparkPrefixResumeTokens(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t matched_token_count)
{
    if (pfx_validate(cache) != SPARK_STATUS_OK || token_ids == 0)
        return 0u;
    SparkPrefixResumeCursor cur = {
        .parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH,
    };
    for (uint32_t off = 0u; off < matched_token_count; off += cache->block_token_count) {
        pfx_resume_step(cache, token_ids, matched_token_count, off, &cur);
        if (cur.parent_entry == 0)
            break;
    }
    uint32_t can_tail = cur.last_offset == 0u || cur.last_parent_entry == 0 ||
        (cur.last_parent_entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD) != 0u;
    if (cur.resume < cur.last_offset + cur.last_tokens && cur.last_tokens > 1u && can_tail != 0u) {
        uint32_t found = pfx_resume_in_block(
            cache, token_ids, cur.last_offset, cur.last_tokens - 1u, cur.last_parent_hash);
        if (found > cur.resume)
            cur.resume = found;
    }
    return cur.resume;
}

SparkStatus SparkPrefixCacheExportCommitted(const SparkPrefixCache *cache,
    SparkPrefixCacheCommittedRecord *records, uint32_t record_capacity, uint32_t *record_count_out)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (record_count_out == 0 || (record_capacity != 0u && records == 0))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *record_count_out = 0u;
    uint32_t limit = pfx_scan_limit(cache);
    uint32_t skip_mask = SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY | SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE;
    uint32_t count = 0u;
    for (uint32_t i = 0u; i < limit; ++i) {
        const SparkPrefixCacheEntry *e = &cache->entries[i];
        if (!pfx_entry_reusable(cache, e) || (e->flags & skip_mask) != 0u)
            continue;
        if (count == record_capacity)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        records[count].first_token_index = e->first_token_index;
        records[count].token_count = e->token_count;
        records[count].parent_hash = e->parent_hash;
        records[count].block_hash = e->block_hash;
        records[count].content_hash = e->content_hash;
        memcpy(records[count].content_digest, e->content_digest, SPARK_SHA256_DIGEST_BYTES);
        records[count].flags = e->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
        records[count].used_seconds = e->used_seconds;
        count += 1u;
    }
    pfx_sort_records(records, count);
    *record_count_out = count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheImportCommitted(SparkPrefixCache *cache,
    const SparkPrefixCacheCommittedRecord *records, uint32_t record_count,
    uint32_t *imported_out, uint32_t *skipped_out)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if ((record_count != 0u && records == 0) || imported_out == 0 || skipped_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (record_count == 0u ||
        (cache->kv_cache_arena != 0 && cache->kv_cache_arena->evict_function == 0)) {
        *imported_out = 0u;
        *skipped_out = record_count;
        return SPARK_STATUS_OK;
    }
    uint32_t init_limit = pfx_scan_limit(cache);
    for (uint32_t i = 0u; i < init_limit; ++i) {
        if (pfx_entry_reusable(cache, &cache->entries[i]))
            pfx_parent_add(cache, i);
    }
    uint32_t imported = 0u;
    uint32_t skipped = 0u;
    for (uint32_t i = 0u; i < record_count; ++i) {
        if (pfx_import_one(cache, &records[i]))
            imported += 1u;
        else
            skipped += 1u;
    }
    pfx_parent_clear(cache, pfx_scan_limit(cache));
    *imported_out = imported;
    *skipped_out = skipped;
    return SPARK_STATUS_OK;
}
