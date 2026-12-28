#ifndef SPARKPIPE_PREFIX_CACHE_TX_H
#define SPARKPIPE_PREFIX_CACHE_TX_H

#include "prefix_cache_walk.h"

typedef struct SparkPrefixReserveArgs {
    uint64_t sequence_id;
    const uint32_t *token_ids;
    SparkPrefixCacheReservation *reservation;
    uint32_t token_count;
    uint32_t allow_reuse;
    uint32_t verified_tokens;
    uint32_t reserved_pad;
} SparkPrefixReserveArgs;

static inline void pfx_prepare_res_out(SparkPrefixCacheReservation *res,
    uint64_t seq_id, uint32_t req_tokens, uint64_t epoch)
{
    uint32_t *indices = res->logical_block_indices;
    uint32_t cap = res->logical_block_capacity;
    memset(res, 0, sizeof(*res));
    res->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    res->descriptor_bytes = SPARK_PREFIX_CACHE_RESERVATION_DESCRIPTOR_BYTES;
    res->requested_token_count = req_tokens;
    res->sequence_id = seq_id;
    res->reservation_epoch = epoch;
    res->last_block_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    res->logical_block_indices = indices;
    res->logical_block_capacity = cap;
}

static inline SparkStatus pfx_release_binding(
    SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *binding)
{
    if (binding == 0 || (binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) == 0u)
        return SPARK_STATUS_OK;
    if (binding->entry_index >= cache->entry_count ||
        cache->entries[binding->entry_index].reference_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    uint32_t idx = (uint32_t)(binding - cache->sequence_bindings);
    if (idx >= cache->sequence_binding_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkStatus st = pfx_release_block_ref(cache, binding->logical_block_index);
    if (st != SPARK_STATUS_OK)
        return st;
    st = pfx_unlink_binding(cache, binding);
    if (st != SPARK_STATUS_OK)
        return st;
    cache->entries[binding->entry_index].reference_count -= 1u;
    cache->released_block_count += 1u;
    pfx_init_binding(binding);
    binding->reserved = cache->free_binding_head;
    cache->free_binding_head = idx;
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_acquire_for_seq(SparkPrefixCache *cache, uint64_t seq_id,
    SparkPrefixCacheEntry *entry, uint64_t epoch, uint32_t is_pending)
{
    uint32_t entry_idx = pfx_entry_index(cache, entry);
    if (entry_idx == SPARK_PREFIX_CACHE_NO_ENTRY)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixCacheSequenceBinding *b = pfx_find_binding_at(cache, seq_id, entry->first_token_index);
    if (b != 0) {
        if (b->entry_index != entry_idx)
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        if (is_pending != 0u)
            b->flags |= SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
        return SPARK_STATUS_OK;
    }
    b = pfx_find_free_binding(cache);
    if (b == 0)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    SparkStatus st = pfx_retain_block(cache, entry->logical_block_index);
    if (st != SPARK_STATUS_OK)
        return st;
    uint32_t next_free = b->reserved;
    if (cache->free_binding_head != (uint32_t)(b - cache->sequence_bindings)) {
        (void)pfx_release_block_ref(cache, entry->logical_block_index);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    cache->free_binding_head = next_free;
    b->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    b->descriptor_bytes = SPARK_PREFIX_CACHE_BINDING_DESCRIPTOR_BYTES;
    b->flags = SPARK_PREFIX_CACHE_BINDING_FLAG_VALID |
        (is_pending != 0u ? SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING : 0u);
    b->entry_index = entry_idx;
    b->first_token_index = entry->first_token_index;
    b->token_count = entry->token_count;
    b->logical_block_index = entry->logical_block_index;
    b->sequence_id = seq_id;
    b->parent_hash = entry->parent_hash;
    b->block_hash = entry->block_hash;
    b->acquire_epoch = epoch;
    pfx_link_binding(cache, b);
    entry->reference_count += 1u;
    cache->acquired_block_count += 1u;
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_cancel_pending_entry(
    SparkPrefixCache *cache, SparkPrefixCacheEntry *entry, uint64_t epoch)
{
    uint32_t want = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if ((entry->flags & want) != want)
        return SPARK_STATUS_OK;
    if (entry->reservation_epoch != epoch || entry->reference_count != 0u)
        return SPARK_STATUS_OK;
    SparkStatus st = pfx_invalidate_entry(cache, entry);
    if (st == SPARK_STATUS_OK)
        cache->cancelled_reserved_block_count += 1u;
    return st;
}

static inline SparkStatus pfx_rollback_hashed(
    SparkPrefixCache *cache, uint64_t seq_id, uint64_t epoch)
{
    uint32_t idx = cache->binding_sequence_hash_bucket_heads[pfx_bind_seq_bucket(cache, seq_id)];
    for (uint32_t vis = 0u; idx != SPARK_PREFIX_CACHE_NO_ENTRY && vis < cache->sequence_binding_count; ++vis) {
        if (idx >= cache->sequence_binding_count)
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[idx];
        uint32_t next = b->sequence_hash_next;
        if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u &&
            b->sequence_id == seq_id && b->acquire_epoch == epoch) {
            uint32_t eidx = b->entry_index;
            SparkStatus st = pfx_release_binding(cache, b);
            if (st != SPARK_STATUS_OK)
                return st;
            st = pfx_cancel_pending_entry(cache, &cache->entries[eidx], epoch);
            if (st != SPARK_STATUS_OK)
                return st;
        }
        idx = next;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_rollback_epoch(
    SparkPrefixCache *cache, uint64_t seq_id, uint64_t epoch, uint32_t orphan_idx)
{
    if (orphan_idx != SPARK_PREFIX_CACHE_NO_ENTRY && orphan_idx < cache->entry_count) {
        SparkStatus st = pfx_cancel_pending_entry(cache, &cache->entries[orphan_idx], epoch);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    if (cache->binding_hash_bucket_count != 0u)
        return pfx_rollback_hashed(cache, seq_id, epoch);
    for (uint32_t i = 0u; i < cache->sequence_binding_count; ++i) {
        SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[i];
        if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u &&
            b->sequence_id == seq_id && b->acquire_epoch == epoch) {
            SparkStatus st = pfx_release_binding(cache, b);
            if (st != SPARK_STATUS_OK)
                return st;
        }
    }
    for (uint32_t i = 0u; i < cache->entry_count; ++i) {
        SparkStatus st = pfx_cancel_pending_entry(cache, &cache->entries[i], epoch);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    return SPARK_STATUS_OK;
}

static inline uint32_t pfx_bound_hashes(SparkPrefixCache *cache,
    const SparkPrefixCacheSequenceBinding *b, uint32_t blk_tokens,
    uint64_t parent_hash, SparkPrefixEntryKey *key)
{
    if (b == 0 || b->entry_index >= cache->entry_count)
        return 0u;
    const SparkPrefixCacheEntry *e = &cache->entries[b->entry_index];
    if (e->token_count != blk_tokens || e->parent_hash != parent_hash)
        return 0u;
    key->block_hash = e->block_hash;
    key->content_hash = e->content_hash;
    return 1u;
}

static inline void pfx_sync_existing_pending(SparkPrefixCache *cache, uint64_t seq_id)
{
    if (cache->binding_hash_bucket_count != 0u) {
        uint32_t idx = cache->binding_sequence_hash_bucket_heads[pfx_bind_seq_bucket(cache, seq_id)];
        for (uint32_t vis = 0u; idx < cache->sequence_binding_count && vis < cache->sequence_binding_count; ++vis) {
            SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[idx];
            if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && b->sequence_id == seq_id &&
                b->entry_index < cache->entry_count &&
                (cache->entries[b->entry_index].flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) != 0u)
                b->flags |= SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
            idx = b->sequence_hash_next;
        }
        return;
    }
    for (uint32_t i = 0u; i < cache->sequence_binding_count; ++i) {
        SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[i];
        if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && b->sequence_id == seq_id &&
            b->entry_index < cache->entry_count &&
            (cache->entries[b->entry_index].flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) != 0u)
            b->flags |= SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
    }
}

static inline SparkStatus pfx_check_existing_entry(SparkPrefixCache *cache,
    const SparkPrefixCacheSequenceBinding *existing, const SparkPrefixEntryKey *key,
    SparkPrefixCacheEntry **entry_out)
{
    *entry_out = 0;
    if (existing == 0)
        return SPARK_STATUS_OK;
    if (existing->entry_index >= cache->entry_count)
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    SparkPrefixCacheEntry *e = &cache->entries[existing->entry_index];
    if (e->token_count != key->token_count || e->parent_hash != key->parent_hash)
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    if (e->block_hash != key->block_hash || e->content_hash != key->content_hash)
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    *entry_out = e;
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_resolve_or_install(SparkPrefixCache *cache, const SparkPrefixReserveArgs *args,
    const SparkPrefixEntryKey *key, SparkPrefixDigestSrc *digest, SparkPrefixCacheEntry **entry_out)
{
    SparkPrefixCacheEntry *e = *entry_out;
    if (e == 0 && args->allow_reuse != 0u)
        e = pfx_find_entry(cache, key, digest, 1u);
    if (e != 0) {
        if (pfx_entry_reusable(cache, e)) {
            args->reservation->cached_logical_block_count += 1u;
            args->reservation->reusable_token_count += key->token_count;
        } else if ((e->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) != 0u) {
            args->reservation->pending_logical_block_count += 1u;
        }
        *entry_out = e;
        return SPARK_STATUS_OK;
    }
    e = pfx_select_victim(cache);
    if (e == 0)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    SparkPrefixInstallSpec spec = {
        .key = *key,
        .content_digest = pfx_digest_val(digest),
        .operation_epoch = args->reservation->reservation_epoch,
        .entry_flags = SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING |
            (args->allow_reuse == 0u ? SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY : 0u),
    };
    SparkStatus st = pfx_install_entry(cache, e, &spec);
    if (st != SPARK_STATUS_OK)
        return st;
    args->reservation->pending_logical_block_count += 1u;
    cache->reserved_block_count += 1u;
    *entry_out = e;
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_reserve_step(SparkPrefixCache *cache, const SparkPrefixReserveArgs *args,
    uint32_t block_idx, uint32_t offset, uint64_t *parent_hash)
{
    uint32_t blk_tokens = pfx_min_word(cache->block_token_count, args->token_count - offset);
    SparkPrefixCacheSequenceBinding *existing = pfx_find_binding_at(cache, args->sequence_id, offset);
    SparkPrefixEntryKey key = {
        .parent_hash = *parent_hash,
        .first_token_index = offset,
        .token_count = blk_tokens,
    };
    if (offset + blk_tokens > args->verified_tokens ||
        !pfx_bound_hashes(cache, existing, blk_tokens, *parent_hash, &key)) {
        key.block_hash = SparkPrefixCacheHashBlock(&args->token_ids[offset], blk_tokens, *parent_hash);
        key.content_hash = pfx_hash_content(&args->token_ids[offset], blk_tokens);
    }
    SparkPrefixCacheEntry *entry = 0;
    SparkStatus st = pfx_check_existing_entry(cache, existing, &key, &entry);
    if (st != SPARK_STATUS_OK)
        return st;
    uint32_t had_entry = entry != 0 ? 1u : 0u;
    SparkPrefixDigestSrc digest;
    pfx_digest_from_tokens(&digest, &args->token_ids[offset], blk_tokens);
    st = pfx_resolve_or_install(cache, args, &key, &digest, &entry);
    if (st != SPARK_STATUS_OK)
        return st;
    uint32_t is_pending = (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) != 0u ? 1u : 0u;
    uint32_t orphan_idx = (had_entry == 0u && is_pending != 0u && entry->reference_count == 0u)
        ? pfx_entry_index(cache, entry)
        : SPARK_PREFIX_CACHE_NO_ENTRY;
    if (existing == 0) {
        st = pfx_acquire_for_seq(
            cache, args->sequence_id, entry, args->reservation->reservation_epoch, is_pending);
        if (st != SPARK_STATUS_OK) {
            (void)pfx_rollback_epoch(
                cache, args->sequence_id, args->reservation->reservation_epoch, orphan_idx);
            return st;
        }
    }
    if (args->reservation->logical_block_indices != 0)
        args->reservation->logical_block_indices[block_idx] = entry->logical_block_index;
    cache->tick += 1u;
    entry->last_used_tick = cache->tick;
    *parent_hash = key.block_hash;
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_reserve_valid(
    const SparkPrefixCache *cache, const SparkPrefixReserveArgs *args, uint32_t *blocks_out)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (args->token_ids == 0 || args->token_count == 0u || args->sequence_id == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    const SparkPrefixCacheReservation *res = args->reservation;
    if (res == 0 || res->abi_version != SPARK_PREFIX_CACHE_ABI_VERSION ||
        res->descriptor_bytes != SPARK_PREFIX_CACHE_RESERVATION_DESCRIPTOR_BYTES)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    uint32_t block_count = pfx_ceil_div(args->token_count, cache->block_token_count);
    if (res->logical_block_indices != 0 && res->logical_block_capacity < block_count)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    *blocks_out = block_count;
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_reserve_internal(SparkPrefixCache *cache, const SparkPrefixReserveArgs *args)
{
    uint32_t block_count = 0u;
    SparkStatus st = pfx_reserve_valid(cache, args, &block_count);
    if (st != SPARK_STATUS_OK)
        return st;
    cache->operation_epoch += 1u;
    uint64_t epoch = cache->operation_epoch;
    pfx_prepare_res_out(args->reservation, args->sequence_id, args->token_count, epoch);
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    uint32_t now_sec = pfx_now_seconds();
    for (uint32_t b = 0u; b < block_count; ++b) {
        uint32_t offset = b * cache->block_token_count;
        st = pfx_reserve_step(cache, args, b, offset, &parent_hash);
        if (st != SPARK_STATUS_OK) {
            (void)pfx_rollback_epoch(cache, args->sequence_id, epoch, SPARK_PREFIX_CACHE_NO_ENTRY);
            return st;
        }
        SparkPrefixCacheSequenceBinding *cur = pfx_find_binding_at(cache, args->sequence_id, offset);
        if (cur != 0 && cur->entry_index < cache->entry_count)
            cache->entries[cur->entry_index].used_seconds = now_sec;
    }
    pfx_sync_existing_pending(cache, args->sequence_id);
    args->reservation->reserved_token_count = args->token_count;
    args->reservation->logical_block_count = block_count;
    args->reservation->last_block_hash = parent_hash;
    return SPARK_STATUS_OK;
}

static inline void pfx_undo_preflight_entry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry, uint64_t epoch)
{
    uint32_t want = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if ((entry->flags & want) != want || entry->committed_epoch != epoch)
        return;
    entry->committed_epoch = 0u;
    SparkKvCacheArena *arena = cache->kv_cache_arena;
    if (arena == 0 || entry->logical_block_index >= arena->logical_block_count)
        return;
    SparkKvCacheBlock *blk = &arena->blocks[entry->logical_block_index];
    if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u &&
        (blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) == 0u &&
        blk->residency_reference_count == 0u) {
        if (blk->resident_slot_index < arena->resident_block_capacity)
            arena->resident_slot_logical_block_indices[blk->resident_slot_index] = SPARK_KV_CACHE_NO_BLOCK;
        blk->resident_slot_index = SPARK_KV_CACHE_NO_RESIDENT_SLOT;
        blk->key_device_address = 0u;
        blk->value_device_address = 0u;
        blk->flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
        if (arena->resident_block_count != 0u)
            arena->resident_block_count -= 1u;
    }
    blk->flags &= ~(SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID |
        SPARK_KV_CACHE_BLOCK_FLAG_DIRTY | SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED);
}

static inline SparkStatus pfx_preflight_entry(
    SparkPrefixCache *cache, SparkPrefixCacheEntry *entry, uint64_t epoch)
{
    uint32_t want = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if ((entry->flags & want) != want || entry->reservation_epoch != epoch)
        return SPARK_STATUS_OK;
    uint32_t was_res = 0u;
    if (cache->kv_cache_arena != 0 && entry->logical_block_index < cache->kv_cache_arena->logical_block_count)
        was_res = (cache->kv_cache_arena->blocks[entry->logical_block_index].flags &
            SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u ? 1u : 0u;
    SparkStatus st = pfx_mark_block_resident(cache, entry->logical_block_index);
    if (st == SPARK_STATUS_OK && was_res == 0u)
        entry->committed_epoch = epoch;
    return st;
}

static inline void pfx_publish_entry(
    SparkPrefixCache *cache, SparkPrefixCacheEntry *entry, uint64_t epoch)
{
    uint32_t want = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if ((entry->flags & want) != want || entry->reservation_epoch != epoch)
        return;
    entry->flags &= ~SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) == 0u)
        entry->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE;
    entry->committed_epoch = epoch;
    cache->committed_reserved_block_count += 1u;
}

static inline uint32_t pfx_bind_matches_epoch(
    const SparkPrefixCacheSequenceBinding *b, uint64_t seq_id, uint64_t epoch)
{
    if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) == 0u)
        return 0u;
    return b->sequence_id == seq_id && b->acquire_epoch == epoch ? 1u : 0u;
}

static inline SparkStatus pfx_commit_binding_step(SparkPrefixCache *cache,
    SparkPrefixCacheSequenceBinding *b, uint64_t seq_id, uint64_t epoch, uint32_t phase)
{
    if (!pfx_bind_matches_epoch(b, seq_id, epoch))
        return SPARK_STATUS_OK;
    if (b->entry_index >= cache->entry_count)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    SparkPrefixCacheEntry *e = &cache->entries[b->entry_index];
    if (phase == 0u)
        return pfx_preflight_entry(cache, e, epoch);
    if (phase == 1u) {
        pfx_publish_entry(cache, e, epoch);
        b->flags &= ~SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
    } else {
        pfx_undo_preflight_entry(cache, e, epoch);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_commit_pass_hashed(
    SparkPrefixCache *cache, uint64_t seq_id, uint64_t epoch, uint32_t phase)
{
    uint32_t idx = cache->binding_sequence_hash_bucket_heads[pfx_bind_seq_bucket(cache, seq_id)];
    for (uint32_t vis = 0u; idx != SPARK_PREFIX_CACHE_NO_ENTRY && vis < cache->sequence_binding_count; ++vis) {
        if (idx >= cache->sequence_binding_count)
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[idx];
        SparkStatus st = pfx_commit_binding_step(cache, b, seq_id, epoch, phase);
        if (st != SPARK_STATUS_OK)
            return st;
        idx = b->sequence_hash_next;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_commit_pass(
    SparkPrefixCache *cache, uint64_t seq_id, uint64_t epoch, uint32_t phase)
{
    if (cache->binding_hash_bucket_count != 0u)
        return pfx_commit_pass_hashed(cache, seq_id, epoch, phase);
    for (uint32_t i = 0u; i < cache->sequence_binding_count; ++i) {
        SparkStatus st = pfx_commit_binding_step(
            cache, &cache->sequence_bindings[i], seq_id, epoch, phase);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_detach_prev_partial(SparkPrefixCache *cache,
    const SparkPrefixCommitReq *req, uint32_t verified,
    SparkPrefixCacheEntry **prev_out, uint64_t *prev_epoch_out)
{
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    *prev_out = 0;
    *prev_epoch_out = 0u;
    for (uint32_t off = verified; off < req->token_count; off += cache->block_token_count) {
        SparkPrefixCacheSequenceBinding *b = pfx_find_binding_at(cache, req->sequence_id, off);
        uint32_t want = pfx_min_word(cache->block_token_count, req->token_count - off);
        if (b == 0 || b->token_count >= want)
            continue;
        if (b->entry_index >= cache->entry_count ||
            (b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING) != 0u)
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        SparkPrefixCacheEntry *prev = &cache->entries[b->entry_index];
        pfx_digest_block(&req->token_ids[off], prev->token_count, digest);
        if (!pfx_entry_committed(cache, prev) ||
            memcmp(prev->content_digest, digest, sizeof(digest)) != 0)
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        SparkStatus st = pfx_retain_block(cache, prev->logical_block_index);
        if (st != SPARK_STATUS_OK)
            return st;
        prev->reference_count += 1u;
        uint64_t pepoch = b->acquire_epoch;
        st = pfx_release_binding(cache, b);
        if (st != SPARK_STATUS_OK) {
            prev->reference_count -= 1u;
            (void)pfx_release_block_ref(cache, prev->logical_block_index);
            return st;
        }
        *prev_out = prev;
        *prev_epoch_out = pepoch;
        break;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus pfx_restore_prev_partial(SparkPrefixCache *cache, uint64_t seq_id,
    SparkPrefixCacheEntry *prev, uint64_t prev_epoch, SparkStatus status)
{
    if (prev == 0)
        return status;
    if (status != SPARK_STATUS_OK) {
        SparkStatus rst = pfx_acquire_for_seq(cache, seq_id, prev, prev_epoch, 0u);
        if (rst != SPARK_STATUS_OK)
            status = rst;
    }
    prev->reference_count -= 1u;
    SparkStatus rst = pfx_release_block_ref(cache, prev->logical_block_index);
    return rst != SPARK_STATUS_OK ? rst : status;
}

static inline SparkStatus pfx_commit_prompt_internal(
    SparkPrefixCache *cache, const SparkPrefixCommitReq *req)
{
    SparkStatus st = pfx_validate(cache);
    if (st != SPARK_STATUS_OK)
        return st;
    if (req == 0 || req->token_ids == 0 || req->token_count == 0u || req->sequence_id == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (req->lookup != 0)
        pfx_init_lookup(req->lookup, req->sequence_id, req->token_count);
    uint32_t verified = pfx_min_word(req->committed_token_count, req->token_count);
    verified -= verified % cache->block_token_count;
    SparkPrefixCacheEntry *prev = 0;
    uint64_t prev_epoch = 0u;
    st = pfx_detach_prev_partial(cache, req, verified, &prev, &prev_epoch);
    if (st != SPARK_STATUS_OK)
        return st;
    SparkPrefixCacheReservation res;
    memset(&res, 0, sizeof(res));
    res.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    res.descriptor_bytes = SPARK_PREFIX_CACHE_RESERVATION_DESCRIPTOR_BYTES;
    SparkPrefixReserveArgs rargs = {
        .sequence_id = req->sequence_id,
        .token_ids = req->token_ids,
        .reservation = &res,
        .token_count = req->token_count,
        .allow_reuse = 1u,
        .verified_tokens = verified,
    };
    st = pfx_reserve_internal(cache, &rargs);
    if (st == SPARK_STATUS_OK) {
        st = SparkPrefixCacheCommitReservation(cache, req->sequence_id, res.reservation_epoch);
        if (st != SPARK_STATUS_OK)
            (void)SparkPrefixCacheCancelReservation(cache, req->sequence_id, res.reservation_epoch);
    }
    st = pfx_restore_prev_partial(cache, req->sequence_id, prev, prev_epoch, st);
    if (st == SPARK_STATUS_OK && req->lookup != 0) {
        req->lookup->matched_token_count = req->token_count;
        req->lookup->next_token_index = req->token_count;
        req->lookup->matched_block_count = pfx_ceil_div(req->token_count, cache->block_token_count);
        req->lookup->last_block_hash = res.last_block_hash;
    }
    return st;
}

#endif
