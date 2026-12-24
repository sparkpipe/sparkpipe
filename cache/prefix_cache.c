#include "sparkpipe/spark_prefix_cache.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_kv_snapshot.h"
#include <time.h>

#include <stdlib.h>
#include <string.h>

#include "prefix_cache_helpers.h"

uint64_t SparkPrefixCacheHashBlock(const uint32_t *token_ids, uint32_t token_count, uint64_t parent_hash) {
    uint64_t hash_value;
    uint32_t token_index;

    hash_value = parent_hash ^ 1099511628211ull;
    for (token_index = 0u; token_index < token_count; ++token_index)
        hash_value = cache_mix_u_64(hash_value, (uint64_t)token_ids[token_index] + ((uint64_t)token_index << 32u));
    return cache_mix_u_64(hash_value, token_count);
}


static void cache_init_buckets_and_lists(SparkPrefixCache *cache) {
	uint32_t i;
	cache->free_entry_head = 0u;
	cache->free_binding_head = 0u;
	for (i = 0u; i < cache->entry_hash_bucket_count; ++i)
		cache->entry_hash_bucket_heads[i] = SPARK_PREFIX_CACHE_NO_ENTRY;
	for (i = 0u; i < cache->binding_hash_bucket_count; ++i) {
		cache->binding_lookup_hash_bucket_heads[i] = SPARK_PREFIX_CACHE_NO_ENTRY;
		cache->binding_sequence_hash_bucket_heads[i] = SPARK_PREFIX_CACHE_NO_ENTRY;
	}
	for (i = 0u; i < cache->entry_count; ++i) {
		SparkPrefixCacheInitializeEntry(&cache->entries[i]);
		cache->entries[i].reserved = i + 1u < cache->entry_count ? i + 1u : SPARK_PREFIX_CACHE_NO_ENTRY;
	}
	for (i = 0u; i < cache->sequence_binding_count; ++i) {
		SparkPrefixCacheInitializeBinding(&cache->sequence_bindings[i]);
		cache->sequence_bindings[i].reserved =
			i + 1u < cache->sequence_binding_count ? i + 1u : SPARK_PREFIX_CACHE_NO_ENTRY;
	}
}

SparkStatus SparkPrefixCacheInitialize(
	SparkPrefixCache *cache, const SparkPrefixCacheConfiguration *cfg) {
	PrefixLayoutSpec spec;
	if (!cache || !cfg || cfg->abi_version != SPARK_PREFIX_CACHE_ABI_VERSION ||
		cfg->descriptor_bytes != SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	spec.block_token_count = cfg->block_token_count;
	spec.entry_count = cfg->entry_count;
	spec.logical_block_count = cfg->logical_block_count;
	spec.sequence_binding_count = cfg->sequence_binding_count;
	spec.entries = cfg->entries;
	spec.sequence_bindings = cfg->sequence_bindings;
	spec.entry_hash_bucket_count = cfg->entry_hash_bucket_count;
	spec.entry_hash_bucket_heads = cfg->entry_hash_bucket_heads;
	spec.binding_hash_bucket_count = cfg->binding_hash_bucket_count;
	spec.binding_lookup_heads = cfg->binding_lookup_hash_bucket_heads;
	spec.binding_sequence_heads = cfg->binding_sequence_hash_bucket_heads;
	if (!SparkPrefixCacheLayoutValid(&spec)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!cfg->kv_cache_arena && cfg->logical_block_count < cfg->entry_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cfg->kv_cache_arena && (cfg->kv_cache_arena->logical_block_count < cfg->logical_block_count ||
		cfg->kv_cache_arena->block_token_count != cfg->block_token_count))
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
	cache_init_buckets_and_lists(cache);
	return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheProbePrompt(SparkPrefixCache *cache, uint64_t sequence_id, const uint32_t *token_ids,
    uint32_t token_count, SparkPrefixCacheLookup *lookup) {
    SparkPrefixCacheWalk walk = {0};
    SparkPrefixCacheEntry *entry;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || lookup == 0 || token_count == 0u || sequence_id == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixCacheInitializeLookup(lookup,sequence_id,token_count);
    cache->lookup_count++;
    for (;;) {
        entry = SparkPrefixCacheWalkNext(cache, token_ids, token_count, &walk);
        if (!entry) break;
        lookup->logical_block_index = entry->logical_block_index;
        lookup->last_block_hash = entry->block_hash;
    }
    lookup->matched_token_count = lookup->next_token_index = walk.token_offset;
    lookup->matched_block_count = walk.matched_block_count;
    if (walk.token_offset != 0u)
        cache->hit_count++;
    else
        cache->miss_count++;
    return SPARK_STATUS_OK;
}

SparkStatus SparkProbeLogicalBlockTable(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t token_count, uint32_t *logical_block_indices, uint32_t logical_block_capacity,
    uint32_t *matched_token_count_out, uint32_t *logical_block_count_out) {
    uint32_t logical_block_count;
    SparkPrefixCacheWalk walk;
    SparkPrefixCacheEntry *entry;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u || logical_block_indices == 0 || matched_token_count_out == 0 ||
        logical_block_count_out == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }

    *matched_token_count_out = 0u;
    *logical_block_count_out = 0u;
    logical_block_count = 0u;
    memset(&walk, 0, sizeof(walk));
    for (;;) {
        entry = SparkPrefixCacheWalkNext(cache, token_ids, token_count, &walk);
        if (!entry) break;
        if (logical_block_count >= logical_block_capacity) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        logical_block_indices[logical_block_count] = entry->logical_block_index;
        logical_block_count += 1u;
    }

    *matched_token_count_out = walk.token_offset;
    *logical_block_count_out = logical_block_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixPrefixPrefetchSources(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t token_count,
    SparkKvCachePrefetchSourceBlock *source_blocks, uint32_t source_block_capacity,
    uint32_t *matched_token_count_out, uint32_t *source_block_count_out) {
    uint32_t source_block_count;
    SparkPrefixCacheWalk walk;
    SparkPrefixCacheEntry *entry;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u || source_blocks == 0 || matched_token_count_out == 0 ||
        source_block_count_out == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }

    *matched_token_count_out = 0u;
    *source_block_count_out = 0u;
    source_block_count = 0u;
    memset(&walk, 0, sizeof(walk));
    for (;;) {
        entry = SparkPrefixCacheWalkNext(cache, token_ids, token_count, &walk);
        if (!entry) break;
        if (source_block_count >= source_block_capacity) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        status = fill_prefetch_source_block(cache, entry, &source_blocks[source_block_count]);
        if (status != SPARK_STATUS_OK) return status;
        source_block_count += 1u;
    }

    *matched_token_count_out = walk.token_offset;
    *source_block_count_out = source_block_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixResetLookaheadProtection(SparkPrefixCache *cache) {
    uint32_t entry_index;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;

    cache->lookahead_protection_epoch += 1u;
    if (cache->lookahead_protection_epoch == 0u) {
        cache->lookahead_protection_epoch = 1u;
        for (entry_index = 0u; entry_index < cache->entry_count; ++entry_index) {
            cache->entries[entry_index].lookahead_protection_epoch = 0u;
            cache->entries[entry_index].lookahead_priority = 0u;
            cache->entries[entry_index].lookahead_request_count = 0u;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixProtectPromptLookahead(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t token_count, uint32_t demand_weight, uint32_t *protected_token_count_out,
    uint32_t *protected_block_count_out) {
    SparkPrefixCacheWalk walk = {0};
    SparkPrefixCacheEntry *entry;
    uint32_t protected_block_count;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u || protected_token_count_out == 0 || protected_block_count_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cache->lookahead_protection_epoch == 0u) {
        status = SparkPrefixResetLookaheadProtection(cache);
        if (status != SPARK_STATUS_OK) return status;
    }

    protected_block_count = 0u;
    for (;;) {
        entry = SparkPrefixCacheWalkNext(cache, token_ids, token_count, &walk);
        if (!entry) break;
        if (entry->lookahead_protection_epoch != cache->lookahead_protection_epoch) {
            entry->lookahead_protection_epoch = cache->lookahead_protection_epoch;
            entry->lookahead_priority = demand_weight;
            entry->lookahead_request_count = 1u;
            cache->lookahead_protected_block_count += 1u;
        } else {
            if (demand_weight > entry->lookahead_priority)
                entry->lookahead_priority = demand_weight;
            if (entry->lookahead_request_count != UINT32_MAX)
                entry->lookahead_request_count += 1u;
        }
        protected_block_count += 1u;
    }

    *protected_block_count_out = protected_block_count;
    *protected_token_count_out = walk.token_offset;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheLookupPrompt(SparkPrefixCache *cache, uint64_t sequence_id, const uint32_t *token_ids,
    uint32_t token_count, SparkPrefixCacheLookup *lookup) {
    SparkPrefixCacheLookup probe;
    SparkPrefixCacheWalk walk = {0};
    SparkPrefixCacheEntry *entry;
    uint64_t operation_epoch;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u || sequence_id == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixCacheInitializeLookup(&probe, sequence_id, token_count);
    cache->lookup_count++;
    cache->operation_epoch += 1u;
    operation_epoch = cache->operation_epoch;
    for (;;) {
        entry = SparkPrefixCacheWalkNext(cache, token_ids, token_count, &walk);
        if (!entry) break;
        status = acquire_entry_for_sequence(cache, sequence_id, entry, operation_epoch, 0u);
        if (status != SPARK_STATUS_OK) {
            cache->hit_count++;
            SparkPrefixCacheRollbackEpoch(cache, sequence_id, operation_epoch);
            return status;
        }
        probe.logical_block_index = entry->logical_block_index;
        probe.last_block_hash = entry->block_hash;
    }
    probe.matched_token_count = probe.next_token_index = walk.token_offset;
    probe.matched_block_count = walk.matched_block_count;
    if (walk.token_offset != 0u) {
        cache->hit_count++;
    } else {
        cache->miss_count++;
    }
    if (lookup != 0)
        *lookup = probe;
    return SPARK_STATUS_OK;
}

static uint32_t cache_bound_block_hashes(SparkPrefixCache *cache,
    const SparkPrefixCacheSequenceBinding *binding, uint32_t block_token_count,
    uint64_t parent_hash, uint64_t *block_hash, uint64_t *content_hash) {
    const SparkPrefixCacheEntry *entry;
    if (binding == 0 || binding->entry_index >= cache->entry_count) return 0u;
    entry = &cache->entries[binding->entry_index];
    if (entry->token_count != block_token_count || entry->parent_hash != parent_hash) return 0u;
    *block_hash = entry->block_hash;
    *content_hash = entry->content_hash;
    return 1u;
}

typedef struct PrefixReserveCtx {
	uint64_t sequence_id;
	uint64_t operation_epoch;
	const uint32_t *token_ids;
	uint32_t token_count;
	uint32_t allow_cross_sequence_reuse;
	uint32_t verified_token_count;
	uint32_t now_seconds;
	uint64_t parent_hash;
	uint32_t token_offset;
} PrefixReserveCtx;

static SparkStatus cache_install_reserved_block(
	SparkPrefixCache *cache, const PrefixReserveCtx *ctx,
	const PrefixEntryKey *key, SparkPrefixCacheDigestSource *dig,
	SparkPrefixCacheEntry **entry_out) {
	PrefixInstallSpec spec;
	SparkPrefixCacheEntry *entry = SparkPrefixCacheSelectVictim(cache);
	SparkStatus st;
	if (!entry) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	spec.key = *key;
	spec.content_digest = SparkPrefixCacheDigestValue(dig);
	spec.entry_flags = SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING |
		(ctx->allow_cross_sequence_reuse ? 0u : SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY);
	spec.operation_epoch = ctx->operation_epoch;
	st = SparkPrefixCacheInstallEntry(cache, entry, &spec);
	if (st != SPARK_STATUS_OK) return st;
	cache->reserved_block_count += 1u;
	*entry_out = entry;
	return SPARK_STATUS_OK;
}

static SparkStatus cache_reserve_one_block(
	SparkPrefixCache *cache, PrefixReserveCtx *ctx,
	SparkPrefixCacheReservation *res, uint32_t block_index) {
	uint32_t btok = cache_minimum_u_32(cache->block_token_count, ctx->token_count - ctx->token_offset);
	SparkPrefixCacheSequenceBinding *eb = binding_at_token_offset(cache, ctx->sequence_id, ctx->token_offset);
	SparkPrefixCacheEntry *entry = 0;
	SparkPrefixCacheDigestSource dig;
	PrefixEntryKey key = {ctx->parent_hash, 0u, 0u, ctx->token_offset, btok};
	uint32_t pending;
	SparkStatus st;
	const uint32_t *blk = &ctx->token_ids[ctx->token_offset];
	if (ctx->token_offset + btok > ctx->verified_token_count ||
		!cache_bound_block_hashes(cache, eb, btok, ctx->parent_hash, &key.block_hash, &key.content_hash)) {
		key.block_hash = SparkPrefixCacheHashBlock(blk, btok, ctx->parent_hash);
		key.content_hash = cache_hash_block_content(blk, btok);
	}
	cache_digest_from_tokens(&dig, blk, btok);
	if (eb && eb->entry_index < cache->entry_count) {
		entry = &cache->entries[eb->entry_index];
		if (entry->token_count != btok || entry->parent_hash != key.parent_hash)
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		if (entry->block_hash != key.block_hash || entry->content_hash != key.content_hash)
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (!entry && ctx->allow_cross_sequence_reuse)
		entry = SparkPrefixCacheFindEntry(cache, &key, &dig, 1u);
	if (!entry) {
		st = cache_install_reserved_block(cache, ctx, &key, &dig, &entry);
		if (st != SPARK_STATUS_OK) return st;
		res->pending_logical_block_count += 1u;
	} else if (cache_entry_is_reusable(cache, entry)) {
		res->cached_logical_block_count += 1u;
		res->reusable_token_count += btok;
	} else if (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) {
		res->pending_logical_block_count += 1u;
	}
	pending = (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) != 0u;
	if (eb) {
		if (pending) eb->flags |= SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
	} else {
		st = acquire_entry_for_sequence(cache, ctx->sequence_id, entry, ctx->operation_epoch, pending);
		if (st != SPARK_STATUS_OK) return st;
	}
	if (res->logical_block_indices) res->logical_block_indices[block_index] = entry->logical_block_index;
	cache->tick += 1u;
	entry->last_used_tick = cache->tick;
	entry->used_seconds = ctx->now_seconds;
	ctx->parent_hash = key.block_hash;
	ctx->token_offset += btok;
	return SPARK_STATUS_OK;
}

static SparkStatus cache_reserve_prompt_internal(
	SparkPrefixCache *cache, PrefixReserveCtx *ctx, SparkPrefixCacheReservation *res) {
	uint32_t block_count, i;
	SparkStatus st = SparkPrefixCacheValidate(cache);
	if (st != SPARK_STATUS_OK) return st;
	if (!ctx->token_ids || !ctx->token_count || !ctx->sequence_id || !res)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (res->abi_version != SPARK_PREFIX_CACHE_ABI_VERSION ||
		res->descriptor_bytes != SPARK_PREFIX_CACHE_RESERVATION_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block_count = SparkCeilDivWord(ctx->token_count, cache->block_token_count);
	if (res->logical_block_indices && res->logical_block_capacity < block_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	cache->operation_epoch += 1u;
	ctx->operation_epoch = cache->operation_epoch;
	cache_prepare_reservation_output(res, ctx->sequence_id, ctx->token_count, ctx->operation_epoch);
	ctx->parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
	ctx->token_offset = 0u;
	ctx->now_seconds = SparkPrefixCacheNowSeconds();
	for (i = 0u; i < block_count; ++i) {
		st = cache_reserve_one_block(cache, ctx, res, i);
		if (st != SPARK_STATUS_OK) {
			SparkPrefixCacheRollbackEpoch(cache, ctx->sequence_id, ctx->operation_epoch);
			return st;
		}
	}
	res->reserved_token_count = ctx->token_count;
	res->logical_block_count = block_count;
	res->last_block_hash = ctx->parent_hash;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkPrefixCacheCommitEntry(SparkPrefixCache *cache,
    SparkPrefixCacheEntry *entry, uint64_t reservation_epoch) {
    SparkStatus status;

    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u ||
        (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) == 0u || entry->reservation_epoch != reservation_epoch) {
        return SPARK_STATUS_OK;
    }
    status = mark_logical_block_resident(cache, entry->logical_block_index);
    if (status != SPARK_STATUS_OK) return status;
    entry->flags &= ~SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) == 0u) {
        entry->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE;
    } else {
        entry->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY;
    }
    entry->committed_epoch = reservation_epoch;
    cache->committed_reserved_block_count += 1u;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheCommitReservation(SparkPrefixCache *cache, uint64_t sequence_id,
	uint64_t reservation_epoch) {
    uint32_t binding_index,entry_index,visited;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (sequence_id == 0u || reservation_epoch == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cache->binding_hash_bucket_count != 0u) {
        binding_index = cache->binding_sequence_hash_bucket_heads[
            cache_binding_sequence_bucket(cache, sequence_id)];
        for (visited = 0u;
             binding_index != SPARK_PREFIX_CACHE_NO_ENTRY && visited < cache->sequence_binding_count;
             ++visited) {
            SparkPrefixCacheSequenceBinding *binding;

            if (binding_index >= cache->sequence_binding_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
            binding = &cache->sequence_bindings[binding_index];
            if ((binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && binding->sequence_id == sequence_id &&
                binding->acquire_epoch == reservation_epoch) {
                if (binding->entry_index >= cache->entry_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
                status = SparkPrefixCacheCommitEntry(cache, &cache->entries[binding->entry_index], reservation_epoch);
                if (status != SPARK_STATUS_OK) return status;
                binding->flags &= ~SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
            }
            binding_index = binding->sequence_hash_next;
        }
        return SPARK_STATUS_OK;
    }
    for (entry_index = 0u; entry_index < cache->entry_count; ++entry_index) {
        SparkPrefixCacheEntry *entry;

        entry = &cache->entries[entry_index];
        status = SparkPrefixCacheCommitEntry(cache, entry, reservation_epoch);
        if (status != SPARK_STATUS_OK) return status;
    }
    for (binding_index = 0u;
         binding_index < cache->sequence_binding_count;
         ++binding_index) {
        SparkPrefixCacheSequenceBinding *binding;

        binding = &cache->sequence_bindings[binding_index];
        if ((binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && binding->sequence_id == sequence_id &&
            binding->acquire_epoch == reservation_epoch) {
            binding->flags &= ~SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheCancelReservation(SparkPrefixCache *cache, uint64_t sequence_id,
	uint64_t reservation_epoch) {
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (sequence_id == 0u || reservation_epoch == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SparkPrefixCacheRollbackEpoch(cache, sequence_id, reservation_epoch);
}

static SparkStatus cache_detach_short_binding(
	SparkPrefixCache *cache, uint64_t seq_id, const uint32_t *toks,
	uint32_t verified_end, uint32_t token_count,
	SparkPrefixCacheEntry **prev_out, uint64_t *prev_epoch_out) {
	uint32_t offset;
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	for (offset = verified_end; offset < token_count; offset += cache->block_token_count) {
		SparkPrefixCacheSequenceBinding *b = binding_at_token_offset(cache, seq_id, offset);
		SparkPrefixCacheEntry *prev;
		SparkStatus st;
		if (!b || b->token_count >= cache_minimum_u_32(cache->block_token_count, token_count - offset))
			continue;
		if (b->entry_index >= cache->entry_count || (b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING))
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		prev = &cache->entries[b->entry_index];
		SparkPrefixCacheDigestBlock(&toks[offset], prev->token_count, digest);
		if (!cache_entry_is_committed(cache, prev) || memcmp(prev->content_digest, digest, sizeof(digest)))
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		st = cache_retain_logical_block(cache, prev->logical_block_index);
		if (st != SPARK_STATUS_OK) return st;
		prev->reference_count++;
		*prev_epoch_out = b->acquire_epoch;
		st = SparkPrefixCacheReleaseBinding(cache, b);
		if (st != SPARK_STATUS_OK) {
			prev->reference_count--;
			(void)release_logical_block_reference(cache, prev->logical_block_index);
			return st;
		}
		*prev_out = prev;
		break;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus cache_commit_prompt_internal(
	SparkPrefixCache *cache, uint64_t seq_id, const uint32_t *toks,
	uint32_t verified_count, uint32_t token_count, SparkPrefixCacheLookup *lookup) {
	SparkPrefixCacheReservation res;
	SparkPrefixCacheEntry *prev = 0;
	uint64_t prev_epoch = 0u;
	PrefixReserveCtx ctx;
	SparkStatus st = SparkPrefixCacheValidate(cache), rst;
	if (st != SPARK_STATUS_OK) return st;
	if (!toks || !token_count || !seq_id) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (lookup) SparkPrefixCacheInitializeLookup(lookup, seq_id, token_count);
	if (verified_count > token_count) verified_count = token_count;
	verified_count -= verified_count % cache->block_token_count;
	st = cache_detach_short_binding(cache, seq_id, toks, verified_count, token_count, &prev, &prev_epoch);
	if (st != SPARK_STATUS_OK) return st;
	memset(&res, 0, sizeof(res));
	res.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	res.descriptor_bytes = SPARK_PREFIX_CACHE_RESERVATION_DESCRIPTOR_BYTES;
	ctx = (PrefixReserveCtx){seq_id, 0u, toks, token_count, 1u, verified_count, 0u, 0u, 0u};
	st = cache_reserve_prompt_internal(cache, &ctx, &res);
	if (st == SPARK_STATUS_OK) {
		st = SparkPrefixCacheCommitReservation(cache, seq_id, res.reservation_epoch);
		if (st != SPARK_STATUS_OK)
			(void)SparkPrefixCacheCancelReservation(cache, seq_id, res.reservation_epoch);
	}
	if (prev) {
		if (st != SPARK_STATUS_OK) {
			rst = acquire_entry_for_sequence(cache, seq_id, prev, prev_epoch, 0u);
			if (rst != SPARK_STATUS_OK) st = rst;
		}
		prev->reference_count--;
		rst = release_logical_block_reference(cache, prev->logical_block_index);
		if (rst != SPARK_STATUS_OK) st = rst;
	}
	if (st == SPARK_STATUS_OK && lookup) {
		lookup->matched_token_count = lookup->next_token_index = token_count;
		lookup->matched_block_count = SparkCeilDivWord(token_count, cache->block_token_count);
		lookup->last_block_hash = res.last_block_hash;
	}
	return st;
}

SparkStatus SparkPrefixCacheCommitPrompt(SparkPrefixCache *cache, uint64_t sequence_id, const uint32_t *token_ids,
    uint32_t token_count, SparkPrefixCacheLookup *lookup) {
    return cache_commit_prompt_internal(cache,sequence_id,token_ids,0u,token_count,lookup);
}

SparkStatus SparkPrefixCommitPromptAfter(SparkPrefixCache *cache, uint64_t sequence_id, const uint32_t *token_ids,
    uint32_t committed_token_count, uint32_t token_count, SparkPrefixCacheLookup *lookup) {
    return cache_commit_prompt_internal(cache,sequence_id,token_ids,committed_token_count,token_count,lookup);
}

SparkStatus SparkPrefixLogicalBlockTable(SparkPrefixCache *cache, uint64_t sequence_id, uint32_t token_count,
    uint32_t *logical_block_indices, uint32_t logical_block_capacity, uint32_t *logical_block_count_out) {
    uint32_t block_count;
    uint32_t block_index;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (sequence_id == 0u || token_count == 0u || logical_block_indices == 0 || logical_block_count_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    block_count = SparkCeilDivWord(token_count, cache->block_token_count);
    if (logical_block_capacity < block_count) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (block_index = 0u; block_index < block_count; ++block_index) {
        SparkPrefixCacheSequenceBinding *binding;
        uint32_t required_block_token_count;
        uint32_t token_offset;

        token_offset = block_index * cache->block_token_count;
        required_block_token_count = cache_minimum_u_32(cache->block_token_count, token_count - token_offset);

        binding = binding_at_token_offset(cache, sequence_id, token_offset);
        if (binding == 0 || binding->token_count < required_block_token_count)
            SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
        logical_block_indices[block_index] = binding->logical_block_index;
    }
    *logical_block_count_out = block_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheReleaseSequence(SparkPrefixCache *cache, uint64_t sequence_id) {
    uint32_t binding_index,entry_index,next_binding_index,visited;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (sequence_id == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cache->binding_hash_bucket_count != 0u) {
        binding_index = cache->binding_sequence_hash_bucket_heads[
            cache_binding_sequence_bucket(cache, sequence_id)];
        for (visited = 0u;
             binding_index != SPARK_PREFIX_CACHE_NO_ENTRY && visited < cache->sequence_binding_count;
             ++visited) {
            SparkPrefixCacheEntry *entry;
            SparkPrefixCacheSequenceBinding *binding;

            if (binding_index >= cache->sequence_binding_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
            binding = &cache->sequence_bindings[binding_index];
            next_binding_index = binding->sequence_hash_next;
            if ((binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && binding->sequence_id == sequence_id) {
                entry_index = binding->entry_index;
                status = SparkPrefixCacheReleaseBinding(cache, binding);
                if (status != SPARK_STATUS_OK) return status;
                entry = &cache->entries[entry_index];
                if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u &&
                    (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE) == 0u && entry->reference_count == 0u) {
                    status = SparkPrefixCacheInvalidateEntry(cache, entry);
                    if (status != SPARK_STATUS_OK) return status;
                }
            }
            binding_index = next_binding_index;
        }
        return SPARK_STATUS_OK;
    }
    for (binding_index = 0u;
         binding_index < cache->sequence_binding_count;
         ++binding_index) {
        SparkPrefixCacheSequenceBinding *binding;

        binding = &cache->sequence_bindings[binding_index];
        if ((binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && binding->sequence_id == sequence_id) {
            status = SparkPrefixCacheReleaseBinding(cache, binding);
            if (status != SPARK_STATUS_OK) return status;
        }
    }
    for (entry_index = 0u; entry_index < cache->entry_count; ++entry_index) {
        SparkPrefixCacheEntry *entry;

        entry = &cache->entries[entry_index];
        if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u &&
            (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE) == 0u && entry->reference_count == 0u) {
            status = SparkPrefixCacheInvalidateEntry(cache, entry);
            if (status != SPARK_STATUS_OK) return status;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheTombstonePrompt(SparkPrefixCache *cache,const uint32_t *token_ids,uint32_t token_count) {
    SparkPrefixCacheWalk walk = {0};
    SparkPrefixCacheEntry *entry,*terminal = 0;
    SparkStatus status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return(status);
    if (token_ids == 0 || token_count == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    while ((entry = cache_walk_next_bounded(cache,token_ids,token_count,&walk)) != 0)
        terminal = entry;
    if (terminal == 0 || walk.token_offset != token_count) return(SPARK_STATUS_NOT_FOUND);
    terminal->flags = (terminal->flags & ~SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE) | SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE;
    return(terminal->reference_count == 0u ? SparkPrefixCacheInvalidateEntry(cache,terminal) : SPARK_STATUS_OK);
}

SparkStatus SparkPrefixCacheReset(SparkPrefixCache *cache) {
    uint32_t binding_index,bucket_index,entry_index;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    for (entry_index = 0u; entry_index < cache->entry_count; ++entry_index) {
        SparkPrefixCacheInitializeEntry(&cache->entries[entry_index]);
        cache->entries[entry_index].reserved = entry_index + 1u < cache->entry_count
                ? entry_index + 1u
                : SPARK_PREFIX_CACHE_NO_ENTRY;
    }
    for (binding_index = 0u;
         binding_index < cache->sequence_binding_count;
         ++binding_index) {
        SparkPrefixCacheInitializeBinding(&cache->sequence_bindings[binding_index]);
        cache->sequence_bindings[binding_index].reserved = binding_index + 1u < cache->sequence_binding_count
                ? binding_index + 1u
                : SPARK_PREFIX_CACHE_NO_ENTRY;
    }
    for (bucket_index = 0u;
         bucket_index < cache->entry_hash_bucket_count;
         ++bucket_index) {
        cache->entry_hash_bucket_heads[bucket_index] = SPARK_PREFIX_CACHE_NO_ENTRY;
    }
    for (bucket_index = 0u;
         bucket_index < cache->binding_hash_bucket_count;
         ++bucket_index) {
        cache->binding_lookup_hash_bucket_heads[bucket_index] = SPARK_PREFIX_CACHE_NO_ENTRY;
        cache->binding_sequence_hash_bucket_heads[bucket_index] = SPARK_PREFIX_CACHE_NO_ENTRY;
    }
    if (cache->kv_cache_arena != 0) {
        status = SparkKvCacheArenaReset(cache->kv_cache_arena);
        if (status != SPARK_STATUS_OK) return status;
    }
    cache->tick = 0u;
    cache->free_entry_head = 0u;
    cache->free_binding_head = 0u;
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
    return SPARK_STATUS_OK;
}

static int32_t SparkPrefixCacheRecordCompare(const void *left, const void *right) {
    const SparkPrefixCacheCommittedRecord *a = left;
    const SparkPrefixCacheCommittedRecord *b = right;
    return a->first_token_index < b->first_token_index ? -1 : (a->first_token_index > b->first_token_index ? 1 : 0);
}

static SparkPrefixCacheEntry *cache_find_prompt_block(
	SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_offset,
	uint32_t block_tokens, uint64_t parent_hash, uint64_t *block_hash_out) {
	PrefixEntryKey key;
	SparkPrefixCacheDigestSource digest;
	key.parent_hash = parent_hash;
	key.block_hash = SparkPrefixCacheHashBlock(&token_ids[token_offset], block_tokens, parent_hash);
	key.content_hash = cache_hash_block_content(&token_ids[token_offset], block_tokens);
	key.first_token_index = token_offset;
	key.token_count = block_tokens;
	cache_digest_from_tokens(&digest, &token_ids[token_offset], block_tokens);
	if (block_hash_out) *block_hash_out = key.block_hash;
	return SparkPrefixCacheFindEntry(cache, &key, &digest, 1u);
}

SparkStatus SparkPrefixCacheMarkResume(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count) {
    SparkPrefixCacheEntry *entry = 0,*parent = 0;
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH,block_hash;
    uint32_t token_offset;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (token_offset = 0u; token_offset < token_count; token_offset += cache->block_token_count) {
        parent = entry;
        entry = cache_find_prompt_block(cache, token_ids, token_offset,
            cache_minimum_u_32(cache->block_token_count, token_count - token_offset), parent_hash, &block_hash);
        if (entry == 0) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
        parent_hash = block_hash;
    }
    entry->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
    if (entry->token_count < cache->block_token_count && parent != 0)
        parent->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheClearResume(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count) {
    SparkPrefixCacheEntry *entry = 0;
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH,block_hash;
    uint32_t token_offset;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (token_offset = 0u; token_offset < token_count; token_offset += cache->block_token_count) {
        entry = cache_find_prompt_block(cache, token_ids, token_offset,
            cache_minimum_u_32(cache->block_token_count, token_count - token_offset), parent_hash, &block_hash);
        if (entry == 0) return SPARK_STATUS_NOT_FOUND;
        parent_hash = block_hash;
    }
    entry->flags &= ~SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheSupersedeResume(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count,
    uint32_t recent_count, uint32_t anchor_token_count, uint32_t *superseded_out) {
    SparkPrefixCacheEntry *entry,*victim,*kept[SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM];
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH,block_hash;
    uint32_t kept_end[SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM];
    uint32_t token_offset,limit,window,held = 0u,head = 0u,victim_end,superseded = 0u;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (!token_ids || !token_count || !recent_count ||
        recent_count > SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM ||
        anchor_token_count == 0u || anchor_token_count % cache->block_token_count != 0u || superseded_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    window = recent_count - 1u;
    limit = (token_count - 1u) / cache->block_token_count * cache->block_token_count;
    for (token_offset = 0u; token_offset < limit; token_offset += cache->block_token_count) {
        entry = cache_find_prompt_block(
            cache, token_ids, token_offset, cache->block_token_count, parent_hash, &block_hash);
        if (entry == 0) break;
        parent_hash = block_hash;
        if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) == 0u) continue;
        victim = entry;
        victim_end = token_offset + cache->block_token_count;
        if (window != 0u && held < window) {
            kept[held] = entry;
            kept_end[held++] = victim_end;
            continue;
        }
        if (window != 0u) {
            victim = kept[head];
            victim_end = kept_end[head];
            kept[head] = entry;
            kept_end[head] = token_offset + cache->block_token_count;
            head = (head + 1u) % window;
        }
        if (victim_end % anchor_token_count != 0u) {
            victim->flags &= ~SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
            superseded++;
        }
    }
    *superseded_out = superseded;
    return SPARK_STATUS_OK;
}

static uint32_t cache_resume_in_block(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_offset,
    uint32_t longest, uint64_t parent_hash) {
    SparkPrefixCacheEntry *entry;
    SparkPrefixCacheDigestSource digest;
    uint64_t block_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    uint64_t content_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    uint64_t block_hash,content_hash;
    uint32_t block_tokens;

    if (longest == 0u) return 0u;
    cache_hash_prefix_states(&token_ids[token_offset], longest, parent_hash, block_states, content_states);
    for (block_tokens = longest; block_tokens != 0u; block_tokens--) {
        block_hash = cache_mix_u_64(block_states[block_tokens], block_tokens);
        content_hash = cache_mix_u_64(content_states[block_tokens], block_tokens);
        cache_digest_from_tokens(&digest, &token_ids[token_offset], block_tokens);
        entry = SparkPrefixCacheFindEntry(cache,
            &(PrefixEntryKey){parent_hash, block_hash, content_hash, token_offset, block_tokens},
            &digest, 1u);
        if (entry != 0 && (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u)
            return token_offset + block_tokens;
    }
    return 0u;
}

uint32_t SparkPrefixResumeTokenCount(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t matched_token_count) {
    SparkPrefixCacheEntry *entry,*parent_entry = 0,*last_parent_entry = 0;
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH,block_hash,last_parent = 0u;
    uint32_t token_offset,block_tokens,child_offset,found,resume = 0u,last_offset = 0u,last_tokens = 0u;

    if (SparkPrefixCacheValidate(cache) != SPARK_STATUS_OK || token_ids == 0) return 0u;
    for (token_offset = 0u; token_offset < matched_token_count; token_offset += cache->block_token_count) {
        block_tokens = cache_minimum_u_32(cache->block_token_count, matched_token_count - token_offset);
        entry = cache_find_prompt_block(cache, token_ids, token_offset, block_tokens, parent_hash, &block_hash);
        if (entry == 0) break;
        if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u)
            resume = token_offset + block_tokens;
        child_offset = token_offset + block_tokens;
        if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD) != 0u && child_offset < matched_token_count) {
            found = cache_resume_in_block(cache, token_ids, child_offset,
                cache_minimum_u_32(cache->block_token_count - 1u, matched_token_count - child_offset), block_hash);
            resume = found > resume ? found : resume;
        }
        last_parent = parent_hash;
        last_parent_entry = parent_entry;
        last_offset = token_offset;
        last_tokens = block_tokens;
        parent_entry = entry;
        parent_hash = block_hash;
    }
    if (resume < last_offset + last_tokens && last_tokens > 1u && (last_offset == 0u || last_parent_entry == 0 ||
         (last_parent_entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD) != 0u)) {
        found = cache_resume_in_block(cache, token_ids, last_offset, last_tokens - 1u, last_parent);
        resume = found > resume ? found : resume;
    }
    return resume;
}

SparkStatus SparkPrefixCacheExportCommitted(
    const SparkPrefixCache *cache, SparkPrefixCacheCommittedRecord *records,
    uint32_t record_capacity, uint32_t *record_count_out) {
    uint32_t entry_index, entry_limit, count = 0u;
    SparkStatus status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) { return status; }
    if (record_count_out == 0 || (record_capacity != 0u && records == 0)) { SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
    *record_count_out = 0u;
    entry_limit = cache_entry_scan_limit(cache);
    for (entry_index = 0u; entry_index < entry_limit; ++entry_index) {
        const SparkPrefixCacheEntry *entry = &cache->entries[entry_index];
        if (cache_entry_is_reusable(cache, entry) == 0u ||
            (entry->flags & (SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY | SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE)) != 0u) {
            continue;
        }
        if (count == record_capacity) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        records[count].first_token_index = entry->first_token_index;
        records[count].token_count = entry->token_count;
        records[count].parent_hash = entry->parent_hash;
        records[count].block_hash = entry->block_hash;
        records[count].content_hash = entry->content_hash;
        memcpy(records[count].content_digest, entry->content_digest, SPARK_SHA256_DIGEST_BYTES);
        records[count].flags = entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
        records[count].used_seconds = entry->used_seconds;
        count++;
    }
    if (count != 0u)
        qsort(records, count, sizeof(records[0]), SparkPrefixCacheRecordCompare);
    *record_count_out = count;
    return SPARK_STATUS_OK;
}

static uint32_t cache_import_one_record(
	SparkPrefixCache *cache, SparkPrefixCacheParentIndex *parents,
	const SparkPrefixCacheCommittedRecord *rec) {
	SparkPrefixCacheEntry *entry, *parent = 0;
	SparkPrefixCacheDigestSource dig;
	PrefixInstallSpec spec;
	uint64_t epoch;
	cache_digest_from_value(&dig, rec->content_digest);
	if (!rec->token_count || rec->token_count > cache->block_token_count ||
		(rec->first_token_index % cache->block_token_count) != 0u) return 0u;
	if ((rec->flags & ~SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u || !rec->used_seconds ||
		cache->free_entry_head == SPARK_PREFIX_CACHE_NO_ENTRY) return 0u;
	spec.key = (PrefixEntryKey){rec->parent_hash, rec->block_hash, rec->content_hash,
		rec->first_token_index, rec->token_count};
	if (SparkPrefixCacheFindEntry(cache, &spec.key, &dig, 0u) != 0) return 0u;
	if (rec->first_token_index != 0u) {
		parent = SparkPrefixCacheFindParent(parents, cache, rec);
		if (!parent) return 0u;
	}
	entry = &cache->entries[cache->free_entry_head];
	epoch = ++cache->operation_epoch;
	spec.content_digest = rec->content_digest;
	spec.entry_flags = SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE | rec->flags;
	spec.operation_epoch = epoch;
	if (SparkPrefixCacheInstallEntry(cache, entry, &spec) != SPARK_STATUS_OK) return 0u;
	entry->committed_epoch = epoch;
	entry->used_seconds = rec->used_seconds;
	if ((rec->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) &&
		rec->token_count < cache->block_token_count && parent) {
		parent->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD;
	}
	cache_parent_index_add(parents, cache, (uint32_t)(entry - cache->entries));
	return 1u;
}

SparkStatus SparkPrefixCacheImportCommitted(
	SparkPrefixCache *cache, const SparkPrefixCacheCommittedRecord *records,
	uint32_t record_count, uint32_t *imported_out, uint32_t *skipped_out) {
	uint32_t i, imported = 0u, skipped = 0u;
	SparkPrefixCacheParentIndex parents;
	SparkStatus st = SparkPrefixCacheValidate(cache);
	if (st != SPARK_STATUS_OK) return st;
	if ((record_count && !records) || !imported_out || !skipped_out)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!record_count) {
		*imported_out = 0u;
		*skipped_out = 0u;
		return SPARK_STATUS_OK;
	}
	st = cache_parent_index_open(&parents, cache, record_count);
	if (st != SPARK_STATUS_OK) return st;
	for (i = 0u; i < record_count; ++i) {
		if (cache_import_one_record(cache, &parents, &records[i])) imported++;
		else skipped++;
	}
	cache_parent_index_close(&parents);
	*imported_out = imported;
	*skipped_out = skipped;
	return SPARK_STATUS_OK;
}
