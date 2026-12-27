#include "sparkpipe/spark_prefix_cache.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_kv_snapshot.h"
#include <time.h>

#include <stdlib.h>
#include <string.h>

static uint32_t SparkPrefixCacheMinimumU32(uint32_t left, uint32_t right)
{
    return left < right ? left : right;
}

static uint32_t SparkPrefixCacheMaximumReusableTokenCount(const SparkPrefixCache *cache, uint32_t token_count)
{
    if (cache == 0 || token_count <= 1u) return 0u;
    return token_count - 1u;
}

static uint64_t SparkPrefixCacheMixU64(uint64_t hash_value, uint64_t value)
{
    hash_value ^= value;
    hash_value *= 1099511628211ull;
    hash_value ^= hash_value >> 32u;
    return hash_value;
}

static uint32_t SparkPrefixCacheBucketIndex(uint64_t hash_value, uint32_t bucket_count)
{
    hash_value ^= hash_value >> 33u;
    hash_value *= UINT64_C(0xff51afd7ed558ccd);
    hash_value ^= hash_value >> 33u;
    return (uint32_t)(hash_value % bucket_count);
}

static uint32_t SparkPrefixCacheEntryBucket(const SparkPrefixCache *cache, uint64_t parent_hash, uint64_t block_hash,
    uint64_t content_hash, uint32_t first_token_index, uint32_t token_count)
{
    uint64_t hash_value;

    hash_value = SparkPrefixCacheMixU64(parent_hash, block_hash);
    hash_value = SparkPrefixCacheMixU64(hash_value, content_hash);
    hash_value = SparkPrefixCacheMixU64(hash_value, ((uint64_t)first_token_index << 32u) | token_count);
    return SparkPrefixCacheBucketIndex(hash_value, cache->entry_hash_bucket_count);
}

static uint32_t SparkPrefixCacheBindingLookupBucket(const SparkPrefixCache *cache,
    uint64_t sequence_id, uint32_t first_token_index)
{
    return SparkPrefixCacheBucketIndex(SparkPrefixCacheMixU64(sequence_id, first_token_index),
        cache->binding_hash_bucket_count);
}

static uint32_t SparkPrefixCacheBindingSequenceBucket(const SparkPrefixCache *cache, uint64_t sequence_id)
{
    return SparkPrefixCacheBucketIndex(sequence_id, cache->binding_hash_bucket_count);
}

static uint64_t SparkPrefixCacheHashBlockContent(const uint32_t *token_ids, uint32_t token_count)
{
    uint64_t hash_value;
    uint32_t token_index;

    hash_value = 7809847782465536322ull;
    for (token_index = 0u; token_index < token_count; ++token_index) {
        hash_value = SparkPrefixCacheMixU64(hash_value, ((uint64_t)token_ids[token_index] << 1u) ^
                (uint64_t)(token_index + 0x9e3779b9u));
    }
    return SparkPrefixCacheMixU64(hash_value, token_count);
}

uint64_t SparkPrefixCacheHashBlock(const uint32_t *token_ids, uint32_t token_count, uint64_t parent_hash)
{
    uint64_t hash_value;
    uint32_t token_index;

    hash_value = parent_hash ^ 1099511628211ull;
    for (token_index = 0u; token_index < token_count; ++token_index)
        hash_value = SparkPrefixCacheMixU64(hash_value, (uint64_t)token_ids[token_index] + ((uint64_t)token_index << 32u));
    return SparkPrefixCacheMixU64(hash_value, token_count);
}

static void SparkPrefixCacheInitializeEntry(SparkPrefixCacheEntry *entry)
{
    memset(entry, 0, sizeof(*entry));
    entry->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    entry->descriptor_bytes = SPARK_PREFIX_CACHE_ENTRY_DESCRIPTOR_BYTES;
    entry->logical_block_index = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    entry->hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    entry->evict_prev = SPARK_PREFIX_CACHE_NO_ENTRY;
    entry->evict_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    entry->evict_child = SPARK_PREFIX_CACHE_NO_ENTRY;
}

static void SparkPrefixCacheInitializeBinding(SparkPrefixCacheSequenceBinding *binding)
{
    memset(binding, 0, sizeof(*binding));
    binding->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    binding->descriptor_bytes = SPARK_PREFIX_CACHE_BINDING_DESCRIPTOR_BYTES;
    binding->entry_index = SPARK_PREFIX_CACHE_NO_ENTRY;
    binding->logical_block_index = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    binding->lookup_hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    binding->sequence_hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
}

static int SparkPrefixCacheLayoutValid(uint32_t block_token_count, uint32_t entry_count, uint32_t logical_block_count,
	uint32_t sequence_binding_count, const void *entries, const void *sequence_bindings, uint32_t entry_hash_bucket_count,
	const void *entry_hash_bucket_heads, uint32_t binding_hash_bucket_count,
	const void *binding_lookup_heads, const void *binding_sequence_heads)
{
	return block_token_count != 0u && block_token_count <= SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS &&
		entry_count != 0u && logical_block_count != 0u && sequence_binding_count != 0u && entries != 0 &&
		sequence_bindings != 0 && ((entry_hash_bucket_count != 0u) == (entry_hash_bucket_heads != 0)) &&
		((binding_hash_bucket_count != 0u) == (binding_lookup_heads != 0)) &&
		((binding_hash_bucket_count != 0u) == (binding_sequence_heads != 0));
}

static SparkStatus SparkPrefixCacheValidate(const SparkPrefixCache *cache)
{
	if ( cache == 0 || cache->abi_version != SPARK_PREFIX_CACHE_ABI_VERSION ||
		cache->descriptor_bytes != SPARK_PREFIX_CACHE_DESCRIPTOR_BYTES ||
		!SparkPrefixCacheLayoutValid(cache->block_token_count, cache->entry_count,
			cache->logical_block_count, cache->sequence_binding_count, cache->entries, cache->sequence_bindings,
			cache->entry_hash_bucket_count, cache->entry_hash_bucket_heads,
			cache->binding_hash_bucket_count, cache->binding_lookup_hash_bucket_heads,
			cache->binding_sequence_hash_bucket_heads) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static uint32_t SparkPrefixCacheEntryIsReusable(const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry)
{
    return cache != 0 && entry != 0 && (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u &&
        (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE) != 0u &&
        (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) == 0u && entry->token_count != 0u &&
        entry->token_count <= cache->block_token_count;
}

static uint32_t SparkPrefixCacheEntryIsCommitted(const SparkPrefixCache *cache,const SparkPrefixCacheEntry *entry)
{
    return(SparkPrefixCacheEntryIsReusable(cache,entry) != 0u || (entry != 0 && (entry->flags & (SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING)) == (SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE)) ? 1u : 0u);
}

static uint32_t SparkPrefixCacheEntryIndex(const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry)
{
    if (cache == 0 || entry == 0 || entry < cache->entries || entry >= cache->entries + cache->entry_count)
        return SPARK_PREFIX_CACHE_NO_ENTRY;
    return (uint32_t)(entry - cache->entries);
}

static void SparkPrefixCacheDigestBlock(const uint32_t *token_ids,
    uint32_t token_count, uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
    SparkSha256Context context;
    SparkSha256Initialize(&context);
    SparkSha256Update(&context, token_ids, (size_t)token_count * sizeof(uint32_t));
    SparkSha256Finalize(&context, digest);
}

typedef struct SparkPrefixCacheDigestSource {
    const uint32_t *token_ids;
    uint32_t token_count;
    uint32_t ready;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
} SparkPrefixCacheDigestSource;

static void SparkPrefixCacheDigestFromTokens(SparkPrefixCacheDigestSource *source,
    const uint32_t *token_ids, uint32_t token_count)
{
    source->token_ids = token_ids;
    source->token_count = token_count;
    source->ready = 0u;
}

static void SparkPrefixCacheDigestFromValue(SparkPrefixCacheDigestSource *source,
    const uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
    source->token_ids = 0;
    source->token_count = 0u;
    memcpy(source->digest, digest, SPARK_SHA256_DIGEST_BYTES);
    source->ready = 1u;
}

static const uint8_t *SparkPrefixCacheDigestValue(SparkPrefixCacheDigestSource *source)
{
    if (source->ready == 0u) {
        SparkPrefixCacheDigestBlock(source->token_ids, source->token_count, source->digest);
        source->ready = 1u;
    }
    return source->digest;
}

static SparkPrefixCacheEntry *SparkPrefixCacheFindEntry(SparkPrefixCache *cache,
    uint64_t parent_hash, uint64_t block_hash, uint64_t content_hash, SparkPrefixCacheDigestSource *content_digest,
    uint32_t first_token_index, uint32_t token_count, uint32_t reusable_only)
{
    uint32_t entry_index,visited;

    if (cache->entry_hash_bucket_count != 0u) {
        entry_index = cache->entry_hash_bucket_heads[
            SparkPrefixCacheEntryBucket(cache, parent_hash, block_hash, content_hash, first_token_index, token_count)];
        for (visited = 0u;
             entry_index != SPARK_PREFIX_CACHE_NO_ENTRY && visited < cache->entry_count;
             ++visited) {
            SparkPrefixCacheEntry *entry;

            if (entry_index >= cache->entry_count) return 0;
            entry = &cache->entries[entry_index];
            if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u && entry->parent_hash == parent_hash &&
                entry->block_hash == block_hash && entry->content_hash == content_hash &&
                entry->first_token_index == first_token_index && entry->token_count == token_count && ((entry->flags &
                    SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) != 0u ||
                 memcmp(entry->content_digest, SparkPrefixCacheDigestValue(content_digest),
                    SPARK_SHA256_DIGEST_BYTES) == 0) && (reusable_only == 0u ||
                 SparkPrefixCacheEntryIsReusable(cache, entry))) {
                return entry;
            }
            entry_index = entry->hash_next;
        }
        return 0;
    }

    for (entry_index = 0u; entry_index < cache->entry_count; ++entry_index) {
        SparkPrefixCacheEntry *entry;

        entry = &cache->entries[entry_index];
        if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u && entry->parent_hash == parent_hash &&
            entry->block_hash == block_hash && entry->content_hash == content_hash &&
            entry->first_token_index == first_token_index && entry->token_count == token_count && ((entry->flags &
                SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) != 0u ||
             memcmp(entry->content_digest, SparkPrefixCacheDigestValue(content_digest),
                SPARK_SHA256_DIGEST_BYTES) == 0) && (reusable_only == 0u ||
             SparkPrefixCacheEntryIsReusable(cache, entry))) {
            return entry;
        }
    }
    return 0;
}

static SparkPrefixCacheSequenceBinding *SparkPrefixCacheFindBindingAtTokenOffset(SparkPrefixCache *cache,
    uint64_t sequence_id, uint32_t first_token_index)
{
    uint32_t binding_index,visited;

    if (cache->binding_hash_bucket_count != 0u) {
        binding_index = cache->binding_lookup_hash_bucket_heads[
            SparkPrefixCacheBindingLookupBucket(cache, sequence_id, first_token_index)];
        for (visited = 0u;
             binding_index != SPARK_PREFIX_CACHE_NO_ENTRY && visited < cache->sequence_binding_count;
             ++visited) {
            SparkPrefixCacheSequenceBinding *binding;

            if (binding_index >= cache->sequence_binding_count) return 0;
            binding = &cache->sequence_bindings[binding_index];
            if ((binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && binding->sequence_id == sequence_id &&
                binding->first_token_index == first_token_index) {
                return binding;
            }
            binding_index = binding->lookup_hash_next;
        }
        return 0;
    }

    for (binding_index = 0u;
         binding_index < cache->sequence_binding_count;
         ++binding_index) {
        SparkPrefixCacheSequenceBinding *binding;

        binding = &cache->sequence_bindings[binding_index];
        if ((binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && binding->sequence_id == sequence_id &&
            binding->first_token_index == first_token_index) {
            return binding;
        }
    }
    return 0;
}

static void SparkPrefixCacheLinkEntry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    uint32_t bucket,entry_index;

    if (cache->entry_hash_bucket_count == 0u) return;
    entry_index = SparkPrefixCacheEntryIndex(cache, entry);
    bucket = SparkPrefixCacheEntryBucket(cache, entry->parent_hash, entry->block_hash,
        entry->content_hash, entry->first_token_index, entry->token_count);
    entry->hash_next = cache->entry_hash_bucket_heads[bucket];
    cache->entry_hash_bucket_heads[bucket] = entry_index;
}

static SparkStatus SparkPrefixCacheUnlinkEntry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    uint32_t bucket,current,entry_index,previous,visited;

    if (cache->entry_hash_bucket_count == 0u) return SPARK_STATUS_OK;
    entry_index = SparkPrefixCacheEntryIndex(cache, entry);
    if (entry_index == SPARK_PREFIX_CACHE_NO_ENTRY) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    bucket = SparkPrefixCacheEntryBucket(cache, entry->parent_hash, entry->block_hash,
        entry->content_hash, entry->first_token_index, entry->token_count);
    previous = SPARK_PREFIX_CACHE_NO_ENTRY;
    current = cache->entry_hash_bucket_heads[bucket];
    for (visited = 0u;
         current != SPARK_PREFIX_CACHE_NO_ENTRY && visited < cache->entry_count;
         ++visited) {
        if (current >= cache->entry_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        if (current == entry_index) {
            if (previous == SPARK_PREFIX_CACHE_NO_ENTRY) {
                cache->entry_hash_bucket_heads[bucket] = entry->hash_next;
            } else {
                cache->entries[previous].hash_next = entry->hash_next;
            }
            entry->hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
            return SPARK_STATUS_OK;
        }
        previous = current;
        current = cache->entries[current].hash_next;
    }
    SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static void SparkPrefixCacheLinkBinding(SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *binding)
{
    uint32_t binding_index,bucket;

    if (cache->binding_hash_bucket_count == 0u) return;
    binding_index = (uint32_t)(binding - cache->sequence_bindings);
    bucket = SparkPrefixCacheBindingLookupBucket(cache, binding->sequence_id, binding->first_token_index);
    binding->lookup_hash_next = cache->binding_lookup_hash_bucket_heads[bucket];
    cache->binding_lookup_hash_bucket_heads[bucket] = binding_index;
    bucket = SparkPrefixCacheBindingSequenceBucket(cache, binding->sequence_id);
    binding->sequence_hash_next = cache->binding_sequence_hash_bucket_heads[bucket];
    cache->binding_sequence_hash_bucket_heads[bucket] = binding_index;
}

static SparkStatus SparkPrefixCacheUnlinkBindingChain(SparkPrefixCacheSequenceBinding *bindings,
    uint32_t binding_count, uint32_t *head, uint32_t binding_index, uint32_t use_sequence_chain)
{
    uint32_t current,next,previous,visited;

    previous = SPARK_PREFIX_CACHE_NO_ENTRY;
    current = *head;
    for (visited = 0u;
         current != SPARK_PREFIX_CACHE_NO_ENTRY && visited < binding_count;
         ++visited) {
        if (current >= binding_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        next = use_sequence_chain != 0u
            ? bindings[current].sequence_hash_next
            : bindings[current].lookup_hash_next;
        if (current == binding_index) {
            if (previous == SPARK_PREFIX_CACHE_NO_ENTRY) {
                *head = next;
            } else if (use_sequence_chain != 0u) {
                bindings[previous].sequence_hash_next = next;
            } else {
                bindings[previous].lookup_hash_next = next;
            }
            return SPARK_STATUS_OK;
        }
        previous = current;
        current = next;
    }
    SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus SparkPrefixCacheUnlinkBinding(SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *binding)
{
    uint32_t binding_index,bucket;
    SparkStatus status;

    if (cache->binding_hash_bucket_count == 0u) return SPARK_STATUS_OK;
    binding_index = (uint32_t)(binding - cache->sequence_bindings);
    if (binding_index >= cache->sequence_binding_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    bucket = SparkPrefixCacheBindingLookupBucket(cache, binding->sequence_id, binding->first_token_index);
    status = SparkPrefixCacheUnlinkBindingChain(cache->sequence_bindings,
        cache->sequence_binding_count, &cache->binding_lookup_hash_bucket_heads[bucket], binding_index, 0u);
    if (status != SPARK_STATUS_OK) return status;
    bucket = SparkPrefixCacheBindingSequenceBucket(cache, binding->sequence_id);
    return SparkPrefixCacheUnlinkBindingChain(cache->sequence_bindings,
        cache->sequence_binding_count, &cache->binding_sequence_hash_bucket_heads[bucket], binding_index, 1u);
}

static SparkPrefixCacheSequenceBinding *SparkPrefixCacheFindFreeBinding(SparkPrefixCache *cache)
{
    if (cache == 0 || cache->free_binding_head == SPARK_PREFIX_CACHE_NO_ENTRY) return 0;
    if (cache->free_binding_head >= cache->sequence_binding_count ||
        (cache->sequence_bindings[cache->free_binding_head].flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u) {
        return 0;
    }
    return &cache->sequence_bindings[cache->free_binding_head];
}

static SparkStatus SparkPrefixCacheAcquireLogicalBlock(SparkPrefixCache *cache,
    uint32_t preferred_logical_block_index, uint32_t *logical_block_index_out)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaAcquireBlock(cache->kv_cache_arena, logical_block_index_out);
    if (preferred_logical_block_index >= cache->logical_block_count) {
        *logical_block_index_out = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    *logical_block_index_out = preferred_logical_block_index;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkPrefixCacheRecycleLogicalBlock(SparkPrefixCache *cache, uint32_t logical_block_index)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaRecycleBlock(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus SparkPrefixCacheRetainLogicalBlock(SparkPrefixCache *cache, uint32_t logical_block_index)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaRetainBlock(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus SparkPrefixCacheReleaseLogicalBlockReference(SparkPrefixCache *cache, uint32_t logical_block_index)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaReleaseBlockReference(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus SparkPrefixCacheMarkLogicalBlockResident(SparkPrefixCache *cache, uint32_t logical_block_index)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaMarkBlockResident(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus SparkPrefixCacheFillPrefetchSourceBlock(SparkPrefixCache *cache,
    const SparkPrefixCacheEntry *entry, SparkKvCachePrefetchSourceBlock *source_block)
{
    if (cache == 0 || entry == 0 || source_block == 0 || (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u ||
        entry->logical_block_index == SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK ||
        entry->logical_block_index >= cache->logical_block_count) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }

    memset(source_block, 0, sizeof(*source_block));
    source_block->abi_version = SPARK_KV_CACHE_ABI_VERSION;
    source_block->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_SOURCE_BLOCK_DESCRIPTOR_BYTES;
    source_block->logical_block_index = entry->logical_block_index;
    source_block->token_capacity = cache->block_token_count;
    source_block->first_token_index = entry->first_token_index;
    source_block->token_count = entry->token_count;
    source_block->flags = SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS;
    source_block->parent_hash = entry->parent_hash;
    source_block->block_hash = entry->block_hash;
    source_block->content_hash = entry->content_hash;
    if (cache->kv_cache_arena != 0 && entry->logical_block_index < cache->kv_cache_arena->logical_block_count)
        source_block->generation = cache->kv_cache_arena->blocks[entry->logical_block_index].generation;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkPrefixCacheFreeLogicalBlock(SparkPrefixCache *cache, uint32_t logical_block_index)
{
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaFreeBlock(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static uint32_t SparkPrefixCacheEntryHasCurrentLookaheadProtection(const SparkPrefixCache *cache,
    const SparkPrefixCacheEntry *entry)
{
    return cache != 0 && entry != 0 && cache->lookahead_protection_epoch != 0u &&
        entry->lookahead_protection_epoch == cache->lookahead_protection_epoch;
}

static uint32_t SparkPrefixCacheEntryIsEvictable(const SparkPrefixCacheEntry *entry)
{
    return entry != 0 && (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u &&
        (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) == 0u && entry->reference_count == 0u;
}

static uint32_t SparkPrefixCacheUnprotectedVictimIsBetter(const SparkPrefixCacheEntry *candidate,
    const SparkPrefixCacheEntry *current)
{
    if (current == 0) return 1u;
    return candidate->last_used_tick < current->last_used_tick;
}

static uint32_t SparkPrefixCacheProtectedVictimIsBetter(const SparkPrefixCacheEntry *candidate,
    const SparkPrefixCacheEntry *current)
{
    if (current == 0) return 1u;
    if (candidate->lookahead_priority != current->lookahead_priority)
        return candidate->lookahead_priority < current->lookahead_priority;
    return candidate->last_used_tick < current->last_used_tick;
}

static uint32_t SparkPrefixCacheEvictHeapLess(const SparkPrefixCache *cache, uint32_t left_index, uint32_t right_index)
{
    const SparkPrefixCacheEntry *left = &cache->entries[left_index];
    const SparkPrefixCacheEntry *right = &cache->entries[right_index];
    if (left->last_used_tick != right->last_used_tick)
        return left->last_used_tick < right->last_used_tick ? 1u : 0u;
    return left_index < right_index ? 1u : 0u;
}

static uint32_t SparkPrefixCacheEvictHeapLink(SparkPrefixCache *cache, uint32_t a, uint32_t b)
{
    uint32_t parent_idx, child_idx, old_child;
    if (a == SPARK_PREFIX_CACHE_NO_ENTRY) return b;
    if (b == SPARK_PREFIX_CACHE_NO_ENTRY) return a;
    if (SparkPrefixCacheEvictHeapLess(cache, a, b) != 0u) {
        parent_idx = a; child_idx = b;
    } else {
        parent_idx = b; child_idx = a;
    }
    old_child = cache->entries[parent_idx].evict_child;
    cache->entries[child_idx].evict_next = old_child;
    if (old_child != SPARK_PREFIX_CACHE_NO_ENTRY)
        cache->entries[old_child].evict_prev = child_idx;
    cache->entries[child_idx].evict_prev = parent_idx;
    cache->entries[parent_idx].evict_child = child_idx;
    cache->entries[parent_idx].evict_prev = parent_idx;
    cache->entries[parent_idx].evict_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    return parent_idx;
}

static uint32_t SparkPrefixCacheEvictHeapMergePairs(SparkPrefixCache *cache, uint32_t first)
{
    uint32_t stack = SPARK_PREFIX_CACHE_NO_ENTRY;
    uint32_t cursor = first;
    uint32_t merged;
    while (cursor != SPARK_PREFIX_CACHE_NO_ENTRY) {
        uint32_t second = cache->entries[cursor].evict_next;
        if (second == SPARK_PREFIX_CACHE_NO_ENTRY) {
            cache->entries[cursor].evict_next = stack;
            stack = cursor;
            break;
        }
        uint32_t rest = cache->entries[second].evict_next;
        cache->entries[cursor].evict_next = SPARK_PREFIX_CACHE_NO_ENTRY;
        cache->entries[second].evict_next = SPARK_PREFIX_CACHE_NO_ENTRY;
        merged = SparkPrefixCacheEvictHeapLink(cache, cursor, second);
        cache->entries[merged].evict_next = stack;
        stack = merged;
        cursor = rest;
    }
    if (stack == SPARK_PREFIX_CACHE_NO_ENTRY) return SPARK_PREFIX_CACHE_NO_ENTRY;
    merged = stack;
    stack = cache->entries[merged].evict_next;
    cache->entries[merged].evict_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    while (stack != SPARK_PREFIX_CACHE_NO_ENTRY) {
        uint32_t next = cache->entries[stack].evict_next;
        cache->entries[stack].evict_next = SPARK_PREFIX_CACHE_NO_ENTRY;
        merged = SparkPrefixCacheEvictHeapLink(cache, merged, stack);
        stack = next;
    }
    cache->entries[merged].evict_prev = merged;
    cache->entries[merged].evict_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    return merged;
}

static void SparkPrefixCacheEvictHeapRemove(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    uint32_t idx, prev, next, children;
    if (cache == 0 || entry == 0 || entry->evict_prev == SPARK_PREFIX_CACHE_NO_ENTRY) return;
    idx = (uint32_t)(entry - cache->entries);
    prev = entry->evict_prev;
    next = entry->evict_next;
    children = entry->evict_child;
    entry->evict_prev = SPARK_PREFIX_CACHE_NO_ENTRY;
    entry->evict_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    entry->evict_child = SPARK_PREFIX_CACHE_NO_ENTRY;
    if (prev == idx) {
        cache->evictable_heap_root = children != SPARK_PREFIX_CACHE_NO_ENTRY
            ? SparkPrefixCacheEvictHeapMergePairs(cache, children)
            : SPARK_PREFIX_CACHE_NO_ENTRY;
        return;
    }
    if (cache->entries[prev].evict_child == idx)
        cache->entries[prev].evict_child = next;
    else
        cache->entries[prev].evict_next = next;
    if (next != SPARK_PREFIX_CACHE_NO_ENTRY)
        cache->entries[next].evict_prev = prev;
    if (children != SPARK_PREFIX_CACHE_NO_ENTRY) {
        uint32_t sub = SparkPrefixCacheEvictHeapMergePairs(cache, children);
        cache->evictable_heap_root = SparkPrefixCacheEvictHeapLink(cache, cache->evictable_heap_root, sub);
    }
}

static void SparkPrefixCacheEvictHeapInsert(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    uint32_t idx;
    if (cache == 0 || entry == 0 || !SparkPrefixCacheEntryIsEvictable(entry)) return;
    if (entry->evict_prev != SPARK_PREFIX_CACHE_NO_ENTRY) return;
    idx = (uint32_t)(entry - cache->entries);
    entry->evict_prev = idx;
    entry->evict_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    entry->evict_child = SPARK_PREFIX_CACHE_NO_ENTRY;
    cache->evictable_heap_root = SparkPrefixCacheEvictHeapLink(cache, cache->evictable_heap_root, idx);
}

static void SparkPrefixCacheEvictHeapSync(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    if (cache == 0 || entry == 0) return;
    if (SparkPrefixCacheEntryIsEvictable(entry)) {
        SparkPrefixCacheEvictHeapRemove(cache, entry);
        SparkPrefixCacheEvictHeapInsert(cache, entry);
    } else {
        SparkPrefixCacheEvictHeapRemove(cache, entry);
    }
}

static SparkPrefixCacheEntry *SparkPrefixCacheSelectVictim(SparkPrefixCache *cache)
{
    SparkPrefixCacheEntry *unprotected_victim;
    SparkPrefixCacheEntry *protected_victim;
    uint32_t entry_index;

    if (cache->free_entry_head != SPARK_PREFIX_CACHE_NO_ENTRY) {
        if (cache->free_entry_head >= cache->entry_count || (cache->entries[cache->free_entry_head].flags &
                SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u) {
            return 0;
        }
        return &cache->entries[cache->free_entry_head];
    }

    if (cache->evictable_heap_root == SPARK_PREFIX_CACHE_NO_ENTRY) return 0;
    if (cache->evictable_heap_root < cache->entry_count) {
        SparkPrefixCacheEntry *root = &cache->entries[cache->evictable_heap_root];
        if (SparkPrefixCacheEntryIsEvictable(root) && !SparkPrefixCacheEntryHasCurrentLookaheadProtection(cache, root))
            return root;
    }

    unprotected_victim = 0;
    protected_victim = 0;
    for (entry_index = 0u; entry_index < cache->entry_count; ++entry_index) {
        SparkPrefixCacheEntry *entry;

        entry = &cache->entries[entry_index];
        if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u) return entry;
        if (!SparkPrefixCacheEntryIsEvictable(entry)) continue;
        if (SparkPrefixCacheEntryHasCurrentLookaheadProtection(cache, entry)) {
            if (SparkPrefixCacheProtectedVictimIsBetter(entry, protected_victim))
                protected_victim = entry;
            continue;
        }
        if (SparkPrefixCacheUnprotectedVictimIsBetter(entry, unprotected_victim))
            unprotected_victim = entry;
    }
    if (unprotected_victim != 0) return unprotected_victim;
    if (protected_victim != 0)
        cache->lookahead_protected_eviction_skip_count += 1u;
    return protected_victim;
}

static uint32_t SparkPrefixCacheNowSeconds(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_REALTIME, &now) != 0 || now.tv_sec <= 0) return 0u;
    return (uint32_t)now.tv_sec;
}

static SparkStatus SparkPrefixCacheInvalidateEntry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry)
{
    uint32_t entry_index;
    SparkStatus status;

    if (entry == 0 || (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u) return SPARK_STATUS_OK;
    if (entry->reference_count != 0u) SPARK_FAIL(SPARK_STATUS_BUSY);
    entry_index = SparkPrefixCacheEntryIndex(cache, entry);
    if (entry_index == SPARK_PREFIX_CACHE_NO_ENTRY) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (entry->logical_block_index != SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK) {
        status = SparkPrefixCacheFreeLogicalBlock(cache, entry->logical_block_index);
        if (status != SPARK_STATUS_OK) return status;
    }
    status = SparkPrefixCacheUnlinkEntry(cache, entry);
    if (status != SPARK_STATUS_OK) return status;
    SparkPrefixCacheEvictHeapRemove(cache, entry);
    SparkPrefixCacheInitializeEntry(entry);
    entry->reserved = cache->free_entry_head;
    cache->free_entry_head = entry_index;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkPrefixCacheInstallEntry(SparkPrefixCache *cache,
    SparkPrefixCacheEntry *entry, uint32_t entry_flags, uint64_t parent_hash, uint64_t block_hash,
    uint64_t content_hash, const uint8_t content_digest[SPARK_SHA256_DIGEST_BYTES],
    uint32_t first_token_index, uint32_t token_count, uint64_t operation_epoch)
{
    uint32_t entry_index;
    uint32_t next_free_entry_index;
    uint32_t logical_block_index;
    uint32_t entry_was_valid;
    SparkStatus status;

    entry_index = SparkPrefixCacheEntryIndex(cache, entry);
    if (entry_index == SPARK_PREFIX_CACHE_NO_ENTRY) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    entry_was_valid = (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u;
    next_free_entry_index = SPARK_PREFIX_CACHE_NO_ENTRY;
    if (entry_was_valid != 0u) {
        if (entry->reference_count != 0u) SPARK_FAIL(SPARK_STATUS_BUSY);
        logical_block_index = entry->logical_block_index;
        status = SparkPrefixCacheRecycleLogicalBlock(cache, logical_block_index);
        if (status != SPARK_STATUS_OK) return status;
        status = SparkPrefixCacheUnlinkEntry(cache, entry);
        if (status != SPARK_STATUS_OK) return status;
        SparkPrefixCacheEvictHeapRemove(cache, entry);
        cache->evicted_block_count += 1u;
    } else {
        if (cache->free_entry_head != entry_index) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        next_free_entry_index = entry->reserved;
        status = SparkPrefixCacheAcquireLogicalBlock(cache, entry_index, &logical_block_index);
        if (status != SPARK_STATUS_OK) return status;
        cache->free_entry_head = next_free_entry_index;
    }

    entry->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    entry->descriptor_bytes = SPARK_PREFIX_CACHE_ENTRY_DESCRIPTOR_BYTES;
    entry->flags = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | entry_flags;
    entry->token_count = token_count;
    entry->first_token_index = first_token_index;
    entry->logical_block_index = logical_block_index;
    entry->reference_count = 0u;
    entry->reserved = 0u;
    entry->parent_hash = parent_hash;
    entry->block_hash = block_hash;
    entry->content_hash = content_hash;
    memcpy(entry->content_digest, content_digest, SPARK_SHA256_DIGEST_BYTES);
    entry->reservation_epoch = operation_epoch;
    entry->committed_epoch = 0u;
    entry->lookahead_priority = 0u;
    entry->lookahead_request_count = 0u;
    entry->lookahead_protection_epoch = 0u;
    cache->tick += 1u;
    entry->last_used_tick = cache->tick;
    entry->used_seconds = SparkPrefixCacheNowSeconds();
    cache->inserted_block_count += 1u;
    if ((entry_flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) != 0u)
        cache->live_only_block_count += 1u;
    SparkPrefixCacheLinkEntry(cache, entry);
    SparkPrefixCacheEvictHeapInsert(cache, entry);
    return SPARK_STATUS_OK;
}

static void SparkPrefixCacheInitializeLookup(SparkPrefixCacheLookup *lookup,
    uint64_t sequence_id, uint32_t requested_token_count)
{
    memset(lookup, 0, sizeof(*lookup));
    lookup->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    lookup->descriptor_bytes = SPARK_PREFIX_CACHE_LOOKUP_DESCRIPTOR_BYTES;
    lookup->requested_token_count = requested_token_count;
    lookup->logical_block_index = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    lookup->sequence_id = sequence_id;
    lookup->last_block_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
}

static void SparkPrefixCachePrepareReservationOutput(SparkPrefixCacheReservation *reservation,
    uint64_t sequence_id, uint32_t requested_token_count, uint64_t operation_epoch)
{
    uint32_t *logical_block_indices;
    uint32_t logical_block_capacity;

    logical_block_indices = reservation->logical_block_indices;
    logical_block_capacity = reservation->logical_block_capacity;
    memset(reservation, 0, sizeof(*reservation));
    reservation->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    reservation->descriptor_bytes = SPARK_PREFIX_CACHE_RESERVATION_DESCRIPTOR_BYTES;
    reservation->requested_token_count = requested_token_count;
    reservation->sequence_id = sequence_id;
    reservation->reservation_epoch = operation_epoch;
    reservation->last_block_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    reservation->logical_block_indices = logical_block_indices;
    reservation->logical_block_capacity = logical_block_capacity;
}

static SparkStatus SparkPrefixCacheReleaseBinding(SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *binding)
{
    uint32_t binding_index;
    SparkStatus status;

    if (binding == 0 || (binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) == 0u)
        return SPARK_STATUS_OK;
    if (binding->entry_index >= cache->entry_count || cache->entries[binding->entry_index].reference_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    binding_index = (uint32_t)(binding - cache->sequence_bindings);
    if (binding_index >= cache->sequence_binding_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    status = SparkPrefixCacheReleaseLogicalBlockReference(cache, binding->logical_block_index);
    if (status != SPARK_STATUS_OK) return status;
    status = SparkPrefixCacheUnlinkBinding(cache, binding);
    if (status != SPARK_STATUS_OK) return status;
    cache->entries[binding->entry_index].reference_count -= 1u;
    if (cache->entries[binding->entry_index].reference_count == 0u)
        SparkPrefixCacheEvictHeapInsert(cache, &cache->entries[binding->entry_index]);
    cache->released_block_count += 1u;
    SparkPrefixCacheInitializeBinding(binding);
    binding->reserved = cache->free_binding_head;
    cache->free_binding_head = binding_index;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkPrefixCacheAcquireEntryForSequence(SparkPrefixCache *cache,
    uint64_t sequence_id, SparkPrefixCacheEntry *entry, uint64_t operation_epoch, uint32_t binding_is_pending)
{
    SparkPrefixCacheSequenceBinding *binding;
    uint32_t next_free_binding_index;
    uint32_t entry_index;
    SparkStatus status;

    entry_index = SparkPrefixCacheEntryIndex(cache, entry);
    if (entry_index == SPARK_PREFIX_CACHE_NO_ENTRY) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    binding = SparkPrefixCacheFindBindingAtTokenOffset(cache, sequence_id, entry->first_token_index);
    if (binding != 0) {
        if (binding->entry_index != entry_index) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        if (binding_is_pending != 0u)
            binding->flags |= SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
        return SPARK_STATUS_OK;
    }
    binding = SparkPrefixCacheFindFreeBinding(cache);
    if (binding == 0) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    status = SparkPrefixCacheRetainLogicalBlock(cache, entry->logical_block_index);
    if (status != SPARK_STATUS_OK) return status;
    next_free_binding_index = binding->reserved;
    if (cache->free_binding_head != (uint32_t)(binding - cache->sequence_bindings)) {
        (void)SparkPrefixCacheReleaseLogicalBlockReference(cache, entry->logical_block_index);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    cache->free_binding_head = next_free_binding_index;

    binding->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    binding->descriptor_bytes = SPARK_PREFIX_CACHE_BINDING_DESCRIPTOR_BYTES;
    binding->flags = SPARK_PREFIX_CACHE_BINDING_FLAG_VALID;
    if (binding_is_pending != 0u)
        binding->flags |= SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
    binding->entry_index = entry_index;
    binding->first_token_index = entry->first_token_index;
    binding->token_count = entry->token_count;
    binding->logical_block_index = entry->logical_block_index;
    binding->sequence_id = sequence_id;
    binding->parent_hash = entry->parent_hash;
    binding->block_hash = entry->block_hash;
    binding->acquire_epoch = operation_epoch;
    SparkPrefixCacheLinkBinding(cache, binding);
    if (entry->reference_count == 0u)
        SparkPrefixCacheEvictHeapRemove(cache, entry);
    entry->reference_count += 1u;
    cache->acquired_block_count += 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkPrefixCacheRollbackEpoch(SparkPrefixCache *cache, uint64_t sequence_id, uint64_t operation_epoch)
{
    uint32_t binding_index,entry_index,next_binding_index,visited;
    SparkStatus status;

    if (cache->binding_hash_bucket_count != 0u) {
        binding_index = cache->binding_sequence_hash_bucket_heads[
            SparkPrefixCacheBindingSequenceBucket(cache, sequence_id)];
        for (visited = 0u;
             binding_index != SPARK_PREFIX_CACHE_NO_ENTRY && visited < cache->sequence_binding_count;
             ++visited) {
            SparkPrefixCacheEntry *entry;
            SparkPrefixCacheSequenceBinding *binding;

            if (binding_index >= cache->sequence_binding_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
            binding = &cache->sequence_bindings[binding_index];
            next_binding_index = binding->sequence_hash_next;
            if ((binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && binding->sequence_id == sequence_id &&
                binding->acquire_epoch == operation_epoch) {
                entry_index = binding->entry_index;
                status = SparkPrefixCacheReleaseBinding(cache, binding);
                if (status != SPARK_STATUS_OK) return status;
                entry = &cache->entries[entry_index];
                if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u &&
                    (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) != 0u &&
                    entry->reservation_epoch == operation_epoch && entry->reference_count == 0u) {
                    status = SparkPrefixCacheInvalidateEntry(cache, entry);
                    if (status != SPARK_STATUS_OK) return status;
                    cache->cancelled_reserved_block_count += 1u;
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
        if ((binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u && binding->sequence_id == sequence_id &&
            binding->acquire_epoch == operation_epoch) {
            status = SparkPrefixCacheReleaseBinding(cache, binding);
            if (status != SPARK_STATUS_OK) return status;
        }
    }
    for (entry_index = 0u; entry_index < cache->entry_count; ++entry_index) {
        SparkPrefixCacheEntry *entry;

        entry = &cache->entries[entry_index];
        if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u &&
            (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) != 0u &&
            entry->reservation_epoch == operation_epoch && entry->reference_count == 0u) {
            status = SparkPrefixCacheInvalidateEntry(cache, entry);
            if (status != SPARK_STATUS_OK) return status;
            cache->cancelled_reserved_block_count += 1u;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheInitialize(SparkPrefixCache *cache, const SparkPrefixCacheConfiguration *configuration)
{
    uint32_t binding_index,bucket_index,entry_index;

    if (cache == 0 || configuration == 0 || configuration->abi_version != SPARK_PREFIX_CACHE_ABI_VERSION ||
        configuration->descriptor_bytes != SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES ||
        !SparkPrefixCacheLayoutValid(configuration->block_token_count, configuration->entry_count,
            configuration->logical_block_count, configuration->sequence_binding_count,
            configuration->entries, configuration->sequence_bindings,
            configuration->entry_hash_bucket_count, configuration->entry_hash_bucket_heads,
            configuration->binding_hash_bucket_count, configuration->binding_lookup_hash_bucket_heads,
            configuration->binding_sequence_hash_bucket_heads) || (configuration->kv_cache_arena == 0 &&
            configuration->logical_block_count < configuration->entry_count))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (configuration->kv_cache_arena != 0 && (configuration->kv_cache_arena->logical_block_count <
            configuration->logical_block_count || configuration->kv_cache_arena->block_token_count !=
            configuration->block_token_count)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }

    memset(cache, 0, sizeof(*cache));
    cache->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    cache->descriptor_bytes = SPARK_PREFIX_CACHE_DESCRIPTOR_BYTES;
    cache->block_token_count = configuration->block_token_count;
    cache->entry_count = configuration->entry_count;
    cache->logical_block_count = configuration->logical_block_count;
    cache->sequence_binding_count = configuration->sequence_binding_count;
    cache->entries = configuration->entries;
    cache->sequence_bindings = configuration->sequence_bindings;
    cache->kv_cache_arena = configuration->kv_cache_arena;
    cache->entry_hash_bucket_count = configuration->entry_hash_bucket_count;
    cache->binding_hash_bucket_count = configuration->binding_hash_bucket_count;
    cache->entry_hash_bucket_heads = configuration->entry_hash_bucket_heads;
    cache->binding_lookup_hash_bucket_heads = configuration->binding_lookup_hash_bucket_heads;
    cache->binding_sequence_hash_bucket_heads = configuration->binding_sequence_hash_bucket_heads;
    cache->free_entry_head = 0u;
    cache->free_binding_head = 0u;
    cache->evictable_heap_root = SPARK_PREFIX_CACHE_NO_ENTRY;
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
    return SPARK_STATUS_OK;
}

typedef struct SparkPrefixCacheWalk {
    uint64_t parent_hash;
    uint32_t token_offset;
    uint32_t matched_block_count;
    uint32_t partial;
    uint32_t clock_read;
    uint32_t now_seconds;
} SparkPrefixCacheWalk;

static void SparkPrefixCacheHashPrefixStates(const uint32_t *token_ids, uint32_t token_count, uint64_t parent_hash,
    uint64_t *block_states, uint64_t *content_states)
{
    uint32_t token_index;
    block_states[0] = parent_hash ^ 1099511628211ull;
    content_states[0] = 7809847782465536322ull;
    for (token_index = 0u; token_index < token_count; ++token_index) {
        block_states[token_index + 1u] = SparkPrefixCacheMixU64(block_states[token_index],
            (uint64_t)token_ids[token_index] + ((uint64_t)token_index << 32u));
        content_states[token_index + 1u] = SparkPrefixCacheMixU64(content_states[token_index],
            ((uint64_t)token_ids[token_index] << 1u) ^ (uint64_t)(token_index + 0x9e3779b9u));
    }
}

static uint32_t SparkPrefixCacheEntryScanLimit(const SparkPrefixCache *cache)
{
    if (cache->inserted_block_count < cache->entry_count) return (uint32_t)cache->inserted_block_count;
    return cache->entry_count;
}

static void SparkPrefixCacheTouchEntry(SparkPrefixCache *cache,
    SparkPrefixCacheEntry *entry, SparkPrefixCacheWalk *walk, uint64_t block_hash, uint32_t count)
{
    if (walk->clock_read == 0u) {
        walk->now_seconds = SparkPrefixCacheNowSeconds();
        walk->clock_read = 1u;
    }
    cache->tick++;
    entry->last_used_tick = cache->tick;
    entry->used_seconds = walk->now_seconds;
    if (entry->evict_prev != SPARK_PREFIX_CACHE_NO_ENTRY)
        SparkPrefixCacheEvictHeapSync(cache, entry);
    walk->parent_hash = block_hash;
    walk->token_offset += count;
    walk->matched_block_count++;
    walk->partial = count != cache->block_token_count;
}

static SparkPrefixCacheEntry *SparkPrefixCacheWalkNextBounded(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t maximum, SparkPrefixCacheWalk *walk)
{
    SparkPrefixCacheEntry *entry;
    SparkPrefixCacheDigestSource digest;
    uint32_t count;
    uint64_t block_hash,content_hash;
    uint64_t block_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    uint64_t content_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];

    if (walk->partial != 0u || walk->token_offset >= maximum) return 0;
    if (walk->matched_block_count == 0u)
        walk->parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    count = SparkPrefixCacheMinimumU32(cache->block_token_count, maximum - walk->token_offset);
    block_hash = SparkPrefixCacheHashBlock(&token_ids[walk->token_offset], count,walk->parent_hash);
    content_hash = SparkPrefixCacheHashBlockContent(&token_ids[walk->token_offset],count);
    SparkPrefixCacheDigestFromTokens(&digest,&token_ids[walk->token_offset], count);
    entry = SparkPrefixCacheFindEntry(cache,walk->parent_hash,block_hash, content_hash,&digest,walk->token_offset,count,1u);
    if (entry != 0) {
        SparkPrefixCacheTouchEntry(cache,entry,walk,block_hash,count);
        return entry;
    }
    if (count <= 1u) return 0;
    SparkPrefixCacheHashPrefixStates(&token_ids[walk->token_offset],count - 1u,
        walk->parent_hash,block_states,content_states);
    for (count -= 1u; count != 0u; count--) {
        block_hash = SparkPrefixCacheMixU64(block_states[count],count);
        content_hash = SparkPrefixCacheMixU64(content_states[count],count);
        SparkPrefixCacheDigestFromTokens(&digest,&token_ids[walk->token_offset],count);
        entry = SparkPrefixCacheFindEntry(cache,walk->parent_hash,
            block_hash,content_hash,&digest,walk->token_offset,count,1u);
        if (entry == 0) continue;
        SparkPrefixCacheTouchEntry(cache,entry,walk,block_hash,count);
        return entry;
    }
    return 0;
}

static SparkPrefixCacheEntry *SparkPrefixCacheWalkNext(SparkPrefixCache *cache,const uint32_t *token_ids,uint32_t token_count,SparkPrefixCacheWalk *walk)
{
    return(SparkPrefixCacheWalkNextBounded(cache,token_ids,SparkPrefixCacheMaximumReusableTokenCount(cache,token_count),walk));
}

SparkStatus SparkPrefixCacheProbePrompt(SparkPrefixCache *cache, uint64_t sequence_id, const uint32_t *token_ids,
    uint32_t token_count, SparkPrefixCacheLookup *lookup)
{
    SparkPrefixCacheWalk walk = {0};
    SparkPrefixCacheEntry *entry;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || lookup == 0 || token_count == 0u || sequence_id == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkPrefixCacheInitializeLookup(lookup,sequence_id,token_count);
    cache->lookup_count++;
    while ((entry = SparkPrefixCacheWalkNext(cache,token_ids,token_count,&walk)) != 0) {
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

SparkStatus SparkPrefixCacheProbeLogicalBlockTable(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t token_count, uint32_t *logical_block_indices, uint32_t logical_block_capacity,
    uint32_t *matched_token_count_out, uint32_t *logical_block_count_out)
{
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
    while ((entry = SparkPrefixCacheWalkNext(cache, token_ids, token_count, &walk)) != 0) {
        if (logical_block_count >= logical_block_capacity) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        logical_block_indices[logical_block_count] = entry->logical_block_index;
        logical_block_count += 1u;
    }

    *matched_token_count_out = walk.token_offset;
    *logical_block_count_out = logical_block_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheProbeReusablePrefixPrefetchSources(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t token_count,
    SparkKvCachePrefetchSourceBlock *source_blocks, uint32_t source_block_capacity,
    uint32_t *matched_token_count_out, uint32_t *source_block_count_out)
{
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
    while ((entry = SparkPrefixCacheWalkNext(cache, token_ids, token_count, &walk)) != 0) {
        if (source_block_count >= source_block_capacity) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        status = SparkPrefixCacheFillPrefetchSourceBlock(cache, entry, &source_blocks[source_block_count]);
        if (status != SPARK_STATUS_OK) return status;
        source_block_count += 1u;
    }

    *matched_token_count_out = walk.token_offset;
    *source_block_count_out = source_block_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheResetLookaheadProtection(SparkPrefixCache *cache)
{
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

SparkStatus SparkPrefixCacheProtectPromptLookahead(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t token_count, uint32_t demand_weight, uint32_t *protected_token_count_out,
    uint32_t *protected_block_count_out)
{
    SparkPrefixCacheWalk walk = {0};
    SparkPrefixCacheEntry *entry;
    uint32_t protected_block_count;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u || protected_token_count_out == 0 || protected_block_count_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cache->lookahead_protection_epoch == 0u) {
        status = SparkPrefixCacheResetLookaheadProtection(cache);
        if (status != SPARK_STATUS_OK) return status;
    }

    protected_block_count = 0u;
    while ((entry = SparkPrefixCacheWalkNext(cache,token_ids,token_count,&walk)) != 0) {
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
    uint32_t token_count, SparkPrefixCacheLookup *lookup)
{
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
    while ((entry = SparkPrefixCacheWalkNext(cache, token_ids, token_count, &walk)) != 0) {
        status = SparkPrefixCacheAcquireEntryForSequence(cache, sequence_id, entry, operation_epoch, 0u);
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

static uint32_t SparkPrefixCacheBoundBlockHashes(SparkPrefixCache *cache,
    const SparkPrefixCacheSequenceBinding *binding, uint32_t block_token_count,
    uint64_t parent_hash, uint64_t *block_hash, uint64_t *content_hash)
{
    const SparkPrefixCacheEntry *entry;
    if (binding == 0 || binding->entry_index >= cache->entry_count) return 0u;
    entry = &cache->entries[binding->entry_index];
    if (entry->token_count != block_token_count || entry->parent_hash != parent_hash) return 0u;
    *block_hash = entry->block_hash;
    *content_hash = entry->content_hash;
    return 1u;
}

static SparkStatus SparkPrefixCacheReservePromptInternal(SparkPrefixCache *cache,
    uint64_t sequence_id, const uint32_t *token_ids, uint32_t token_count, SparkPrefixCacheReservation *reservation,
    uint32_t allow_cross_sequence_reuse, uint32_t verified_token_count)
{
    uint64_t parent_hash;
    uint64_t block_hash;
    uint64_t content_hash;
    uint64_t operation_epoch;
    uint32_t block_count;
    uint32_t block_index;
    uint32_t token_offset;
    uint32_t now_seconds;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u || sequence_id == 0u || reservation == 0 ||
        reservation->abi_version != SPARK_PREFIX_CACHE_ABI_VERSION || reservation->descriptor_bytes !=
            SPARK_PREFIX_CACHE_RESERVATION_DESCRIPTOR_BYTES) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }

    block_count = SparkCeilDivU32(token_count, cache->block_token_count);
    if (reservation->logical_block_indices != 0 && reservation->logical_block_capacity < block_count)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);

    cache->operation_epoch += 1u;
    operation_epoch = cache->operation_epoch;
    SparkPrefixCachePrepareReservationOutput(reservation, sequence_id, token_count, operation_epoch);
    parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    token_offset = 0u;
    now_seconds = SparkPrefixCacheNowSeconds();

    for (block_index = 0u; block_index < block_count; ++block_index) {
        SparkPrefixCacheSequenceBinding *existing_binding;
        SparkPrefixCacheEntry *entry;
        SparkPrefixCacheDigestSource digest;
        uint32_t block_token_count;
        uint32_t entry_flags;
        uint32_t binding_is_pending;

        block_token_count = SparkPrefixCacheMinimumU32(cache->block_token_count, token_count - token_offset);
        existing_binding = SparkPrefixCacheFindBindingAtTokenOffset(cache, sequence_id, token_offset);
        if (token_offset + block_token_count > verified_token_count ||
            SparkPrefixCacheBoundBlockHashes(cache, existing_binding,
                block_token_count, parent_hash, &block_hash, &content_hash) == 0u) {
            block_hash = SparkPrefixCacheHashBlock(&token_ids[token_offset], block_token_count, parent_hash);
            content_hash = SparkPrefixCacheHashBlockContent(&token_ids[token_offset], block_token_count);
        }
        SparkPrefixCacheDigestFromTokens(&digest,&token_ids[token_offset], block_token_count);
        entry = 0;
        if (existing_binding != 0 && existing_binding->entry_index < cache->entry_count) {
            entry = &cache->entries[existing_binding->entry_index];
            if (entry->token_count != block_token_count ||
                entry->parent_hash != parent_hash || entry->block_hash != block_hash ||
                entry->content_hash != content_hash) {
                SparkPrefixCacheRollbackEpoch(cache,sequence_id,operation_epoch);
                SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
            }
        }
        if (entry == 0 && allow_cross_sequence_reuse != 0u) {
            entry = SparkPrefixCacheFindEntry(cache, parent_hash, block_hash,
                content_hash, &digest, token_offset, block_token_count, 1u);
        }
        if (entry == 0) {
            entry = SparkPrefixCacheSelectVictim(cache);
            if (entry == 0) {
                SparkPrefixCacheRollbackEpoch(cache, sequence_id, operation_epoch);
                SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
            }
            entry_flags = SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
            if (allow_cross_sequence_reuse == 0u)
                entry_flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY;
            status = SparkPrefixCacheInstallEntry(cache, entry, entry_flags,
                parent_hash, block_hash, content_hash, SparkPrefixCacheDigestValue(&digest),
                token_offset, block_token_count, operation_epoch);
            if (status != SPARK_STATUS_OK) {
                SparkPrefixCacheRollbackEpoch(cache, sequence_id, operation_epoch);
                return status;
            }
            reservation->pending_logical_block_count += 1u;
            cache->reserved_block_count += 1u;
        } else if (SparkPrefixCacheEntryIsReusable(cache, entry)) {
            reservation->cached_logical_block_count += 1u;
            reservation->reusable_token_count += block_token_count;
        } else if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) != 0u) {
            reservation->pending_logical_block_count += 1u;
        }

        binding_is_pending = (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) != 0u;
        if (existing_binding != 0) {
            if (binding_is_pending != 0u)
                existing_binding->flags |= SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
        } else {
            status = SparkPrefixCacheAcquireEntryForSequence(cache, sequence_id, entry,
                operation_epoch, binding_is_pending);
            if (status != SPARK_STATUS_OK) {
                SparkPrefixCacheRollbackEpoch(cache, sequence_id, operation_epoch);
                return status;
            }
        }
        if (reservation->logical_block_indices != 0)
            reservation->logical_block_indices[block_index] = entry->logical_block_index;
        cache->tick += 1u;
        entry->last_used_tick = cache->tick;
        entry->used_seconds = now_seconds;
        if (entry->evict_prev != SPARK_PREFIX_CACHE_NO_ENTRY)
            SparkPrefixCacheEvictHeapSync(cache, entry);
        parent_hash = block_hash;
        token_offset += block_token_count;
    }

    reservation->reserved_token_count = token_count;
    reservation->logical_block_count = block_count;
    reservation->last_block_hash = parent_hash;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkPrefixCacheCommitEntry(SparkPrefixCache *cache,
    SparkPrefixCacheEntry *entry, uint64_t reservation_epoch)
{
    SparkStatus status;

    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u ||
        (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) == 0u || entry->reservation_epoch != reservation_epoch) {
        return SPARK_STATUS_OK;
    }
    status = SparkPrefixCacheMarkLogicalBlockResident(cache, entry->logical_block_index);
    if (status != SPARK_STATUS_OK) return status;
    entry->flags &= ~SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
    if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) == 0u) {
        entry->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE;
    } else {
        entry->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY;
    }
    entry->committed_epoch = reservation_epoch;
    cache->committed_reserved_block_count += 1u;
    SparkPrefixCacheEvictHeapInsert(cache, entry);
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheCommitReservation(SparkPrefixCache *cache, uint64_t sequence_id, uint64_t reservation_epoch)
{
    uint32_t binding_index,entry_index,visited;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (sequence_id == 0u || reservation_epoch == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cache->binding_hash_bucket_count != 0u) {
        binding_index = cache->binding_sequence_hash_bucket_heads[
            SparkPrefixCacheBindingSequenceBucket(cache, sequence_id)];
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

SparkStatus SparkPrefixCacheCancelReservation(SparkPrefixCache *cache, uint64_t sequence_id, uint64_t reservation_epoch)
{
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (sequence_id == 0u || reservation_epoch == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SparkPrefixCacheRollbackEpoch(cache, sequence_id, reservation_epoch);
}

static SparkStatus SparkPrefixCacheCommitPromptInternal(SparkPrefixCache *cache,
    uint64_t sequence_id, const uint32_t *token_ids, uint32_t verified_token_count, uint32_t token_count,
    SparkPrefixCacheLookup *lookup)
{
    SparkPrefixCacheReservation reservation;
    SparkPrefixCacheSequenceBinding *binding;
    SparkPrefixCacheEntry *previous = 0;
    uint64_t previous_epoch = 0u;
    SparkStatus status,restore_status;
    uint32_t offset;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u || sequence_id == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (lookup != 0)
        SparkPrefixCacheInitializeLookup(lookup,sequence_id,token_count);
    if (verified_token_count > token_count)
        verified_token_count = token_count;
    verified_token_count -= verified_token_count % cache->block_token_count;
    for (offset=verified_token_count; offset<token_count; offset+=cache->block_token_count) {
        binding = SparkPrefixCacheFindBindingAtTokenOffset(cache,sequence_id,offset);
        if (binding == 0 || binding->token_count >=
            SparkPrefixCacheMinimumU32(cache->block_token_count,token_count - offset))
            continue;
        if (binding->entry_index >= cache->entry_count || (binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING) != 0u)
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        previous = &cache->entries[binding->entry_index];
        SparkPrefixCacheDigestBlock(&token_ids[offset],previous->token_count,digest);
        if (!SparkPrefixCacheEntryIsCommitted(cache,previous) ||
            memcmp(previous->content_digest,digest,sizeof(digest)) != 0)
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        status = SparkPrefixCacheRetainLogicalBlock(cache,previous->logical_block_index);
        if (status != SPARK_STATUS_OK) return status;
        if (previous->reference_count == 0u)
            SparkPrefixCacheEvictHeapRemove(cache, previous);
        previous->reference_count++;
        previous_epoch = binding->acquire_epoch;
        status = SparkPrefixCacheReleaseBinding(cache,binding);
        if (status != SPARK_STATUS_OK) {
            previous->reference_count--;
            if (previous->reference_count == 0u)
                SparkPrefixCacheEvictHeapInsert(cache, previous);
            (void)SparkPrefixCacheReleaseLogicalBlockReference(cache,previous->logical_block_index);
            return status;
        }
        break;
    }
    memset(&reservation,0,sizeof(reservation));
    reservation.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    reservation.descriptor_bytes = SPARK_PREFIX_CACHE_RESERVATION_DESCRIPTOR_BYTES;
    status = SparkPrefixCacheReservePromptInternal(cache,sequence_id,token_ids,token_count,&reservation,1u,verified_token_count);
    if (status == SPARK_STATUS_OK) {
        status = SparkPrefixCacheCommitReservation(cache,sequence_id,reservation.reservation_epoch);
        if (status != SPARK_STATUS_OK)
            (void)SparkPrefixCacheCancelReservation(cache,sequence_id,reservation.reservation_epoch);
    }
    if (previous != 0) {
        if (status != SPARK_STATUS_OK) {
            restore_status = SparkPrefixCacheAcquireEntryForSequence(cache,sequence_id, previous,previous_epoch,0u);
            if (restore_status != SPARK_STATUS_OK)
                status = restore_status;
        }
        previous->reference_count--;
        if (previous->reference_count == 0u)
            SparkPrefixCacheEvictHeapInsert(cache, previous);
        restore_status = SparkPrefixCacheReleaseLogicalBlockReference(cache,previous->logical_block_index);
        if (restore_status != SPARK_STATUS_OK)
            status = restore_status;
    }
    if (status == SPARK_STATUS_OK && lookup != 0) {
        lookup->matched_token_count = lookup->next_token_index = token_count;
        lookup->matched_block_count = SparkCeilDivU32(token_count,cache->block_token_count);
        lookup->last_block_hash = reservation.last_block_hash;
    }
    return status;
}

SparkStatus SparkPrefixCacheCommitPrompt(SparkPrefixCache *cache, uint64_t sequence_id, const uint32_t *token_ids,
    uint32_t token_count, SparkPrefixCacheLookup *lookup)
{
    return SparkPrefixCacheCommitPromptInternal(cache,sequence_id,token_ids,0u,token_count,lookup);
}

SparkStatus SparkPrefixCacheCommitPromptAfter(SparkPrefixCache *cache, uint64_t sequence_id, const uint32_t *token_ids,
    uint32_t committed_token_count, uint32_t token_count, SparkPrefixCacheLookup *lookup)
{
    return SparkPrefixCacheCommitPromptInternal(cache,sequence_id,token_ids,committed_token_count,token_count,lookup);
}

SparkStatus SparkPrefixCacheBuildLogicalBlockTable(SparkPrefixCache *cache, uint64_t sequence_id, uint32_t token_count,
    uint32_t *logical_block_indices, uint32_t logical_block_capacity, uint32_t *logical_block_count_out)
{
    uint32_t block_count;
    uint32_t block_index;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (sequence_id == 0u || token_count == 0u || logical_block_indices == 0 || logical_block_count_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    block_count = SparkCeilDivU32(token_count, cache->block_token_count);
    if (logical_block_capacity < block_count) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (block_index = 0u; block_index < block_count; ++block_index) {
        SparkPrefixCacheSequenceBinding *binding;
        uint32_t required_block_token_count;
        uint32_t token_offset;

        token_offset = block_index * cache->block_token_count;
        required_block_token_count = SparkPrefixCacheMinimumU32(cache->block_token_count, token_count - token_offset);

        binding = SparkPrefixCacheFindBindingAtTokenOffset(cache, sequence_id, token_offset);
        if (binding == 0 || binding->token_count < required_block_token_count)
            SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
        logical_block_indices[block_index] = binding->logical_block_index;
    }
    *logical_block_count_out = block_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheReleaseSequence(SparkPrefixCache *cache, uint64_t sequence_id)
{
    uint32_t binding_index,entry_index,next_binding_index,visited;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (sequence_id == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cache->binding_hash_bucket_count != 0u) {
        binding_index = cache->binding_sequence_hash_bucket_heads[
            SparkPrefixCacheBindingSequenceBucket(cache, sequence_id)];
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

SparkStatus SparkPrefixCacheTombstonePrompt(SparkPrefixCache *cache,const uint32_t *token_ids,uint32_t token_count)
{
    SparkPrefixCacheWalk walk = {0};
    SparkPrefixCacheEntry *entry,*terminal = 0;
    SparkStatus status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return(status);
    if (token_ids == 0 || token_count == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    while ((entry = SparkPrefixCacheWalkNextBounded(cache,token_ids,token_count,&walk)) != 0)
        terminal = entry;
    if (terminal == 0 || walk.token_offset != token_count) return(SPARK_STATUS_NOT_FOUND);
    terminal->flags = (terminal->flags & ~SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE) | SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE;
    return(terminal->reference_count == 0u ? SparkPrefixCacheInvalidateEntry(cache,terminal) : SPARK_STATUS_OK);
}

SparkStatus SparkPrefixCacheReset(SparkPrefixCache *cache)
{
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
    cache->evictable_heap_root = SPARK_PREFIX_CACHE_NO_ENTRY;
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

static int SparkPrefixCacheRecordCompare(const void *left, const void *right)
{
    const SparkPrefixCacheCommittedRecord *a = left;
    const SparkPrefixCacheCommittedRecord *b = right;
    return a->first_token_index < b->first_token_index ? -1 : (a->first_token_index > b->first_token_index ? 1 : 0);
}

static SparkPrefixCacheEntry *SparkPrefixCacheFindPromptBlock(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t token_offset, uint32_t block_tokens, uint64_t parent_hash, uint64_t *block_hash_out)
{
    SparkPrefixCacheDigestSource digest;
    uint64_t content_hash;

    *block_hash_out = SparkPrefixCacheHashBlock(&token_ids[token_offset], block_tokens, parent_hash);
    content_hash = SparkPrefixCacheHashBlockContent(&token_ids[token_offset], block_tokens);
    SparkPrefixCacheDigestFromTokens(&digest, &token_ids[token_offset], block_tokens);
    return SparkPrefixCacheFindEntry(cache, parent_hash, *block_hash_out, content_hash, &digest,
        token_offset, block_tokens, 1u);
}

SparkStatus SparkPrefixCacheMarkResume(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count)
{
    SparkPrefixCacheEntry *entry = 0,*parent = 0;
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH,block_hash;
    uint32_t token_offset;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (token_offset = 0u; token_offset < token_count; token_offset += cache->block_token_count) {
        parent = entry;
        entry = SparkPrefixCacheFindPromptBlock(cache, token_ids, token_offset,
            SparkPrefixCacheMinimumU32(cache->block_token_count, token_count - token_offset), parent_hash, &block_hash);
        if (entry == 0) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
        parent_hash = block_hash;
    }
    entry->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
    if (entry->token_count < cache->block_token_count && parent != 0)
        parent->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheClearResume(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count)
{
    SparkPrefixCacheEntry *entry = 0;
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH,block_hash;
    uint32_t token_offset;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (token_offset = 0u; token_offset < token_count; token_offset += cache->block_token_count) {
        entry = SparkPrefixCacheFindPromptBlock(cache, token_ids, token_offset,
            SparkPrefixCacheMinimumU32(cache->block_token_count, token_count - token_offset), parent_hash, &block_hash);
        if (entry == 0) return SPARK_STATUS_NOT_FOUND;
        parent_hash = block_hash;
    }
    entry->flags &= ~SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPrefixCacheSupersedeResume(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count,
    uint32_t recent_count, uint32_t anchor_token_count, uint32_t *superseded_out)
{
    SparkPrefixCacheEntry *entry,*victim,*kept[SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM];
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH,block_hash;
    uint32_t kept_end[SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM];
    uint32_t token_offset,limit,window,held = 0u,head = 0u,victim_end,superseded = 0u;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if (token_ids == 0 || token_count == 0u || recent_count == 0u || recent_count > SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM ||
        anchor_token_count == 0u || anchor_token_count % cache->block_token_count != 0u || superseded_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    window = recent_count - 1u;
    limit = (token_count - 1u) / cache->block_token_count * cache->block_token_count;
    for (token_offset = 0u; token_offset < limit; token_offset += cache->block_token_count) {
        entry = SparkPrefixCacheFindPromptBlock(cache, token_ids, token_offset, cache->block_token_count, parent_hash, &block_hash);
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

static uint32_t SparkPrefixCacheResumeInBlock(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_offset,
    uint32_t longest, uint64_t parent_hash)
{
    SparkPrefixCacheEntry *entry;
    SparkPrefixCacheDigestSource digest;
    uint64_t block_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    uint64_t content_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    uint64_t block_hash,content_hash;
    uint32_t block_tokens;

    if (longest == 0u) return 0u;
    SparkPrefixCacheHashPrefixStates(&token_ids[token_offset], longest, parent_hash, block_states, content_states);
    for (block_tokens = longest; block_tokens != 0u; block_tokens--) {
        block_hash = SparkPrefixCacheMixU64(block_states[block_tokens], block_tokens);
        content_hash = SparkPrefixCacheMixU64(content_states[block_tokens], block_tokens);
        SparkPrefixCacheDigestFromTokens(&digest, &token_ids[token_offset], block_tokens);
        entry = SparkPrefixCacheFindEntry(cache, parent_hash, block_hash, content_hash,
            &digest, token_offset, block_tokens, 1u);
        if (entry != 0 && (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u)
            return token_offset + block_tokens;
    }
    return 0u;
}

uint32_t SparkPrefixCacheResumeTokenCount(SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t matched_token_count)
{
    SparkPrefixCacheEntry *entry,*parent_entry = 0,*last_parent_entry = 0;
    uint64_t parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH,block_hash,last_parent = 0u;
    uint32_t token_offset,block_tokens,child_offset,found,resume = 0u,last_offset = 0u,last_tokens = 0u;

    if (SparkPrefixCacheValidate(cache) != SPARK_STATUS_OK || token_ids == 0) return 0u;
    for (token_offset = 0u; token_offset < matched_token_count; token_offset += cache->block_token_count) {
        block_tokens = SparkPrefixCacheMinimumU32(cache->block_token_count, matched_token_count - token_offset);
        entry = SparkPrefixCacheFindPromptBlock(cache, token_ids, token_offset, block_tokens, parent_hash, &block_hash);
        if (entry == 0) break;
        if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u)
            resume = token_offset + block_tokens;
        child_offset = token_offset + block_tokens;
        if ((entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD) != 0u && child_offset < matched_token_count) {
            found = SparkPrefixCacheResumeInBlock(cache, token_ids, child_offset,
                SparkPrefixCacheMinimumU32(cache->block_token_count - 1u, matched_token_count - child_offset), block_hash);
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
        found = SparkPrefixCacheResumeInBlock(cache, token_ids, last_offset, last_tokens - 1u, last_parent);
        resume = found > resume ? found : resume;
    }
    return resume;
}

SparkStatus SparkPrefixCacheExportCommitted(const SparkPrefixCache *cache, SparkPrefixCacheCommittedRecord *records, uint32_t record_capacity, uint32_t *record_count_out)
{
    uint32_t entry_index, entry_limit, count = 0u;
    SparkStatus status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) { return status; }
    if (record_count_out == 0 || (record_capacity != 0u && records == 0)) { SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
    *record_count_out = 0u;
    entry_limit = SparkPrefixCacheEntryScanLimit(cache);
    for (entry_index = 0u; entry_index < entry_limit; ++entry_index) {
        const SparkPrefixCacheEntry *entry = &cache->entries[entry_index];
        if (SparkPrefixCacheEntryIsReusable(cache, entry) == 0u ||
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

typedef struct SparkPrefixCacheParentIndex {
    uint32_t *slots;
    uint32_t mask;
} SparkPrefixCacheParentIndex;

static uint32_t SparkPrefixCacheParentSlot(const SparkPrefixCacheParentIndex *index,
    uint64_t block_hash, uint32_t first_token_index)
{
    return (uint32_t)((block_hash ^ ((uint64_t)first_token_index * UINT64_C(0x9E3779B97F4A7C15))) & index->mask);
}

static void SparkPrefixCacheParentIndexAdd(SparkPrefixCacheParentIndex *index,
    const SparkPrefixCache *cache, uint32_t entry_index)
{
    const SparkPrefixCacheEntry *entry = &cache->entries[entry_index];
    uint32_t slot;

    if (entry->token_count != cache->block_token_count) return;
    slot = SparkPrefixCacheParentSlot(index, entry->block_hash, entry->first_token_index);
    while (index->slots[slot] != 0u) {
        const SparkPrefixCacheEntry *held = &cache->entries[index->slots[slot] - 1u];
        if (held->block_hash == entry->block_hash && held->first_token_index == entry->first_token_index)
            return;
        slot = (slot + 1u) & index->mask;
    }
    index->slots[slot] = entry_index + 1u;
}

static SparkStatus SparkPrefixCacheParentIndexOpen(SparkPrefixCacheParentIndex *index,
    const SparkPrefixCache *cache, uint32_t record_count)
{
    uint64_t slot_count = 4u,target;
    uint32_t entry_index,entry_limit;

    entry_limit = SparkPrefixCacheEntryScanLimit(cache);
    target = (uint64_t)entry_limit + (uint64_t)record_count;
    if (target > cache->entry_count)
        target = cache->entry_count;
    while (slot_count < 2ull * target)
        slot_count <<= 1u;
    index->mask = (uint32_t)(slot_count - 1u);
    index->slots = (uint32_t *)calloc((size_t)slot_count, sizeof(index->slots[0]));
    if (index->slots == 0) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (entry_index = 0u; entry_index < entry_limit; ++entry_index) {
        if (SparkPrefixCacheEntryIsReusable(cache, &cache->entries[entry_index]) != 0u)
            SparkPrefixCacheParentIndexAdd(index, cache, entry_index);
    }
    return SPARK_STATUS_OK;
}

static SparkPrefixCacheEntry *SparkPrefixCacheFindParent(const SparkPrefixCacheParentIndex *index,
    SparkPrefixCache *cache, const SparkPrefixCacheCommittedRecord *record)
{
    uint32_t first_token_index;
    uint32_t slot;

    if (record->first_token_index < cache->block_token_count) return 0;
    first_token_index = record->first_token_index - cache->block_token_count;
    slot = SparkPrefixCacheParentSlot(index, record->parent_hash, first_token_index);
    while (index->slots[slot] != 0u) {
        SparkPrefixCacheEntry *entry = &cache->entries[index->slots[slot] - 1u];
        if (entry->block_hash == record->parent_hash && entry->first_token_index == first_token_index)
            return entry;
        slot = (slot + 1u) & index->mask;
    }
    return 0;
}

SparkStatus SparkPrefixCacheImportCommitted(SparkPrefixCache *cache,
    const SparkPrefixCacheCommittedRecord *records, uint32_t record_count, uint32_t *imported_out, uint32_t *skipped_out)
{
    uint32_t index;
    uint32_t imported = 0u;
    uint32_t skipped = 0u;
    uint64_t epoch;
    SparkPrefixCacheParentIndex parents;
    SparkStatus status;

    status = SparkPrefixCacheValidate(cache);
    if (status != SPARK_STATUS_OK) return status;
    if ((record_count != 0u && records == 0) || imported_out == 0 || skipped_out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (record_count == 0u) {
        *imported_out = 0u;
        *skipped_out = 0u;
        return SPARK_STATUS_OK;
    }
    status = SparkPrefixCacheParentIndexOpen(&parents, cache, record_count);
    if (status != SPARK_STATUS_OK) return status;
    for (index = 0u; index < record_count; ++index) {
        const SparkPrefixCacheCommittedRecord *record = &records[index];
        SparkPrefixCacheEntry *entry,*parent = 0;
        SparkPrefixCacheDigestSource record_digest;
        SparkPrefixCacheDigestFromValue(&record_digest, record->content_digest);
        if (record->token_count == 0u || record->token_count > cache->block_token_count ||
            record->first_token_index % cache->block_token_count != 0u ||
            (record->flags & ~SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u || record->used_seconds == 0u ||
            SparkPrefixCacheFindEntry(cache, record->parent_hash, record->block_hash, record->content_hash,
                &record_digest, record->first_token_index, record->token_count, 0u) != 0 ||
            cache->free_entry_head == SPARK_PREFIX_CACHE_NO_ENTRY) {
            skipped++;
            continue;
        }
        if (record->first_token_index != 0u) {
            parent = SparkPrefixCacheFindParent(&parents, cache, record);
            if (parent == 0) {
                skipped++;
                continue;
            }
        }
        entry = &cache->entries[cache->free_entry_head];
        epoch = ++cache->operation_epoch;
        status = SparkPrefixCacheInstallEntry(cache, entry, SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE | record->flags,
            record->parent_hash, record->block_hash, record->content_hash, record->content_digest,
            record->first_token_index, record->token_count, epoch);
        if (status != SPARK_STATUS_OK) {
            skipped++;
            continue;
        }
        entry->committed_epoch = epoch;
        entry->used_seconds = record->used_seconds;
        if ((record->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME) != 0u &&
            record->token_count < cache->block_token_count && parent != 0) {
            parent->flags |= SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD;
        }
        SparkPrefixCacheParentIndexAdd(&parents, cache, (uint32_t)(entry - cache->entries));
        imported++;
    }
    free(parents.slots);
    *imported_out = imported;
    *skipped_out = skipped;
    return SPARK_STATUS_OK;
}
